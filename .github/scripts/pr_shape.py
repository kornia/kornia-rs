#!/usr/bin/env python3
"""Pull-request shape gates: size, new dependencies, benchmarks for hot paths.

usage: pr_shape.py --config .github/pr-shape.json --base SHA --head SHA
                   [--labels a,b] [--body-file PATH] [--check size|deps|bench|all]

- size:  changed lines (added + deleted) outside the excluded paths must stay under
         `size.max_changed_lines`. Above it, the report groups the changes by module so the
         work can be split into stacked pull requests.
- deps:  no external dependency (name and source: git URL or registry; dependency, patch and
         replace tables) may appear in any Cargo.toml that no Cargo.toml had at the base; no
         submodule, no path dependency on a new crate in a size-excluded path, and no change to
         `.cargo/config*`. Version and rev bumps pass.
- bench: a change to a hot path (outside `bench.exclude`) must change a bench in the same crate, or
         carry numbers with units under the section headed `bench.body_heading` in the body.

Each gate passes when the pull request carries its override label (a maintainer decision).
Prints a Markdown report; exits 1 if any gate fails. Repository-agnostic: all paths and limits
come from the config.
"""

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
import tomllib
from collections import defaultdict

# Every key ending in `dependencies`: Cargo also accepts `dev_dependencies` and `build_dependencies`.
KNOWN_DEP_KEYS = {"version", "features", "optional", "default-features", "default_features",
                  "package", "git", "rev", "tag", "branch", "registry", "registry-index", "path",
                  "workspace", "public", "artifact", "lib", "target"}
DEP_TABLE = re.compile(r"dependencies\Z")


def glob_regex(pattern):
    """`**` spans directories, `*` stays inside one path component."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def matches(path, patterns):
    return any(glob_regex(p).match(path) for p in patterns)


def git(*args, env=None, check=True):
    # surrogateescape: a file with bytes that are not UTF-8 must not crash the gate.
    # Decoded by hand: text mode would turn a lone \r into a line break.
    out = subprocess.run(["git", *args], check=check, capture_output=True, env=env).stdout
    return out.decode("utf-8", "surrogateescape")


def blob_lines(rev, path):
    """Logical lines of PATH at REV (a final line without a newline counts too)."""
    text = git("cat-file", "blob", f"{rev}:{path}")
    return text.count("\n") + (1 if text and not text.endswith("\n") else 0)


def numstat(base, head, exclude=()):
    """[(path, changed lines)] between the merge base of BASE and HEAD, and HEAD.

    NUL-separated (`-z`), so paths are never quoted; a rename reports its new path, and a wholly
    deleted file counts 0. Attributes come
    from the merge base, and no external diff or textconv runs, so a pull request cannot mark its
    own files binary (counted as 0 lines) through `.gitattributes`.
    """
    merge_base = git("merge-base", base, head).strip()
    env = {**os.environ, "GIT_ATTR_SOURCE": merge_base}
    args = ("-z", "-M", "--no-ext-diff", "--no-textconv", f"{merge_base}..{head}")
    deleted = set(git("diff", "--name-only", "--diff-filter=D", *args, env=env).split("\0"))
    fields = git("diff", "--numstat", *args, env=env).split("\0")
    rows, i = [], 0
    while i < len(fields) and fields[i]:
        added, deleted_lines, path = fields[i].split("\t", 2)
        old = None
        if path:
            i += 1
        else:
            old, path = fields[i + 1], fields[i + 2]
            i += 3
        if path in deleted:
            lines = 0
        elif old and matches(old, exclude) and not matches(path, exclude):
            # Moved out of a path the size gate does not count: count the whole file.
            lines = blob_lines(head, path)
        elif added == "-":
            # git calls a file binary when it holds a NUL byte; a source file must still count,
            # so count the lines of its new blob.
            lines = blob_lines(head, path) if path.endswith(TEXT_EXT) else 0
        else:
            lines = int(added) + int(deleted_lines)
        rows.append((path, lines))
    return rows


TEXT_EXT = (".rs", ".py", ".pyi", ".toml", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh",
            ".md", ".yml", ".yaml", ".json", ".sh", ".txt")
BENCH_EXT = (".rs", ".py")


def is_manifest(path):
    """Cargo.toml, or a Cargo.toml.in template that a build script stages as one."""
    return posixpath.basename(path) in ("Cargo.toml", "Cargo.toml.in")


def code(text):
    """A Markdown code span that a backtick in a pull-request path cannot break."""
    return "`" + text.replace("`", "'") + "`"


def module_of(path, depth=4):
    parts = path.split("/")
    return "/".join(parts[: min(depth, len(parts) - 1)]) or parts[0]


def check_size(cfg, rows, labels):
    limit, label = cfg["max_changed_lines"], cfg["override_label"]
    counted = [(p, n) for p, n in rows if n and not matches(p, cfg["exclude"])]
    total = sum(n for _, n in counted)
    ok = total <= limit or label in labels
    lines = [f"### Size: {'pass' if ok else 'FAIL'}",
             f"{total} changed lines outside the excluded paths (limit {limit})."]
    if total > limit:
        groups = defaultdict(int)
        for p, n in counted:
            groups[module_of(p)] += n
        lines += ["", "Split this into stacked pull requests, one concern each, each under the limit "
                  "and reviewable on its own. Changed lines by module, a starting point for the split:",
                  "", "| module | changed lines |", "|---|---:|"]
        lines += [f"| {code(m)} | {n} |" for m, n in sorted(groups.items(), key=lambda kv: -kv[1])]
        if label in labels:
            lines += ["", f"Passed by the `{label}` label."]
        else:
            lines += ["", f"A maintainer can accept the size with the `{label}` label."]
    return ok, lines


def dep_names(manifest, paths=None):
    """(name, source) of the external dependencies a Cargo.toml declares, in every dependency,
    patch and replace table. The source is the git URL or the registry; version and rev bumps keep it.

    Skipped: `workspace = true` entries (the workspace table is read itself) and `path`
    dependencies (crates of this repository). A renamed dependency counts by its `package`.
    """
    data = tomllib.loads(manifest)
    tables = [v for k, v in data.items() if DEP_TABLE.search(k)]
    tables.append(data.get("workspace", {}).get("dependencies", {}))
    for target in data.get("target", {}).values():
        tables += [v for k, v in target.items() if DEP_TABLE.search(k)]
    tables += list(data.get("patch", {}).values())
    tables.append(data.get("replace", {}))  # keys like "foo:1.0.0", one entry per version
    names = set()
    for table in tables:
        for key, spec in table.items():
            if isinstance(spec, dict):
                if spec.get("workspace"):
                    continue
                if "path" in spec:
                    if paths is not None:
                        paths.add((spec.get("package", key), spec["path"]))
                    continue
                if "git" in spec:
                    source = spec["git"].rstrip("/").removesuffix(".git")
                elif "registry-index" in spec:
                    source = "index:" + spec["registry-index"]
                else:
                    source = "registry:" + spec.get("registry", "crates-io")
                # A key outside the known ones may select a source: it becomes part of the
                # source, so the dependency counts as new unless the base had the same keys.
                unknown = sorted(set(spec) - KNOWN_DEP_KEYS)
                if unknown:
                    source += " +" + ",".join(unknown)
                names.add((spec.get("package", key.split(":")[0]), source))
            else:
                names.add((key.split(":")[0], "registry:crates-io"))
    return names


def gitlinks(rev):
    """(path, commit) of every submodule entry (mode 160000) in REV."""
    out = set()
    for entry in git("ls-tree", "-r", "-z", rev).split("\0"):
        if entry.startswith("160000 "):
            meta, path = entry.split("\t", 1)
            out.add(f"{path}@{meta.split()[2][:12]}")
    return out


def manifests_at(rev):
    paths = [p for p in git("ls-tree", "-r", "-z", "--name-only", rev).split("\0")
             if is_manifest(p)]
    return {p: git("show", f"{rev}:{p}") for p in paths}


def check_deps(cfg, base, head, rows, labels, size_exclude=()):
    label = cfg["override_label"]
    links_before, links_after = gitlinks(git("merge-base", base, head).strip()), gitlinks(head)
    if links_before != links_after or any(p == ".gitmodules" for p, _ in rows):
        pass
    elif not any(is_manifest(p) or re.match(r"(.*/)?\.cargo/config(\.toml)?\Z", p) for p, _ in rows):
        return True, ["### Dependencies: pass", "No Cargo.toml or .cargo/config changed."]
    merge_base = git("merge-base", base, head).strip()
    before = set().union(*(dep_names(m) for m in manifests_at(merge_base).values()))
    new, broken = {}, []
    at_head = manifests_at(head)
    for path, _ in rows:
        if is_manifest(path) and path not in at_head:
            if git("cat-file", "-t", f"{head}:{path}", check=False).strip() == "blob":
                broken.append(f"- {code(path)}: changed but not listed")
    for path, text in at_head.items():
        local = set()
        try:
            names = dep_names(text, local)
        except tomllib.TOMLDecodeError as err:
            broken.append(f"- {code(path)}: {err}")
            continue
        for name, target in sorted(local):
            where = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
            existed = git("cat-file", "-t", f"{merge_base}:{where}/Cargo.toml", check=False).strip()
            outside = posixpath.isabs(target) or where == ".." or where.startswith("../")
            if outside or (not existed and matches(where + "/Cargo.toml", size_exclude)):
                new.setdefault(f"{code(name)} from {code('path:' + where)} (outside the repository, or a new crate where size is not counted)", []).append(path)
        for name, source in sorted(names - before):
            new.setdefault(f"{code(name)} from {code(source)}", []).append(path)
    for link in sorted(links_after - links_before):
        new.setdefault(f"submodule {code(link)}", []).append(".gitmodules")
    if any(p == ".gitmodules" for p, _ in rows) and links_after == links_before:
        new.setdefault("submodule configuration", []).append(".gitmodules")
    config_changed = [p for p, _ in rows if re.match(r"(.*/)?\.cargo/config(\.toml)?\Z", p)]
    for path in config_changed:
        new.setdefault("cargo configuration (sources, registries)", []).append(path)
    ok = (not new or label in labels) and not broken
    lines = [f"### Dependencies: {'pass' if ok else 'FAIL'}"]
    if broken:
        lines += ["Manifests that do not parse:", "", *broken, ""]
    if not new:
        lines.append("No new dependency.")
    else:
        lines += ["New dependencies or sources (no base manifest has this name from this source):", ""]
        lines += [f"- {n} in {', '.join(code(p) for p in ps)}" for n, ps in sorted(new.items())]
        lines += ["", "Keep the dependency footprint low: reuse what the workspace already has. "
                  f"A maintainer approves a new dependency with the `{label}` label, after it is "
                  "discussed on the issue."]
    return ok, lines


NUMBER_WITH_UNIT = re.compile(
    r"\d[\d.,]*(?:[x×%]|\s*(?:ns|µs|us|ms|s|fps|it/s|ops/s|[kMG]?B/s|[kMG]?elem/s))(?!\w)", re.I)


def crate_of(path):
    """Package root: the path before its first `src`, `benches`, `bench`, `benchmarks`, `python` or `include`."""
    m = re.match(r"(.*?)/(?:src|benches|bench|benchmarks|python|include)/", path)
    # A crate's `device/` sub-package (CUDA kernels) is benched by the crate itself.
    return re.sub(r"/device\Z", "", m.group(1)) if m else None


def section(body, heading):
    """Text under `## <heading>` up to the next heading outside a code fence, without HTML comments."""
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    out, level, fence = [], 0, None
    for line in body.splitlines():
        marker = re.match(r"\s*(`{3,}|~{3,})", line)
        if marker and (fence is None or marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence)):
            fence = marker.group(1) if fence is None else None
        elif fence is None and (m := re.match(r"(#{1,6})\s+\S", line)):
            if level and len(m.group(1)) <= level:
                break
            if not level:
                if re.match(rf"#{{1,6}}\s+{re.escape(heading)}\s*\Z", line, re.I):
                    level = len(m.group(1))
                continue
        inside = level > 0
        if inside:
            out.append(line)
    return "\n".join(out).strip()


# Only `//` lines (rustdoc included) and blank lines are not code. `#` starts a Rust attribute
# and `*` a dereference or a product, so any other line counts as code: when in doubt, code.
COMMENT_OR_BLANK = re.compile(r"\s*(?://.*|/\*(?:(?!\*/).)*\*/\s*)?\Z")
# A changed line holding another line break (a Python or editor newline) always counts as code.
OTHER_LINE_BREAKS = re.compile("[\r\v\f\x1c-\x1e\x85\u2028\u2029]")
# Python files (benches, bindings): `#` starts a comment there, and `//` is floor division.
PY_COMMENT_OR_BLANK = re.compile(r"\s*(?:#.*)?\Z")


def code_paths(base, head):
    """(paths with a changed line that is not blank or a `//` comment, every path in the patch).

    A hot path missing from the second set (a header git had to quote) is treated as code.
    """
    merge_base = git("merge-base", base, head).strip()
    env = {**os.environ, "GIT_ATTR_SOURCE": merge_base}
    patch = git("-c", "core.quotePath=false", "diff", "-U0", "--no-ext-diff", "--no-textconv",
                "-M", "--no-color", f"{merge_base}..{head}", env=env)
    # File headers (---/+++) are read only between `diff --git` and the first hunk of each file,
    # so a content line that starts with `++ ` cannot switch files.
    paths, seen, current, in_header, old_path = set(), set(), None, False, None
    # Split on "\n" only: str.splitlines() also splits on \r, \f, U+2028 and others, which
    # would let code hide behind a comment on the same git line.
    for line in patch.split("\n"):
        if line.startswith("diff --git "):
            current, in_header = None, True
        elif in_header and line.startswith("--- "):
            old_path = line[4:].removesuffix("\t").removeprefix("a/")
        elif in_header and line.startswith("+++ "):
            # git ends a header path with a tab when it holds a space; a deleted file has
            # "+++ /dev/null", so its removed lines belong to the old path.
            current = line[4:].removesuffix("\t")
            current = old_path if current == "/dev/null" else current.removeprefix("b/")
            seen.add(current)
        elif line.startswith("@@"):
            in_header = False
        elif current and not in_header and line[:1] in "+-":
            rule = PY_COMMENT_OR_BLANK if current.endswith((".py", ".pyi")) else COMMENT_OR_BLANK
            if OTHER_LINE_BREAKS.search(line) or not rule.match(line[1:]):
                paths.add(current)
    return paths, seen


def check_bench(cfg, rows, labels, body, base=None, head=None):
    label, heading = cfg["override_label"], cfg["body_heading"]
    skip = cfg["bench_paths"] + cfg.get("exclude", [])
    with_code, seen = (None, None) if base is None else code_paths(base, head)
    # A deleted file counts 0 for size but its removed code still needs a bench.
    hot = [p for p, n in rows if matches(p, cfg["hot_paths"]) and not matches(p, skip)
           and (n if with_code is None else (p in with_code or (n and p not in seen)))]
    if not hot:
        return True, ["### Benchmarks: pass", "No code changed in a hot path (comments and blank lines "
                      "do not count)."]
    hot_crates = {crate_of(p) for p in hot} - {None}
    benches = [p for p, n in rows if n and matches(p, cfg["bench_paths"]) and p.endswith(BENCH_EXT)
               and crate_of(p) in hot_crates
               and (with_code is None or p in with_code)]  # evidence must be parsed code
    has_section = len(NUMBER_WITH_UNIT.findall(section(body, heading))) >= 2
    missing = sorted(hot_crates - {crate_of(p) for p in benches})
    ok = not missing or has_section or label in labels
    lines = [f"### Benchmarks: {'pass' if ok else 'FAIL'}",
             f"Hot paths changed: {', '.join(code(p) for p in hot[:10])}"
             + (f" and {len(hot) - 10} more" if len(hot) > 10 else "") + "."]
    if benches:
        lines.append(f"Bench changed: {', '.join(code(p) for p in benches)}.")
    if missing and benches:
        lines.append(f"Crates with changed code but no changed bench: {', '.join(code(c) for c in missing)}.")
    if not missing:
        pass
    elif has_section:
        lines.append(f"The pull-request body has before/after numbers under `{heading}`.")
    elif label in labels:
        lines.append(f"Passed by the `{label}` label.")
    else:
        lines.append(f"Add or extend a bench in the crate of the changed code, or put base-vs-head "
                     f"numbers with units (at least two: before and after) under a `## {heading}` section of the "
                     f"pull-request body, with the command and the machine. A maintainer can waive it "
                     f"with the `{label}` label.")
    return ok, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--body-file")
    ap.add_argument("--check", default="all", choices=("all", "size", "deps", "bench"))
    args = ap.parse_args(argv)
    with open(args.config) as fh:
        cfg = json.load(fh)
    labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    body = ""
    if args.body_file:
        with open(args.body_file) as fh:
            body = fh.read()
    rows = numstat(args.base, args.head, cfg["size"]["exclude"])
    results = []
    if args.check in ("all", "size"):
        results.append(check_size(cfg["size"], rows, labels))
    if args.check in ("all", "deps"):
        results.append(check_deps(cfg["dependencies"], args.base, args.head, rows, labels,
                                  cfg["size"]["exclude"]))
    if args.check in ("all", "bench"):
        results.append(check_bench(cfg["bench"], rows, labels, body, args.base, args.head))
    print("\n\n".join("\n".join(lines) for _, lines in results))
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
