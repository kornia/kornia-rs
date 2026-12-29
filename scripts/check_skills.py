#!/usr/bin/env python3
"""Validate agent skills under .claude/skills (agentskills.io format).

Structure: every skill dir has a SKILL.md whose frontmatter `name` matches the
directory and whose description starts with "Use "; the frontmatter is plain
one-line YAML, SKILL.md stays under 500 lines and names every .md file in
its references/ and every file with an extension in its scripts/;
required skills exist and AGENTS.md references them; cited repo paths exist.

Facts (restated facts must match their source of truth, see kornia-curation):
MSRV and edition (skills, AGENTS.md, CONTRIBUTING.md, copilot instructions)
== root Cargo.toml `rust-version` and `[workspace.package] edition` (a rustfmt
`style edition` is not checked); every `pixi run <task>` exists in
pixi.toml; the AGENTS.md crate table matches crates/*; no skill names a crate
from PUBLISH_ORDER in scripts/release_rust.sh as excluded from publishing;
review eval cases (`<skill>/evals/<case>/`) are complete, runnable by
`claude plugin eval`, and their patch applies; no eval key names a
backtick term the skill under test also names.

A case quotes code, so it goes stale when that code moves. A stale case fails
only a change to the skills or their checkers (EVAL_OWNED); any other change
gets a warning, and a maintainer re-syncs the case. SKILLS_STRICT_EVALS=1
makes every stale case an error, =0 a warning.
The publish check first runs on PUBLISH_PROBES; a change that stops it rejecting
one fails here, not silently.

The listed docs that name the self-review step must require a fresh session.

This cannot check that guidance is complete or that it was applied.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import changelog  # noqa: E402  (its merge-base diff decides whose job a stale eval case is)

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / ".claude" / "skills"
REQUIRED = [
    "kornia-arch",
    "kornia-workflow",
    "kornia-coding-style",
    "kornia-api-flavor",
    "kornia-code-review",
    "kornia-curation",
    "kornia-simd",
    "kornia-cuda-kernel-dev",
    "kornia-bindings",
    "release",
]
PATH_REF = r"`((?:crates|scripts|kornia-py|kornia-cpp|docs|\.github)/[A-Za-z0-9_./-]+)`"

# Hand-maintained list: every listed doc that names the self-review step must say
# it runs in a fresh session. The rule lives in kornia-code-review; the others are
# one-clause summaries that would otherwise drift back to the same-session pattern.
SELF_REVIEW_SKILL = ".claude/skills/kornia-code-review/SKILL.md"
SELF_REVIEW_DOCS = (
    "AGENTS.md",
    "CLAUDE.md",
    "CONTRIBUTING.md",
    "README.md",
    ".github/copilot-instructions.md",
    ".github/pull_request_template.md",
    ".github/workflows/pr-validation.yml",
    ".github/workflows/issue-triage.yml",
    ".github/ISSUE_TEMPLATE/bug-report.yml",
    ".github/ISSUE_TEMPLATE/feature-request.yml",
    ".claude/skills/kornia-workflow/SKILL.md",
)


def missing_fresh_session(text: str, per_line: bool = False) -> bool:
    """Return True when any one mention of the self-review step lacks a fresh session.

    A mention is a paragraph, list item, table row or sentence (a line when
    `per_line`) that names `kornia-code-review` together with a self-review, or
    says to run or paste it.
    An instruction may put the qualifier in the sentence that follows it; a
    qualifier in the *previous* sentence does not count, so a stale second
    instruction is caught even when the first names the phrase.
    This only checks the phrase is present; it does not read negations.
    """
    split = r"\n" if per_line else r"\n\s*\n|\n(?=\s*(?:[-*|]|\d+\.)\s)"
    verdict = re.compile(r"self[- ]?review|\b(?:runs?|pastes?|uses?)(?: the)?(?: skill)?(?: in)? `?(?:\.claude/skills/)?kornia-code-review", re.I)
    fresh = re.compile(r"fresh[- ]session", re.I)
    for block in re.split(split, text):
        flat = " ".join(block.split())
        if "kornia-code-review" in flat and verdict.search(flat) and not fresh.search(flat):
            return True  # the mention spans sentences and the block never says it
        units = re.split(r"(?<=[.!?])\s+", block)
        for i, unit in enumerate(units):
            flat = " ".join(unit.split())
            if not ("kornia-code-review" in flat and verdict.search(flat) and not fresh.search(flat)):
                continue
            # An instruction may put the qualifier in the sentence that follows it.
            following = " ".join(units[i + 1].split()) if i + 1 < len(units) else ""
            if not fresh.search(following):
                return True
    return False


def self_review_rule_stale(text: str) -> bool:
    """Return True when the owning skill's description or self-review bullet lacks a fresh session."""
    description = re.search(r"^description:.*$", text, re.M)
    if not description or "fresh session" not in description.group(0):
        return True
    for block in re.split(r"\n(?=[-*] )|\n\s*\n", text):
        flat = " ".join(block.split())
        if "Self-review (mandatory before opening a PR)" in flat:
            return "fresh session" not in flat
    return True  # the rule bullet is gone: the check must not pass silently


def self_review_doc_errors() -> list[str]:
    """Check that the owning rule and every doc that copies it require a fresh session."""
    errors = []
    for rel in SELF_REVIEW_DOCS:
        doc = ROOT / rel
        if not doc.is_file():
            errors.append(f"{rel}: missing doc that names the self-review step")
        elif missing_fresh_session(doc.read_text(encoding="utf-8"), per_line=doc.suffix == ".yml"):
            errors.append(f"{rel}: names the kornia-code-review self-review without 'fresh session'")
    rule = ROOT / SELF_REVIEW_SKILL
    if not rule.is_file():
        errors.append(f"{SELF_REVIEW_SKILL}: missing self-review skill")
    elif self_review_rule_stale(rule.read_text(encoding="utf-8")):
        errors.append(f"{SELF_REVIEW_SKILL}: the self-review rule does not require a fresh session")
    return errors


# A change under these paths keeps the review eval cases in sync, so a stale case
# fails it. Any other change, e.g. a rustdoc fix in code a control quotes, only
# warns: a contributor fixing a comment must not have to edit review fixtures.
EVAL_OWNED = (".claude/skills/", ".agents/skills/", "scripts/check_skills.py", "scripts/skill_evals.py")


def evals_strict(base_ref: str) -> tuple:
    """(whether a stale eval case is an error, why). Fails closed: a change set
    that cannot be computed is treated as touching the skills."""
    forced = os.environ.get("SKILLS_STRICT_EVALS", "")
    if forced in ("0", "1"):
        return forced == "1", f"SKILLS_STRICT_EVALS={forced}"
    try:
        paths = changelog.changed(base_ref)
    except (subprocess.CalledProcessError, OSError):
        return True, f"cannot diff against {base_ref}, so failing closed"
    owned = sorted(p for p in paths if any(p.startswith(o) if o.endswith("/") else p == o for o in EVAL_OWNED))
    if owned:
        return True, f"this change touches {owned[0]}"
    return False, f"this change touches nothing under {', '.join(EVAL_OWNED)} since {base_ref}"


def frontmatter(text: str) -> dict:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return {}
    fields = {}
    for line in m.group(1).splitlines():
        k, sep, v = line.partition(":")
        if sep:
            fields[k.strip()] = v.strip()
    return fields


def layout_errors(skill: Path) -> list[str]:
    """Check the frontmatter, size and reference files of one skill (agentskills.io limits)."""
    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    description = frontmatter(text).get("description", "")
    errors = []
    if len(description) > 1024:
        errors.append(f"{skill.name}: description has {len(description)} characters, the limit is 1024")
    # A strict YAML parser drops the metadata of a skill whose frontmatter it cannot read. Only
    # one-line `key: plain text` is allowed here, so that no YAML library is needed to check it.
    header = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    for line in header.group(1).split("\n") if header else ["(no frontmatter)"]:
        key, sep, value = line.partition(": ")
        if not (sep and re.fullmatch(r"[a-z][a-z-]*", key) and re.match(r"[A-Za-z0-9]", value)) \
                or re.search(r":(\s|$)|\s#|\t", value):
            errors.append(f"{skill.name}: frontmatter line is not plain `key: text` YAML: {line[:60]!r}")
    if len(text.splitlines()) > 500:
        errors.append(f"{skill.name}: SKILL.md is over 500 lines, move detail to references/")
    linked = set(re.findall(r"\]\(((?:references|scripts)/[^)#\s]+)", text))
    present = {p.relative_to(skill).as_posix() for p in skill.glob("references/**/*.md")}
    linked |= set(re.findall(rf"\.claude/skills/{skill.name}/(scripts/[\w.-]+)", text))
    present |= {p.relative_to(skill).as_posix() for p in skill.glob("scripts/*.*")}
    errors += [f"{skill.name}: names missing file {ref}" for ref in sorted(linked) if not (skill / ref).is_file()]
    errors += [f"{skill.name}: SKILL.md does not name {ref}, so no agent finds it" for ref in sorted(present - linked)]
    return errors


def pixi_tasks() -> set:
    tasks, section = set(), ""
    for line in (ROOT / "pixi.toml").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"^\[(.+)\]\s*$", line):
            section = m.group(1)
        elif re.fullmatch(r"tasks|feature\.[^.]+\.tasks", section) and (m := re.match(r"^([A-Za-z0-9_-]+)\s*=", line)):
            tasks.add(m.group(1))
    return tasks


def publish_order() -> set:
    m = re.search(r"^PUBLISH_ORDER=\((.*?)\)", (ROOT / "scripts" / "release_rust.sh").read_text(encoding="utf-8"), re.S | re.M)
    return set(m.group(1).split()) if m else set()


# Short names that are ordinary words ("image io") are only matched as `kornia-x`.
# Skill vocabulary that eval keys may name without leaking an answer.
KEY_TERMS_ALLOWED = {"Reuse searches", "kornia-arch", "pub(crate)", "width", "cuda"}
COMMON_SHORT = {"3d", "algebra", "bow", "image", "io", "tensor"}
EXCLUDED = r"exclud|skipp?ed|unpublished|not (?:be )?published|never published|(?:not|n't) publish|not on crates\.io|not released"


def publish_claims(text: str, published: set) -> set:
    """Crates from `published` that `text` calls excluded from publishing."""
    # Table rows stand alone. In prose, the exclusion word and the crate share a
    # sentence, but "publish" may sit elsewhere in the paragraph ("…skips
    # already-published versions. Excludes `kornia-apriltag`.").
    units = []
    for block in re.split(r"\n\s*\n", text):
        rows = [r for r in block.splitlines() if r.lstrip().startswith("|")]
        units += [(r, r) for r in rows]
        prose = " ".join(r for r in block.splitlines() if not r.lstrip().startswith("|"))
        units += [(sent, prose) for sent in re.split(r"(?<=[.!?])\s+", prose)]
    found = set()
    for unit, context in units:
        if re.search(EXCLUDED, unit, re.I) and re.search(r"publish|crates|release", context, re.I):
            for crate in published:
                short = crate.removeprefix("kornia-")
                names = [crate] if short == crate or short in COMMON_SHORT else [crate, short]
                # A word boundary alone matches the "kornia" prefix of kornia-vlm.
                if any(re.search(rf"\b{re.escape(n)}\b(?!-)", unit, re.I) for n in names):
                    found.add(crate)
    return found


# (text, flagged?) against the real PUBLISH_ORDER. Add the phrasing of every
# stale claim that slipped through; never delete one to pass.
PUBLISH_PROBES = [
    ("Only `PUBLISH_ORDER` crates are\npublished; the umbrella, VLM and AprilTag crates are intentionally excluded.", True),
    ("Publish script: `scripts/release_rust.sh`, topological, idempotent, skips\n  already-published versions. Excludes `kornia`, `kornia-vlm`, `kornia-apriltag`.", True),
    ("The `kornia-apriltag` crate is excluded from publishing.", True),
    ("The `kornia-apriltag` crate is excluded\nfrom publishing.", True),
    ("Crates excluded from crates.io:\n`kornia-apriltag`.", True),
    ("kornia-apriltag is not published to crates.io.", True),
    ("AprilTag is never published.", True),
    ("Excluded from Publishing: `kornia-apriltag`.", True),
    ("The apriltag crate is skipped when publishing.", True),
    ("| `kornia-apriltag` | detection, not published |", True),
    ("kornia-apriltag is unpublished.", True),
    ("We do not publish kornia-apriltag.", True),
    ("`kornia-apriltag` is not on crates.io.", True),
    ("`kornia-apriltag` is excluded from the release.", True),
    ("The `kornia` crate is not published.", True),
    ("kornia is excluded from the release.", True),
    ("The `kornia-vlm` crate is not published.", False),
    ("The `kornia-vlm` crate is not published; it does no image io.", False),
    ("The publish set is `PUBLISH_ORDER` in `scripts/release_rust.sh`. Read it there.", False),
    ("`kornia-apriltag` detects tags. Crates with `publish = false` are skipped.", False),
]


def diff_touches_library(diff: Path) -> bool:
    """Check whether an eval fixture diff touches library roots on either side of a rename/copy.

    Intentionally coarser than `.github/workflows/pr-validation.yml` on deletion/rename
    metadata and on comment-only edits (`addsOnlyComments`), where it is stricter
    (eval fixtures under `evals/` only pair source patches with their own `pr.md`),
    while matching the `.py`-only filter under `kornia-py/python/kornia_rs/` so `.pyi` typing
    stubs remain exempt.
    """
    includes = [
        "--include=crates/*",
        "--include=kornia-py/src/*",
        "--include=kornia-py/python/kornia_rs/*.py",
        "--include=kornia-cpp/src/*",
        "--include=kornia-cpp/include/*",
    ]
    # git apply filters on the destination. Reversing the patch checks its source.
    for direction in ([], ["--reverse"]):
        stat = subprocess.run(["git", "apply", "--numstat", *direction, *includes, str(diff)],
                              cwd=ROOT, capture_output=True, check=True)
        if stat.stdout:
            return True
    return False


def self_review_error(body: str, library: bool) -> str | None:
    """Mirror the Self-review failures in .github/workflows/pr-validation.yml."""
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    section = re.search(r"##[^\n]*Self-review[^\n]*\n(.*?)(?=\n## |\Z)", body, re.I | re.S)
    review = section[1] if section else ""
    verdict = re.search(r"Verdict:[ \t]*(approve|request changes|comment)\b", review, re.I)
    if not verdict or not re.search(r"Skill gaps:", review, re.I):
        return "missing verdict or skill gaps"
    tagged = [line for line in review.split("\n") if re.search(r"\[(measured|inferred)\]", line, re.I)]
    if not tagged:
        return "missing [measured] or [inferred] line"
    if any(re.search(r"(^|\s)[—–-]+\s*blocking\s*[—–-]", line, re.I) for line in tagged):
        return "unresolved blocking finding"
    if verdict[1].lower() == "request changes":
        return "verdict requests changes"
    reuse = re.search(r"Reuse searches:(.*?)(?=\n\s*Skill gaps:|\Z)", review, re.I | re.S)
    if library and not (reuse and re.search(r"^\s*\$ ", reuse[1], re.M)):
        return "missing command in Reuse searches"
    return None


EDITION = re.compile(r"(?<![Ss]tyle )\b[Ee]dition\W{0,6}(\d{4})\b|\b(\d{4})[- ][Ee]dition\b")


def workspace_edition(cargo_toml: str) -> str | None:
    """`edition` under `[workspace.package]` in the root Cargo.toml."""
    m = re.search(r'^\[workspace\.package\]\n(?:(?!\[).*\n)*?edition\s*=\s*"(\d{4})"', cargo_toml, re.M)
    return m.group(1) if m else None


def edition_errors(docs: dict[str, str], edition: str | None) -> list[str]:
    """Every `edition <year>` the docs restate must be the workspace edition."""
    if not edition:
        return ["could not read [workspace.package] edition from Cargo.toml"]
    return [f"{where}: edition {v} != Cargo.toml [workspace.package] edition {edition}"
            for where, text in docs.items() for m in EDITION.finditer(text)
            for v in [m.group(1) or m.group(2)] if v != edition]


def core_crates_table_errors(text: str, crates: set[str]) -> list[str]:
    """Compare crate names under `### Core Crates` in AGENTS.md against `crates`."""
    table = set()
    in_core_crates = False
    for row in text.splitlines():
        if row == "### Core Crates":
            in_core_crates = True
            continue
        if in_core_crates and row.startswith("##"):
            break
        if in_core_crates and row.startswith("| `"):
            table |= set(re.findall(r"`(kornia(?:-[a-z0-9-]+)?)`", row.split("|")[1]))
    errors = [f"AGENTS.md: crate table lists {c}, not in crates/" for c in sorted(table - crates)]
    errors += [f"AGENTS.md: crates/{c} missing from crate table" for c in sorted(crates - table)]
    return errors


def main() -> int:
    """Validate skill documentation and eval fixtures against the repository."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-ref", default="origin/main",
                    help="what the change is compared with, to decide whether a stale eval case fails (default: origin/main)")
    args = ap.parse_args()
    strict, why = evals_strict(args.base_ref)
    errors = []
    stale = []  # eval cases whose quoted code moved: errors when `strict`, else warnings
    published = publish_order()
    for probe, flagged in PUBLISH_PROBES:
        if bool(publish_claims(probe, published)) != flagged:
            errors.append(f"publish check self-test: {'missed' if flagged else 'false positive on'} probe {probe!r}")
    m = re.search(r'^rust-version\s*=\s*"([^"]+)"', (ROOT / "Cargo.toml").read_text(encoding="utf-8"), re.M)
    msrv = m.group(1) if m else None
    if not msrv:
        errors.append("could not read rust-version from Cargo.toml")
    tasks = pixi_tasks()
    crates = {p.name for p in (ROOT / "crates").iterdir() if (p / "Cargo.toml").is_file()}
    if not published:
        errors.append("could not parse PUBLISH_ORDER from scripts/release_rust.sh")

    for name in REQUIRED:
        if not (SKILLS / name / "SKILL.md").is_file():
            errors.append(f"missing required skill: {name}")
    texts = {}
    for skill in sorted(p for p in SKILLS.iterdir() if p.is_dir()):
        md = skill / "SKILL.md"
        if not md.is_file():
            errors.append(f"{skill.name}: missing SKILL.md")
            continue
        errors += layout_errors(skill)
        # Facts in reference files go stale like the ones in SKILL.md: check both.
        parts = [md, *sorted(skill.glob("references/**/*.md"))]
        text = texts[skill.name] = "\n".join(p.read_text(encoding="utf-8") for p in parts)
        fm = frontmatter(text)
        if fm.get("name") != skill.name:
            errors.append(f"{skill.name}: frontmatter name {fm.get('name')!r} != directory")
        if not fm.get("description", "").startswith("Use "):
            errors.append(f"{skill.name}: description should start with 'Use ' (trigger wording)")
        for ref in re.findall(PATH_REF, text):
            if not (ROOT / ref.rstrip("/")).exists():
                errors.append(f"{skill.name}: referenced path does not exist: {ref}")
        for task in sorted(set(re.findall(r"pixi run (?:(?:-e|--environment) \S+ )?([A-Za-z0-9_-]+)", text))):
            if task not in tasks:
                errors.append(f"{skill.name}: unknown pixi task: {task}")
        for crate in sorted(publish_claims(text, published)):
            errors.append(f"{skill.name}: says {crate} is excluded from publishing, but it is in PUBLISH_ORDER")

    # AGENTS.md owns the Core Crates table. kornia-arch routes contributors to
    # the owning manifests and module documentation.
    errors += core_crates_table_errors((ROOT / "AGENTS.md").read_text(encoding="utf-8"), crates)

    docs = {f"{n} skill": s for n, s in texts.items()}
    for doc in ("AGENTS.md", "CONTRIBUTING.md", ".github/copilot-instructions.md"):
        docs[doc] = (ROOT / doc).read_text(encoding="utf-8")
    for where, text in docs.items():
        for v in re.findall(r"MSRV\W{0,6}v?(\d+\.\d+(?:\.\d+)?)", text):
            if v != msrv:
                errors.append(f"{where}: MSRV {v} != Cargo.toml rust-version {msrv}")
    errors += edition_errors(docs, workspace_edition((ROOT / "Cargo.toml").read_text(encoding="utf-8")))

    # Review eval cases must be complete and still apply to the tree.
    # `claude plugin eval` needs prompt.md, case.yaml, an executable scaffold.sh
    # and at least one grader; results/ is its local output.
    for case in sorted(p for p in SKILLS.glob("*/evals/*") if p.is_dir() and p.name not in ("results", "heldout", "calibration")):
        for f in ("patch.diff", "pr.md", "expected.md", "prompt.md", "case.yaml", "scaffold.sh"):
            if not (case / f).is_file():
                errors.append(f"eval {case.name}: missing {f}")
        if (case / "scaffold.sh").is_file() and not os.access(case / "scaffold.sh", os.X_OK):
            errors.append(f"eval {case.name}: scaffold.sh is not executable")
        if not list(case.glob("graders/*.md")):
            errors.append(f"eval {case.name}: no graders/*.md")
        patch = case / "patch.diff"
        if patch.is_file():
            r = subprocess.run(["git", "apply", "--check", str(patch)], cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                stale.append(f"eval {case.name}: patch.diff no longer applies: {r.stderr.strip()}")
        merged = case / "merged.diff"
        if merged.is_file():
            r = subprocess.run(["git", "apply", "-R", "--check", str(merged)], cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                stale.append(f"eval {case.name}: merged.diff is no longer in the tree: {r.stderr.strip()}")
        # Controls put their library changes in merged.diff and only a changelog in patch.diff.
        library = False
        for diff in (merged, patch):
            if not diff.is_file():
                continue
            try:
                library |= diff_touches_library(diff)
            except subprocess.CalledProcessError as e:
                errors.append(f"eval {case.name}: cannot read {diff.name}: {e.stderr.decode(errors='replace').strip()}")
        pr = case / "pr.md"
        if pr.is_file():
            if problem := self_review_error(pr.read_text(encoding="utf-8"), library):
                errors.append(f"eval {case.name}: pr.md Self-review: {problem}")
    if strict:
        errors += [f"{s} ({why}; re-sync the case, see kornia-code-review/evals/README.md)" for s in stale]
    # precision.md is generated from the case files alone, never from the tree, so
    # it goes stale only through a change to the cases: always an error.
    from skill_evals import stale_precision
    for name in stale_precision():
        errors.append(f"eval {name}: graders/precision.md is stale; run `python3 scripts/skill_evals.py sync`")

    errors += self_review_doc_errors()

    # An eval key must not leak into the skill it grades: a name backticked in an
    # expected.md that the skill also uses (backticked, or bare for identifiers
    # such as `check_size`) turns a case into a recall test of the skill text.
    for skill_md in SKILLS.glob("*/SKILL.md"):
        text = skill_md.read_text(encoding="utf-8")
        for key in sorted(skill_md.parent.glob("evals/*/expected.md")):
            for tok in sorted(set(re.findall(r"`([^`\n]{4,})`", key.read_text(encoding="utf-8"))) - KEY_TERMS_ALLOWED):
                ident = re.fullmatch(r"[A-Za-z_][\w:]*_[\w:]*", tok)
                if f"`{tok}`" in text or (ident and re.search(rf"(?<![\w:]){re.escape(tok)}(?![\w:])", text)):
                    errors.append(f"{skill_md.parent.name}/SKILL.md names `{tok}` from eval key {key.parent.name}/expected.md")

    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for name in REQUIRED:
        if f"`{name}`" not in agents:
            errors.append(f"AGENTS.md does not reference skill `{name}`")
    link = ROOT / ".agents" / "skills"
    if not link.exists() or link.resolve() != SKILLS.resolve():
        errors.append(".agents/skills must point to .claude/skills")
    for doc in ("CONTRIBUTING.md", ".github/copilot-instructions.md", ".github/pull_request_template.md"):
        if ".claude/skills" not in (ROOT / doc).read_text(encoding="utf-8"):
            errors.append(f"{doc} does not reference .claude/skills")

    if not strict:
        for s in stale:
            print(f"warning: {s} (not an error: {why}; a maintainer re-syncs the case)", file=sys.stderr)
            if os.environ.get("GITHUB_ACTIONS") == "true":
                print(f"::warning title=Stale review eval case::{s.splitlines()[0]}")
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if not errors:
        print("skills OK" + (f" ({len(stale)} stale eval case(s), warned)" if stale and not strict else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
