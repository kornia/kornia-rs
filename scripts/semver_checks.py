#!/usr/bin/env python3
"""Check touched publishable crates for public API SemVer breaks.

Compares publishable crates touched since the merge-base with `--base-ref`
using `cargo semver-checks check-release --release-type minor` with pure-Rust
and `cuda` optional features enabled. Breaking changes require
`changelog.d/<PR>.breaking.md`; tool/build errors always fail.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parent.parent
RELEASE_SCRIPT = ROOT / "scripts" / "release_rust.sh"
# cargo-semver-checks 0.52.0 uses 100 (LINT_FAILURE_EXIT_CODE); omit 1 so
# generic CLI/tool errors can never be waived by a breaking changelog fragment.
SEMVER_BREAK_CODES = frozenset({100})
# Excluded: `default` (handled by --default-features), native/system-lib features
# (`gstreamer`, `turbojpeg`, `v4l` in kornia-io; `opencv_bench` in kornia-imgproc),
# and `ptx` (requires prebuilt kernels.ptx in kornia-oxide-kernels).
EXCLUDED_FEATURES = frozenset({"default", "gstreamer", "turbojpeg", "v4l", "opencv_bench", "ptx"})


def _git(args: Sequence[str], root: Path = ROOT, check: bool = True):
    """Run a git subcommand in `root` and return the completed process."""
    return subprocess.run(["git", *args], cwd=root, check=check, capture_output=True, text=True)


def parse_publish_order(release_script: Path = RELEASE_SCRIPT) -> list[str]:
    """Parse `PUBLISH_ORDER=(...)` line-by-line from `scripts/release_rust.sh`."""
    crates: list[str] = []
    in_block = closed = False
    for raw in release_script.read_text(encoding="utf-8").splitlines():
        if not in_block:
            if not raw.lstrip().startswith("PUBLISH_ORDER=("):
                continue
            in_block, raw = True, raw.split("PUBLISH_ORDER=(", 1)[1]
        code = raw.split("#", 1)[0]
        if ")" in code:
            code, closed = code.split(")", 1)[0], True
        crates.extend(t.strip("\"'") for t in code.split() if t.strip("\"'"))
        if closed:
            break
    if not in_block or not closed or not crates:
        raise ValueError(f"Could not parse non-empty PUBLISH_ORDER=(...) in {release_script}")
    return crates


def touched_publishable_crates(paths: set[str], publish_order: list[str]) -> list[str]:
    """Map changed repo paths to touched crates in `publish_order`, preserving order."""
    pub = set(publish_order)
    touched = {
        p[1] for path in paths
        if len(p := path.replace("\\", "/").split("/")) >= 3 and p[0] == "crates" and p[1] in pub
    }
    return [c for c in publish_order if c in touched]


def discover_crate_features(
    crate: str, baseline_rev: str | None = None, root: Path = ROOT,
) -> tuple[list[str], list[str], list[str]]:
    """Return `(shared_features, current_only_features, removed_features)` for `crate`."""
    def parse(text: str) -> list[str]:
        """Return sorted non-excluded feature names from Cargo.toml text."""
        feats = tomllib.loads(text).get("features", {})
        return sorted(f for f in feats if f not in EXCLUDED_FEATURES)

    current = parse((root / "crates" / crate / "Cargo.toml").read_text("utf-8"))
    if baseline_rev is None:
        return current, [], []
    res = _git(["show", f"{baseline_rev}:crates/{crate}/Cargo.toml"], root, check=False)
    if res.returncode != 0:
        return current, [], []
    base = parse(res.stdout)
    base_set, cur_set = set(base), set(current)
    return (
        [f for f in current if f in base_set],
        [f for f in current if f not in base_set],
        [f for f in base if f not in cur_set],
    )


def has_breaking_fragment(paths: set[str], pr_number: int | None, root: Path = ROOT) -> bool:
    """Return True when `changelog.d/<PR>.breaking.md` was changed and is non-empty."""
    if pr_number is None:
        return False
    rel = f"changelog.d/{pr_number}.breaking.md"
    frag = root / rel
    return rel in paths and frag.is_file() and bool(frag.read_text(encoding="utf-8").strip())


def build_semver_command(
    crate: str, baseline_rev: str,
    features: Sequence[str] = (), current_features: Sequence[str] = (),
) -> list[str]:
    """Construct the `cargo semver-checks` invocation for one crate."""
    cmd = [
        "cargo", "semver-checks", "check-release", "--manifest-path", f"crates/{crate}/Cargo.toml",
        "--baseline-rev", baseline_rev, "--release-type", "minor", "--default-features",
    ]
    for flag, seq in (("--features", features), ("--current-features", current_features)):
        for feat in seq:
            cmd.extend([flag, feat])
    return cmd


def evaluate_results(
    results: dict[str, int], breaking_fragment: bool, pr_number: int | None = None,
) -> int:
    """Apply repository SemVer gating policy to per-crate exit codes."""
    broken = [c for c, code in results.items() if code in SEMVER_BREAK_CODES]
    errored = [(c, rc) for c, rc in results.items() if rc != 0 and rc not in SEMVER_BREAK_CODES]
    if errored:
        details = ", ".join(f"{c} (exit {rc})" for c, rc in errored)
        print(
            f"::error::cargo-semver-checks failed for: {details}. "
            "Fix the build/tool error (breaking fragments never waive tool errors).",
            file=sys.stderr,
        )
        return 1
    if broken:
        crate_list = ", ".join(broken)
        frag = f"changelog.d/{pr_number or '<PR>'}.breaking.md"
        if breaking_fragment:
            print(f"SemVer breaking changes in [{crate_list}], acknowledged by {frag}.")
            return 0
        print(
            f"::error::SemVer breaking changes in [{crate_list}], "
            f"but no non-empty {frag} was added. Revert the break or add {frag} "
            "(see changelog.d/README.md).",
            file=sys.stderr,
        )
        return 1
    print(f"SemVer checks passed for all checked crates ({', '.join(results)}).")
    return 0


def run_semver_checks(
    *, base_ref: str, pr_number: int | None = None,
    crates_override: list[str] | None = None, breaking_fragment_present: bool = False,
    dry_run: bool = False, root: Path = ROOT, release_script: Path = RELEASE_SCRIPT,
) -> int:
    """Discover touched publishable crates, run `cargo semver-checks`, and gate the result."""
    publish_order = parse_publish_order(release_script)
    baseline_rev = _git(["merge-base", base_ref, "HEAD"], root).stdout.strip()
    diff_out = _git(["diff", "--no-renames", "--name-only", f"{baseline_rev}...HEAD"], root).stdout
    paths = {line.replace("\\", "/") for line in diff_out.splitlines() if line.strip()}
    if crates_override is not None:
        unknown = [c for c in crates_override if c not in publish_order]
        if unknown:
            raise ValueError(f"Unknown/non-publishable crate(s): {', '.join(unknown)}")
        target_crates = [c for c in publish_order if c in set(crates_override)]
    else:
        target_crates = touched_publishable_crates(paths, publish_order)

    commands: list[tuple[str, list[str], list[str]]] = []
    for crate in target_crates:
        rev_path = f"{baseline_rev}:crates/{crate}/Cargo.toml"
        if _git(["cat-file", "-e", rev_path], root, False).returncode != 0:
            print(f"Skipping {crate}: did not exist at {baseline_rev[:12]} (new crate).")
        elif not (root / "crates" / crate / "Cargo.toml").is_file():
            print(f"Skipping {crate}: crates/{crate}/Cargo.toml missing in HEAD.")
        else:
            shared, cur_only, removed = discover_crate_features(crate, baseline_rev, root)
            commands.append((crate, build_semver_command(crate, baseline_rev, shared, cur_only), removed))
    if not commands or dry_run:
        if not commands:
            print("No existing publishable crates to check; skipping cargo-semver-checks.")
        for _, cmd, _ in commands:
            print("DRY RUN:", " ".join(cmd))
        return 0
    has_frag = breaking_fragment_present or has_breaking_fragment(paths, pr_number, root)
    results: dict[str, int] = {}
    for crate, cmd, removed in commands:
        print(f"==> Running: {' '.join(cmd)}", flush=True)
        try:
            rc = subprocess.run(cmd, cwd=root).returncode
        except FileNotFoundError:
            print("::error::`cargo` not found on PATH; install Rust/Cargo.", file=sys.stderr)
            rc = 127
        if removed:
            print(f"SemVer break in {crate}: removed Cargo feature(s): {', '.join(removed)}", file=sys.stderr)
        results[crate] = 100 if (removed and rc == 0) else rc
    return evaluate_results(results, breaking_fragment=has_frag, pr_number=pr_number)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run SemVer checks."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-ref", default="origin/main")
    ap.add_argument("--pr-number", type=int, default=None)
    ap.add_argument("--crates", nargs="+", dest="crates_override", default=None)
    ap.add_argument("--breaking-fragment-present", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    try:
        return run_semver_checks(**vars(ap.parse_args(argv)))
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
