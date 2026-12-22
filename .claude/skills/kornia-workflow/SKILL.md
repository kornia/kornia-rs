---
name: kornia-workflow
description: Use before committing, opening a PR, or debugging CI in kornia-rs — the CI-aligned pixi/cargo commands for format, lint, test, Python and C++ bindings, plus the PR requirements (linked issue, test logs, AI disclosure). Trigger on "run tests", "lint", "before PR", "CI failed".
---

# kornia-rs build / test workflow

All commands are mirrored in CI. Run them through `pixi` (preferred) so the
toolchain matches CI.

## Pre-PR local checks

Pick the checks that match the files and behavior you changed (combine rows for mixed changes):

| Change | Local checks |
|---|---|
| Rust code or Rust build inputs (the `rust_lint` and `rust_test` path filters in `.github/workflows/ci.yml`: `crates/**` code, `Cargo.toml`, `Cargo.lock`, `pixi.toml`, `.cargo/config.toml`, `scripts/cuda-oxide/**`, `.github/actions/cuda-oxide-ptx/**`, `.github/actions/setup-rust-cache/**`, and those workflow files) | `pixi run pr-check` (`skills-check` + `rust-fmt-check` + `rust-clippy` + `rust-check` + `rust-test`). Use `pixi run rust-test-package <crate>` while iterating. |
| Doc comments, `crates/kornia/README.md`, or `examples/**` (without library code or Rust build inputs from row 1) | Replaces `pixi run pr-check`: run `cargo test --doc -p <crate>` for each affected crate (`crates/kornia/README.md` → `cargo test --doc -p kornia`), build and run each changed example (and `cargo test -p <example>` if it has unit tests), plus `pixi run rust-fmt-check` and `pixi run rust-clippy` for `.rs` edits. If row 1 also matches, run `pixi run pr-check`. |
| Python or C++ bindings (or Rust APIs they expose) | Add `pixi run py-test` (builds with maturin first) or `pixi run cpp-test` (`cpp-fmt-check` for C++ formatting). |
| Skills, checkers, workflows, or contributor scripts | Add `pixi run skills-check` (and `python3 scripts/test_check_skills.py` when changing the skills checker); exercise any changed workflow or script and run its test if one exists. |
| Docs only (none of the rows above changed) | `pixi run skills-check`. |
| Edition, `rustfmt.toml` or `.pre-commit-config.yaml` changes | Add `pre-commit run --all-files` with the rustfmt that `.github/workflows/lint.yml` pins (its `fmt` hook runs cargo fmt differently from `pixi run rust-fmt-check`), and probe a changed hook with a defect in each kind of file it covered, including files outside the cargo workspace (`crates/kornia-oxide-kernels/device/`). |
| Workspace dependency or version changes | Add `python3 scripts/check_version_pins.py` and `bash scripts/release_rust.sh --check` (also pre-commit hooks). Check advisories for new dependencies (`security_audit.yml` runs in CI). A `Cargo.lock` change must still build on the root `rust-version`: run the `cargo check --locked` commands of the `Check - MSRV` job in `.github/workflows/rust_lint.yml` with `$(dirname "$(rustup which --toolchain <rust-version> cargo)")` first on `PATH` after `eval "$(pixi shell-hook)"` (or `cargo +<rust-version>` outside pixi when system libraries are installed; pixi's cargo is not the rustup proxy). |

`pixi run pr-check` on Apple-silicon macOS compiles no `v4l`, `cuda` or x86_64
code; a lint- or edition-driven rewrite also runs the `cuda-feature-check`
clippy commands of `.github/workflows/rust_lint.yml` (the kornia-tensor, -image,
-imgproc and -3d ones build on macOS), clippy `--target x86_64-apple-darwin`,
and a grep of `crates/kornia-io/src/v4l/` (Linux only).

Then self-review: run `kornia-code-review` in a fresh session or
a subagent with no authoring context (not a fork) on
`git diff main...HEAD`, fix what it finds, and paste its final output (with
`Verdict:` and `Skill gaps:`) in the PR's **Self-review** section;
`pr-validation.yml` fails while it is empty.
Be ready to explain any line when a reviewer asks.

Commands:

```bash
pixi run pr-check                     # skills-check + rust-fmt-check + rust-clippy + rust-check + rust-test
pixi run skills-check                 # validate .claude/skills (scripts/check_skills.py)
pixi run rust-fmt-check               # cargo fmt --all -- --check
pixi run rust-clippy                  # clippy --workspace --no-deps --all-targets --features ci -D warnings
pixi run rust-test                    # cargo test --features ci,kornia-algebra/approx
pixi run rust-test-package <crate>    # single crate (cargo test -p)
cargo test --doc -p <crate>           # doctests for public docs
```

Without pixi: `python3 scripts/check_skills.py` (stdlib only), `cargo test --features ci,kornia-algebra/approx`, `cargo test -p kornia-imgproc`,
`cargo clippy --workspace --no-deps --all-targets --features ci -- -D warnings`. For Python bindings without pixi (requires `uv`, `maturin`, `pytest`), run `maturin develop --uv -m Cargo.toml --extras dev && python -m pytest` from `kornia-py/`.

## PR rules (checked in review; `pr-validation.yml` fails on a missing Self-review and warns on missing fields)

1. Start the PR body from `.github/pull_request_template.md` and fill every
   section (`gh pr create --body-file`; `--body` text skips the template).
   Linked issue: `Fixes #123` / `Closes #123`; the issue must be assigned to
   you by a core maintainer first, or `.github/workflows/issue-assignment.yml`
   closes the PR.
2. Small, one concern, only what the issue asks. Out-of-scope hunks block
   review (`kornia-code-review`); split them into their own PRs.
3. Paste the commands you actually ran and their output, including failures
   and what you did not run.
4. Fill in the AI usage disclosure (see `AI_POLICY.md`): agent + version,
   model, effort level, skills applied, and which part a human did. You are
   the sole responsible author of every line. Commits with AI-written content
   carry `Assisted-by: <agent>:<model>` (a tool-added `Co-Authored-By:` counts).
   On `risk:high` work, follow the model rule in `AI_POLICY.md` section 2.
5. Perf-sensitive change ⇒ before/after bench numbers (`kornia-code-review`).
6. Changed a fact the skills describe, hit a non-obvious trap, or found something
   reusable (a helper, a measured number, a pattern) ⇒ one line in the owning
   skill (`kornia-curation` §1, §3).
   User-visible change ⇒ add `changelog.d/<PR>.<type>.md` (see
   `changelog.d/README.md`); never edit `CHANGELOG.md` outside a release PR.
7. When porting an algorithm, name the library implementation (OpenCV, a
   Rust crate) in the PR description. The rustdoc states deliberate choices
   in kornia's own terms (e.g. "strict maxima"), without naming the library.
8. Conventional Commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
9. New/changed public API needs doc comments; bug fixes need a regression test.
10. An agent posting a comment or review on someone's behalf ends it with
    `Posted on behalf of @<handle> by <Agent> (<actual model>).` (not
    `Co-Authored-By:`). The PR body is never committed (`/PR.md` is ignored),
    and neither are agent specs, plans or handoffs (see AGENTS.md › Commit Style).

## Answering a review

The reviewer, often another agent, sees only the PR, so put the state there:

1. Fix or explain each blocking finding once, in one comment, by its number:
   `B1: fixed in <sha>, <test that fails without it>` or
   `B2: not changed, <reason>`. Name the head SHA the comment describes.
2. Update every part of the PR body the push made stale: test output,
   benchmarks, disclosure. Re-run the self-review in a fresh session when
   library code changed.
3. Resolve the threads you fixed. The `waiting:author` label stays while a
   thread is unresolved, a required check fails or the branch has conflicts,
   and after a change request until a new commit (not a merge of `main`) or a
   re-requested review; a reply does not clear it. When you only explain a finding, re-request the
   review; never push an empty commit.
4. Agents get three change-request rounds, then a person decides
   (`AI_POLICY.md` section 3). Before pushing a fix, look for the same mistake
   in the rest of the diff.

## Debugging CI

Reproduce with the exact job command from `.github/workflows/rust_lint.yml`
or `rust_test.yml`. Clippy warnings are errors.

Pull requests run CI through `.github/workflows/ci.yml`: it calls the other
workflows, skips the ones whose path filter misses the diff, and its `ci-ok` job
aggregates them into one check for branch protection to require. Changelog and
PR Validation run outside it; require them by name. A new workflow that
should gate merges goes in `ci.yml`: `workflow_call:` in place of its
`pull_request:` trigger, a job that `uses:` it, and an entry in `ci-ok`'s
`needs:`. If path-gated, it also needs a filter in the `changes` job, an `if:`
on that output, and an entry in `allowed-skips` (or `ci-ok` fails on every PR
the filter misses). Never give it its own path-filtered `pull_request:`
trigger: a required check that never starts blocks the merge.

A stacked PR gets no test or lint CI: `ci.yml` filters on `branches: main`,
and retargeting alone does not start it (no `edited` trigger). Push after
retargeting, then check that `gh pr checks --json workflow,name,state` shows
`ci-ok` and that the jobs whose filters match the diff are not skipped; piped
plain output omits workflow names.
