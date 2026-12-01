---
name: kornia-workflow
description: Use before committing, opening a PR, or reproducing CI failures in kornia-rs. Choose checks for the files and behavior that changed.
---

# Checking a change

| Change | Local checks |
|---|---|
| Rust code, Cargo configuration or changes affecting the Rust build | `pixi run pr-check` (skills, formatting, Clippy, compilation and tests). Use `pixi run rust-test-package <crate>` while iterating. |
| Rust API docs or examples | Run the affected doctests with `cargo test --doc -p <crate>` or run the example you changed. |
| Python or C++ bindings, including changes to the Rust APIs they expose | Add `pixi run py-test` or `pixi run cpp-test` for the affected binding. |
| Prose, skills or contributor tooling only | Check affected instructions, commands and links. For skills run `pixi run skills-check`; for checker changes also run `python3 scripts/test_check_skills.py`. Exercise workflow or script behavior that changed. |
| Workspace dependency or version changes | Run `python3 scripts/check_version_pins.py` and `bash scripts/release_rust.sh --check`. |

For mixed changes, combine the relevant checks. Reproduce CI failures with the
job's command in `.github/workflows/`. Rust lint and test PR workflows target
`main` and have path filters. After retargeting a stacked PR, push and confirm
the expected jobs appear in `gh pr checks --json workflow,name,state`.

# Opening a PR

Link the issue, keep the diff focused, and run the [independent review](../kornia-code-review/SKILL.md)
against the PR base. Fill in `.github/pull_request_template.md` with the results
of the checks, any failures or untested paths, and the AI disclosure. Pass the
filled template to `gh pr create --body-file`. User-visible changes need a
fragment as described in `changelog.d/README.md`. Use Conventional Commits.
