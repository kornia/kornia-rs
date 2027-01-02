# Contributing to kornia-rs

Thank you for your interest in contributing! This document explains how to set up your environment, the coding standards we follow, and the checks you should run locally before opening a pull request.

This project is part of the Kornia ecosystem. Join the community on [Discord](https://discord.gg/HfnywwpBnD) to discuss features and get help.

## Policies and Guidelines

- **AI policy**: [AI_POLICY.md](AI_POLICY.md) is the org-wide Kornia AI policy (an identical copy of [kornia/.github](https://github.com/kornia/.github/blob/main/AI_POLICY.md); change it there). In short: a human submitter answers for every contribution and can explain it without a tool; disclose AI use in the PR template and with an `Assisted-by: <agent>:<model>` commit trailer (a tool-added `Co-Authored-By:` is also accepted); no AI on `good first issue`; AI-written code for `risk:high` work follows the model rule in section 2; bug reports need a human-reproduced minimal reproducer on current `main`; ask to be assigned to an issue, and wait until a core maintainer or their agent assigns it, before you work on it.

- **PR requirements** (every PR, AI-assisted or not; see [Pull Request](#pull-request)):
    - **Proof of verification**: PRs with functional changes include pasted local test logs (e.g., `pixi run rust-test` or `cargo test`), especially from first-time contributors. A PR with complex logic and no execution proof is flagged as **Unverified**.
    - **Linked issue**: Every PR links a GitHub issue opened before implementation (Discord can lead to one, not replace it). The issue must be assigned to you by a core maintainer or their agent; a PR that links no issue, or an issue not assigned to its author, is closed automatically ([AI_POLICY.md](AI_POLICY.md) section 6).
    - **Library reference**: Implementations are based on an existing library reference (Rust crates, OpenCV, existing Rust CV libraries), given in the PR description.
    - **Reuse**: Use existing `kornia-rs` utilities; write a new helper only when no equivalent exists.
    - **No ghost or redundant comments**: Comments describe code that exists and say why, not what (not "This function returns the input image").
    - **Error handling**: No `unwrap()` or `expect()` in library code (outside tests or where explicitly documented); use `Result<T, E>`.

- **Inactive PRs**: After 15 days without activity a PR gets the `stale` label (draft PRs are exempt). It is never closed for inactivity.

- **Transparency**: All discussions must be public.

We're all volunteers. These policies help us focus on high-impact work.

## Ways to Contribute

1. **Ask/Answer questions:**
   - [GitHub Discussions](https://github.com/kornia/kornia-rs/discussions)
   - [Discord](https://discord.gg/HfnywwpBnD)
   - Don't use GitHub issues for Q&A.

2. **Report bugs** via [GitHub issues](https://github.com/kornia/kornia-rs/issues):
   - Search for existing issues first.
   - Use the bug report template.
   - Include: clear description, reproduction steps, toolchain versions, and code sample.

3. **Fix bugs or add features:**
   - Check the work queues in [ROADMAP.md](ROADMAP.md) and the [help wanted issues with no assignee](https://github.com/kornia/kornia-rs/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+-is%3Ablocked+no%3Aassignee) for starting points.
   - Follow the [development setup](#developing-kornia-rs) below.
   - See [Pull Request](#pull-request) section for PR requirements.

4. **Donate resources:**
   - [Open Collective](https://opencollective.com/kornia)
   - [GitHub Sponsors](https://github.com/sponsors/kornia)

## Agents and maintainers

Agents and people follow the same rules. GitHub issues, their labels and their native
"blocked by" links are the single source of truth for what is open, assigned or blocked.
The goal and lanes live in [ROADMAP.md](ROADMAP.md). An agent works for a named human
submitter, who answers for every line ([AI_POLICY.md](AI_POLICY.md), sections 1 and 3).

### Find work

Open the work queues in [ROADMAP.md](ROADMAP.md) or search:

```bash
gh issue list --repo kornia/kornia-rs --search 'is:open label:"help wanted" label:agent-ready -is:blocked no:assignee'
gh issue list --repo kornia/kornia-rs --search 'is:open label:lane:imgproc label:"help wanted" -is:blocked no:assignee'
```

- `lane:*`: the roadmap lane (geometry, imgproc, io-bindings, gpu-ml, infra, upstream).
  `crate: <name>` gives the area.
- `help wanted`: open to contributors when the issue has no assignee; ask there to be assigned.
  It is the only open signal, with `good first issue` for newcomers.
- `risk:high`: delicate work (hot paths, SIMD/CUDA kernels, solvers, SLAM/VIO behaviour, public
  API, `unsafe`). On an issue: not open to ask for; a core maintainer assigns it by hand, as a
  rule to someone whose PRs already landed here. It never goes with `help wanted` or
  `good first issue`, which mark what newcomers can take: docs, tests, examples, tooling and
  small isolated fixes. On a PR: set from the changed paths, for a closer review. AI-written
  code for `risk:high` work follows the model rule in [AI_POLICY.md](AI_POLICY.md) section 2.
  Triage does not label core maintainers' PRs, so for them the rule applies whenever the PR is
  delicate work as defined above, labelled or not.
- `status:ready`: sorted and unblocked; on its own it does not open the issue to contributors.
- `status:blocked`: waits on the issues in its "blocked by" links (`is:blocked` in search).
- `status:in-progress`: on an issue, assigned; on a PR, a draft. On issues the assignment
  workflow keeps it: assigning replaces `triage`, `assignment:requested` and `status:ready`
  with it, and removing the last assignee turns it into `status:ready`. `status:blocked` and
  `status:needs-data` stay on an assigned issue and take its place.
- `assignment:requested`: someone asked to be assigned and their plan fell short of the
  rubric; it waits for a revised plan. Removed after 14 days if no one was assigned.
- `status:needs-data`: the decision needs benchmark or dataset runs; a maintainer runs or
  schedules them.
- `size:S/M/L`: under a day, a few days, a week or more.
- `agent-ready`: acceptance criteria and verify commands are written and no decision is
  pending, so an agent can start without asking about the spec (its submitter still asks to
  be assigned). It may carry `help wanted`; never on a `good first issue`
  ([AI_POLICY.md](AI_POLICY.md), section 5).
- `triage`: new; a maintainer sorts it. Not open for work yet.

New roadmap work uses the **Roadmap item** issue form. Record dependencies as native
"blocked by" links on the issue, not only in the text.

### Ask to be assigned and land

- Ask on the issue to be assigned, with a short plan, and wait until a core maintainer or
  their agent assigns it to you ([AI_POLICY.md](AI_POLICY.md) section 6). The agent assigns a
  request that meets the eligibility rules and the plan rubric in the
  [org CONTRIBUTING.md](https://github.com/kornia/.github/blob/main/CONTRIBUTING.md#ask-to-be-assigned):
  name the files or functions you will touch and the helpers you will reuse, the test (and for
  a speed claim the benchmark and machine) that proves it, the part of the issue you take, and
  any hardware the issue or a maintainer on it requires (for example ARM or a GPU for a
  kernel). A request that falls short gets one line naming what is
  missing; ask again with a better plan. Eligibility: a `help wanted` or `good first issue`
  issue with no assignee; you hold fewer than 2 open assignments and fewer than 3 open
  PRs; a `good first issue` only if you have no merged PR here. The first request that
  passes wins. Asking gives no right to the issue; no
  answer after 14 days means not now. `risk:high` issues are assigned in person. A core
  maintainer's own PR assigns its unassigned linked issues to them automatically. Then open a
  draft PR with `Closes #N` within 7 days, or the assignment lapses.
- An issue assigned only to core maintainers is reserved: its description starts with
  `**Reserved for maintainer**`, and it is not open for requests or outside PRs.
  Issues filed by core maintainers start reserved this way: the workflow assigns them to the filer. Only `help wanted` and `good first issue` issues with no assignee are open to ask for, and only while you hold fewer than 2 open assignments and 3 open PRs in the repository; a request for a taken or `risk:high` issue, or from someone at either limit, gets one automatic reply.
- A PR that links no issue, or an issue a core maintainer did not assign to its author, is
  closed automatically. It reopens when a core maintainer assigns the issue, or on an edit of
  the description after that. Do not open a second PR instead. A PR opened while its author already has 3 other open PRs in the repository is closed the same way; it reopens on an edit of the description once one of them is merged or closed. `Part of #N` counts only when the PR closes nothing. The core maintainers
  and the bot accounts listed in `.github/workflows/issue-assignment.yml` are exempt.
- Land as [Development Workflow](#development-workflow) and [Pull Request](#pull-request)
  say: the local checks for your change in `kornia-workflow` (`pixi run pr-check` for Rust; `pixi run skills-check` for docs/skills-only), a `kornia-code-review` self-review in a fresh session, the PR template
  with the AI disclosure, and a `changelog.d/` fragment or the `no-changelog` label.
- Performance changes carry before and after criterion numbers; name the reference and its
  contract (bit-exact, byte-exact or a tolerance) with a test.
- The `stale` label marks a quiet PR (drafts are exempt); it never closes it for inactivity.

### After you open a PR

A core maintainer's agent goes over open PRs regularly ([AI_POLICY.md](AI_POLICY.md),
section 3). Its posts end in `Posted on behalf of @<maintainer> by <Agent> (<model>).` It
reads the diff, and CI at your PR's head is the test signal. Only when CI lacks the hardware to
settle a claim or test delicate code, it may run one bench or test of your PR in a sandbox (no
network, no credentials, writes only to a throwaway directory) and quote the result.

- **Assignment gate.** If your PR was closed with a "Closed automatically" comment, ask on
  the issue to be assigned; the PR reopens when a core maintainer assigns the issue to you,
  or when you edit the description after that. Do not open a second PR instead.
- **Whose turn.** Every contributor PR carries one of `waiting:author` (a change request, failing
  check, conflict or unresolved thread is yours to fix), `waiting:maintainer` (we owe you
  an answer) or `status:in-progress` (draft; drafts are not reviewed). The PR triage workflow
  or a maintainer keeps these labels; contributors do not set them.
- **Review.** One line per problem, `path:line: problem. Fix: ...`, or a few lines when it
  is clean. A failing check gets one comment with its first error line.
- **Fix and push.** The next pass checks the earlier points and the lines you changed. It
  raises nothing new on unchanged code except a correctness bug. Nits never block.
- **Merge.** A PR is clean when its base is `main`, checks are green, and it has no
  conflicts, open change requests, unresolved threads or pending peer review request. A stacked
  PR waits until its base merges. The agent approves a clean PR and enables auto-merge. It does not approve a PR
  that loosens a CI, review or merge gate, edits AI_POLICY.md, CODEOWNERS or `.claude/`, or
  that its maintainer wrote, nor any PR when its maintainer's gates are closed. Those get the
  `ready-to-merge` label and a review request to another maintainer.
- **Limits.** After three agent change requests, a human maintainer takes over. A reply
  without a new commit gets at most one answer a day, only to a question, and bot comments
  get none. Your agent, if you use one, fixes or explains each finding once and does not
  reopen one a maintainer resolved.
- **Disagree?** Reply on the thread. A maintainer decides.

### Stop and ask

Comment on the issue and wait for a maintainer before you:

- break a public API, or change numerical output that users may depend on;
- add a dependency;
- decide a `status:needs-data` question, or anything the issue marks as open;
- need hardware you cannot run (CUDA GPU, Jetson): say what you could not verify;
- change skills, CI workflows or release automation beyond what `kornia-curation` requires
  for your change;
- do anything outside the issue's scope. Open a new issue for it instead.

# Developing kornia-rs

## Setup

1. **Fork** the [repository](https://github.com/kornia/kornia-rs/fork)

2. **Clone your fork** and add upstream:
   ```bash
   $ git clone git@github.com:<your Github username>/kornia-rs.git
   $ cd kornia-rs
   $ git remote add upstream https://github.com/kornia/kornia-rs.git
   ```

3. **Create a branch** (don't work on `main`):
   ```bash
   git checkout upstream/main -b feat/foo_feature
   # or
   git checkout upstream/main -b fix/bar_bug
   ```

4. **Development environment**

   We use [pixi](https://pixi.sh) for package and environment management.

   **Install Pixi:**

   ```bash
   # On Linux/macOS
   curl -fsSL https://pixi.sh/install.sh | bash

   # On Windows (PowerShell)
   irm https://pixi.sh/install.ps1 | iex

   # Or using conda/mamba
   conda install -c conda-forge pixi
   ```

   **Set up the development environment:**

   ```bash
   # Install all dependencies (default environment)
   pixi install

   # For development tools (includes additional dev dependencies)
   pixi install -e dev

   # For CUDA development (Linux only)
   pixi install -e cuda
   ```

   **Available tasks:**

   kornia-rs provides several tasks via pixi for common development workflows:

   ```bash
   # Rust development
   pixi run rust-check        # Check Rust compilation (all targets)
   pixi run rust-clippy       # Run clippy (all targets, warnings as errors)
   pixi run rust-fmt          # Format Rust code
   pixi run rust-fmt-check    # Check Rust formatting
   pixi run rust-lint         # Run all Rust lints (fmt + clippy + check)
   pixi run rust-test         # Run Rust tests
   pixi run rust-test-release # Run Rust tests (release mode)
   pixi run rust-clean        # Clean Rust build artifacts

   # Python bindings
   pixi run py-build          # Build kornia-py for development
   pixi run py-build-release  # Build kornia-py for release
   pixi run py-test           # Run pytest
   pixi run py-test-threaded  # Run pytest with free-threading (optimized build)
   pixi run py-clean          # Clean Python build artifacts

   # C++ bindings
   pixi run cpp-build         # Build C++ library (debug)
   pixi run cpp-build-release # Build C++ library (release)
   pixi run cpp-test          # Build and run C++ tests
   pixi run cpp-fmt           # Format C++ code
   pixi run cpp-clean         # Clean C++ build artifacts

   # CUDA development (requires cuda environment). `cuda` also needs the Rust
   # CUDA kernels' PTX; build it once, and after each kernel edit, with the
   # cuda-oxide toolchain (docs/cuda-oxide.md):
   scripts/cuda-oxide/install-toolchain.sh && . ~/.cargo/cuda-oxide/env.sh
   cargo run -p kornia-oxide-kernels --example build_ptx
   pixi run -e cuda rust-build-cuda  # Build Rust with CUDA support
   pixi run -e cuda rust-test-cuda   # Run Rust tests with CUDA support

   # Utilities
   pixi run fmt-all           # Format all code (Rust, TOML, C++)
   pixi run test-all          # Run all tests (Rust, Python, C++)
   pixi run clean-all         # Clean all build artifacts
   ```

   **Pre-commit hooks:**

   This repository uses `pre-commit` for code quality. Install it with:

   ```bash
   pipx install pre-commit  # or: pip install --user pre-commit
   pre-commit install
   ```

   The hooks include:
   - whitespace and EOF fixers
   - YAML validation
   - Rust formatting (`pre-commit-rust` fmt)

   Run manually with:
   ```bash
   pre-commit run -a
   ```

5. **Develop and test:**

   Create test cases for your code. Run tests with:
   ```bash
   # Run all Rust tests
   pixi run rust-test

   # Run tests for a specific package
   pixi run rust-test-package <package-name>

   # Run Python tests
   pixi run py-test

   # Run C++ tests
   pixi run cpp-test
   ```

# Coding Standards

- **Write small incremental changes:**
  - Commit small, logical changes
  - Write clear commit messages
  - Avoid large files

- **PR shape gates** (`.github/workflows/pr-shape.yml`, limits in `.github/pr-shape.json`) check
  every PR:
  - **size**: at most 400 changed lines, docs included, outside tests, fixtures, snapshots,
    changelog fragments and lockfiles; a wholly deleted file counts 0, and a file moved out of
    those paths counts whole. This is the ~400 of `kornia-code-review` §0 without its tests,
    so review can still ask why a PR with large tests is not split. Above the limit, split the
    work into stacked PRs, one concern each; the gate's report groups the changed lines by
    module as a starting point. A maintainer can accept a larger PR with `large-pr-ok`.
  - **deps**: no new external dependency in any `Cargo.toml` or `Cargo.toml.in` (every
    dependency table, `[patch]` and `[replace]`; path dependencies and `workspace = true`
    entries are skipped, the workspace table itself is checked). Version and rev bumps are
    fine; a new source (git URL or registry) for an existing name counts as new, and so do a
    submodule, a path dependency on a new crate in a path the size gate does not count, and any
    change to `.cargo/config`. Keep the footprint low and reuse what the workspace has; a
    maintainer approves a new dependency with `deps-approved` after it is discussed on the
    issue.
  - **bench**: a code change in library or binding sources (`crates/*/src`,
    `crates/*/device/src`, `kornia-py/src`, `kornia-py/python/kornia_rs`, `kornia-cpp/src` and
    `include`; tests and `.pyi` stubs excluded; only comments and blank lines are not code)
    changes a bench of each package with changed code (`benches/`, `kornia-py/benchmarks/`), or
    puts before/after `cargo bench` numbers with units (at least two) under `## Benchmarks` in
    the PR body. A maintainer can waive it with `no-bench-needed`.
  - The gates run as `pull_request_target`: the workflow file comes from the PR's base branch,
    the script and config from the default branch, so no PR can change its own gate; no code
    from the PR runs.

- **Add tests:**
  - Write unit tests for each functionality (in `#[cfg(test)]` modules)
  - Add integration tests where appropriate
  - Keep tests deterministic and focused
  - Test error cases and edge conditions

- **Formatting:**
  - Use `rustfmt` for formatting (run with `pixi run rust-fmt` or `cargo fmt --all`)
  - Follow Rust conventions and style guide

- **Linting:**
  - Use `clippy` with warnings denied. CI and local checks should pass:
    - `pixi run rust-clippy` (workspace, all targets, all features, `-D warnings`)
  - Address all clippy warnings before submitting PRs

- **Edition and MSRV:**
  - Rust edition 2024
  - Minimum supported Rust version (MSRV): 1.95 (as declared in the workspace `Cargo.toml`)

- **Error handling:**
  - Prefer `Result<T, E>` with descriptive error types (e.g., via `thiserror`)
  - Avoid `.unwrap()`/`.expect()` in library code (except in tests or where explicitly documented)
  - Use `?` operator for error propagation where appropriate
  - See [Best Practices](#best-practices) for more detailed error handling guidance

# Best Practices

This section provides comprehensive guidance for contributing to kornia-rs, with a focus on Rust best practices, performance, and maintainability.

## Before You Start

1. **Open an issue first**: Every PR needs a linked GitHub issue opened before implementation (discuss in Discord first if you like) (see [Policies and Guidelines](#policies-and-guidelines)). This ensures your work aligns with project goals and avoids duplicate effort. Ask there to be assigned and wait until a core maintainer or their agent assigns it to you.

2. **Start Small**: If you're new to the project, start with small bug fixes or documentation improvements to familiarize yourself with the codebase and contribution process.

3. **Understand the Codebase**: Take time to explore existing code patterns, architecture, and conventions before implementing new features.

4. **Review Existing Utilities**: Before implementing new functionality, search the codebase for existing utilities in `kornia-rs` crates. This is the reuse requirement in [Policies and Guidelines](#policies-and-guidelines).

## Development Workflow

0. **Read the Skills First**: Project skills in [`.claude/skills/`](.claude/skills) (architecture, workflow, coding style, API design, code review, curation, SIMD, CUDA kernels, bindings) are mandatory reading for contributors and AI agents. Start with `kornia-arch` and `kornia-workflow`; see [AGENTS.md](AGENTS.md#required-skills). `skills_check.yml` checks their structure and the facts they restate; it does not check that they were applied.

1. **Keep PRs Focused**: Each PR should address a single concern. If you're working on multiple features, create separate PRs for each.

2. **Test Locally First**: Run the checks for your change in [`kornia-workflow`](.claude/skills/kornia-workflow/SKILL.md) before submitting (see [Pull Request](#pull-request) for requirements):
   ```bash
   pixi run pr-check     # Rust changes: skills + fmt-check + clippy + check + tests
   pixi run skills-check # Docs/skills-only changes (+ python3 scripts/test_check_skills.py if checker changed)
   ```
   Then run the `kornia-code-review` skill on your diff (`git diff main...HEAD`) in a fresh session or a subagent with no authoring context (not a fork) and paste its output in the PR's **Self-review** section (required: the PR check fails without it). Reviewers may ask you about specific lines.

3. **Add a Changelog Fragment**: For a user-visible change, add `changelog.d/<PR>.<type>.md` (`breaking`, `added`, `perf`, `fixed`) as described in [`changelog.d/README.md`](changelog.d/README.md). Do not edit `CHANGELOG.md`; releases assemble it. Internal-only PRs say so and get the `no-changelog` label.

4. **Update Documentation**: When adding new features or changing behavior, update rustdoc comments for public APIs (see [Coding Standards](#coding-standards) and [Rust-Specific Best Practices](#rust-specific-best-practices) for documentation guidelines).

5. **Follow Rust Idioms**:
   - Use pattern matching effectively (`match`, `if let`, `while let`)
   - Prefer composition over inheritance
   - Use `Option` and `Result` types appropriately
   - Prefer iterator chains over manual loops where idiomatic

## Code Quality

1. **Ownership and Performance**:
   - Prefer borrowing (`&T`, `&mut T`) over owned values; use `&[T]` over `Vec<T>` in parameters when ownership isn't needed
   - Avoid unnecessary allocations and clones (especially for large data structures like images and tensors)
   - Use `Cow<T>` for conditional cloning scenarios
   - Consider zero-copy operations (references, slices, views)
   - Use `Arc<T>` or `Rc<T>` only when shared ownership is truly needed
   - Prefer `&str` over `String` in function parameters
   - Profile before optimizing (use `cargo bench` and profiling tools)
   - Consider SIMD optimizations for numerical computations when available
   - Use appropriate data structures (e.g., `HashMap` vs `BTreeMap` based on access patterns)

2. **Code Clarity**:
   - Use descriptive variable and function names that convey intent
   - Keep functions focused and single-purpose
   - Prefer clear code over comments; when comments are needed, explain "why" not "what"
   - Avoid over-engineering; start simple and refactor when needed

3. **Memory Safety**:
   - Avoid `unsafe` code unless absolutely necessary
   - If using `unsafe`, document why it's safe with `// SAFETY:` comments
   - Prefer safe abstractions over raw pointers
   - Use `MaybeUninit` for uninitialized memory when needed

## Testing Best Practices

- Write tests for happy paths, error cases, edge conditions, boundary conditions, and integration scenarios
- Keep unit tests in `#[cfg(test)]` modules close to the code they test (see [Coding Standards](#coding-standards) for test structure)
- Create integration tests in `tests/` directory
- Make tests deterministic, fast, and independent
- Use descriptive test names; consider property-based testing (`proptest`) for numerical algorithms

## Review Process

- Review your own PR first: check for typos/formatting, verify tests pass, ensure documentation is updated, and check the PR requirements in [Policies and Guidelines](#policies-and-guidelines)
- Respond promptly to review feedback
- Be open to feedback and explain your decisions when questioned
- See [Pull Request](#pull-request) section for review requirements

## AI-Assisted Development

- Understand every line of code you submit; you must be able to explain it during review (see [AI Policy](AI_POLICY.md))
- Review AI output thoroughly: check for unnecessary complexity, verify it follows project conventions, ensure it uses existing utilities, and test it
- Be transparent in PR descriptions about what was AI-assisted and what you manually reviewed (see [Pull Request](#pull-request) for AI Usage Disclosure requirements)

## Communication

- Write clear, concise PR descriptions (see [Pull Request](#pull-request) for requirements)
- Always link to related issues or discussions in your PR description
- Ask questions in Discord or PR comments if unsure; it's better to clarify early than to rework later

## Rust-Specific Best Practices

1. **Error Handling**:
   - Use `Result<T, E>` with descriptive error types (prefer `thiserror` for library code)
   - Use `?` operator for error propagation
   - Avoid `unwrap()` and `expect()` in library code (except in tests or where explicitly documented)
   - Provide context in error messages; consider error conversion with `From` trait implementations

2. **Type Safety**:
   - Use newtype patterns for domain-specific types (e.g., `Image`, `Tensor`)
   - Leverage Rust's type system to prevent invalid states
   - Prefer enums over boolean flags for state representation

3. **Documentation**:
   - Document all public APIs with rustdoc comments (`///`)
   - Include examples, document panics/errors/safety requirements, and performance characteristics when relevant

4. **Dependencies**:
   - Minimize dependencies; prefer standard library when possible
   - Use feature flags for optional dependencies
   - Document why each dependency is needed
   - Keep dependency versions up to date (within MSRV constraints)

# Pull Request

## Issue Workflow

**Before submitting a PR:**

1. **Open or find an issue**: Every PR links an issue. If none exists, open one with the bug report or feature request template.
2. **Ask to be assigned**: Comment on the issue with a short plan (see [Ask to be assigned and land](#ask-to-be-assigned-and-land)) and wait until a core maintainer or their agent assigns it to you ([AI_POLICY.md](AI_POLICY.md) section 6). A PR that links no issue, or an issue a core maintainer did not assign to its author, is closed automatically.

The automated PR validation checks that an issue is linked and that the Self-review is a real `kornia-code-review` run, but it cannot check that the run was in a fresh session; reviewers do.

**Requirements:**
- Link PR to an issue (use "Closes #123" or "Fixes #123")
- Pass the local checks for your change before submission (see [`kornia-workflow`](.claude/skills/kornia-workflow/SKILL.md))
- For first time contributors, provide proof of local test execution in the PR description
- Meet the PR requirements in [Policies and Guidelines](#policies-and-guidelines): reuse existing utilities, `Result<T, E>` error handling, test logs, linked issue, library reference
- Follow [AI_POLICY.md](AI_POLICY.md): be able to explain all submitted code, and fill in the AI usage disclosure
- Inactive PRs (>15 days) get the `stale` label (draft PRs are exempt); they are not closed automatically
- Transparency: Keep discussions public

**Code review:**
- Copilot reviews the PR against the coding standards and the linked issue. AI review is advisory; it judges the change, not whether AI was used.
- Code is reviewed by maintainers (code owners in CODEOWNERS), who decide on the quality of the PR. Unless you are a maintainer, please do not post reviews or approvals on other contributors' pull requests; if you found a problem in one, describe it on the linked issue instead. The only exception is one `Peer review:` comment when a core maintainer or their agent asks you by name on that PR (next point).
- **Peer review, on request.** When the first review of a `risk:high` PR leaves nothing open, a core maintainer or their agent may tag one or two people, usually an active contributor and a maintainer, for a short second look before the approval. The agent waits up to 24 hours for an answer; answering is optional.
  - Answer in one comment that starts with `Peer review:`: at most 5 points, real bugs only, one line each. If you found nothing, name the functions, invariants or tests you checked.
  - If you use AI, use a top-tier model at high effort with the `kornia-code-review` skill. Start it yourself, verify each finding, be able to explain it, and end the comment with the line from [AI_POLICY.md](AI_POLICY.md) section 2.
  - The comment is advice: it carries no approval and blocks nothing, and the author acts on a point only once a maintainer confirms it. A tagged maintainer keeps their normal review rights.
- The project owners have the final say on whether the PR is accepted or not.

**Note:** Tickets may be closed during cleanup. Feel free to reopen if you plan to finish the work.

**CI checks:**
- All tests pass (Rust, Python, C++ as applicable)
- Code formatting (rustfmt, clang-format)
- Linting (clippy with `-D warnings`)
- Documentation builds successfully (`cargo doc`)
- Pre-commit hooks pass

Fix any failing checks before your PR will be considered.

## Git and PR workflow

- Create feature branches from `main` and open PRs against `main`.
- Keep PRs focused and small when possible (see [Best Practices](#best-practices)); include tests and documentation updates.
- Ensure the local checks for your change pass before pushing (see [`kornia-workflow`](.claude/skills/kornia-workflow/SKILL.md)):
  - `pre-commit run -a`
  - Rust changes: `pixi run pr-check` (and `pixi run test-all` for all features if relevant)
  - Docs/skills-only changes: `pixi run skills-check`
- Commit style: conventional commits are recommended (e.g., `feat:`, `fix:`, `docs:`). This helps with changelog and release notes.

## Cross-compilation

We configure `cross` via `Cross.toml` with Dockerfiles for targets:
- `x86_64-unknown-linux-gnu` → `devel-x86_64.Dockerfile`
- `aarch64-unknown-linux-gnu` → `devel-aarch64.Dockerfile`
- `i686-unknown-linux-gnu` → `devel-i686.Dockerfile`

You can build or test for a target with `cross` (install via `cargo install cross`):

```bash
cross build --target x86_64-unknown-linux-gnu
cross test  --target x86_64-unknown-linux-gnu
```

Or use pixi tasks for cross-compilation:

```bash
pixi run rust-cross-build-aarch64
pixi run rust-cross-test-aarch64
```

## Versioning and workspace changes

- The workspace uses a shared version in the root `Cargo.toml` and each crate carries its own version.
- When bumping versions, ensure:
  - The workspace package version is updated
  - Each published crate version is updated
  - Intra-workspace dependency versions are aligned (see `[workspace.dependencies]` with pinned versions)

## Release (maintainers)

Three things publish independently:

1. **Rust crates → crates.io** — via `scripts/release_rust.sh` (or the `Rust Release` GitHub Actions workflow).
2. **Python wheel `kornia-rs` → PyPI** — via the `Python Release` workflow (`.github/workflows/python_release.yml`).
3. **GitHub release with binaries / changelog** — created manually after both of the above succeed.

These are independent: a PyPI publish doesn't push to crates.io, and vice versa. Pick the steps relevant to what you're releasing.

### Versioning

The workspace uses a shared version in the root `Cargo.toml` and every workspace member inherits it via `version = { workspace = true }`. When bumping:

- Update `[workspace.package].version` in root `Cargo.toml`
- Update each version pin in `[workspace.dependencies]` (e.g. `kornia-image = { path = "...", version = "X.Y.Z" }`)
- Run `cargo check` to refresh `Cargo.lock`
- Run `pixi run toml-fmt`

### Publishing to crates.io

The script `scripts/release_rust.sh` publishes the workspace's Rust crates **in topological order** (deps first), sleeping between steps so the crates.io index has time to propagate.

Default mode is `plan` — prints what would be published and dry-runs the tier-0 leaf crates. (Cargo can't dry-run a workspace crate whose deps aren't already on crates.io, so dependent crates are validated by the actual publish.)

```bash
# Local: preview what would publish
./scripts/release_rust.sh

# Local: actually publish (requires CARGO_REGISTRY_TOKEN or `cargo login`)
CARGO_REGISTRY_TOKEN=cio_xxx ./scripts/release_rust.sh --execute

# CI: trigger the `Rust Release` workflow from the Actions tab.
# It requires typing "publish" in the confirmation field, and reads
# CARGO_REGISTRY_TOKEN from the repo secrets.
```

#### Setup: crates.io token (one-time)

1. Generate a token at <https://crates.io/settings/tokens> with `publish-update` scope.
2. Add it as a repo secret named `CARGO_REGISTRY_TOKEN` (Settings → Secrets and variables → Actions).

#### Crates currently published

The crates in `PUBLISH_ORDER` in `scripts/release_rust.sh`, in that order.

#### Crates intentionally skipped

- `kornia` — the umbrella crate. Its dependencies are all published; `scripts/check_skills.py` and `scripts/semver_checks.py` need support for it first. It goes last in the order.
- `kornia-vlm` — pulls in `candle`, `tokio`, `hf-hub`; heavy publish surface.

To add one back, append the crate to `PUBLISH_ORDER` in `scripts/release_rust.sh` (and remove `publish = false` from `kornia-vlm`). A published crate must not depend on a skipped one.

### Publishing the Python wheel

1. **Run `Python Release Validation` first** on the commit you will release. In the Actions tab, choose Run workflow and select `full`. Validation uses the same wheel and source distribution builds as the release (`.github/workflows/python_wheels.yml`) and has no publish job.

   - `minimal` (the default) checks Python 3.12. `full` builds the entire release matrix and also smoke-tests Python 3.15 and 3.15t on Linux x86-64 and ARM64, Apple Silicon and Windows x64. These tests check the wheel tags and metadata and install the wheel in a clean virtual environment. The 3.15t check verifies that importing the extension leaves the GIL disabled.
   - Linux, macOS and Windows x64 each start their smoke tests when their own build matrix succeeds. Architectures and Python versions in the same matrix wait for one another. Windows ARM64 checks each wheel during its build. The source distribution has its own `twine check` and clean installation test as soon as the archive is built.
   - Validation also runs on PRs that touch the wheel workflows, `.cargo/config.toml`, `kornia-py/`, `scripts/cuda-oxide/`, `crates/kornia-oxide-kernels/`, `.github/actions/cuda-oxide-ptx/`, or the imgproc and tensor manifests. Add the `ci:wheels-full` label to run the full matrix on a PR.

2. When it is green, trigger the `Python Release` workflow (`.github/workflows/python_release.yml`) from the Actions tab. It builds wheels for Linux / macOS / Windows × Python 3.9–3.15, including 3.14t and 3.15t, plus the sdist and uploads them to PyPI using the `PYPI_PASSWORD` secret.

Build changes go in `python_wheels.yml`, never in the release or validation workflow, so the validation keeps testing what ships.

## Python bindings (`kornia-py`)

- Build wheels: `pixi run py-build`
- Run tests: `pixi run py-test`
- See `kornia-py/README.md` for additional details

## Development containers

The repository includes a devcontainer configuration (see README) for a reproducible environment.

## Reporting issues

Please include:
- OS and toolchain versions (`rustc -V`, `cargo -V`)
- Reproduction steps and minimal code
- Backtraces or logs as applicable

# License

Licensed under Apache-2.0. By contributing, you agree that your contributions will be licensed under the same license.
