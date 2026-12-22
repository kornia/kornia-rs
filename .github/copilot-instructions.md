# Kornia-rs Repository Instructions

This file provides instructions for GitHub Copilot when working with code in this repository.

## Skills

Before any task, read the relevant skill in [`.claude/skills/`](../.claude/skills) (see the table in [AGENTS.md](../AGENTS.md#required-skills)). Before opening a PR, self-review in a fresh session or a subagent with no authoring context (not a fork) with `kornia-code-review` and paste its output in the Self-review section of `.github/pull_request_template.md`, which the PR body must follow. When reviewing, follow `kornia-code-review` (out-of-scope changes and missing benchmarks are blocking). When a change touches a fact the skills describe, follow `kornia-curation`. Choose pre-PR checks by change type in `kornia-workflow` (`pixi run pr-check` for Rust; `pixi run skills-check` for docs/skills-only).

## Coding Standards

Follow the coding standards and best practices defined in [CONTRIBUTING.md](../CONTRIBUTING.md#coding-standards).

## AI Policy

All contributions follow [AI_POLICY.md](../AI_POLICY.md), the org-wide Kornia AI policy: a human submitter answers for every line, disclosure belongs to the author in the PR template, and AI review is advisory.

## Instructions for Reviewers

Follow the [`kornia-code-review`](../.claude/skills/kornia-code-review/SKILL.md) skill. Do not speculate about whether or how AI was used; judge the change. Exceptions, read from the disclosure: the model rule for `risk:high` work (AI_POLICY.md section 2) and no AI tools used to solve a `good first issue` (section 5).

## Key Guidelines

- **Code style**: Follow Rust conventions, use rustfmt for formatting, and clippy for linting. Edition 2024, MSRV 1.89.
- **Type system**: Leverage Rust's type system for safety. Use clear, descriptive types. Avoid unnecessary type annotations where inference is clear.
- **Documentation**: Follow rustdoc guidelines (`///` for public items, `//!` for crate-level docs) and match the existing codebase style. See [CONTRIBUTING.md](../CONTRIBUTING.md#coding-standards) for details.
- **Testing**: Write unit tests (in `#[cfg(test)]` modules) and integration tests. Keep tests deterministic and focused.
- **Error handling**: Prefer `Result<T, E>` with descriptive error types (e.g., via `thiserror`). Avoid `.unwrap()`/`.expect()` in library code.
- **Dependencies**: Follow Rust dependency guidelines. Be mindful of transitive dependencies and their impact on build times and binary size.
- **Use kornia-rs**: Always prefer `kornia-rs` utilities over reinventing functionality

## Running Checks

```bash
pixi run rust-lint      # Format, clippy, and check
pixi run rust-fmt        # Format Rust code
pixi run rust-clippy     # Run clippy linting
pixi run rust-test        # Run Rust tests
pixi run rust-check      # Check Rust compilation
```

For Python bindings:

```bash
pixi run py-build        # Build Python bindings
pixi run py-test         # Test Python bindings
```

## Review Checklist

When reviewing code changes, verify:

- Code follows guidelines in [CONTRIBUTING.md](../CONTRIBUTING.md)
- Code meets the PR requirements in [CONTRIBUTING.md](../CONTRIBUTING.md#policies-and-guidelines)
- Tests are included for new functionality
- Applicable checks from `kornia-workflow` pass (`pixi run pr-check` for Rust changes)
- PR includes proof of local test execution (test logs)
- Code uses `kornia-rs` utilities instead of reinventing existing functionality
- Error handling uses `Result<T, E>` appropriately
- No `.unwrap()` or `.expect()` in library code (except in tests or where explicitly documented)
- Comments are written in English, describe code that exists, and say why rather than what
- Do not speculate about whether AI was used; judge the change (exceptions under Instructions for Reviewers)

## PR-Issue Alignment Review

When reviewing pull requests, ensure strict alignment with the linked issue:

1. **Issue Link Verification**:
   - Verify the PR description contains a valid issue reference (e.g., "Fixes #123" or "Closes #123")
   - Confirm the linked issue exists and is open (or was open when the PR was created)

2. **Self-review**: Start from the author's pasted fresh-session `kornia-code-review` output; check its findings against the diff rather than repeating the review.

3. **Scope Matching**:
   - **Critical**: Verify that the PR implementation strictly matches what the issue describes
   - The PR should not include changes beyond the scope of the linked issue
   - If the PR includes additional features or changes not mentioned in the issue, request that those be split into separate issues/PRs
   - Compare the PR description, code changes, and tests against the issue description to ensure alignment

4. **Issue fit**: If the linked issue does not fit the project's direction, say so. The linked issue must be assigned to the PR author by a core maintainer or their agent (AI_POLICY.md section 6).

**Reviewer Action**: If the PR does not match the issue scope or requirements, clearly explain the mismatch and request that the PR be updated to strictly align with the issue, or that additional changes be moved to separate issues/PRs.
