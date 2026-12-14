---
name: kornia-coding-style
description: Use when writing or reviewing Rust in kornia-rs — naming (<output>_from_<input>), error handling with thiserror, no unwrap/expect in library code, rustdoc, SAFETY comments, named constants, test layout. Trigger on any Rust edit under crates/.
---

# kornia-rs coding style

Run `pixi run rust-lint` before committing Rust changes. See `kornia-workflow`
for the workspace checks and CI features.

- Use `snake_case` functions and variables and `PascalCase` types. Name
  conversions `<output>_from_<input>`. Metadata APIs use `*_layout`. Prefer domain-specific names.
- Library crates use contextual `thiserror` errors. No `unwrap()`, `expect()`,
  or `panic!()` in library code; propagate failures with `?`.
- Each crate has `//!` documentation. Use English comments to explain invariants
  and rationale. Keep AI and prompt commentary out of the source.
- Public items have rustdoc. Document non-obvious arguments and return values,
  `# Errors` for fallible APIs, and `# Panics` where relevant. Non-trivial
  public APIs have a compilable example.
- Docs and comments (rustdoc, `//!`, `//` comments in code and tests, Python
  docstrings, changelog fragments) say what the code computes in kornia's own
  terms. They never name OpenCV, `cv2` or another library, and make no parity
  claims against one: kornia is not a copy. Third-party libraries appear only
  in benchmarks and the PR description (how reference values were generated,
  bench comparisons). This applies to text a PR adds or edits; older mentions
  on main stay until someone rewrites that text. Exception: an API whose name
  and contract is compatibility with a library (e.g. `resize_opencv_u8`) may
  name it in its own docs. Identifiers are not covered, but new test names
  describe behaviour (`matches_reference`, not `matches_opencv`).
- Doctests compile into one binary per crate (edition 2024). Some build on
  their own, for example a `compile_fail` doctest or one with a
  `#[global_allocator]` or a non-lint crate attribute (`#![recursion_limit]`);
  `cargo test --doc -p <crate>` prints `merged doctests compilation took` when
  doctests merge.
- Every `unsafe` block has a preceding `// SAFETY:` comment that establishes
  its soundness. Prefer safe abstractions where they fit. In a new `unsafe fn`,
  wrap each unsafe operation in its own `unsafe {}` block; the packages'
  `unsafe_op_in_unsafe_fn = "allow"` only keeps the existing bodies building
  (#1498).
- Use named `const`s for repeated or non-obvious values. Choose iterators or
  indexed loops for clarity and measured kernel performance. Use `Option` for
  absence of one value and collections for zero-or-more results.
- Borrow rather than clone and use preallocated outputs in hot paths.
- Reuse existing kornia-rs utilities. Search across crates by operation and
  signature as described in [kornia-code-review §0b](../kornia-code-review/SKILL.md#0b-reuse-duplication-and-novelty-library-code).
- Keep new dependencies minimal and consider their build time and binary size.
- Match on enums for closed alternatives.
- Keep tests focused and deterministic in `#[cfg(test)]` modules.
