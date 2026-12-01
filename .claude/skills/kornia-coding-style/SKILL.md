---
name: kornia-coding-style
description: Use when writing or reviewing Rust under crates/ in kornia-rs. Covers project-specific names, errors, documentation, safety, and tests.
---

# kornia-rs coding style

Run formatting and clippy appropriate to the changed crate before committing.

- Use `snake_case` functions and variables and `PascalCase` types. Name
  conversions `<output>_from_<input>`. Metadata APIs use `*_layout`. Prefer domain-specific names.
- Library crates use contextual `thiserror` errors. Propagate failures with
  `?` and avoid `unwrap`, `expect`, and `panic` in library code.
- Each crate has `//!` documentation. Use English comments to explain invariants
  and rationale. Keep AI and prompt commentary out of the source.
- Public items have rustdoc. Document non-obvious arguments, `# Errors` for
  fallible APIs, and `# Panics` where relevant. Non-trivial public APIs have
  a compilable example.
- Every `unsafe` block has a preceding `// SAFETY:` comment that establishes
  its soundness. Prefer safe abstractions where they fit.
- Name repeated or non-obvious semantic values. Choose iterators or indexed
  loops for clarity and measured kernel performance. Use `Option` for absence
  of one value and collections for zero-or-more results.
- Borrow rather than clone, use preallocated outputs in hot paths, and reuse
  existing helpers after searching the owning crate.
- Keep new dependencies minimal and consider their build time and binary size.
- Match on enums for closed alternatives.
- Keep tests focused and deterministic in `#[cfg(test)]` modules.
