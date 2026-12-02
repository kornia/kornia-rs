# AGENTS.md

Guidance for AI AGENTS and human contributors working in this repository.

## Project Overview

**kornia-rs** is a low-level 3D computer vision library written in Rust, with Python bindings (PyO3/Maturin) and C++ bindings. Part of the [Kornia](https://github.com/kornia/kornia) ecosystem.

---

## Required Skills

Skills live in `.claude/skills/` (also exposed at `.agents/skills/`). **Read the
relevant skill before starting a task; this is mandatory for contributors and
agents.** `pixi run skills-check` (CI: `skills_check.yml`) validates their
structure and the facts they restate (MSRV, pixi tasks, crates, publish set,
cited paths); it cannot check that a skill was applied — review does that.
`pixi run pr-check` is the pre-PR gate.

| Skill | Read when |
|---|---|
| `kornia-arch` | navigating crates, features, core types |
| `kornia-workflow` | before committing/PR; build, lint, test, PR rules |
| `kornia-coding-style` | any Rust edit |
| `kornia-api-flavor` | designing new public API |
| `kornia-code-review` | mandatory self-review before every PR, in a fresh session; reviewing a PR: scope, copies, latency, benchmarks |
| `kornia-curation` | changing a fact the guidance describes; editing skills |
| `kornia-simd` | SIMD / performance work in `kornia-imgproc` |
| `kornia-bindings` | Python / C++ binding changes |
| `release` | cutting a release |

---

## Build & Development Commands

The project uses [pixi](https://pixi.sh) for environment management.

### Rust

```bash
pixi run rust-test                    # Run all Rust tests (with CI features)
pixi run rust-test-package <package>  # Test a specific crate
pixi run rust-lint                    # Format + clippy + check (run before PRs)
pixi run rust-clippy                  # Clippy with -D warnings, all targets, CI features
pixi run rust-fmt                     # Format with rustfmt
pixi run rust-check                   # Check compilation

# Without pixi (direct cargo)
cargo test --features ci,kornia-algebra/approx
cargo test -p kornia-imgproc
cargo clippy --workspace --no-deps --all-targets --features ci -- -D warnings
```

### Python Bindings

```bash
pixi run py-build   # Build kornia-py (dev mode via maturin)
pixi run py-test    # Run pytest (auto-builds first)
```

### C++ Bindings

```bash
pixi run cpp-test   # Build and run C++ tests
```

---

## Architecture

### Workspace Structure

```
Cargo.toml          ← workspace root
crates/*            ← core library crates (default members)
examples/*          ← standalone example binaries
kornia-py/          ← Python bindings (PyO3/Maturin)
kornia-cpp/         ← C++ bindings
```

### Core Crates

| Crate | Re-exported as | Purpose |
|---|---|---|
| `kornia` | — | Umbrella crate; re-exports core library modules |
| `kornia-tensor` | `kornia::tensor` | N-dimensional tensor type |
| `kornia-tensor-ops` | `kornia::tensor_ops` | Tensor operations |
| `kornia-image` | `kornia::image` | Image type built on tensors (`Image<T, C>`) |
| `kornia-imgproc` | `kornia::imgproc` | Image processing (resize, color, filters) |
| `kornia-io` | `kornia::io` | Image/video I/O (turbojpeg, gstreamer, v4l) |
| `kornia-3d` | `kornia::k3d` | 3D vision (ICP, point clouds) |
| `kornia-algebra` | `kornia::linalg` | Linear algebra |
| `kornia-vlm` | (direct) | Visual language model integration (candle) |
| `kornia-apriltag` | (standalone) | AprilTag detection |
| `kornia-calib` | (standalone) | Multi-camera extrinsic calibration (AprilTag BA) |
| `kornia-bow` | (standalone) | Bag of words |
| `kornia-oxide-kernels` | (not re-exported; dependency of `kornia-imgproc` `cuda`) | CUDA kernels written in Rust (cuda-oxide), shipped as PTX, with its loader behind `cuda` |

### Feature Flags

| Flag | Description | Notes |
|---|---|---|
| `turbojpeg` | libjpeg-turbo I/O | Requires `nasm` |
| `gstreamer` | GStreamer video | — |
| `v4l` | Video4Linux camera | Requires `clang` |
| `cuda` | CUDA for VLM + kornia-3d (stereo rectifier, via imgproc remap; depth projector) | In a checkout, `cargo run -p kornia-oxide-kernels --example build_ptx` builds the cuda-oxide PTX; without it the build warns and those kernels run their NVRTC fallback (`docs/cuda-oxide.md`) |
| `ci` | All CI-compatible features | Excludes `cuda` |
| `serde`, `bincode`, `arrow` | Serialization formats | — |

### Key Patterns

- **Image type**: `Image<T, C>` — `T` is pixel type (`u8`, `f32`), `C` is channel count (`1`, `3`). Allocation and memory domain are runtime state.
- **Operations**: Many `imgproc` functions take `&source` and `&mut destination` (pre-allocated output)
- **I/O**: `kornia::io::functional` provides top-level read/write functions
- **Naming convention**: use `<output>_from_<input>` — `gray_from_rgb`, `rgb_from_gray`, `bgr_from_rgb`. Never `rgb_to_gray` or `gray_to_rgb`. The output type comes first.
- **Module layout for SIMD ops**: when an op has multiple SIMD kernels (e.g. different per dtype), use a subdir with `mod.rs` (public Image API + sealed-trait dispatch) and `kernels.rs` (slice-level dispatch, NEON/AVX2/scalar). See `src/color/gray/` as the canonical example. Single-dtype ops can stay in a flat `.rs` file.
- **Dtype dispatch**: use a sealed trait (e.g. `GrayFromRgb`) to route a single `fn gray_from_rgb<T: GrayFromRgb>` entry point to the right kernel at compile time. Explicit impls for each concrete type (`u8`, `f32`, `f64`); no blanket `impl<T: Float>` (conflicts without stable specialization). See `SIMD.md` for the full pattern.

---

## Code Conventions

### General

- Rust edition **2021**, MSRV **1.89**
- Run `rustfmt` and `clippy` before every commit — **warnings are denied**
- Prefer **borrowing over cloning**, especially for images and tensors
- No `unwrap()` or `expect()` in library code — always propagate errors with `?`
- Tests live in `#[cfg(test)]` modules; run per-crate with `cargo test -p <crate>`
- Use [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`

### Documentation

Every public item **must** have a doc comment. Follow this structure:

```rust
/// One-line summary of what this does.
///
/// Longer explanation if needed — describe the algorithm, coordinate system,
/// units, or any non-obvious behavior. Keep it factual, not conversational.
///
/// # Arguments
///
/// * `src` - Input image. Must be RGB with `u8` pixels.
/// * `dst` - Pre-allocated output image. Must match `src` dimensions.
///
/// # Returns
///
/// `Ok(())` on success, or a [`KorniaError`] if dimensions mismatch.
///
/// # Errors
///
/// Returns [`KorniaError::InvalidChannels`] if `src` does not have 3 channels.
/// Returns [`KorniaError::SizeMismatch`] if `src` and `dst` dimensions differ.
///
/// # Example
///
/// ```rust
/// use kornia::image::Image;
/// use kornia::imgproc;
///
/// let src = Image::<u8, 3>::new(...)?;
/// let mut dst = Image::<u8, 1>::new(...)?;
/// imgproc::color::rgb_to_grayscale(&src, &mut dst)?;
/// ```
pub fn rgb_to_grayscale(src: &Image<u8, 3>, dst: &mut Image<u8, 1>) -> Result<(), KorniaError> {
    // ...
}
```

**Rules:**
- Document all `pub` functions, structs, enums, and traits — no exceptions
- `# Arguments`, `# Returns`, and `# Errors` sections are **required** on all public functions
- Include at least one `# Example` for non-trivial public APIs
- Keep examples compilable (they run as doctests)

### Safety

- Avoid `unsafe` unless strictly necessary
- Every `unsafe` block **must** be preceded by a `// SAFETY:` comment explaining exactly why it is sound:

```rust
// SAFETY: `ptr` is non-null and aligned, and `len` bytes have been
// initialised by the preceding call to `init_buffer`. No other references
// to this memory exist at this point.
let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
```

- Never cast away `const` or use `transmute` without an explicit soundness proof in the comment
- Prefer safe abstractions (e.g., `bytemuck`, `zerocopy`) over raw pointer arithmetic where possible

### Error Handling

- Use `thiserror` for all library error types — no `anyhow` in library crates
- Never use `.unwrap()`, `.expect()`, or `panic!()` in library code
- In test code, `.unwrap()` is acceptable but prefer `?` with `#[test] -> Result<(), Box<dyn Error>>`
- Error variants should be descriptive and carry context:

```rust
// Bad
Err(KorniaError::Generic("failed".into()))

// Good
Err(KorniaError::SizeMismatch {
    expected: src.size(),
    got: dst.size(),
})
```

- Public **error enums** should be `#[non_exhaustive]`. A new failure mode then becomes a new variant of the existing enum without a breaking change; downstream `match`es on the enum need a `_` arm. Adding `#[non_exhaustive]` to an enum that is already published is itself a breaking change: record it in a `changelog.d/<PR>.breaking.md` fragment. Public data structs where future field additions are expected can use `#[non_exhaustive]` too.

### Performance

- Avoid allocations in hot paths — use pre-allocated `&mut` output buffers (established pattern)
- Prefer iterators over index-based loops for cache-friendly access
- Do not clone images or tensors unnecessarily — pass references
- Benchmark before and after any change to a core algorithm using `cargo bench`
- **SIMD / cross-arch work in `kornia-imgproc`**: see [`crates/kornia-imgproc/SIMD.md`](crates/kornia-imgproc/SIMD.md) for the dispatch pattern, cross-arch testing setup (qemu + tonistiigi/binfmt on aarch64 hosts), correctness-vs-scalar harness, benchmark methodology (best-of-N rounds), and common gotchas (qemu overhead, `is_x86_feature_detected!` compile-time behavior, rayon row-chunking).

---

## Contributing

### Pull Requests

1. **Keep PRs small and in scope** — one concern per PR, only what the linked issue asks. Out-of-scope hunks are a blocking review finding (`kornia-code-review`).
2. **Test locally first** — `pixi run pr-check` must pass, plus:

   ```bash
   pixi run py-test     # Python binding tests (if py code changed)
   pixi run cpp-test    # C++ binding tests (if C++ code changed)
   ```

   Agents posting comments or reviews for someone end them with `Posted on behalf of @<handle> by <Agent> (<actual model>).`

   Then self-review in a fresh session or a subagent with no authoring context (not a fork) with `kornia-code-review` and paste its output in the PR's Self-review section (required; the PR check fails without it).

3. **Update documentation** — any new or changed public API must have updated doc comments. New features need an entry in the relevant crate's `README.md` or module-level doc.

4. **Write tests** — new functionality requires unit tests. Bug fixes require a regression test that would have caught the bug.

5. **PR description** — fill in `.github/pull_request_template.md` (`gh pr create --body-file <filled copy>`; `--body` skips the template). It covers:
   - What changed and why
   - Any breaking changes
   - Benchmarks or profiling data for performance-sensitive changes (before/after, see `kornia-code-review`)
   - AI disclosure: agent + version, model, effort level, skills applied, human vs AI part
   - A `changelog.d/<PR>.<type>.md` fragment for user-visible changes (see `changelog.d/README.md`); never edit `CHANGELOG.md` outside a release PR
   - What use case does this pr address which you use yourself

6. **AI policy** — follow [AI_POLICY.md](AI_POLICY.md). You work for a named human submitter who verifies and answers for the PR. Never take an issue labelled `good first issue`; `agent-ready` issues are meant for agents. Claim before you work: comment on the issue, then open a draft PR with `Closes #N` within 7 days.

### Contributing to Documentation

- Doc comments live alongside the code — edit the `.rs` source file directly
- Verify doctests compile and pass: `cargo test --doc -p <crate>`
- For larger documentation (guides, architecture docs), add or update Markdown files under `docs/`

### Commit Style

Follow [Conventional Commits](https://www.conventionalcommits.org). Commits with AI-written content carry `Assisted-by: <agent>:<model>` (a tool-added `Co-Authored-By:` AI trailer also counts).

---

## Quick Reference Checklist (before every PR)

- [ ] `pixi run rust-lint` passes with zero warnings
- [ ] `pixi run rust-test` passes
- [ ] All new/changed `pub` items have complete doc comments (args, errors, panics, example)
- [ ] Every `unsafe` block has a `// SAFETY:` comment
- [ ] No `unwrap()`/`expect()` added to library code
- [ ] New functionality has unit tests; bug fixes have regression tests
- [ ] Commit messages follow Conventional Commits
