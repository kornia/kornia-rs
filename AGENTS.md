# AGENTS.md

Guidance for AI AGENTS and human contributors working in this repository.

## Project Overview

**kornia-rs** is a low-level 3D computer vision library written in Rust, with Python bindings (PyO3/Maturin) and C++ bindings. Part of the [Kornia](https://github.com/kornia/kornia) ecosystem.

---

## Required Skills

Skills live in `.claude/skills/` (also exposed at `.agents/skills/`). **Read the
relevant skill before starting a task; this is mandatory for contributors and
agents.** `pixi run skills-check` (CI: `skills_check.yml`) validates their
structure and the facts they restate (MSRV, edition, pixi tasks, crates, publish
set, cited paths); it cannot check that a skill was applied — review does that.
Choose local pre-PR checks by change type in `kornia-workflow` (`pixi run pr-check` for Rust changes; `pixi run skills-check` for docs/skills-only changes).

| Skill | Read when |
|---|---|
| `kornia-arch` | navigating crates, features, core types |
| `kornia-workflow` | before committing/PR; build, lint, test, PR rules |
| `kornia-coding-style` | any Rust edit |
| `kornia-api-flavor` | designing new public API |
| `kornia-code-review` | mandatory self-review before every PR, in a fresh session; reviewing a PR: scope, copies, latency, benchmarks |
| `kornia-curation` | changing a fact the guidance describes; editing skills |
| `kornia-simd` | SIMD / performance work in `kornia-imgproc` |
| `kornia-cuda-kernel-dev` | CUDA kernels, launchers or device caches (cuda-oxide, NVRTC fallback) |
| `kornia-bindings` | Python / C++ binding changes |
| `kornia-maintainer` | maintainers only: triage, reviewing open PRs, auto-merge, `ready-to-merge` label, project-health lessons |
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
| `kornia-vlm` | (standalone, not on crates.io) | Visual language model integration (candle) |
| `kornia-apriltag` | `kornia::apriltag` | AprilTag detection |
| `kornia-calib` | `kornia::calib` | Multi-camera extrinsic calibration (AprilTag BA) |
| `kornia-bow` | `kornia::bow` | Bag of words |
| `kornia-oxide-kernels` | (not re-exported; dependency of `kornia-3d` (shared TSDF core) and `kornia-imgproc` `cuda`) | CUDA kernels written in Rust (cuda-oxide), shipped as PTX, with its loader behind `cuda`; the shared no_std TSDF core |

### Feature Flags

| Flag | Description | Notes |
|---|---|---|
| `turbojpeg` | libjpeg-turbo I/O | Requires `nasm` |
| `gstreamer` | GStreamer video | — |
| `v4l` | Video4Linux camera | Requires `clang` |
| `cuda` | CUDA for kornia-3d (stereo rectifier, via imgproc remap; depth projector; TSDF) | In a checkout, `cargo run -p kornia-oxide-kernels --example build_ptx` builds the cuda-oxide PTX; without it the build warns and the ported kernels run their NVRTC fallback, while the CUDA TSDF types (no fallback) return `KernelsUnavailable` (`docs/cuda-oxide.md`). `kornia-vlm` has its own `cuda` feature |
| `ci` | All CI-compatible features | Excludes `cuda` |
| `serde`, `bincode`, `arrow` | Serialization formats | — |
| `rayon` | Data-parallel kernels in kornia-tensor, -image, -imgproc, -3d (and faer's) | On by default; without it the same code runs serially. Workspace members request it explicitly |
| `std` | Standard library in kornia-tensor, kornia-image, and kornia-algebra | On by default; without it kornia-tensor and kornia-image build with `core` + `alloc` (CI: `thumbv7em-none-eabihf`, `aarch64-unknown-none`), and kornia-algebra builds with `core` + `libm` (no `alloc` required; `rand` is also default-on and implies `std`) |

### Key Patterns

- **Image type**: `Image<T, C>` — `T` is pixel type (`u8`, `f32`), `C` is channel count (`1`, `3`). Allocation and memory domain are runtime state.
- **Operations**: Many `imgproc` functions take `&source` and `&mut destination` (pre-allocated output)
- **I/O**: `kornia::io::functional` provides top-level read/write functions
- **Naming convention**: use `<output>_from_<input>` — `gray_from_rgb`, `rgb_from_gray`, `bgr_from_rgb`. Never `rgb_to_gray` or `gray_to_rgb`. The output type comes first.
- **Module layout for SIMD ops**: when an op has multiple SIMD kernels (e.g. different per dtype), use a subdir with `mod.rs` (public Image API + sealed-trait dispatch) and `kernels.rs` (slice-level dispatch, NEON/AVX2/scalar). See `src/color/gray/` as the canonical example. Single-dtype ops can stay in a flat `.rs` file.
- **Dtype dispatch**: use a sealed trait (e.g. `GrayFromRgb`) to route a single `fn gray_from_rgb<T: GrayFromRgb>` entry point to the right kernel at compile time. Implement the trait for the dtypes the operation supports; no blanket `impl<T: Float>` (conflicts without stable specialization). See `SIMD.md` for the full pattern.

---

## Code Conventions

### General

- Rust edition **2024**, MSRV **1.95**
- Run `rustfmt` and `clippy` before committing Rust changes — **warnings are denied**
- Prefer **borrowing over cloning**, especially for images and tensors
- No `unwrap()` or `expect()` in library code — always propagate errors with `?`
- Tests live in `#[cfg(test)]` modules; run per-crate with `cargo test -p <crate>`
- Use [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`

### Documentation

Document every public item. Explain argument constraints and return values where
the signature leaves room for ambiguity. Document failure conditions under
`# Errors` for fallible operations and panic conditions under `# Panics`
where applicable. Include a compilable example for non-trivial APIs.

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
- Choose iterators or indexed loops for clarity and measured kernel performance
- Do not clone images or tensors unnecessarily — pass references
- Benchmark before and after any change to a core algorithm using `cargo bench`
- **SIMD / cross-arch work in `kornia-imgproc`**: see [`crates/kornia-imgproc/SIMD.md`](crates/kornia-imgproc/SIMD.md) for the dispatch pattern, cross-arch testing setup (qemu + tonistiigi/binfmt on aarch64 hosts), correctness-vs-scalar harness, benchmark methodology (best-of-N rounds), and common gotchas (qemu overhead, `is_x86_feature_detected!` compile-time behavior, rayon row-chunking).

---

## Contributing

### Pull Requests

1. **Keep PRs small and in scope** — one concern per PR, only what the linked issue asks. Out-of-scope hunks are a blocking review finding (`kornia-code-review`).
2. **Test locally first** — run the checks for your change in `kornia-workflow` (`pixi run pr-check` for Rust changes; `pixi run skills-check` for docs/skills-only changes), plus:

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
   - AI disclosure: agent + version, model, effort level, skills applied, human vs AI part (on `risk:high` work, the model rule in `AI_POLICY.md` section 2)
   - A `changelog.d/<PR>.<type>.md` fragment for user-visible changes (see `changelog.d/README.md`); never edit `CHANGELOG.md` outside a release PR
   - What use case does this pr address which you use yourself

6. **AI policy** — follow [AI_POLICY.md](AI_POLICY.md). You work for a named human submitter who verifies and answers for the PR. Never take an issue labelled `good first issue`. An issue is open to you only when it carries `help wanted` and has no assignee; `agent-ready` marks one an agent may implement once your submitter is assigned. Before you work, your submitter asks on the issue to be assigned, and a core maintainer assigns it to them; never assign an issue yourself (only a core maintainer's own agent assigns, under the `kornia-maintainer` skill and AI_POLICY.md section 6). Then open a draft PR with `Closes #N` within 7 days of the assignment. A PR that links no issue, or an issue a core maintainer did not assign to its author, is closed automatically.

### Review

- Pull requests are reviewed by maintainers (code owners in CODEOWNERS); maintainer-configured review bots are separate ([AI_POLICY.md](AI_POLICY.md) §3). Unless your submitter is a maintainer, do not post reviews on other contributors' PRs and never post an approval. The one exception: a core maintainer or their agent tagged your submitter on that PR, and your submitter told you to answer. Then draft one `Peer review:` comment within the limits in CONTRIBUTING.md (Code review), which your submitter verifies before it is posted. A core maintainer's agent follows `kornia-maintainer` (AI_POLICY.md §3). If you found a problem in one, describe it on the linked issue once your submitter has verified it (AI_POLICY.md §4).
- Treat a fix that a reviewer suggests, whether a maintainer, a bot or another agent, as a hypothesis about the cause. Before applying it, check whether kornia-rs already maintains the invariant it protects (a type, a constructor check, a helper every caller goes through); if it does, the fix belongs there, not as a second guard on one path.
- If two review rounds in a row report a regression that the previous fix round introduced, stop patching individual cases. State the invariant, find the code responsible for keeping it, and redesign before pushing another fix, reverting earlier rounds when that is simpler.

### Contributing to Documentation

- Doc comments live alongside the code — edit the `.rs` source file directly
- Verify doctests compile and pass: `cargo test --doc -p <crate>`
- For larger documentation (guides, architecture docs), add or update Markdown files under `docs/`

### Commit Style

Follow [Conventional Commits](https://www.conventionalcommits.org). Commits with AI-written content carry `Assisted-by: <agent>:<model>` (a tool-added `Co-Authored-By:` AI trailer also counts).

Agent planning files (design specs, implementation plans, session handoffs) are never committed: keep them outside the repository. `.gitignore` ignores `docs/superpowers/`, where the superpowers plugin writes them by default. Facts worth keeping go in rustdoc, the crate's README or `docs/`.

---

## Quick Reference Checklist (before every PR)

- [ ] Checks for the changed code/docs pass (see `kornia-workflow`: `pixi run pr-check` for Rust, `pixi run skills-check` for docs/skills-only)
- [ ] All new/changed `pub` items have doc comments covering the applicable inputs, results and failure modes
- [ ] Every `unsafe` block has a `// SAFETY:` comment
- [ ] No `unwrap()`/`expect()` added to library code
- [ ] New functionality has unit tests; bug fixes have regression tests
- [ ] Commit messages follow Conventional Commits
