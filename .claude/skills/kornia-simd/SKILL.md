---
name: kornia-simd
description: Use when adding or optimizing SIMD (NEON/AVX2) or performance-critical kernels in kornia-imgproc — module layout, dispatch, cross-arch testing, benchmarking and correctness-vs-scalar checks. Trigger on "SIMD", "NEON", "AVX2", "benchmark", "speed up".
---

# SIMD / performance in kornia-imgproc

The authoritative guide is `crates/kornia-imgproc/SIMD.md`; read it first.

## Layout

- Multi-kernel op: subdirectory with `mod.rs` (public Image API + sealed-trait
  dispatch) and `kernels.rs` (slice-level NEON/AVX2/scalar). Canonical example:
  `crates/kornia-imgproc/src/color/gray/`.
- Single-dtype op: a flat `.rs` file is fine.
- Shared helpers live in `crates/kornia-imgproc/src/simd/` and `parallel.rs`.

## Rules

- Always keep a scalar fallback; SIMD output must match scalar (assert in tests).
  When dispatch reads `cpu_features()` inside the op, compare end to end with a
  test-only switch that forces scalar, run on a one-thread rayon pool so nested
  loops see it (`FORCE_SCALAR` in `crates/kornia-imgproc/src/features/sift/hal.rs`).
- An index or offset computed from float data must survive NaN/inf: x86
  `cvttps` gives `i32::MIN` for NaN, ±inf and out-of-range values, where Rust's
  `as i32` gives 0 for NaN and saturates the rest (so a NaN-to-zero mask is not
  a bounds check), and `minps`/`maxps` return the second operand on NaN where
  `f32::min`/`max` return the other.
  Mask or clamp before it addresses memory, and test non-finite input through
  the public entry point.
- Every `unsafe` intrinsic block has `// SAFETY:`; gate with
  `#[cfg(target_arch = ...)]`; runtime dispatch reads
  `crate::simd::cpu_features()`, never `is_x86_feature_detected!` directly
  (it is compile-time-sensitive under `-Ctarget-cpu`, see SIMD.md).
- Test cross-arch with qemu/binfmt as described in SIMD.md or
  `pixi run rust-cross-test-aarch64`. Use qemu for correctness and dispatch,
  then collect performance numbers on native hardware.
- Benchmark every kernel change before and after on native hardware with
  `cargo bench` (best-of-N rounds). Report the numbers in the PR.
  iai-callgrind runner version must exactly match the `iai-callgrind`
  dev-dependency version.
- Avoid allocations in hot paths; mind rayon row chunking. rayon's `skip`
  spawns a heap job on every call (rayon 1.12.0 `src/iter/skip.rs:80-86`):
  slice the rows first, then `par_chunks_mut`. kornia-imgproc's
  `tests/zero_alloc.rs` catches it.
- `f32::round_ties_even` is a `rintf` call on baseline x86-64 (`roundss` needs
  SSE4.1); a bounded hot loop can round in two additions, as
  `hough::round_small` does.
- Lane types in kornia-algebra (`F32x8`) pick their backend by
  `cfg(target_feature)` at compile time, so a default build never compiles the
  AVX2 one; `pixi run rust-test-algebra-avx2` (a CI job) does.
