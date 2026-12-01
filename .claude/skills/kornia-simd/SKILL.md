---
name: kornia-simd
description: Use when adding or optimizing SIMD (NEON/AVX2) or performance-critical kernels in kornia-imgproc — module layout, dispatch, cross-arch testing, benchmarking and correctness-vs-scalar checks. Trigger on "SIMD", "NEON", "AVX2", "benchmark", "speed up".
---

# SIMD / performance in kornia-imgproc

Read the relevant sections of `crates/kornia-imgproc/SIMD.md` before changing
dispatch, cross-architecture coverage, or measurements.

## Layout

- Multi-kernel op: subdirectory with `mod.rs` (public Image API + sealed-trait
  dispatch) and `kernels.rs` (slice-level NEON/AVX2/scalar). Canonical example:
  `crates/kornia-imgproc/src/color/gray/`.
- Single-dtype op: a flat `.rs` file is fine.
- Shared helpers live in `crates/kornia-imgproc/src/simd/` and `parallel.rs`.

## Rules

- Always keep a scalar fallback; SIMD output must match scalar (assert in tests).
- Every `unsafe` intrinsic block has `// SAFETY:`; gate with
  `#[cfg(target_arch = ...)]`; runtime dispatch reads
  `crate::simd::cpu_features()`, never `is_x86_feature_detected!` directly
  (it is compile-time-sensitive under `-Ctarget-cpu`, see SIMD.md).
- Test cross-arch with qemu/binfmt as described in SIMD.md or
  `pixi run rust-cross-test-aarch64`. Use qemu for correctness and dispatch,
  then collect performance numbers on native hardware.
- Benchmark algorithm, allocation, dispatch, synchronization, or data-movement
  changes before and after. Use several rounds and report the native result.
  iai-callgrind runner version must exactly match the `iai-callgrind`
  dev-dependency version.
- Avoid allocations in hot paths; mind rayon row chunking.
- Lane types in kornia-algebra (`F32x8`) pick their backend by
  `cfg(target_feature)` at compile time, so a default build never compiles the
  AVX2 one; `pixi run rust-test-algebra-avx2` (a CI job) does.
