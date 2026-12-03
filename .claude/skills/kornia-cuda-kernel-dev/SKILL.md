---
name: kornia-cuda-kernel-dev
description: Use when writing, porting or modifying a CUDA kernel, launcher, dispatch path or device cache in kornia-rs (cuda-oxide kernels in `crates/kornia-oxide-kernels/`, their NVRTC fallbacks and the launchers in `crates/kornia-imgproc/src/cuda/`) — the cuda-oxide-first policy, the CPU==GPU contract, and the launcher, cache and kernel-design rules that review keeps finding broken.
---

# CUDA kernels in kornia-rs

`docs/cuda-oxide.md` is the recipe: crate layout, toolchain, PTX build and
gate, the port steps, the bench protocol and the PR checklist. Read it first;
this skill adds the policy and the rules it does not state. Open work and
decisions: [#1135](https://github.com/kornia/kornia-rs/issues/1135).

## Policy

- **cuda-oxide first (#1135 D1).** A new GPU op or a port is written in
  cuda-oxide. A port keeps its NVRTC source as the fallback; a new op also
  writes one. Both are tested by `<entry>_nvrtc_fallback_bit_exact`; port
  steps in `docs/cuda-oxide.md`. Model: `crates/kornia-imgproc/src/cuda/color/gray.rs`
  (`GrayU8Kernel`).
- **NVRTC is dropped once cuda-oxide is mature (#1135 N1).** The maturity
  criteria are in #1135 "Final milestone"; removal is maintainer-led, one
  family per PR. Until then never delete a fallback.
- NVRTC stays the only path for unported families; for the fusion engine
  (`crates/kornia-imgproc/src/cuda/fusion.rs`) and the kornia-tensor kernels
  (`crates/kornia-tensor/src/cuda.rs`, `crates/kornia-tensor/src/ops.rs`; why
  in `docs/cuda-oxide.md`, #1135 D2). A port whose CPU twin (f32, or u8
  with f32 intermediates such as bilateral and clahe) uses `mul_add` waits
  until #1135 E1 shows the pinned cuda-oxide emits a native `fma`; it then
  follows the `FMA_ALLOWED` step in `docs/cuda-oxide.md` (policy: D4).
- Parity gate a contributor can run without a GPU: the opt-in GPU Sim
  workflow (`.github/workflows/gpu-sim.yml`, not in `ci-ok`). Every PTX entry needs a passing test
  whose name starts with the entry name and ends in `bit_exact`; the
  `_nvrtc_fallback_` test does not count for it. Timing needs real hardware:
  `scripts/cuda-oxide/orin-test-bench.sh`, which `docs/cuda-oxide.md` still
  names as the gate; it stays the timing gate.

## Contract: CPU == GPU

- u8 / integer kernels are byte-exact: integer math where the CPU twin uses
  it, otherwise the twin's float ops in the same order; LUTs built on the
  host by the same function the CPU path uses (never re-derived on the device),
  explicit round-half-up (`+ half` then `>>`), `assert_eq!` not a tolerance.
- f32 kernels are bit-exact unless the issue states a tolerance and why. The
  CUDA expression tree mirrors the CPU twin's operation for operation; comment
  both sides to point at each other. NVRTC kernels compile with
  `--fmad=false`, which strips only implicit contraction, so an explicit CPU
  `mul_add` needs an explicit `fmaf` on the NVRTC side (cuda-oxide FMA rules:
  `docs/cuda-oxide.md`).
- f32 colour ops built on `cbrt`/`powf` (lab, luv) are tolerance contracts:
  host libm and the CUDA math library differ by ULPs.
- The contract is equality, not frozen output: both twins may change
  identically, but changed numerical output first needs a maintainer's OK on
  the issue (CONTRIBUTING.md, "Stop and ask") and then a changelog fragment.

## Launchers and dispatch

- **One selector.** Routing and support errors live in one
  `pub(crate) fn <op>_path(..) -> enum` that both the CPU and the CUDA cascade
  call, so the error variant cannot depend on residency. Example:
  `resize_u8_path` in `crates/kornia-imgproc/src/resize/mod.rs`. Never check a
  precondition in one side's cascade and the other side's launcher.
- **A `pub` launcher validates everything its kernel assumes** (channel count,
  minimum size, LUT length), even when today's caller already checked.
- **Channel-count arms:** each vectorized arm is an explicit literal
  (`1 =>`, `3 =>`, `4 =>`); the `_` arm is a plain per-byte loop correct for
  any C. A catch-all that assumes a pixel width corrupts memory for C=2.
- NVRTC codegen bakes shapes (channels, taps, offsets) into the source and
  caches per shape key; a runtime-loop fallback above a baked limit needs a
  test on both sides of the limit.
- Residency dispatch goes through `crates/kornia-imgproc/src/cuda/dispatch.rs`;
  no host sync or device-host copy per call (`kornia-code-review`).

## Device caches

- Key per-device caches on the device (`ctx.ordinal()`, as in
  `crates/kornia-oxide-kernels/src/loader.rs`) or on the context.
- An async H2D upload cached without a stream key races a hit from another
  stream: `stream.synchronize()` once before the entry becomes visible (miss
  only).
- At the cap evict one entry, never `clear()` (see
  `crates/kornia-imgproc/src/cuda/harris.rs`).
- Mutex idiom: look up with `.cloned()` and drop the guard, compile or upload
  outside the lock, then re-lock and `entry().or_insert()`.
- Scratch used on every call belongs in a plan object or cached buffer, not a
  per-call alloc: stream-ordered alloc/free blocks CUDA-graph capture.

## cuda-oxide device code

On top of `docs/cuda-oxide.md` (raw pointers, loads before stores, constants
mirrored with a comment, backend gaps):

- The PTX build never runs `ptxas`. After a kernel change run
  `ptxas -v -arch=sm_87` on the built PTX and aim for 0 bytes stack and 0
  spills. A small array indexed at run time, or passed by reference, is the
  usual cause.
- Put `#[launch_bounds(N)]` on a kernel whose code assumes N threads per
  block (`SharedArray<_, N>`, per-warp loops).
- `SharedArray` indexing traps out of bounds on the pinned cuda-oxide;
  `#[kernel(unchecked_indexing)]` removes the check. Add it only where a
  measurement shows the cost. Never hold a `&T`/`&[T]` into shared memory
  across `sync_threads()`: index it, or use `as_raw_mut_ptr`.
- Atomically updated buffers: `DeviceAtomic*::from_ptr` on a raw pointer or
  `&[DeviceAtomicU32]`, never writes through a plain `&[u32]` (noalias UB).
- Block-wide ordered compaction or scan: warp ballot + popc of
  `lanemask_lt` + per-warp totals, not a thread-0 loop between barriers.
  Before global hash atomics, dedup inside the warp with
  `match_any_i64_sync`; inactive lanes pass a sentinel so the collective stays
  full-warp.
- Not available here: direct `redux_sync_*` calls (sm_80; the PTX targets
  sm_75), `#[constant]` tables read with data-dependent indices (they
  serialize).
- Atomics and shared memory in a port: show they work on the pinned backend
  first (#1135 I2).

## Kernel design on Jetson Orin (sm_87)

Measured on elementwise, gather and separable kernels; measure again before
applying them to reuse-heavy kernels.

- Occupancy beats ILP and staging: multi-pixel-per-thread variants and
  shared-memory tiles regressed (`crates/kornia-imgproc/src/cuda/filter.rs`
  header, `crates/kornia-imgproc/src/cuda/sift/kernels.rs`). Under the
  `PREFER_L1` carveout these kernels use, a few KB of shared memory caps
  residency; do not retry without solving that
  (`crates/kornia-imgproc/src/cuda/resize_u8.rs`).
- Baked literals beat `__constant__` arrays
  (`crates/kornia-imgproc/src/cuda/morphology.rs`). Residency is
  register-bound: read the register count from `ptxas -v`.
- Transcendental-bound kernels: cut evaluations (periodicity, shared
  subexpressions) before touching memory layout (Lanczos `sin_pi` in
  `crates/kornia-imgproc/src/cuda/warp_affine.rs`).
- Bandwidth-bound ops sit at a shared DRAM ceiling
  (`docs/performance-audit.md`); speed comes from moving fewer bytes (fusion,
  batching, u8 instead of f32), not from a per-op kernel rewrite.

## Checks that are easy to miss

- The first call compiles every NVRTC kernel it touches: exclude it from timing.
- Per-kernel time: `nsys profile -t cuda` then `nsys stats --report
  cuda_gpu_kern_sum` (`cuda_api_sum` shows host syncs). Compare the stage sum
  with wall time; per-call allocation and blocking copies hide in the gap.
- Every `mod` in `kornia-py/src/cuda_ext/mod.rs` that needs CUDA is
  `#[cfg(feature = "cuda")]`; run `cargo check -p kornia-py` without
  features too. Inserting a line above a `#[cfg]` steals it: re-read the block.
- Lint scopes for `cuda`: the "Check - CUDA features" job in
  `.github/workflows/rust_lint.yml`. A bare workspace `--features cuda` build
  pulls in nvcc-compiled dependencies; use the per-crate commands from there.
