---
name: kornia-arch
description: Use first when learning or navigating kornia-rs — workspace layout, crate responsibilities, feature flags, and core types (Tensor, Image<T, C>). Trigger on "where does X live", "which crate", "how is the workspace organised", or before touching an unfamiliar crate.
---

# kornia-rs architecture

Low-level 3D computer vision library in Rust (edition 2024, MSRV 1.95), with
PyO3/Maturin Python bindings and C++ bindings.

## Layout

- `crates/*` — core library crates (workspace default members)
- `examples/*` — standalone example binaries
- `kornia-py/` — Python bindings (PyO3/Maturin, `python/`, `tests/`)
- `kornia-cpp/` — C++ bindings (CMake, `include/`, `tests/`)
- `scripts/` — release/version helpers (`release_rust.sh`, `check_version_pins.py`)

## Crates

The Core Crates table in `AGENTS.md` is the workspace map. Read the target
crate's `Cargo.toml`, module documentation, and nearby public APIs before
choosing a home for new code.

The publish set is `PUBLISH_ORDER` / `NOT_PUBLISHED` in `scripts/release_rust.sh`
(crates with `publish = false` are skipped). Read it there; do not restate it.

## Feature flags

`ci` = `arrow`, `bincode`, `gstreamer`, `kornia-image/dlpack`, `serde`,
`turbojpeg` (needs `nasm`), `v4l` (needs `clang`). `cuda` is **not** in `ci`:
its tests run on a GPU or in the opt-in GPU Sim workflow
(`.github/workflows/gpu-sim.yml`); in a checkout it needs the cuda-oxide PTX
built first (`docs/cuda-oxide.md`). OpenCV
comparison code in `kornia-imgproc` is behind `opencv_bench` and is not built
by the lint workflow. Python runners for OpenCV and NVIDIA VPI comparisons
sit in `crates/kornia-imgproc/examples/bench_opencv_*.py`,
`crates/kornia-imgproc/examples/bench_vpi.py` and
`crates/kornia-imgproc/benches/bench_ecosystem_sweep.py`; when a PR needs them,
see `kornia-code-review` section 3b.

## Key patterns

- `Image<T, C>`: `T` pixel type (`u8`, `f32`), `C` channel count.
  Allocation and memory domain are runtime state. Use an `_in` constructor
  with `AllocHandle` when the caller must select allocation.
- imgproc ops take `&src` and a pre-allocated `&mut dst`.
- I/O entry points live in `kornia::io::functional`.
- Calibration thresholds (`max_reprojection_error`, `robust_scale_sq`) are in
  **normalized image coordinates**, not pixels.
- Linear algebra in new code (kornia-rs#542): vector/matrix types from
  `kornia-algebra` (glam-backed), decompositions from
  `crates/kornia-algebra/src/linalg/` (SVD, Cholesky, rigid), other solvers
  on nalgebra. No hand-rolled inverses, eigen-solvers or `dot`/`cross` helpers.
  For a nearest rotation see the next line.
- Nearest rotation to a 3x3 matrix: `Mat3F64::nearest_rotation` (nalgebra SVD). nalgebra's
  3x3 SVD works on `MᵀM`, so it loses accuracy on thin input, e.g. the covariance of nearly
  collinear points (kornia-rs#1262). `svd3_f64` also runs Jacobi on `MᵀM` (so it loses digits of
  the smallest singular value on nearly rank-1 input). It tests convergence per column pair
  so a large column cannot mask a residual between two small ones. See
  `crates/kornia-algebra/src/linalg/svd.rs` and `crates/kornia-algebra/benches/bench_linalg.rs`.

See also: `kornia-workflow`, `kornia-coding-style`, `kornia-api-flavor`.
