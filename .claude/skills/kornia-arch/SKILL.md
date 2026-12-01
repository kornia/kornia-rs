---
name: kornia-arch
description: Use when locating code in kornia-rs or before changing an unfamiliar crate. Covers workspace routing and core types.
---

# kornia-rs architecture

Use the crate table and feature summary in `AGENTS.md` as the workspace map.
Read the target crate's `Cargo.toml`, module documentation, and nearby public
APIs before choosing a home for new code.

## Routing

- `crates/` holds Rust library crates. `examples/` holds standalone binaries.
- `kornia-py/` and `kornia-cpp/` hold bindings. Binding work also reads
  `kornia-bindings`.
- `kornia` is the umbrella crate. Check its re-exports when making a public
  API available at the top level.
- Algorithms that operate on image pixels belong in `kornia-imgproc`. Reusable
  vectors and matrices use the glam-backed `kornia-algebra` types. Reuse its
  SVD, Cholesky and rigid-transform routines in `crates/kornia-algebra/src/linalg/`.
  Use nalgebra for other solvers under the project’s backend convention. Reuse
  existing inverses, eigensolvers and dot/cross products.
- Calibration error thresholds and robust loss scales are documented with
  their units in `crates/kornia-calib/src/types.rs`.

## Core types

- `Image<T, C>` wraps a three-dimensional tensor. `T` is the pixel type and
  `C` is the channel count.
- Allocation and memory domain are runtime state. Use host-default constructors
  for ordinary images. Use an `_in` constructor with `AllocHandle` when the
  caller needs to select allocation.
- Image operations conventionally accept a source reference and a preallocated
  mutable destination. See the nearest operation before defining a new API.
- I/O entry points are under `kornia::io::functional`.

See `kornia-api-flavor` for public API shape and `kornia-workflow` for checks.
