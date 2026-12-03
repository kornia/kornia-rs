---
name: kornia-bindings
description: Use when changing Python (kornia-py, PyO3/Maturin) or C++ (kornia-cpp) bindings in kornia-rs, or Rust APIs they wrap. Covers build/test commands, parity rules and free-threaded Python.
---

# Python and C++ bindings

## Python (`kornia-py/`)

- Build: `pixi run py-build` (maturin develop); test: `pixi run py-test`
  (pytest in `kornia-py/tests`, auto-builds). Threaded stress:
  `pixi run py-test-threaded` (Cargo profile `py-threaded`: optimized, debug
  assertions on; every test runs 8 threads × 50 iterations, so keep test
  helpers vectorised or cached, and cap tests that spawn their own threads or
  processes with `@pytest.mark.iterations(n)`).
- Free-threaded environments use `scripts/build-py314t.sh` or
  `scripts/build-py315t.sh` for their matching Python version.
- Stubs/python sources live under `kornia-py/python`; update them with Rust
  changes. Read `kornia-py/CONTRIBUTING.md`.
- Linux release wheels are built with `--features cuda` (dynamic loading, CPU
  fallback); do not break import on machines without CUDA.
- A checkout without prebuilt PTX warns and uses the NVRTC fallback. Build PTX
  with `cargo run -p kornia-oxide-kernels --example build_ptx` when testing
  cuda-oxide kernels or validating wheels and packaged crates.
- Errors map to Python exceptions; never `unwrap()` in binding code.
- Read raw `PyArrayObject` fields through `numpy::npyffi::_PyArray_GET_ITEM_DATA`
  (see `kornia-py/src/pyutils.rs`); direct `(*ptr).flags` no longer compiles
  on numpy 0.30, whose layout also covers abi3t.
- A Python-visible docstring uses the `Args:` / `Returns:` format of
  `kornia-py/src/ba.rs`; rustdoc sections and the `py` token do not belong in
  `__doc__`.

## C++ (`kornia-cpp/`)

- Build/test: `pixi run cpp-test`; format: `pixi run cpp-fmt` / `cpp-fmt-check`;
  sanitizers: `pixi run cpp-test-sanitizers`.
- Headers in `include/`, Rust FFI in `src/`, tests in `tests/`.

## Rules

- Public Rust API changes that are exposed must be reflected in both bindings
  (or explicitly noted as not exposed in the PR).
- Add binding-side tests for every new exposed function.
