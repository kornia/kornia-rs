# CUDA kernels in Rust (cuda-oxide)

The CUDA kernels in `crates/kornia-oxide-kernels/device/` are written in Rust
and compiled to PTX with NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust)
(the `cuda-oxide/` tree of NVIDIA/cuda-rust) ahead of time: the published
`kornia-oxide-kernels` crate ships the PTX, so building kornia with `cuda` from
crates.io needs only stable Rust. In a checkout the PTX is built by
`cargo run -p kornia-oxide-kernels --example build_ptx` (the cuda-oxide
toolchain below; no CUDA toolkit, GPU or driver). PTX is never committed. This
is the pattern cuda-oxide suggests for library crates
([NVIDIA/cuda-rust#1464](https://github.com/NVIDIA/cuda-rust/issues/1464)). Kernels not yet ported stay NVRTC-compiled at runtime
and keep working under the same feature. Roadmap:
[#1135](https://github.com/kornia/kornia-rs/issues/1135).

`kornia-oxide-kernels` owns the kernels, the PTX build and, behind its `cuda`
feature, the loader (`kornia_oxide_kernels::__private::kernel`, hidden: only
kornia's own launchers call it, since a loaded kernel launches with unchecked
arguments), which wraps the loaded
functions in kornia-tensor's `CudaKernel`. Without `cuda` it is host-only,
`no_std` data with no dependencies. Because the loader depends on
kornia-tensor, kornia-tensor itself cannot use oxide kernels (that would be a
cycle); tensor kernels that migrate go to a crate above it. The PTX is real
only when a crate in the build turns on `kornia-oxide-kernels/ptx`. Rule: a
crate's `cuda` feature turns on `kornia-oxide-kernels/cuda` and `ptx` exactly
when that crate ships oxide kernels (kornia-imgproc and kornia-3d today). Users only ever
set `cuda`; crates using kornia-tensor for device memory alone stay on stable
without the toolchain.

| Path | Role |
|---|---|
| `crates/kornia-oxide-kernels/device/src/<family>.rs` | Kernel source, one module per family (`color`, `resize`, ...). Own `[workspace]`, pinned toolchain, manifest shipped as `Cargo.toml.in` so `cargo package` keeps the directory. |
| `crates/kornia-oxide-kernels/examples/build_ptx.rs` | Builds `device/` with cuda-oxide, gates the PTX and writes the stamped `kernels.ptx` (gitignored; the published crate ships it). |
| `crates/kornia-oxide-kernels/build.rs` | Scans `device/src` for `#[kernel]` items; with `ptx`, checks the stamp of `kernels.ptx` against `device/` and gates it. Writes `$OUT_DIR/kernels.ptx` + `$OUT_DIR/entries.rs`. Needs no toolchain. |
| `crates/kornia-oxide-kernels/src/lib.rs` | `PTX`, `IS_STUB`, `ENTRIES` and `entry::<NAME>` (the PTX entry name). |
| `crates/kornia-oxide-kernels/src/loader.rs` | Loader (`cuda` feature): one module per device, `__private::kernel(stream, entry::<NAME>) -> &'static CudaKernel`, lock-free after the first load and caching the load result, success or permanent failure (GPU older than sm_75, PTX rejected; any other failure, e.g. out of memory, is retried); refuses GPUs older than sm_75 and a second context of a device; `__private::load_ptx_many` for any PTX. |
| `crates/kornia-imgproc/src/cuda/<family>/` | The family's existing public launchers; only their kernel fetch changes. |
| `crates/kornia-imgproc/benches/bench_cuda_oxide.rs` | Every oxide kernel vs its CPU path; one `CASES` row per op and size. |
| `scripts/cuda-oxide/install-toolchain.sh` | Installs the toolchain below (local and CI share it). |
| `.github/actions/cuda-oxide-ptx` | CI: cached toolchain + `build_ptx`; used by the lint, wheel and Rust release workflows. |
| `scripts/cuda-oxide/orin-test-bench.sh` | Jetson: kornia-imgproc and kornia-3d parity tests (names derived from the PTX) + bench; `--base <ref>` A/B. |
| `crates/kornia-oxide-kernels/device/src/tsdf.rs`, `tsdf_ops.rs` | TSDF kernels (allocation, integration, raycast, marching cubes) over the shared `tsdf_core.rs` with `PtxOps` (inline `fma.rn`/`sqrt.rn`); launchers in `crates/kornia-3d/src/tsdf/cuda.rs`. No NVRTC fallback (see below). |

## How it builds

- `examples/build_ptx.rs` (kernel authors, CI, the release):
  1. checks the toolchain: the pinned toolchain via rustup, the backend `.so`
     and its `.backend` stamp (`<rev> <toolchain>`, written by the install
     script) against `device/`'s pins;
  2. stages `device/` under `target/kornia-oxide-kernels/` (as `Cargo.toml`;
     `device/` itself never holds one, or `cargo package` would drop it) and
     runs `cargo build --release --locked` there under the pinned toolchain
     (`RUSTC_BOOTSTRAP=1` for `-Z codegen-backend`) and the backend, with the
     caller's `CARGO_*`/`RUSTC*`/`RUSTFLAGS` removed (home, jobs and network
     settings kept);
  3. gates the PTX (below) and writes `crates/kornia-oxide-kernels/kernels.ptx`,
     whose first line is a stamp: an FNV-1a hash of `device/src`,
     `Cargo.toml.in`, `Cargo.lock`, `rust-toolchain.toml`, `sm_75` and the
     nested build's flags. Cold on an Orin at `-j2`: ~70 s; after a kernel
     edit: ~2 s.
- `build.rs` (every build): writes `entries.rs` from the `#[kernel]` scan
  (sorted; a duplicate name is an error). Without `ptx` the PTX is empty
  (`IS_STUB`). With `ptx` it reads `kernels.ptx` (or `$KORNIA_OXIDE_PTX`, e.g.
  for a git dependency), fails if its stamp does not match `device/` (an
  edited kernel without a rebuilt PTX), and gates it again. If the file is
  missing in a checkout or git dependency it warns and builds the stub, so
  launchers fall back to NVRTC (the TSDF family has none, see below); a packaged crate (the publish verify build,
  crates.io) or an explicit `$KORNIA_OXIDE_PTX` still fails.
- Release: the Rust release workflow builds the PTX, and
  `scripts/release_rust.sh` publishes the crate with `--features ptx
  --allow-dirty` (cargo counts the gitignored-but-included file as dirty), so
  the verify build checks the stamp inside the packaged copy. Before that it
  aborts if any other packaged file is modified, untracked or ignored.
- The PTX targets `sm_75` (PTX ISA 6.3): the driver JITs it for any
  Turing-or-newer GPU and any host CPU, so one file serves every wheel and
  platform. On Maxwell/Pascal (Jetson Nano/TX2) the loader refuses the
  module and each ported op runs its NVRTC fallback.
- Exception: the TSDF kernels are new, not ported, and have no NVRTC twin.
  `CudaTsdfVolume::new` / `CudaSubmapTsdf::new` return
  `TsdfError::KernelsUnavailable` on the stub PTX and
  `TsdfError::UnsupportedComputeCapability` below sm_75; callers keep the CPU
  `TsdfVolume` / `SubmapTsdf`.
- Nothing in a plain workspace build enables kornia-imgproc's `cuda`: the CUDA examples
  (`cuda-fusion`, `cuda-camera-sift`, `cuda-camera-preprocess`) have their own
  `cuda` feature and build only with `--features cuda`.

### PTX gate (`kornia-oxide-kernels/ptx_gate.rs`, run by `build_ptx` and `build.rs`)

- module: `.version 6.3`, `.target sm_75`; no `.extern` other than
  `.extern .shared`; the `.entry` set equals the scanned `#[kernel]` set;
- per `.entry` and per non-inlined `.func`: every `ld`/`st` names a state
  space (a generic access means address-space inference was lost); no
  `fma`/float `mad` unless it is an entry in `FMA_ALLOWED` (the TSDF
  kernels whose CPU twin calls `F32Ops::fma`); no libdevice (`__nv_*`)
  calls. A helper that trips this should be `#[inline(always)]`;
- float rules: every float `add`/`sub`/`mul` carries a rounding modifier
  (G1: a bare one may be fused by ptxas or the JIT); no `.ftz`, `.approx`,
  `div.full`, `rsqrt`/`sin`/`cos`/`ex2`/`lg2`/`tanh`, float `min`/`max` or
  `.sat` (G2; `rcp.rn` is allowed, it is how LLVM lowers `1.0 / x`); no
  float `atom`/`red` (G3); every `fma` of an allowed entry is `fma.rn.f32`
  between the `// begin inline asm` markers, i.e. an explicit `fma.rn` from
  `PtxOps`, never a contraction or another rounding (G4); each statement of
  a braced line (`{ .reg ..; add.f32 ..; }`) is checked;
- `tsdf_*` entries declare `.reqntid 256, 1, 1`
  (`#[launch_contract(domain = 1, block = (256, 1, 1))]`): the driver fails
  any other block shape (`.maxntid` is only an upper bound).

Errors read `gate: <function>: <reason>`. `kornia-oxide-kernels/tests/ptx_gate.rs`
covers it in the plain (non-CUDA) test suite.

## Toolchain

`scripts/cuda-oxide/install-toolchain.sh [PREFIX]` installs everything into
`PREFIX` (default `~/.cargo/cuda-oxide`) and writes `PREFIX/env.sh`; source it
before cargo when `PREFIX` is not the default. A backend already in `PREFIX` at
the right rev is reused, so CI caches `PREFIX`; the toolchain goes to rustup's
`RUSTUP_HOME`. It needs rustup; the backend archive is pinned and
sha256-checked. What it installs:

1. the toolchain pinned in `device/rust-toolchain.toml` (stable `1.99.1`,
   the one cuda-oxide v0.5.0 pins, run with `RUSTC_BOOTSTRAP=1`; with
   `rust-src`, `rustc-dev`, `llvm-tools`). The backend runs that
   toolchain's own `llc`/`opt` (LLVM 23), so no system LLVM;
2. the codegen backend `librustc_codegen_cuda.so`, built at the rev pinned in
   `device/Cargo.toml.in` (NVIDIA/cuda-rust `cuda-oxide/v0.5.0`, `32b93c1`;
   the script pins the archive's sha256 too). `build_ptx` refuses a backend
   whose `.backend` stamp names another rev or toolchain.

The kernel crate is **device-only**: it depends on `cuda-device` and on
`cuda-macros` with `default-features = false`, so `#[kernel]` emits no host
launch helpers and cuda-host / cuda-core / cuda-bindings (bindgen of `cuda.h`)
drop out of its lock (8 packages). That is why neither `cuda.h` nor libclang is
needed. Bump the pin only together with a re-run of the parity tests and the
bench.

**`CUDA_OXIDE_NO_FMA=1`.** This cuda-oxide contracts `fmul`+`fadd` into `fma`
by default (like `nvcc --fmad=true`); the CPU twins round each op, so
`build_ptx` always sets it on the nested build (an outer value cannot change
it) and the gate still rejects any `fma`. `f32::mul_add`/`sqrt` lower to
libdevice (`__nv_fmaf`), which the gate forbids: keep `PtxOps`' inline
`fma.rn`/`sqrt.rn` (`options(register_only)`).

### Compile-checking `cuda` without the toolchain

To run `cargo check`/`clippy` with `--features cuda` on a machine without the
pinned toolchain, point `KORNIA_OXIDE_PTX` at a placeholder: the stamp that
`build.rs` reports as expected, then one `ret`-only entry per `#[kernel]`.
**Compile and lint only**: on a GPU these kernels do nothing, so never run
tests or benches with it. Regenerate it after any change under `device/`.

```bash
dev=crates/kornia-oxide-kernels/device
ph=$PWD/target/placeholder.ptx; mkdir -p target; : > "$ph"
stamp=$(KORNIA_OXIDE_PTX=$ph cargo check -q -p kornia-oxide-kernels --features ptx 2>&1 \
  | grep -o '// kornia-oxide-kernels source fnv1a64 [0-9a-f]*' | head -1)
{ echo "$stamp"; printf '.version 6.3\n.target sm_75\n.address_size 64\n'
  for e in $(grep -rh -A1 '#\[kernel\]' "$dev/src" | grep -o 'fn [a-z0-9_]*' | cut -c4-); do
    printf '.visible .entry %s()\n{\n\tret;\n}\n' "$e"
  done; } > "$ph"
export KORNIA_OXIDE_PTX=$ph
```

### Guards on the shared TSDF core

`device/src/tsdf_core.rs` is compiled twice, by the device crate and, through
`#[path]`, by this crate's host library (kornia-3d's CPU path), so it must stay
`no_std`, free of `alloc` and of any float op whose bits differ between the two.
Two guards, neither needing the toolchain or a GPU:

- `no_std`: `rustup target add aarch64-unknown-none` once, then
  `cargo build -p kornia-oxide-kernels --target aarch64-unknown-none`. A host
  build accepts `extern crate std;`, a bare-metal one does not (CI: the "CUDA
  features" job of `rust_lint.yml`).
- clippy `disallowed-methods` in `crates/kornia-oxide-kernels/clippy.toml`:
  `f32::{min, max, clamp, mul_add, sqrt, floor}`. `cargo clippy -p
  kornia-oxide-kernels -- -D warnings` covers min/max/clamp, and the
  `--features cuda` run (CI) the std-only `mul_add`/`sqrt`/`floor`. The fused
  multiply-add and square root come from `F32Ops`, the floor from `floor_i32`.

## Adding a kernel / migrating an NVRTC family

A second kernel PR (e.g. bicubic resize) does exactly this; nothing else:

1. **Kernel.** Add `#[kernel] pub unsafe fn <name>` to
   `crates/kornia-oxide-kernels/device/src/<family>.rs` (new family: add the
   file and `mod <family>;` to `main.rs`); `entry::<NAME>` appears by itself. `<name>` is the NVRTC entry it replaces, exactly; same
   parameters in the same order, so the existing launch code drives it.
   Rebuild the PTX with `cargo run -p kornia-oxide-kernels --example
   build_ptx`; until then any `ptx` build fails with a stale-stamp error.
   - raw pointers, not slices (slices lose the address space and add a bounds
     branch: 12-13% on resize upscale);
   - **all loads before the first store**: cuda-oxide emits `noalias` only for
     slice parameters, so raw-pointer loads/stores still serialize when
     interleaved (2x on resize upscale);
   - constants by value: a `#[repr(C)]` struct parameter is one byval
     `.param`, read in place (no upload, no dependent global load);
   - **zero stack frame**: no runtime-indexed local array (a `SharedArray`
     copied into `[T; N]`, `a[axis] = ..`, `f[i] = ..` in a loop); use
     selects or array literals. Check with `ptxas -v -arch=sm_87` on
     `kernels.ptx` (the build never runs ptxas);
   - `#[launch_contract(domain = 1, block = (256, 1, 1))]`, above
     `#[kernel]`, on any kernel sized for 256 threads (`SharedArray<_, 256>`,
     8-warp loops); the gate requires its `.reqntid` on `tsdf_*` entries;
   - shared memory: index `S[i]` or use `SharedArray::as_raw_mut_ptr(&raw mut
     S)`; never hold `&T`/`&[T]` into a slot across `sync_threads()` (reads
     merge). Block-wide ordered scans: `shuffle_up_sync` prefix sums per warp
     plus a shared per-warp total scan (`thread_scan`/`block_scan` in
     `tsdf.rs`), not a tid-0 loop;
   - mirror each constant with a comment naming the CPU constant it copies;
   - backend gaps: `Ord::min` works; `f32::min`/`max` compile but the gate
     (G2) rejects them; `to_int_unchecked` does not compile (use `as`); no
     `__ldg` (a no-op on sm_87 anyway); `redux.sync` needs sm_80 (not in the
     sm_75 PTX); `SharedArray` indexing is checked at v0.5.0.
2. **Launcher.** In the family's public launcher replace the NVRTC kernel fetch
   with `oxide::__private::kernel(stream, oxide::entry::<NAME>)` (`use
   kornia_oxide_kernels as oxide`; a crate other than kornia-imgproc also enables
   `kornia-oxide-kernels/cuda` and `ptx` in its `cuda` feature) and **keep the
   NVRTC source as the fallback** when that returns an error (pre-sm_75 GPU,
   stub PTX, failed load), as `gray.rs` does. Validation and launch geometry
   stay; no new public API. Test the fallback by forcing it
   (`gray_from_rgb_u8_nvrtc_fallback_bit_exact`).
3. **Tests.** A family test named `<name>_bit_exact` on the public launcher,
   with the CPU path as the reference (never a test-written one): every tail
   length of the per-thread vector width, 1xN / Nx1 / odd sizes, at least one HD
   size, a sentinel-filled oversized `dst`, and the degenerate inputs (zero
   size, overflowing size -> `Err`). `orin-test-bench.sh` fails if an entry has
   no passing `<name>*bit_exact` test, and the kornia-oxide-kernels loader tests
   must pass with real PTX.
4. **Bench.** One `CASES` row per size in
   `crates/kornia-imgproc/benches/bench_cuda_oxide.rs`.
5. **Numbers.** One row and a short section in `docs/benchmark-cuda-oxide.md`,
   including `orin-test-bench.sh --base origin/main` (main's NVRTC kernel vs
   the branch). Merge bar: at 4K on an Orin with clocks locked, no regression
   beyond ~2%.
6. **FMA.** Add the entry to `FMA_ALLOWED` only if its CPU twin uses an
   explicit `mul_add`/`fmaf`; on the device that fma must be inline
   `fma.rn` (the TSDF core's `PtxOps`), which the gate checks.
7. **Never commit PTX** (`*.ptx`/`*.cubin`); CI fails if one is tracked.

The old spike layout (root-level `oxide-kernels/`, committed `.ptx`, a
`OnceLock` per module) does not apply: one crate, one module, generated entry
names.

### End state

When the last NVRTC family is ported: delete `CudaKernel::compile*`,
`KernelCache`, `KernelCell`/`KernelSuiteCell` and `CUDA_COLOR_COMMON`, and drop
cudarc's `nvrtc` feature.

## Benchmark protocol

`benches/bench_cuda_oxide.rs` (`cargo bench -p kornia-imgproc --bench
bench_cuda_oxide --features cuda`, or `orin-test-bench.sh`; `harness = false`,
like the other CUDA benches): owned stream, GPU
output checked against the CPU output, warmup, then 5 cycles alternating arm
order; the GPU arm is 5 rounds x 100 launches between CUDA events (kernel time,
no transfers), the CPU arm the same count on the wall clock; each cycle keeps
its fastest round. Reported: min, median and spread of the cycle minima, GB/s,
and the GPU clock seen after each round. `--base <ref>` builds the same bench
at `<ref>` in a separate worktree and target dir and alternates the binaries.
Record power mode, CUDA/driver versions and whether clocks were locked
(`sudo jetson_clocks`); with unlocked clocks say so.

## PR checklist

- [ ] `scripts/cuda-oxide/orin-test-bench.sh --base origin/main` passes; paste the test lines and tables.
- [ ] Row + section in `docs/benchmark-cuda-oxide.md`.
- [ ] `cargo clippy --all-targets -p kornia-oxide-kernels --features ptx -- -D warnings`, the same for `-p kornia-imgproc --features cuda`, `cargo fmt --all --check`.
- [ ] CI `Check - CUDA features` green (it builds and gates the PTX).
