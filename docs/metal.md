# Metal

## Requirements and feature flags

Metal requires macOS 15.0+ or iOS 18.0+ for MSL 3.2, safe math mode and
precise floating-point functions. No specific `Apple*` GPU family is required.
The backend is gated by `#[cfg(all(feature = "metal", target_vendor = "apple"))]`.

Enable `metal` on the highest-level crate you use. All three default to off.
With `metal` off or on any non-Apple target, Cargo adds zero Metal crates.

| Feature | Enables |
| --- | --- |
| `kornia-tensor/metal` | Shared buffers, kernels and `std` |
| `kornia-image/metal` | `kornia-tensor/metal` and `std` |
| `kornia-imgproc/metal` | `["kornia-image/metal", "kornia-tensor/metal"]` |

## Memory model, host views, and recovery

Shared buffers (`StorageModeShared`) report `MemoryDomain::Device { id: 0 }`
and `Backend::Metal`. This is the D20 host-access rule. Ordinary `as_slice`
and `as_slice_mut` panic to prevent CPU access from racing pending GPU work.

For a contiguous host `rgb: Image<u8, 3>`, use one context for both buffers.

```rust
use kornia_image::{Image, metal::MetalContext};
use kornia_imgproc::color::gray_from_rgb;
let ctx = MetalContext::system_default()?;
let src = rgb.to_metal(&ctx)?;
let mut dst = Image::<u8, 1>::zeros_metal(rgb.size(), &ctx)?;
gray_from_rgb(&src, &mut dst)?;
let pixels = dst.metal_host_view()?;
```

- `Tensor::to_metal` and `Image::to_metal` copy contiguous host data into a new buffer.
- `kornia_tensor::zeros_metal(shape, &ctx)` and `Image::zeros_metal(size, &ctx)` allocate zero-filled buffers.
- `metal_host_view` and `metal_host_view_mut` wait before borrowing without a copy.
  The mutable view requires exclusive, writable storage.
- `metal_to_host` waits and returns an independent host copy.
- `metal_context` returns the owning context without waiting, or `None` for other storage.

Unsafe `kornia_tensor::from_metal_nocopy` requires a non-null, type-aligned pointer
even for empty tensors. Nonempty tensors need page-aligned, initialized, writable
whole pages the device can wrap exactly. Retain the mapping via `keepalive` until
drop waits for the context and releases the buffer. Until then, allow no second
tensor or access through other pointers or `keepalive`. Wait for raw Metal commands
yourself before host access or drop.

A failed command permanently blocks host views on every buffer owned by that
context and its clones. Create a fresh `MetalContext::system_default()` and
re-upload the original host data with `to_metal`.

`ImageError` is `#[non_exhaustive]`. Its `ImageError::Metal(String)` variant
exists on every target regardless of features. `MemoryDomain` is unchanged.

## Dispatch rules and adding a Metal kernel

| Source and destination | [`metal::dispatch::pair_residency`](../crates/kornia-imgproc/src/metal/dispatch.rs) |
| --- | --- |
| `(Metal, Metal)` | `Residency::Metal(&MetalContext)` using the source context |
| `(Metal, Metal)` with `src.metal_context() == None` | `ImageError::Metal("missing source context")` |
| `(Host, Host)`, `(Cuda, Cuda)` | `Residency::NotMetal` continues to the next path |
| `(Unified, Unified)` with `Backend::Cuda` | `Residency::NotMetal` because `is_device` checks `is_device_accessible()` |
| Mixed residency or backends | `ImageError::MixedResidency` |

With `cuda,metal`, [`cuda::dispatch`](../crates/kornia-imgproc/src/cuda/dispatch.rs)
checks the backend before looking up CUDA streams. `pair_residency` rejects
mixed pairs and reports a missing kernel for two Metal images. `single_residency`
reports the same error for one Metal image. `device_exec_for` requires a
device-accessible CUDA destination or returns `ImageError::MixedResidency`.

**Known limitation with `cuda,metal`.** For `Rgb8::convert(&mut Gray8)`,
[`convert.rs`](../crates/kornia-imgproc/src/color/convert.rs) calls
[`color::cuda_dispatch::pair_residency`](../crates/kornia-imgproc/src/color/cuda_dispatch.rs#L12),
a re-export of `cuda::dispatch::pair_residency`, before reaching `gray_from_rgb`.
A Metal pair returns `ImageError::Metal("operation has no Metal kernel".into())`.
Call `gray_from_rgb` or `gray_from_rgb_u8` directly on the images.

1. **Wire the kernel into the public operation.** Put the shader in
   `crates/kornia-imgproc/src/metal/<family>/<op>.metal` and its launcher in
   `crates/kornia-imgproc/src/metal/<family>/<op>.rs`, as in
   [`color/gray.metal`](../crates/kornia-imgproc/src/metal/color/gray.metal) and
   [`color/gray.rs`](../crates/kornia-imgproc/src/metal/color/gray.rs).
   Add `pub(crate) mod <op>;` to
   [`crates/kornia-imgproc/src/metal/<family>/mod.rs`](../crates/kornia-imgproc/src/metal/color/mod.rs).
   For a new family, also add `pub(crate) mod <family>;` to
   [`crates/kornia-imgproc/src/metal/mod.rs`](../crates/kornia-imgproc/src/metal/mod.rs).

   In the supported dtype's implementation, place `try_metal!` on its own line
   before any host slice access and **every** CUDA residency check, whether
   through `try_device!` or a direct call to `cuda::dispatch::pair_residency`.
   [`resize`](../crates/kornia-imgproc/src/resize/mod.rs#L137) and
   [`warp_affine`](../crates/kornia-imgproc/src/warp/affine.rs#L161) call
   `cuda::dispatch::pair_residency` directly without `try_device!`.
   For the RS03 pilot, follow [`resize_fast_u8`](../crates/kornia-imgproc/src/resize/mod.rs#L268)
   to [`resize_fast_u8_aa`](../crates/kornia-imgproc/src/resize/mod.rs#L377).
   Its Metal branch runs before the CUDA check. With nonempty input and output,
   the Metal launcher admits packed RGB bilinear resize and calls
   [`resize_u8_path`](../crates/kornia-imgproc/src/resize/mod.rs#L311) to select
   generic bilinear or one of the exact 2× paths. Leave CUDA lines untouched.
   The following call comes from the
   [`u8` grayscale entry point](../crates/kornia-imgproc/src/color/gray/mod.rs).

   ```rust
   crate::try_metal!(src, dst, |ctx| crate::metal::color::gray::gray_from_rgb_u8(
       src, dst, ctx
   ));
   ```

2. **Validate inputs in the launcher.** Validate the dimensions the operation
   requires. Use `check_size` for same-size operations such as `gray_from_rgb`.
   For resize or warp, check source and destination dimensions independently.
   Compute the grid size from the output with `dst.size().checked_len(1)`
   and narrow it with `u32::try_from`. For each image,
   check `shape[2] == C`, require `is_standard_layout()` and call `check_layout()`
   to verify the storage covers the layout.
3. **Compile the shader.** Load the source with `include_str!("<op>.metal")`
   and pass it with the context and shader function name to `MetalKernel::compile`.
   It caches pipelines per context by source and function name and prepends
   `#include <metal_stdlib>`, `using namespace metal;` and
   `#pragma METAL fp contract(off)`. Keep that pragma on line 1 of every
   kernel file, as in [`gray.metal`](../crates/kornia-imgproc/src/metal/color/gray.metal).
   For `f32` kernels, results match CPU bits as long as no input, intermediate
   product, or result is subnormal, because subnormal `f32` values can flush to
   zero of either sign on Apple Silicon even with `#pragma METAL fp contract(off)`,
   safe math mode, and precise floating-point functions.
4. **Bind and dispatch.** Build `args` with `MetalArg::read`, `MetalArg::write` and
   `MetalArg::bytes` in shader order. Immediately above
   `unsafe { kernel.dispatch_1d(&args, npixels) }`, add a `// SAFETY:` comment
   justifying bounds, types, alignment and disjoint writes.

   `MetalContext` has no public `PartialEq` or `same_context`. Let
   `MetalKernel::dispatch_1d` check every buffer against the kernel's context.
   It rejects foreign buffers even when `threads == 0`. For resize, an empty
   destination skips tap construction and dimension narrowing. Check both packed
   layouts and call `dispatch_1d` with zero threads and placeholder parameters.
   It validates context identity before any command buffer is created. An empty
   source with a nonempty destination goes through
   `resize_u8_path` to get the host size error before narrowing unused extents.

   The [resize launcher](../crates/kornia-imgproc/src/metal/resize/resize_fast_u8.rs)
   obtains generic bilinear taps from the CPU's `bilinear_axis_lut`. Pack one
   pair of `u32` values per destination coordinate (source offset, Q14 weight of
   the second tap), all x pairs followed by all y pairs. Upload the table with
   `Tensor::to_metal` and bind it at buffer index 3. The command buffer retains the
   Metal
   allocation through execution, so the local table tensor can drop after
   submission. Exact 2× paths use an unused inline placeholder at that index.
5. **Add a parity test** under `crates/kornia-imgproc/tests/`, following
   [`metal_gray.rs`](../crates/kornia-imgproc/tests/metal_gray.rs). Start the file
   with `#![cfg(all(feature = "metal", target_vendor = "apple"))]`. Call the
   public function on CPU and Metal images, using the CPU output as the reference
   for odd sizes, `1xN`, `Nx1`, `1920x1080` and empty images. Check that a 64-byte
   output guard stays intact. Verify that the operation rejects violations of its
   size contract, such as unequal sizes for `gray_from_rgb` or invalid dimensions
   for resize or warp. Also verify that it rejects
   mixed residency, oversized grids, short storage and foreign contexts (even
   on empty grids). For an unsupported dtype or operation, assert that the
   slice guard panics before the CPU reads Metal pixels.

## Pilot kernel (`gray_from_rgb` `u8`)

Each thread converts one packed RGB pixel to one byte using rounded Q14 arithmetic,
matching [`crates/kornia-imgproc/src/color/gray/kernels.rs`](../crates/kornia-imgproc/src/color/gray/kernels.rs).

`((4899u * r + 9617u * g + 1868u * b + 8192u) >> 14)`

[`crates/kornia-imgproc/tests/metal_gray.rs`](../crates/kornia-imgproc/tests/metal_gray.rs)
compares CPU and Metal bytes for odd sizes, `1xN`, `Nx1`, `1920x1080` and empty
images. It checks a 64-byte output guard, shape and residency mismatches,
oversized grids, short storage and foreign contexts, including empty grids.
Unsupported `f32` input panics at the slice guard before the CPU reads pixels.

## Testing and CI

Run locally on a Mac with a Metal device.

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p kornia-tensor --features metal,dlpack
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p kornia-image --features metal,dlpack
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p kornia-imgproc --features metal --test metal_gray
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p kornia-imgproc --features metal --lib metal::dispatch::tests
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --locked -p kornia-imgproc --features cuda,metal --lib cuda::dispatch::tests
```

In [`.github/workflows/rust_lint.yml`](../.github/workflows/rust_lint.yml),
`Lint and test Metal crates` on `macos-15` runs Clippy and tests with
`--features metal,dlpack` for `kornia-tensor` and `kornia-image`, and
`--features metal` for `kornia-imgproc`. The `--features cuda,metal` check is local only.

## G1 dependency and build-cost measurements

[@Jainabhi90 measured these costs](https://github.com/kornia/kornia-rs/issues/1586#issuecomment-8101063843)
at `a282577f` on an Apple M4 (10 CPU cores), macOS 26.6.2 (25G83),
`rustc/cargo 1.100.1`, with 10 build jobs on AC power.

Run `cargo tree -p kornia-tensor --edges normal --prefix none --locked | sort -u`
for Off. For On, insert `--features metal` before the pipe. Unique versions include
the root crate while unique dependencies exclude it. Clean release builds alternated
off/on for three runs each, using fresh target directories.

| Metal | Tree lines | Unique versions | Unique deps | Median wall | Median user CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 16 | 14 | 13 | 3.18 s | 4.55 s |
| On | 24 | 20 | 19 | 3.76 s | 6.84 s |

Cargo's `(*)` duplicate-edge markers account for the extra lines (two off, four on).
Median wall time rose by 0.58 s (+18.2%). The ranges overlap and the machine
had moderate background load. The default tree was unchanged from `14f1a31a`.
Enabling `metal` adds six normal dependencies on Apple targets.
The supplemental Linux check found zero added normal dependencies with `--features metal`.

[@edgarriba accepted G1's dependency and build-cost measurements](https://github.com/kornia/kornia-rs/issues/1586#issuecomment-8101125368).

## G2 pilot criteria ([#1586](https://github.com/kornia/kornia-rs/issues/1586))

1. CL01 `gray_from_rgb` `u8`, RS03 `resize_fast_u8` (one entry) and WP01
   `warp_affine` (`f32` bilinear, `C=3`) each pass parity under their row's contract.
2. Report one end-to-end zero-copy measurement from a real M-series Mac.
3. The third pilot PR touches no shared file.
4. Someone who did not write the plumbing can implement a kernel using this recipe alone.

### G2 timing on Apple M4

For individual pilot operations, put the measured timings and timing boundaries
in the PR description. For the end-to-end G2 measurement, post the result on
[#1586](https://github.com/kornia/kornia-rs/issues/1586). Time the resident chain
through the final synchronized CPU view, including per-call coefficient
construction and upload. Warm up the pipeline outside the timed samples.

[One release run on Apple M4](https://github.com/kornia/kornia-rs/issues/1586#issuecomment-8133811745)
used commit `b345e3b6` and 31 alternating CPU and Metal sample pairs after four
warmup pairs. It resized 1920×1080 RGB to 1280×720 with bilinear interpolation,
converted to grayscale and read the result on the CPU. The Metal input used
`from_metal_nocopy`. Both kernels ran on one queue with a resident intermediate
image. One final `metal_host_view` synchronized and borrowed the output. The final pixels
matched the CPU output byte for byte. Median latency was 0.682458 ms on CPU and
1.348959 ms on Metal: 1.98× slower than CPU for this workload. Metal remains
at the pilot scope.
