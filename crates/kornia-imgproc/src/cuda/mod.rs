//! Experimental GPU-accelerated image processing kernels.
//!
//! Backed by native CUDA kernels compiled at runtime via NVRTC, using `cudarc`
//! for device memory and launches. The whole module is gated on the `cuda`
//! feature at its declaration in `lib.rs`.

/// Elementwise image enhancement kernels.
pub mod enhance;

/// Fused Harris response on shared-memory tiles.
pub mod harris;

/// Native CUDA downscale kernels using `__ldg` read-only cache.
pub mod resize;

/// Native CUDA u8 resize kernels (integer LUT-driven, byte-exact with the
/// CPU u8 fast paths).
pub mod filter;
pub mod resize_u8;

/// Native CUDA warp-affine kernels (bilinear and nearest-neighbor).
pub mod warp_affine;

/// Native CUDA u8 warp-affine kernel (Q16/Q10 fixed point, byte-exact with
/// the CPU `warp_affine_u8`).
pub mod warp_affine_u8;

/// Native CUDA warp-perspective kernels (homography, bilinear / nearest / bicubic / Lanczos-3).
pub mod warp_perspective;

/// Native CUDA u8 warp-perspective kernel (direct rational coords + Q10
/// fixed point, byte-exact with the CPU `warp_perspective_u8`).
pub mod warp_perspective_u8;

/// Native CUDA u8 warp-affine and warp-perspective kernels with nearest
/// sampling (byte-exact with the CPU nearest arms).
pub(crate) mod warp_u8_nearest;

/// Native CUDA remap kernel — generic warp via precomputed coordinate maps.
pub mod remap;

/// Native CUDA color-space conversion kernels.
pub mod color;

/// Native CUDA SIFT scale-space, detector, descriptor and matcher.
pub mod sift;

/// Bilateral-filter kernel (byte-exact vs the CPU path).
pub mod bilateral;

/// Canny edge-detection kernels (byte-exact vs the CPU path).
pub mod canny;

/// Connected-component labeling kernels (label-identical to the CPU
/// union-find numbering).
pub mod ccl;

/// CLAHE LUT-build + blend kernels (byte-exact vs the CPU path).
pub mod clahe;
pub mod histogram;

/// Median-blur sorting-network kernels (byte-exact vs the CPU path).
pub mod median;

/// Flying-pixel mask and removal kernels (bit-identical to the CPU `depth`
/// ops).
pub(crate) mod depth;
/// Flip kernels (byte-exact vs the CPU path).
pub(crate) mod flip;
/// Label-boundary erosion kernels (identical to the CPU
/// `morphology::erode_label_boundaries`).
pub(crate) mod label_boundaries;
/// Native CUDA u8 morphology kernels (dilate / erode, byte-exact with the
/// CPU ops).
pub mod morphology;
pub mod pyramid;

/// Residency-aware dispatch machinery shared by all device-capable ops.
pub(crate) mod dispatch;

/// FKL-style kernel fusion engine (register-flow stage composition).
pub mod fusion;

use std::sync::Arc;

use cudarc::driver::{CudaContext, LaunchConfig};
use kornia_tensor::CudaKernel;

/// Default thread block for the 2D geometry kernels: a full warp per output
/// row for coalesced writes, 8 rows per block.
pub(crate) const BLOCK_W: u32 = 32;
pub(crate) const BLOCK_H: u32 = 8;

/// Build the 2D launch configuration, clamping the default block to the image
/// so tiny outputs don't waste threads. `block_dim` components are assumed
/// non-zero — enforced by [`check_geometry`], which every launcher calls first.
pub(crate) fn make_config(
    dst_width: u32,
    dst_height: u32,
    block_dim: Option<(u32, u32)>,
) -> LaunchConfig {
    let (bw, bh) = block_dim.unwrap_or_else(|| (BLOCK_W.min(dst_width), BLOCK_H.min(dst_height)));
    LaunchConfig {
        block_dim: (bw, bh, 1),
        grid_dim: (dst_width.div_ceil(bw), dst_height.div_ceil(bh), 1),
        shared_mem_bytes: 0,
    }
}

/// Generate a per-module CUDA error enum (`Cuda(String)` +
/// `SliceTooSmall`) plus its `check_slice` helper — the shape every
/// launcher module shares. Public error types stay per-module (API
/// compatibility); only the definition is centralized.
macro_rules! define_cuda_error {
    ($(#[$meta:meta])* $name:ident, $msg:literal) => {
        $(#[$meta])*
        #[derive(Debug, thiserror::Error)]
        pub enum $name {
            /// CUDA driver / compile / launch error.
            #[error($msg)]
            Cuda(String),
            /// A slice is smaller than required.
            #[error("device slice '{what}' length {got} < required {need}")]
            SliceTooSmall {
                /// Which operand was too small.
                what: &'static str,
                /// Actual length (elements).
                got: usize,
                /// Required length (elements).
                need: usize,
            },
        }

        impl $name {
            fn check_slice(
                what: &'static str,
                got: usize,
                need: usize,
            ) -> Result<(), $name> {
                if got < need {
                    return Err($name::SliceTooSmall { what, got, need });
                }
                Ok(())
            }

            /// Once-compiled kernel accessor for parameter-free kernels
            /// (modules with keyed caches roll their own).
            #[allow(dead_code)]
            fn get_kernel(
                cell: &'static kornia_tensor::kernel_cache::KernelCache<CudaKernel>,
                ctx: &Arc<CudaContext>,
                src: &str,
                name: &str,
            ) -> Result<&'static CudaKernel, $name> {
                $crate::cuda::get_kernel_cached(cell, ctx, src, name).map_err($name::Cuda)
            }
        }

        impl From<cudarc::driver::DriverError> for $name {
            fn from(e: cudarc::driver::DriverError) -> Self {
                $name::Cuda(e.to_string())
            }
        }
    };
}
pub(crate) use define_cuda_error;

/// Shared once-compiled kernel accessor for modules whose kernels have no
/// shape parameters: compile on the first use on `ctx`'s device, hand out
/// the cached reference afterwards. The `String` error is mapped into the
/// module's error type at the call site.
pub(crate) fn get_kernel_cached(
    cell: &'static kornia_tensor::kernel_cache::KernelCache<CudaKernel>,
    ctx: &Arc<CudaContext>,
    src: &str,
    name: &str,
) -> Result<&'static CudaKernel, String> {
    cell.get_or_init(ctx, || try_compile_with_l1(ctx, src, name))
}

/// Compile a kernel and set `CU_FUNC_CACHE_PREFER_L1` (none of the geometry
/// kernels use shared memory, so give the space to L1 for `__ldg` hit rate).
pub(crate) fn try_compile_with_l1(
    ctx: &Arc<CudaContext>,
    src: &str,
    fn_name: &str,
) -> Result<CudaKernel, String> {
    let k = CudaKernel::compile(ctx, src, fn_name)
        .map_err(|e| format!("failed to compile {fn_name}: {e}"))?;
    let _ = k.prefer_l1_cache();
    Ok(k)
}

/// Validate the launch geometry shared by every warp/resize launcher: all
/// image dimensions non-zero (zero dims would underflow the kernels' `-1u`
/// clamps) and, when a `block_dim` override is given, both components non-zero
/// (a zero component would divide-by-zero in [`make_config`]).
pub(crate) fn check_geometry(
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    block_dim: Option<(u32, u32)>,
) -> Result<(), String> {
    if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
        return Err("image dimensions must be non-zero".into());
    }
    if block_dim.is_some_and(|(bw, bh)| bw == 0 || bh == 0) {
        return Err("block_dim components must be non-zero".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cudarc::driver::CudaContext;

    use super::color::{
        hsv_hls::launch_hsv_from_rgb_f32, misc::launch_sepia_from_rgb_f32, test_utils::pattern_f32,
    };
    use super::histogram::launch_apply_lut_u8;

    /// One launcher per kernel cache helper gives on a second device what it
    /// gave on the first: `get_kernel_cached`, `color::get_kernel` and
    /// `color::get_kernel_suite`.
    #[test]
    fn cached_kernels_are_per_device() {
        if CudaContext::device_count().unwrap() < 2 {
            eprintln!("skipped: needs two CUDA devices");
            return;
        }
        const N: usize = 1000;
        let gray: Vec<u8> = (0..N).map(|i| i as u8).collect();
        let lut: Vec<u8> = (0..=255).rev().collect();
        let rgb = pattern_f32(3 * N);

        let run = |ordinal| {
            let ctx = CudaContext::new(ordinal).unwrap();
            let stream = ctx.default_stream();
            let (src, table) = (
                stream.clone_htod(&gray).unwrap(),
                stream.clone_htod(&lut).unwrap(),
            );
            let mut mapped = stream.alloc_zeros::<u8>(N).unwrap();
            launch_apply_lut_u8(&ctx, &stream, &src, &mut mapped, &table, N).unwrap();

            let src = stream.clone_htod(&rgb).unwrap();
            let mut sepia = stream.alloc_zeros::<f32>(3 * N).unwrap();
            launch_sepia_from_rgb_f32(&stream, &src, &mut sepia, N).unwrap();
            let mut hsv = stream.alloc_zeros::<f32>(3 * N).unwrap();
            launch_hsv_from_rgb_f32(&stream, &src, &mut hsv, N).unwrap();

            (
                stream.clone_dtoh(&mapped).unwrap(),
                stream.clone_dtoh(&sepia).unwrap(),
                stream.clone_dtoh(&hsv).unwrap(),
            )
        };

        let first = run(0);
        let expected: Vec<u8> = gray.iter().map(|&v| 255 - v).collect();
        assert_eq!(first.0, expected);
        assert_eq!(run(1), first);
    }
}
