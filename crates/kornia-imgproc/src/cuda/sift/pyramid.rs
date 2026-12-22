//! Scale-space construction for CUDA SIFT: base-image upsample, separable
//! Gaussian blur, and the nearest-neighbour octave subsample.
//!
//! Every launcher validates the geometry and slice lengths it depends on
//! rather than trusting its caller: these are `pub` entry points reachable from
//! outside the pipeline, so a kernel precondition checked only by the caller is
//! a memory-safety hazard for anyone else.
//!
//! # These are not the generic filters, despite the names
//!
//! Investigated 2026-07-27 and rejected: routing this module's blurs through
//! [`crate::cuda::filter::launch_separable_filter_f32`], or the octave
//! subsample through [`crate::cuda::pyramid::launch_pyrdown_f32`], **cannot**
//! preserve the bit-exactness contract. Four independent mismatches, any one of
//! which is disqualifying:
//!
//! | | `cuda/filter.rs` | here |
//! |---|---|---|
//! | border | constant-zero, out-of-range taps skipped | `BORDER_REFLECT_101` |
//! | accumulation | ascending taps, plain `acc += v * k` | column pass sums the **symmetric pair first**, then one FMA |
//! | taps | a device `CudaSlice` | baked as literals per shape (`__constant__` measured ~3x worse) |
//! | fusion | none | the DoG subtraction is folded into the vertical pass |
//!
//! The border difference alone changes every pixel within `ksize / 2` of an
//! edge, which at this module's largest kernel (27 taps) is most of the frame's
//! margin. The accumulation order is not stylistic either: the pair-sum-then-FMA
//! shape was established by diffing against the reference's own dumped
//! intermediates, and getting it wrong shifts every layer of the pyramid.
//!
//! `launch_pyrdown_f32` additionally blurs before decimating; the octave
//! subsample here is a bare stride-2 pick, because an extra blur breaks parity
//! with the reference.
//!
//! So SIFT's blur is not a specialisation of the generic separable filter — it
//! is a different filter with a similar name. Teaching the generic path
//! reflect-101 *and* pair-summing *and* baked taps would leave two
//! implementations behind one signature, which is worse than two honest ones.
//!
//! [`launch_sift_downsample_nearest_cuda_view`] should stay here too, even
//! though its *arithmetic* is general — a bare stride-2 pick. Arithmetic is the
//! wrong test; the contract is what binds:
//!
//! * Beside `pyrdown`/`pyrup` it would alias the very thing it is not. Those
//!   blur before decimating, which is the Gaussian-pyramid contract a caller
//!   reaching into that module expects. Skipping the blur is deliberate here and
//!   breaks parity with the reference, so a neighbour that silently omits it is
//!   the same name-collision trap this section exists to warn about.
//! * It is coupled to the octave geometry: the pipeline's `cw / 2` integer
//!   truncation, which the CPU twin mirrors and the OpenCV tests pin. Publishing
//!   it means publishing that truncation as a contract.
//! * It has exactly one caller and no prospect of a second.
//!
//! Moving it would widen the public surface for no consumer, days after that
//! surface was deliberately narrowed from 30 names to 16.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut};

use super::kernels::{
    blur_h_src, blur_h_tiled_src, blur_hv_fused_src, blur_v_tiled_src, dog_src,
    downsample_nearest_src, get_or_compile, upsample2x_src,
};
use super::SiftCudaError;
use crate::cuda::make_config;

/// Cheap, order-sensitive digest of the coefficient bits, so two kernels with
/// the same tap count but different sigmas never collide in the kernel cache.
fn kernel_digest(kernel: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &c in kernel {
        h ^= c.to_bits() as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn check_dims(w: u32, h: u32) -> Result<(), SiftCudaError> {
    if w == 0 || h == 0 {
        return Err(SiftCudaError::Geometry(
            "image dimensions must be non-zero".into(),
        ));
    }
    Ok(())
}

fn check_len(slice_len: usize, need: usize) -> Result<(), SiftCudaError> {
    if slice_len < need {
        return Err(SiftCudaError::SliceTooSmall {
            got: slice_len,
            need,
        });
    }
    Ok(())
}

/// Double the image in both axes to form the base of octave 0.
///
/// `dst` must hold at least `4 * src_width * src_height` elements.
pub fn launch_sift_upsample2x_cuda_view(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaView<'_, f32>,
    dst: &mut CudaViewMut<'_, f32>,
    src_width: u32,
    src_height: u32,
) -> Result<(), SiftCudaError> {
    check_dims(src_width, src_height)?;
    check_len(src.len(), (src_width as usize) * (src_height as usize))?;
    let (dw, dh) = (src_width * 2, src_height * 2);
    check_len(dst.len(), (dw as usize) * (dh as usize))?;

    let kernel = get_or_compile(ctx, "sift_upsample2x", upsample2x_src, "sift_upsample2x")?;
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&src_width)
        .arg(&src_height)
        .launch_2d(dw, dh, make_config(dw, dh, None))
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Horizontal (row) pass of the separable Gaussian.
pub fn launch_sift_blur_h_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    check_dims(width, height)?;
    if gauss_kernel.is_empty() || gauss_kernel.len().is_multiple_of(2) {
        return Err(SiftCudaError::Geometry(format!(
            "gaussian kernel length must be odd and non-zero, got {}",
            gauss_kernel.len()
        )));
    }
    let need = (width as usize) * (height as usize);
    check_len(src.len(), need)?;
    check_len(dst.len(), need)?;

    let key = format!(
        "sift_blur_h:{}:{:016x}",
        gauss_kernel.len(),
        kernel_digest(gauss_kernel)
    );
    let kernel = get_or_compile(ctx, &key, || blur_h_src(gauss_kernel), "sift_blur_h")?;
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_2d(width, height, make_config(width, height, None))
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Vertical (symmetric column) pass of the separable Gaussian.
pub fn launch_sift_blur_v_cuda_view(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaView<'_, f32>,
    dst: &mut CudaViewMut<'_, f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    check_dims(width, height)?;
    if gauss_kernel.is_empty() || gauss_kernel.len().is_multiple_of(2) {
        return Err(SiftCudaError::Geometry(format!(
            "gaussian kernel length must be odd and non-zero, got {}",
            gauss_kernel.len()
        )));
    }
    let need = (width as usize) * (height as usize);
    check_len(src.len(), need)?;
    check_len(dst.len(), need)?;

    let key = format!(
        "sift_blur_v_tiled:{}:{}:{:016x}",
        gauss_kernel.len(),
        tile_q(),
        kernel_digest(gauss_kernel)
    );
    let kernel = get_or_compile(
        ctx,
        &key,
        || blur_v_tiled_src(gauss_kernel, tile_q(), false),
        "sift_blur_v",
    )?;
    let gh = height.div_ceil(tile_q() as u32);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_2d(width, height, make_config(width, gh, None))
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Nearest-neighbour subsample forming the base layer of the next octave.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_downsample_nearest_cuda_view(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaView<'_, f32>,
    dst: &mut CudaViewMut<'_, f32>,
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<(), SiftCudaError> {
    check_dims(src_width, src_height)?;
    check_dims(dst_width, dst_height)?;
    check_len(src.len(), (src_width as usize) * (src_height as usize))?;
    check_len(dst.len(), (dst_width as usize) * (dst_height as usize))?;

    let kernel = get_or_compile(
        ctx,
        "sift_downsample_nearest",
        downsample_nearest_src,
        "sift_downsample_nearest",
    )?;
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&src_width)
        .arg(&src_height)
        .arg(&dst_width)
        .arg(&dst_height)
        .launch_2d(
            dst_width,
            dst_height,
            make_config(dst_width, dst_height, None),
        )
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Difference of two adjacent Gaussian layers: `dst = upper - lower`.
pub fn launch_sift_dog_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    lower: &CudaSlice<f32>,
    upper: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    width: u32,
    height: u32,
) -> Result<(), SiftCudaError> {
    check_dims(width, height)?;
    let need = (width as usize) * (height as usize);
    check_len(lower.len(), need)?;
    check_len(upper.len(), need)?;
    check_len(dst.len(), need)?;

    let kernel = get_or_compile(ctx, "sift_dog", dog_src, "sift_dog")?;
    kernel
        .launch_builder(stream)
        .arg(lower)
        .arg(upper)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_2d(width, height, make_config(width, height, None))
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Vertical Gaussian pass fused with the DoG subtract against `lower`.
///
/// Equivalent to [`launch_sift_blur_v_cuda`] followed by
/// [`launch_sift_dog_cuda`], but writes the difference from the register the
/// blur already holds instead of re-reading the layer in a second pass.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_blur_v_dog_cuda_view(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaView<'_, f32>,
    dst: &mut CudaViewMut<'_, f32>,
    lower: &CudaView<'_, f32>,
    dog: &mut CudaViewMut<'_, f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    check_dims(width, height)?;
    if gauss_kernel.is_empty() || gauss_kernel.len().is_multiple_of(2) {
        return Err(SiftCudaError::Geometry(format!(
            "gaussian kernel length must be odd and non-zero, got {}",
            gauss_kernel.len()
        )));
    }
    let need = (width as usize) * (height as usize);
    check_len(src.len(), need)?;
    check_len(dst.len(), need)?;
    check_len(lower.len(), need)?;
    check_len(dog.len(), need)?;

    let key = format!(
        "sift_blur_v_tiled_dog:{}:{}:{:016x}",
        gauss_kernel.len(),
        tile_q(),
        kernel_digest(gauss_kernel)
    );
    let kernel = get_or_compile(
        ctx,
        &key,
        || blur_v_tiled_src(gauss_kernel, tile_q(), true),
        "sift_blur_v_dog",
    )?;
    let gh = height.div_ceil(tile_q() as u32);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(lower)
        .arg(dog)
        .arg(&width)
        .arg(&height)
        .launch_2d(width, height, make_config(width, gh, None))
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Horizontal Gaussian pass with `TILE_P` outputs per thread.
///
/// Bit-identical to [`launch_sift_blur_h_cuda`]; see [`blur_h_tiled_src`].
/// Outputs per thread in the tiled horizontal blur.
///
/// Swept end to end on mh01 (`KORNIA_SIFT_TILE_P`, min of 4 medians):
/// 1 -> 17.66 ms, **2 -> 16.99**, 3 -> 16.98, 4 -> 17.33, 8 -> 20.5. The
/// original 4 was tuned at 1080p against a very different pipeline; at these
/// sizes the wider tile costs more in redundant edge taps than it saves in
/// loads.
pub const TILE_P: usize = 2;

/// `KORNIA_SIFT_TILE_P` overrides [`TILE_P`] for sweeps.
///
/// Read once: this sits on the per-launch path (twice per horizontal blur, ~74
/// environment scans a frame before the audit), and every sibling knob in the
/// module already gets the `OnceLock` treatment for exactly that reason.
fn tile_p() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("KORNIA_SIFT_TILE_P")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v >= 1 && *v <= 16)
            .unwrap_or(TILE_P)
    })
}

/// Outputs per thread in the tiled vertical blur.
pub const TILE_Q: usize = 2;

/// `KORNIA_SIFT_TILE_Q` overrides [`TILE_Q`] for sweeps.
fn tile_q() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("KORNIA_SIFT_TILE_Q")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v >= 1 && *v <= 16)
            .unwrap_or(TILE_Q)
    })
}

/// Register-tiled horizontal pass. Same contract as [`launch_sift_blur_h_cuda`].
pub fn launch_sift_blur_h_tiled_cuda_view(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaView<'_, f32>,
    dst: &mut CudaViewMut<'_, f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    check_dims(width, height)?;
    if gauss_kernel.is_empty() || gauss_kernel.len().is_multiple_of(2) {
        return Err(SiftCudaError::Geometry(format!(
            "gaussian kernel length must be odd and non-zero, got {}",
            gauss_kernel.len()
        )));
    }
    let need = (width as usize) * (height as usize);
    check_len(src.len(), need)?;
    check_len(dst.len(), need)?;

    let key = format!(
        "sift_blur_h_tiled:{}:{}:{:016x}",
        gauss_kernel.len(),
        tile_p(),
        kernel_digest(gauss_kernel)
    );
    let kernel = get_or_compile(
        ctx,
        &key,
        || blur_h_tiled_src(gauss_kernel, tile_p()),
        "sift_blur_h_tiled",
    )?;
    let gw = width.div_ceil(tile_p() as u32);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_2d(gw, height, make_config(gw, height, None))
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Block shape for the fused blur-HV kernel.
pub const HV_BLOCK_W: usize = 32;
/// Rows per block for the fused blur-HV kernel.
pub const HV_BLOCK_H: usize = 8;

/// Fused horizontal+vertical Gaussian in one launch. See [`blur_hv_fused_src`]
/// for why this is only profitable below a tap-count threshold.
pub fn launch_sift_blur_hv_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    check_dims(width, height)?;
    if gauss_kernel.is_empty() || gauss_kernel.len().is_multiple_of(2) {
        return Err(SiftCudaError::Geometry(format!(
            "gaussian kernel length must be odd and non-zero, got {}",
            gauss_kernel.len()
        )));
    }
    let need = (width as usize) * (height as usize);
    check_len(src.len(), need)?;
    check_len(dst.len(), need)?;

    let key = format!(
        "sift_blur_hv:{}:{}x{}:{:016x}",
        gauss_kernel.len(),
        HV_BLOCK_W,
        HV_BLOCK_H,
        kernel_digest(gauss_kernel)
    );
    let kernel = get_or_compile(
        ctx,
        &key,
        || blur_hv_fused_src(gauss_kernel, HV_BLOCK_W, HV_BLOCK_H),
        "sift_blur_hv",
    )?;
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_2d(
            width,
            height,
            make_config(width, height, Some((HV_BLOCK_W as u32, HV_BLOCK_H as u32))),
        )
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Convenience wrapper over [`launch_sift_upsample2x_cuda_view`] for whole buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_upsample2x_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    src_width: u32,
    src_height: u32,
) -> Result<(), SiftCudaError> {
    launch_sift_upsample2x_cuda_view(
        ctx,
        stream,
        &src.as_view(),
        &mut dst.as_view_mut(),
        src_width,
        src_height,
    )
}

/// Convenience wrapper over [`launch_sift_blur_h_tiled_cuda_view`] for whole buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_blur_h_tiled_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    launch_sift_blur_h_tiled_cuda_view(
        ctx,
        stream,
        &src.as_view(),
        &mut dst.as_view_mut(),
        width,
        height,
        gauss_kernel,
    )
}

/// Convenience wrapper over [`launch_sift_blur_v_cuda_view`] for whole buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_blur_v_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    launch_sift_blur_v_cuda_view(
        ctx,
        stream,
        &src.as_view(),
        &mut dst.as_view_mut(),
        width,
        height,
        gauss_kernel,
    )
}

/// Convenience wrapper over [`launch_sift_downsample_nearest_cuda_view`] for whole buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_downsample_nearest_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Result<(), SiftCudaError> {
    launch_sift_downsample_nearest_cuda_view(
        ctx,
        stream,
        &src.as_view(),
        &mut dst.as_view_mut(),
        src_width,
        src_height,
        dst_width,
        dst_height,
    )
}

/// Convenience wrapper over [`launch_sift_blur_v_dog_cuda_view`] for whole buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_blur_v_dog_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    lower: &CudaSlice<f32>,
    dog: &mut CudaSlice<f32>,
    width: u32,
    height: u32,
    gauss_kernel: &[f32],
) -> Result<(), SiftCudaError> {
    launch_sift_blur_v_dog_cuda_view(
        ctx,
        stream,
        &src.as_view(),
        &mut dst.as_view_mut(),
        &lower.as_view(),
        &mut dog.as_view_mut(),
        width,
        height,
        gauss_kernel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::color::test_utils::{default_stream, pattern_f32};
    use crate::cuda::sift::{gaussian_kernel_f32, SiftCudaConfig};

    /// A deterministic plane in [0, 255]: the kernels below are compared with
    /// each other, so any content will do. 157x117 is a multiple of no tile or
    /// block size, so the kernels' row tails and partial blocks run.
    fn test_plane() -> (usize, usize, Vec<f32>) {
        let (w, h) = (157usize, 117usize);
        let plane = pattern_f32(w * h).into_iter().map(|v| v * 255.0).collect();
        (h, w, plane)
    }

    fn assert_bit_equal(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mismatches: Vec<usize> = got
            .iter()
            .zip(want.iter())
            .enumerate()
            .filter(|(_, (g, w))| g.to_bits() != w.to_bits())
            .map(|(i, _)| i)
            .collect();
        if !mismatches.is_empty() {
            let first = &mismatches[..mismatches.len().min(5)];
            let detail: Vec<String> = first
                .iter()
                .map(|&i| format!("[{i}] got {:?} want {:?}", got[i], want[i]))
                .collect();
            panic!(
                "{label}: {} of {} values differ; first: {}",
                mismatches.len(),
                got.len(),
                detail.join(", ")
            );
        }
    }

    /// The fused blur-V + DoG kernel writes the plain blur-V layer and its
    /// difference with the layer below, bit for bit.
    #[test]
    fn fused_blur_v_dog_matches_unfused_bitwise() {
        let sigma = SiftCudaConfig::default().layer_sigmas()[1];
        let gk = gaussian_kernel_f32(crate::cuda::sift::gaussian_ksize(sigma), sigma);
        let stream = default_stream();
        let ctx = &stream.context();
        let (h, w, lower) = test_plane();

        let d_src = stream.clone_htod(&lower).unwrap();
        let mut d_tmp = stream.alloc_zeros::<f32>(h * w).unwrap();
        let mut d_plain = stream.alloc_zeros::<f32>(h * w).unwrap();
        let mut d_layer = stream.alloc_zeros::<f32>(h * w).unwrap();
        let mut d_dog = stream.alloc_zeros::<f32>(h * w).unwrap();
        launch_sift_blur_h_cuda(ctx, &stream, &d_src, &mut d_tmp, w as u32, h as u32, &gk).unwrap();
        launch_sift_blur_v_cuda(ctx, &stream, &d_tmp, &mut d_plain, w as u32, h as u32, &gk)
            .unwrap();
        launch_sift_blur_v_dog_cuda(
            ctx,
            &stream,
            &d_tmp,
            &mut d_layer,
            &d_src,
            &mut d_dog,
            w as u32,
            h as u32,
            &gk,
        )
        .unwrap();

        let want_layer = stream.clone_dtoh(&d_plain).unwrap();
        let want_dog: Vec<f32> = want_layer.iter().zip(&lower).map(|(a, b)| a - b).collect();
        assert_bit_equal(
            &stream.clone_dtoh(&d_layer).unwrap(),
            &want_layer,
            "fused blur-V layer",
        );
        assert_bit_equal(&stream.clone_dtoh(&d_dog).unwrap(), &want_dog, "fused DoG");
    }

    #[test]
    fn tiled_blur_h_matches_plain_bitwise() {
        let sigmas = SiftCudaConfig::default().layer_sigmas();
        let stream = default_stream();
        let ctx = &stream.context();
        let (h, w, src) = test_plane();

        for sigma in [sigmas[1], sigmas[5]] {
            let gk = gaussian_kernel_f32(crate::cuda::sift::gaussian_ksize(sigma), sigma);
            let d_src = stream.clone_htod(&src).unwrap();
            let mut d_plain = stream.alloc_zeros::<f32>(h * w).unwrap();
            let mut d_tiled = stream.alloc_zeros::<f32>(h * w).unwrap();
            launch_sift_blur_h_cuda(ctx, &stream, &d_src, &mut d_plain, w as u32, h as u32, &gk)
                .unwrap();
            launch_sift_blur_h_tiled_cuda(
                ctx,
                &stream,
                &d_src,
                &mut d_tiled,
                w as u32,
                h as u32,
                &gk,
            )
            .unwrap();
            let a = stream.clone_dtoh(&d_plain).unwrap();
            let b = stream.clone_dtoh(&d_tiled).unwrap();
            assert_bit_equal(&b, &a, &format!("tiled blur-H (sigma={sigma})"));
        }
    }

    #[test]
    fn fused_blur_hv_matches_two_pass_bitwise() {
        let sigmas = SiftCudaConfig::default().layer_sigmas();
        let stream = default_stream();
        let ctx = &stream.context();
        let (h, w, src) = test_plane();

        for sigma in [sigmas[1], sigmas[3], sigmas[5]] {
            let gk = gaussian_kernel_f32(crate::cuda::sift::gaussian_ksize(sigma), sigma);
            let d_src = stream.clone_htod(&src).unwrap();
            let mut d_tmp = stream.alloc_zeros::<f32>(h * w).unwrap();
            let mut d_two = stream.alloc_zeros::<f32>(h * w).unwrap();
            let mut d_fused = stream.alloc_zeros::<f32>(h * w).unwrap();

            launch_sift_blur_h_cuda(ctx, &stream, &d_src, &mut d_tmp, w as u32, h as u32, &gk)
                .unwrap();
            launch_sift_blur_v_cuda(ctx, &stream, &d_tmp, &mut d_two, w as u32, h as u32, &gk)
                .unwrap();
            launch_sift_blur_hv_cuda(ctx, &stream, &d_src, &mut d_fused, w as u32, h as u32, &gk)
                .unwrap();

            let a = stream.clone_dtoh(&d_two).unwrap();
            let b = stream.clone_dtoh(&d_fused).unwrap();
            assert_bit_equal(&b, &a, &format!("fused blur-HV (sigma={sigma})"));
        }
    }
}
