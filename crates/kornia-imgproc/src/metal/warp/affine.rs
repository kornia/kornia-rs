//! Bilinear affine warp of packed three-channel images.

use crate::interpolation::InterpolationMode;
use crate::metal::dispatch::metal_err;
use crate::warp::invert_affine_transform;
use kornia_image::{Image, ImageError};
use kornia_tensor::{MetalArg, MetalContext, MetalKernel};
use std::mem::offset_of;

const SRC: &str = include_str!("affine.metal");

#[repr(C)]
struct Params {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    m_inv: [f32; 6],
}

const _: () = assert!(size_of::<Params>() == 40);
const _: () = assert!(align_of::<Params>() == 4);
const _: () = assert!(offset_of!(Params, m_inv) == 16);

impl Params {
    fn to_ne_bytes(&self) -> [u8; 40] {
        let mut bytes = [0; 40];
        let dims = [self.src_w, self.src_h, self.dst_w, self.dst_h];
        let words = dims.into_iter().chain(self.m_inv.map(f32::to_bits));
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
            chunk.copy_from_slice(&word.to_ne_bytes());
        }
        bytes
    }
}

fn check_packed<const C: usize>(img: &Image<f32, C>) -> Result<(), ImageError> {
    if img.0.shape[2] != C {
        return Err(ImageError::InvalidChannelShape(img.0.shape[2], C));
    }
    if !img.0.is_standard_layout() {
        return Err(ImageError::ImageDataNotContiguous);
    }
    img.0.check_layout()?;
    Ok(())
}

fn checked_u32(value: usize, field: &str) -> Result<u32, ImageError> {
    u32::try_from(value).map_err(|_| ImageError::Metal(format!("{field} exceeds u32")))
}

fn zero_output<const C: usize>(
    dst: &mut Image<f32, C>,
    dst_pixels: u32,
    ctx: &MetalContext,
) -> Result<(), ImageError> {
    let count = dst_pixels.to_ne_bytes();
    let kernel = MetalKernel::compile(ctx, SRC, "zero_f32").map_err(metal_err)?;
    let args = [
        MetalArg::write(&mut dst.0).map_err(metal_err)?,
        MetalArg::bytes(&count).map_err(metal_err)?,
    ];
    // SAFETY: The caller validated C == 3 and a packed output of dst_pixels
    // aligned f32 triples. Slot 1 holds the same native uint pixel count.
    // Each in-range thread writes one distinct triple using a 64-bit offset.
    unsafe { kernel.dispatch_1d(&args, dst_pixels as usize) }.map_err(metal_err)
}

/// Results are bit-exact with the CPU as long as no input, intermediate
/// weight-times-value product, or result is subnormal. On Apple Silicon,
/// subnormal values may flush to zero of either sign even with
/// `#pragma METAL fp contract(off)`, safe math mode, and precise floating-point functions.
pub(crate) fn warp_affine<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    m: &[f32; 6],
    interpolation: InterpolationMode,
    ctx: &MetalContext,
) -> Result<(), ImageError> {
    // Match warp::affine::inverse_affine_matrix, including determinant overflow.
    let inv = invert_affine_transform(m);
    let singular = [inv[0], inv[1], inv[3], inv[4]].iter().all(|&v| v == 0.0);
    if singular || inv.iter().any(|v| !v.is_finite()) {
        return Err(ImageError::CannotComputeDeterminant);
    }

    if C != 3 || !matches!(interpolation, InterpolationMode::Bilinear) {
        return Err(ImageError::Metal(
            "warp_affine requires three channels and bilinear interpolation".into(),
        ));
    }

    let params = Params {
        src_w: checked_u32(src.cols(), "source width")?,
        src_h: checked_u32(src.rows(), "source height")?,
        dst_w: checked_u32(dst.cols(), "destination width")?,
        dst_h: checked_u32(dst.rows(), "destination height")?,
        m_inv: inv,
    };
    let src_pixels = src.size().checked_len(1)?;
    let dst_pixels = dst.size().checked_len(1)?;
    let dst_count = checked_u32(dst_pixels, "destination pixel count")?;
    check_packed(src)?;
    check_packed(dst)?;

    // A zero-thread dispatch still validates both contexts before any fill.
    let threads = if src_pixels == 0 { 0 } else { dst_pixels };
    let kernel = MetalKernel::compile(ctx, SRC, "warp_affine_f32_bilinear").map_err(metal_err)?;
    let param_bytes = params.to_ne_bytes();
    let args = [
        MetalArg::read(&src.0).map_err(metal_err)?,
        MetalArg::write(&mut dst.0).map_err(metal_err)?,
        MetalArg::bytes(&param_bytes).map_err(metal_err)?,
    ];
    // SAFETY: Both packed buffers hold aligned f32 triples and the inline
    // words match Params in order and size. Empty grids access neither buffer.
    // Clamped source indices use 64-bit offsets, and each thread has exclusive
    // access to its own output triple within the checked destination grid.
    unsafe { kernel.dispatch_1d(&args, threads) }.map_err(metal_err)?;
    if src_pixels == 0 && dst_pixels != 0 {
        zero_output(dst, dst_count, ctx)?;
    }
    Ok(())
}
