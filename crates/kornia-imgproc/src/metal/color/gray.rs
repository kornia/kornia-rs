//! Rounded Q14 RGB to grayscale conversion.

use crate::metal::dispatch::{check_packed, checked_u32, metal_err};
use kornia_image::{Image, ImageError};
use kornia_tensor::{MetalArg, MetalContext, MetalKernel};

const SRC: &str = include_str!("gray.metal");

pub(crate) fn gray_from_rgb_u8(
    src: &Image<u8, 3>,
    dst: &mut Image<u8, 1>,
    ctx: &MetalContext,
) -> Result<(), ImageError> {
    crate::color::kernel_common::check_size(src, dst)?;
    let npixels = src.size().checked_len(1)?;
    let npixels_u32 = checked_u32(npixels, "pixel count")?;
    check_packed(src)?;
    check_packed(dst)?;

    let kernel = MetalKernel::compile(ctx, SRC, "gray_from_rgb_u8").map_err(metal_err)?;
    let count = npixels_u32.to_ne_bytes();
    let args = [
        MetalArg::read(&src.0).map_err(metal_err)?,
        MetalArg::write(&mut dst.0).map_err(metal_err)?,
        MetalArg::bytes(&count).map_err(metal_err)?,
    ];
    // SAFETY: The checked packed layouts cover three input bytes and one exclusive
    // output byte per pixel. Each in-range thread writes only its own byte. Bindings
    // match the shader's uchar buffers and native-endian uint count in order.
    unsafe { kernel.dispatch_1d(&args, npixels) }.map_err(metal_err)
}
