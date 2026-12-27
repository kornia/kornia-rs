//! Packed RGB bilinear resize with the host's exact-2× and Q14 paths.

use crate::interpolation::InterpolationMode;
use crate::metal::dispatch::{check_packed, checked_u32, metal_err};
use crate::resize::{bilinear_axis_lut, resize_u8_path, ResizeU8Path};
use kornia_image::{Image, ImageError};
use kornia_tensor::{MetalArg, MetalContext, MetalKernel, Tensor};

/// Build the two consecutive (source index, Q14 right weight) tables per call.
fn coefficients(
    src: [usize; 2],
    dst: [usize; 2],
    ctx: &MetalContext,
) -> Result<Tensor<u32, 1>, ImageError> {
    let mut taps = Vec::with_capacity(2 * (dst[0] + dst[1]));
    for (s, d) in src.into_iter().zip(dst) {
        let (offset, weight, _) = bilinear_axis_lut(s, d);
        taps.extend(offset.into_iter().zip(weight).flat_map(|(i, w)| [i, w]));
    }
    Tensor::from_shape_vec([taps.len()], taps)?
        .to_metal(ctx)
        .map_err(metal_err)
}

/// Dispatch one thread per destination pixel without mapping either image.
pub(crate) fn resize_fast_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    mode: InterpolationMode,
    ctx: &MetalContext,
) -> Result<(), ImageError> {
    let (sw, sh) = (src.cols(), src.rows());
    let (dw, dh) = (dst.cols(), dst.rows());
    let n = dst.size().checked_len(1)?;
    // No shader reads dimensions on a zero grid. For empty input with work,
    // let resize_u8_path return the host size error before narrowing any extent.
    let (width, height, dst_width) = if n == 0 || sw == 0 || sh == 0 {
        (0, 0, 0)
    } else {
        if C != 3 || mode != InterpolationMode::Bilinear {
            return Err(ImageError::Metal(
                "resize_fast_u8 supports only bilinear RGB".into(),
            ));
        }
        checked_u32(n, "pixel count")?;
        checked_u32(dh, "destination height")?;
        (
            checked_u32(sw, "source width")?,
            checked_u32(sh, "source height")?,
            checked_u32(dw, "destination width")?,
        )
    };
    check_packed(src)?;
    check_packed(dst)?;

    // Empty output skips the selector's tap requirements, but still checks contexts.
    let (path, taps) = if n == 0 {
        (0u32, None)
    } else {
        match resize_u8_path(C, mode, sw, sh, dw, dh)? {
            ResizeU8Path::PyrDown2xRgb => (1, None),
            ResizeU8Path::PyrUp2xRgb => (2, None),
            ResizeU8Path::Bilinear => (0, Some(coefficients([sw, sh], [dw, dh], ctx)?)),
            _ => return Err(ImageError::Metal("unsupported resize path".into())),
        }
    };
    let kernel = MetalKernel::compile(ctx, include_str!("resize_fast_u8.metal"), "resize_fast_u8")
        .map_err(metal_err)?;
    let params = [width, height, dst_width, path].map(u32::to_ne_bytes);
    let args = [
        MetalArg::read(&src.0).map_err(metal_err)?,
        MetalArg::write(&mut dst.0).map_err(metal_err)?,
        MetalArg::bytes(params.as_flattened()).map_err(metal_err)?,
        match &taps {
            Some(t) => MetalArg::read(t),
            None => MetalArg::bytes(&[0; 4]), // unused for exact 2×
        }
        .map_err(metal_err)?,
    ];
    // SAFETY: Checked packed u8 buffers, four native uint parameters and aligned
    // u32 tap pairs. CPU offsets leave room for the second sample, and exact 2×
    // paths clamp or use complete blocks. Wide byte offsets and one thread per
    // pixel give disjoint three-byte writes into the exclusively borrowed dst.
    unsafe { kernel.dispatch_1d(&args, n) }.map_err(metal_err)
}
