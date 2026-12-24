//! Filter kinds, coefficient LUTs and scratch rows shared by bicubic/lanczos
//! resize.

use kornia_image::ImageError;
use kornia_tensor::{allocator::TensorAllocatorError, HostResource, TensorError};

/// Which separable kernel to use. `Cubic` is bicubic (a = -0.5), `Lanczos3` is
/// 3-lobe Lanczos.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum FilterKind {
    Cubic,
    Lanczos3,
}

impl FilterKind {
    pub(super) fn support(self) -> f64 {
        match self {
            FilterKind::Cubic => 2.0,
            FilterKind::Lanczos3 => 3.0,
        }
    }

    pub(super) fn weight(self, x: f64) -> f64 {
        let ax = x.abs();
        match self {
            FilterKind::Cubic => {
                let a = -0.5;
                if ax < 1.0 {
                    (a + 2.0) * ax * ax * ax - (a + 3.0) * ax * ax + 1.0
                } else if ax < 2.0 {
                    a * ax * ax * ax - 5.0 * a * ax * ax + 8.0 * a * ax - 4.0 * a
                } else {
                    0.0
                }
            }
            FilterKind::Lanczos3 => {
                if ax < 1e-12 {
                    1.0
                } else if ax < 3.0 {
                    let px = std::f64::consts::PI * x;
                    let s = px.sin();
                    let s3 = (px / 3.0).sin();
                    3.0 * s * s3 / (px * px)
                } else {
                    0.0
                }
            }
        }
    }
}

/// Precompute per-output-pixel `(offset, weights, ksize)`.
///
/// When `antialias` is true (PIL / torchvision `antialias=True` semantics),
/// the filter is widened by the downscale factor so the kernel pre-filters
/// aliasing. This matches PIL's output within Q14 rounding noise but grows
/// `ksize` linearly with scale — e.g. bicubic 1080→224 uses ksize≈20.
///
/// When `antialias` is false (OpenCV `INTER_CUBIC` / `INTER_LANCZOS4`
/// semantics), `ksize` is fixed at twice the filter support (4 for bicubic,
/// 6 for lanczos) regardless of scale. Much faster on strong downscale but
/// aliases.
#[allow(clippy::needless_range_loop)]
pub(super) fn precompute_contribs(
    src_size: usize,
    dst_size: usize,
    filt: FilterKind,
    antialias: bool,
) -> (Vec<i32>, Vec<i32>, usize) {
    const Q: i32 = 14;
    const SCALE: i32 = 1 << Q;
    let scale = src_size as f64 / dst_size as f64;
    let filt_scale = if antialias { scale.max(1.0) } else { 1.0 };
    let support = filt.support() * filt_scale;
    let ksize = ((support.ceil() as usize) * 2).max(2);

    let mut offsets = vec![0i32; dst_size];
    let mut weights = vec![0i32; dst_size * ksize];

    // Scratch hoisted out of the loop: two per-column heap allocations here
    // were the dominant host cost of the GPU separable launchers (the tables
    // are rebuilt per call), ~1 ms at 1080p.
    let mut raw = vec![0f64; ksize];
    let inv_filt_scale = 1.0 / filt_scale;

    for i in 0..dst_size {
        let center = (i as f64 + 0.5) * scale - 0.5;
        let left = (center - support).ceil() as i64;
        offsets[i] = left as i32;

        let mut sum = 0f64;
        for k in 0..ksize {
            let x = (left + k as i64) as f64 - center;
            let w = filt.weight(x * inv_filt_scale) * inv_filt_scale;
            raw[k] = w;
            sum += w;
        }
        let qw = &mut weights[i * ksize..(i + 1) * ksize];
        let mut qsum = 0i32;
        let norm = if sum.abs() > 1e-12 {
            SCALE as f64 / sum
        } else {
            0.0
        };
        for k in 0..ksize {
            let v = (raw[k] * norm).round() as i32;
            qw[k] = v;
            qsum += v;
        }
        if qsum != SCALE {
            let mut max_k = 0usize;
            let mut max_abs = 0i32;
            for k in 0..ksize {
                if qw[k].abs() > max_abs {
                    max_abs = qw[k].abs();
                    max_k = k;
                }
            }
            qw[max_k] += SCALE - qsum;
        }
    }
    (offsets, weights, ksize)
}

/// Per-tap source columns, in the narrowest type that holds `src_w - 1`.
///
/// The CUDA kernel is 11 to 30 % slower with a `u32` table (measured on a
/// Jetson Orin), so only sources wider than 65,536 columns use `U32`.
pub(super) enum XsrcLut {
    /// Sources up to 65,536 columns.
    U16(Vec<u16>),
    /// Wider sources.
    U32(Vec<u32>),
}

/// Per-tap source columns, clamped to `[0, src_w-1]`.
pub(super) fn build_xsrc_lut(xofs: &[i32], dst_w: usize, kx: usize, src_w: usize) -> XsrcLut {
    fn columns<I>(xofs: &[i32], kx: usize, src_w: usize, index: impl Fn(i32) -> I) -> Vec<I> {
        let mut xsrc = Vec::with_capacity(xofs.len() * kx);
        for &x0 in xofs {
            for t in 0..kx {
                xsrc.push(index((x0 + t as i32).clamp(0, src_w as i32 - 1)));
            }
        }
        xsrc
    }
    let xofs = &xofs[..dst_w];
    if src_w <= 1 << 16 {
        XsrcLut::U16(columns(xofs, kx, src_w, |sx| sx as u16))
    } else {
        XsrcLut::U32(columns(xofs, kx, src_w, |sx| sx as u32))
    }
}

/// Pack Q14 weights `i32 → i16`. Coefficients have ≤ 16384 peak magnitude and
/// fit `i16` with headroom; halves LUT bandwidth and lets the horizontal inner
/// loop issue `vmlal_n_s16` directly without per-iter `as i16` casts.
pub(super) fn pack_xw_i16(xw: &[i32]) -> Vec<i16> {
    xw.iter().map(|&w| w as i16).collect()
}

/// `rows * row_len` zeroed `i16` values for the horizontal pass.
///
/// The size can reach source height times destination width, far more than
/// either image, so a failed allocation is an error and not an abort. The
/// zeroing is left to the allocator, as `vec![0; n]` does: large buffers get
/// untouched zero pages, and the parallel pass touches them first.
pub(super) fn zeroed_i16(rows: usize, row_len: usize) -> Result<Vec<i16>, ImageError> {
    let too_large = || {
        TensorError::StorageError(TensorAllocatorError::AllocationFailed(format!(
            "resize needs {rows} intermediate rows of {row_len} i16 values"
        )))
    };
    #[cfg(test)]
    if row_len == tests::REFUSED_ROW_LEN {
        return Err(too_large().into());
    }
    let len = rows.checked_mul(row_len).ok_or_else(too_large)?;
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<i16>(len).map_err(|_| too_large())?;
    let buf = HostResource::from_layout(layout).map_err(|_| too_large())?;
    // SAFETY: `buf` is a live global-allocator block with the layout of `len`
    // `i16`s, `len > 0`, and zero bytes are valid `i16`s. `into_raw_parts` gives
    // up its ownership, so the `Vec` is the only owner and frees it with the
    // same layout.
    Ok(unsafe {
        let (ptr, _) = buf.into_raw_parts();
        Vec::from_raw_parts(ptr.cast::<i16>(), len, len)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpolation::InterpolationMode;
    use crate::parallel::current_num_threads;
    use crate::resize::fused::{resize_normalize_to_tensor_u8_to_f32_separable, NormalizeParams};
    use crate::resize::{resize_fast_u8, resize_fast_uyvy};
    use kornia_image::{color_spaces::Uyvy8, Image};

    /// Test builds of `zeroed_i16` refuse this row length, which no other test uses.
    pub(super) const REFUSED_ROW_LEN: usize = 1212;

    #[test]
    fn kernels_return_a_refused_allocation() -> Result<(), ImageError> {
        fn check(result: Result<(), ImageError>) {
            assert!(
                matches!(
                    result,
                    Err(ImageError::InvalidImageShape(TensorError::StorageError(_)))
                ),
                "{result:?}"
            );
        }
        let mode = InterpolationMode::Bicubic;
        let dst_w = REFUSED_ROW_LEN / 3;
        // Few rows take the global plan. 100 rows per thread overflow the L2
        // target and take the strip plan.
        for h in [8, 100 * current_num_threads()] {
            let src = Image::<u8, 3>::from_size_val([202, h].into(), 7)?;
            let mut dst = Image::<u8, 3>::from_size_val([dst_w, h].into(), 0)?;
            check(resize_fast_u8(&src, &mut dst, mode));
        }

        let src = [7u8; 20 * 8 * 3];
        let mut dst = vec![0f32; dst_w * 8 * 3];
        let params = NormalizeParams {
            scale: [1.0; 3],
            bias: [0.0; 3],
        };
        check(resize_normalize_to_tensor_u8_to_f32_separable(
            &src, 20, 8, &mut dst, dst_w, 8, &params, mode, true,
        ));

        let src = Uyvy8::from_size_val([20, 8].into(), 128)?;
        let mut dst = Uyvy8::from_size_val([REFUSED_ROW_LEN / 2, 8].into(), 0)?;
        check(resize_fast_uyvy(&src, &mut dst, mode));
        Ok(())
    }

    #[test]
    fn zeroed_i16_reports_sizes_it_cannot_allocate() -> Result<(), ImageError> {
        assert_eq!(zeroed_i16(3, 5)?, vec![0i16; 15]);
        assert!(zeroed_i16(0, 5)?.is_empty());
        // The last size fits a layout, so the allocator has to refuse it.
        for (rows, row_len) in [
            (usize::MAX, 2),
            (usize::MAX / 2, 1),
            #[cfg(target_pointer_width = "64")]
            (usize::MAX / 8, 1),
        ] {
            assert!(matches!(
                zeroed_i16(rows, row_len),
                Err(ImageError::InvalidImageShape(TensorError::StorageError(_)))
            ));
        }
        Ok(())
    }
}
