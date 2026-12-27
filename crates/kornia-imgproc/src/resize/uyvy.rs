//! Packed UYVY 4:2:2 resize.
//!
//! Luma (`W x H`) and each chroma component (`W/2 x H`) are resampled as
//! independent planes on their own half-pixel grids, but no full-frame plane is
//! ever built: nearest and bilinear halving read straight from the packed rows, and
//! the other modes keep only the prepared source rows under the vertical kernel, in a
//! [`RowRing`] per parallel split.

use std::ops::Range;

use kornia_image::{color_spaces::Uyvy8, ImageError};

use super::bilinear::{bilinear_axis_lut, bilinear_tap, Q14_SCALE};
use super::common::{
    build_xsrc_lut, pack_xw_i16, precompute_contribs, zeroed_i16, FilterKind, XsrcLut::*,
};
use super::kernels::{
    bilinear_row_u8, horizontal_row_rgb_u8, nearest_row_uyvy, planes_from_uyvy_row,
    pyrdown_row_uyvy, uyvy_row_from_planes, vertical_row, BilinearXTaps,
};
use super::nearest::nearest_index;
use crate::{
    interpolation::InterpolationMode,
    parallel::{par_rows_exact_mut, prelude::*},
    scratch::with_scratch,
};

/// Smallest run of destination rows given to one parallel split. Each split
/// refills its own [`RowRing`], so shorter runs would mostly redo that work.
const MIN_ROWS_PER_SPLIT: usize = 16;

/// [`pyrdown_2x`] outputs below this many bytes stay on the calling thread: at
/// 320x240 parallel dispatch costs more than it saves.
const PYRDOWN_PARALLEL_BYTES: usize = 256 * 1024;

/// Rounding term of a Q14 fixed-point shift.
const Q14_ROUND: i32 = 1 << 13;

/// Vertical kernels up to this many taps keep their row list on the stack.
const STACK_TAPS: usize = 32;

/// Resize a packed UYVY 4:2:2 image without converting it to RGB.
///
/// Luma and chroma are resampled separately, each on the half-pixel grid of its
/// own resolution, and written back packed. Each chroma sample is treated as
/// centred between its two luma samples. The result equals
/// [`resize_fast_u8`](super::resize_fast_u8) applied to the Y, U and V planes, so
/// `Bicubic` and `Lanczos` are antialiased on downscale.
///
/// `Nearest` is usually faster than converting through RGB, and so on aarch64 are
/// `Bilinear` and downscaling with `Bicubic` or `Lanczos`. Upscaling with those two, or
/// with `Bilinear` to exactly double size (about 5x on one thread), can be slower.
/// On x86_64 `Bilinear`, `Bicubic` and `Lanczos` use AVX2 when the CPU has it; without
/// SIMD, `Bicubic` and `Lanczos` can be slower at any scale.
///
/// `Bilinear` to exactly half size runs on the calling thread when `dst` is smaller
/// than 256 KiB; everything else may run in parallel.
///
/// # Arguments
///
/// * `src` - The input UYVY image.
/// * `dst` - The output UYVY image; its size selects the scale. An empty `dst`
///   is a no-op.
/// * `interpolation` - The interpolation mode.
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`], leaving `dst` untouched, if `src`
/// is empty and `dst` is not, or if `interpolation` is `Bilinear` and `src` is
/// smaller than 4x2 (each plane needs two samples per axis).
///
/// Returns [`ImageError::InvalidImageShape`] if the rows between the two passes
/// of `Bicubic` or `Lanczos` cannot be allocated; `dst` is then unspecified.
///
/// # Example
///
/// ```
/// use kornia_image::{color_spaces::Uyvy8, ImageError};
/// use kornia_imgproc::{interpolation::InterpolationMode, resize::resize_fast_uyvy};
///
/// let src = Uyvy8::from_size_val([8, 4].into(), 128)?;
/// let mut dst = Uyvy8::from_size_val([4, 2].into(), 0)?;
/// resize_fast_uyvy(&src, &mut dst, InterpolationMode::Bilinear)?;
/// assert_eq!(dst.as_slice(), &[128; 4 * 2 * 2]);
/// # Ok::<(), ImageError>(())
/// ```
pub fn resize_fast_uyvy(
    src: &Uyvy8,
    dst: &mut Uyvy8,
    interpolation: InterpolationMode,
) -> Result<(), ImageError> {
    let (src_w, src_h) = (src.width(), src.height());
    if !super::has_work(src_w, src_h, dst.width(), dst.height())? {
        return Ok(());
    }
    match interpolation {
        InterpolationMode::Nearest => resize_nearest(src, dst),
        InterpolationMode::Bilinear if src_w < 4 || src_h < 2 => {
            return Err(ImageError::InvalidImageSize(src_w, src_h, 4, 2));
        }
        InterpolationMode::Bilinear if (src_w, src_h) == (dst.width() * 2, dst.height() * 2) => {
            pyrdown_2x(src, dst)
        }
        InterpolationMode::Bilinear => resize_bilinear(src, dst),
        InterpolationMode::Bicubic => resize_separable(src, dst, FilterKind::Cubic)?,
        InterpolationMode::Lanczos => resize_separable(src, dst, FilterKind::Lanczos3)?,
    }
    Ok(())
}

/// The last `held.len()` source rows used, each prepared once: source row `r`
/// lives in slot `r % held.len()`, so that many consecutive rows are held
/// together.
struct RowRing<T> {
    data: Vec<T>,
    row_len: usize,
    /// Source row held by each slot; `None` until first filled.
    held: Vec<Option<usize>>,
}

impl<T> RowRing<T> {
    fn new(data: Vec<T>, row_len: usize) -> Self {
        Self {
            held: vec![None; data.len() / row_len],
            data,
            row_len,
        }
    }

    /// Make source row `r` available, calling `prepare` only if it is not held.
    fn load(&mut self, r: usize, prepare: impl FnOnce(&mut [T])) {
        let slot = r % self.held.len();
        if self.held[slot] != Some(r) {
            prepare(&mut self.data[slot * self.row_len..][..self.row_len]);
            self.held[slot] = Some(r);
        }
    }

    /// Source row `r`, which must be among the rows last loaded.
    fn row(&self, r: usize) -> &[T] {
        &self.data[r % self.held.len() * self.row_len..][..self.row_len]
    }
}

/// Packed bytes of source row `r`.
fn packed_row(src: &Uyvy8, r: usize) -> &[u8] {
    let stride = src.width() * 2;
    &src.as_slice()[r * stride..][..stride]
}

/// Y, U and V spans of a planar row of a `w`-pixel-wide image, in the layout of
/// [`planes_from_uyvy_row`].
fn plane_spans(w: usize) -> [Range<usize>; 3] {
    [0..w, w..w + w / 2, w + w / 2..2 * w]
}

fn resize_nearest(src: &Uyvy8, dst: &mut Uyvy8) {
    let (src_w, src_h, dst_w, dst_h) = (src.width(), src.height(), dst.width(), dst.height());
    // Even widths: luma and chroma share one horizontal scale.
    let scale_x = src_w as f64 / dst_w as f64;
    let scale_y = src_h as f64 / dst_h as f64;
    let luma = |x| nearest_index(x, scale_x, src_w) * 2 + 1;
    let groups: Vec<[usize; 3]> = (0..dst_w / 2)
        .map(|m| {
            let u = nearest_index(m, scale_x, src_w / 2) * 4;
            [u, luma(2 * m), luma(2 * m + 1)]
        })
        .collect();
    par_rows_exact_mut(dst.as_slice_mut(), dst_w * 2)
        .enumerate()
        .with_min_len(MIN_ROWS_PER_SPLIT)
        .for_each(|(y, dst_row)| {
            let src_row = packed_row(src, nearest_index(y, scale_y, src_h));
            nearest_row_uyvy(src_row, &groups, dst_row);
        });
}

/// `Bilinear` at exactly half size, where every tap weighs one half: the same
/// bytes as [`resize_bilinear`].
fn pyrdown_2x(src: &Uyvy8, dst: &mut Uyvy8) {
    let (out, row_len) = (dst.as_slice_mut(), src.width());
    let halve = |(y, dst_row): (usize, &mut [u8])| {
        pyrdown_row_uyvy(packed_row(src, 2 * y), packed_row(src, 2 * y + 1), dst_row);
    };
    if out.len() < PYRDOWN_PARALLEL_BYTES {
        out.chunks_exact_mut(row_len).enumerate().for_each(halve);
    } else {
        par_rows_exact_mut(out, row_len)
            .enumerate()
            .with_min_len(MIN_ROWS_PER_SPLIT)
            .for_each(halve);
    }
}

fn resize_bilinear(src: &Uyvy8, dst: &mut Uyvy8) {
    let (src_w, src_h, dst_w, dst_h) = (src.width(), src.height(), dst.width(), dst.height());
    let scale_y = src_h as f64 / dst_h as f64;
    let luma = bilinear_axis_lut(src_w, dst_w);
    let chroma = bilinear_axis_lut(src_w / 2, dst_w / 2);
    let (src_spans, dst_spans) = (plane_spans(src_w), plane_spans(dst_w));
    par_rows_exact_mut(dst.as_slice_mut(), dst_w * 2)
        .enumerate()
        .with_min_len(MIN_ROWS_PER_SPLIT)
        .for_each_init(
            || {
                let ring = RowRing::new(vec![0u8; 2 * src_w * 2], src_w * 2);
                (ring, vec![0u8; dst_w * 2])
            },
            |(ring, out), (y, dst_row)| {
                let (top, fy) = bilinear_tap(y, scale_y, src_h);
                let top = top as usize;
                for r in [top, top + 1] {
                    ring.load(r, |row| planes_from_uyvy_row(packed_row(src, r), row));
                }
                let (row0, row1) = (ring.row(top), ring.row(top + 1));
                let planes = src_spans.iter().zip(&dst_spans);
                for ((s, d), (ofs, fx, fx1)) in planes.zip([&luma, &chroma, &chroma]) {
                    let (row0, row1) = (&row0[s.clone()], &row1[s.clone()]);
                    let taps = BilinearXTaps { ofs, fx, fx1 };
                    let out = &mut out[d.clone()];
                    bilinear_row_u8::<1>(row0, row1, &taps, fy, Q14_SCALE - fy, out);
                }
                uyvy_row_from_planes(out, dst_row);
            },
        );
}

fn resize_separable(src: &Uyvy8, dst: &mut Uyvy8, filter: FilterKind) -> Result<(), ImageError> {
    let (src_w, src_h, dst_w, dst_h) = (src.width(), src.height(), dst.width(), dst.height());
    let x_taps = |src_len, dst_len| {
        let (ofs, weights, taps) = precompute_contribs(src_len, dst_len, filter, true);
        let xsrc = build_xsrc_lut(&ofs, dst_len, taps, src_len);
        (xsrc, pack_xw_i16(&weights), taps)
    };
    let luma = x_taps(src_w, dst_w);
    let chroma = x_taps(src_w / 2, dst_w / 2);
    let (yofs, yw, ky) = precompute_contribs(src_h, dst_h, filter, true);
    let yw = pack_xw_i16(&yw);
    let last_row = src_h as i32 - 1;
    let (src_spans, dst_spans) = (plane_spans(src_w), plane_spans(dst_w));

    let horizontal = |r: usize, planes: &mut [u8], out: &mut [i16]| {
        planes_from_uyvy_row(packed_row(src, r), planes);
        let spans = src_spans.iter().zip(&dst_spans);
        for ((s, d), (xsrc, xw, kx)) in spans.zip([&luma, &chroma, &chroma]) {
            let (row, out) = (&planes[s.clone()], &mut out[d.clone()]);
            let (n, kx, last) = (d.len(), *kx, s.len() - 1);
            match xsrc {
                U16(t) => horizontal_row_rgb_u8::<1, _>(row, out, n, kx, t, xw, last, Q14_ROUND),
                U32(t) => horizontal_row_rgb_u8::<1, _>(row, out, n, kx, t, xw, last, Q14_ROUND),
            }
        }
    };
    par_rows_exact_mut(dst.as_slice_mut(), dst_w * 2)
        .enumerate()
        .with_min_len(MIN_ROWS_PER_SPLIT)
        .try_for_each_init(
            || None,
            |state, (y, dst_row)| {
                let (ring, planes, out) = match state {
                    Some(state) => state,
                    None => {
                        let rows = zeroed_i16(ky.min(src_h), dst_w * 2)?;
                        let ring = RowRing::new(rows, dst_w * 2);
                        state.insert((ring, vec![0u8; src_w * 2], vec![0u8; dst_w * 2]))
                    }
                };
                // Taps past the top or bottom edge repeat the edge row.
                let tap_row = |k: usize| (yofs[y] + k as i32).clamp(0, last_row) as usize;
                for r in (0..ky).map(tap_row) {
                    ring.load(r, |row| horizontal(r, planes, row));
                }
                with_scratch::<&[i16], STACK_TAPS, _>(ky, |rows| {
                    for (k, row) in rows.iter_mut().enumerate() {
                        *row = ring.row(tap_row(k));
                    }
                    vertical_row(rows, &yw[y * ky..][..ky], out, dst_w * 2, Q14_ROUND);
                });
                uyvy_row_from_planes(out, dst_row);
                Ok(())
            },
        )
}
