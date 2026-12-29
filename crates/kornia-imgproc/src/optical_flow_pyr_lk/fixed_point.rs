//! Fixed-point pyramidal Lucas-Kanade on u8 pyramids, OpenCV's scheme.
//!
//! Images stay u8, Scharr derivatives are i16 (unscaled), bilinear weights are
//! Q14 integers and window sums are exact integers. Each level is padded once
//! (image: reflect-101, derivatives: zero) so every window reads in bounds
//! without branches. A point gets status 0 when its window leaves the padded
//! level, when the structure tensor is ill-conditioned, or when the final
//! window leaves the image, as `cv::calcOpticalFlowPyrLK` does.

use super::{PyrLKParams, PyrLKResult, TermCriteria, PYR_LK_MAX_LEVEL};
use crate::parallel::prelude::*;
use crate::parallel::{current_num_threads, par_row_chunks_mut};
use crate::pyramid::{pyrdown_c1_u8_strided, reflect_101};
use kornia_image::{Image, ImageSize};
use thiserror::Error;

#[cfg(feature = "cuda")]
mod device;

/// Fractional bits of the bilinear weights.
pub(super) const W_BITS: i32 = 14;
const W_ONE: i32 = 1 << W_BITS;
/// Window samples keep 5 fractional bits (`value * 32`).
pub(super) const SAMPLE_SHIFT: i32 = W_BITS - 5;
/// Scale from the integer tensor and mismatch sums to OpenCV's float ones.
pub(super) const FLT_SCALE: f32 = 1.0 / (1u32 << 20) as f32;
/// Sum of `|J - I|` is in units of 1/32 pixel value.
pub(super) const SAMPLE_UNIT: f32 = 32.0;
/// i16 lanes per 128-bit vector; window rows are padded to a multiple.
const LANES: usize = 8;
/// Window rows are processed in pairs (one per 128-bit half on AVX2).
const ROW_PAIR: usize = 2;
/// Two consecutive updates that cancel to within this (pixels) mean the
/// iteration oscillates; OpenCV then takes the half step and stops.
pub(super) const OSCILLATION_TOL: f32 = 0.01;
/// Bound of `|J - I|` in window units: 255 * 32.
const MAX_DIFF: i64 = 255 * 32;
/// Bound of an unscaled Scharr derivative: 16 * 255.
const MAX_DERIV: i64 = 16 * 255;
/// Maximum chunks per tensor sum. Each multiply-add adds two products per i32 lane.
pub(super) const TENSOR_FLUSH: usize = (i32::MAX as i64 / (2 * MAX_DERIV * MAX_DERIV)) as usize;
/// Mismatch products can be twice as large as tensor products.
pub(super) const MISMATCH_FLUSH: usize = (i32::MAX as i64 / (2 * MAX_DIFF * MAX_DERIV)) as usize;
/// Points per rayon task.
const POINTS_PER_TASK: usize = 16;
/// Border tables up to this many entries (`2 * pad`) stay on the stack.
const BORDER_TABLE_STACK_LEN: usize = 128;
/// Level widths up to this keep the Scharr row buffers on the stack (8 kB).
const DERIV_ROWS_STACK_WIDTH: usize = 2048;

/// Error type for [`calc_optical_flow_pyr_lk_u8`] and [`LkPyramidU8`].
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum PyrLkU8Error {
    /// A level cannot be constructed or its memory domain is unsupported.
    #[error(transparent)]
    Image(#[from] kornia_image::ImageError),
    /// An empty image has no pixels to reflect into its border.
    #[error("LK requires a nonempty image")]
    EmptyImage,
    /// The window size must be odd and at least 3.
    #[error("invalid LK window size {0}: must be odd, >= 3 and fit padded coordinates")]
    InvalidWindowSize(usize),
    /// `max_level` exceeds [`PYR_LK_MAX_LEVEL`].
    #[error("invalid LK max_level {0}: at most {PYR_LK_MAX_LEVEL} is supported")]
    InvalidMaxLevel(usize),
    /// The previous pyramid was built without derivatives.
    #[error("the previous pyramid has no derivatives; build it with `with_derivatives = true`")]
    MissingDerivatives,
    /// The two pyramids differ in level count, level size or window padding.
    #[error("pyramids differ: prev {prev_size:?} x {prev_levels} levels (win {prev_win}), next {next_size:?} x {next_levels} levels (win {next_win})")]
    PyramidMismatch {
        /// Level-0 size of the previous pyramid.
        prev_size: ImageSize,
        /// Level count of the previous pyramid.
        prev_levels: usize,
        /// Window size the previous pyramid was padded for.
        prev_win: usize,
        /// Level-0 size of the next pyramid.
        next_size: ImageSize,
        /// Level count of the next pyramid.
        next_levels: usize,
        /// Window size the next pyramid was padded for.
        next_win: usize,
    },
    /// `params.win_size` differs from the window the pyramids were padded for.
    #[error("params.win_size {params} differs from the pyramid window {pyramid}")]
    WindowMismatch {
        /// Window size in the parameters.
        params: usize,
        /// Window size the pyramids were built for.
        pyramid: usize,
    },
    /// Initial flow points length does not match feature count.
    #[error("next_pts_in length ({provided}) does not match prev_pts length ({expected})")]
    InitialFlowLengthMismatch {
        /// Expected number of points.
        expected: usize,
        /// Provided number of points.
        provided: usize,
    },
    /// `params.use_initial_flow` was enabled but `next_pts_in` was not provided.
    #[error("use_initial_flow is true but next_pts_in is None")]
    InitialFlowMissing,
}

/// A row-major plane with `pad` extra columns and rows on every side.
#[derive(Clone)]
struct Plane<T> {
    data: Vec<T>,
    width: usize,
    height: usize,
    pad: usize,
    stride: usize,
}

impl<T: Copy + Default> Plane<T> {
    fn new(width: usize, height: usize, pad: usize) -> Self {
        let stride = width + 2 * pad;
        Self {
            data: vec![T::default(); stride * (height + 2 * pad)],
            width,
            height,
            pad,
            stride,
        }
    }

    /// Index of pixel `(x, y)`; valid for `-pad <= x, y` and `x < width + pad`, `y < height + pad`.
    #[inline]
    fn index(&self, x: isize, y: isize) -> usize {
        ((y + self.pad as isize) * self.stride as isize + x + self.pad as isize) as usize
    }

    /// Offset of the interior origin `(0, 0)`.
    fn origin(&self) -> usize {
        self.pad * self.stride + self.pad
    }
}

impl Plane<u8> {
    /// Fills the padding by reflect-101 from the interior.
    fn reflect_border(&mut self) {
        crate::scratch::with_scratch::<usize, BORDER_TABLE_STACK_LEN, _>(2 * self.pad, |tables| {
            self.reflect_border_with(tables)
        });
    }

    /// `tables` holds `2 * pad` entries for the left and right source columns.
    fn reflect_border_with(&mut self, tables: &mut [usize]) {
        let (w, h, pad, stride) = (self.width as i32, self.height as i32, self.pad, self.stride);
        // Source columns of the left and right padding, relative to the row start.
        let (left, right) = tables.split_at_mut(pad);
        for (x, src) in left.iter_mut().enumerate() {
            *src = pad + reflect_101(x as i32 - pad as i32, w) as usize;
        }
        for (x, src) in right.iter_mut().enumerate() {
            *src = pad + reflect_101(w + x as i32, w) as usize;
        }
        for row in self.data[pad * stride..(pad + self.height) * stride].chunks_exact_mut(stride) {
            for (x, &src) in left.iter().enumerate() {
                row[x] = row[src];
            }
            for (x, &src) in right.iter().enumerate() {
                row[pad + self.width + x] = row[src];
            }
        }
        for y in 0..pad as i32 {
            let above = (reflect_101(y - pad as i32, h) as usize + pad) * stride;
            let below = (reflect_101(h + y, h) as usize + pad) * stride;
            self.data
                .copy_within(above..above + stride, y as usize * stride);
            let dst = (pad + h as usize + y as usize) * stride;
            self.data.copy_within(below..below + stride, dst);
        }
    }
}

/// One pyramid level: the padded image and, for the previous frame, the
/// zero-padded Scharr derivatives.
#[derive(Clone)]
struct Level {
    image: Plane<u8>,
    deriv: Option<(Plane<i16>, Plane<i16>)>,
}

/// u8 image pyramid for [`calc_optical_flow_pyr_lk_u8`], laid out as
/// `cv::buildOpticalFlowPyramid` does: every level padded by (at least) the
/// window size with reflect-101, optional i16 Scharr derivatives per level
/// (unscaled, reflect-101 inside the image, zero outside).
///
/// Build the previous frame's pyramid with derivatives and the next frame's
/// without; a pyramid built with derivatives can serve as either, so the
/// next frame's pyramid of one call can be the previous one of the next call
/// when built with derivatives.
#[derive(Clone)]
pub struct LkPyramidU8 {
    // Exactly one set of levels is populated after a successful build.
    levels: Vec<Level>,
    #[cfg(feature = "cuda")]
    device: Vec<device::Level>,
    win_size: usize,
}

/// Geometry of one tracking window: `win` real rows/columns, padded to
/// `cols` (multiple of [`LANES`]) and `rows` (multiple of [`ROW_PAIR`]).
#[derive(Clone, Copy)]
struct WinShape {
    win: usize,
    cols: usize,
    rows: usize,
}

impl WinShape {
    fn new(win: usize) -> Self {
        Self {
            win,
            cols: win.next_multiple_of(LANES),
            rows: win.next_multiple_of(ROW_PAIR),
        }
    }

    /// Level padding that keeps every window read of a point that passes the
    /// in-image test inside the plane: `-win` on the left/top, `cols` (plus
    /// the bilinear neighbour) on the right, `rows` at the bottom.
    fn pad(&self) -> usize {
        self.cols.max(self.rows) + 1
    }

    fn chunks(&self) -> usize {
        self.cols / LANES
    }

    /// Group complete rows when they fit in the i32 lanes. For a wider row,
    /// split it horizontally instead, keeping the pixel loop free of checks.
    /// Each AVX2 half processes one row of a pair independently.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn sum_blocks<const LIMIT: usize>(
        self,
        rows: usize,
        row_step: usize,
    ) -> impl Iterator<Item = (std::ops::Range<usize>, std::ops::Range<usize>)> {
        let chunks = self.chunks();
        let height = (LIMIT / chunks).max(1) * row_step;
        (0..rows).step_by(height).flat_map(move |y| {
            (0..chunks)
                .step_by(LIMIT)
                .map(move |c| (y..(y + height).min(rows), c..(c + LIMIT).min(chunks)))
        })
    }

    fn len(&self) -> usize {
        self.cols * self.rows
    }

    /// Tile index of window pixel `(x, y)`: rows go in pairs, and each
    /// [`LANES`]-wide chunk of a pair stores row `2p` then row `2p + 1`, so one
    /// 256-bit load holds both rows of a chunk.
    #[inline]
    fn tile(&self, x: usize, y: usize) -> usize {
        ((y / ROW_PAIR) * self.chunks() + x / LANES) * (ROW_PAIR * LANES)
            + (y % ROW_PAIR) * LANES
            + x % LANES
    }
}

impl LkPyramidU8 {
    /// Build the pyramid of `image` for tracking with window `win_size`.
    /// CUDA images build on their own stream and keep all levels on the GPU.
    /// The tracker accepts two host pyramids or two pyramids on the same CUDA context.
    ///
    /// Levels follow OpenCV: each is `ceil(w / 2)` by `ceil(h / 2)` of the one
    /// below, made with the 5x5 Gaussian pyrDown, and the pyramid stops early
    /// at the level whose half size would be `<= win_size` in either axis.
    ///
    /// # Arguments
    ///
    /// * `image` - Grayscale frame.
    /// * `win_size` - LK window size in pixels (odd, >= 3).
    /// * `max_level` - Highest level (0 means the image only).
    /// * `with_derivatives` - Also compute the Scharr derivatives each level;
    ///   required for the previous frame.
    ///
    /// # Returns
    ///
    /// The pyramid.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid window or level count, an empty image,
    /// unsupported device geometry, or a CUDA allocation or launch failure.
    pub fn new(
        image: &Image<u8, 1>,
        win_size: usize,
        max_level: usize,
        with_derivatives: bool,
    ) -> Result<Self, PyrLkU8Error> {
        let mut pyramid = Self {
            levels: Vec::new(),
            #[cfg(feature = "cuda")]
            device: Vec::new(),
            win_size,
        };
        pyramid.rebuild(image, win_size, max_level, with_derivatives)?;
        Ok(pyramid)
    }

    /// Rebuild in place for a new frame, reusing the level buffers when the
    /// geometry, backend, stream and derivative selection are unchanged.
    ///
    /// # Arguments
    ///
    /// Same as [`LkPyramidU8::new`].
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// Same as [`LkPyramidU8::new`].
    pub fn rebuild(
        &mut self,
        image: &Image<u8, 1>,
        win_size: usize,
        max_level: usize,
        with_derivatives: bool,
    ) -> Result<(), PyrLkU8Error> {
        if win_size < 3 || win_size.is_multiple_of(2) || win_size > i32::MAX as usize / 2 - LANES {
            return Err(PyrLkU8Error::InvalidWindowSize(win_size));
        }
        if max_level > PYR_LK_MAX_LEVEL {
            return Err(PyrLkU8Error::InvalidMaxLevel(max_level));
        }
        if image.cols() == 0 || image.rows() == 0 {
            return Err(PyrLkU8Error::EmptyImage);
        }
        let pad = WinShape::new(win_size).pad();
        let (sizes, count) = level_sizes(image.size(), win_size, max_level);
        let sizes = &sizes[..count];
        #[cfg(feature = "cuda")]
        {
            use crate::cuda::dispatch::{single_residency, Residency};
            if let Residency::Device(exec) = single_residency(image)? {
                let dst = &mut self.device;
                let gradients = with_derivatives;
                exec.run(|s| device::build(dst, s, image, sizes, pad, gradients, false))?;
                self.levels.clear();
                self.win_size = win_size;
                return Ok(());
            }
            self.device.clear();
        }
        let reuse = self.win_size == win_size
            && self.levels.len() == sizes.len()
            && self
                .levels
                .iter()
                .zip(sizes)
                .all(|(l, s)| l.image.width == s.width && l.image.height == s.height);
        if !reuse {
            self.levels = sizes
                .iter()
                .map(|s| Level {
                    image: Plane::new(s.width, s.height, pad),
                    deriv: None,
                })
                .collect();
        }
        self.win_size = win_size;
        for k in 0..self.levels.len() {
            let (below, rest) = self.levels.split_at_mut(k);
            let level = &mut rest[0];
            match below.last() {
                None => copy_into(image, &mut level.image),
                Some(prev) => downsample_into(&prev.image, &mut level.image),
            }
            level.image.reflect_border();
            if with_derivatives {
                let (w, h) = (level.image.width, level.image.height);
                let deriv = level
                    .deriv
                    .get_or_insert_with(|| (Plane::new(w, h, pad), Plane::new(w, h, pad)));
                scharr_deriv_i16(&level.image, &mut deriv.0, &mut deriv.1);
            } else {
                level.deriv = None;
            }
        }
        Ok(())
    }

    /// Number of levels (the effective `max_level + 1`).
    pub fn num_levels(&self) -> usize {
        #[cfg(feature = "cuda")]
        if !self.device.is_empty() {
            return self.device.len();
        }
        self.levels.len()
    }

    /// Window size the levels are padded for.
    pub fn win_size(&self) -> usize {
        self.win_size
    }

    /// Size of level 0.
    pub fn size(&self) -> ImageSize {
        #[cfg(feature = "cuda")]
        if let Some(first) = self.device.first() {
            return first.size;
        }
        self.levels.first().map_or(
            ImageSize {
                width: 0,
                height: 0,
            },
            |l| ImageSize {
                width: l.image.width,
                height: l.image.height,
            },
        )
    }
}

/// Level sizes as `cv::buildOpticalFlowPyramid` makes them, on the stack:
/// `(sizes, count)`, `count <= max_level + 1`.
pub(super) fn level_sizes(
    size: ImageSize,
    win: usize,
    max_level: usize,
) -> ([ImageSize; PYR_LK_MAX_LEVEL + 1], usize) {
    let mut sizes = [size; PYR_LK_MAX_LEVEL + 1];
    let mut count = 1;
    let mut s = size;
    for _ in 0..max_level {
        s = ImageSize {
            width: s.width.div_ceil(2),
            height: s.height.div_ceil(2),
        };
        if s.width <= win || s.height <= win {
            break;
        }
        sizes[count] = s;
        count += 1;
    }
    (sizes, count)
}

fn copy_into(image: &Image<u8, 1>, plane: &mut Plane<u8>) {
    let (w, origin, stride) = (plane.width, plane.origin(), plane.stride);
    for (y, row) in image.as_slice().chunks_exact(w).enumerate() {
        plane.data[origin + y * stride..][..w].copy_from_slice(row);
    }
}

fn downsample_into(src: &Plane<u8>, dst: &mut Plane<u8>) {
    let (so, ss, sw, sh) = (src.origin(), src.stride, src.width, src.height);
    let (d_origin, d_stride, dw) = (dst.origin(), dst.stride, dst.width);
    pyrdown_c1_u8_strided(
        &src.data[so..],
        ss,
        sw,
        sh,
        &mut dst.data[d_origin..],
        d_stride,
        dw,
    );
}

/// Computes unscaled 3×3 Scharr derivatives on a reflect-101 padded level.
/// Each output plane keeps its zero border. Large levels can use up to three row bands.
fn scharr_deriv_i16(image: &Plane<u8>, ix: &mut Plane<i16>, iy: &mut Plane<i16>) {
    // Limit fan-out because the next pyramid level runs serially after the join.
    const MAX_BANDS: usize = 3;
    const MIN_PIXELS: usize = 1728 * 972;
    let stride = image.stride;
    let top = image.pad * stride;
    let rows = top..top + image.height * stride;
    let dx = &mut ix.data[rows.clone()];
    let dy = &mut iy.data[rows];

    // Wider levels use heap scratch. Keep a single buffer for those levels.
    if image.width > DERIV_ROWS_STACK_WIDTH || image.width * image.height < MIN_PIXELS {
        return scharr_band(image, 0, dx, dy);
    }
    let bands = current_num_threads().min(MAX_BANDS);
    if bands == 1 {
        return scharr_band(image, 0, dx, dy);
    }
    let height = image.height.div_ceil(bands);
    par_row_chunks_mut(dx, stride, height)
        .zip(par_row_chunks_mut(dy, stride, height))
        .enumerate()
        .for_each(|(band, (x, y))| scharr_band(image, band * height, x, y));
}

/// Writes the rows starting at `first` into disjoint bands of both derivative planes.
/// Each call owns its smooth and difference buffers and reads neighboring rows
/// across band boundaries from the full padded image.
fn scharr_band(image: &Plane<u8>, first: usize, ix: &mut [i16], iy: &mut [i16]) {
    let w = image.width;
    // The row buffers are taken here, outside the AVX2 function, so the row
    // loops inline into it without crossing a closure.
    crate::scratch::with_scratch::<i16, { 2 * (DERIV_ROWS_STACK_WIDTH + 2) }, _>(
        2 * (w + 2),
        |buf| {
            let (smooth, diff) = buf.split_at_mut(w + 2);
            #[cfg(target_arch = "x86_64")]
            if crate::simd::cpu_features().has_avx2 {
                // SAFETY: AVX2 is present.
                unsafe { scharr_deriv_i16_avx2(image, first, ix, iy, smooth, diff) };
                return;
            }
            scharr_deriv_i16_rows(image, first, ix, iy, smooth, diff);
        },
    );
}

/// Runs the portable row loops with AVX2 enabled.
///
/// # Safety
///
/// The caller must verify that the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scharr_deriv_i16_avx2(
    image: &Plane<u8>,
    first: usize,
    ix: &mut [i16],
    iy: &mut [i16],
    smooth: &mut [i16],
    diff: &mut [i16],
) {
    scharr_deriv_i16_rows(image, first, ix, iy, smooth, diff);
}

/// `smooth` and `diff` hold `w + 2` vertical results of one row.
#[inline(always)]
fn scharr_deriv_i16_rows(
    image: &Plane<u8>,
    first: usize,
    ix: &mut [i16],
    iy: &mut [i16],
    smooth: &mut [i16],
    diff: &mut [i16],
) {
    let w = image.width;
    let x_rows = ix.chunks_exact_mut(image.stride);
    let y_rows = iy.chunks_exact_mut(image.stride);
    for (offset, (dx, dy)) in x_rows.zip(y_rows).enumerate() {
        let start = image.index(-1, (first + offset) as isize);
        let above = &image.data[start - image.stride..][..w + 2];
        let center = &image.data[start..][..w + 2];
        let below = &image.data[start + image.stride..][..w + 2];
        let it = smooth
            .iter_mut()
            .zip(diff.iter_mut())
            .zip(above)
            .zip(center)
            .zip(below);
        for ((((s, d), &a), &c), &b) in it {
            let (a, c, b) = (i16::from(a), i16::from(c), i16::from(b));
            *s = (a + b) * 3 + c * 10;
            *d = b - a;
        }
        let rows = dx[image.pad..][..w]
            .iter_mut()
            .zip(&mut dy[image.pad..][..w])
            .zip(smooth.windows(3))
            .zip(diff.windows(3));
        for (((gx, gy), s), d) in rows {
            *gx = s[2] - s[0];
            *gy = (d[0] + d[2]) * 3 + d[1] * 10;
        }
    }
}

/// Q14 bilinear weights `[w00, w01, w10, w11]` for fractions `(a, b)`, rounded as OpenCV does.
#[inline]
pub(super) fn q14_weights(a: f32, b: f32) -> [i32; 4] {
    let one = W_ONE as f32;
    let w00 = ((1.0 - a) * (1.0 - b) * one).round_ties_even() as i32;
    let w01 = (a * (1.0 - b) * one).round_ties_even() as i32;
    let w10 = ((1.0 - a) * b * one).round_ties_even() as i32;
    [w00, w01, w10, W_ONE - w00 - w01 - w10]
}

#[inline]
pub(super) fn descale(v: i32, n: i32) -> i32 {
    (v + (1 << (n - 1))) >> n
}

/// The previous frame's window at one level: samples (`I * 32`) and
/// derivatives in [`WinShape::tile`] layout, padding lanes zero.
struct Window {
    shape: WinShape,
    i: Vec<i16>,
    ix: Vec<i16>,
    iy: Vec<i16>,
}

impl Window {
    fn new(shape: WinShape) -> Self {
        Self {
            shape,
            i: vec![0; shape.len()],
            ix: vec![0; shape.len()],
            iy: vec![0; shape.len()],
        }
    }

    /// Samples the window at integer corner `(x0, y0)` with weights `w` and
    /// returns the integer structure tensor `(A11, A12, A22)`. Exact, so
    /// every ISA path fills the same window.
    fn extract(
        &mut self,
        level: &Level,
        deriv: &(Plane<i16>, Plane<i16>),
        x0: isize,
        y0: isize,
        w: [i32; 4],
    ) -> (i64, i64, i64) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is part of x86_64; the corner passed the in-image
            // test, so with `WinShape::pad` every read lies inside the planes.
            return unsafe { self.extract_sse2(level, deriv, x0, y0, w) };
        }
        #[allow(unreachable_code)]
        self.extract_scalar(level, deriv, x0, y0, w)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    unsafe fn extract_sse2(
        &mut self,
        level: &Level,
        deriv: &(Plane<i16>, Plane<i16>),
        x0: isize,
        y0: isize,
        w: [i32; 4],
    ) -> (i64, i64, i64) {
        use std::arch::x86_64::*;
        let s = self.shape;
        let img = &level.image;
        let (dxp, dyp) = deriv;
        let (is, ds) = (img.stride, dxp.stride);
        debug_assert!(img.index(x0, y0 + s.win as isize) + s.cols < img.data.len());
        let qw0 = _mm_set1_epi32((w[1] << 16) | (w[0] & 0xffff));
        let qw1 = _mm_set1_epi32((w[3] << 16) | (w[2] & 0xffff));
        let half_i = _mm_set1_epi32(1 << (SAMPLE_SHIFT - 1));
        let half_d = _mm_set1_epi32(1 << (W_BITS - 1));
        let z = _mm_setzero_si128();
        // Lanes `x >= win` of the last chunk stay zero.
        let mut tail = [0i16; LANES];
        tail.iter_mut()
            .enumerate()
            .for_each(|(k, m)| *m = if (s.cols - LANES + k) < s.win { -1 } else { 0 });
        let tail = _mm_loadu_si128(tail.as_ptr() as *const __m128i);
        let (mut a11, mut a12, mut a22) = (0i64, 0i64, 0i64);
        for (rows, chunks) in s.sum_blocks::<TENSOR_FLUSH>(s.win, 1) {
            let (mut q11, mut q12, mut q22) = (z, z, z);
            for y in rows {
                let pi = img.data.as_ptr().add(img.index(x0, y0 + y as isize));
                let px = dxp.data.as_ptr().add(dxp.index(x0, y0 + y as isize));
                let py = dyp.data.as_ptr().add(dyp.index(x0, y0 + y as isize));
                for c in chunks.clone() {
                    let x = c * LANES;
                    let ld8 =
                        |p: *const u8| _mm_unpacklo_epi8(_mm_loadl_epi64(p as *const __m128i), z);
                    let (a0, a1) = (ld8(pi.add(x)), ld8(pi.add(x + 1)));
                    let (b0, b1) = (ld8(pi.add(x + is)), ld8(pi.add(x + is + 1)));
                    let bil = |a0, a1, b0, b1, half| {
                        let lo = _mm_add_epi32(
                            _mm_madd_epi16(_mm_unpacklo_epi16(a0, a1), qw0),
                            _mm_madd_epi16(_mm_unpacklo_epi16(b0, b1), qw1),
                        );
                        let hi = _mm_add_epi32(
                            _mm_madd_epi16(_mm_unpackhi_epi16(a0, a1), qw0),
                            _mm_madd_epi16(_mm_unpackhi_epi16(b0, b1), qw1),
                        );
                        (_mm_add_epi32(lo, half), _mm_add_epi32(hi, half))
                    };
                    let (lo, hi) = bil(a0, a1, b0, b1, half_i);
                    let iv = _mm_packs_epi32(
                        _mm_srai_epi32(lo, SAMPLE_SHIFT),
                        _mm_srai_epi32(hi, SAMPLE_SHIFT),
                    );
                    let ld16 = |p: *const i16| _mm_loadu_si128(p as *const __m128i);
                    let (lo, hi) = bil(
                        ld16(px.add(x)),
                        ld16(px.add(x + 1)),
                        ld16(px.add(x + ds)),
                        ld16(px.add(x + ds + 1)),
                        half_d,
                    );
                    let gx =
                        _mm_packs_epi32(_mm_srai_epi32(lo, W_BITS), _mm_srai_epi32(hi, W_BITS));
                    let (lo, hi) = bil(
                        ld16(py.add(x)),
                        ld16(py.add(x + 1)),
                        ld16(py.add(x + ds)),
                        ld16(py.add(x + ds + 1)),
                        half_d,
                    );
                    let gy =
                        _mm_packs_epi32(_mm_srai_epi32(lo, W_BITS), _mm_srai_epi32(hi, W_BITS));
                    let (iv, gx, gy) = if c + 1 == s.chunks() {
                        (
                            _mm_and_si128(iv, tail),
                            _mm_and_si128(gx, tail),
                            _mm_and_si128(gy, tail),
                        )
                    } else {
                        (iv, gx, gy)
                    };
                    let t = s.tile(x, y);
                    _mm_storeu_si128(self.i.as_mut_ptr().add(t) as *mut __m128i, iv);
                    _mm_storeu_si128(self.ix.as_mut_ptr().add(t) as *mut __m128i, gx);
                    _mm_storeu_si128(self.iy.as_mut_ptr().add(t) as *mut __m128i, gy);
                    q11 = _mm_add_epi32(q11, _mm_madd_epi16(gx, gx));
                    q12 = _mm_add_epi32(q12, _mm_madd_epi16(gx, gy));
                    q22 = _mm_add_epi32(q22, _mm_madd_epi16(gy, gy));
                }
            }
            a11 += hsum_epi32_sse2(q11);
            a12 += hsum_epi32_sse2(q12);
            a22 += hsum_epi32_sse2(q22);
        }
        (a11, a12, a22)
    }

    fn extract_scalar(
        &mut self,
        level: &Level,
        deriv: &(Plane<i16>, Plane<i16>),
        x0: isize,
        y0: isize,
        w: [i32; 4],
    ) -> (i64, i64, i64) {
        let s = self.shape;
        let img = &level.image;
        let (dxp, dyp) = deriv;
        let (mut a11, mut a12, mut a22) = (0i64, 0i64, 0i64);
        for y in 0..s.win {
            let ri = img.index(x0, y0 + y as isize);
            let rd = dxp.index(x0, y0 + y as isize);
            let (is, ds) = (img.stride, dxp.stride);
            for x in 0..s.win {
                let p = |d: &[u8], o: usize| i32::from(d[o]);
                let q = |d: &[i16], o: usize| i32::from(d[o]);
                let (i0, d0) = (ri + x, rd + x);
                let ival = p(&img.data, i0) * w[0]
                    + p(&img.data, i0 + 1) * w[1]
                    + p(&img.data, i0 + is) * w[2]
                    + p(&img.data, i0 + is + 1) * w[3];
                let bil = |d: &[i16]| {
                    q(d, d0) * w[0]
                        + q(d, d0 + 1) * w[1]
                        + q(d, d0 + ds) * w[2]
                        + q(d, d0 + ds + 1) * w[3]
                };
                let ixv = descale(bil(&dxp.data), W_BITS);
                let iyv = descale(bil(&dyp.data), W_BITS);
                let t = s.tile(x, y);
                self.i[t] = descale(ival, SAMPLE_SHIFT) as i16;
                self.ix[t] = ixv as i16;
                self.iy[t] = iyv as i16;
                a11 += i64::from(ixv * ixv);
                a12 += i64::from(ixv * iyv);
                a22 += i64::from(iyv * iyv);
            }
        }
        (a11, a12, a22)
    }
}

/// Mismatch vector `(sum (J - I) Ix, sum (J - I) Iy)` of the window at
/// integer corner `j0` of `next` with weights `w`. Exact, so every ISA path
/// returns the same integers.
fn mismatch(next: &Plane<u8>, j0: usize, w: [i32; 4], win: &Window) -> (i64, i64) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::simd::cpu_features().has_avx2 {
            // SAFETY: AVX2 is present; `j0` passed the in-image test, so with
            // the level padding of `WinShape::pad` every read lies in `next`.
            return unsafe { dispatch_mismatch_avx2(next, j0, w, win) };
        }
        // SAFETY: SSE2 is part of x86_64; same bounds as above.
        return unsafe { mismatch_sse2(next, j0, w, win) };
    }
    #[allow(unreachable_code)]
    mismatch_scalar(next, j0, w, win)
}

fn mismatch_scalar(next: &Plane<u8>, j0: usize, w: [i32; 4], win: &Window) -> (i64, i64) {
    let s = win.shape;
    let st = next.stride;
    let (mut b1, mut b2) = (0i64, 0i64);
    for y in 0..s.rows {
        for x in 0..s.cols {
            let o = j0 + y * st + x;
            let j = |o: usize| i32::from(next.data[o]);
            let jv = j(o) * w[0] + j(o + 1) * w[1] + j(o + st) * w[2] + j(o + st + 1) * w[3];
            let t = s.tile(x, y);
            let diff = descale(jv, SAMPLE_SHIFT) - i32::from(win.i[t]);
            b1 += i64::from(diff * i32::from(win.ix[t]));
            b2 += i64::from(diff * i32::from(win.iy[t]));
        }
    }
    (b1, b2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn mismatch_sse2(next: &Plane<u8>, j0: usize, w: [i32; 4], win: &Window) -> (i64, i64) {
    use std::arch::x86_64::*;
    let s = win.shape;
    let st = next.stride;
    debug_assert!(j0 + (s.rows) * st + s.cols < next.data.len());
    let jp = next.data.as_ptr().add(j0);
    let (ip, xp, yp) = (win.i.as_ptr(), win.ix.as_ptr(), win.iy.as_ptr());
    let qw0 = _mm_set1_epi32((w[1] << 16) | (w[0] & 0xffff));
    let qw1 = _mm_set1_epi32((w[3] << 16) | (w[2] & 0xffff));
    let half = _mm_set1_epi32(1 << (SAMPLE_SHIFT - 1));
    let z = _mm_setzero_si128();
    let (mut b1, mut b2) = (0i64, 0i64);
    for (rows, chunks) in s.sum_blocks::<MISMATCH_FLUSH>(s.rows, 1) {
        let (mut q1, mut q2) = (z, z);
        for yy in rows {
            let r0 = jp.add(yy * st);
            let r1 = r0.add(st);
            for c in chunks.clone() {
                let x = c * LANES;
                let ld = |p: *const u8| _mm_unpacklo_epi8(_mm_loadl_epi64(p as *const __m128i), z);
                let (a0, a1, c0, c1) = (
                    ld(r0.add(x)),
                    ld(r0.add(x + 1)),
                    ld(r1.add(x)),
                    ld(r1.add(x + 1)),
                );
                let lo = _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(a0, a1), qw0),
                    _mm_madd_epi16(_mm_unpacklo_epi16(c0, c1), qw1),
                );
                let hi = _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpackhi_epi16(a0, a1), qw0),
                    _mm_madd_epi16(_mm_unpackhi_epi16(c0, c1), qw1),
                );
                let lo = _mm_srai_epi32(_mm_add_epi32(lo, half), SAMPLE_SHIFT);
                let hi = _mm_srai_epi32(_mm_add_epi32(hi, half), SAMPLE_SHIFT);
                let t = s.tile(x, yy);
                let i = _mm_loadu_si128(ip.add(t) as *const __m128i);
                let diff = _mm_sub_epi16(_mm_packs_epi32(lo, hi), i);
                let gx = _mm_loadu_si128(xp.add(t) as *const __m128i);
                let gy = _mm_loadu_si128(yp.add(t) as *const __m128i);
                q1 = _mm_add_epi32(q1, _mm_madd_epi16(diff, gx));
                q2 = _mm_add_epi32(q2, _mm_madd_epi16(diff, gy));
            }
        }
        b1 += hsum_epi32_sse2(q1);
        b2 += hsum_epi32_sse2(q2);
    }
    (b1, b2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn hsum_epi32_sse2(v: std::arch::x86_64::__m128i) -> i64 {
    let mut lanes = [0i32; 4];
    std::arch::x86_64::_mm_storeu_si128(lanes.as_mut_ptr() as *mut _, v);
    lanes.iter().map(|&l| i64::from(l)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dispatch_mismatch_avx2(
    next: &Plane<u8>,
    j0: usize,
    w: [i32; 4],
    win: &Window,
) -> (i64, i64) {
    // Keep the block bounds and tile strides constant in the default window.
    // SAFETY: The caller guarantees AVX2 and a padded window at j0.
    // Only select the constant layout when it matches the stored shape.
    unsafe {
        if win.shape.win == PyrLKParams::default().win_size {
            mismatch_avx2::<true>(next, j0, w, win)
        } else {
            mismatch_avx2::<false>(next, j0, w, win)
        }
    }
}

/// Accumulate the two mismatch sums in bounded blocks of row pairs.
///
/// # Safety
/// Requires AVX2. Starting at `j0`, the padded plane must cover all rounded
/// window rows and columns plus one extra neighbour in each direction.
/// When `DEFAULT` is true, the window must have the default size.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mismatch_avx2<const DEFAULT: bool>(
    next: &Plane<u8>,
    j0: usize,
    w: [i32; 4],
    win: &Window,
) -> (i64, i64) {
    use std::arch::x86_64::*;
    let s = if DEFAULT {
        debug_assert_eq!(win.shape.win, PyrLKParams::default().win_size);
        WinShape::new(PyrLKParams::default().win_size)
    } else {
        win.shape
    };
    let st = next.stride;
    debug_assert!(j0 + (s.rows) * st + s.cols < next.data.len());
    let jp = next.data.as_ptr().add(j0);
    let (ip, xp, yp) = (win.i.as_ptr(), win.ix.as_ptr(), win.iy.as_ptr());
    let qw0 = _mm256_set1_epi32((w[1] << 16) | (w[0] & 0xffff));
    let qw1 = _mm256_set1_epi32((w[3] << 16) | (w[2] & 0xffff));
    let half = _mm256_set1_epi32(1 << (SAMPLE_SHIFT - 1));
    let (mut b1, mut b2) = (0i64, 0i64);
    // Rows `y` and `y + 1` of 8 u8 at `p`, widened to 16 u16 (row y in the low half).
    macro_rules! ld2 {
        ($p:expr) => {{
            let p: *const u8 = $p;
            let a = _mm_loadl_epi64(p as *const __m128i);
            let b = _mm_loadl_epi64(p.add(st) as *const __m128i);
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(a, b))
        }};
    }
    let z = _mm256_setzero_si256();
    for (rows, chunks) in s.sum_blocks::<MISMATCH_FLUSH>(s.rows, ROW_PAIR) {
        let (mut q1, mut q2) = (z, z);
        for yy in rows.step_by(ROW_PAIR) {
            let r0 = jp.add(yy * st);
            let r1 = r0.add(st);
            for c in chunks.clone() {
                let x = c * LANES;
                let (a0, a1, c0, c1) = (
                    ld2!(r0.add(x)),
                    ld2!(r0.add(x + 1)),
                    ld2!(r1.add(x)),
                    ld2!(r1.add(x + 1)),
                );
                let lo = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(a0, a1), qw0),
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(c0, c1), qw1),
                );
                let hi = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(a0, a1), qw0),
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(c0, c1), qw1),
                );
                let lo = _mm256_srai_epi32(_mm256_add_epi32(lo, half), SAMPLE_SHIFT);
                let hi = _mm256_srai_epi32(_mm256_add_epi32(hi, half), SAMPLE_SHIFT);
                let t = s.tile(x, yy);
                let i = _mm256_loadu_si256(ip.add(t) as *const __m256i);
                let diff = _mm256_sub_epi16(_mm256_packs_epi32(lo, hi), i);
                let gx = _mm256_loadu_si256(xp.add(t) as *const __m256i);
                let gy = _mm256_loadu_si256(yp.add(t) as *const __m256i);
                q1 = _mm256_add_epi32(q1, _mm256_madd_epi16(diff, gx));
                q2 = _mm256_add_epi32(q2, _mm256_madd_epi16(diff, gy));
            }
        }
        b1 += hsum_epi32_avx2(q1);
        b2 += hsum_epi32_avx2(q2);
    }
    (b1, b2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32_avx2(v: std::arch::x86_64::__m256i) -> i64 {
    let mut lanes = [0i32; 8];
    std::arch::x86_64::_mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, v);
    lanes.iter().map(|&l| i64::from(l)).sum()
}

/// `sum |J - I|` over the real window, in window units.
fn abs_error(next: &Plane<u8>, j0: usize, w: [i32; 4], win: &Window) -> i64 {
    let s = win.shape;
    let st = next.stride;
    let mut sum = 0i64;
    for y in 0..s.win {
        for x in 0..s.win {
            let o = j0 + y * st + x;
            let j = |o: usize| i32::from(next.data[o]);
            let jv = j(o) * w[0] + j(o + 1) * w[1] + j(o + st) * w[2] + j(o + st + 1) * w[3];
            let diff = descale(jv, SAMPLE_SHIFT) - i32::from(win.i[s.tile(x, y)]);
            sum += i64::from(diff.abs());
        }
    }
    sum
}

/// Integer corner of a window whose top-left is at `p`, if the window still
/// overlaps the level as OpenCV requires (`-win <= floor(p) < size`). A NaN
/// coordinate fails every comparison, so it is rejected explicitly.
#[inline]
pub(super) fn corner(p: [f32; 2], win: usize, width: usize, height: usize) -> Option<[isize; 2]> {
    let (x, y) = (p[0].floor(), p[1].floor());
    let w = win as f32;
    if x.is_nan() || y.is_nan() || x < -w || x >= width as f32 || y < -w || y >= height as f32 {
        return None;
    }
    Some([x as isize, y as isize])
}

struct TrackOut {
    pt: [f32; 2],
    status: u8,
    error: f32,
}

/// Inverse-compositional LK of one point through all levels, OpenCV's
/// `LKTrackerInvoker` step for step.
/// Keep the CUDA `lk_track_u8` solve in this order.
fn track_point(
    prev: &LkPyramidU8,
    next: &LkPyramidU8,
    p0: [f32; 2],
    guess: Option<[f32; 2]>,
    params: &PyrLKParams,
    win: &mut Window,
) -> TrackOut {
    let shape = win.shape;
    let half_win = (shape.win as f32 - 1.0) * 0.5;
    let max_level = params.max_level.min(prev.levels.len() - 1);
    let use_eps = matches!(params.term_criteria, TermCriteria::Eps | TermCriteria::Both);
    let eps2 = f64::from(params.epsilon) * f64::from(params.epsilon);
    let area = (shape.win * shape.win) as f32;
    let mut out = TrackOut {
        pt: [0.0; 2],
        status: 1,
        error: 0.0,
    };
    for level in (0..=max_level).rev() {
        let scale = 1.0 / (1u32 << level) as f32;
        let prev_pt = [p0[0] * scale, p0[1] * scale];
        out.pt = if level == max_level {
            guess.map_or(prev_pt, |g| [g[0] * scale, g[1] * scale])
        } else {
            [out.pt[0] * 2.0, out.pt[1] * 2.0]
        };
        let (lp, ln) = (&prev.levels[level], &next.levels[level]);
        let Some(deriv) = lp.deriv.as_ref() else {
            out.status = 0;
            return out;
        };
        let (lw, lh) = (lp.image.width, lp.image.height);
        let tl = [prev_pt[0] - half_win, prev_pt[1] - half_win];
        let Some([ix0, iy0]) = corner(tl, shape.win, lw, lh) else {
            if level == 0 {
                out.status = 0;
                out.error = 0.0;
            }
            continue;
        };
        let w = q14_weights(tl[0] - ix0 as f32, tl[1] - iy0 as f32);
        let (ia11, ia12, ia22) = win.extract(lp, deriv, ix0, iy0, w);
        let (a11, a12, a22) = (
            ia11 as f32 * FLT_SCALE,
            ia12 as f32 * FLT_SCALE,
            ia22 as f32 * FLT_SCALE,
        );
        let det = a11 * a22 - a12 * a12;
        let min_eig =
            (a22 + a11 - ((a11 - a22) * (a11 - a22) + 4.0 * a12 * a12).sqrt()) / (2.0 * area);
        if min_eig < params.min_eigen_threshold || det < f32::EPSILON {
            if level == 0 {
                out.status = 0;
            }
            continue;
        }
        let inv_det = 1.0 / det;
        let mut np = [out.pt[0] - half_win, out.pt[1] - half_win];
        let mut prev_delta = [0.0f32; 2];
        for it in 0..params.max_iter {
            let Some([jx, jy]) = corner(np, shape.win, lw, lh) else {
                if level == 0 {
                    out.status = 0;
                }
                break;
            };
            let w = q14_weights(np[0] - jx as f32, np[1] - jy as f32);
            let (ib1, ib2) = mismatch(&ln.image, ln.image.index(jx, jy), w, win);
            let (b1, b2) = (ib1 as f32 * FLT_SCALE, ib2 as f32 * FLT_SCALE);
            let delta = [
                (a12 * b2 - a22 * b1) * inv_det,
                (a12 * b1 - a11 * b2) * inv_det,
            ];
            np = [np[0] + delta[0], np[1] + delta[1]];
            out.pt = [np[0] + half_win, np[1] + half_win];
            let d2 = f64::from(delta[0]) * f64::from(delta[0])
                + f64::from(delta[1]) * f64::from(delta[1]);
            if use_eps && d2 <= eps2 {
                break;
            }
            if it > 0
                && (delta[0] + prev_delta[0]).abs() < OSCILLATION_TOL
                && (delta[1] + prev_delta[1]).abs() < OSCILLATION_TOL
            {
                out.pt = [out.pt[0] - delta[0] * 0.5, out.pt[1] - delta[1] * 0.5];
                break;
            }
            prev_delta = delta;
        }
        if out.status == 1 && level == 0 {
            let tl = [out.pt[0] - half_win, out.pt[1] - half_win];
            let Some([jx, jy]) = corner(tl, shape.win, lw, lh) else {
                out.status = 0;
                continue;
            };
            let w = q14_weights(tl[0] - jx as f32, tl[1] - jy as f32);
            let sum = abs_error(&ln.image, ln.image.index(jx, jy), w, win);
            out.error = sum as f32 / (SAMPLE_UNIT * area);
        }
    }
    out
}

/// Sparse pyramidal Lucas-Kanade on u8 pyramids with OpenCV's fixed-point
/// arithmetic and status rules.
///
/// This is `cv::calcOpticalFlowPyrLK` without the `OPTFLOW_LK_GET_MIN_EIGENVALS`
/// flag: Q14 bilinear weights, i16 Scharr derivatives, exact integer window
/// sums, the oscillation half-step, and status 0 when a window leaves the
/// image (by more than the window size), when the minimum eigenvalue of the
/// structure tensor divided by the window area is below
/// `params.min_eigen_threshold`, or when its determinant is below
/// `f32::EPSILON`. `params.border_mode` is ignored: borders are the
/// pyramid's reflect-101 padding. With [`TermCriteria::Count`] the epsilon
/// test is skipped; with `Eps` or `Both` iterations stop once
/// `|delta| <= params.epsilon`, and `params.max_iter` always caps them.
///
/// The error of a tracked point is the mean absolute difference between the
/// two windows in pixel values. Status-0 points keep their last estimate.
///
/// CUDA reads points and optional guesses from the host and returns results synchronously.
///
/// # Arguments
///
/// * `prev` - Pyramid of the previous frame, built with derivatives.
/// * `next` - Pyramid of the next frame, same geometry.
/// * `prev_pts` - Points to track, in level-0 pixels.
/// * `next_pts_in` - Initial guesses, used when `params.use_initial_flow`.
/// * `params` - LK parameters; `win_size` must equal the pyramids' window.
///
/// # Returns
///
/// The tracked points, status and error per point.
///
/// # Errors
///
/// [`PyrLkU8Error`] when the pyramids do not match each other or `params`,
/// the previous one lacks derivatives, the initial flow is inconsistent,
/// memory domains or CUDA contexts differ, or CUDA execution fails.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::optical_flow_pyr_lk::{calc_optical_flow_pyr_lk_u8, LkPyramidU8, PyrLKParams};
///
/// let size = ImageSize { width: 64, height: 64 };
/// let data: Vec<u8> = (0..64 * 64).map(|i| ((i % 64) * (i / 64) % 251) as u8).collect();
/// let img = Image::<u8, 1>::new(size, data).unwrap();
/// let params = PyrLKParams { max_level: 1, ..PyrLKParams::default() };
/// let prev = LkPyramidU8::new(&img, params.win_size, params.max_level, true).unwrap();
/// let next = LkPyramidU8::new(&img, params.win_size, params.max_level, false).unwrap();
/// let res = calc_optical_flow_pyr_lk_u8(&prev, &next, &[[32.0, 32.0]], None, &params).unwrap();
/// assert_eq!(res.status, vec![1]);
/// assert!((res.next_pts[0][0] - 32.0).abs() < 1e-3);
/// ```
pub fn calc_optical_flow_pyr_lk_u8(
    prev: &LkPyramidU8,
    next: &LkPyramidU8,
    prev_pts: &[[f32; 2]],
    next_pts_in: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
) -> Result<PyrLKResult, PyrLkU8Error> {
    check_inputs(prev, next, prev_pts, next_pts_in, params)?;
    let guesses = next_pts_in.filter(|_| params.use_initial_flow);
    #[cfg(feature = "cuda")]
    if !prev.device.is_empty() {
        return device::track(&prev.device, &next.device, prev_pts, guesses, params, false);
    }
    let shape = WinShape::new(prev.win_size);
    let mut tracked: Vec<TrackOut> = Vec::with_capacity(prev_pts.len());
    prev_pts
        .par_chunks(POINTS_PER_TASK)
        .enumerate()
        .map(|(k, pts)| {
            let mut win = Window::new(shape);
            pts.iter()
                .enumerate()
                .map(|(i, &p)| {
                    let g = guesses.map(|g| g[k * POINTS_PER_TASK + i]);
                    track_point(prev, next, p, g, params, &mut win)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .into_iter()
        .for_each(|chunk| tracked.extend(chunk));
    Ok(PyrLKResult {
        next_pts: tracked.iter().map(|t| t.pt).collect(),
        status: tracked.iter().map(|t| t.status).collect(),
        error: tracked.iter().map(|t| t.error).collect(),
    })
}

/// Checks pyramid compatibility from level zero, previous-frame derivatives and initial guesses.
fn check_inputs(
    prev: &LkPyramidU8,
    next: &LkPyramidU8,
    prev_pts: &[[f32; 2]],
    next_pts_in: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
) -> Result<(), PyrLkU8Error> {
    #[cfg(feature = "cuda")]
    if prev.device.is_empty() != next.device.is_empty() {
        return Err(kornia_image::ImageError::UnsupportedDevice.into());
    }
    if prev.win_size != next.win_size
        || prev.num_levels() != next.num_levels()
        || prev.size() != next.size()
    {
        return Err(PyrLkU8Error::PyramidMismatch {
            prev_size: prev.size(),
            prev_levels: prev.num_levels(),
            prev_win: prev.win_size,
            next_size: next.size(),
            next_levels: next.num_levels(),
            next_win: next.win_size,
        });
    }
    if params.win_size != prev.win_size {
        return Err(PyrLkU8Error::WindowMismatch {
            params: params.win_size,
            pyramid: prev.win_size,
        });
    }
    if prev.levels.iter().any(|l| l.deriv.is_none()) {
        return Err(PyrLkU8Error::MissingDerivatives);
    }
    if params.use_initial_flow {
        let Some(g) = next_pts_in else {
            return Err(PyrLkU8Error::InitialFlowMissing);
        };
        if g.len() != prev_pts.len() {
            return Err(PyrLkU8Error::InitialFlowLengthMismatch {
                expected: prev_pts.len(),
                provided: g.len(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda")]
    mod cuda;
    use super::*;
    use crate::pyramid::pyrdown_u8;
    use std::path::PathBuf;

    fn data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data")
    }

    fn frame(name: &str) -> Image<u8, 1> {
        let img = kornia_io::png::read_image_png_mono8(data_dir().join(name)).unwrap();
        Image::new(img.size(), img.as_slice().to_vec()).unwrap()
    }

    /// A smooth textured frame, shifted left by `dx` pixels: enough gradient
    /// everywhere for the tracker, without decoding the EuRoC PNGs.
    fn textured(width: usize, height: usize, dx: usize) -> Image<u8, 1> {
        let pattern = |x: usize, y: usize| -> u8 {
            let (fx, fy) = (x as f32, y as f32);
            (128.0
                + 60.0 * (fx * 0.21).sin() * (fy * 0.17).cos()
                + 40.0 * (fx * 0.05 + fy * 0.09).sin()) as u8
        };
        let data = (0..width * height)
            .map(|i| pattern(i % width + dx, i / width))
            .collect();
        Image::new(ImageSize { width, height }, data).unwrap()
    }

    /// `tests/data/frontend_opencv.bin`, written by `benches/opencv_frontend_fixtures.py`.
    struct Fixture {
        pts: Vec<[f32; 2]>,
        cv_next: Vec<[f32; 2]>,
        cv_status: Vec<u8>,
        crop: ImageSize,
        cv_pyrdown: Vec<u8>,
    }

    fn fixture() -> Fixture {
        let b = std::fs::read(data_dir().join("frontend_opencv.bin")).unwrap();
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let f32_at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let n = u32_at(0);
        let pts_at = |o: usize| {
            (0..n)
                .map(|i| [f32_at(o + 8 * i), f32_at(o + 8 * i + 4)])
                .collect()
        };
        let (p0, p1, ps) = (4, 4 + 8 * n, 4 + 16 * n);
        let pc = ps + n;
        let crop = ImageSize {
            width: u32_at(pc),
            height: u32_at(pc + 4),
        };
        Fixture {
            pts: pts_at(p0),
            cv_next: pts_at(p1),
            cv_status: b[ps..ps + n].to_vec(),
            crop,
            cv_pyrdown: b[pc + 8..].to_vec(),
        }
    }

    fn track(prev: &Image<u8, 1>, next: &Image<u8, 1>, pts: &[[f32; 2]]) -> PyrLKResult {
        let params = PyrLKParams::default();
        let p = LkPyramidU8::new(prev, params.win_size, params.max_level, true).unwrap();
        let q = LkPyramidU8::new(next, params.win_size, params.max_level, false).unwrap();
        calc_optical_flow_pyr_lk_u8(&p, &q, pts, None, &params).unwrap()
    }

    /// A window corner with a NaN coordinate is not on the level, so a NaN
    /// point is lost instead of being tracked from corner (0, 0).
    #[test]
    fn nan_point_is_lost() {
        assert_eq!(corner([f32::NAN, 5.0], 21, 64, 64), None);
        assert_eq!(corner([5.0, f32::NAN], 21, 64, 64), None);
        let (f1, f2) = (textured(160, 120, 0), textured(160, 120, 3));
        let res = track(&f1, &f2, &[[f32::NAN, 60.0], [80.0, f32::NAN]]);
        assert_eq!(res.status, vec![0, 0], "tracked to {:?}", res.next_pts);
    }

    #[test]
    fn pyrdown_u8_matches_opencv_bytes() {
        let fx = fixture();
        let f1 = frame("mh01_frame1.png");
        let (w, h) = (fx.crop.width, fx.crop.height);
        let crop: Vec<u8> = f1
            .as_slice()
            .chunks_exact(f1.width())
            .take(h)
            .flat_map(|r| r[..w].to_vec())
            .collect();
        let src = Image::<u8, 1>::new(fx.crop, crop).unwrap();
        let half = ImageSize {
            width: w.div_ceil(2),
            height: h.div_ceil(2),
        };
        let mut dst = Image::<u8, 1>::from_size_val(half, 0).unwrap();
        pyrdown_u8(&src, &mut dst).unwrap();
        assert_eq!(dst.as_slice(), &fx.cv_pyrdown[..]);
    }

    /// Tolerances: status agrees on >= 98 % of the points and, where both
    /// track, the end points agree to 0.01 px at the median and 0.1 px at
    /// the worst. The arithmetic is OpenCV's except the tensor sums (exact
    /// integers here, f32 in OpenCV), so small float-order differences remain.
    #[test]
    fn lk_u8_matches_opencv() {
        let fx = fixture();
        let res = track(
            &frame("mh01_frame1.png"),
            &frame("mh01_frame2.png"),
            &fx.pts,
        );
        let n = fx.pts.len();
        let agree = res
            .status
            .iter()
            .zip(&fx.cv_status)
            .filter(|(a, b)| a == b)
            .count();
        assert!(agree * 100 >= n * 98, "status agree {agree}/{n}");
        let mut epe: Vec<f32> = (0..n)
            .filter(|&i| res.status[i] == 1 && fx.cv_status[i] == 1)
            .map(|i| {
                let (a, b) = (res.next_pts[i], fx.cv_next[i]);
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
            })
            .collect();
        epe.sort_by(f32::total_cmp);
        let (median, max) = (epe[epe.len() / 2], epe[epe.len() - 1]);
        assert!(
            median <= 0.01 && max <= 0.1,
            "EPE median {median} max {max}"
        );
    }

    #[test]
    fn lk_u8_drops_points_outside_the_image() {
        let f1 = textured(160, 120, 0);
        let res = track(&f1, &f1, &[[-40.0, 60.0], [80.0, 200.0], [80.0, 60.0]]);
        assert_eq!(res.status, vec![0, 0, 1]);
    }

    #[test]
    fn lk_u8_recovers_a_shift() {
        let pts = [[80.0, 60.0], [50.0, 40.0]];
        let res = track(&textured(160, 120, 0), &textured(160, 120, 3), &pts);
        for ((p, s), p0) in res.next_pts.iter().zip(&res.status).zip(&pts) {
            assert_eq!(*s, 1);
            assert!((p[1] - p0[1]).abs() < 0.05, "{p:?}");
        }
        assert!(
            (res.next_pts[0][0] - 77.0).abs() < 0.05,
            "{:?}",
            res.next_pts
        );
        assert!(
            (res.next_pts[1][0] - 47.0).abs() < 0.05,
            "{:?}",
            res.next_pts
        );
    }

    #[test]
    fn wide_window_keeps_stationary_point() {
        let size = ImageSize {
            width: 600,
            height: 600,
        };
        let pixels = (0..size.width * size.height)
            .map(|i| 255 * (((i % size.width / 2 + i / size.width / 64) % 2) as u8))
            .collect();
        let image = Image::new(size, pixels).unwrap();
        let points = [[300.0, 300.0]];
        for win_size in [511, 521] {
            let params = PyrLKParams {
                win_size,
                max_level: 0,
                ..Default::default()
            };
            let p = LkPyramidU8::new(&image, win_size, 0, true).unwrap();
            let result = calc_optical_flow_pyr_lk_u8(&p, &p, &points, None, &params).unwrap();
            assert_eq!(result.status, [1], "window {win_size}");
            assert_eq!(result.next_pts, points);
            assert_eq!(result.error, [0.0]);
        }
    }

    fn check_mismatch(next: &Plane<u8>, j0: usize, w: [i32; 4], win: &Window) {
        let expected = mismatch_scalar(next, j0, w, win);
        let size = win.shape.win;
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 is baseline. The scalar loop above indexed the same
            // padded rows and columns, including every bilinear neighbour.
            let sse2 = unsafe { mismatch_sse2(next, j0, w, win) };
            if crate::simd::cpu_features().has_avx2 {
                // SAFETY: AVX2 is present and uses the same bounds in row pairs.
                let avx2 = unsafe { dispatch_mismatch_avx2(next, j0, w, win) };
                assert_eq!(avx2, expected, "AVX2 window {size}");
            }
            assert_eq!(sse2, expected, "SSE2 window {size}");
        }
        assert_eq!(mismatch(next, j0, w, win), expected, "window {size}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn wide_mismatch_at_horizontal_edge() {
        // Moving down one pixel across a black-to-white edge gives a whole row
        // with both the maximum intensity difference and the maximum y derivative.
        let size = ImageSize {
            width: 260,
            height: 262,
        };
        let mut pixels = vec![255; size.width * size.height];
        pixels[..2 * size.width].fill(0);
        let image = Image::new(size, pixels).unwrap();
        let pyramid = LkPyramidU8::new(&image, 259, 0, true).unwrap();
        let level = &pyramid.levels[0];
        let deriv = level.deriv.as_ref().unwrap();
        let w = q14_weights(0.0, 0.0);
        for width in [127, 129, 131, 255, 257, 259] {
            let mut win = Window::new(WinShape::new(width));
            win.extract(level, deriv, 0, 1, w);
            check_mismatch(&level.image, level.image.index(0, 2), w, &win);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn wide_sums_at_lane_bounds() {
        // Synthetic derivatives exercise both signs at the bound on every row,
        // independently of which derivative patterns a real frame can produce.
        let level = Level {
            image: Plane::new(521, 521, LANES),
            deriv: None,
        };
        let mut dx = Plane::new(521, 521, LANES);
        let mut dy = Plane::new(521, 521, LANES);
        dx.data.fill(MAX_DERIV as i16);
        dy.data.fill(-MAX_DERIV as i16);
        let deriv = (dx, dy);
        let mut next = Plane::new(521, 521, LANES);
        next.data.fill(255);
        for width in [
            3, 19, 21, 23, 127, 129, 131, 255, 257, 259, 511, 513, 515, 521,
        ] {
            let mut win = Window::new(WinShape::new(width));
            let weights = q14_weights(0.0, 0.0);
            let expected = win.extract_scalar(&level, &deriv, 0, 0, weights);
            assert_eq!(
                win.extract(&level, &deriv, 0, 0, weights),
                expected,
                "window {width}"
            );
            check_mismatch(&next, next.origin(), weights, &win);
        }
    }

    #[test]
    fn simd_mismatch_equals_scalar() {
        let (iw, ih) = (160isize, 120isize);
        let f1 = textured(iw as usize, ih as usize, 0);
        let f2 = textured(iw as usize, ih as usize, 3);
        let shape = WinShape::new(21);
        let p = LkPyramidU8::new(&f1, 21, 0, true).unwrap();
        let q = LkPyramidU8::new(&f2, 21, 0, false).unwrap();
        let (lp, ln) = (&p.levels[0], &q.levels[0]);
        let Some(deriv) = lp.deriv.as_ref() else {
            panic!("derivatives missing");
        };
        let mut win = Window::new(shape);
        for &(x, y, fx, fy) in &[
            (-21isize, -21isize, 0.3f32, 0.7f32),
            (iw / 2, ih / 2, 0.0, 0.0),
            (iw - 1, ih - 1, 0.99, 0.5),
            (iw / 2, -5, 0.5, 0.25),
        ] {
            let w = q14_weights(fx, fy);
            let tensor = win.extract_scalar(lp, deriv, x, y, w);
            let mut simd = Window::new(shape);
            assert_eq!(simd.extract(lp, deriv, x, y, w), tensor);
            assert_eq!((&simd.i, &simd.ix, &simd.iy), (&win.i, &win.ix, &win.iy));
            check_mismatch(&ln.image, ln.image.index(x, y), w, &win);
        }
    }

    /// Checks both padded planes against serial rows across uneven band boundaries.
    #[test]
    fn scharr_deriv_isa_paths_agree() {
        // Exercise the vector tail and an uneven last band with both pool sizes.
        let p = LkPyramidU8::new(&textured(1729, 973, 0), 21, 0, false).unwrap();
        let img = &p.levels[0].image;
        let new = || Plane::<i16>::new(img.width, img.height, img.pad);
        let (mut bx, mut by) = (new(), new());
        let (mut smooth, mut diff) = (vec![0; img.width + 2], vec![0; img.width + 2]);
        let rows = img.pad * img.stride..(img.pad + img.height) * img.stride;
        scharr_deriv_i16_rows(
            img,
            0,
            &mut bx.data[rows.clone()],
            &mut by.data[rows],
            &mut smooth,
            &mut diff,
        );
        for workers in [2, 3] {
            let (mut ax, mut ay) = (new(), new());
            crate::parallel::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| scharr_deriv_i16(img, &mut ax, &mut ay));
            assert_eq!(ax.data, bx.data);
            assert_eq!(ay.data, by.data);
        }
    }

    /// Image bytes and optional (Ix, Iy) of one level.
    type LevelData = (Vec<u8>, Option<(Vec<i16>, Vec<i16>)>);

    fn planes(p: &LkPyramidU8) -> Vec<LevelData> {
        p.levels
            .iter()
            .map(|l| {
                let d = l
                    .deriv
                    .as_ref()
                    .map(|(x, y)| (x.data.clone(), y.data.clone()));
                (l.image.data.clone(), d)
            })
            .collect()
    }

    #[test]
    fn rebuild_after_a_size_change_matches_new() {
        // Both sizes keep all four levels: the coarsest is wider and taller
        // than the window.
        let f1 = textured(256, 192, 0);
        let small = textured(200, 176, 0);
        let fresh = LkPyramidU8::new(&f1, 21, 3, true).unwrap();
        let mut p = LkPyramidU8::new(&f1, 21, 3, true).unwrap();
        p.rebuild(&small, 21, 3, true).unwrap();
        assert_eq!(
            planes(&p),
            planes(&LkPyramidU8::new(&small, 21, 3, true).unwrap())
        );
        p.rebuild(&f1, 21, 3, true).unwrap();
        assert_eq!(planes(&p), planes(&fresh));
    }

    #[test]
    fn wide_padding_reflects_from_the_interior() {
        // Window 71 pads by 73, more than the stack border table holds; the
        // image is still larger than the pad, so one reflection reaches it.
        let p = LkPyramidU8::new(&textured(96, 80, 0), 71, 0, false).unwrap();
        let l = &p.levels[0].image;
        let (w, h, pad) = (l.width as i32, l.height as i32, l.pad as isize);
        assert!(2 * l.pad > BORDER_TABLE_STACK_LEN);
        for y in -pad..h as isize + pad {
            for x in -pad..w as isize + pad {
                let (sx, sy) = (reflect_101(x as i32, w), reflect_101(y as i32, h));
                let want = l.data[l.index(sx as isize, sy as isize)];
                assert_eq!(l.data[l.index(x, y)], want, "({x}, {y})");
            }
        }
    }

    #[test]
    fn lk_u8_rejects_bad_inputs() {
        let f1 = textured(256, 192, 0);
        assert!(LkPyramidU8::new(&f1, usize::MAX, 0, false).is_err());
        assert!(LkPyramidU8::new(&textured(0, 1, 0), 3, 0, false).is_err());
        let params = PyrLKParams::default();
        assert!(matches!(
            LkPyramidU8::new(&f1, 20, 3, true),
            Err(PyrLkU8Error::InvalidWindowSize(20))
        ));
        let p = LkPyramidU8::new(&f1, 21, 3, true).unwrap();
        let q = LkPyramidU8::new(&f1, 21, 3, false).unwrap();
        let q2 = LkPyramidU8::new(&f1, 21, 2, false).unwrap();
        assert!(matches!(
            calc_optical_flow_pyr_lk_u8(&q, &p, &[[1.0, 1.0]], None, &params),
            Err(PyrLkU8Error::MissingDerivatives)
        ));
        assert!(matches!(
            calc_optical_flow_pyr_lk_u8(&p, &q2, &[[1.0, 1.0]], None, &params),
            Err(PyrLkU8Error::PyramidMismatch { .. })
        ));
        let init = PyrLKParams {
            use_initial_flow: true,
            ..PyrLKParams::default()
        };
        assert!(matches!(
            calc_optical_flow_pyr_lk_u8(&p, &q, &[[1.0, 1.0]], None, &init),
            Err(PyrLkU8Error::InitialFlowMissing)
        ));
    }
}
