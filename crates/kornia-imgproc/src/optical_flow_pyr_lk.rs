//! Lucas–Kanade optical flow with pyramids.
//! With `cuda`, [`LkPyramid`] and [`LkPyramidU8`] support device-resident
//! levels, gradients and tracking.
//!
//! The f32 tracker defaults to [`BorderMode::Clamp`]. Select [`BorderMode::Reflect101`]
//! for reflected image samples and zero padding outside the derivative planes.
//! The same prepared pyramids can be used with either mode.
//! Use [`calc_optical_flow_pyr_lk_forward_backward`] to measure round-trip
//! distances with gradients on both pyramids.

use crate::filter::scharr_spatial_gradient_float;
use crate::interpolation::{interpolate_pixel_fast, InterpolationMode};
use crate::parallel::prelude::*;
use crate::pyramid::{build_pyramid, pyrdown_f32};
use kornia_algebra::simd::F32x4;
use kornia_image::{Image, ImageError, ImageSize};
use thiserror::Error;

#[cfg(feature = "cuda")]
mod device;
#[cfg(all(test, feature = "cuda"))]
mod device_tests;
mod fixed_point;
mod forward_backward;
mod window;
pub use fixed_point::{calc_optical_flow_pyr_lk_u8, LkPyramidU8, PyrLkU8Error};
pub use forward_backward::{calc_optical_flow_pyr_lk_forward_backward, PyrLKForwardBackwardResult};
pub use window::{extract_template, track_template, LkFrame, LkTemplate, LkTrack, LkWindowError};

/// Map CUDA failures from either LK implementation to the image error type.
#[cfg(feature = "cuda")]
fn cuda_err(e: impl std::fmt::Display) -> ImageError {
    ImageError::Cuda(e.to_string())
}

/// Termination criteria for LK iterations
#[derive(Debug, Clone)]
/// Terminate after a fixed number of iterations.
pub enum TermCriteria {
    /// Terminate after a fixed number of iterations.
    Count,
    /// Terminate when the error is below a threshold.
    Eps,
    /// Terminate when either the iteration count or error threshold is reached.
    Both,
}

/// Border sampling for f32 Lucas–Kanade tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderMode {
    /// Clamp coordinates to the image border.
    ///
    /// A track whose window leaves the image is lost (status 0), with
    /// `cv::calcOpticalFlowPyrLK`'s rule: the window's floored top-left corner
    /// must stay within `[-win_size, size)` in both axes.
    Clamp,
    /// Mirror coordinates at the image border.
    ///
    /// Tracks are lost past the same limit as [`BorderMode::Clamp`].
    Mirror,
    /// Reject points that fall outside the image border.
    ///
    /// The whole window must stay inside the level. As with the other modes,
    /// a point that leaves a coarser pyramid level skips the rest of that
    /// level and is lost only at level 0.
    Reject,
    /// Reflect image samples without repeating the edge pixel, as in [`Self::Mirror`].
    ///
    /// Unlike [`Self::Mirror`], each derivative tap outside the image is zero
    /// before bilinear interpolation. Scharr stencils centered on the outermost
    /// row or column use reflected image neighbors. The window overlap limit
    /// is the same as for [`Self::Clamp`].
    Reflect101,
}

/// Parameters for LK optical flow
#[derive(Debug, Clone)]
pub struct PyrLKParams {
    /// LK integration window size in pixels.
    ///
    /// Currently, only a window size of exactly `21` is supported.
    pub win_size: usize,
    /// Maximum pyramid level (0 means single-scale tracking).
    ///
    /// Levels no larger than the window in either axis are not tracked on, as
    /// in `cv::buildOpticalFlowPyramid`, so small images may use fewer levels.
    pub max_level: usize,
    /// Maximum Gauss-Newton iterations per pyramid level.
    pub max_iter: usize,
    /// Convergence epsilon for incremental flow update.
    pub epsilon: f32,
    /// Minimum accepted eigenvalue of the 2x2 structure tensor.
    pub min_eigen_threshold: f32,
    /// Whether to use `next_pts_in` as initial flow estimate.
    pub use_initial_flow: bool,
    /// Iteration termination policy.
    pub term_criteria: TermCriteria,
    /// Border handling policy for image sampling.
    pub border_mode: BorderMode,
}

impl Default for PyrLKParams {
    fn default() -> Self {
        Self {
            win_size: 21,
            max_level: 3,
            max_iter: 30,
            epsilon: 0.01,
            min_eigen_threshold: 1e-4,
            use_initial_flow: false,
            term_criteria: TermCriteria::Both,
            border_mode: BorderMode::Clamp,
        }
    }
}

/// Output for each tracked feature from LK tracking.
#[derive(Debug, Clone)]
pub struct PyrLKResult {
    /// Tracked positions of the feature points.
    pub next_pts: Vec<[f32; 2]>,
    /// Status flag (1 if tracked successfully, 0 otherwise).
    pub status: Vec<u8>,
    /// Tracking error for each feature.
    pub error: Vec<f32>,
}

/// Precomputed data for sparse pyramidal LK tracking.
#[derive(Clone)]
pub struct PyrLKPrecomputed {
    /// Gaussian pyramid of previous image.
    pub prev_pyr: Vec<Image<f32, 1>>,
    /// Gaussian pyramid of next image.
    pub next_pyr: Vec<Image<f32, 1>>,
    /// X gradient pyramid for previous image.
    pub grad_x_pyr: Vec<Image<f32, 1>>,
    /// Y gradient pyramid for previous image.
    pub grad_y_pyr: Vec<Image<f32, 1>>,
}

/// Borrowed pyramid levels the tracker reads: both images and the previous
/// image's gradients, one entry per level. Built from a [`PyrLKPrecomputed`]
/// or from two [`LkPyramid`]s.
#[derive(Clone, Copy)]
struct LkLevels<'a> {
    prev: &'a [Image<f32, 1>],
    next: &'a [Image<f32, 1>],
    grad_x: &'a [Image<f32, 1>],
    grad_y: &'a [Image<f32, 1>],
}

impl<'a> From<&'a PyrLKPrecomputed> for LkLevels<'a> {
    fn from(p: &'a PyrLKPrecomputed) -> Self {
        Self {
            prev: &p.prev_pyr,
            next: &p.next_pyr,
            grad_x: &p.grad_x_pyr,
            grad_y: &p.grad_y_pyr,
        }
    }
}

/// Largest supported `max_level` for pyramidal LK. Level `l` halves each
/// dimension `l` times, so beyond ~32 levels every image is 1x1; the cap keeps
/// `max_level + 1` and the pyramid `Vec` capacities from overflowing.
pub const PYR_LK_MAX_LEVEL: usize = 32;

fn check_max_level(max_level: usize) -> Result<(), PyrLKError> {
    if max_level > PYR_LK_MAX_LEVEL {
        return Err(PyrLKError::InvalidMaxLevel {
            max_level,
            max_supported: PYR_LK_MAX_LEVEL,
        });
    }
    Ok(())
}

/// Error type for sparse pyramidal Lucas–Kanade optical flow.
#[derive(Debug, Error)]
pub enum PyrLKError {
    /// The window size is unsupported.
    #[error("invalid LK window size: {0}. Currently, only window size 21 is supported")]
    InvalidWindowSize(usize),
    /// Input image sizes must match.
    #[error(
        "invalid image size: prev is {prev_width}x{prev_height}, next is {next_width}x{next_height}"
    )]
    ImageSizeMismatch {
        /// Previous image width.
        prev_width: usize,
        /// Previous image height.
        prev_height: usize,
        /// Next image width.
        next_width: usize,
        /// Next image height.
        next_height: usize,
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
    #[error("use_initial_flow is true but next_pts_in is None; provide initial points or disable use_initial_flow")]
    InitialFlowMissing,
    /// Image operation failure from lower-level APIs.
    #[error(transparent)]
    Image(#[from] ImageError),
    /// `max_level` exceeds [`PYR_LK_MAX_LEVEL`].
    #[error(
        "invalid LK max_level {max_level}: at most {max_supported} pyramid levels are supported"
    )]
    InvalidMaxLevel {
        /// Requested maximum pyramid level.
        max_level: usize,
        /// Largest supported maximum level.
        max_supported: usize,
    },
    /// Invalid precomputed pyramid layout for LK tracking.
    #[error("invalid precomputed pyramids: expected {expected_levels} levels, got prev={prev_levels}, next={next_levels}, grad_x={grad_x_levels}, grad_y={grad_y_levels}")]
    InvalidPrecomputedLevels {
        /// Expected number of levels.
        expected_levels: usize,
        /// Previous pyramid levels.
        prev_levels: usize,
        /// Next pyramid levels.
        next_levels: usize,
        /// X-gradient pyramid levels.
        grad_x_levels: usize,
        /// Y-gradient pyramid levels.
        grad_y_levels: usize,
    },
    /// Precomputed pyramids have mismatched image dimensions at a specific level.
    #[error("precomputed pyramid size mismatch at level {level}: prev={prev_size:?}, next={next_size:?}, grad_x={grad_x_size:?}, grad_y={grad_y_size:?}")]
    InvalidPrecomputedSizes {
        /// The pyramid level index where the mismatch occurred.
        level: usize,
        /// Size of the previous image at this level.
        prev_size: ImageSize,
        /// Size of the next image at this level.
        next_size: ImageSize,
        /// Size of the X-gradient image at this level.
        grad_x_size: ImageSize,
        /// Size of the Y-gradient image at this level.
        grad_y_size: ImageSize,
    },
}

fn mirror_coord(x: f32, max: f32) -> f32 {
    if max <= 0.0 {
        return 0.0;
    }
    let period = 2.0 * max;
    let mut t = x.rem_euclid(period);
    if t > max {
        t = period - t;
    }
    t
}

/// Bilinearly samples a nonempty image after applying the border mode.
/// For `Reject`, the caller must supply in-bounds coordinates.
#[inline]
fn sample_at(img: &Image<f32, 1>, x: f32, y: f32, mode: BorderMode) -> f32 {
    let max_x = img.cols() as f32 - 1.0;
    let max_y = img.rows() as f32 - 1.0;
    let (xf, yf) = match mode {
        BorderMode::Clamp => (x.clamp(0.0, max_x), y.clamp(0.0, max_y)),
        BorderMode::Mirror | BorderMode::Reflect101 => {
            (mirror_coord(x, max_x), mirror_coord(y, max_y))
        }
        BorderMode::Reject => (x, y),
    };
    interpolate_pixel_fast(img, xf, yf, 0, InterpolationMode::Bilinear)
}

/// Interior fast-path safety check.
///
/// Returns `true` iff a 21x21 window centred at `(cx, cy)` can be sampled
/// with the **fast-path** kernels (`build_three_patches_interior`,
/// `iter_step_interior`, `error_pass_interior`) without any per-pixel
/// bounds branching:
///
/// * Every integer corner `(iu, iv)` of every sampled pixel must satisfy
///   `0 <= iu, iu+1 < cols`, `0 <= iv, iv+1 < rows`.
/// * For `wx in [-10, 10]` we need `cx.trunc() + wx >= 0`
///   and `cx.trunc() + wx + 1 < cols`, i.e. `cx >= 10.0` and
///   `cx < (cols - 11) as f32`. (Note the strict `< cols - 11.0` is
///   tight: at `cx == cols - 11.0` exactly, `cx.trunc() + 10 + 1 == cols`,
///   which would index one past the last column.)
///
/// Callers fall back to the slow `sample_at`/BorderMode path when this
/// returns `false`.
#[inline(always)]
fn is_interior_for_lk(cx: f32, cy: f32, cols: usize, rows: usize) -> bool {
    window_inside(cx, cy, cols, rows, LK_HALF_WIN)
}

/// Checks that the window of radius `margin` fits with the extra row and
/// column needed for bilinear interpolation.
#[inline]
fn window_inside(cx: f32, cy: f32, cols: usize, rows: usize, margin: f32) -> bool {
    cx >= margin
        && cy >= margin
        && cx < cols as f32 - (margin + 1.0)
        && cy < rows as f32 - (margin + 1.0)
}

/// Side of the 21x21 LK window, in pixels.
const LK_WIN_SIZE: usize = 21;
/// Half the side of the 21x21 LK window, in pixels.
const LK_HALF_WIN: f32 = 10.0;

/// Whether a 21x21 window centred at `(cx, cy)` still overlaps the level,
/// with `cv::calcOpticalFlowPyrLK`'s rule (shared with the u8 tracker): the
/// floored top-left corner must lie in `[-21, cols)` and `[-21, rows)`. Past
/// that, the point is lost.
#[inline(always)]
fn window_overlaps_level(cx: f32, cy: f32, cols: usize, rows: usize) -> bool {
    fixed_point::corner(
        [cx - LK_HALF_WIN, cy - LK_HALF_WIN],
        LK_WIN_SIZE,
        cols,
        rows,
    )
    .is_some()
}

/// Highest pyramid level LK tracks on, as `cv::buildOpticalFlowPyramid`
/// picks it (shared with the u8 tracker): a level above 0 is used only while
/// it is larger than the 21x21 window in both axes. On a smaller level most
/// of the window is border padding and the iteration drifts off the image.
fn max_trackable_level(levels: LkLevels<'_>, max_level: usize) -> usize {
    levels.prev.first().map_or(0, |level0| {
        let (_, count) = fixed_point::level_sizes(level0.size(), LK_WIN_SIZE, max_level);
        (count - 1).min(levels.prev.len() - 1)
    })
}
/// Fused fast-path patch build for the three images sampled at the LK
/// patch centre: `prev`, `ix`, `iy`. The four bilinear weights are
/// computed **once** per patch (constant across all 441 pixels) and
/// applied via direct slice indexing — no per-pixel `fract()`, no
/// `get_unchecked` method dispatch, no `iu+1 < cols` branching.
///
/// Returns the 2x2 structure-tensor entries `(a, b, c) = (sum ix*ix,
/// sum ix*iy, sum iy*iy)` over the patch, which the caller uses to test
/// trackability (`lambda_min`) and to invert the system in the iter loop.
///
/// # Safety contract
///
/// Caller MUST have established [`is_interior_for_lk`] for `(cx, cy)`
/// against the dimensions of `prev`/`ix`/`iy` (all three images share
/// the same size — checked at the API boundary in
/// `calc_optical_flow_pyr_lk_with_precomputed`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn build_three_patches_interior(
    prev: &Image<f32, 1>,
    ix: &Image<f32, 1>,
    iy: &Image<f32, 1>,
    cx: f32,
    cy: f32,
    prev_out: &mut [f32; 441],
    ix_out: &mut [f32; 441],
    iy_out: &mut [f32; 441],
) -> (f32, f32, f32) {
    let cols = prev.cols();
    let prev_data = prev.as_slice();
    let ix_data = ix.as_slice();
    let iy_data = iy.as_slice();
    let (iu_base, iv_base, w) = weights_for(cx, cy);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        return build_three_patches_interior_neon(
            prev_data, ix_data, iy_data, cols, iu_base, iv_base, w, prev_out, ix_out, iy_out,
        );
    }

    #[cfg(target_arch = "x86_64")]
    {
        let cpu = crate::simd::cpu_features();
        if cpu.has_avx2 && cpu.has_fma {
            unsafe {
                return build_three_patches_interior_avx2(
                    prev_data, ix_data, iy_data, cols, iu_base, iv_base, w, prev_out, ix_out,
                    iy_out,
                );
            }
        }
    }

    #[allow(unreachable_code)]
    build_three_patches_interior_scalar(
        prev_data, ix_data, iy_data, cols, iu_base, iv_base, w, prev_out, ix_out, iy_out,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_three_patches_interior_scalar(
    prev_data: &[f32],
    ix_data: &[f32],
    iy_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_out: &mut [f32; 441],
    ix_out: &mut [f32; 441],
    iy_out: &mut [f32; 441],
) -> (f32, f32, f32) {
    let mut a = 0.0_f32;
    let mut b = 0.0_f32;
    let mut c = 0.0_f32;
    let mut idx = 0usize;
    for wy in -10i32..=10 {
        let iv = (iv_base + wy) as usize;
        let row_top = iv * cols;
        let row_bot = row_top + cols;
        let iu_start = (iu_base - 10) as usize;
        for k in 0..21usize {
            let iu = iu_start + k;
            let p00 = prev_data[row_top + iu];
            let p01 = prev_data[row_top + iu + 1];
            let p10 = prev_data[row_bot + iu];
            let p11 = prev_data[row_bot + iu + 1];
            let pv = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            prev_out[idx] = pv;

            let x00 = ix_data[row_top + iu];
            let x01 = ix_data[row_top + iu + 1];
            let x10 = ix_data[row_bot + iu];
            let x11 = ix_data[row_bot + iu + 1];
            let xv = x00 * w.w00 + x01 * w.w01 + x10 * w.w10 + x11 * w.w11;
            ix_out[idx] = xv;

            let y00 = iy_data[row_top + iu];
            let y01 = iy_data[row_top + iu + 1];
            let y10 = iy_data[row_bot + iu];
            let y11 = iy_data[row_bot + iu + 1];
            let yv = y00 * w.w00 + y01 * w.w01 + y10 * w.w10 + y11 * w.w11;
            iy_out[idx] = yv;

            a += xv * xv;
            b += xv * yv;
            c += yv * yv;
            idx += 1;
        }
    }
    (a, b, c)
}

/// AVX2+FMA fused patch builder. Each row processed as 2×8 + 5 tail.
/// Three images (prev, ix, iy) share the same broadcast weights — the
/// dominant memory-bandwidth pattern, so the wins are smaller than the
/// iter-step but still measurable since we run it 4× per feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn build_three_patches_interior_avx2(
    prev_data: &[f32],
    ix_data: &[f32],
    iy_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_out: &mut [f32; 441],
    ix_out: &mut [f32; 441],
    iy_out: &mut [f32; 441],
) -> (f32, f32, f32) {
    use std::arch::x86_64::*;
    let w00v = _mm256_set1_ps(w.w00);
    let w01v = _mm256_set1_ps(w.w01);
    let w10v = _mm256_set1_ps(w.w10);
    let w11v = _mm256_set1_ps(w.w11);
    let mut a_acc = _mm256_setzero_ps();
    let mut b_acc = _mm256_setzero_ps();
    let mut c_acc = _mm256_setzero_ps();
    let mut a_scalar = 0.0_f32;
    let mut b_scalar = 0.0_f32;
    let mut c_scalar = 0.0_f32;

    let prev_ptr = prev_data.as_ptr();
    let ix_ptr = ix_data.as_ptr();
    let iy_ptr = iy_data.as_ptr();
    let prev_out_ptr = prev_out.as_mut_ptr();
    let ix_out_ptr = ix_out.as_mut_ptr();
    let iy_out_ptr = iy_out.as_mut_ptr();
    let mut idx = 0usize;

    // Helper: bilinear 4-load + FMA chain.
    #[inline(always)]
    unsafe fn bilin8(
        data: *const f32,
        base_top: usize,
        base_bot: usize,
        w00v: __m256,
        w01v: __m256,
        w10v: __m256,
        w11v: __m256,
    ) -> __m256 {
        let p00 = _mm256_loadu_ps(data.add(base_top));
        let p01 = _mm256_loadu_ps(data.add(base_top + 1));
        let p10 = _mm256_loadu_ps(data.add(base_bot));
        let p11 = _mm256_loadu_ps(data.add(base_bot + 1));
        let mut v = _mm256_mul_ps(p00, w00v);
        v = _mm256_fmadd_ps(p01, w01v, v);
        v = _mm256_fmadd_ps(p10, w10v, v);
        v = _mm256_fmadd_ps(p11, w11v, v);
        v
    }

    for wy in -10i32..=10 {
        let iv = (iv_base + wy) as usize;
        let row_top = iv * cols;
        let row_bot = row_top + cols;
        let iu_start = (iu_base - 10) as usize;

        for batch in 0..2usize {
            let off = batch * 8;
            let base_top = row_top + iu_start + off;
            let base_bot = row_bot + iu_start + off;

            let pv = bilin8(prev_ptr, base_top, base_bot, w00v, w01v, w10v, w11v);
            let xv = bilin8(ix_ptr, base_top, base_bot, w00v, w01v, w10v, w11v);
            let yv = bilin8(iy_ptr, base_top, base_bot, w00v, w01v, w10v, w11v);

            _mm256_storeu_ps(prev_out_ptr.add(idx + off), pv);
            _mm256_storeu_ps(ix_out_ptr.add(idx + off), xv);
            _mm256_storeu_ps(iy_out_ptr.add(idx + off), yv);

            // a += xv*xv, b += xv*yv, c += yv*yv.
            a_acc = _mm256_fmadd_ps(xv, xv, a_acc);
            b_acc = _mm256_fmadd_ps(xv, yv, b_acc);
            c_acc = _mm256_fmadd_ps(yv, yv, c_acc);
        }

        for k in 16..21usize {
            let iu = iu_start + k;
            let p00 = prev_data[row_top + iu];
            let p01 = prev_data[row_top + iu + 1];
            let p10 = prev_data[row_bot + iu];
            let p11 = prev_data[row_bot + iu + 1];
            let pv = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            prev_out[idx + k] = pv;

            let x00 = ix_data[row_top + iu];
            let x01 = ix_data[row_top + iu + 1];
            let x10 = ix_data[row_bot + iu];
            let x11 = ix_data[row_bot + iu + 1];
            let xv = x00 * w.w00 + x01 * w.w01 + x10 * w.w10 + x11 * w.w11;
            ix_out[idx + k] = xv;

            let y00 = iy_data[row_top + iu];
            let y01 = iy_data[row_top + iu + 1];
            let y10 = iy_data[row_bot + iu];
            let y11 = iy_data[row_bot + iu + 1];
            let yv = y00 * w.w00 + y01 * w.w01 + y10 * w.w10 + y11 * w.w11;
            iy_out[idx + k] = yv;

            a_scalar += xv * xv;
            b_scalar += xv * yv;
            c_scalar += yv * yv;
        }

        idx += 21;
    }

    (
        crate::simd::hsum_avx_ps(a_acc) + a_scalar,
        crate::simd::hsum_avx_ps(b_acc) + b_scalar,
        crate::simd::hsum_avx_ps(c_acc) + c_scalar,
    )
}

/// NEON fused patch builder. 5×4 + 1 tail per row.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn build_three_patches_interior_neon(
    prev_data: &[f32],
    ix_data: &[f32],
    iy_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_out: &mut [f32; 441],
    ix_out: &mut [f32; 441],
    iy_out: &mut [f32; 441],
) -> (f32, f32, f32) {
    unsafe {
        use std::arch::aarch64::*;
        let w00v = vdupq_n_f32(w.w00);
        let w01v = vdupq_n_f32(w.w01);
        let w10v = vdupq_n_f32(w.w10);
        let w11v = vdupq_n_f32(w.w11);
        let mut a_acc = vdupq_n_f32(0.0);
        let mut b_acc = vdupq_n_f32(0.0);
        let mut c_acc = vdupq_n_f32(0.0);
        let mut a_scalar = 0.0_f32;
        let mut b_scalar = 0.0_f32;
        let mut c_scalar = 0.0_f32;

        #[inline(always)]
        unsafe fn bilin4(
            data: *const f32,
            base_top: usize,
            base_bot: usize,
            w00v: float32x4_t,
            w01v: float32x4_t,
            w10v: float32x4_t,
            w11v: float32x4_t,
        ) -> float32x4_t {
            unsafe {
                let p00 = vld1q_f32(data.add(base_top));
                let p01 = vld1q_f32(data.add(base_top + 1));
                let p10 = vld1q_f32(data.add(base_bot));
                let p11 = vld1q_f32(data.add(base_bot + 1));
                let mut v = vmulq_f32(p00, w00v);
                v = vfmaq_f32(v, p01, w01v);
                v = vfmaq_f32(v, p10, w10v);
                v = vfmaq_f32(v, p11, w11v);
                v
            }
        }

        let prev_ptr = prev_data.as_ptr();
        let ix_ptr = ix_data.as_ptr();
        let iy_ptr = iy_data.as_ptr();
        let prev_out_ptr = prev_out.as_mut_ptr();
        let ix_out_ptr = ix_out.as_mut_ptr();
        let iy_out_ptr = iy_out.as_mut_ptr();
        let mut idx = 0usize;

        for wy in -10i32..=10 {
            let iv = (iv_base + wy) as usize;
            let row_top = iv * cols;
            let row_bot = row_top + cols;
            let iu_start = (iu_base - 10) as usize;

            for batch in 0..5usize {
                let off = batch * 4;
                let base_top = row_top + iu_start + off;
                let base_bot = row_bot + iu_start + off;

                let pv = bilin4(prev_ptr, base_top, base_bot, w00v, w01v, w10v, w11v);
                let xv = bilin4(ix_ptr, base_top, base_bot, w00v, w01v, w10v, w11v);
                let yv = bilin4(iy_ptr, base_top, base_bot, w00v, w01v, w10v, w11v);

                vst1q_f32(prev_out_ptr.add(idx + off), pv);
                vst1q_f32(ix_out_ptr.add(idx + off), xv);
                vst1q_f32(iy_out_ptr.add(idx + off), yv);

                a_acc = vfmaq_f32(a_acc, xv, xv);
                b_acc = vfmaq_f32(b_acc, xv, yv);
                c_acc = vfmaq_f32(c_acc, yv, yv);
            }

            let iu = iu_start + 20;
            let p00 = prev_data[row_top + iu];
            let p01 = prev_data[row_top + iu + 1];
            let p10 = prev_data[row_bot + iu];
            let p11 = prev_data[row_bot + iu + 1];
            let pv = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            prev_out[idx + 20] = pv;

            let x00 = ix_data[row_top + iu];
            let x01 = ix_data[row_top + iu + 1];
            let x10 = ix_data[row_bot + iu];
            let x11 = ix_data[row_bot + iu + 1];
            let xv = x00 * w.w00 + x01 * w.w01 + x10 * w.w10 + x11 * w.w11;
            ix_out[idx + 20] = xv;

            let y00 = iy_data[row_top + iu];
            let y01 = iy_data[row_top + iu + 1];
            let y10 = iy_data[row_bot + iu];
            let y11 = iy_data[row_bot + iu + 1];
            let yv = y00 * w.w00 + y01 * w.w01 + y10 * w.w10 + y11 * w.w11;
            iy_out[idx + 20] = yv;

            a_scalar += xv * xv;
            b_scalar += xv * yv;
            c_scalar += yv * yv;

            idx += 21;
        }

        (
            vaddvq_f32(a_acc) + a_scalar,
            vaddvq_f32(b_acc) + b_scalar,
            vaddvq_f32(c_acc) + c_scalar,
        )
    }
}

/// Fast-path single Gauss-Newton iteration step: samples `next` at
/// `(cx, cy)`, computes the temporal difference vs the cached `prev`
/// patch, and accumulates `(d, e) = (-sum ix*it, -sum iy*it)`.
///
/// # Safety contract
///
/// Caller MUST have established [`is_interior_for_lk`] for `(cx, cy)`
/// against `next`'s dimensions.
/// The four bilinear weights, packed for the SIMD kernels.
#[derive(Clone, Copy)]
struct BilinearWeights {
    w00: f32,
    w01: f32,
    w10: f32,
    w11: f32,
}

/// Splits a nonnegative window center into its integer base and the
/// bilinear weights shared by all pixels in the window.
#[inline(always)]
fn weights_for(cx: f32, cy: f32) -> (i32, i32, BilinearWeights) {
    let iu_base = cx.trunc() as i32;
    let iv_base = cy.trunc() as i32;
    let fu = cx - iu_base as f32;
    let fv = cy - iv_base as f32;
    (iu_base, iv_base, bilinear_weights(fu, fv))
}

/// Computes the four corner weights from horizontal and vertical fractions.
#[inline]
fn bilinear_weights(fu: f32, fv: f32) -> BilinearWeights {
    let fuu = 1.0 - fu;
    let fvv = 1.0 - fv;
    BilinearWeights {
        w00: fuu * fvv,
        w01: fu * fvv,
        w10: fuu * fv,
        w11: fu * fv,
    }
}

#[inline(always)]
fn iter_step_interior(
    next: &Image<f32, 1>,
    cx: f32,
    cy: f32,
    prev_patch: &[f32; 441],
    ix_patch: &[f32; 441],
    iy_patch: &[f32; 441],
) -> (f32, f32) {
    let cols = next.cols();
    let next_data = next.as_slice();
    let (iu_base, iv_base, w) = weights_for(cx, cy);

    // Cross-arch SIMD dispatcher mirroring the kornia-imgproc/3d kernel
    // convention: aarch64 → NEON unconditionally (NEON is baseline for
    // supported aarch64 targets), x86_64 → AVX2+FMA when probed at runtime,
    // otherwise the portable scalar reference. All three paths produce the
    // same `(d, e)` modulo FMA-reordering noise.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return iter_step_interior_neon(
            next_data, cols, iu_base, iv_base, w, prev_patch, ix_patch, iy_patch,
        );
    }

    #[cfg(target_arch = "x86_64")]
    {
        let cpu = crate::simd::cpu_features();
        if cpu.has_avx2 && cpu.has_fma {
            unsafe {
                return iter_step_interior_avx2(
                    next_data, cols, iu_base, iv_base, w, prev_patch, ix_patch, iy_patch,
                );
            }
        }
    }

    #[allow(unreachable_code)]
    iter_step_interior_scalar(
        next_data, cols, iu_base, iv_base, w, prev_patch, ix_patch, iy_patch,
    )
}

/// Portable scalar reference for [`iter_step_interior`] — single source
/// of numeric truth. SIMD paths must match this to FMA-reordering tolerance.
#[inline]
#[allow(clippy::too_many_arguments)]
fn iter_step_interior_scalar(
    next_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_patch: &[f32; 441],
    ix_patch: &[f32; 441],
    iy_patch: &[f32; 441],
) -> (f32, f32) {
    let mut d = 0.0_f32;
    let mut e = 0.0_f32;
    let mut idx = 0usize;
    for wy in -10i32..=10 {
        let iv = (iv_base + wy) as usize;
        let row_top = iv * cols;
        let row_bot = row_top + cols;
        let iu_start = (iu_base - 10) as usize;
        for k in 0..21usize {
            let iu = iu_start + k;
            let p00 = next_data[row_top + iu];
            let p01 = next_data[row_top + iu + 1];
            let p10 = next_data[row_bot + iu];
            let p11 = next_data[row_bot + iu + 1];
            let i1 = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            let it = i1 - prev_patch[idx];
            d -= ix_patch[idx] * it;
            e -= iy_patch[idx] * it;
            idx += 1;
        }
    }
    (d, e)
}

/// AVX2+FMA iter-step kernel. Each row of 21 pixels is processed as two
/// 8-wide YMM batches (pixels 0..16) followed by a 5-pixel scalar tail.
/// Weights are broadcast once and stay in registers across the whole
/// 441-pixel patch.
///
/// # Safety
/// - Caller has runtime-checked `cpu_features().has_avx2 && has_fma`.
/// - Caller has established [`is_interior_for_lk`] so every load below is
///   in bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn iter_step_interior_avx2(
    next_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_patch: &[f32; 441],
    ix_patch: &[f32; 441],
    iy_patch: &[f32; 441],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let w00v = _mm256_set1_ps(w.w00);
    let w01v = _mm256_set1_ps(w.w01);
    let w10v = _mm256_set1_ps(w.w10);
    let w11v = _mm256_set1_ps(w.w11);
    let mut d_acc = _mm256_setzero_ps();
    let mut e_acc = _mm256_setzero_ps();
    let mut d_scalar = 0.0_f32;
    let mut e_scalar = 0.0_f32;

    let next_ptr = next_data.as_ptr();
    let prev_ptr = prev_patch.as_ptr();
    let ix_ptr = ix_patch.as_ptr();
    let iy_ptr = iy_patch.as_ptr();
    let mut idx = 0usize;

    for wy in -10i32..=10 {
        let iv = (iv_base + wy) as usize;
        let row_top = iv * cols;
        let row_bot = row_top + cols;
        let iu_start = (iu_base - 10) as usize;

        // Two 8-wide batches: pixels [0..8] and [8..16].
        for batch in 0..2usize {
            let off = batch * 8;
            let base_top = row_top + iu_start + off;
            let base_bot = row_bot + iu_start + off;

            let p00 = _mm256_loadu_ps(next_ptr.add(base_top));
            let p01 = _mm256_loadu_ps(next_ptr.add(base_top + 1));
            let p10 = _mm256_loadu_ps(next_ptr.add(base_bot));
            let p11 = _mm256_loadu_ps(next_ptr.add(base_bot + 1));

            // i1 = p00*w00 + p01*w01 + p10*w10 + p11*w11, chained as FMAs.
            let mut i1 = _mm256_mul_ps(p00, w00v);
            i1 = _mm256_fmadd_ps(p01, w01v, i1);
            i1 = _mm256_fmadd_ps(p10, w10v, i1);
            i1 = _mm256_fmadd_ps(p11, w11v, i1);

            let prev_v = _mm256_loadu_ps(prev_ptr.add(idx + off));
            let it = _mm256_sub_ps(i1, prev_v);

            let ix_v = _mm256_loadu_ps(ix_ptr.add(idx + off));
            let iy_v = _mm256_loadu_ps(iy_ptr.add(idx + off));

            // d -= ix*it  ==  d_acc = -ix*it + d_acc  (fnmadd).
            d_acc = _mm256_fnmadd_ps(ix_v, it, d_acc);
            e_acc = _mm256_fnmadd_ps(iy_v, it, e_acc);
        }

        // 5-pixel scalar tail (k = 16..21).
        for k in 16..21usize {
            let iu = iu_start + k;
            let p00 = next_data[row_top + iu];
            let p01 = next_data[row_top + iu + 1];
            let p10 = next_data[row_bot + iu];
            let p11 = next_data[row_bot + iu + 1];
            let i1 = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            let it = i1 - prev_patch[idx + k];
            d_scalar -= ix_patch[idx + k] * it;
            e_scalar -= iy_patch[idx + k] * it;
        }

        idx += 21;
    }

    (
        crate::simd::hsum_avx_ps(d_acc) + d_scalar,
        crate::simd::hsum_avx_ps(e_acc) + e_scalar,
    )
}

/// NEON iter-step kernel. Each row of 21 pixels processed as five 4-wide
/// `vld1q_f32` batches (pixels 0..20) + 1-pixel scalar tail.
///
/// # Safety
/// - aarch64 architectural; `target_feature(neon)` for the intrinsics.
/// - Caller has established [`is_interior_for_lk`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn iter_step_interior_neon(
    next_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_patch: &[f32; 441],
    ix_patch: &[f32; 441],
    iy_patch: &[f32; 441],
) -> (f32, f32) {
    unsafe {
        use std::arch::aarch64::*;
        let w00v = vdupq_n_f32(w.w00);
        let w01v = vdupq_n_f32(w.w01);
        let w10v = vdupq_n_f32(w.w10);
        let w11v = vdupq_n_f32(w.w11);
        let mut d_acc = vdupq_n_f32(0.0);
        let mut e_acc = vdupq_n_f32(0.0);
        let mut d_scalar = 0.0_f32;
        let mut e_scalar = 0.0_f32;

        let next_ptr = next_data.as_ptr();
        let prev_ptr = prev_patch.as_ptr();
        let ix_ptr = ix_patch.as_ptr();
        let iy_ptr = iy_patch.as_ptr();
        let mut idx = 0usize;

        for wy in -10i32..=10 {
            let iv = (iv_base + wy) as usize;
            let row_top = iv * cols;
            let row_bot = row_top + cols;
            let iu_start = (iu_base - 10) as usize;

            // Five 4-wide batches: pixels [0..4], [4..8], [8..12], [12..16], [16..20].
            for batch in 0..5usize {
                let off = batch * 4;
                let base_top = row_top + iu_start + off;
                let base_bot = row_bot + iu_start + off;

                let p00 = vld1q_f32(next_ptr.add(base_top));
                let p01 = vld1q_f32(next_ptr.add(base_top + 1));
                let p10 = vld1q_f32(next_ptr.add(base_bot));
                let p11 = vld1q_f32(next_ptr.add(base_bot + 1));

                let mut i1 = vmulq_f32(p00, w00v);
                i1 = vfmaq_f32(i1, p01, w01v);
                i1 = vfmaq_f32(i1, p10, w10v);
                i1 = vfmaq_f32(i1, p11, w11v);

                let prev_v = vld1q_f32(prev_ptr.add(idx + off));
                let it = vsubq_f32(i1, prev_v);

                let ix_v = vld1q_f32(ix_ptr.add(idx + off));
                let iy_v = vld1q_f32(iy_ptr.add(idx + off));

                // d -= ix*it  ==  fma-subtract: d_acc = d_acc - ix*it.
                d_acc = vfmsq_f32(d_acc, ix_v, it);
                e_acc = vfmsq_f32(e_acc, iy_v, it);
            }

            // 1-pixel scalar tail (k = 20).
            let iu = iu_start + 20;
            let p00 = next_data[row_top + iu];
            let p01 = next_data[row_top + iu + 1];
            let p10 = next_data[row_bot + iu];
            let p11 = next_data[row_bot + iu + 1];
            let i1 = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            let it = i1 - prev_patch[idx + 20];
            d_scalar -= ix_patch[idx + 20] * it;
            e_scalar -= iy_patch[idx + 20] * it;

            idx += 21;
        }

        (vaddvq_f32(d_acc) + d_scalar, vaddvq_f32(e_acc) + e_scalar)
    }
}

/// Fast-path final error pass: samples `next` and accumulates
/// `sum |i1 - prev_patch|` for the tracking-error output.
///
/// # Safety contract
///
/// Caller MUST have established [`is_interior_for_lk`] for `(cx, cy)`.
#[inline(always)]
fn error_pass_interior(next: &Image<f32, 1>, cx: f32, cy: f32, prev_patch: &[f32; 441]) -> f32 {
    let cols = next.cols();
    let next_data = next.as_slice();
    let (iu_base, iv_base, w) = weights_for(cx, cy);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        return error_pass_interior_neon(next_data, cols, iu_base, iv_base, w, prev_patch);
    }

    #[cfg(target_arch = "x86_64")]
    {
        let cpu = crate::simd::cpu_features();
        if cpu.has_avx2 && cpu.has_fma {
            unsafe {
                return error_pass_interior_avx2(next_data, cols, iu_base, iv_base, w, prev_patch);
            }
        }
    }

    #[allow(unreachable_code)]
    error_pass_interior_scalar(next_data, cols, iu_base, iv_base, w, prev_patch)
}

#[inline]
fn error_pass_interior_scalar(
    next_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_patch: &[f32; 441],
) -> f32 {
    let mut err = 0.0_f32;
    let mut idx = 0usize;
    for wy in -10i32..=10 {
        let iv = (iv_base + wy) as usize;
        let row_top = iv * cols;
        let row_bot = row_top + cols;
        let iu_start = (iu_base - 10) as usize;
        for k in 0..21usize {
            let iu = iu_start + k;
            let p00 = next_data[row_top + iu];
            let p01 = next_data[row_top + iu + 1];
            let p10 = next_data[row_bot + iu];
            let p11 = next_data[row_bot + iu + 1];
            let i1 = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            err += (i1 - prev_patch[idx]).abs();
            idx += 1;
        }
    }
    err
}

/// AVX2+FMA error-pass kernel. Same 2×8 + 5-tail row layout as the
/// iter-step kernel. `|i1 - prev|` is implemented as an AND with the
/// sign-bit-cleared mask (faster than vmaxps with negation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn error_pass_interior_avx2(
    next_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_patch: &[f32; 441],
) -> f32 {
    use std::arch::x86_64::*;
    let w00v = _mm256_set1_ps(w.w00);
    let w01v = _mm256_set1_ps(w.w01);
    let w10v = _mm256_set1_ps(w.w10);
    let w11v = _mm256_set1_ps(w.w11);
    // 0x7FFF_FFFF mask: clears the sign bit → absolute value.
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
    let mut err_acc = _mm256_setzero_ps();
    let mut err_scalar = 0.0_f32;

    let next_ptr = next_data.as_ptr();
    let prev_ptr = prev_patch.as_ptr();
    let mut idx = 0usize;

    for wy in -10i32..=10 {
        let iv = (iv_base + wy) as usize;
        let row_top = iv * cols;
        let row_bot = row_top + cols;
        let iu_start = (iu_base - 10) as usize;

        for batch in 0..2usize {
            let off = batch * 8;
            let base_top = row_top + iu_start + off;
            let base_bot = row_bot + iu_start + off;

            let p00 = _mm256_loadu_ps(next_ptr.add(base_top));
            let p01 = _mm256_loadu_ps(next_ptr.add(base_top + 1));
            let p10 = _mm256_loadu_ps(next_ptr.add(base_bot));
            let p11 = _mm256_loadu_ps(next_ptr.add(base_bot + 1));

            let mut i1 = _mm256_mul_ps(p00, w00v);
            i1 = _mm256_fmadd_ps(p01, w01v, i1);
            i1 = _mm256_fmadd_ps(p10, w10v, i1);
            i1 = _mm256_fmadd_ps(p11, w11v, i1);

            let prev_v = _mm256_loadu_ps(prev_ptr.add(idx + off));
            let diff = _mm256_sub_ps(i1, prev_v);
            let abs_diff = _mm256_and_ps(diff, abs_mask);
            err_acc = _mm256_add_ps(err_acc, abs_diff);
        }

        for k in 16..21usize {
            let iu = iu_start + k;
            let p00 = next_data[row_top + iu];
            let p01 = next_data[row_top + iu + 1];
            let p10 = next_data[row_bot + iu];
            let p11 = next_data[row_bot + iu + 1];
            let i1 = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            err_scalar += (i1 - prev_patch[idx + k]).abs();
        }

        idx += 21;
    }

    crate::simd::hsum_avx_ps(err_acc) + err_scalar
}

/// NEON error-pass kernel. `|i1 - prev|` via `vabsq_f32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn error_pass_interior_neon(
    next_data: &[f32],
    cols: usize,
    iu_base: i32,
    iv_base: i32,
    w: BilinearWeights,
    prev_patch: &[f32; 441],
) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let w00v = vdupq_n_f32(w.w00);
        let w01v = vdupq_n_f32(w.w01);
        let w10v = vdupq_n_f32(w.w10);
        let w11v = vdupq_n_f32(w.w11);
        let mut err_acc = vdupq_n_f32(0.0);
        let mut err_scalar = 0.0_f32;

        let next_ptr = next_data.as_ptr();
        let prev_ptr = prev_patch.as_ptr();
        let mut idx = 0usize;

        for wy in -10i32..=10 {
            let iv = (iv_base + wy) as usize;
            let row_top = iv * cols;
            let row_bot = row_top + cols;
            let iu_start = (iu_base - 10) as usize;

            for batch in 0..5usize {
                let off = batch * 4;
                let base_top = row_top + iu_start + off;
                let base_bot = row_bot + iu_start + off;

                let p00 = vld1q_f32(next_ptr.add(base_top));
                let p01 = vld1q_f32(next_ptr.add(base_top + 1));
                let p10 = vld1q_f32(next_ptr.add(base_bot));
                let p11 = vld1q_f32(next_ptr.add(base_bot + 1));

                let mut i1 = vmulq_f32(p00, w00v);
                i1 = vfmaq_f32(i1, p01, w01v);
                i1 = vfmaq_f32(i1, p10, w10v);
                i1 = vfmaq_f32(i1, p11, w11v);

                let prev_v = vld1q_f32(prev_ptr.add(idx + off));
                let diff = vsubq_f32(i1, prev_v);
                err_acc = vaddq_f32(err_acc, vabsq_f32(diff));
            }

            let iu = iu_start + 20;
            let p00 = next_data[row_top + iu];
            let p01 = next_data[row_top + iu + 1];
            let p10 = next_data[row_bot + iu];
            let p11 = next_data[row_bot + iu + 1];
            let i1 = p00 * w.w00 + p01 * w.w01 + p10 * w.w10 + p11 * w.w11;
            err_scalar += (i1 - prev_patch[idx + 20]).abs();

            idx += 21;
        }

        vaddvq_f32(err_acc) + err_scalar
    }
}

/// One axis of a 21-tap window in `BorderMode::Clamp`: the clamped
/// integer coordinate, its fraction, and whether the next pixel exists,
/// exactly as `sample_at` -> `bilinear_interpolation` derive them.
#[derive(Clone, Copy)]
struct ClampTap {
    idx: usize,
    frac: f32,
    has_next: bool,
}

fn clamp_taps(center: f32, len: usize) -> [ClampTap; 24] {
    let max = len as f32 - 1.0;
    let tap = |offset: i32| {
        let f = (center + offset as f32).clamp(0.0, max);
        let idx = (f.trunc() as usize).min(len - 1);
        ClampTap {
            idx,
            frac: f.fract(),
            has_next: idx + 1 < len,
        }
    };
    // Lanes 21..24 pad the last vector and are discarded.
    std::array::from_fn(|k| tap(k.min(20) as i32 - 10))
}

/// Samples the 21x21 window centred at `(cx, cy)` in `BorderMode::Clamp`
/// into `out` (row-major), bit-identical to `sample_at` per pixel.
///
/// The clamp/trunc/fract work depends on one axis only, so it is tabulated
/// once per window; the bilinear sum keeps `bilinear_interpolation`'s term
/// order, evaluated 4 lanes at a time on [`F32x4`]. Separate `*` and `+`,
/// never `mul_add`: a fused add would round differently from `sample_at` on
/// aarch64 and on x86 builds with the `fma` target feature.
fn sample_window_clamp(img: &Image<f32, 1>, cx: f32, cy: f32, out: &mut [f32; 441]) {
    let cols = img.cols();
    let data = img.as_slice();
    let xs = clamp_taps(cx, cols);
    let ys = clamp_taps(cy, img.rows());
    let one = F32x4::ONE;
    for (wy, row) in ys.iter().take(21).enumerate() {
        let base = row.idx * cols;
        let fv = F32x4::splat(row.frac);
        let fvv = one - fv;
        for chunk in 0..6 {
            let lanes = &xs[chunk * 4..chunk * 4 + 4];
            let mut v00 = [0.0f32; 4];
            let mut v01 = [0.0f32; 4];
            let mut v10 = [0.0f32; 4];
            let mut v11 = [0.0f32; 4];
            let mut fu = [0.0f32; 4];
            for (l, col) in lanes.iter().enumerate() {
                let i00 = base + col.idx;
                let val00 = data[i00];
                v00[l] = val00;
                v01[l] = if col.has_next { data[i00 + 1] } else { val00 };
                v10[l] = if row.has_next {
                    data[i00 + cols]
                } else {
                    val00
                };
                v11[l] = if col.has_next && row.has_next {
                    data[i00 + cols + 1]
                } else {
                    val00
                };
                fu[l] = col.frac;
            }
            let fu = F32x4::from_array(fu);
            let fuu = one - fu;
            let w00 = fvv * fuu;
            let w10 = fvv * fu;
            let w01 = fv * fuu;
            let w11 = fv * fu;
            let v = (w00 * F32x4::from_array(v00)
                + w10 * F32x4::from_array(v01)
                + w01 * F32x4::from_array(v10)
                + w11 * F32x4::from_array(v11))
            .to_array();
            let n = (21 - chunk * 4).min(4);
            out[wy * 21 + chunk * 4..wy * 21 + chunk * 4 + n].copy_from_slice(&v[..n]);
        }
    }
}

/// Whether a border window takes [`sample_window_clamp`] instead of
/// `sample_at` per pixel.
#[inline]
fn tabulated_clamp(mode: BorderMode) -> bool {
    // Tests force the per-pixel path to compare whole tracks; both paths give
    // the same bits, so tests running meanwhile are unaffected.
    #[cfg(test)]
    if tests::FORCE_SAMPLE_AT.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    mode == BorderMode::Clamp
}

// A fractional 21×21 window reads 22×22 integer taps. Apply the border
// policy to these taps before blending, including at negative coordinates.
const LK_TAPS: usize = LK_WIN_SIZE + 1;

/// Interpolates a 21×21 patch from 22×22 taps with the border policy
/// already applied, using the fractional offset of the window center.
fn blend_window(taps: &[[f32; LK_TAPS]; LK_TAPS], cx: f32, cy: f32, out: &mut [f32; 441]) {
    // Just below zero the fraction can round to 1.0. Keep that weight
    // on the second tap instead of truncating the fraction again.
    let w = bilinear_weights(cx - cx.floor(), cy - cy.floor());
    for (rows, dst) in taps.windows(2).zip(out.chunks_exact_mut(LK_WIN_SIZE)) {
        for (x, pixel) in dst.iter_mut().enumerate() {
            *pixel = rows[0][x] * w.w00
                + rows[0][x + 1] * w.w01
                + rows[1][x] * w.w10
                + rows[1][x + 1] * w.w11;
        }
    }
}

/// Reflects image taps without repeating edge pixels, then interpolates the patch.
fn reflected_window(img: &Image<f32, 1>, cx: f32, cy: f32, out: &mut [f32; 441]) {
    let axis = |center: f32, len: usize| -> [usize; LK_TAPS] {
        let start = center.floor() as i32 - LK_HALF_WIN as i32;
        std::array::from_fn(|i| crate::pyramid::reflect_101(start + i as i32, len as i32) as usize)
    };
    let xs = axis(cx, img.cols());
    let taps = axis(cy, img.rows()).map(|y| xs.map(|x| img.as_slice()[y * img.cols() + x]));
    blend_window(&taps, cx, cy, out);
}

// Keep the two tap arrays out of the stack frame of every Clamp track.
/// Builds `Reflect101` gradient patches from cached interior derivatives.
/// Recomputes boundary Scharr stencils with reflected image neighbors and
/// zeroes off-image derivative taps before interpolation.
#[inline(never)]
fn gradient_window(
    prev: &Image<f32, 1>,
    ix: &Image<f32, 1>,
    iy: &Image<f32, 1>,
    cx: f32,
    cy: f32,
    dx: &mut [f32; 441],
    dy: &mut [f32; 441],
) {
    use crate::pyramid::reflect_101;
    let (width, height) = (prev.cols() as i32, prev.rows() as i32);
    let (kx, ky) = crate::filter::kernels::normalized_scharr_kernel3();
    let mut gx = [[0.0; LK_TAPS]; LK_TAPS];
    let mut gy = [[0.0; LK_TAPS]; LK_TAPS];
    for j in 0..LK_TAPS {
        let y = cy.floor() as i32 - LK_HALF_WIN as i32 + j as i32;
        if !(0..height).contains(&y) {
            continue;
        }
        for i in 0..LK_TAPS {
            let x = cx.floor() as i32 - LK_HALF_WIN as i32 + i as i32;
            if !(0..width).contains(&x) {
                continue;
            }
            if x > 0 && y > 0 && x < width - 1 && y < height - 1 {
                let offset = y as usize * prev.cols() + x as usize;
                gx[j][i] = ix.as_slice()[offset];
                gy[j][i] = iy.as_slice()[offset];
                continue;
            }
            for r in 0..3 {
                let row = reflect_101(y + r as i32 - 1, height) as usize;
                for c in 0..3 {
                    let col = reflect_101(x + c as i32 - 1, width) as usize;
                    let pixel = prev.as_slice()[row * prev.cols() + col];
                    gx[j][i] += pixel * kx[r][c];
                    gy[j][i] += pixel * ky[r][c];
                }
            }
        }
    }
    blend_window(&gx, cx, cy, dx);
    blend_window(&gy, cx, cy, dy);
}

/// Tracks one point from coarse to fine, returning its full-resolution
/// endpoint and mean absolute patch error, or `None` if tracking fails.
fn track_feature(
    pt: [f32; 2],
    initial_flow: Option<[f32; 2]>,
    levels: LkLevels<'_>,
    params: &PyrLKParams,
    max_level: usize,
) -> Option<([f32; 2], f32)> {
    const WIN_SIZE: usize = 21;
    const HALF_WIN: i32 = 10;
    const WIN_PIXELS: usize = WIN_SIZE * WIN_SIZE;

    let reflect = params.border_mode == BorderMode::Reflect101;
    let sample_image = |img: &Image<f32, 1>, x, y, patch: &mut [f32; 441]| {
        if reflect {
            reflected_window(img, x, y, patch);
        } else {
            sample_window_clamp(img, x, y, patch);
        }
    };

    let initial_scale = 1.0 / 2.0_f32.powi(max_level as i32);
    let mut dx = initial_flow.map_or(0.0, |d| d[0] * initial_scale);
    let mut dy = initial_flow.map_or(0.0, |d| d[1] * initial_scale);
    let mut tracking_error = 0.0f32;

    for lvl in (0..=max_level).rev() {
        let scale = 1.0 / 2.0_f32.powi(lvl as i32);
        let xc = pt[0] * scale;
        let yc = pt[1] * scale;

        if lvl < max_level {
            dx *= 2.0;
            dy *= 2.0;
        }

        let prev = &levels.prev[lvl];
        let next = &levels.next[lvl];
        let ix = &levels.grad_x[lvl];
        let iy = &levels.grad_y[lvl];

        // An empty level has nothing to track against (and the bilinear
        // sampler behind `sample_at` requires a non-empty image).
        if prev.cols() == 0 || prev.rows() == 0 {
            return None;
        }

        let hw = HALF_WIN as f32;
        if params.border_mode == BorderMode::Reject
            && !(xc >= hw
                && yc >= hw
                && xc < (prev.cols() as f32 - hw)
                && yc < (prev.rows() as f32 - hw))
        {
            if lvl == 0 {
                return None;
            }
            continue;
        }
        // OpenCV's lost-point rule: at a coarser level the point skips this
        // level and keeps its estimate; at level 0 it is lost.
        if !window_overlaps_level(xc, yc, prev.cols(), prev.rows()) {
            if lvl == 0 {
                return None;
            }
            continue;
        }
        let mut prev_patch = [0.0f32; WIN_PIXELS];
        let mut ix_patch = [0.0f32; WIN_PIXELS];
        let mut iy_patch = [0.0f32; WIN_PIXELS];
        let (a, b, c);

        // Even when all bilinear taps fit, a Scharr stencil on the outer
        // ring needs reflected neighbors instead of the cached gradients.
        let margin = if reflect {
            LK_HALF_WIN + 1.0
        } else {
            LK_HALF_WIN
        };
        if window_inside(xc, yc, prev.cols(), prev.rows(), margin) {
            (a, b, c) = build_three_patches_interior(
                prev,
                ix,
                iy,
                xc,
                yc,
                &mut prev_patch,
                &mut ix_patch,
                &mut iy_patch,
            );
        } else if reflect || tabulated_clamp(params.border_mode) {
            sample_image(prev, xc, yc, &mut prev_patch);
            if reflect {
                gradient_window(prev, ix, iy, xc, yc, &mut ix_patch, &mut iy_patch);
            } else {
                sample_window_clamp(ix, xc, yc, &mut ix_patch);
                sample_window_clamp(iy, xc, yc, &mut iy_patch);
            }
            let mut aa = 0.0f32;
            let mut bb = 0.0f32;
            let mut cc = 0.0f32;
            for (&ixv, &iyv) in ix_patch.iter().zip(iy_patch.iter()) {
                aa += ixv * ixv;
                bb += ixv * iyv;
                cc += iyv * iyv;
            }
            a = aa;
            b = bb;
            c = cc;
        } else {
            let mut aa = 0.0f32;
            let mut bb = 0.0f32;
            let mut cc = 0.0f32;
            let mut idx = 0usize;
            for wy in -HALF_WIN..=HALF_WIN {
                for wx in -HALF_WIN..=HALF_WIN {
                    let px = xc + wx as f32;
                    let py = yc + wy as f32;
                    let i0 = sample_at(prev, px, py, params.border_mode);
                    let ixv = sample_at(ix, px, py, params.border_mode);
                    let iyv = sample_at(iy, px, py, params.border_mode);
                    prev_patch[idx] = i0;
                    ix_patch[idx] = ixv;
                    iy_patch[idx] = iyv;
                    aa += ixv * ixv;
                    bb += ixv * iyv;
                    cc += iyv * iyv;
                    idx += 1;
                }
            }
            a = aa;
            b = bb;
            c = cc;
        }

        let det = a * c - b * b;
        if det.abs() < 1e-7 {
            return None;
        }
        let trace = a + c;
        let delta = a - c;
        let lambda_min = (trace - ((delta * delta + 4.0 * b * b).sqrt())) * 0.5;
        if lambda_min / (WIN_PIXELS as f32) < params.min_eigen_threshold {
            return None;
        }
        let inv_det = 1.0 / det;

        for _iter in 0..params.max_iter {
            let xnc = xc + dx;
            let ync = yc + dy;
            if params.border_mode == BorderMode::Reject
                && !(xnc >= hw
                    && ync >= hw
                    && xnc < (next.cols() as f32 - hw)
                    && ync < (next.rows() as f32 - hw))
            {
                if lvl == 0 {
                    return None;
                }
                break;
            }
            if !window_overlaps_level(xnc, ync, next.cols(), next.rows()) {
                if lvl == 0 {
                    return None;
                }
                break;
            }

            let (d, e) = if is_interior_for_lk(xnc, ync, next.cols(), next.rows()) {
                iter_step_interior(next, xnc, ync, &prev_patch, &ix_patch, &iy_patch)
            } else if reflect || tabulated_clamp(params.border_mode) {
                let mut next_patch = [0.0f32; WIN_PIXELS];
                sample_image(next, xnc, ync, &mut next_patch);
                let mut dd = 0.0f32;
                let mut ee = 0.0f32;
                for idx in 0..WIN_PIXELS {
                    let it = next_patch[idx] - prev_patch[idx];
                    dd -= ix_patch[idx] * it;
                    ee -= iy_patch[idx] * it;
                }
                (dd, ee)
            } else {
                let mut dd = 0.0f32;
                let mut ee = 0.0f32;
                let mut idx = 0usize;
                for wy in -HALF_WIN..=HALF_WIN {
                    for wx in -HALF_WIN..=HALF_WIN {
                        let qx = xnc + wx as f32;
                        let qy = ync + wy as f32;
                        let i1 = sample_at(next, qx, qy, params.border_mode);
                        let it = i1 - prev_patch[idx];
                        dd -= ix_patch[idx] * it;
                        ee -= iy_patch[idx] * it;
                        idx += 1;
                    }
                }
                (dd, ee)
            };

            let delta_x = inv_det * (c * d - b * e);
            let delta_y = inv_det * (-b * d + a * e);
            dx += delta_x;
            dy += delta_y;

            if matches!(params.term_criteria, TermCriteria::Eps | TermCriteria::Both)
                && (delta_x * delta_x + delta_y * delta_y) < params.epsilon * params.epsilon
            {
                break;
            }
        }

        if lvl == 0 {
            let ex = pt[0] + dx;
            let ey = pt[1] + dy;
            if params.border_mode == BorderMode::Reject
                && !(ex >= hw
                    && ey >= hw
                    && ex < (next.cols() as f32 - hw)
                    && ey < (next.rows() as f32 - hw))
            {
                return None;
            }
            if !window_overlaps_level(ex, ey, next.cols(), next.rows()) {
                return None;
            }
            let err_sum = if is_interior_for_lk(ex, ey, next.cols(), next.rows()) {
                error_pass_interior(next, ex, ey, &prev_patch)
            } else if reflect || tabulated_clamp(params.border_mode) {
                let mut next_patch = [0.0f32; WIN_PIXELS];
                sample_image(next, ex, ey, &mut next_patch);
                let mut err = 0.0f32;
                for (i1, p0) in next_patch.iter().zip(prev_patch.iter()) {
                    err += (i1 - p0).abs();
                }
                err
            } else {
                let mut err = 0.0f32;
                let mut idx = 0usize;
                for wy in -HALF_WIN..=HALF_WIN {
                    for wx in -HALF_WIN..=HALF_WIN {
                        let qx = ex + wx as f32;
                        let qy = ey + wy as f32;
                        let i1 = sample_at(next, qx, qy, params.border_mode);
                        err += (i1 - prev_patch[idx]).abs();
                        idx += 1;
                    }
                }
                err
            };
            tracking_error = err_sum / WIN_PIXELS as f32;
        }
    }

    Some(([pt[0] + dx, pt[1] + dy], tracking_error))
}

/// Gaussian pyramid of one f32 image for sparse LK, with its Scharr gradients
/// computed on demand.
///
/// Level 0 is the image; each level above is the 5x5 Gaussian `pyrdown_f32`
/// of the one below (`ceil(w / 2)` by `ceil(h / 2)`). The gradients are only
/// needed when the pyramid is the previous frame of a flow call
/// ([`LkPyramid::compute_gradients`]).
///
/// A tracker keeps the pyramid of the last frame: build each frame once with
/// [`build_lk_pyramid`] (or [`LkPyramid::rebuild`] into a spare), compute its
/// gradients when it becomes the previous frame, and call
/// [`calc_optical_flow_pyr_lk_with_pyramids`]. On the CPU the result is bit-identical to
/// [`calc_optical_flow_pyr_lk`] on the two images.
#[derive(Clone)]
pub struct LkPyramid {
    #[cfg(feature = "cuda")]
    device: Option<device::Pyramid>,
    levels: Vec<Image<f32, 1>>,
    grad_x: Vec<Image<f32, 1>>,
    grad_y: Vec<Image<f32, 1>>,
    /// Whether `grad_x` / `grad_y` hold the gradients of the current levels;
    /// [`LkPyramid::rebuild`] keeps their buffers but clears this.
    has_gradients: bool,
}

/// Builds the [`LkPyramid`] of `image` with `max_level + 1` levels, without
/// gradients. Device-only CUDA images build all levels on their stream.
/// Host-accessible images, including unified memory, use the CPU. Finish
/// pending device work before passing unified memory to the CPU.
/// Call [`LkPyramid::compute_gradients`] separately on the same pyramid.
///
/// # Arguments
///
/// * `image` - Grayscale f32 image.
/// * `max_level` - Highest pyramid level (0 means the image only).
///
/// # Returns
///
/// The pyramid.
///
/// # Errors
///
/// [`PyrLKError::InvalidMaxLevel`] if `max_level` exceeds
/// [`PYR_LK_MAX_LEVEL`], or [`PyrLKError::Image`] if the image storage is
/// unsupported or a level fails to build.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::optical_flow_pyr_lk::{
///     build_lk_pyramid, calc_optical_flow_pyr_lk_with_pyramids, PyrLKParams,
/// };
///
/// let size = ImageSize { width: 64, height: 48 };
/// let frame = |shift: f32| {
///     Image::<f32, 1>::new(
///         size,
///         (0..size.width * size.height)
///             .map(|i| (((i % size.width) as f32 - shift) * 0.3).sin() * 100.0)
///             .collect(),
///     )
/// };
/// let params = PyrLKParams::default();
/// let mut prev = build_lk_pyramid(&frame(0.0)?, params.max_level)?;
/// prev.compute_gradients()?;
/// let next = build_lk_pyramid(&frame(1.0)?, params.max_level)?;
/// let out = calc_optical_flow_pyr_lk_with_pyramids(&prev, &next, &[[32.0, 24.0]], None, &params)?;
/// assert_eq!(out.status.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn build_lk_pyramid(image: &Image<f32, 1>, max_level: usize) -> Result<LkPyramid, PyrLKError> {
    let mut pyramid = LkPyramid {
        #[cfg(feature = "cuda")]
        device: None,
        levels: Vec::new(),
        grad_x: Vec::new(),
        grad_y: Vec::new(),
        has_gradients: false,
    };
    pyramid.rebuild(image, max_level)?;
    Ok(pyramid)
}

impl LkPyramid {
    /// Rebuilds the pyramid in place for a new image, without gradients.
    ///
    /// Storage follows [`build_lk_pyramid`]. Rebuilding with the same size,
    /// `max_level` and stream reuses the buffers unless a CUDA pyramid
    /// clone still shares them.
    ///
    /// # Arguments
    ///
    /// * `image` - Grayscale f32 image.
    /// * `max_level` - Highest pyramid level (0 means the image only).
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// Same as [`build_lk_pyramid`].
    pub fn rebuild(&mut self, image: &Image<f32, 1>, max_level: usize) -> Result<(), PyrLKError> {
        check_max_level(max_level)?;
        if !image.storage.domain().is_host_accessible() {
            #[cfg(feature = "cuda")]
            if let crate::cuda::dispatch::Residency::Device(exec) =
                crate::cuda::dispatch::single_residency(image)?
            {
                self.has_gradients = false;
                exec.run(|stream| device::rebuild(&mut self.device, image, max_level, stream))?;
                self.levels.clear();
                self.grad_x.clear();
                self.grad_y.clear();
                return Ok(());
            }
            return Err(ImageError::UnsupportedDevice.into());
        }
        self.has_gradients = false;
        if self.levels.len() == max_level + 1 && self.levels[0].size() == image.size() {
            self.levels[0]
                .as_slice_mut()
                .copy_from_slice(image.as_slice());
            for l in 1..self.levels.len() {
                let (below, rest) = self.levels.split_at_mut(l);
                pyrdown_f32(&below[l - 1], &mut rest[0])?;
            }
        } else {
            self.grad_x.clear();
            self.grad_y.clear();
            self.levels = build_pyramid(image, max_level)?;
        }
        #[cfg(feature = "cuda")]
        {
            self.device = None;
        }
        Ok(())
    }

    /// Computes the Scharr gradients of every level, reusing the gradient
    /// buffers of an earlier build of the same geometry. Needed before the
    /// pyramid is passed as `prev` to [`calc_optical_flow_pyr_lk_with_pyramids`].
    /// On CUDA, both derivatives stay on the device and use the same clamped
    /// borders and order of operations as [`scharr_spatial_gradient_float`].
    ///
    /// # Returns
    ///
    /// `Ok(())` on success; a no-op when the gradients are already current.
    ///
    /// # Errors
    ///
    /// [`PyrLKError::Image`] if a gradient fails to compute.
    pub fn compute_gradients(&mut self) -> Result<(), PyrLKError> {
        if self.has_gradients {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(device) = &mut self.device {
            device.compute_gradients(false)?;
            self.has_gradients = true;
            return Ok(());
        }
        if self.grad_x.len() != self.levels.len() {
            self.grad_x.clear();
            self.grad_y.clear();
            for img in &self.levels {
                let alloc = img.storage.alloc().clone();
                self.grad_x
                    .push(Image::from_size_val_in(img.size(), 0.0f32, alloc.clone())?);
                self.grad_y
                    .push(Image::from_size_val_in(img.size(), 0.0f32, alloc)?);
            }
        }
        for ((img, ix), iy) in self
            .levels
            .iter()
            .zip(&mut self.grad_x)
            .zip(&mut self.grad_y)
        {
            scharr_spatial_gradient_float(img, ix, iy)?;
        }
        self.has_gradients = true;
        Ok(())
    }

    /// Whether the gradients of the current levels are computed.
    ///
    /// # Returns
    ///
    /// `true` after [`LkPyramid::compute_gradients`], `false` after a build or
    /// rebuild.
    pub fn has_gradients(&self) -> bool {
        self.has_gradients
    }

    /// Number of levels.
    ///
    /// # Returns
    ///
    /// `max_level + 1`.
    pub fn num_levels(&self) -> usize {
        self.levels().len()
    }

    /// Size of level 0.
    ///
    /// # Returns
    ///
    /// The size of the image the pyramid was built from.
    pub fn size(&self) -> ImageSize {
        self.levels().first().map_or(
            ImageSize {
                width: 0,
                height: 0,
            },
            |l| l.size(),
        )
    }

    /// The pyramid levels.
    ///
    /// # Returns
    ///
    /// The levels, level 0 (the image) first. Copy CUDA levels to the host
    /// with `to_host_owned()` before accessing their pixels on the CPU.
    pub fn levels(&self) -> &[Image<f32, 1>] {
        #[cfg(feature = "cuda")]
        if let Some(device) = &self.device {
            return device.plan.levels();
        }
        &self.levels
    }
}

/// Build Gaussian pyramids and gradients required by sparse LK.
///
/// For host images, equivalent to [`build_lk_pyramid`] on both images plus
/// [`LkPyramid::compute_gradients`] on `prev_img`'s pyramid.
/// This representation requires host-accessible images. For CUDA use [`build_lk_pyramid`].
pub fn build_lk_precomputed(
    prev_img: &Image<f32, 1>,
    next_img: &Image<f32, 1>,
    max_level: usize,
) -> Result<PyrLKPrecomputed, PyrLKError> {
    if prev_img.size() != next_img.size() {
        return Err(PyrLKError::ImageSizeMismatch {
            prev_width: prev_img.width(),
            prev_height: prev_img.height(),
            next_width: next_img.width(),
            next_height: next_img.height(),
        });
    }
    if !prev_img.storage.domain().is_host_accessible()
        || !next_img.storage.domain().is_host_accessible()
    {
        return Err(ImageError::UnsupportedDevice.into());
    }
    let mut prev = build_lk_pyramid(prev_img, max_level)?;
    prev.compute_gradients()?;
    let next = build_lk_pyramid(next_img, max_level)?;
    Ok(PyrLKPrecomputed {
        prev_pyr: prev.levels,
        next_pyr: next.levels,
        grad_x_pyr: prev.grad_x,
        grad_y_pyr: prev.grad_y,
    })
}

/// Compute sparse pyramidal Lucas–Kanade optical flow.
///
/// # Arguments
/// * `prev_img` - Previous image (grayscale, f32, shape HxWx1)
/// * `next_img` - Next image (grayscale, f32, shape HxWx1)
/// * `prev_pts` - Feature points to track (N x 2)
/// * `next_pts_in` - Optional initial guess for next points
/// * `params` - LK parameters
///
/// # Returns
/// * `Result<PyrLKResult, PyrLKError>` with next points, status, and error
pub fn calc_optical_flow_pyr_lk(
    prev_img: &Image<f32, 1>,
    next_img: &Image<f32, 1>,
    prev_pts: &[[f32; 2]],
    next_pts_in: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
) -> Result<PyrLKResult, PyrLKError> {
    if params.win_size != 21 {
        return Err(PyrLKError::InvalidWindowSize(params.win_size));
    }
    if prev_img.size() != next_img.size() {
        return Err(PyrLKError::ImageSizeMismatch {
            prev_width: prev_img.width(),
            prev_height: prev_img.height(),
            next_width: next_img.width(),
            next_height: next_img.height(),
        });
    }
    if params.use_initial_flow {
        let Some(initial_pts) = next_pts_in else {
            return Err(PyrLKError::InitialFlowMissing);
        };
        if initial_pts.len() != prev_pts.len() {
            return Err(PyrLKError::InitialFlowLengthMismatch {
                expected: prev_pts.len(),
                provided: initial_pts.len(),
            });
        }
    }
    let precomputed = build_lk_precomputed(prev_img, next_img, params.max_level)?;
    calc_optical_flow_pyr_lk_with_precomputed(&precomputed, prev_pts, next_pts_in, params)
}

/// Compute sparse pyramidal LK flow using precomputed pyramids and gradients.
pub fn calc_optical_flow_pyr_lk_with_precomputed(
    precomputed: &PyrLKPrecomputed,
    prev_pts: &[[f32; 2]],
    next_pts_in: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
) -> Result<PyrLKResult, PyrLKError> {
    flow_on_levels(precomputed.into(), prev_pts, next_pts_in, params)
}

/// Compute sparse pyramidal LK flow between two prebuilt [`LkPyramid`]s.
///
/// On the CPU this gives the same result as [`calc_optical_flow_pyr_lk`],
/// bit for bit. A tracker builds each frame's pyramid once: the `next`
/// pyramid of one call becomes the `prev` pyramid of the following call
/// after [`LkPyramid::compute_gradients`].
/// CUDA uploads points and guesses, then waits for results. Rounding can change the iteration count.
///
/// # Arguments
///
/// * `prev` - Pyramid of the previous image, with gradients
///   ([`LkPyramid::compute_gradients`]).
/// * `next` - Pyramid of the next image (gradients not needed).
/// * `prev_pts` - Feature points to track (N x 2).
/// * `next_pts_in` - Optional initial guess for the next points.
/// * `params` - LK parameters; both pyramids need at least
///   `params.max_level + 1` levels. Only the first `params.max_level + 1` are
///   used, so a pyramid built with more levels can track with fewer, with the
///   same result as a pyramid built with exactly that many.
///
/// # Returns
///
/// The tracked points, status and error per feature.
///
/// # Errors
///
/// * [`PyrLKError::InvalidWindowSize`] if `params.win_size != 21`.
/// * [`PyrLKError::InvalidMaxLevel`] if `params.max_level` exceeds
///   [`PYR_LK_MAX_LEVEL`].
/// * [`PyrLKError::InvalidPrecomputedLevels`] if a pyramid has fewer than
///   `params.max_level + 1` levels. It is also returned with
///   `grad_x_levels: 0` and `grad_y_levels: 0` when [`LkPyramid::compute_gradients`]
///   was not called on `prev` after its last build or rebuild: call it first.
/// * [`PyrLKError::InvalidPrecomputedSizes`] if the two pyramids' level sizes
///   differ.
/// * [`PyrLKError::InitialFlowMissing`] or
///   [`PyrLKError::InitialFlowLengthMismatch`] for a missing or mis-sized
///   `next_pts_in` when `params.use_initial_flow` is set.
/// * [`PyrLKError::Image`] for mixed devices, different contexts or CUDA errors.
pub fn calc_optical_flow_pyr_lk_with_pyramids(
    prev: &LkPyramid,
    next: &LkPyramid,
    prev_pts: &[[f32; 2]],
    next_pts_in: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
) -> Result<PyrLKResult, PyrLKError> {
    check_max_level(params.max_level)?;
    #[cfg(feature = "cuda")]
    if prev.device.is_some() || next.device.is_some() {
        return device::track(prev, next, prev_pts, next_pts_in, params, false);
    }
    // Level `k` of a pyramid depends only on the levels below it, so the
    // first `max_level + 1` levels of a taller pyramid equal a pyramid built
    // with exactly that many. A shorter pyramid keeps its length and is
    // rejected by `flow_on_levels`.
    let n = params.max_level + 1;
    let first = |levels| first_levels(levels, n);
    let (grad_x, grad_y): (&[Image<f32, 1>], &[Image<f32, 1>]) = if prev.has_gradients {
        (first(&prev.grad_x), first(&prev.grad_y))
    } else {
        (&[], &[])
    };
    let levels = LkLevels {
        prev: first(&prev.levels),
        next: first(&next.levels),
        grad_x,
        grad_y,
    };
    flow_on_levels(levels, prev_pts, next_pts_in, params)
}

/// The first `n` levels of `levels`, or all of them if there are fewer.
fn first_levels(levels: &[Image<f32, 1>], n: usize) -> &[Image<f32, 1>] {
    &levels[..n.min(levels.len())]
}

/// Validates `levels` against `params` and tracks every point.
fn flow_on_levels(
    levels: LkLevels<'_>,
    prev_pts: &[[f32; 2]],
    next_pts_in: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
) -> Result<PyrLKResult, PyrLKError> {
    if params.win_size != 21 {
        return Err(PyrLKError::InvalidWindowSize(params.win_size));
    }

    check_max_level(params.max_level)?;
    let expected_levels = params.max_level + 1;
    if levels.prev.len() != expected_levels
        || levels.next.len() != expected_levels
        || levels.grad_x.len() != expected_levels
        || levels.grad_y.len() != expected_levels
    {
        return Err(PyrLKError::InvalidPrecomputedLevels {
            expected_levels,
            prev_levels: levels.prev.len(),
            next_levels: levels.next.len(),
            grad_x_levels: levels.grad_x.len(),
            grad_y_levels: levels.grad_y.len(),
        });
    }

    for level in 0..expected_levels {
        // Callers can also construct PyrLKPrecomputed directly.
        if [levels.prev, levels.next, levels.grad_x, levels.grad_y]
            .iter()
            .any(|planes| !planes[level].storage.domain().is_host_accessible())
        {
            return Err(ImageError::UnsupportedDevice.into());
        }
        let prev_size = levels.prev[level].size();
        let next_size = levels.next[level].size();
        let grad_x_size = levels.grad_x[level].size();
        let grad_y_size = levels.grad_y[level].size();

        if next_size != prev_size || grad_x_size != prev_size || grad_y_size != prev_size {
            return Err(PyrLKError::InvalidPrecomputedSizes {
                level,
                prev_size,
                next_size,
                grad_x_size,
                grad_y_size,
            });
        }
    }

    if params.use_initial_flow {
        let Some(initial_pts) = next_pts_in else {
            return Err(PyrLKError::InitialFlowMissing);
        };
        if initial_pts.len() != prev_pts.len() {
            return Err(PyrLKError::InitialFlowLengthMismatch {
                expected: prev_pts.len(),
                provided: initial_pts.len(),
            });
        }
    }

    let n_features = prev_pts.len();
    let mut next_pts = vec![[0.0f32; 2]; n_features];
    let mut status = vec![0u8; n_features];
    let mut error = vec![0.0f32; n_features];
    let max_level = max_trackable_level(levels, params.max_level);

    next_pts
        .par_iter_mut()
        .zip(status.par_iter_mut())
        .zip(error.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((next_pt, st), err))| {
            let initial_flow = if params.use_initial_flow {
                next_pts_in.map(|initial_pts| {
                    [
                        initial_pts[i][0] - prev_pts[i][0],
                        initial_pts[i][1] - prev_pts[i][1],
                    ]
                })
            } else {
                None
            };
            if let Some((np, e)) =
                track_feature(prev_pts[i], initial_flow, levels, params, max_level)
            {
                *next_pt = np;
                *st = 1;
                *err = e;
            } else {
                *next_pt = prev_pts[i];
                *st = 0;
                *err = 0.0;
            }
        });

    Ok(PyrLKResult {
        next_pts,
        status,
        error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) static FORCE_SAMPLE_AT: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Points on and near every border give the same status, flow and error,
    /// bit for bit, with the tabulated window and with `sample_at` per pixel
    /// (the oracle).
    #[test]
    fn border_tracks_match_sample_at_path() -> Result<(), PyrLKError> {
        let (w, h) = (96usize, 72usize);
        let size = ImageSize {
            width: w,
            height: h,
        };
        let blob = |dx: f32, dy: f32| -> Vec<f32> {
            (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f32 - dx, (i / w) as f32 - dy);
                    (x * 0.31).sin() * (y * 0.23).cos() * 50.0 + ((i * 7919) % 31) as f32
                })
                .collect()
        };
        let prev = Image::<f32, 1>::new(size, blob(0.0, 0.0))?;
        let next = Image::<f32, 1>::new(size, blob(1.7, -1.2))?;
        let mut pts = Vec::new();
        for &x in &[0.0f32, 2.5, 9.0, 47.3, 85.5, 93.0, 95.0] {
            for &y in &[0.0f32, 3.2, 10.5, 35.0, 61.0, 70.0, 71.0] {
                pts.push([x, y]);
            }
        }
        let params = PyrLKParams {
            max_level: 2,
            ..PyrLKParams::default()
        };
        let table = calc_optical_flow_pyr_lk(&prev, &next, &pts, None, &params)?;
        FORCE_SAMPLE_AT.store(true, std::sync::atomic::Ordering::Relaxed);
        let per_pixel = calc_optical_flow_pyr_lk(&prev, &next, &pts, None, &params);
        FORCE_SAMPLE_AT.store(false, std::sync::atomic::Ordering::Relaxed);
        let per_pixel = per_pixel?;
        assert!(table.status.contains(&1));
        assert_eq!(table.status, per_pixel.status);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let flat = |p: &[[f32; 2]]| p.iter().flatten().copied().collect::<Vec<_>>();
        assert_eq!(
            bits(&flat(&table.next_pts)),
            bits(&flat(&per_pixel.next_pts))
        );
        assert_eq!(bits(&table.error), bits(&per_pixel.error));
        Ok(())
    }

    /// The tabulated Clamp window matches `sample_at` per pixel bit for bit,
    /// for centres inside, on and past every border.
    #[test]
    fn clamp_window_matches_sample_at() -> Result<(), PyrLKError> {
        let (w, h) = (47usize, 30usize);
        let data: Vec<f32> = (0..w * h)
            .map(|i| ((i * 7919) % 257) as f32 * 0.731 + 0.125)
            .collect();
        let img = Image::<f32, 1>::new(
            ImageSize {
                width: w,
                height: h,
            },
            data,
        )?;
        let mut out = [0.0f32; 441];
        let centres = [
            -12.3f32, -0.5, 0.0, 3.75, 9.99, 10.0, 23.5, 35.2, 36.0, 46.0, 46.9, 58.1,
        ];
        for &cx in &centres {
            for &cy in &centres {
                sample_window_clamp(&img, cx, cy, &mut out);
                let mut idx = 0;
                for wy in -10i32..=10 {
                    for wx in -10i32..=10 {
                        let want =
                            sample_at(&img, cx + wx as f32, cy + wy as f32, BorderMode::Clamp);
                        assert_eq!(
                            out[idx].to_bits(),
                            want.to_bits(),
                            "({cx},{cy}) {wx},{wy}: {} vs {want}",
                            out[idx]
                        );
                        idx += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// `cv2.calcOpticalFlowPyrLK` tracks, OpenCV 5.0.0 (opencv-python-headless),
    /// generated by tracking [`opencv_parity_image`] `(0, 0)` to `(2, -1)` (u8)
    /// with `winSize=(21, 21)`, `maxLevel=3`, criteria `COUNT|EPS, 30, 0.01`
    /// and `minEigThreshold=1e-4`, all points with OpenCV status 1. Rows are
    /// `(point, next point)`, OpenCV's output rounded to 4 decimals.
    const OPENCV_LK_TRACKS: [([f32; 2], [f32; 2]); 36] = [
        ([0.0, 0.0], [2.0979, -1.0565]),
        ([2.5, 0.0], [4.5589, -0.9943]),
        ([9.0, 0.0], [10.9686, -0.9823]),
        ([47.5, 0.0], [49.5003, -1.0005]),
        ([89.5, 0.0], [91.7590, -1.0706]),
        ([95.0, 0.0], [97.2065, -1.1490]),
        ([0.0, 3.25], [2.0650, 2.2149]),
        ([2.5, 3.25], [4.5409, 2.2540]),
        ([9.0, 3.25], [10.9819, 2.2332]),
        ([47.5, 3.25], [49.5064, 2.2232]),
        ([89.5, 3.25], [91.6205, 2.1561]),
        ([95.0, 3.25], [97.0430, 2.0650]),
        ([0.0, 10.0], [2.0564, 8.9777]),
        ([2.5, 10.0], [4.5383, 9.0000]),
        ([9.0, 10.0], [10.9816, 9.0070]),
        ([47.5, 10.0], [49.5008, 8.9991]),
        ([89.5, 10.0], [91.6285, 8.9066]),
        ([95.0, 10.0], [97.1070, 8.8565]),
        ([0.0, 36.5], [1.9997, 35.4992]),
        ([2.5, 36.5], [4.5005, 35.5008]),
        ([9.0, 36.5], [10.9989, 35.5008]),
        ([47.5, 36.5], [49.5002, 35.4991]),
        ([89.5, 36.5], [91.6748, 35.5227]),
        ([95.0, 36.5], [97.2154, 35.5751]),
        ([0.0, 65.5], [2.0026, 64.4991]),
        ([2.5, 65.5], [4.4891, 64.5369]),
        ([9.0, 65.5], [10.9996, 64.5004]),
        ([47.5, 65.5], [49.5116, 64.4981]),
        ([89.5, 65.5], [91.8987, 64.5107]),
        ([95.0, 65.5], [97.5069, 64.5386]),
        ([0.0, 71.0], [2.0000, 69.9990]),
        ([2.5, 71.0], [4.4783, 70.0429]),
        ([9.0, 71.0], [10.9992, 70.0011]),
        ([47.5, 71.0], [49.4996, 70.0000]),
        ([89.5, 71.0], [91.4000, 69.8663]),
        ([95.0, 71.0], [96.8113, 69.7574]),
    ];

    /// Piecewise-linear texture in integer arithmetic so Rust and numpy build
    /// the same u8 image: `2 tri(3x + 2y, 40) + 2 tri(x - 4y + 7, 33) +
    /// tri(5x + y, 57)` at `(x - sx, y - sy)`, `tri(t, p) = |t mod 2p - p|`.
    fn opencv_parity_image(sx: i64, sy: i64) -> Result<Image<f32, 1>, PyrLKError> {
        tri_texture_image(96, 72, sx, sy)
    }

    /// The texture of [`opencv_parity_image`] on a `w` x `h` image.
    fn tri_texture_image(
        w: usize,
        h: usize,
        sx: i64,
        sy: i64,
    ) -> Result<Image<f32, 1>, PyrLKError> {
        let tri = |t: i64, p: i64| (t.rem_euclid(2 * p) - p).abs();
        let data = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as i64 - sx, (i / w) as i64 - sy);
                (2 * tri(3 * x + 2 * y, 40) + 2 * tri(x - 4 * y + 7, 33) + tri(5 * x + y, 57))
                    as f32
            })
            .collect();
        Ok(Image::new(
            ImageSize {
                width: w,
                height: h,
            },
            data,
        )?)
    }

    /// OpenCV parity for points at least this far (px) from every border.
    /// Measured max 0.045 px, from the different pyramid and derivative
    /// filters (kornia's `pyrdown_f32` and Scharr vs OpenCV's fixed-point ones).
    const OPENCV_INTERIOR_TOL_PX: f32 = 0.05;
    /// OpenCV parity for points closer to a border. `BorderMode::Clamp`
    /// replicates the edge pixel into the window, while OpenCV pads its
    /// pyramid and derivatives with reflect-101, so the two disagree by design
    /// there; measured max 1.63 px.
    const OPENCV_BORDER_TOL_PX: f32 = 2.0;
    /// Margin from every border that makes a point interior for the tolerance.
    const OPENCV_INTERIOR_MARGIN_PX: f32 = 9.0;

    /// Tracks on, near and away from every border match OpenCV with the same
    /// window, levels and criteria, within the tolerances above.
    #[test]
    fn border_tracks_match_opencv() -> Result<(), PyrLKError> {
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let (w, h) = (prev.cols() as f32 - 1.0, prev.rows() as f32 - 1.0);
        let pts: Vec<[f32; 2]> = OPENCV_LK_TRACKS.iter().map(|(p, _)| *p).collect();
        let res = calc_optical_flow_pyr_lk(&prev, &next, &pts, None, &PyrLKParams::default())?;
        for ((p, want), (got, &s)) in OPENCV_LK_TRACKS
            .iter()
            .zip(res.next_pts.iter().zip(&res.status))
        {
            assert_eq!(s, 1, "{p:?} lost at {got:?}, OpenCV tracks it to {want:?}");
        }

        for ((p, want), got) in OPENCV_LK_TRACKS.iter().zip(&res.next_pts) {
            let margin = p[0].min(p[1]).min(w - p[0]).min(h - p[1]);
            let tol = if margin >= OPENCV_INTERIOR_MARGIN_PX {
                OPENCV_INTERIOR_TOL_PX
            } else {
                OPENCV_BORDER_TOL_PX
            };
            let d = (got[0] - want[0]).hypot(got[1] - want[1]);
            assert!(d <= tol, "{p:?}: {got:?} vs OpenCV {want:?}");
        }
        Ok(())
    }

    #[test]
    fn reflect101_integer_border_tracks_match_reference() -> Result<(), PyrLKError> {
        // This integer translation peaks at 0.0041 px against the rounded
        // reference. Allow a small margin for differences in float arithmetic.
        const TOLERANCE_PX: f32 = 0.005;
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let points: Vec<_> = OPENCV_LK_TRACKS.iter().map(|(p, _)| *p).collect();
        let params = PyrLKParams {
            border_mode: BorderMode::Reflect101,
            ..Default::default()
        };
        let result = calc_optical_flow_pyr_lk(&prev, &next, &points, None, &params)?;
        assert_eq!(result.status, [1; OPENCV_LK_TRACKS.len()]);
        assert_eq!(result.next_pts.len(), points.len());
        for ((p, want), got) in OPENCV_LK_TRACKS.iter().zip(&result.next_pts) {
            let gap = (got[0] - want[0]).hypot(got[1] - want[1]);
            assert!(gap <= TOLERANCE_PX, "{p:?}: {got:?} vs {want:?} ({gap})");
        }
        Ok(())
    }

    #[test]
    fn reflect101_recomputes_edge_stencils_for_an_in_bounds_window() -> Result<(), PyrLKError> {
        let image = opencv_parity_image(0, 0)?;
        let mut cached = build_lk_precomputed(&image, &image, 0)?;
        // All bilinear taps fit, but the leftmost Scharr stencil crosses x = 0.
        // A read from the replicated gradient at that tap would poison the fit.
        cached.grad_x_pyr[0].set_pixel(0, 30, 0, f32::NAN)?;
        let points = [[10.25, 30.5]];
        let params = PyrLKParams {
            border_mode: BorderMode::Reflect101,
            max_level: 0,
            ..Default::default()
        };
        let result = calc_optical_flow_pyr_lk_with_precomputed(&cached, &points, None, &params)?;
        assert_eq!(result.status, [1]);
        assert_eq!(result.next_pts, points);
        Ok(())
    }

    #[test]
    fn reflect101_pads_derivatives_before_blending() -> Result<(), PyrLKError> {
        const CENTER: usize = LK_WIN_SIZE * LK_WIN_SIZE / 2;
        // On a single row [0,1,2], the reflected Scharr x derivative
        // is [0,1,0]. Sampling at (1,-0.25) mixes 75% of the middle tap
        // with zero outside the image. Transpose for a single column.
        for (size, x, y, expected) in [
            ([3, 1], 1.0, -0.25, [0.75, 0.0]),
            ([3, 1], 1.0, -1e-8, [1.0, 0.0]),
            ([1, 3], 0.25, 1.0, [0.0, 0.75]),
            ([3, 1], -0.25, 0.0, [0.0, 0.0]),
        ] {
            let image = Image::<f32, 1>::new(size.into(), vec![0., 1., 2.])?;
            let mut dx = [0.; 441];
            let mut dy = [0.; 441];
            gradient_window(&image, &image, &image, x, y, &mut dx, &mut dy);
            assert_eq!([dx[CENTER], dy[CENTER]], expected);
        }
        let row = Image::<f32, 1>::new([3, 1].into(), vec![0., 1., 2.])?;
        let mut patch = [0.; 441];
        reflected_window(&row, -0.25, 0.0, &mut patch);
        assert_eq!(patch[CENTER], 0.25);
        reflected_window(&row, -1e-8, 0.0, &mut patch);
        assert!(patch[CENTER].abs() <= f32::EPSILON);
        let single = Image::<f32, 1>::new([1, 1].into(), vec![7.])?;
        reflected_window(&single, -0.25, 0.5, &mut patch);
        assert_eq!(patch, [7.; 441]);
        Ok(())
    }

    /// Parameters for the out-of-image tests: one level, so a guess is used
    /// as given instead of being scaled down to the coarsest level.
    fn single_level_params(use_initial_flow: bool) -> PyrLKParams {
        PyrLKParams {
            max_level: 0,
            use_initial_flow,
            ..PyrLKParams::default()
        }
    }

    /// Point tracked by the out-of-image tests (the one from issue #1320).
    const OFF_IMAGE_START: [f32; 2] = [0.0, 65.5];
    /// Window centre one pixel past OpenCV's left margin for a 21x21 window:
    /// `floor(-12 - 10) = -22 < -21`.
    const GUESS_PAST_LEFT_MARGIN: [f32; 2] = [-12.0, 64.5];
    /// Window centre past OpenCV's bottom margin on the 72-row test image:
    /// `floor(83 - 10) = 73 >= 72`.
    const GUESS_PAST_BOTTOM_MARGIN: [f32; 2] = [0.0, 83.0];
    /// Point whose own window in `prev` is far outside the left border:
    /// `floor(-30 - 10) = -40 < -21`.
    const START_FAR_OFF_IMAGE: [f32; 2] = [-30.0, 30.0];

    /// A Clamp track whose window leaves the image past OpenCV's margin is
    /// lost (status 0), as in `cv::calcOpticalFlowPyrLK`.
    #[test]
    fn clamp_track_past_left_margin_is_lost() -> Result<(), PyrLKError> {
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let res = calc_optical_flow_pyr_lk(
            &prev,
            &next,
            &[OFF_IMAGE_START],
            Some(&[GUESS_PAST_LEFT_MARGIN]),
            &single_level_params(true),
        )?;
        assert_eq!(res.status[0], 0, "tracked to {:?}", res.next_pts[0]);
        Ok(())
    }

    #[test]
    fn clamp_guess_past_bottom_margin_is_lost() -> Result<(), PyrLKError> {
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let res = calc_optical_flow_pyr_lk(
            &prev,
            &next,
            &[OFF_IMAGE_START],
            Some(&[GUESS_PAST_BOTTOM_MARGIN]),
            &single_level_params(true),
        )?;
        assert_eq!(res.status[0], 0, "tracked to {:?}", res.next_pts[0]);
        Ok(())
    }

    /// The window check also runs on the starting point, before iterating.
    #[test]
    fn clamp_start_far_off_image_is_lost() -> Result<(), PyrLKError> {
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let res = calc_optical_flow_pyr_lk(
            &prev,
            &next,
            &[START_FAR_OFF_IMAGE],
            None,
            &single_level_params(false),
        )?;
        assert_eq!(res.status[0], 0, "tracked to {:?}", res.next_pts[0]);
        Ok(())
    }

    /// The probes from issue #1320 on the 96x72 image, against the window
    /// rule directly (no solver): a 21x21 window centred at x = -11 or
    /// y = rows + 9 still overlaps the level, x = -12 and y = rows + 11 do not.
    #[test]
    fn window_margin_probes() {
        let (cols, rows) = (96usize, 72usize);
        let mid = 36.0;
        let below_last_row = |offset: f32| rows as f32 + offset;
        // floor(-11 - 10) = -21 >= -21: kept; floor(-12 - 10) = -22: lost.
        assert!(window_overlaps_level(-11.0, mid, cols, rows));
        assert!(!window_overlaps_level(-12.0, mid, cols, rows));
        // floor(81 - 10) = 71 < 72: kept; floor(83 - 10) = 73 >= 72: lost.
        assert!(window_overlaps_level(mid, below_last_row(9.0), cols, rows));
        assert!(!window_overlaps_level(
            mid,
            below_last_row(11.0),
            cols,
            rows
        ));
    }

    /// Levels smaller than the 21x21 window are skipped, as
    /// `cv::buildOpticalFlowPyramid` does: on the 96x72 image, levels 2 (24x18)
    /// and 3 (12x9) are not tracked on, so `max_level: 3` gives the same tracks
    /// as `max_level: 1`, bit for bit.
    #[test]
    fn levels_smaller_than_window_are_skipped() -> Result<(), PyrLKError> {
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let pts: Vec<[f32; 2]> = OPENCV_LK_TRACKS.iter().map(|(p, _)| *p).collect();
        let capped = PyrLKParams {
            max_level: 1,
            ..PyrLKParams::default()
        };
        let a = calc_optical_flow_pyr_lk(&prev, &next, &pts, None, &PyrLKParams::default())?;
        let b = calc_optical_flow_pyr_lk(&prev, &next, &pts, None, &capped)?;
        assert_eq!(a.next_pts, b.next_pts);
        assert_eq!(a.status, b.status);
        assert_eq!(a.error, b.error);
        Ok(())
    }

    /// Side of the square image for the `BorderMode::Reject` tests. Its level 2
    /// (32x32) is larger than the 21x21 window, so `max_level: 2` tracks on it.
    const REJECT_IMAGE_SIDE: usize = 128;
    /// Largest distance from the true position for the Reject tracks
    /// (measured: under 0.0001 px).
    const REJECT_TOL_PX: f32 = 0.01;

    /// Tracks `start` with `BorderMode::Reject` and `max_level: 2` on a
    /// [`REJECT_IMAGE_SIDE`] pair whose content moves by `shift`, and checks it
    /// against the true motion. `start` and its true end are at least 17 px
    /// from every border, so their windows fit at level 0.
    fn assert_reject_tracks(start: [f32; 2], shift: [i64; 2]) -> Result<(), PyrLKError> {
        let side = REJECT_IMAGE_SIDE;
        let prev = tri_texture_image(side, side, 0, 0)?;
        let next = tri_texture_image(side, side, shift[0], shift[1])?;
        let params = PyrLKParams {
            max_level: 2,
            border_mode: BorderMode::Reject,
            ..PyrLKParams::default()
        };
        let res = calc_optical_flow_pyr_lk(&prev, &next, &[start], None, &params)?;
        let want = [start[0] + shift[0] as f32, start[1] + shift[1] as f32];
        let got = res.next_pts[0];
        assert_eq!(res.status[0], 1, "{start:?} lost");
        let d = (got[0] - want[0]).hypot(got[1] - want[1]);
        assert!(d <= REJECT_TOL_PX, "{start:?}: {got:?} vs {want:?}");
        Ok(())
    }

    /// With `BorderMode::Reject`, a start whose window is not inside a coarser
    /// level skips that level instead of being lost: x = 25 is x = 6.25 on
    /// level 2, inside the 10 px margin. The motion is to the right, so the
    /// track stays clear of the margin on levels 1 and 0.
    #[test]
    fn reject_start_in_coarse_margin_skips_level() -> Result<(), PyrLKError> {
        assert_reject_tracks([25.0, 64.0], [8, 0])
    }

    /// With `BorderMode::Reject`, a track that moves into a coarser level's
    /// margin while iterating stops iterating on that level instead of being
    /// lost: x = 44 is x = 11 on level 2 and moves 2 px left, past x = 10.
    /// Every start window is inside its level, so only the check made while
    /// iterating is exercised.
    #[test]
    fn reject_track_into_coarse_margin_stops_level() -> Result<(), PyrLKError> {
        assert_reject_tracks([44.0, 64.0], [-8, 0])
    }

    /// With `BorderMode::Reject`, the final position also needs its whole
    /// window inside the image. With no iterations, the result is the initial
    /// guess: x = 9 puts the window's left edge at x = -1 (lost), x = 33
    /// keeps it inside (tracked).
    #[test]
    fn reject_final_window_outside_image_is_lost() -> Result<(), PyrLKError> {
        let side = REJECT_IMAGE_SIDE;
        let prev = tri_texture_image(side, side, 0, 0)?;
        let next = tri_texture_image(side, side, 8, 0)?;
        let params = PyrLKParams {
            max_level: 2,
            max_iter: 0,
            use_initial_flow: true,
            border_mode: BorderMode::Reject,
            ..PyrLKParams::default()
        };
        let start = [[25.0, 64.0], [25.0, 64.0]];
        let guess = [[9.0, 64.0], [33.0, 64.0]];
        let res = calc_optical_flow_pyr_lk(&prev, &next, &start, Some(&guess), &params)?;
        assert_eq!(res.status, vec![0, 1], "tracked to {:?}", res.next_pts);
        Ok(())
    }

    /// A NaN point or a NaN initial guess is lost in every border mode,
    /// instead of coming back as a NaN position with status 1.
    #[test]
    fn nan_point_or_guess_is_lost() -> Result<(), PyrLKError> {
        let prev = opencv_parity_image(0, 0)?;
        let next = opencv_parity_image(2, -1)?;
        let interior = [47.5, 36.5];
        let nan = [f32::NAN, f32::NAN];
        for border_mode in [
            BorderMode::Clamp,
            BorderMode::Mirror,
            BorderMode::Reject,
            BorderMode::Reflect101,
        ] {
            for use_initial_flow in [false, true] {
                let params = PyrLKParams {
                    use_initial_flow,
                    border_mode,
                    ..PyrLKParams::default()
                };
                let (start, guess) = if use_initial_flow {
                    (interior, nan)
                } else {
                    ([f32::NAN, interior[1]], interior)
                };
                let res =
                    calc_optical_flow_pyr_lk(&prev, &next, &[start], Some(&[guess]), &params)?;
                assert_eq!(
                    res.status[0], 0,
                    "{border_mode:?}, start {start:?}, guess {guess:?}: tracked to {:?}",
                    res.next_pts[0]
                );
            }
        }
        Ok(())
    }

    fn default_params() -> PyrLKParams {
        PyrLKParams::default()
    }

    /// Equivalent of `build_three_patches_interior` written via the public
    /// `sample_at` / BorderMode path. Used as the byte-equality oracle for
    /// the fast-path kernels.
    fn build_three_patches_slow(
        prev: &Image<f32, 1>,
        ix: &Image<f32, 1>,
        iy: &Image<f32, 1>,
        cx: f32,
        cy: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32, f32, f32) {
        let mut p = vec![0.0_f32; 441];
        let mut xs = vec![0.0_f32; 441];
        let mut ys = vec![0.0_f32; 441];
        let mut a = 0.0_f32;
        let mut b = 0.0_f32;
        let mut c = 0.0_f32;
        let mut idx = 0;
        for wy in -10i32..=10 {
            for wx in -10i32..=10 {
                let px = cx + wx as f32;
                let py = cy + wy as f32;
                let pv = sample_at(prev, px, py, BorderMode::Clamp);
                let xv = sample_at(ix, px, py, BorderMode::Clamp);
                let yv = sample_at(iy, px, py, BorderMode::Clamp);
                p[idx] = pv;
                xs[idx] = xv;
                ys[idx] = yv;
                a += xv * xv;
                b += xv * yv;
                c += yv * yv;
                idx += 1;
            }
        }
        (p, xs, ys, a, b, c)
    }

    /// Validates that for an interior patch centre, the fast-path
    /// `build_three_patches_interior` is *byte-equal* (modulo FMA
    /// reordering noise — here we accept 1e-5 relative because the slow
    /// path is `a*b + c*d + ...` and the fast path is the same expression
    /// rearranged) to the slow path going through `sample_at`.
    #[test]
    fn interior_patch_build_matches_slow_path() {
        // Use the gradient image (smooth, lots of non-zero pixels) so the
        // structure-tensor entries are non-trivial.
        let size = 128;
        let img = make_gradient_image(size);
        let mut ix = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        let mut iy = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        crate::filter::scharr_spatial_gradient_float(&img, &mut ix, &mut iy).unwrap();

        // A few interior centres with non-trivial fractional parts so the
        // bilinear weights aren't all zero/one.
        let centres = [(40.5, 50.25), (60.0, 60.0), (75.125, 55.875), (90.0, 90.0)];
        for &(cx, cy) in centres.iter() {
            assert!(
                is_interior_for_lk(cx, cy, size, size),
                "test centre ({cx}, {cy}) must be in the interior"
            );

            let (slow_p, slow_x, slow_y, slow_a, slow_b, slow_c) =
                build_three_patches_slow(&img, &ix, &iy, cx, cy);

            let mut fast_p = [0.0f32; 441];
            let mut fast_x = [0.0f32; 441];
            let mut fast_y = [0.0f32; 441];
            let (fast_a, fast_b, fast_c) = build_three_patches_interior(
                &img,
                &ix,
                &iy,
                cx,
                cy,
                &mut fast_p,
                &mut fast_x,
                &mut fast_y,
            );

            for i in 0..441 {
                let tol = 1e-5_f32 * slow_p[i].abs().max(1.0);
                assert!(
                    (fast_p[i] - slow_p[i]).abs() < tol,
                    "prev pixel {i} fast={} slow={}",
                    fast_p[i],
                    slow_p[i]
                );
                let tol = 1e-5_f32 * slow_x[i].abs().max(1.0);
                assert!(
                    (fast_x[i] - slow_x[i]).abs() < tol,
                    "ix pixel {i} fast={} slow={}",
                    fast_x[i],
                    slow_x[i]
                );
                let tol = 1e-5_f32 * slow_y[i].abs().max(1.0);
                assert!(
                    (fast_y[i] - slow_y[i]).abs() < tol,
                    "iy pixel {i} fast={} slow={}",
                    fast_y[i],
                    slow_y[i]
                );
            }
            // Accumulated sums use ~441 adds — looser tolerance.
            let tol = 1e-4_f32 * slow_a.abs().max(1.0);
            assert!(
                (fast_a - slow_a).abs() < tol,
                "a fast={fast_a} slow={slow_a} (centre {cx},{cy})"
            );
            assert!((fast_b - slow_b).abs() < 1e-4 * slow_b.abs().max(1.0));
            assert!((fast_c - slow_c).abs() < 1e-4 * slow_c.abs().max(1.0));
        }
    }

    /// SIMD parity: the AVX2 (or NEON) iter-step kernel must agree with
    /// the scalar reference to FMA-reordering tolerance. The dispatcher
    /// routes interior calls through the SIMD path on this machine, so a
    /// direct comparison validates the SIMD lane logic + scalar tail.
    #[test]
    fn simd_iter_step_matches_scalar() {
        let size = 128;
        let img = make_gradient_image(size);
        let cols = img.cols();
        let data = img.as_slice();

        // A couple of representative non-trivial patches.
        let prev_patch: [f32; 441] = std::array::from_fn(|i| (i as f32 * 0.013).sin());
        let ix_patch: [f32; 441] = std::array::from_fn(|i| (i as f32 * 0.021).cos());
        let iy_patch: [f32; 441] = std::array::from_fn(|i| ((i as f32) * 0.017).sin() * 0.5);

        for (cx, cy) in [(40.5_f32, 50.25_f32), (60.0, 60.0), (75.125, 55.875)] {
            assert!(is_interior_for_lk(cx, cy, size, size));
            let (iu, iv, w) = weights_for(cx, cy);

            let scalar =
                iter_step_interior_scalar(data, cols, iu, iv, w, &prev_patch, &ix_patch, &iy_patch);

            #[cfg(target_arch = "x86_64")]
            {
                let cpu = crate::simd::cpu_features();
                if cpu.has_avx2 && cpu.has_fma {
                    let simd = unsafe {
                        iter_step_interior_avx2(
                            data,
                            cols,
                            iu,
                            iv,
                            w,
                            &prev_patch,
                            &ix_patch,
                            &iy_patch,
                        )
                    };
                    let tol = 1e-3_f32 * scalar.0.abs().max(1.0);
                    assert!(
                        (simd.0 - scalar.0).abs() < tol,
                        "AVX2 d mismatch at ({cx},{cy}): simd={} scalar={}",
                        simd.0,
                        scalar.0,
                    );
                    let tol = 1e-3_f32 * scalar.1.abs().max(1.0);
                    assert!(
                        (simd.1 - scalar.1).abs() < tol,
                        "AVX2 e mismatch at ({cx},{cy}): simd={} scalar={}",
                        simd.1,
                        scalar.1,
                    );
                }
            }

            #[cfg(target_arch = "aarch64")]
            {
                let simd = unsafe {
                    iter_step_interior_neon(
                        data,
                        cols,
                        iu,
                        iv,
                        w,
                        &prev_patch,
                        &ix_patch,
                        &iy_patch,
                    )
                };
                let tol = 1e-3_f32 * scalar.0.abs().max(1.0);
                assert!((simd.0 - scalar.0).abs() < tol);
                let tol = 1e-3_f32 * scalar.1.abs().max(1.0);
                assert!((simd.1 - scalar.1).abs() < tol);
            }
        }
    }

    /// SIMD parity: the AVX2 (or NEON) `build_three_patches_interior`
    /// kernel must produce per-pixel identical output to scalar, and the
    /// returned `(a, b, c)` Hessian entries must match within accumulated
    /// FMA-reordering tolerance.
    #[test]
    fn simd_build_three_patches_matches_scalar() {
        let size = 128;
        let img = make_gradient_image(size);
        // Build gradient images so all three patches have non-trivial data.
        let mut ix = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        let mut iy = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        crate::filter::scharr_spatial_gradient_float(&img, &mut ix, &mut iy).unwrap();
        let cols = img.cols();

        for (cx, cy) in [(40.5_f32, 50.25_f32), (75.125, 55.875)] {
            let (iu, iv, w) = weights_for(cx, cy);

            let mut sp = [0.0_f32; 441];
            let mut sx = [0.0_f32; 441];
            let mut sy = [0.0_f32; 441];
            // `scalar` is consumed only by the x86_64 AVX2 parity check below; on
            // other arches the comparison is cfg'd out, so the binding is unused.
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
            let scalar = build_three_patches_interior_scalar(
                img.as_slice(),
                ix.as_slice(),
                iy.as_slice(),
                cols,
                iu,
                iv,
                w,
                &mut sp,
                &mut sx,
                &mut sy,
            );

            #[cfg(target_arch = "x86_64")]
            {
                let cpu = crate::simd::cpu_features();
                if cpu.has_avx2 && cpu.has_fma {
                    let mut fp = [0.0_f32; 441];
                    let mut fx = [0.0_f32; 441];
                    let mut fy = [0.0_f32; 441];
                    let simd = unsafe {
                        build_three_patches_interior_avx2(
                            img.as_slice(),
                            ix.as_slice(),
                            iy.as_slice(),
                            cols,
                            iu,
                            iv,
                            w,
                            &mut fp,
                            &mut fx,
                            &mut fy,
                        )
                    };
                    // Per-pixel: FMA reordering can produce ~1 ULP differences,
                    // safely within 1e-5 relative.
                    for i in 0..441 {
                        let tol = 1e-5_f32 * sp[i].abs().max(1.0);
                        assert!(
                            (fp[i] - sp[i]).abs() < tol,
                            "prev pixel {i} simd={} scalar={}",
                            fp[i],
                            sp[i]
                        );
                        let tol = 1e-5_f32 * sx[i].abs().max(1.0);
                        assert!((fx[i] - sx[i]).abs() < tol);
                        let tol = 1e-5_f32 * sy[i].abs().max(1.0);
                        assert!((fy[i] - sy[i]).abs() < tol);
                    }
                    // Accumulated sums use ~441 adds — relaxed tolerance.
                    let tol = 1e-3_f32 * scalar.0.abs().max(1.0);
                    assert!(
                        (simd.0 - scalar.0).abs() < tol,
                        "a simd={} scalar={}",
                        simd.0,
                        scalar.0
                    );
                    assert!((simd.1 - scalar.1).abs() < 1e-3 * scalar.1.abs().max(1.0));
                    assert!((simd.2 - scalar.2).abs() < 1e-3 * scalar.2.abs().max(1.0));
                }
            }
        }
    }

    /// Border feature: the fast-path safety check rejects this centre, so
    /// the slow `sample_at`/BorderMode path runs. Verifies the fast/slow
    /// branch wiring stays correct when the patch straddles an edge.
    #[test]
    fn border_feature_uses_slow_path() {
        let size = 64;
        let dx = 1.0_f32;
        let dy = 0.5_f32;
        let img1 = make_gradient_image(size);
        let mut img2 = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        for y in 0..size {
            for x in 0..size {
                let sx = (x as f32 - dx).clamp(0.0, size as f32 - 1.0);
                let sy = (y as f32 - dy).clamp(0.0, size as f32 - 1.0);
                let v = sample_at(&img1, sx, sy, BorderMode::Clamp);
                img2.set_pixel(x, y, 0, v).unwrap();
            }
        }
        // Centre at L0 close enough to the edge that the patch *at the
        // smallest pyramid level* straddles the safe band (size 64 → 8 at
        // L3, where the safe band is [10, -3] = empty). Pick (12, 12) which
        // is interior at L0 but lies in the border slow-path at L3.
        let pt = [12.0_f32, 12.0_f32];
        assert!(
            !is_interior_for_lk(pt[0] / 8.0, pt[1] / 8.0, size / 8, size / 8),
            "centre should be in the border slow-path at L3"
        );
        let params = PyrLKParams {
            max_level: 3,
            ..PyrLKParams::default()
        };
        let result = calc_optical_flow_pyr_lk(&img1, &img2, &[pt], None, &params).unwrap();
        // We don't assert precise tracking accuracy here (border features
        // can be jittery); we only assert the call doesn't panic and
        // returns *some* result via the slow path.
        assert_eq!(result.next_pts.len(), 1);
        assert_eq!(result.status.len(), 1);
    }

    /// End-to-end equivalence: for a *fully-interior* feature, the public
    /// LK output (which is now using the fast path) must agree with the
    /// known synthetic translation to the same precision as the original
    /// implementation did. This catches integration-level breakage in the
    /// fast-path wiring.
    #[test]
    fn interior_feature_end_to_end_subpixel() {
        // 128x128 image, feature firmly inside the [10, 117] safe band.
        let size = 128;
        let dx = 0.4;
        let dy = -0.7;
        let img1 = make_gradient_image(size);
        // Synthesise img2 as img1 shifted by (dx, dy).
        let mut img2 = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        for y in 0..size {
            for x in 0..size {
                let sx = (x as f32 - dx).clamp(0.0, size as f32 - 1.0);
                let sy = (y as f32 - dy).clamp(0.0, size as f32 - 1.0);
                let v = sample_at(&img1, sx, sy, BorderMode::Clamp);
                img2.set_pixel(x, y, 0, v).unwrap();
            }
        }
        let pts = vec![[64.0, 64.0]]; // interior
        let params = default_params();
        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();
        assert_eq!(result.status[0], 1);
        let est_dx = result.next_pts[0][0] - pts[0][0];
        let est_dy = result.next_pts[0][1] - pts[0][1];
        assert!(
            (est_dx - dx).abs() < 0.1,
            "interior fast-path subpixel dx: est={est_dx} truth={dx}"
        );
        assert!(
            (est_dy - dy).abs() < 0.1,
            "interior fast-path subpixel dy: est={est_dy} truth={dy}"
        );
    }

    // Quantize each translated sample before normalizing, as in the reference frames.
    fn subpixel_frame(dx: f32, dy: f32) -> Result<Image<f32, 1>, ImageError> {
        const SIZE: ImageSize = ImageSize {
            width: 320,
            height: 256,
        };
        let mut pixels = Vec::with_capacity(SIZE.width * SIZE.height);
        for row in 0..SIZE.height {
            let y = row as f64 - f64::from(dy);
            for col in 0..SIZE.width {
                let x = col as f64 - f64::from(dx);
                let value = 127.0
                    + 29.0 * (0.54 * x + 0.32 * y).sin()
                    + 21.0 * (0.31 * x - 0.74 * y + 0.2).cos()
                    + 22.0 * (0.091 * x + 0.13 * y + 1.2).sin()
                    + 25.0 * (0.145 * x - 0.041 * y).cos()
                    + 18.0 * (0.73 * x - 0.09 * y + 0.003 * y * y).sin();
                pixels.push(f32::from(value.round() as u8) / 255.0);
            }
        }
        Image::<f32, 1>::new(SIZE, pixels)
    }

    #[test]
    fn reflect101_subpixel_border_tracks_match_reference() -> Result<(), PyrLKError> {
        // Across levels 0–3, the largest measured gap on these edges and
        // corners was 0.000301 px (level 2). Allow for f32 rounding across CPUs.
        const TOLERANCE_PX: f32 = 0.001;
        let prev = subpixel_frame(0.0, 0.0)?;
        let next = subpixel_frame(0.375, -0.625)?;
        let points = [
            [0.25, 0.5],
            [318.75, 0.5],
            [0.25, 254.5],
            [318.75, 254.5],
            [0.25, 104.5625],
            [318.75, 136.5625],
            [152.3125, 0.5],
            [224.3125, 254.5],
        ];
        let expected = [
            [0.62547207, -0.14956093],
            [319.15512, -0.15901184],
            [0.63298225, 253.85558],
            [319.08606, 253.88063],
            [0.6185827, 103.944336],
            [319.134, 135.945],
            [152.6762, -0.14608192],
            [224.63243, 253.87517],
        ];
        let params = PyrLKParams {
            max_level: 2,
            border_mode: BorderMode::Reflect101,
            min_eigen_threshold: 1e-4 * (32.0_f32 / 255.0).powi(2),
            ..Default::default()
        };
        let result = calc_optical_flow_pyr_lk(&prev, &next, &points, None, &params)?;
        assert_eq!(result.status, [1; 8]);
        assert_eq!(result.next_pts.len(), expected.len());
        for (i, [u, v]) in expected.into_iter().enumerate() {
            let [x, y] = result.next_pts[i];
            let gap = (x - u).hypot(y - v);
            assert!(gap <= TOLERANCE_PX, "track {i} endpoint error {gap} px");
        }
        Ok(())
    }

    #[test]
    fn four_level_lk_refines_interior_subpixel_tracks() -> Result<(), PyrLKError> {
        const DX: f32 = 0.375;
        const DY: f32 = -0.625;
        const ENDPOINT_TOL_PX: f32 = 0.001;
        const MOTION_TOL_PX: f32 = 0.02;

        // The 21x21 windows fit even at 40x32. Reference endpoints are in row order.
        let points: Vec<_> = [104.5625, 120.5625, 136.5625, 152.5625]
            .into_iter()
            .flat_map(|y| [104.3125, 152.3125, 224.3125].map(|x| [x, y]))
            .collect();
        const EXPECTED: [[f32; 2]; 12] = [
            [104.68, 103.934],
            [152.6774, 103.9337],
            [224.6766, 103.9356],
            [104.6778, 119.9345],
            [152.6816, 119.931],
            [224.6775, 119.9333],
            [104.6858, 135.9342],
            [152.6815, 135.9303],
            [224.6827, 135.9283],
            [104.6832, 151.9314],
            [152.6782, 151.9316],
            [224.6819, 151.9332],
        ];
        let params = PyrLKParams {
            win_size: 21,
            max_level: 3,
            max_iter: 30,
            term_criteria: TermCriteria::Both,
            epsilon: 0.01,
            use_initial_flow: false,
            border_mode: BorderMode::Clamp,
            // Tensor scale changes from 2^-20 to (32 * 255)^-2 with normalized Scharr.
            min_eigen_threshold: 1e-4 * (32.0_f32 / 255.0).powi(2),
        };
        let prev = subpixel_frame(0.0, 0.0)?;
        let next = subpixel_frame(DX, DY)?;
        let result = calc_optical_flow_pyr_lk(&prev, &next, &points, None, &params)?;
        assert_eq!(result.status, [1; EXPECTED.len()]);
        assert_eq!(result.next_pts.len(), EXPECTED.len());
        for (i, [u, v]) in EXPECTED.into_iter().enumerate() {
            let [x, y] = result.next_pts[i];
            let gap = (x - u).hypot(y - v);
            assert!(gap <= ENDPOINT_TOL_PX, "track {i} endpoint error {gap} px");
            let [x0, y0] = points[i];
            let error = (x - x0 - DX).hypot(y - y0 - DY);
            assert!(error <= MOTION_TOL_PX, "track {i} motion error {error} px");
        }
        Ok(())
    }

    fn make_circle_image(size: usize, cx: f32, cy: f32, r: f32) -> Image<f32, 1> {
        let mut img = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if (dx * dx + dy * dy).sqrt() < r {
                    img.set_pixel(x, y, 0, 1.0).unwrap();
                }
            }
        }
        img
    }

    fn make_gradient_image(size: usize) -> Image<f32, 1> {
        let mut img = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();
        for y in 0..size {
            for x in 0..size {
                let xf = x as f32;
                let yf = y as f32;
                let v = 0.5
                    + 0.2 * (0.13 * xf).sin()
                    + 0.2 * (0.17 * yf).cos()
                    + 0.1 * (0.07 * (xf + yf)).sin();
                img.set_pixel(x, y, 0, v.clamp(0.0, 1.0)).unwrap();
            }
        }
        img
    }

    #[test]
    fn test_lk_synthetic_integer_translation() {
        let size = 64;
        let dx = 5.0;
        let dy = -3.0;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0 + dx, 32.0 + dy, 10.0);
        let pts = vec![[32.0, 32.0]];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        assert_eq!(result.status[0], 1);
        let est_dx = result.next_pts[0][0] - pts[0][0];
        let est_dy = result.next_pts[0][1] - pts[0][1];
        assert!(
            (est_dx - dx).abs() < 0.01,
            "Integer translation dx error: {} vs {}",
            est_dx,
            dx
        );
        assert!(
            (est_dy - dy).abs() < 0.01,
            "Integer translation dy error: {} vs {}",
            est_dy,
            dy
        );
    }

    #[test]
    fn test_lk_synthetic_subpixel_translation() {
        let size = 64;
        let dx = 0.4;
        let dy = -0.7;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0 + dx, 32.0 + dy, 10.0);
        let pts = vec![[32.0, 32.0]];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        assert_eq!(result.status[0], 1);
        let est_dx = result.next_pts[0][0] - pts[0][0];
        let est_dy = result.next_pts[0][1] - pts[0][1];
        assert!(
            (est_dx - dx).abs() < 0.1,
            "Subpixel dx error: {} vs {}",
            est_dx,
            dx
        );
        assert!(
            (est_dy - dy).abs() < 0.1,
            "Subpixel dy error: {} vs {}",
            est_dy,
            dy
        );
    }

    #[test]
    fn test_lk_large_motion_across_pyramid() {
        let size = 128;
        let dx = 16.0;
        let dy = -12.0;
        let img1 = make_circle_image(size, 64.0, 64.0, 15.0);
        let img2 = make_circle_image(size, 64.0 + dx, 64.0 + dy, 15.0);
        // Use a point near the circle edge (r≈9.9 from center at 45°) so the
        // 21×21 tracking window contains the circle arc in both x and y,
        // giving the structure tensor sufficient gradient energy to pass the
        // normalized min_eigen check at every pyramid level.
        let pts = vec![[71.0, 57.0]];
        let mut params = default_params();
        params.max_level = 3;

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        assert_eq!(result.status[0], 1);
        let est_dx = result.next_pts[0][0] - pts[0][0];
        let est_dy = result.next_pts[0][1] - pts[0][1];
        assert!(
            (est_dx - dx).abs() < 1.0,
            "Large motion dx error: {} vs {}",
            est_dx,
            dx
        );
        assert!(
            (est_dy - dy).abs() < 1.0,
            "Large motion dy error: {} vs {}",
            est_dy,
            dy
        );
    }

    #[test]
    fn test_lk_border_case_handling() {
        let size = 64;
        let dx = 3.0;
        let dy = 2.0;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0 + dx, 32.0 + dy, 10.0);

        // Test features near borders
        let pts = vec![[15.0, 15.0], [48.0, 48.0], [15.0, 48.0], [48.0, 15.0]];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        // At least some should succeed with clamp mode
        let successful = result.status.iter().filter(|&&s| s == 1).count();
        assert!(successful > 0, "Some border features should succeed");
    }

    #[test]
    fn test_lk_low_texture_rejection() {
        let size = 64;
        let img1 = Image::<f32, 1>::from_size_val([size, size].into(), 0.5).unwrap();
        let img2 = img1.clone();
        let pts = vec![[32.0, 32.0]];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        // Flat region should be rejected
        assert_eq!(result.status[0], 0, "Low texture should be rejected");
    }

    #[test]
    fn test_lk_initial_flow_correctness() {
        let size = 64;
        let dx = 3.0;
        let dy = 2.0;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0 + dx, 32.0 + dy, 10.0);
        let pts = vec![[32.0, 32.0]];
        let mut params = default_params();
        params.use_initial_flow = true;

        let initial_good = vec![[32.0 + 2.5, 32.0 + 1.5]];
        let result =
            calc_optical_flow_pyr_lk(&img1, &img2, &pts, Some(&initial_good), &params).unwrap();

        assert_eq!(result.status[0], 1);
        let est_dx = result.next_pts[0][0] - pts[0][0];
        let est_dy = result.next_pts[0][1] - pts[0][1];
        assert!(
            (est_dx - dx).abs() < 0.02,
            "Initial flow dx error: {} vs {}",
            est_dx,
            dx
        );
        assert!(
            (est_dy - dy).abs() < 0.02,
            "Initial flow dy error: {} vs {}",
            est_dy,
            dy
        );
    }

    #[test]
    fn test_lk_invalid_window_size() {
        let size = 64;
        let img = make_circle_image(size, 32.0, 32.0, 10.0);
        let pts = vec![[32.0, 32.0]];
        let mut params = default_params();

        // Unsupported window size
        params.win_size = 15;
        let result = calc_optical_flow_pyr_lk(&img, &img, &pts, None, &params);
        assert!(matches!(result, Err(PyrLKError::InvalidWindowSize(15))));
    }

    #[test]
    fn test_lk_initial_flow_missing() {
        let size = 64;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 33.0, 32.0, 10.0);
        let pts = vec![[32.0, 32.0]];
        let mut params = default_params();
        params.use_initial_flow = true;

        // Full entry point.
        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params);
        assert!(matches!(result, Err(PyrLKError::InitialFlowMissing)));

        // Precomputed entry point.
        let precomputed = build_lk_precomputed(&img1, &img2, params.max_level).unwrap();
        let result = calc_optical_flow_pyr_lk_with_precomputed(&precomputed, &pts, None, &params);
        assert!(matches!(result, Err(PyrLKError::InitialFlowMissing)));
    }

    #[test]
    fn test_lk_invalid_precomputed_sizes() {
        let size = 64;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0, 32.0, 10.0);
        let params = default_params();

        let mut precomputed = build_lk_precomputed(&img1, &img2, params.max_level).unwrap();

        // Corrupt the size of one of the levels
        let bad_img = make_circle_image(size + 1, 32.0, 32.0, 10.0);
        precomputed.next_pyr[1] = bad_img;

        let pts = vec![[32.0, 32.0]];
        let result = calc_optical_flow_pyr_lk_with_precomputed(&precomputed, &pts, None, &params);

        match result {
            Err(PyrLKError::InvalidPrecomputedSizes { level, .. }) => {
                assert_eq!(level, 1, "Should fail at the corrupted level");
            }
            _ => panic!("Expected InvalidPrecomputedSizes error"),
        }
    }

    #[test]
    fn test_lk_opencv_parity_comparison() {
        let size = 64;
        let dx = 4.0;
        let dy = -3.0;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0 + dx, 32.0 + dy, 10.0);
        let pts = vec![[32.0, 32.0]];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        assert_eq!(result.status[0], 1);
        let est_dx = result.next_pts[0][0] - pts[0][0];
        let est_dy = result.next_pts[0][1] - pts[0][1];

        assert!(
            (est_dx - dx).abs() < 0.1,
            "OpenCV parity: dx error = {}",
            (est_dx - dx).abs()
        );
        assert!(
            (est_dy - dy).abs() < 0.1,
            "OpenCV parity: dy error = {}",
            (est_dy - dy).abs()
        );
        assert!(
            result.error[0] < 0.1,
            "OpenCV parity: tracking error should be low"
        );
    }

    #[test]
    fn test_lk_deterministic_results() {
        let size = 64;
        let dx = 4.5;
        let dy = -2.3;
        let img1 = make_circle_image(size, 32.0, 32.0, 10.0);
        let img2 = make_circle_image(size, 32.0 + dx, 32.0 + dy, 10.0);
        let pts = vec![[32.0, 32.0], [28.0, 28.0], [36.0, 36.0]];
        let params = default_params();

        let result1 = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();
        let result2 = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        for i in 0..pts.len() {
            assert_eq!(
                result1.status[i], result2.status[i],
                "Status should be deterministic"
            );
            assert_eq!(
                result1.next_pts[i][0], result2.next_pts[i][0],
                "X coordinate should be deterministic"
            );
            assert_eq!(
                result1.next_pts[i][1], result2.next_pts[i][1],
                "Y coordinate should be deterministic"
            );
            assert_eq!(
                result1.error[i], result2.error[i],
                "Error should be deterministic"
            );
        }
    }

    #[test]
    fn test_lk_zero_motion() {
        let size = 64;
        let img = make_circle_image(size, 32.0, 32.0, 10.0);
        let pts = vec![[32.0, 32.0], [28.0, 28.0], [36.0, 36.0]];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img, &img, &pts, None, &params).unwrap();

        for (i, pt) in pts.iter().enumerate() {
            assert_eq!(result.status[i], 1);
            let est_dx = result.next_pts[i][0] - pt[0];
            let est_dy = result.next_pts[i][1] - pt[1];
            assert!(
                est_dx.abs() < 0.1,
                "Zero motion: dx should be near 0, got {}",
                est_dx
            );
            assert!(
                est_dy.abs() < 0.1,
                "Zero motion: dy should be near 0, got {}",
                est_dy
            );
        }
    }

    #[test]
    fn test_lk_multiple_features() {
        let size = 128;
        let dx = 3.0;
        let dy = -2.0;
        let img1 = make_gradient_image(size);
        let mut img2 = Image::<f32, 1>::from_size_val([size, size].into(), 0.0).unwrap();

        // Shift image
        for y in 0..size {
            for x in 0..size {
                let src_x = (x as i32 - dx as i32).max(0).min(size as i32 - 1) as usize;
                let src_y = (y as i32 - dy as i32).max(0).min(size as i32 - 1) as usize;
                let val = *img1.get([src_y, src_x, 0]).unwrap();
                img2.set_pixel(x, y, 0, val).unwrap();
            }
        }

        let pts = vec![
            [20.0, 20.0],
            [40.0, 40.0],
            [60.0, 60.0],
            [80.0, 80.0],
            [100.0, 100.0],
        ];
        let params = default_params();

        let result = calc_optical_flow_pyr_lk(&img1, &img2, &pts, None, &params).unwrap();

        let successful_tracks = result.status.iter().filter(|&&s| s == 1).count();
        assert!(
            successful_tracks >= 3,
            "At least 3 features should be tracked successfully"
        );
    }
}

#[cfg(test)]
mod max_level_tests {
    use super::*;

    /// Regression: `max_level + 1` overflowed (capacity overflow panic) for
    /// huge `max_level`; it is now rejected with a typed error.
    #[test]
    fn huge_max_level_is_rejected() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 16,
            height: 16,
        };
        let a = Image::<f32, 1>::from_size_val(size, 0.0)?;
        let b = Image::<f32, 1>::from_size_val(size, 0.0)?;
        assert!(matches!(
            build_lk_precomputed(&a, &b, usize::MAX),
            Err(PyrLKError::InvalidMaxLevel { .. })
        ));
        let pre = build_lk_precomputed(&a, &b, 2).map_err(|_| ImageError::CastError)?;
        let params = PyrLKParams {
            max_level: usize::MAX,
            ..Default::default()
        };
        assert!(matches!(
            calc_optical_flow_pyr_lk_with_precomputed(&pre, &[[4.0, 4.0]], None, &params),
            Err(PyrLKError::InvalidMaxLevel { .. })
        ));
        Ok(())
    }
}

#[cfg(test)]
mod pyramid_tests {
    use super::*;

    pub(super) fn texture(
        w: usize,
        h: usize,
        sx: f32,
        sy: f32,
    ) -> Result<Image<f32, 1>, PyrLKError> {
        let data = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - sx, (i / w) as f32 - sy);
                ((0.21 * x + 0.13 * y).sin() * 60.0 + (0.07 * x - 0.17 * y).cos() * 40.0) + 128.0
            })
            .collect();
        Ok(Image::new(
            ImageSize {
                width: w,
                height: h,
            },
            data,
        )?)
    }

    /// Levels, x gradients, y gradients.
    type Levels3 = (Vec<Image<f32, 1>>, Vec<Image<f32, 1>>, Vec<Image<f32, 1>>);

    /// The pyramid build `build_lk_precomputed` had before `LkPyramid`.
    pub(super) fn reference_build(
        img: &Image<f32, 1>,
        max_level: usize,
    ) -> Result<Levels3, PyrLKError> {
        let mut pyr = vec![img.clone()];
        for l in 1..=max_level {
            let src = &pyr[l - 1];
            let size = ImageSize {
                width: src.width().div_ceil(2),
                height: src.height().div_ceil(2),
            };
            let mut down = Image::from_size_val(size, 0.0f32)?;
            pyrdown_f32(src, &mut down)?;
            pyr.push(down);
        }
        let (mut gx, mut gy) = (Vec::new(), Vec::new());
        for img in &pyr {
            let mut ix = Image::from_size_val(img.size(), 0.0f32)?;
            let mut iy = Image::from_size_val(img.size(), 0.0f32)?;
            scharr_spatial_gradient_float(img, &mut ix, &mut iy)?;
            gx.push(ix);
            gy.push(iy);
        }
        Ok((pyr, gx, gy))
    }

    pub(super) fn bits(levels: &[Image<f32, 1>]) -> Vec<Vec<u32>> {
        levels
            .iter()
            .map(|l| l.as_slice().iter().map(|v| v.to_bits()).collect())
            .collect()
    }

    pub(super) fn assert_same_result(a: &PyrLKResult, b: &PyrLKResult) {
        assert_eq!(a.status, b.status);
        let pb = |p: &[[f32; 2]]| -> Vec<[u32; 2]> {
            p.iter().map(|q| [q[0].to_bits(), q[1].to_bits()]).collect()
        };
        assert_eq!(pb(&a.next_pts), pb(&b.next_pts));
        let eb = |e: &[f32]| -> Vec<u32> { e.iter().map(|v| v.to_bits()).collect() };
        assert_eq!(eb(&a.error), eb(&b.error));
    }

    /// Levels and gradients equal the pre-`LkPyramid` build bit for bit,
    /// including odd sizes and levels that shrink to a pixel.
    #[test]
    fn pyramid_matches_reference_build() -> Result<(), PyrLKError> {
        for (w, h, max_level) in [(96, 72, 3), (97, 61, 4), (13, 7, 5), (1, 1, 2)] {
            let img = texture(w, h, 0.0, 0.0)?;
            let (pyr, gx, gy) = reference_build(&img, max_level)?;
            let mut p = build_lk_pyramid(&img, max_level)?;
            assert!(!p.has_gradients());
            p.compute_gradients()?;
            assert_eq!(p.num_levels(), max_level + 1);
            assert_eq!(p.size(), img.size());
            assert_eq!(bits(p.levels()), bits(&pyr), "{w}x{h}");
            assert_eq!(bits(&p.grad_x), bits(&gx), "{w}x{h}");
            assert_eq!(bits(&p.grad_y), bits(&gy), "{w}x{h}");
        }
        Ok(())
    }

    /// Flow from two prebuilt pyramids equals the one-call path bit for bit,
    /// with and without an initial guess, for interior and border points.
    #[test]
    fn flow_with_pyramids_matches_one_call() -> Result<(), PyrLKError> {
        let a = texture(160, 120, 0.0, 0.0)?;
        let b = texture(160, 120, 2.6, -1.7)?;
        let pts: Vec<[f32; 2]> = (0..40)
            .map(|i| [(i * 37 % 160) as f32 + 0.3, (i * 23 % 120) as f32 + 0.6])
            .collect();
        let guess: Vec<[f32; 2]> = pts.iter().map(|p| [p[0] + 2.0, p[1] - 1.5]).collect();
        for use_initial_flow in [false, true] {
            let params = PyrLKParams {
                use_initial_flow,
                ..PyrLKParams::default()
            };
            let one_call = calc_optical_flow_pyr_lk(&a, &b, &pts, Some(&guess), &params)?;
            let mut prev = build_lk_pyramid(&a, params.max_level)?;
            prev.compute_gradients()?;
            let next = build_lk_pyramid(&b, params.max_level)?;
            let split =
                calc_optical_flow_pyr_lk_with_pyramids(&prev, &next, &pts, Some(&guess), &params)?;
            assert_same_result(&one_call, &split);
            assert!(split.status.contains(&1));
        }
        Ok(())
    }

    /// Pyramids built taller than `params.max_level + 1` track on their
    /// first levels with the one-call result for that `max_level`, as
    /// kornia-slam's prediction path needs.
    #[test]
    fn taller_pyramids_track_with_fewer_levels() -> Result<(), PyrLKError> {
        let a = texture(160, 120, 0.0, 0.0)?;
        let b = texture(160, 120, 2.6, -1.7)?;
        let pts: Vec<[f32; 2]> = (0..40)
            .map(|i| [(i * 37 % 160) as f32 + 0.3, (i * 23 % 120) as f32 + 0.6])
            .collect();
        let mut prev = build_lk_pyramid(&a, 3)?;
        prev.compute_gradients()?;
        let next = build_lk_pyramid(&b, 3)?;
        for max_level in 0..=3 {
            let params = PyrLKParams {
                max_level,
                ..PyrLKParams::default()
            };
            let one_call = calc_optical_flow_pyr_lk(&a, &b, &pts, None, &params)?;
            let split = calc_optical_flow_pyr_lk_with_pyramids(&prev, &next, &pts, None, &params)?;
            assert_same_result(&one_call, &split);
            assert!(split.status.contains(&1));
        }
        Ok(())
    }

    /// A tracker's sequence: the next pyramid of one call, after
    /// `compute_gradients`, is the previous pyramid of the next call, and a
    /// spare is rebuilt in place; every step matches the one-call path.
    #[test]
    fn rolling_pyramids_match_one_call() -> Result<(), PyrLKError> {
        let params = PyrLKParams::default();
        let frames: Vec<_> = (0..4)
            .map(|k| texture(128, 96, 1.3 * k as f32, -0.8 * k as f32))
            .collect::<Result<_, _>>()?;
        let pts = [[40.0, 30.0], [80.5, 50.25], [100.0, 70.0]];
        let mut prev = build_lk_pyramid(&frames[0], params.max_level)?;
        let mut spare = build_lk_pyramid(&frames[0], params.max_level)?;
        for k in 1..frames.len() {
            prev.compute_gradients()?;
            let level0 = spare.levels()[0].as_slice().as_ptr();
            spare.rebuild(&frames[k], params.max_level)?;
            assert_eq!(
                spare.levels()[0].as_slice().as_ptr(),
                level0,
                "buffers reused"
            );
            let split = calc_optical_flow_pyr_lk_with_pyramids(&prev, &spare, &pts, None, &params)?;
            let one_call =
                calc_optical_flow_pyr_lk(&frames[k - 1], &frames[k], &pts, None, &params)?;
            assert_same_result(&one_call, &split);
            std::mem::swap(&mut prev, &mut spare);
        }
        Ok(())
    }

    /// A rebuild to another size or level count reallocates and still equals
    /// a fresh build.
    #[test]
    fn rebuild_to_new_geometry_matches_fresh() -> Result<(), PyrLKError> {
        let mut p = build_lk_pyramid(&texture(64, 48, 0.0, 0.0)?, 3)?;
        p.compute_gradients()?;
        for (w, h, max_level) in [(80, 60, 3), (80, 60, 1), (33, 21, 2)] {
            let img = texture(w, h, 0.5, 0.25)?;
            p.rebuild(&img, max_level)?;
            assert!(!p.has_gradients());
            p.compute_gradients()?;
            let mut fresh = build_lk_pyramid(&img, max_level)?;
            fresh.compute_gradients()?;
            assert_eq!(bits(p.levels()), bits(fresh.levels()));
            assert_eq!(bits(&p.grad_x), bits(&fresh.grad_x));
            assert_eq!(bits(&p.grad_y), bits(&fresh.grad_y));
        }
        Ok(())
    }

    /// A `prev` pyramid without gradients, a level-count mismatch and a size
    /// mismatch are rejected with the existing error variants.
    #[test]
    fn pyramid_flow_rejects_bad_inputs() -> Result<(), PyrLKError> {
        let params = PyrLKParams::default();
        let a = texture(64, 48, 0.0, 0.0)?;
        let prev = build_lk_pyramid(&a, params.max_level)?;
        let next = build_lk_pyramid(&a, params.max_level)?;
        let pts = [[32.0, 24.0]];
        assert!(matches!(
            calc_optical_flow_pyr_lk_with_pyramids(&prev, &next, &pts, None, &params),
            Err(PyrLKError::InvalidPrecomputedLevels {
                grad_x_levels: 0,
                ..
            })
        ));
        let mut prev = prev;
        prev.compute_gradients()?;
        let short = build_lk_pyramid(&a, params.max_level - 1)?;
        assert!(matches!(
            calc_optical_flow_pyr_lk_with_pyramids(&prev, &short, &pts, None, &params),
            Err(PyrLKError::InvalidPrecomputedLevels { .. })
        ));
        let other = build_lk_pyramid(&texture(66, 48, 0.0, 0.0)?, params.max_level)?;
        assert!(matches!(
            calc_optical_flow_pyr_lk_with_pyramids(&prev, &other, &pts, None, &params),
            Err(PyrLKError::InvalidPrecomputedSizes { level: 0, .. })
        ));
        assert!(matches!(
            build_lk_pyramid(&a, PYR_LK_MAX_LEVEL + 1),
            Err(PyrLKError::InvalidMaxLevel { .. })
        ));
        Ok(())
    }
}
