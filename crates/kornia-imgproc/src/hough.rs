//! Standard Hough transform for straight lines.
//!
//! A line is written in normal form `rho = x·cos(theta) + y·sin(theta)`, where
//! `(x, y)` is a pixel position (column, row) with the origin at the top-left
//! pixel, `theta` is the angle of the line's normal, measured from the x axis
//! towards the y axis, and `rho` is the signed distance from the origin to the
//! line.
//!
//! [`hough_lines`] lets every non-zero pixel of an edge map vote for the lines
//! through it on a grid of angles and distances, then reports the grid cells
//! with more than `threshold` votes that are local maxima of the vote count.
//! [`HoughLinesExecutor`] does the same and keeps its buffers between calls.
//!
//! * **Angles**: `theta_n = min_theta + n·theta_step` for `n` in `0..N`, with
//!   `N = floor((max_theta - min_theta) / theta_step) + 1`. When `N > 1` and
//!   `(N - 1)·theta_step` is within half a step of `pi`, the last angle is
//!   dropped, since it describes the same lines as the first one. The angle of
//!   each table entry is accumulated in `f32`
//!   (`theta_{n+1} = theta_n + theta_step`) and its sine and cosine are
//!   evaluated in `f64`, scaled by `1 / rho_step` and stored as `f32`.
//! * **Distances**: `N_rho = round_half_even((2·(width + height) + 1) / rho_step)`
//!   bins, computed in `f32`. A pixel votes for bin
//!   `round_half_even(x·cos_n + y·sin_n) + (N_rho - 1) / 2` (integer
//!   division), with the products and their sum taken in `f32`.
//! * **Local maxima**: the vote count `v` of a cell must be strictly greater
//!   than the cells before it along both axes (smaller distance, smaller angle)
//!   and at least equal to the cells after it, so a run of equal counts along
//!   either axis gives one line. The accumulator has a one-cell border on every
//!   side; cells outside the grid count as zero unless a vote landed in them.
//! * **Order**: by votes, descending; equal votes by angle index, then by
//!   distance index, ascending. The result does not depend on the number of
//!   threads.

use crate::connected_components::next_nonzero;
use crate::parallel::prelude::*;
use kornia_image::{Image, ImageError};

/// Largest magnitude [`round_small`] rounds exactly: `2^22`.
const ROUND_SMALL_MAX: f32 = 4_194_304.0;

/// Least number of votes (points × angles) worth a rayon task of its own:
/// smaller inputs vote on fewer threads, down to the calling one.
const MIN_TASK_VOTES: usize = 1 << 15;

/// A straight line `rho = x·cos(theta) + y·sin(theta)` found by [`hough_lines`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoughLine {
    /// Signed distance from the origin (the top-left pixel) to the line, in
    /// pixels: a multiple of `rho_step`.
    pub rho: f32,
    /// Angle of the line's normal in radians, measured from the x axis
    /// (columns) towards the y axis (rows): `min_theta` plus a multiple of
    /// `theta_step`. A horizontal line has `theta = pi/2`, a vertical one
    /// `theta = 0`.
    pub theta: f32,
    /// Number of edge pixels that voted for this line.
    pub votes: u32,
}

/// Error returned by [`hough_lines`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HoughError {
    /// A grid step (`rho_step` or `theta_step`) is not a finite positive number.
    #[error("invalid Hough step `{name}` = {value}: must be finite and greater than zero")]
    InvalidStep {
        /// Name of the offending argument.
        name: &'static str,
        /// The value that was passed.
        value: f32,
    },
    /// The angle range has a non-finite bound, or `min_theta > max_theta`.
    #[error(
        "invalid Hough angle range [{min_theta}, {max_theta}]: bounds must be finite \
         and min_theta <= max_theta"
    )]
    InvalidAngleRange {
        /// Lower bound of the range, in radians.
        min_theta: f64,
        /// Upper bound of the range, in radians.
        max_theta: f64,
    },
    /// The vote accumulator for these steps and this image size cannot be
    /// allocated.
    #[error("Hough accumulator of {angles} angles by {distances} distances cannot be allocated")]
    AccumulatorTooLarge {
        /// Number of angles in the grid (saturated at `usize::MAX`).
        angles: usize,
        /// Number of distances in the grid (saturated at `usize::MAX`).
        distances: usize,
    },
    /// The image cannot be read on the host.
    #[error(transparent)]
    Image(#[from] ImageError),
}

/// Finds straight lines in an edge map with the standard Hough transform.
///
/// Every non-zero pixel of `src` votes for the lines through it; the lines
/// are the local maxima of the vote count that have more than `threshold`
/// votes. See the [module documentation](self) for the exact grid, voting and
/// ordering rules. Each call allocates its buffers; [`HoughLinesExecutor`]
/// keeps them between calls.
///
/// # Arguments
///
/// * `src` - Edge map; any non-zero pixel is an edge pixel (for example the
///   output of [`crate::canny::canny`]).
/// * `rho_step` - Distance step of the grid, in pixels.
/// * `theta_step` - Angle step of the grid, in radians.
/// * `threshold` - A line needs more than this many votes.
/// * `min_theta` - Smallest angle of the grid, in radians (`0.0` for all lines).
/// * `max_theta` - Largest angle of the grid, in radians (`std::f64::consts::PI`
///   for all lines).
/// * `lines` - Cleared, then filled with the lines found, strongest first.
///
/// # Returns
///
/// `Ok(())` with the lines in `lines`. An empty image gives no lines.
///
/// # Errors
///
/// * [`HoughError::InvalidStep`] if `rho_step` or `theta_step` is not finite
///   or not greater than zero.
/// * [`HoughError::InvalidAngleRange`] if `min_theta` or `max_theta` is not
///   finite, or `min_theta > max_theta`.
/// * [`HoughError::AccumulatorTooLarge`] if the vote accumulator cannot be
///   allocated (very small steps or a very wide angle range).
/// * [`HoughError::Image`] with [`ImageError::UnsupportedDevice`] if `src` is
///   not readable on the host.
///
/// `lines` is empty after an error.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::hough::hough_lines;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // A 64x48 edge map with one horizontal line on row 10.
/// let size = ImageSize { width: 64, height: 48 };
/// let data = (0..64 * 48).map(|i| if i / 64 == 10 { 255 } else { 0 }).collect();
/// let edges = Image::<u8, 1>::new(size, data)?;
///
/// let mut lines = Vec::new();
/// let theta_step = std::f32::consts::PI / 180.0;
/// hough_lines(&edges, 1.0, theta_step, 32, 0.0, std::f64::consts::PI, &mut lines)?;
///
/// let strongest = lines[0];
/// assert_eq!(strongest.rho, 10.0);
/// assert!((strongest.theta - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
/// assert_eq!(strongest.votes, 64);
/// # Ok(())
/// # }
/// ```
pub fn hough_lines(
    src: &Image<u8, 1>,
    rho_step: f32,
    theta_step: f32,
    threshold: u32,
    min_theta: f64,
    max_theta: f64,
    lines: &mut Vec<HoughLine>,
) -> Result<(), HoughError> {
    HoughLinesExecutor::new().hough_lines(
        src, rho_step, theta_step, threshold, min_theta, max_theta, lines,
    )
}

/// [`hough_lines`] with buffers kept between calls.
///
/// The vote accumulator, the edge point list, the angle table and the list of
/// local maxima keep their capacity, so a loop over same-sized images with the
/// same grid allocates nothing after the first call (but for `lines` growing).
/// Use one executor per thread.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::hough::HoughLinesExecutor;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let size = ImageSize { width: 64, height: 48 };
/// let theta_step = std::f32::consts::PI / 180.0;
/// let mut executor = HoughLinesExecutor::new();
/// let mut lines = Vec::new();
/// for row in [10, 20] {
///     let data = (0..64 * 48).map(|i| if i / 64 == row { 255 } else { 0 }).collect();
///     let edges = Image::<u8, 1>::new(size, data)?;
///     executor.hough_lines(&edges, 1.0, theta_step, 32, 0.0, std::f64::consts::PI, &mut lines)?;
///     assert_eq!(lines[0].rho, row as f32);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Default)]
pub struct HoughLinesExecutor {
    accum: Vec<u32>,
    points: Vec<[f32; 2]>,
    trig: Vec<[f32; 2]>,
    peaks: Vec<Peak>,
}

// Show the buffer capacities, not their contents.
impl std::fmt::Debug for HoughLinesExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HoughLinesExecutor")
            .field("accum_capacity", &self.accum.capacity())
            .field("points_capacity", &self.points.capacity())
            .finish_non_exhaustive()
    }
}

impl HoughLinesExecutor {
    /// An executor with empty buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Finds straight lines in `src` exactly as [`hough_lines`] does, with the
    /// same arguments, reusing this executor's buffers.
    ///
    /// # Errors
    ///
    /// The errors of [`hough_lines`]; `lines` is empty after an error.
    // The arguments of `hough_lines`, plus the executor.
    #[allow(clippy::too_many_arguments)]
    pub fn hough_lines(
        &mut self,
        src: &Image<u8, 1>,
        rho_step: f32,
        theta_step: f32,
        threshold: u32,
        min_theta: f64,
        max_theta: f64,
        lines: &mut Vec<HoughLine>,
    ) -> Result<(), HoughError> {
        lines.clear();
        for (name, value) in [("rho_step", rho_step), ("theta_step", theta_step)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(HoughError::InvalidStep { name, value });
            }
        }
        if !(min_theta.is_finite() && max_theta.is_finite() && min_theta <= max_theta) {
            return Err(HoughError::InvalidAngleRange {
                min_theta,
                max_theta,
            });
        }
        if !src.storage.domain().is_host_accessible() {
            return Err(ImageError::UnsupportedDevice.into());
        }
        let (width, height) = (src.cols(), src.rows());
        if width == 0 || height == 0 {
            return Ok(());
        }

        let grid = Grid::new(width, height, rho_step, theta_step, min_theta, max_theta)?;
        if grid.num_rho == 0 {
            // No distance bin, so no line (only for a step larger than the image).
            return Ok(());
        }
        grid.reset_accumulator(&mut self.accum)?;
        edge_points(src.as_slice(), width, &mut self.points);
        grid.trig_table(rho_step, theta_step, min_theta, &mut self.trig);
        vote(&mut self.accum, &grid, &self.trig, &self.points);

        local_maxima(&self.accum, &grid, threshold, &mut self.peaks);
        // Votes descending, then grid position (angle-major) ascending: a total
        // order, so the unstable sort is deterministic.
        self.peaks
            .sort_unstable_by(|a, b| b.votes.cmp(&a.votes).then((a.n, a.r).cmp(&(b.n, b.r))));

        let half = grid.half_rho();
        let theta0 = min_theta as f32;
        lines.extend(self.peaks.iter().map(|p| HoughLine {
            rho: (p.r as i64 - half) as f32 * rho_step,
            theta: theta0 + p.n as f32 * theta_step,
            votes: p.votes,
        }));
        Ok(())
    }
}

/// Sizes of the angle-by-distance vote grid.
struct Grid {
    /// Number of angles, `N`.
    num_theta: usize,
    /// Number of distance bins, `N_rho`.
    num_rho: usize,
}

impl Grid {
    fn new(
        width: usize,
        height: usize,
        rho_step: f32,
        theta_step: f32,
        min_theta: f64,
        max_theta: f64,
    ) -> Result<Self, HoughError> {
        let step = f64::from(theta_step);
        // `as` saturates, so a huge count becomes `usize::MAX` and fails the
        // allocation check below instead of wrapping.
        let mut num_theta = (((max_theta - min_theta) / step).floor() as usize).saturating_add(1);
        if num_theta > 1
            && (std::f64::consts::PI - (num_theta - 1) as f64 * step).abs() < step / 2.0
        {
            num_theta -= 1;
        }
        let span = 2 * (width + height) + 1;
        let num_rho = (span as f32 / rho_step).round_ties_even();
        let num_rho = if num_rho.is_finite() {
            num_rho as usize
        } else {
            usize::MAX
        };
        let grid = Self { num_theta, num_rho };
        grid.cells().ok_or_else(|| grid.too_large())?;
        Ok(grid)
    }

    fn too_large(&self) -> HoughError {
        HoughError::AccumulatorTooLarge {
            angles: self.num_theta,
            distances: self.num_rho,
        }
    }

    /// Row length of the accumulator: the distance bins plus a border cell on
    /// each side.
    fn cols(&self) -> usize {
        self.num_rho + 2
    }

    /// Cell count of the accumulator, with a border row and column on every
    /// side, or `None` if it overflows `usize`.
    fn cells(&self) -> Option<usize> {
        let rows = self.num_theta.checked_add(2)?;
        let cols = self.num_rho.checked_add(2)?;
        rows.checked_mul(cols)
    }

    /// `(N_rho - 1) / 2`: the bin of distance zero. `num_rho >= 1` here, and the
    /// allocation check bounds it far below `i64::MAX`.
    fn half_rho(&self) -> i64 {
        (self.num_rho as i64 - 1) / 2
    }

    /// Resizes `accum` to the grid and zeroes it, keeping its capacity, or
    /// returns [`HoughError::AccumulatorTooLarge`] if it cannot be allocated.
    fn reset_accumulator(&self, accum: &mut Vec<u32>) -> Result<(), HoughError> {
        let cells = self.cells().ok_or_else(|| self.too_large())?;
        accum.clear();
        accum
            .try_reserve_exact(cells)
            .map_err(|_| self.too_large())?;
        accum.resize(cells, 0);
        Ok(())
    }

    /// Fills `trig` with `(cos(theta_n) / rho_step, sin(theta_n) / rho_step)`
    /// for every angle of the grid.
    fn trig_table(&self, rho_step: f32, theta_step: f32, min_theta: f64, trig: &mut Vec<[f32; 2]>) {
        let inv_rho = f64::from(1.0f32 / rho_step);
        let mut angle = min_theta as f32;
        trig.clear();
        trig.extend((0..self.num_theta).map(|_| {
            let a = f64::from(angle);
            angle += theta_step;
            [(a.cos() * inv_rho) as f32, (a.sin() * inv_rho) as f32]
        }));
    }
}

/// Fills `points` with the coordinates `[x, y]` of the non-zero pixels, in
/// row-major order.
fn edge_points(pixels: &[u8], width: usize, points: &mut Vec<[f32; 2]>) {
    points.clear();
    for (y, row) in pixels.chunks_exact(width).enumerate() {
        let mut x = next_nonzero(row, 0);
        while x < width {
            points.push([x as f32, y as f32]);
            x = next_nonzero(row, x + 1);
        }
    }
}

/// Adds the vote of every edge point to the accumulator, one angle row per
/// task: rows are disjoint, so the counts do not depend on the thread count.
fn vote(accum: &mut [u32], grid: &Grid, trig: &[[f32; 2]], points: &[[f32; 2]]) {
    // Column of distance zero: `(N_rho - 1) / 2`, plus the border column.
    let shift = grid.half_rho() + 1;
    // A vote `x·cos_n + y·sin_n` is at most `(width + height) / rho_step`,
    // about `N_rho / 2`, so a grid this narrow keeps every vote in
    // `round_small`'s range.
    let small = grid.num_rho <= ROUND_SMALL_MAX as usize;
    let rows_per_task = (MIN_TASK_VOTES / points.len().max(1)).max(1);
    accum
        .par_chunks_mut(grid.cols())
        .skip(1)
        .take(grid.num_theta)
        .zip(trig.par_iter())
        .with_min_len(rows_per_task)
        .for_each(|(row, &[cos_n, sin_n])| {
            if small {
                vote_row(row, points, cos_n, sin_n, shift, round_small);
            } else {
                vote_row(row, points, cos_n, sin_n, shift, f32::round_ties_even);
            }
        });
}

/// The value of [`f32::round_ties_even`] for `|v| <= ROUND_SMALL_MAX` (a zero
/// result is always `+0.0`), in two additions: `v + 1.5·2^23` lies in
/// `[2^23, 2^24]`, where `f32` values are spaced exactly one apart, so the
/// addition itself rounds to the nearest integer, ties to even (`1.5·2^23` is
/// even). On targets without a rounding instruction, such as baseline x86-64,
/// `round_ties_even` is a library call.
#[inline(always)]
fn round_small(v: f32) -> f32 {
    const MAGIC: f32 = 12_582_912.0;
    (v + MAGIC) - MAGIC
}

/// Votes of all points for one angle.
#[inline(always)]
fn vote_row(
    row: &mut [u32],
    points: &[[f32; 2]],
    cos_n: f32,
    sin_n: f32,
    shift: i64,
    round: impl Fn(f32) -> f32,
) {
    for &[x, y] in points {
        let col = round(x * cos_n + y * sin_n) as i64 + shift;
        // A pixel is never farther than `width + height` from the origin, so
        // its vote lands inside the row (border cells included); `get_mut`
        // only keeps a violated bound from panicking.
        if let Some(cell) = usize::try_from(col).ok().and_then(|c| row.get_mut(c)) {
            *cell = cell.saturating_add(1);
        }
    }
}

/// A local maximum of the accumulator.
struct Peak {
    votes: u32,
    /// Angle index, `0..N`.
    n: usize,
    /// Distance bin, `0..N_rho`.
    r: usize,
}

/// Fills `peaks` with the cells that have more than `threshold` votes, are
/// strictly greater than the previous cell and at least equal to the next one,
/// along both axes.
fn local_maxima(accum: &[u32], grid: &Grid, threshold: u32, peaks: &mut Vec<Peak>) {
    let cols = grid.cols();
    peaks.clear();
    for n in 0..grid.num_theta {
        let above = &accum[n * cols..(n + 1) * cols];
        let row = &accum[(n + 1) * cols..(n + 2) * cols];
        let below = &accum[(n + 2) * cols..(n + 3) * cols];
        for c in 1..=grid.num_rho {
            let v = row[c];
            if v > threshold && v > row[c - 1] && v >= row[c + 1] && v > above[c] && v >= below[c] {
                peaks.push(Peak {
                    votes: v,
                    n,
                    r: c - 1,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::ImageSize;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    const DEG: f32 = PI / 180.0;
    const PI64: f64 = std::f64::consts::PI;

    fn edge_map(w: usize, h: usize, on: impl Fn(usize, usize) -> bool) -> Image<u8, 1> {
        let data = (0..w * h)
            .map(|i| if on(i % w, i / w) { 255 } else { 0 })
            .collect();
        Image::new(
            ImageSize {
                width: w,
                height: h,
            },
            data,
        )
        .unwrap()
    }

    fn lines_of(
        src: &Image<u8, 1>,
        rho_step: f32,
        theta_step: f32,
        threshold: u32,
    ) -> Result<Vec<HoughLine>, HoughError> {
        let mut lines = Vec::new();
        hough_lines(src, rho_step, theta_step, threshold, 0.0, PI64, &mut lines)?;
        Ok(lines)
    }

    #[test]
    fn no_edges_no_lines() -> Result<(), HoughError> {
        let zeros = edge_map(40, 30, |_, _| false);
        assert!(lines_of(&zeros, 1.0, DEG, 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn empty_image_no_lines() -> Result<(), HoughError> {
        for (w, h) in [(0, 0), (0, 5), (5, 0)] {
            let empty = edge_map(w, h, |_, _| true);
            assert!(lines_of(&empty, 1.0, DEG, 0)?.is_empty());
        }
        Ok(())
    }

    #[test]
    fn horizontal_line() -> Result<(), HoughError> {
        let src = edge_map(64, 48, |_, y| y == 10);
        let lines = lines_of(&src, 1.0, DEG, 32)?;
        assert_eq!(lines[0].rho, 10.0);
        assert!((lines[0].theta - FRAC_PI_2).abs() < 1e-6);
        assert_eq!(lines[0].votes, 64);
        Ok(())
    }

    #[test]
    fn vertical_line() -> Result<(), HoughError> {
        let src = edge_map(64, 48, |x, _| x == 20);
        let lines = lines_of(&src, 1.0, DEG, 32)?;
        assert_eq!(lines[0].rho, 20.0);
        assert_eq!(lines[0].theta, 0.0);
        assert_eq!(lines[0].votes, 48);
        Ok(())
    }

    #[test]
    fn diagonal_line() -> Result<(), HoughError> {
        // x + y = 40: normal at 45 degrees, rho = 40 / sqrt(2) = 28.28.
        let src = edge_map(64, 48, |x, y| x + y == 40);
        let lines = lines_of(&src, 1.0, DEG, 20)?;
        assert!((lines[0].theta - FRAC_PI_4).abs() < 1e-6);
        assert_eq!(lines[0].rho, 28.0);
        assert_eq!(lines[0].votes, 41);
        Ok(())
    }

    #[test]
    fn line_on_the_negative_side() -> Result<(), HoughError> {
        // x - y = 20, i.e. y = x - 20: normal at 135 degrees, rho = -20 / sqrt(2).
        let src = edge_map(64, 48, |x, y| x == y + 20);
        let lines = lines_of(&src, 1.0, DEG, 20)?;
        assert!((lines[0].theta - 3.0 * FRAC_PI_4).abs() < 1e-5);
        assert_eq!(lines[0].rho, -14.0);
        Ok(())
    }

    #[test]
    fn threshold_is_exclusive() -> Result<(), HoughError> {
        let src = edge_map(30, 20, |_, y| y == 5);
        assert!(lines_of(&src, 1.0, DEG, 30)?.is_empty());
        let lines = lines_of(&src, 1.0, DEG, 29)?;
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].votes, 30);
        Ok(())
    }

    #[test]
    fn sorted_by_votes() -> Result<(), HoughError> {
        let src = edge_map(80, 60, |x, y| y == 7 || (x == 50 && y < 40) || x + y == 70);
        let lines = lines_of(&src, 1.0, DEG, 10)?;
        assert!(lines.len() >= 3);
        assert!(lines.windows(2).all(|p| p[0].votes >= p[1].votes));
        Ok(())
    }

    #[test]
    fn angle_range_limits_theta() -> Result<(), HoughError> {
        let src = edge_map(64, 48, |x, y| y == 10 || x == 20);
        let mut lines = Vec::new();
        // Only angles near horizontal lines: the vertical one is not reported.
        let (lo, hi) = (f64::from(FRAC_PI_4), f64::from(3.0 * FRAC_PI_4));
        hough_lines(&src, 1.0, DEG, 30, lo, hi, &mut lines)?;
        assert!(!lines.is_empty());
        for l in &lines {
            assert!(l.theta >= FRAC_PI_4 && l.theta <= 3.0 * FRAC_PI_4 + 1e-6);
        }
        assert!((lines[0].theta - FRAC_PI_2).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn rho_step_scales_distance() -> Result<(), HoughError> {
        let src = edge_map(64, 48, |_, y| y == 22);
        let half = lines_of(&src, 0.5, DEG, 32)?;
        assert_eq!(half[0].rho, 22.0);
        let two = lines_of(&src, 2.0, DEG, 32)?;
        assert_eq!(two[0].rho, 22.0);
        // Row 21 at a step of 2 is bin 10.5, which rounds half to even.
        let src = edge_map(64, 48, |_, y| y == 21);
        assert_eq!(lines_of(&src, 2.0, DEG, 32)?[0].rho, 20.0);
        Ok(())
    }

    #[test]
    fn last_angle_dropped_near_pi() {
        // 180 one-degree steps reach pi, which repeats theta = 0.
        let g = Grid::new(10, 10, 1.0, DEG, 0.0, PI64).unwrap();
        assert_eq!(g.num_theta, 180);
        // A range that stops short of pi keeps every angle.
        let g = Grid::new(10, 10, 1.0, DEG, 0.0, PI64 / 2.0).unwrap();
        assert_eq!(g.num_theta, 91);
    }

    #[test]
    fn output_is_cleared() -> Result<(), HoughError> {
        let src = edge_map(30, 20, |_, y| y == 5);
        let mut lines = vec![
            HoughLine {
                rho: 1.0,
                theta: 1.0,
                votes: 1,
            };
            3
        ];
        hough_lines(&src, 1.0, DEG, 1000, 0.0, PI64, &mut lines)?;
        assert!(lines.is_empty());
        lines.push(HoughLine {
            rho: 1.0,
            theta: 1.0,
            votes: 1,
        });
        assert!(hough_lines(&src, 0.0, DEG, 0, 0.0, PI64, &mut lines).is_err());
        assert!(lines.is_empty());
        Ok(())
    }

    #[test]
    fn invalid_steps_rejected() {
        let src = edge_map(8, 8, |x, _| x == 3);
        let mut lines = Vec::new();
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let err = hough_lines(&src, bad, DEG, 0, 0.0, PI64, &mut lines);
            assert!(matches!(
                err,
                Err(HoughError::InvalidStep {
                    name: "rho_step",
                    ..
                })
            ));
            let err = hough_lines(&src, 1.0, bad, 0, 0.0, PI64, &mut lines);
            assert!(matches!(
                err,
                Err(HoughError::InvalidStep {
                    name: "theta_step",
                    ..
                })
            ));
        }
    }

    #[test]
    fn invalid_angle_range_rejected() {
        let src = edge_map(8, 8, |x, _| x == 3);
        let mut lines = Vec::new();
        for (lo, hi) in [
            (1.0, 0.5),
            (f64::NAN, 1.0),
            (0.0, f64::NAN),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 0.0),
        ] {
            let err = hough_lines(&src, 1.0, DEG, 0, lo, hi, &mut lines);
            assert!(matches!(err, Err(HoughError::InvalidAngleRange { .. })));
        }
        // An empty range is fine: one angle.
        assert!(hough_lines(&src, 1.0, DEG, 0, 0.3, 0.3, &mut lines).is_ok());
    }

    #[test]
    fn huge_grid_rejected() {
        let src = edge_map(8, 8, |x, _| x == 3);
        let mut lines = Vec::new();
        let err = hough_lines(&src, f32::MIN_POSITIVE, DEG, 0, 0.0, PI64, &mut lines);
        assert!(matches!(err, Err(HoughError::AccumulatorTooLarge { .. })));
        let err = hough_lines(&src, 1.0, 1e-30, 0, 0.0, PI64, &mut lines);
        assert!(matches!(err, Err(HoughError::AccumulatorTooLarge { .. })));
    }

    #[test]
    fn step_larger_than_image_no_lines() -> Result<(), HoughError> {
        let src = edge_map(4, 4, |_, _| true);
        assert!(lines_of(&src, 1000.0, DEG, 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn same_lines_for_any_thread_count() -> Result<(), HoughError> {
        // A noisy map with many equal vote counts, so the order of ties matters.
        let src = edge_map(97, 61, |x, y| {
            (x * 7 + y * 13) % 11 == 0 || y == 30 || x == 2 * y
        });
        let reference = {
            let pool = crate::parallel::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            pool.install(|| lines_of(&src, 1.0, DEG / 2.0, 5))?
        };
        assert!(reference.len() > 50);
        for threads in [2, 4, 7] {
            let pool = crate::parallel::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let lines = pool.install(|| lines_of(&src, 1.0, DEG / 2.0, 5))?;
            assert_eq!(lines, reference, "{threads} threads");
        }
        Ok(())
    }

    #[test]
    fn round_small_is_round_ties_even() {
        // Equal values: only the sign of a zero result may differ, and votes
        // convert the result to an integer.
        let check = |v: f32| assert_eq!(round_small(v), v.round_ties_even(), "{v}");
        // Every tie and its neighbours near zero, then near both limits.
        for k in -200_000i32..=200_000 {
            let tie = k as f32 + 0.5;
            for v in [k as f32, tie, tie.next_up(), tie.next_down()] {
                check(v);
            }
        }
        for k in 0..200_000u32 {
            let v = ROUND_SMALL_MAX - k as f32 * 0.5;
            for v in [v, -v, v.next_down(), -v.next_down()] {
                check(v);
            }
        }
        // Scattered values of every magnitude up to the limit.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..1_000_000 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let v = f32::from_bits((s >> 32) as u32);
            if v.abs() <= ROUND_SMALL_MAX {
                check(v);
            }
        }
    }

    #[test]
    fn wide_grid_rounds_with_round_ties_even() -> Result<(), HoughError> {
        // A single angle and a step so fine that the grid has more distance
        // bins than `round_small` covers.
        let src = edge_map(8, 8, |x, _| x == 3);
        let rho_step = 7e-6;
        let grid = Grid::new(8, 8, rho_step, DEG, 0.0, 0.0)?;
        assert!(grid.num_rho > ROUND_SMALL_MAX as usize);
        let mut lines = Vec::new();
        hough_lines(&src, rho_step, DEG, 0, 0.0, 0.0, &mut lines)?;
        assert_eq!(lines.len(), 1);
        assert_eq!((lines[0].theta, lines[0].votes), (0.0, 8));
        assert!((lines[0].rho - 3.0).abs() < 1e-4, "{}", lines[0].rho);
        Ok(())
    }

    #[test]
    fn executor_reuse_matches_fresh_calls() -> Result<(), HoughError> {
        // Shrinking and growing grids: stale counts must not leak into a call.
        let big = edge_map(97, 61, |x, y| (x * 7 + y * 13) % 11 == 0 || y == 30);
        let small = edge_map(20, 15, |x, y| x == 4 || y == 9);
        let mut executor = HoughLinesExecutor::new();
        let mut lines = Vec::new();
        for (src, rho_step, theta_step) in [
            (&big, 1.0, DEG),
            (&small, 0.5, 2.0 * DEG),
            (&big, 2.0, DEG / 2.0),
            (&small, 1.0, DEG),
        ] {
            executor.hough_lines(src, rho_step, theta_step, 5, 0.0, PI64, &mut lines)?;
            assert!(!lines.is_empty());
            assert_eq!(lines, lines_of(src, rho_step, theta_step, 5)?);
        }
        Ok(())
    }
}
