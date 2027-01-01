//! Hough transforms for straight lines and finite segments.
//!
//! [`hough_segments`] votes progressively and traces finite segments in
//! seeded order. The grid conventions below also apply to its votes.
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
//!   dropped, since it describes the same lines as the first one. In `f32` the
//!   angle is computed in two ways. The voting table accumulates it
//!   (`theta_{n+1} = theta_n + theta_step`), then evaluates its sine and cosine
//!   in `f64`, scales them by `1 / rho_step` and stores them as `f32`. The
//!   returned [`HoughLine::theta`] is `min_theta + n·theta_step`. The votes
//!   belong to the accumulated angle, and its rounding error grows with the
//!   number of angles: over `[0, pi]` the two differ by at most 5e-6 rad for a
//!   step of one degree, but by about 9.5e-4 rad (9.5 steps) for a step of 1e-4.
//!   Both are part of the bit-exact contract checked by
//!   `tests/hough_reference.rs`.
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
//! * **Memory**: the accumulator takes `4·(N + 2)·(N_rho + 2)` bytes and the
//!   voting table `8·N`, so very small steps can ask for many gigabytes. A
//!   refused reservation returns [`HoughError::AccumulatorTooLarge`]; a system
//!   that overcommits memory may accept it and end the process later. The edge
//!   points and the local maxima (many at a low threshold) come on top, and
//!   that error does not cover them.
//!
//! [`hough_lines`]: crate::hough::hough_lines
//! [`HoughLinesExecutor`]: crate::hough::HoughLinesExecutor
//! [`HoughLine::theta`]: crate::hough::HoughLine::theta
//! [`HoughError::AccumulatorTooLarge`]: crate::hough::HoughError::AccumulatorTooLarge

mod segments;
pub use segments::{hough_segments, HoughSegment, HoughSegmentParams};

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

/// Error returned by [`hough_lines`] and [`hough_segments`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HoughError {
    /// The minimum segment length is negative or non-finite.
    #[error("invalid minimum segment length {0}: must be finite and nonnegative")]
    InvalidLength(f32),
    /// A grid step (`rho_step` or `theta_step`) is not a finite positive number.
    #[error("invalid Hough step `{name}` = {value}: must be finite and greater than zero")]
    InvalidStep {
        /// Name of the offending argument.
        name: &'static str,
        /// The value that was passed.
        value: f32,
    },
    /// A bound of the angle range, the distance between the bounds or an angle
    /// of the grid is not finite as `f32`, or `min_theta > max_theta`.
    #[error(
        "invalid Hough angle range [{min_theta:?}, {max_theta:?}]: the bounds, their \
         distance and the angles must be finite as f32, and min_theta <= max_theta"
    )]
    InvalidAngleRange {
        /// Lower bound of the range, in radians.
        min_theta: f64,
        /// Upper bound of the range, in radians.
        max_theta: f64,
    },
    /// The vote accumulator or the voting table for these steps and this image
    /// size cannot be allocated.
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
/// * [`HoughError::InvalidAngleRange`] if `min_theta`, `max_theta`, their
///   distance or an angle of the grid is not finite as `f32`, or
///   `min_theta > max_theta`. The angles of the grid are checked only when
///   there is a grid to vote on.
/// * [`HoughError::AccumulatorTooLarge`] if the vote accumulator or the voting
///   table cannot be allocated (very small steps or a very wide angle range).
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
/// local maxima keep their capacity, so with the same image size and grid a
/// call allocates only when it finds more edge pixels or local maxima than any
/// earlier call (and when `lines` grows). Use one executor per thread.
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

impl std::fmt::Debug for HoughLinesExecutor {
    /// Shows the buffer capacities, not their contents.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HoughLinesExecutor")
            .field("accum_capacity", &self.accum.capacity())
            .field("points_capacity", &self.points.capacity())
            .finish_non_exhaustive()
    }
}

impl HoughLinesExecutor {
    /// Creates an executor.
    ///
    /// # Returns
    ///
    /// An executor with empty buffers; the first call allocates them.
    pub fn new() -> Self {
        Self::default()
    }

    /// Finds straight lines in `src` exactly as [`hough_lines`] does, reusing
    /// this executor's buffers.
    ///
    /// # Arguments
    ///
    /// The arguments of [`hough_lines`].
    ///
    /// # Returns
    ///
    /// `Ok(())` with the lines in `lines`, as [`hough_lines`].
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
        validate_steps(rho_step, theta_step)?;
        // Checked as `f32`, the type the angles are computed in.
        let finite = [min_theta, max_theta, max_theta - min_theta]
            .iter()
            .all(|&v| (v as f32).is_finite());
        if !(finite && min_theta <= max_theta) {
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
        grid.trig_table(
            rho_step,
            theta_step,
            min_theta,
            max_theta,
            &mut self.trig,
            |a| [a.cos(), a.sin()],
        )?;
        vote(&mut self.accum, &grid, &self.trig, &self.points);

        local_maxima(&self.accum, &grid, threshold, &mut self.peaks);
        // Votes descending, then grid position (angle-major) ascending: a total
        // order, so the unstable sort is deterministic.
        self.peaks
            .sort_unstable_by(|a, b| b.votes.cmp(&a.votes).then((a.n, a.r).cmp(&(b.n, b.r))));

        let half = grid.half_rho();
        // Multiplied, unlike the accumulated angles the votes belong to; the gap
        // grows with the number of angles. See "Angles" in the module docs.
        let theta0 = min_theta as f32;
        lines.extend(self.peaks.iter().map(|p| HoughLine {
            rho: (p.r as i64 - half) as f32 * rho_step,
            theta: theta0 + p.n as f32 * theta_step,
            votes: p.votes,
        }));
        Ok(())
    }
}

/// Validate the two shared voting resolutions.
fn validate_steps(rho_step: f32, theta_step: f32) -> Result<(), HoughError> {
    for (name, value) in [("rho_step", rho_step), ("theta_step", theta_step)] {
        if !(value.is_finite() && value > 0.0) {
            return Err(HoughError::InvalidStep { name, value });
        }
    }
    Ok(())
}

/// Sizes of the angle-by-distance vote grid.
struct Grid {
    /// Number of angles, `N`.
    num_theta: usize,
    /// Number of distance bins, `N_rho`.
    num_rho: usize,
}

impl Grid {
    /// The grid for an image size, the steps and an angle range, or
    /// [`HoughError::AccumulatorTooLarge`] if its cell count overflows `usize`.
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

    /// The error for a grid that does not fit in memory.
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
    /// for every angle of the grid, or returns
    /// [`HoughError::AccumulatorTooLarge`] if it cannot be allocated and
    /// [`HoughError::InvalidAngleRange`] if an angle overflows `f32`.
    fn trig_table(
        &self,
        rho_step: f32,
        theta_step: f32,
        min_theta: f64,
        max_theta: f64,
        trig: &mut Vec<[f32; 2]>,
        direction: impl Fn(f64) -> [f64; 2],
    ) -> Result<(), HoughError> {
        let inv_rho = f64::from(1.0f32 / rho_step);
        let mut next = min_theta as f32;
        let mut angle = next;
        trig.clear();
        trig.try_reserve_exact(self.num_theta)
            .map_err(|_| self.too_large())?;
        trig.extend((0..self.num_theta).map(|_| {
            angle = next;
            next += theta_step;
            direction(f64::from(angle)).map(|v| (v * inv_rho) as f32)
        }));
        // The angles never decrease, so the last one is the largest.
        if !angle.is_finite() {
            return Err(HoughError::InvalidAngleRange {
                min_theta,
                max_theta,
            });
        }
        Ok(())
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

/// Adds the vote of every edge point to the accumulator. Each angle row is
/// voted by one task, so the counts do not depend on the thread count.
fn vote(accum: &mut [u32], grid: &Grid, trig: &[[f32; 2]], points: &[[f32; 2]]) {
    // Column of distance zero: `(N_rho - 1) / 2`, plus the border column.
    let shift = grid.half_rho() + 1;
    // A vote `x·cos_n + y·sin_n` is at most `(width + height) / rho_step`,
    // about `N_rho / 2`, so a grid this narrow keeps every vote in
    // `round_small`'s range.
    let small = grid.num_rho <= ROUND_SMALL_MAX as usize;
    let rows_per_task = (MIN_TASK_VOTES / points.len().max(1)).max(1);
    // The angle rows, without the border rows. Sliced rather than `skip`ped:
    // rayon's `skip` spawns a scope job, a heap allocation, on every call.
    let cols = grid.cols();
    let Some(rows) = accum.get_mut(cols..(grid.num_theta + 1) * cols) else {
        return;
    };
    rows.par_chunks_mut(cols)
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
mod tests;
