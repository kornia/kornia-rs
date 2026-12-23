//! Correlative scan matching of a 2D scan against a smeared likelihood grid,
//! as in Karto / slam_toolbox (Olson, ICRA 2009; Konolige et al., IROS 2010):
//! an exhaustive coarse search, a fine search around its best pose, and an
//! odometry penalty on the response.

use std::f64::consts::{PI, TAU};

use kornia_algebra::{Vec3F64, SE3F64, SO3F64};

use super::correlative_kernels::{self as kernels, KEEP, LANES};
use crate::parallel::prelude::*;

/// Errors of [`LikelihoodGrid2d`], [`correlative_match`] and
/// [`correlative_refine`](super::correlative_refine()).
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CorrelativeError {
    /// The cell size is not finite and positive.
    #[error("resolution must be finite and positive, got {0}")]
    InvalidResolution(f64),
    /// The smear deviation is not finite and positive.
    #[error("smear sigma must be finite and positive, got {0}")]
    InvalidSigma(f64),
    /// A point, the anchor or the guess is not finite.
    #[error("points, the anchor and the guess must be finite")]
    NonFinite,
    /// The grid would hold more than [`MAX_GRID_CELLS`] cells.
    #[error("the grid would hold {0} cells, more than {MAX_GRID_CELLS}")]
    GridTooLarge(f64),
    /// A search window or step, or a penalty term, is out of range.
    #[error("invalid correlative parameter: {0}")]
    InvalidParams(&'static str),
    /// The guess does not lie on a cell centre of the grid.
    #[error("the guess must lie on a cell centre: anchor the grid on it")]
    OffLattice,
    /// A grid point, the anchor, the guess or a scan point lies more than
    /// [`MAX_COORD_CELLS`] cells away, where cell arithmetic is not exact.
    #[error("a coordinate is more than {MAX_COORD_CELLS} cells from the origin")]
    TooFar,
    /// The scan has no points.
    #[error("the scan has no points")]
    EmptyScan,
}

/// Farthest a grid point may be from the origin, in cells (2^40): past it
/// `f64` cell indices lose their fraction.
pub const MAX_COORD_CELLS: f64 = (1u64 << 40) as f64;

/// Most candidate poses in the coarse search (4 Mi, 128 MiB).
const MAX_CANDIDATES: f64 = (1u64 << 22) as f64;

/// A rounded cell offset. Callers bound inputs by [`MAX_COORD_CELLS`], so
/// sums of a few offsets cannot overflow `i64`.
fn cell(v: f64) -> i64 {
    v.round() as i64
}

/// Most cells a [`LikelihoodGrid2d`] may hold (256 Mi, 256 MiB): a far outlier
/// point would otherwise size the grid.
pub const MAX_GRID_CELLS: usize = 1 << 28;

/// Value of a cell that holds a point.
pub(super) const OCCUPIED: u8 = 100;

/// Karto's correlation grid: every point marks its cell, and each marked cell
/// stamps a Gaussian kernel `round(100 · exp(-d² / 2σ²))` of half-width
/// `round(2σ / resolution)` cells, kept as the max over points.
#[derive(Debug, Clone)]
pub struct LikelihoodGrid2d {
    pub(super) resolution: f64,
    /// Smear standard deviation, metres.
    pub(super) sigma: f64,
    /// Lower corner of cell `(0, 0)`, metres.
    pub(super) origin: [f64; 2],
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) cells: Vec<u8>,
    /// Kernel half-width, cells, and its `2k + 1` rows of `stride` values:
    /// each row ends in zeros up to a whole number of [`LANES`].
    k: usize,
    stride: usize,
    kernel: Vec<u8>,
    /// Scratch: one bit per cell, set where a point of the last build lies.
    marked: Vec<u64>,
}

impl LikelihoodGrid2d {
    /// Builds the grid of `points` (world frame, metres), with a cell centre
    /// on `anchor`: Karto centres the grid on the scan being matched, so the
    /// candidate poses of [`correlative_match`] around it fall on cell
    /// centres.
    ///
    /// # Arguments
    ///
    /// * `points` - Map points, metres.
    /// * `resolution` - Cell size, metres (Karto: 0.01).
    /// * `sigma` - Smear standard deviation, metres (Karto: 0.03).
    /// * `anchor` - A point that lies on a cell centre, usually the pose
    ///   guess of the scan to match.
    ///
    /// # Returns
    ///
    /// A grid covering the points plus the kernel margin.
    ///
    /// # Errors
    ///
    /// [`CorrelativeError`] if `resolution` or `sigma` is not finite and
    /// positive, a point or `anchor` is not finite, or the grid would exceed
    /// [`MAX_GRID_CELLS`].
    pub fn new(
        points: &[[f64; 2]],
        resolution: f64,
        sigma: f64,
        anchor: [f64; 2],
    ) -> Result<Self, CorrelativeError> {
        if !(resolution.is_finite() && resolution > 0.0) {
            return Err(CorrelativeError::InvalidResolution(resolution));
        }
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(CorrelativeError::InvalidSigma(sigma));
        }
        let k = (2.0 * sigma / resolution).round();
        if (2.0 * k + 1.0).powi(2) > MAX_GRID_CELLS as f64 {
            return Err(CorrelativeError::GridTooLarge((2.0 * k + 1.0).powi(2)));
        }
        let k = k as usize;
        let ks = 2 * k + 1;
        let stride = ks.next_multiple_of(LANES);
        let inv = 1.0 / (2.0 * sigma * sigma);
        let kernel: Vec<u8> = (0..ks * stride)
            .map(|n| {
                if n % stride >= ks {
                    return 0;
                }
                let dx = (n % stride) as f64 - k as f64;
                let dy = (n / stride) as f64 - k as f64;
                let d2 = (dx * dx + dy * dy) * resolution * resolution;
                ((-d2 * inv).exp() * OCCUPIED as f64).round() as u8
            })
            .collect();
        let mut grid = Self {
            resolution,
            sigma,
            origin: anchor,
            width: 0,
            height: 0,
            cells: Vec::new(),
            k,
            stride,
            kernel,
            marked: Vec::new(),
        };
        grid.rebuild(points, anchor)?;
        Ok(grid)
    }

    /// Rebuilds the grid in place from new `points` and `anchor`, keeping the
    /// resolution and smear and reusing the allocation: the same cells as
    /// [`LikelihoodGrid2d::new`] with the same arguments.
    ///
    /// # Errors
    ///
    /// [`CorrelativeError::NonFinite`] if a point or `anchor` is not finite,
    /// [`CorrelativeError::GridTooLarge`] past [`MAX_GRID_CELLS`]; the grid is
    /// then left unchanged.
    pub fn rebuild(
        &mut self,
        points: &[[f64; 2]],
        anchor: [f64; 2],
    ) -> Result<(), CorrelativeError> {
        let (k, stride, resolution) = (self.k, self.stride, self.resolution);
        let mut finite = anchor.iter().all(|v| v.is_finite());
        let (mut lo, mut hi) = (anchor, anchor);
        for p in points {
            for a in 0..2 {
                finite &= p[a].is_finite();
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        if !finite {
            return Err(CorrelativeError::NonFinite);
        }
        let far = |v: &f64| v.abs() / resolution > MAX_COORD_CELLS;
        if lo.iter().chain(&hi).any(far) {
            return Err(CorrelativeError::TooFar);
        }
        let margin = (k + 2) as f64 * resolution;
        // Cell i spans [origin + i r, origin + (i + 1) r): its centre is on
        // the anchor's lattice.
        let origin: [f64; 2] = std::array::from_fn(|a| {
            anchor[a] - (((anchor[a] - (lo[a] - margin)) / resolution).ceil() + 0.5) * resolution
        });
        let width = ((hi[0] + margin - origin[0]) / resolution).ceil() + 1.0;
        let height = ((hi[1] + margin - origin[1]) / resolution).ceil() + 1.0;
        if width * height > MAX_GRID_CELLS as f64 {
            return Err(CorrelativeError::GridTooLarge(width * height));
        }
        let (width, height) = (width as usize, height as usize);

        // Each marked cell stamps once, in row order.
        self.marked.clear();
        self.marked.resize((width * height).div_ceil(64), 0);
        for p in points {
            // Every point is past the origin, so the cast rounds down.
            let cx = ((p[0] - origin[0]) / resolution) as usize;
            let cy = ((p[1] - origin[1]) / resolution) as usize;
            let id = cy * width + cx;
            self.marked[id / 64] |= 1 << (id % 64);
        }

        self.cells.clear();
        // The zeros that end a kernel row may reach past the last cell.
        self.cells.resize(width * height + stride, 0);
        for (word, &bits) in self.marked.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let id = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // The margin keeps every stamp inside the grid.
                let corner = id - k * width - k;
                for (j, kernel) in self.kernel.chunks_exact(stride).enumerate() {
                    stamp_row(&mut self.cells[corner + j * width..][..stride], kernel);
                }
            }
        }
        self.cells.truncate(width * height);
        (self.origin, self.width, self.height) = (origin, width, height);
        Ok(())
    }

    /// Cell size, metres.
    pub fn resolution(&self) -> f64 {
        self.resolution
    }

    /// The cell centre nearest to `p`: a guess snapped onto the grid.
    pub fn snap(&self, p: [f64; 2]) -> [f64; 2] {
        std::array::from_fn(|a| {
            let i = ((p[a] - self.origin[a]) / self.resolution - 0.5).round();
            self.origin[a] + (i + 0.5) * self.resolution
        })
    }

    /// Value in `0..=100` of the cell holding `p`, or `None` off the grid.
    pub fn value(&self, p: [f64; 2]) -> Option<u8> {
        let cx = ((p[0] - self.origin[0]) / self.resolution).floor();
        let cy = ((p[1] - self.origin[1]) / self.resolution).floor();
        let inside =
            cx >= 0.0 && cy >= 0.0 && (cx as usize) < self.width && (cy as usize) < self.height;
        inside.then(|| self.cells[cy as usize * self.width + cx as usize])
    }
}

/// Each cell becomes the larger of itself and its kernel value. Both slices
/// are a whole number of [`LANES`] long.
#[inline(always)]
fn stamp_row(cells: &mut [u8], kernel: &[u8]) {
    let (cells, _) = cells.as_chunks_mut::<LANES>();
    let (kernel, _) = kernel.as_chunks::<LANES>();
    for (cells, kernel) in cells.iter_mut().zip(kernel) {
        kernels::raise_to(cells, kernel);
    }
}

/// The points that face `viewpoint`: Karto's `FindValidPoints`. Walking the
/// scan in beam order, a segment (endpoints more than 10 cm apart) that turns
/// clockwise as seen from `viewpoint` marks a back face, and the points since
/// the last front-facing segment are dropped. Non-finite points are skipped,
/// as Karto skips NaN readings.
///
/// # Arguments
///
/// * `points` - Scan points in beam order, world frame.
/// * `viewpoint` - Where the scan is seen from, usually the pose guess.
///
/// # Returns
///
/// The kept points, in beam order.
pub fn facing_points(points: &[[f64; 2]], viewpoint: [f64; 2]) -> Vec<[f64; 2]> {
    if points.iter().flatten().any(|v| !v.is_finite()) {
        let finite: Vec<[f64; 2]> = points
            .iter()
            .copied()
            .filter(|p| p.iter().all(|v| v.is_finite()))
            .collect();
        return facing_points(&finite, viewpoint);
    }
    let mut out = Vec::with_capacity(points.len());
    let Some(&first) = points.first() else {
        return out;
    };
    let (mut first, mut trail) = (first, 0);
    for (i, &cur) in points.iter().enumerate() {
        if (first[0] - cur[0]).powi(2) + (first[1] - cur[1]).powi(2) <= 0.01 {
            continue;
        }
        let a = viewpoint[1] - first[1];
        let b = first[0] - viewpoint[0];
        let c = first[1] * viewpoint[0] - first[0] * viewpoint[1];
        let side = cur[0] * a + cur[1] * b + c;
        first = cur;
        if side >= 0.0 {
            out.extend_from_slice(&points[trail..i]);
        }
        trail = i;
    }
    out
}

/// Search windows and odometry penalty of [`correlative_match`]; the
/// defaults are Karto's.
#[derive(Debug, Clone, Copy)]
pub struct CorrelativeParams {
    /// Half-width of the coarse translation window, metres (0.15). The coarse
    /// search steps two cells, the fine one one cell within ±1 cell.
    pub linear_window: f64,
    /// Half-width of the coarse angle window, radians (20°).
    pub angular_window: f64,
    /// Coarse angle step, radians (2°); the fine window is half of it.
    pub coarse_angle_step: f64,
    /// Fine angle step, radians (0.2°).
    pub fine_angle_step: f64,
    /// Scale responses by the odometry penalty below.
    pub penalize: bool,
    /// Translation variance of the penalty `1 - 0.2 d² / v`, m² (0.3²).
    pub distance_variance: f64,
    /// Rotation variance of the penalty `1 - 0.2 θ² / v`, rad² ((20°)²).
    pub angle_variance: f64,
    /// Floor of the translation penalty (0.5).
    pub min_distance_penalty: f64,
    /// Floor of the rotation penalty (0.9).
    pub min_angle_penalty: f64,
    /// Count the responses are divided by. open_karto divides by every
    /// beam of the scan, out-of-range ones included, so a scan with many
    /// misses scores lower; give that count here when the scan holds only
    /// the returned beams. `None` divides by the points given.
    pub beam_count: Option<usize>,
}

impl Default for CorrelativeParams {
    fn default() -> Self {
        Self {
            linear_window: 0.15,
            angular_window: 20f64.to_radians(),
            coarse_angle_step: 2f64.to_radians(),
            fine_angle_step: 0.2f64.to_radians(),
            penalize: true,
            distance_variance: 0.09,
            angle_variance: 20f64.to_radians().powi(2),
            min_distance_penalty: 0.5,
            min_angle_penalty: 0.9,
            beam_count: None,
        }
    }
}

impl CorrelativeParams {
    /// Checks the windows (finite, non-negative), the steps (finite,
    /// positive), the variances (finite, positive) and the penalty floors
    /// (in `[0, 1]`).
    ///
    /// # Errors
    ///
    /// [`CorrelativeError::InvalidParams`] naming the first bad field.
    pub fn validate(&self) -> Result<(), CorrelativeError> {
        let window = |v: f64| v.is_finite() && v >= 0.0;
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let unit = |v: f64| (0.0..=1.0).contains(&v);
        let checks = [
            (window(self.linear_window), "linear_window"),
            (window(self.angular_window), "angular_window"),
            (positive(self.coarse_angle_step), "coarse_angle_step"),
            (positive(self.fine_angle_step), "fine_angle_step"),
            (positive(self.distance_variance), "distance_variance"),
            (positive(self.angle_variance), "angle_variance"),
            (unit(self.min_distance_penalty), "min_distance_penalty"),
            (unit(self.min_angle_penalty), "min_angle_penalty"),
            (
                self.angular_window <= MAX_STEPS * self.coarse_angle_step,
                "angular_window",
            ),
            (
                self.coarse_angle_step <= MAX_STEPS * self.fine_angle_step,
                "fine_angle_step",
            ),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, name)) => Err(CorrelativeError::InvalidParams(name)),
            None => Ok(()),
        }
    }
}

/// Most angle steps on either side of a search centre.
const MAX_STEPS: f64 = 1e4;

/// Most cells on either side of a search centre: at most 501² candidates
/// per angle in the coarse search.
const MAX_WINDOW_CELLS: f64 = 1e3;

/// Result of [`correlative_match`].
#[derive(Debug, Clone)]
pub struct CorrelativeResult {
    /// Map-from-scan pose, a rotation about `z`.
    pub pose: SE3F64,
    /// Best penalised response of the fine search, in `[0, 1]`.
    pub response: f64,
    /// Covariance of `[x, y, yaw]`, Karto's estimate: the translation block
    /// spreads over the coarse cells whose best response (over angles) is
    /// within 0.1 of the best, scaled by `1 / response`; the yaw variance
    /// spreads over the fine angles at the matched cell the same way.
    pub covariance: [[f64; 3]; 3],
}

/// Responses this close (Karto's tolerance) count as the same best.
const TIE: f64 = 1e-6;

/// Karto's variance when a search has no response.
const MAX_VARIANCE: f64 = 500.0;

/// Karto's window for the covariance: responses within this of the best.
const COVARIANCE_BAND: f64 = 0.1;

/// A search window: ±`half` cells in steps of `step` cells, and ±`angle`
/// in steps of `angle_step`.
struct Window {
    half: i32,
    step: i32,
    angle: f64,
    angle_step: f64,
}

/// Best response and pose of one search, and every candidate's response
/// in angle-major, then row-major order (`cells` per angle).
struct Searched {
    pose: [f64; 3],
    response: f64,
    responses: Vec<f64>,
    cells: usize,
}

/// Translation of candidate `i` of a row-major window: `(dx, dy)` metres.
#[inline(always)]
fn window_offset(i: usize, side: usize, half: i32, step: i32, res: f64) -> (f64, f64) {
    let ix = -half + (i % side) as i32 * step;
    let iy = -half + (i / side) as i32 * step;
    (ix as f64 * res, iy as f64 * res)
}

/// One search: every angle, then every translation, around `center`
/// `[x, y, yaw]`, with responses divided by `count`; returns the average of
/// the poses tied for the best response, that response, and every candidate.
fn search(
    grid: &LikelihoodGrid2d,
    scan: &[[f64; 2]],
    count: f64,
    center: [f64; 3],
    win: &Window,
    p: &CorrelativeParams,
) -> Searched {
    let (half, step, angle_step) = (win.half, win.step, win.angle_step);
    let res = grid.resolution;
    let m = (win.angle / angle_step).round() as i32;
    // Cell arithmetic in i64: a far finite point cannot overflow it.
    // Karto: the centre's cell plus each rotated point's rounded offset.
    let cc = [
        cell((center[0] - grid.origin[0]) / res - 0.5),
        cell((center[1] - grid.origin[1]) / res - 0.5),
    ];
    let side = (2 * half / step + 1) as usize;
    let cells = side * side;
    let distance_penalties: Vec<f64> = (0..cells)
        .map(|i| {
            let (dx, dy) = window_offset(i, side, half, step, res);
            let dp = 1.0 - 0.2 * (dx * dx + dy * dy) / p.distance_variance;
            dp.max(p.min_distance_penalty)
        })
        .collect();
    let mut responses = vec![0.0; (2 * m + 1) as usize * cells];
    responses.par_chunks_mut(cells).enumerate().for_each_init(
        || (Vec::with_capacity(scan.len()), WindowSums::default()),
        |(offsets, sums), (ai, out)| {
            let th = center[2] + (ai as i32 - m) as f64 * angle_step;
            let (s, c) = th.sin_cos();
            offsets.clear();
            offsets.extend(scan.iter().map(|q| {
                let (x, y) = (c * q[0] - s * q[1], s * q[0] + c * q[1]);
                (cell(x / res), cell(y / res))
            }));
            sums.fill(grid, offsets, cc, half, step);
            for (r, &sum) in out.iter_mut().zip(&sums.sums) {
                *r = sum as f64 / count;
            }
            if p.penalize {
                let ap = 1.0 - 0.2 * (th - center[2]).powi(2) / p.angle_variance;
                let ap = ap.max(p.min_angle_penalty);
                for (r, dp) in out.iter_mut().zip(&distance_penalties) {
                    *r *= dp * ap;
                }
            }
            for r in out {
                *r /= OCCUPIED as f64;
            }
        },
    );
    let best = responses.iter().fold(-1.0f64, |b, &r| b.max(r));
    let (mut sx, mut sy, mut cs, mut sn, mut k) = (0.0, 0.0, 0.0, 0.0, 0u32);
    for (j, r) in responses.iter().enumerate() {
        if (r - best).abs() <= TIE {
            let (dx, dy) = window_offset(j % cells, side, half, step, res);
            let th = center[2] + ((j / cells) as i32 - m) as f64 * angle_step;
            sx += center[0] + dx;
            sy += center[1] + dy;
            cs += th.cos();
            sn += th.sin();
            k += 1;
        }
    }
    let k = k.max(1) as f64;
    Searched {
        pose: [sx / k, sy / k, sn.atan2(cs)],
        response: best,
        responses,
        cells,
    }
}

/// Points whose values a `u16` lane holds before it could overflow.
const POINTS_PER_LANE: usize = u16::MAX as usize / OCCUPIED as usize;

/// The sums of one window, and the buffers to make them.
#[derive(Default)]
struct WindowSums {
    /// Per candidate, row-major.
    sums: Vec<u32>,
    /// Each window row padded to a whole number of vectors.
    lanes: Vec<[u16; LANES]>,
    /// The columns of a window that are on the grid, for [`kernels::add`].
    mask: Vec<[u16; LANES]>,
}

impl WindowSums {
    /// Sums the grid values under the rotated points `offsets` for every
    /// candidate cell `cc + (ix, iy)`, `ix, iy` in `-half..=half` by `step`,
    /// row-major. Points off the grid add 0. Each point's candidates read
    /// `side` rows of the grid, in vectors for the steps of the two searches.
    fn fill(
        &mut self,
        grid: &LikelihoodGrid2d,
        offsets: &[(i64, i64)],
        cc: [i64; 2],
        half: i32,
        step: i32,
    ) {
        let side = (2 * half / step + 1) as usize;
        let (w, h) = (grid.width as i64, grid.height as i64);
        let (half, step) = (half as i64, step as i64);
        let vectors = side.div_ceil(LANES);
        let span = (side as i64 - 1) * step + 1;
        // The candidates of a window from `low` that are in `0..size`.
        let on_grid = |low: i64, size: i64| {
            if low >= 0 && low + span <= size {
                // Most windows, without the divisions.
                return 0..side;
            }
            let steps = |to: i64| (to - low + step - 1).div_euclid(step).clamp(0, side as i64);
            steps(0) as usize..steps(size) as usize
        };
        self.sums.clear();
        self.sums.resize(side * side, 0);
        let mut masked = 0..0;
        for offsets in offsets.chunks(POINTS_PER_LANE) {
            self.lanes.clear();
            self.lanes.resize(side * vectors, [0; LANES]);
            for &(ox, oy) in offsets {
                let (x0, y0) = (cc[0] - half + ox, cc[1] - half + oy);
                let (columns, rows) = (on_grid(x0, w), on_grid(y0, h));
                if columns.is_empty() || rows.is_empty() {
                    continue;
                }
                // A vector may read past both ends of a row: the mask leaves
                // those cells out, but they must be in the buffer.
                let low = (y0 + rows.start as i64 * step) * w + x0;
                let last = low + (rows.len() as i64 - 1) * step * w;
                let end = last + (vectors * LANES) as i64 * step;
                if step > 2 || low < 0 || end > grid.cells.len() as i64 {
                    let cells = &grid.cells[(low + columns.start as i64 * step) as usize..];
                    let sums = self.sums.chunks_exact_mut(side).skip(rows.start);
                    for (r, sums) in sums.take(rows.len()).enumerate() {
                        let row = cells[r * (step * w) as usize..].iter();
                        let row = row.step_by(step as usize);
                        for (a, &v) in sums[columns.clone()].iter_mut().zip(row) {
                            *a += v as u32;
                        }
                    }
                    continue;
                }
                if columns != masked {
                    self.mask.clear();
                    self.mask.resize(vectors, [0; LANES]);
                    self.mask.as_flattened_mut()[columns.clone()].fill(KEEP);
                    masked = columns;
                }
                let cells = &grid.cells[low as usize..end as usize];
                let lanes = &mut self.lanes[rows.start * vectors..rows.end * vectors];
                let row = (step * w) as usize;
                if step == 1 {
                    add_rows(cells, row, lanes, &self.mask, kernels::add);
                } else {
                    add_rows(cells, row, lanes, &self.mask, kernels::add_even);
                }
            }
            let rows = self.lanes.chunks_exact(vectors);
            for (acc, lanes) in self.sums.chunks_exact_mut(side).zip(rows) {
                for (a, &v) in acc.iter_mut().zip(lanes.as_flattened()) {
                    *a += v as u32;
                }
            }
        }
    }
}

/// Adds rows of cells to `lanes`, as many vectors per row as `mask` has, with
/// `add` for each `BYTES` cells. The rows are `row` apart in `cells`.
#[inline(always)]
fn add_rows<const BYTES: usize>(
    cells: &[u8],
    row: usize,
    lanes: &mut [[u16; LANES]],
    mask: &[[u16; LANES]],
    add: impl Fn(&mut [u16; LANES], &[u8; BYTES], &[u16; LANES]),
) {
    for (r, acc) in lanes.chunks_exact_mut(mask.len()).enumerate() {
        let (cells, _) = cells[r * row..][..mask.len() * BYTES].as_chunks::<BYTES>();
        for ((acc, cells), mask) in acc.iter_mut().zip(cells).zip(mask) {
            add(acc, cells, mask);
        }
    }
}

/// Unpenalised response of `scan` at grid cell `cell` and yaw `th`.
fn response_at(
    grid: &LikelihoodGrid2d,
    scan: &[[f64; 2]],
    count: f64,
    at: [i64; 2],
    th: f64,
) -> f64 {
    let res = grid.resolution;
    let (w, h) = (grid.width as i64, grid.height as i64);
    let (s, c) = th.sin_cos();
    let mut sum = 0u32;
    for q in scan {
        let (x, y) = (c * q[0] - s * q[1], s * q[0] + c * q[1]);
        let (x, y) = (at[0] + cell(x / res), at[1] + cell(y / res));
        if x >= 0 && y >= 0 && x < w && y < h {
            sum += grid.cells[(y * w + x) as usize] as u32;
        }
    }
    sum as f64 / (count * OCCUPIED as f64)
}

/// Karto's translation covariance from the coarse search: over the cells
/// whose best response (over angles) is within the band of the best.
fn positional_covariance(
    coarse: &Searched,
    center: [f64; 3],
    win: &Window,
    res: f64,
) -> [[f64; 2]; 2] {
    let best = coarse.response;
    if best < TIE {
        return [[MAX_VARIANCE, 0.0], [0.0, MAX_VARIANCE]];
    }
    let cells = coarse.cells;
    let side = (2 * win.half / win.step + 1) as usize;
    let (dx, dy) = (coarse.pose[0] - center[0], coarse.pose[1] - center[1]);
    let (mut xx, mut xy, mut yy, mut norm) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..cells {
        let r = coarse
            .responses
            .iter()
            .skip(i)
            .step_by(cells)
            .fold(f64::MIN, |b, &r| b.max(r));
        if r >= best - COVARIANCE_BAND {
            let (ox, oy) = window_offset(i, side, win.half, win.step, res);
            let q = [center[0] + ox, center[1] + oy];
            let (x, y) = (q[0] - center[0] - dx, q[1] - center[1] - dy);
            norm += r;
            xx += x * x * r;
            xy += x * y * r;
            yy += y * y * r;
        }
    }
    if norm <= TIE {
        return [[MAX_VARIANCE, 0.0], [0.0, MAX_VARIANCE]];
    }
    let step = win.step as f64 * res;
    let floor = 0.1 * step * step;
    let (xx, yy) = ((xx / norm).max(floor) / best, (yy / norm).max(floor) / best);
    [[xx, xy / norm / best], [xy / norm / best, yy]]
}

/// The `[x, y, yaw]` of `pose`, checked with `scan`: all finite, and the scan
/// not empty.
pub(super) fn checked_start(
    pose: &SE3F64,
    scan: &[[f64; 2]],
) -> Result<[f64; 3], CorrelativeError> {
    let r = pose.r.matrix();
    let start = [pose.t.x, pose.t.y, r.x_axis.y.atan2(r.x_axis.x)];
    if !start
        .iter()
        .chain(scan.iter().flatten())
        .all(|v| v.is_finite())
    {
        return Err(CorrelativeError::NonFinite);
    }
    if scan.is_empty() {
        return Err(CorrelativeError::EmptyScan);
    }
    Ok(start)
}

/// The pose `[x, y, yaw]`: a rotation about `z`, `z = 0`.
pub(super) fn planar_pose(p: [f64; 3]) -> SE3F64 {
    SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.0, 0.0, p[2])),
        Vec3F64::new(p[0], p[1], 0.0),
    )
}

/// Matches `scan` (sensor frame, metres, `z` ignored) against `grid`, Karto's
/// way: a coarse search over ±`linear_window` in steps of two cells and
/// ±`angular_window` in `coarse_angle_step`, around `guess`; then a fine
/// search over ±1 cell in one-cell steps and ±`coarse_angle_step / 2` in
/// `fine_angle_step`, around the coarse best. Each search scores a pose by
/// the mean grid value under the scan points (in `[0, 1]`), times the
/// odometry penalty measured from that search's centre, and returns the
/// average of the poses within `1e-6` of the best. Angles run in parallel;
/// the result does not depend on the thread count.
///
/// Build `grid` anchored on `guess`'s position so the candidates fall on
/// cell centres, as Karto does.
///
/// # Arguments
///
/// * `grid` - The local map.
/// * `scan` - Scan points in the sensor frame.
/// * `guess` - Prior map-from-sensor pose; only its `x`, `y` and yaw are used.
/// * `params` - Search windows and penalty.
///
/// # Returns
///
/// The matched pose (a rotation about `z`, `z = 0`), its response and
/// covariance.
///
/// # Errors
///
/// [`CorrelativeError::InvalidParams`] for a window that is negative or not
/// finite, a step that is not finite and positive, or a penalty term out of
/// range, or a `beam_count` below the number of scan points;
/// [`CorrelativeError::NonFinite`] for a non-finite scan point or
/// guess; [`CorrelativeError::OffLattice`] if the guess is not on a cell
/// centre (see [`LikelihoodGrid2d::snap`]).
///
/// # Example
///
/// ```
/// use kornia_3d::registration::{correlative_match, CorrelativeParams, LikelihoodGrid2d};
/// use kornia_algebra::{Vec3F64, SE3F64, SO3F64};
///
/// // An L-shaped room corner; the scan is seen from (0.05, 0.03).
/// let mut map = Vec::new();
/// for i in 0..200 {
///     let u = i as f64 * 0.01;
///     map.push([u, 1.0]);
///     map.push([1.5, u - 0.5]);
/// }
/// let scan: Vec<[f64; 2]> = map.iter().map(|p| [p[0] - 0.05, p[1] - 0.03]).collect();
/// let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [0.0, 0.0]).unwrap();
/// let res = correlative_match(&grid, &scan, &SE3F64::IDENTITY, &CorrelativeParams::default())
///     .unwrap();
/// assert!((res.pose.t.x - 0.05).abs() < 0.011 && (res.pose.t.y - 0.03).abs() < 0.011);
/// ```
pub fn correlative_match(
    grid: &LikelihoodGrid2d,
    scan: &[[f64; 2]],
    guess: &SE3F64,
    params: &CorrelativeParams,
) -> Result<CorrelativeResult, CorrelativeError> {
    params.validate()?;
    let center = checked_start(guess, scan)?;
    let count = params.beam_count.unwrap_or(scan.len());
    if count < scan.len() {
        return Err(CorrelativeError::InvalidParams("beam_count"));
    }
    let count = count as f64;
    let res = grid.resolution;
    let far = |v: f64| v.abs() / res > MAX_COORD_CELLS;
    if far(center[0] - grid.origin[0])
        || far(center[1] - grid.origin[1])
        || scan.iter().any(|q| far(q[0].hypot(q[1])))
    {
        return Err(CorrelativeError::TooFar);
    }
    // Candidates are scored at cells and reported as offsets from the guess:
    // the two agree only on a cell centre.
    for (c, o) in center.iter().zip(grid.origin) {
        let f = (c - o) / res - 0.5;
        if (f - f.round()).abs() > 1e-3 {
            return Err(CorrelativeError::OffLattice);
        }
    }
    if params.linear_window > MAX_WINDOW_CELLS * res {
        return Err(CorrelativeError::InvalidParams("linear_window"));
    }
    let half = (params.linear_window / res).round() as i32;
    let angles = 2.0 * (params.angular_window / params.coarse_angle_step).round() + 1.0;
    let side = (half + 1) as f64;
    if angles * side * side > MAX_CANDIDATES {
        return Err(CorrelativeError::InvalidParams(
            "search has too many candidates",
        ));
    }
    let coarse_win = Window {
        half,
        step: 2,
        angle: params.angular_window,
        angle_step: params.coarse_angle_step,
    };
    let coarse = search(grid, scan, count, center, &coarse_win, params);
    let fine_win = Window {
        half: 1,
        step: 1,
        angle: 0.5 * params.coarse_angle_step,
        angle_step: params.fine_angle_step,
    };
    let fine = search(grid, scan, count, coarse.pose, &fine_win, params);
    let pos = positional_covariance(&coarse, center, &coarse_win, res);
    let yaw = angular_variance(grid, scan, count, &fine, coarse.pose[2], &fine_win);
    Ok(CorrelativeResult {
        pose: planar_pose(fine.pose),
        response: fine.response,
        covariance: [
            [pos[0][0], pos[0][1], 0.0],
            [pos[1][0], pos[1][1], 0.0],
            [0.0, 0.0, yaw],
        ],
    })
}

/// Karto's yaw variance: the fine angles' unpenalised responses at the
/// matched cell, within the band of the best, spread about the best yaw.
fn angular_variance(
    grid: &LikelihoodGrid2d,
    scan: &[[f64; 2]],
    count: f64,
    fine: &Searched,
    center_yaw: f64,
    win: &Window,
) -> f64 {
    let res = grid.resolution;
    let p = fine.pose;
    let at = [
        cell((p[0] - grid.origin[0]) / res - 0.5),
        cell((p[1] - grid.origin[1]) / res - 0.5),
    ];
    let m = (win.angle / win.angle_step).round() as i32;
    let (mut acc, mut norm) = (0.0, 0.0);
    for a in -m..=m {
        let th = center_yaw + a as f64 * win.angle_step;
        let r = response_at(grid, scan, count, at, th);
        if r >= fine.response - COVARIANCE_BAND {
            let d = (th - p[2] + PI).rem_euclid(TAU) - PI;
            norm += r;
            acc += d * d * r;
        }
    }
    if norm <= TIE {
        return 1000.0 * win.angle_step * win.angle_step;
    }
    if acc < TIE {
        acc = win.angle_step * win.angle_step;
    }
    acc / norm
}

#[cfg(test)]
#[path = "correlative_karto.rs"]
mod karto;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_sums_match_per_cell_sums() {
        // Points near and past every edge, odd and even windows and steps.
        let mut seed = 7u64;
        let mut rnd = |n: i64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as i64 % n
        };
        let pts: Vec<[f64; 2]> = (0..300)
            .map(|_| [rnd(400) as f64 * 0.01, rnd(300) as f64 * 0.01])
            .collect();
        let grid = LikelihoodGrid2d::new(&pts, 0.01, 0.03, [1.0, 1.0]).unwrap();
        let (w, h) = (grid.width as i64, grid.height as i64);
        for (half, step) in [(15, 2), (1, 1), (7, 3), (4, 1), (16, 2)] {
            let offsets: Vec<(i64, i64)> = (0..700)
                .map(|_| (rnd(w + 80) - 40 - w / 2, rnd(h + 80) - 40 - h / 2))
                .collect();
            let cc = [w / 2, h / 2];
            let side = (2 * half / step + 1) as usize;
            let mut want = Vec::new();
            let mut iy = -half;
            while iy <= half {
                let mut ix = -half;
                while ix <= half {
                    let mut sum = 0u32;
                    for &(ox, oy) in &offsets {
                        let (x, y) = (cc[0] + ix as i64 + ox, cc[1] + iy as i64 + oy);
                        if x >= 0 && y >= 0 && x < w && y < h {
                            sum += grid.cells[(y * w + x) as usize] as u32;
                        }
                    }
                    want.push(sum);
                    ix += step;
                }
                iy += step;
            }
            assert_eq!(want.len(), side * side);
            let mut got = WindowSums::default();
            // Twice: nothing may stay from the window before.
            for _ in 0..2 {
                got.fill(&grid, &offsets, cc, half, step);
                assert_eq!(got.sums, want, "{half} {step}");
            }
        }
    }

    #[test]
    fn window_sums_hold_more_points_than_a_lane() {
        let points: Vec<[f64; 2]> = (0..40).map(|i| [i as f64 * 0.01, 0.0]).collect();
        let grid = LikelihoodGrid2d::new(&points, 0.01, 0.03, [0.0; 2]).unwrap();
        let at = grid.cells.iter().position(|&v| v == OCCUPIED).unwrap();
        let cc = [(at % grid.width) as i64 + 2, (at / grid.width) as i64];
        let mut got = WindowSums::default();
        got.fill(&grid, &vec![(0, 0); 2000], cc, 1, 1);
        assert_eq!(got.sums[4], 2000 * OCCUPIED as u32);
    }

    /// The grid as it is defined: every point stamps its whole kernel.
    fn stamped(points: &[[f64; 2]], sigma: f64, grid: &LikelihoodGrid2d) -> Vec<u8> {
        let (k, r) = (grid.k as i64, grid.resolution);
        let mut cells = vec![0u8; grid.width * grid.height];
        for p in points {
            let cx = ((p[0] - grid.origin[0]) / r).floor() as i64;
            let cy = ((p[1] - grid.origin[1]) / r).floor() as i64;
            for dy in -k..=k {
                for dx in -k..=k {
                    let d2 = (dx * dx + dy * dy) as f64 * r * r;
                    let v = (-d2 / (2.0 * sigma * sigma)).exp() * OCCUPIED as f64;
                    let at = (cy + dy) as usize * grid.width + (cx + dx) as usize;
                    cells[at] = cells[at].max(v.round() as u8);
                }
            }
        }
        cells
    }

    #[test]
    fn rebuild_stamps_every_point() {
        let mut rnd = rng(11);
        let noisy: Vec<[f64; 2]> = room()
            .iter()
            .map(|p| p.map(|v| v + 0.03 * (rnd() - 0.5)))
            .collect();
        // Kernels of 1, 3, 5, 13, 17 and 41 cells: below and past the width of
        // one and two vectors.
        for sigma in [0.002, 0.004, 0.01, 0.03, 0.04, 0.1] {
            let mut grid = LikelihoodGrid2d::new(&noisy, 0.01, sigma, [0.3, -0.2]).unwrap();
            for points in [&noisy[..], &noisy[..1], &[], &noisy[..90]] {
                grid.rebuild(points, [0.017, 0.4]).unwrap();
                assert_eq!(grid.cells.len(), grid.width * grid.height);
                assert!(grid.cells == stamped(points, sigma, &grid), "{sigma}");
            }
        }
    }

    /// The row of the kernel is wider than what is left of the grid.
    #[test]
    fn a_grid_smaller_than_a_vector_holds_its_kernel() {
        let (points, sigma) = ([[0.5, 0.5]], 0.1);
        let grid = LikelihoodGrid2d::new(&points, 1.0, sigma, [0.0; 2]).unwrap();
        assert!(grid.cells == stamped(&points, sigma, &grid));
    }

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A room with irregular clutter: four walls and random boxes' faces,
    /// sampled every ~1 cm.
    fn room() -> Vec<[f64; 2]> {
        let mut rnd = rng(3);
        let mut pts = Vec::new();
        let seg = |a: [f64; 2], b: [f64; 2], pts: &mut Vec<[f64; 2]>| {
            let n = (((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt() / 0.01) as usize;
            for i in 0..=n {
                let t = i as f64 / n as f64;
                pts.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        };
        seg([-3.0, -2.0], [4.0, -2.0], &mut pts);
        seg([4.0, -2.0], [4.0, 3.0], &mut pts);
        seg([4.0, 3.0], [-3.0, 3.0], &mut pts);
        seg([-3.0, 3.0], [-3.0, -2.0], &mut pts);
        for _ in 0..6 {
            let (x, y) = (rnd() * 5.0 - 2.5, rnd() * 3.5 - 1.5);
            let (w, h) = (0.2 + rnd() * 0.4, 0.2 + rnd() * 0.4);
            seg([x, y], [x + w, y], &mut pts);
            seg([x + w, y], [x + w, y + h], &mut pts);
        }
        pts
    }

    fn se2(x: f64, y: f64, th: f64) -> SE3F64 {
        SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, th)),
            Vec3F64::new(x, y, 0.0),
        )
    }

    fn yaw(p: &SE3F64) -> f64 {
        let r = p.r.matrix();
        r.x_axis.y.atan2(r.x_axis.x)
    }

    /// The scan in the sensor frame of `pose`.
    fn local(map: &[[f64; 2]], pose: &SE3F64) -> Vec<[f64; 2]> {
        let inv = pose.inverse();
        map.iter()
            .map(|p| {
                let q = inv.r * Vec3F64::new(p[0], p[1], 0.0) + inv.t;
                [q.x, q.y]
            })
            .collect()
    }

    /// Kernel values are Karto's `round(100 exp(-d² / 2σ²))`, half-width
    /// `round(2σ / r)` = 6 cells at r = 1 cm, σ = 3 cm.
    #[test]
    fn kernel_matches_karto() {
        let g = LikelihoodGrid2d::new(&[[0.0, 0.0]], 0.01, 0.03, [0.0, 0.0]).unwrap();
        let at = |i: f64, j: f64| g.value([i * 0.01, j * 0.01]).unwrap();
        assert_eq!(at(0.0, 0.0), 100);
        // exp(-1e-4 / 1.8e-3) = 0.9459.
        assert_eq!(at(1.0, 0.0), 95);
        // exp(-(25 + 9) e-4 / 1.8e-3) = 0.1512.
        assert_eq!(at(5.0, 3.0), 15);
        assert_eq!(
            at(6.0, 0.0),
            ((-36e-4f64 / 1.8e-3).exp() * 100.0).round() as u8
        );
        assert_eq!(at(7.0, 0.0), 0);
        // Max, not sum, where two stamps overlap.
        let g2 = LikelihoodGrid2d::new(&[[0.0, 0.0], [0.02, 0.0]], 0.01, 0.03, [0.0, 0.0]).unwrap();
        assert_eq!(g2.value([0.01, 0.0]).unwrap(), 95);
    }

    /// A cell centre sits on the anchor: the cell of a point at the anchor
    /// spans ±r/2 around it.
    #[test]
    fn anchor_is_a_cell_centre() {
        let a = [0.123_4, -5.678_9];
        let g = LikelihoodGrid2d::new(&[a], 0.01, 0.03, a).unwrap();
        assert_eq!(g.value([a[0] + 0.0049, a[1] - 0.0049]).unwrap(), 100);
        assert_eq!(g.value([a[0] + 0.0051, a[1]]).unwrap(), 95);
        assert_eq!(g.value([a[0] - 0.0051, a[1]]).unwrap(), 95);
    }

    #[test]
    fn new_checks_arguments() {
        let p = [[0.0, 0.0]];
        assert_eq!(
            LikelihoodGrid2d::new(&p, 0.0, 0.03, [0.0; 2]).unwrap_err(),
            CorrelativeError::InvalidResolution(0.0)
        );
        assert!(matches!(
            LikelihoodGrid2d::new(&p, 0.01, f64::NAN, [0.0; 2]),
            Err(CorrelativeError::InvalidSigma(_))
        ));
        assert_eq!(
            LikelihoodGrid2d::new(&[[f64::INFINITY, 0.0]], 0.01, 0.03, [0.0; 2]).unwrap_err(),
            CorrelativeError::NonFinite
        );
        assert!(LikelihoodGrid2d::new(&[], 0.01, 0.03, [0.0; 2]).is_ok());
    }

    /// `beam_count` counts the misses Karto counts: a scan with `beam_count`
    /// twice its length matches exactly like the scan padded with as many
    /// beams that hit nothing. Fewer beams than points is an error.
    #[test]
    fn beam_count_scales_the_response() {
        let map = room();
        let truth = se2(0.41, -0.3, 0.2);
        let guess = se2(0.38, -0.26, 0.15);
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [guess.t.x, guess.t.y]).unwrap();
        let scan = local(&map, &truth);
        let base = correlative_match(&grid, &scan, &guess, &CorrelativeParams::default()).unwrap();
        let p = |n| CorrelativeParams {
            beam_count: Some(n),
            ..Default::default()
        };
        let same = correlative_match(&grid, &scan, &guess, &p(scan.len())).unwrap();
        assert_eq!(same.response.to_bits(), base.response.to_bits());
        assert_eq!(same.covariance, base.covariance);
        let half = correlative_match(&grid, &scan, &guess, &p(2 * scan.len())).unwrap();
        // Out-of-range beams: far off the grid at every candidate.
        let padded: Vec<[f64; 2]> = scan
            .iter()
            .copied()
            .chain(std::iter::repeat_n([1e4, 0.0], scan.len()))
            .collect();
        let misses =
            correlative_match(&grid, &padded, &guess, &CorrelativeParams::default()).unwrap();
        assert_eq!(half.response.to_bits(), misses.response.to_bits());
        assert_eq!(half.covariance, misses.covariance);
        assert_eq!(half.pose.t, misses.pose.t);
        assert!((half.response - base.response / 2.0).abs() < 1e-12);
        assert!((half.pose.t - base.pose.t).length() < 1e-9);
        assert!((yaw(&half.pose) - yaw(&base.pose)).abs() < 1e-9);
        // The band below the best is fixed, so a lower response widens the
        // yaw spread.
        assert!(half.covariance[2][2] >= base.covariance[2][2]);
        assert_eq!(
            correlative_match(&grid, &scan, &guess, &p(scan.len() - 1)).unwrap_err(),
            CorrelativeError::InvalidParams("beam_count")
        );
    }

    /// Offsets inside the window come back within a cell and a fine angle
    /// step, from a guess that is off by up to 12 cm and 15°.
    #[test]
    fn recovers_known_offsets() {
        let map = room();
        for (i, &(dx, dy, dth)) in [(0.07, -0.05, 0.12), (-0.12, 0.03, -0.26), (0.0, 0.11, 0.05)]
            .iter()
            .enumerate()
        {
            let truth = se2(0.4 + 0.01 * i as f64, -0.3, 0.2);
            let guess = se2(0.4 + 0.01 * i as f64 - dx, -0.3 - dy, 0.2 - dth);
            let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [guess.t.x, guess.t.y]).unwrap();
            let scan = local(&map, &truth);
            let res =
                correlative_match(&grid, &scan, &guess, &CorrelativeParams::default()).unwrap();
            let e = (res.pose.t - truth.t).length();
            let eth = (yaw(&res.pose) - yaw(&truth)).abs();
            assert!(e <= 0.0101, "case {i}: {e}");
            assert!(
                eth <= 0.2001f64.to_radians(),
                "case {i}: {}",
                eth.to_degrees()
            );
            assert!(res.response > 0.9, "case {i}: {}", res.response);
        }
    }

    #[test]
    fn covariance_is_symmetric_and_positive() {
        let map = room();
        let truth = se2(0.4, -0.3, 0.2);
        let guess = se2(0.45, -0.32, 0.25);
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [guess.t.x, guess.t.y]).unwrap();
        let res = correlative_match(
            &grid,
            &local(&map, &truth),
            &guess,
            &CorrelativeParams::default(),
        )
        .unwrap();
        let c = res.covariance;
        for i in 0..3 {
            assert!(c[i][i] > 0.0 && c[i][i] < MAX_VARIANCE, "{c:?}");
            for (j, row) in c.iter().enumerate() {
                assert_eq!(c[i][j], row[i]);
            }
        }
        assert!(c[0][1].powi(2) < c[0][0] * c[1][1], "{c:?}");
    }

    /// Two long walls along x pin y but not x: the covariance says so.
    #[test]
    fn corridor_covariance_is_long_along_the_corridor() {
        let mut map = Vec::new();
        for i in 0..=1000 {
            let x = -5.0 + i as f64 * 0.01;
            map.push([x, 1.0]);
            map.push([x, -1.0]);
        }
        let truth = se2(0.0, 0.0, 0.0);
        let scan: Vec<[f64; 2]> = local(&map, &truth)
            .into_iter()
            .filter(|p| p[0].abs() < 2.0)
            .collect();
        let guess = se2(0.04, 0.02, 0.0);
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [guess.t.x, guess.t.y]).unwrap();
        let res = correlative_match(&grid, &scan, &guess, &CorrelativeParams::default()).unwrap();
        let c = res.covariance;
        assert!(c[0][0] > 10.0 * c[1][1], "{c:?}");
        assert!(
            (res.pose.t.y - truth.t.y).abs() <= 0.0101,
            "{}",
            res.pose.t.y
        );
    }

    /// Posts every 20 cm along a wall: shifts of one period along it match
    /// equally well, and only the odometry penalty picks the one nearest the
    /// guess.
    #[test]
    fn penalty_breaks_periodic_ambiguity() {
        // Posts every 20 cm along y = 1, and a plain wall at y = -1.
        let mut map = Vec::new();
        for i in -15..=15 {
            let x = i as f64 * 0.2;
            map.push([x, 1.0]);
            map.push([x, 1.01]);
        }
        for i in 0..=600 {
            map.push([-3.0 + i as f64 * 0.01, -1.0]);
        }
        let truth = se2(0.2, 0.0, 0.0);
        let scan: Vec<[f64; 2]> = local(&map, &truth)
            .into_iter()
            .filter(|p| p[0].abs() < 2.5)
            .collect();
        // Shifts 0 and 0.2 both fit; each guess gets the one nearer to it.
        for (g, want) in [(0.13, 0.2), (0.07, 0.0)] {
            let guess = se2(g, 0.0, 0.0);
            let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [g, 0.0]).unwrap();
            let res =
                correlative_match(&grid, &scan, &guess, &CorrelativeParams::default()).unwrap();
            assert!(
                (res.pose.t.x - want).abs() <= 0.0101,
                "guess {g}: {:?}",
                res.pose.t
            );
        }
    }

    /// The same pose for any thread count.
    #[test]
    fn thread_count_does_not_change_the_result() {
        let map = room();
        let truth = se2(0.43, -0.28, 0.31);
        let guess = se2(0.4, -0.3, 0.2);
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [0.4, -0.3]).unwrap();
        let scan = local(&map, &truth);
        let run = |n: usize| {
            crate::parallel::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| correlative_match(&grid, &scan, &guess, &CorrelativeParams::default()))
                .unwrap()
        };
        let (a, b) = (run(1), run(4));
        assert_eq!(a.pose.t.to_array(), b.pose.t.to_array());
        assert_eq!(yaw(&a.pose).to_bits(), yaw(&b.pose).to_bits());
        assert_eq!(a.response.to_bits(), b.response.to_bits());
    }

    /// A wall seen from the front is kept; seen from behind, it is dropped.
    #[test]
    fn facing_points_drops_back_faces() {
        // Beam order sweeps counter-clockwise around the origin: a wall at
        // x = 1 from y = -1 to 1 turns counter-clockwise, so it faces it.
        let wall: Vec<[f64; 2]> = (0..=20).map(|i| [1.0, -1.0 + i as f64 * 0.15]).collect();
        // As in Karto, the points after the last decided segment (here the
        // last one) are never flushed.
        let front = facing_points(&wall, [0.0, 0.0]);
        assert_eq!(front, wall[..20].to_vec());
        // From behind (x = 2) the same order turns clockwise: nothing kept.
        assert!(facing_points(&wall, [2.0, 0.0]).is_empty());
        assert!(facing_points(&[], [0.0, 0.0]).is_empty());
    }
    /// open_karto's `MatchScan` on the same inputs (see `correlative_karto`):
    /// the same pose and covariance.
    #[test]
    fn matches_open_karto() {
        use super::karto::{BASE, COV, GUESS, MEAN, SCAN};
        let view = [GUESS[0], GUESS[1]];
        // Karto filters each base scan on its own.
        let map: Vec<[f64; 2]> = BASE
            .chunks(BASE.len() / 3)
            .flat_map(|s| facing_points(s, view))
            .collect();
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, view).unwrap();
        let guess = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, GUESS[2])),
            Vec3F64::new(GUESS[0], GUESS[1], 0.0),
        );
        let res = correlative_match(&grid, &SCAN, &guess, &CorrelativeParams::default()).unwrap();
        let got = [res.pose.t.x, res.pose.t.y, yaw(&res.pose)];
        for (g, m) in got.iter().zip(MEAN) {
            assert!((g - m).abs() < 1e-9, "{got:?} vs {MEAN:?}");
        }
        let pairs = res.covariance.iter().flatten().zip(COV.iter().flatten());
        for (c, k) in pairs {
            assert!((c - k).abs() <= 1e-9 * k.abs(), "{c} vs {k}");
        }
    }

    /// `rebuild` after a bigger build gives the same cells as `new`.
    #[test]
    fn rebuild_matches_new() {
        let big = room();
        let small: Vec<[f64; 2]> = big.iter().copied().filter(|p| p[0] < 0.5).collect();
        let mut grid = LikelihoodGrid2d::new(&big, 0.01, 0.03, [0.003, -0.002]).unwrap();
        grid.rebuild(&small, [0.2, 0.1]).unwrap();
        let fresh = LikelihoodGrid2d::new(&small, 0.01, 0.03, [0.2, 0.1]).unwrap();
        assert_eq!(
            (grid.origin, grid.width, grid.height),
            (fresh.origin, fresh.width, fresh.height)
        );
        assert!(grid.cells == fresh.cells);
        // A failed rebuild leaves the grid as it was.
        assert_eq!(
            grid.rebuild(&[[f64::NAN, 0.0]], [0.0, 0.0]),
            Err(CorrelativeError::NonFinite)
        );
        assert!(grid.cells == fresh.cells);
    }

    /// A far outlier is an error, not a gigabyte grid.
    #[test]
    fn huge_grid_is_an_error() {
        let pts = [[0.0, 0.0], [1e4, 1e4]];
        assert!(matches!(
            LikelihoodGrid2d::new(&pts, 0.01, 0.03, [0.0, 0.0]),
            Err(CorrelativeError::GridTooLarge(_))
        ));
        assert!(matches!(
            LikelihoodGrid2d::new(&pts[..1], 0.01, 1e3, [0.0, 0.0]),
            Err(CorrelativeError::GridTooLarge(_))
        ));
    }

    /// The penalty never falls below its floors: floors of 1 leave no penalty,
    /// however narrow the variances.
    #[test]
    fn penalty_stops_at_its_floors() {
        let map = room();
        let truth = se2(0.5, -0.38, 0.35);
        let guess = se2(0.4, -0.3, 0.2);
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [0.4, -0.3]).unwrap();
        let scan = local(&map, &truth);
        let run = |min_distance_penalty, min_angle_penalty, penalize| {
            let params = CorrelativeParams {
                penalize,
                distance_variance: 1e-4,
                angle_variance: 1e-4,
                min_distance_penalty,
                min_angle_penalty,
                ..Default::default()
            };
            correlative_match(&grid, &scan, &guess, &params).unwrap()
        };
        let (free, floored) = (run(0.0, 0.0, false), run(1.0, 1.0, true));
        assert_eq!(floored.pose.t.to_array(), free.pose.t.to_array());
        assert_eq!(yaw(&floored.pose).to_bits(), yaw(&free.pose).to_bits());
        assert_eq!(floored.response.to_bits(), free.response.to_bits());
        // One floor at a time: the other term still holds the pose back.
        assert!(run(0.0, 1.0, true).response < free.response);
        assert!(run(1.0, 0.0, true).response < free.response);
    }

    /// Bad windows, steps, penalties and inputs are errors.
    #[test]
    fn rejects_bad_params_and_inputs() {
        let map = room();
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [0.0, 0.0]).unwrap();
        let scan = local(&map, &SE3F64::IDENTITY);
        let id = SE3F64::IDENTITY;
        let d = CorrelativeParams::default();
        let bad = [
            CorrelativeParams {
                fine_angle_step: 0.0,
                ..d
            },
            CorrelativeParams {
                coarse_angle_step: f64::NAN,
                ..d
            },
            CorrelativeParams {
                linear_window: -0.1,
                ..d
            },
            CorrelativeParams {
                angular_window: f64::INFINITY,
                ..d
            },
            CorrelativeParams {
                distance_variance: 0.0,
                ..d
            },
            CorrelativeParams {
                min_angle_penalty: 1.5,
                ..d
            },
            CorrelativeParams {
                fine_angle_step: 1e-12,
                ..d
            },
            CorrelativeParams {
                linear_window: 1e3,
                ..d
            },
            // Each limit holds, but 20001 angles x 501^2 cells do not.
            CorrelativeParams {
                linear_window: 5.0,
                angular_window: 1.0,
                coarse_angle_step: 1e-4,
                fine_angle_step: 1e-4,
                ..d
            },
        ];
        for p in &bad {
            assert!(
                matches!(
                    correlative_match(&grid, &scan, &id, p),
                    Err(CorrelativeError::InvalidParams(_))
                ),
                "{p:?}"
            );
        }
        let mut nan = scan.clone();
        nan[3] = [f64::NAN, 0.0];
        assert_eq!(
            correlative_match(&grid, &nan, &id, &d).err(),
            Some(CorrelativeError::NonFinite)
        );
        let off = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.004, 0.0, 0.0));
        assert_eq!(
            correlative_match(&grid, &scan, &off, &d).err(),
            Some(CorrelativeError::OffLattice)
        );
        let on = grid.snap([0.004, 0.0]);
        let on = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(on[0], on[1], 0.0));
        assert!(correlative_match(&grid, &scan, &on, &d).is_ok());
        assert_eq!(
            correlative_match(&grid, &[], &id, &d).err(),
            Some(CorrelativeError::EmptyScan)
        );
        // A far but finite point or guess is refused, not scored.
        let mut far = scan.clone();
        far[3] = [1e20, 0.0];
        assert_eq!(
            correlative_match(&grid, &far, &id, &d).err(),
            Some(CorrelativeError::TooFar)
        );
        let at = grid.snap([1e15, 0.0]);
        let at = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(at[0], at[1], 0.0));
        assert_eq!(
            correlative_match(&grid, &scan, &at, &d).err(),
            Some(CorrelativeError::TooFar)
        );
        // A grid point past MAX_COORD_CELLS is refused, leaving the grid as is.
        let mut g = grid.clone();
        assert_eq!(
            g.rebuild(&[[1e20, 1e20]], [1e20, 1e20]).err(),
            Some(CorrelativeError::TooFar)
        );
        assert_eq!(g.cells, grid.cells);
    }

    /// A guess yaw near ±π: the candidate angles cross the wrap.
    #[test]
    fn matches_across_the_yaw_wrap() {
        let map = room();
        let truth = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, -3.13)),
            Vec3F64::new(0.5, 0.3, 0.0),
        );
        let guess = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 3.13)),
            Vec3F64::new(0.5, 0.3, 0.0),
        );
        let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [0.5, 0.3]).unwrap();
        let res = correlative_match(
            &grid,
            &local(&map, &truth),
            &guess,
            &CorrelativeParams::default(),
        )
        .unwrap();
        let d = (yaw(&res.pose) - yaw(&truth) + PI).rem_euclid(TAU) - PI;
        assert!(d.abs() <= 0.2001f64.to_radians(), "{}", yaw(&res.pose));
        assert!((res.pose.t - truth.t).length() <= 0.0101);
        assert!(res.covariance[2][2] < 1e-3, "{:?}", res.covariance);
    }

    /// Non-finite points are skipped, even first.
    #[test]
    fn facing_points_skips_non_finite() {
        let wall: Vec<[f64; 2]> = (0..10).map(|i| [1.0, -0.5 + i as f64 * 0.11]).collect();
        let mut with_nan = vec![[f64::NAN, f64::NAN]];
        with_nan.extend_from_slice(&wall[..5]);
        with_nan.push([f64::INFINITY, 0.0]);
        with_nan.extend_from_slice(&wall[5..]);
        assert_eq!(
            facing_points(&with_nan, [0.0, 0.0]),
            facing_points(&wall, [0.0, 0.0])
        );
        assert!(!facing_points(&wall, [0.0, 0.0]).is_empty());
    }
}
