//! Sub-cell refinement of a grid scan match: Gauss-Newton on the likelihood
//! field of [`LikelihoodGrid2d`], and the information of the refined pose
//! from the scan alone.
//!
//! The field under a point `d` away from the nearest map surface is
//! `exp(-d² / 2σ²)`, so its log gradient gives `d` back. Each point measures
//! `d` only along its own surface normal: a wall seen as separate dots would
//! otherwise claim to fix the motion along the wall.

use kornia_algebra::SE3F64;
use nalgebra::{Matrix3, SymmetricEigen, Vector3};

use super::correlative::{
    checked_start, planar_pose, CorrelativeError, LikelihoodGrid2d, MAX_COORD_CELLS, OCCUPIED,
};

/// Log field two smear deviations from a surface, where the stamps end:
/// everything lower reads as this, so far points pull with zero force.
const LOG_FLOOR: f64 = -2.0;

/// Most neighbours on each side of a point in its line fit: bounds the work
/// on a scan with many points in one place.
const MAX_SIDE: usize = 32;

/// Fewest neighbours on each side: two points always fit a line.
const MIN_SIDE: usize = 2;

/// Largest width-to-length ratio (standard deviations) of a neighbourhood
/// that counts as a line. A right-angle corner has 0.5.
const MAX_LINE_RATIO: f64 = 0.3;

/// A direction is observed when its curvature is this many times what the
/// noise of the normals alone gives it. Pure noise gives about 1.
const MIN_CURVATURE_TO_NOISE: f64 = 10.0;

/// A direction is observed when its curvature is this many standard
/// deviations of the curvature's own sampling error away from zero.
const MIN_CURVATURE_SIGMAS: f64 = 3.0;

/// A Gauss-Newton step below this fraction of a cell has converged.
const STEP_TOLERANCE: f64 = 1e-3;

/// Settings of [`correlative_refine`].
#[derive(Debug, Clone, Copy)]
pub struct CorrelativeRefineParams {
    /// Most Gauss-Newton steps (20), with the one that only confirms that the
    /// pose has settled.
    pub max_iterations: usize,
    /// Reach, metres, to each side of a point of the line fit that gives its
    /// surface normal (0.1). Longer is less noisy, shorter keeps small
    /// objects. The fit ends after 32 points on each side, so its reach is
    /// shorter on a dense scan.
    pub normal_reach: f64,
}

impl Default for CorrelativeRefineParams {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            normal_reach: 0.1,
        }
    }
}

/// Buffers of [`correlative_refine`], reused between calls: no allocation
/// once they have grown to the scan size.
#[derive(Debug, Clone, Default)]
pub struct CorrelativeRefineScratch {
    lines: Vec<LinePoint>,
}

/// A scan point on a locally straight surface, sensor frame.
#[derive(Debug, Clone, Copy)]
struct LinePoint {
    p: [f64; 2],
    normal: [f64; 2],
    /// Variance of the normal's angle, rad².
    normal_variance: f64,
}

/// Result of [`correlative_refine`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CorrelativeRefineResult {
    /// Refined map-from-scan pose, a rotation about `z`; the input pose when
    /// `converged` is false. Along an unobserved direction it keeps the
    /// input.
    pub pose: SE3F64,
    /// Information of `[x, y, yaw]`: translation along the map axes, metres,
    /// and rotation about the sensor, radians. Exactly rank `rank`: zero
    /// along a direction the scan does not fix, such as the axis of a
    /// corridor. Never invert it without checking `rank`.
    pub information: [[f64; 3]; 3],
    /// Directions the scan fixes, 0 to 3.
    pub rank: usize,
    /// Points on a straight surface and near the map, those used.
    pub points: usize,
    /// False when too few points match, the field is flat under them, or the
    /// steps do not settle within the smear of the grid.
    pub converged: bool,
}

/// Sums over the points at one pose.
#[derive(Default)]
struct Normal {
    /// Curvature `Σ a J Jᵀ`, with `a` the response of `e` to a real
    /// distance: 1 on a thin surface, 0 where the field is flat.
    h: Matrix3<f64>,
    /// `h` without the points past the bend of the field, where `a` is
    /// negative: a step needs a positive curvature, the information does not
    /// get to leave them out.
    h_step: Matrix3<f64>,
    /// `Σ J e`, with `e` the distance to the surface along the normal.
    b: Vector3<f64>,
    /// `Σ e² J Jᵀ`: the scatter of `b`, whatever noise each surface has.
    ee: Matrix3<f64>,
    /// `Σ a² J Jᵀ`.
    aa: Matrix3<f64>,
    /// The part of `h` that the noise of the normals gives.
    noise: Matrix3<f64>,
    /// `Σ e²` and `Σ a²`.
    e2: f64,
    a2: f64,
    /// Root mean square range of the points, metres.
    lever: f64,
    n: usize,
}

/// `ln` of the bilinear field at `p` (map frame), in `[LOG_FLOOR, 0]`.
#[inline(always)]
fn log_field(grid: &LikelihoodGrid2d, p: [f64; 2]) -> f64 {
    let fx = (p[0] - grid.origin[0]) / grid.resolution - 0.5;
    let fy = (p[1] - grid.origin[1]) / grid.resolution - 0.5;
    // Written so that a NaN is off the grid too.
    let inside =
        fx >= 0.0 && fy >= 0.0 && fx < grid.width as f64 - 1.0 && fy < grid.height as f64 - 1.0;
    if !inside {
        return LOG_FLOOR;
    }
    let (ix, iy) = (fx as usize, fy as usize);
    let (u, v) = (fx - ix as f64, fy - iy as f64);
    let at = iy * grid.width + ix;
    let c = |i: usize| grid.cells[i] as f64;
    let low = c(at) + u * (c(at + 1) - c(at));
    let high = c(at + grid.width) + u * (c(at + grid.width + 1) - c(at + grid.width));
    ((low + v * (high - low)) / OCCUPIED as f64)
        .ln()
        .max(LOG_FLOOR)
}

/// The scan points whose neighbours in beam order form a line, with its
/// normal.
fn line_points(scan: &[[f64; 2]], reach: f64, out: &mut Vec<LinePoint>) {
    out.clear();
    let far = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) >= reach;
    for (i, &p) in scan.iter().enumerate() {
        // The nearest neighbours that reach far enough on each side.
        let side = |neighbours: &mut dyn Iterator<Item = &[f64; 2]>| {
            let mut count = 0;
            for &q in neighbours.take(MAX_SIDE) {
                count += 1;
                if count >= MIN_SIDE && far(q, p) {
                    break;
                }
            }
            count
        };
        let before = side(&mut scan[..i].iter().rev());
        let after = side(&mut scan[i + 1..].iter());
        if before < MIN_SIDE || after < MIN_SIDE {
            continue;
        }
        let near = &scan[i - before..=i + after];
        let n = near.len() as f64;
        let (mut mx, mut my) = (0.0, 0.0);
        for q in near {
            mx += q[0] - p[0];
            my += q[1] - p[1];
        }
        let (mx, my) = (mx / n, my / n);
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for q in near {
            let (dx, dy) = (q[0] - p[0] - mx, q[1] - p[1] - my);
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
        // Eigenvalues of the 2x2 scatter, and the angle of its long axis, in
        // closed form: this runs for every point.
        let half = 0.5 * (xx - yy);
        let root = half.hypot(xy);
        let mean = 0.5 * (xx + yy);
        let (wide, thin) = (mean + root, (mean - root).max(0.0));
        if !(wide > 0.0 && wide.is_finite() && thin <= MAX_LINE_RATIO * MAX_LINE_RATIO * wide) {
            continue;
        }
        let (s, co) = (0.5 * xy.atan2(half)).sin_cos();
        out.push(LinePoint {
            p,
            normal: [-s, co],
            normal_variance: thin / (n - 2.0) / wide,
        });
    }
}

/// Sums the points at `pose` `[x, y, yaw]`.
fn accumulate(grid: &LikelihoodGrid2d, lines: &[LinePoint], pose: [f64; 3]) -> Normal {
    let (s, c) = pose[2].sin_cos();
    // Half a smear between probes smooths over the cells and stays inside
    // the stamps.
    let step = (0.5 * grid.sigma).max(grid.resolution);
    let gain = grid.sigma * grid.sigma / (2.0 * step);
    let mut out = Normal::default();
    for l in lines {
        let r = [c * l.p[0] - s * l.p[1], s * l.p[0] + c * l.p[1]];
        let n = [
            c * l.normal[0] - s * l.normal[1],
            s * l.normal[0] + c * l.normal[1],
        ];
        let probe = |k: f64| {
            let d = k * step;
            log_field(grid, [pose[0] + r[0] + d * n[0], pose[1] + r[1] + d * n[1]])
        };
        let (m2, m1, m0, p1, p2) = (probe(-2.0), probe(-1.0), probe(0.0), probe(1.0), probe(2.0));
        if m2.max(m1).max(m0).max(p1).max(p2) <= LOG_FLOOR {
            continue;
        }
        let e = gain * (p1 - m1);
        // Change of `e` when the point really moves one step either way.
        let a = gain * (2.0 * m0 - m2 - p2) / (2.0 * step);
        let j = Vector3::new(n[0], n[1], n[1] * r[0] - n[0] * r[1]);
        // How `j` changes when the normal turns.
        let t = Vector3::new(-n[1], n[0], n[0] * r[0] + n[1] * r[1]);
        let jj = j * j.transpose();
        out.h += jj * a;
        out.h_step += jj * a.max(0.0);
        out.b += j * e;
        out.ee += jj * (e * e);
        out.aa += jj * (a * a);
        out.noise += t * t.transpose() * l.normal_variance;
        out.e2 += e * e;
        out.a2 += a * a;
        out.lever += r[0] * r[0] + r[1] * r[1];
        out.n += 1;
    }
    out.lever = (out.lever / out.n.max(1) as f64).sqrt();
    out
}

/// The directions the points fix: eigenvectors of the curvature, with yaw
/// measured as arc length at the mean range so all three have one unit.
struct Observed {
    /// Unit axes in the scaled space, zero columns for unobserved ones.
    axes: Matrix3<f64>,
    curvature: Vector3<f64>,
    scale: Matrix3<f64>,
    rank: usize,
}

impl Observed {
    /// The observed axes of the curvature `h` of `sums`. `None` when the
    /// points sit on the sensor and give no scale.
    fn new(sums: &Normal, h: &Matrix3<f64>) -> Option<Self> {
        let scale = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, 1.0 / sums.lever));
        let h = scale * h * scale;
        let noise = scale * sums.noise * scale;
        let aa = scale * sums.aa * scale;
        if !h.iter().chain(noise.iter()).all(|v| v.is_finite()) {
            return None;
        }
        let eigen = SymmetricEigen::new(h);
        let mut out = Self {
            axes: Matrix3::zeros(),
            curvature: Vector3::zeros(),
            scale,
            rank: 0,
        };
        for k in 0..3 {
            let u = eigen.eigenvectors.column(k);
            let w = eigen.eigenvalues[k];
            // The last term is the rounding of the sums.
            let least = (MIN_CURVATURE_TO_NOISE * u.dot(&(noise * u)))
                .max(MIN_CURVATURE_SIGMAS * u.dot(&(aa * u)).max(0.0).sqrt())
                .max(1e-9 * sums.n as f64);
            if w > least {
                out.axes.set_column(out.rank, &u);
                out.curvature[out.rank] = w;
                out.rank += 1;
            }
        }
        Some(out)
    }

    /// The Gauss-Newton step in the scaled space: zero along unobserved axes.
    fn step(&self, b: &Vector3<f64>) -> Vector3<f64> {
        let mut along = self.axes.transpose() * (self.scale * b);
        for k in 0..self.rank {
            along[k] /= self.curvature[k];
        }
        self.axes * along
    }

    /// The part of a motion `[x, y, yaw]` along the observed axes.
    fn project(&self, motion: &Vector3<f64>) -> Vector3<f64> {
        let scaled = motion.component_div(&self.scale.diagonal());
        self.scale * (self.axes * (self.axes.transpose() * scaled))
    }

    /// Inverse of the step's covariance `H⁻¹ S H⁻¹` within the observed
    /// axes, `S` being the scatter of `b`.
    fn information(&self, sums: &Normal, least_variance: f64) -> Option<Matrix3<f64>> {
        let n = sums.n as f64;
        // Three parameters were fitted to these residuals.
        let ee = sums.ee * (n / (n - 3.0));
        let missing = (least_variance - sums.e2 / sums.a2).max(0.0);
        let s = self.axes.transpose() * self.scale * (ee + sums.aa * missing);
        let mut s = s * self.scale * self.axes;
        // Unused axes are zero: fill their diagonal so the inverse exists.
        for k in self.rank..3 {
            s[(k, k)] = 1.0;
        }
        let half = self.axes * Matrix3::from_diagonal(&self.curvature);
        // From arc length back to radians.
        let back = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sums.lever));
        let out = back * half * s.try_inverse()? * half.transpose() * back;
        // Exactly symmetric, whatever the rounding.
        let out = (out + out.transpose()) * 0.5;
        out.iter().all(|v| v.is_finite()).then_some(out)
    }
}

/// Refines a pose of [`correlative_match`](super::correlative_match) below
/// the grid cell, and gives its information.
///
/// Gauss-Newton on the distances from the scan points to the map surface,
/// read from the likelihood field along each point's surface normal. The
/// normals come from line fits over neighbouring points of the scan. Only
/// the grid and the scan enter: neither the motion guess of the search nor
/// its penalty is in the pose or in the information, so an odometry edge can
/// be added beside this one without counting odometry twice.
///
/// `information` is `H S⁻¹ H`: the Gauss-Newton Hessian `H` scaled by the
/// noise `S` of the points about the map surface, which is measured from the
/// residuals and is on average never below that of a position rounded to a
/// cell. It takes the errors of the points as independent. An error they
/// share, such as a wall whose map cells are all rounded the same way (up to
/// half a cell) or a wrong sensor mount, is not in it.
///
/// The range noise must stay well below the reach of the line fits. Above
/// that only the neighbourhoods that look straight by chance are left, fewer
/// than half of the scan points are used (`points`), and a corridor can get
/// information along its axis.
///
/// # Arguments
///
/// * `grid` - The local map the pose was matched against. Its smear must be
///   no smaller than a cell and no thinner than the walls of the map: on a
///   field that is flat on top, `rank` drops or nothing settles.
/// * `scan` - Scan points in the sensor frame, metres, in beam order.
/// * `pose` - The matched map-from-scan pose, within about one smear
///   deviation of the truth; only its `x`, `y` and yaw are used.
/// * `params` - Step limit and reach of the line fits.
/// * `scratch` - Buffers kept between calls.
///
/// # Returns
///
/// The refined pose and its information. If the refinement does not settle,
/// the input pose with zero information and `converged` false.
///
/// # Errors
///
/// [`CorrelativeError::InvalidParams`] if `max_iterations` is 0 or
/// `normal_reach` is not finite and positive;
/// [`CorrelativeError::NonFinite`] for a non-finite scan point or pose;
/// [`CorrelativeError::EmptyScan`]; [`CorrelativeError::TooFar`] for a
/// coordinate more than [`MAX_COORD_CELLS`] cells away.
///
/// # Example
///
/// ```
/// use kornia_3d::registration::{
///     correlative_match, correlative_refine, CorrelativeParams, CorrelativeRefineParams,
///     CorrelativeRefineScratch, LikelihoodGrid2d,
/// };
/// use kornia_algebra::SE3F64;
///
/// // Two walls of a room, on cell centres, seen from (0.053, 0.034).
/// let mut map: Vec<[f64; 2]> = (0..200).map(|i| [i as f64 * 0.01, 1.0]).collect();
/// map.extend((0..200).map(|i| [2.0, 1.0 - i as f64 * 0.01]));
/// let scan: Vec<[f64; 2]> = map.iter().map(|p| [p[0] - 0.053, p[1] - 0.034]).collect();
/// let grid = LikelihoodGrid2d::new(&map, 0.01, 0.03, [0.0, 0.0])?;
/// let coarse = correlative_match(&grid, &scan, &SE3F64::IDENTITY, &CorrelativeParams::default())?;
///
/// let mut scratch = CorrelativeRefineScratch::default();
/// let fine = correlative_refine(
///     &grid,
///     &scan,
///     &coarse.pose,
///     &CorrelativeRefineParams::default(),
///     &mut scratch,
/// )?;
/// assert!(fine.converged && fine.rank == 3);
/// assert!((fine.pose.t.x - 0.053).abs() < 0.002 && (fine.pose.t.y - 0.034).abs() < 0.002);
/// # Ok::<(), kornia_3d::registration::CorrelativeError>(())
/// ```
pub fn correlative_refine(
    grid: &LikelihoodGrid2d,
    scan: &[[f64; 2]],
    pose: &SE3F64,
    params: &CorrelativeRefineParams,
    scratch: &mut CorrelativeRefineScratch,
) -> Result<CorrelativeRefineResult, CorrelativeError> {
    if params.max_iterations == 0 {
        return Err(CorrelativeError::InvalidParams("max_iterations"));
    }
    if !(params.normal_reach.is_finite() && params.normal_reach > 0.0) {
        return Err(CorrelativeError::InvalidParams("normal_reach"));
    }
    let start = checked_start(pose, scan)?;
    let far = |v: f64| v.abs() / grid.resolution > MAX_COORD_CELLS;
    if far(start[0]) || far(start[1]) || scan.iter().any(|q| far(q[0].hypot(q[1]))) {
        return Err(CorrelativeError::TooFar);
    }

    line_points(scan, params.normal_reach, &mut scratch.lines);
    let mut at = start;
    let mut sums = accumulate(grid, &scratch.lines, at);
    for _ in 0..params.max_iterations {
        // Three unknowns: the residual variance needs more points than that.
        if sums.n <= 3 {
            break;
        }
        let Some(observed) = Observed::new(&sums, &sums.h_step).filter(|o| o.rank > 0) else {
            break;
        };
        let step = observed.step(&sums.b);
        let d = observed.scale * step;
        for (v, d) in at.iter_mut().zip(d.iter()) {
            *v += d;
        }
        let moved = (at[0] - start[0])
            .hypot(at[1] - start[1])
            .hypot((at[2] - start[2]) * sums.lever);
        // Past the smear the field no longer points to this surface. Also
        // stops on a NaN.
        if moved.is_nan() || moved > 2.0 * grid.sigma {
            break;
        }
        if step.norm() <= STEP_TOLERANCE * grid.resolution {
            // The variance of a position rounded to a cell.
            let rounding = grid.resolution * grid.resolution / 12.0;
            let Some((observed, info)) = Observed::new(&sums, &sums.h)
                .filter(|o| o.rank > 0)
                .and_then(|o| o.information(&sums, rounding).map(|i| (o, i)))
            else {
                break;
            };
            // An earlier step may have moved along a direction that turns out
            // not to be observed here.
            if observed.rank < 3 {
                let moved = Vector3::from_fn(|i, _| at[i] - start[i]);
                let kept = observed.project(&moved);
                at = std::array::from_fn(|i| start[i] + kept[i]);
            }
            return Ok(CorrelativeRefineResult {
                pose: planar_pose(at),
                information: std::array::from_fn(|i| std::array::from_fn(|j| info[(i, j)])),
                rank: observed.rank,
                points: sums.n,
                converged: true,
            });
        }
        sums = accumulate(grid, &scratch.lines, at);
    }
    Ok(CorrelativeRefineResult {
        pose: planar_pose(start),
        information: [[0.0; 3]; 3],
        rank: 0,
        points: sums.n,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::super::correlative::{correlative_match, CorrelativeParams};
    use super::*;
    use rand::{rngs::ChaCha12Rng, RngExt, SeedableRng};
    use std::f64::consts::TAU;

    type Wall = [[f64; 2]; 2];

    /// An L-shaped room, 7 m by 5 m, turned by `turn` against the grid.
    fn room(turn: f64) -> Vec<Wall> {
        let corners = [
            [-3.0, -2.0],
            [4.0, -2.0],
            [4.0, 1.0],
            [2.5, 1.0],
            [2.5, 3.0],
            [-3.0, 3.0],
        ];
        let (s, c) = turn.sin_cos();
        let turned = corners.map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1]]);
        (0..6).map(|i| [turned[i], turned[(i + 1) % 6]]).collect()
    }

    /// Two parallel walls, 2 m apart, without an end in range.
    fn corridor(turn: f64) -> Vec<Wall> {
        let (s, c) = turn.sin_cos();
        [-1.0, 1.0]
            .map(|y| [-60.0, 60.0].map(|x| [c * x - s * y, s * x + c * y]))
            .to_vec()
    }

    struct Sim {
        rng: ChaCha12Rng,
        walls: Vec<Wall>,
        beams: usize,
        /// Standard deviation of a range, metres.
        noise: f64,
    }

    impl Sim {
        fn new(walls: Vec<Wall>, seed: u64) -> Self {
            Self {
                rng: ChaCha12Rng::seed_from_u64(seed),
                walls,
                beams: 720,
                noise: 0.01,
            }
        }

        fn normal(&mut self) -> f64 {
            let (a, b): (f64, f64) = (self.rng.random(), self.rng.random());
            (-2.0 * (1.0 - a).ln()).sqrt() * (TAU * b).cos()
        }

        /// A full turn seen from `at` `[x, y, yaw]`, sensor frame, 25 m range.
        fn scan(&mut self, at: [f64; 3]) -> Vec<[f64; 2]> {
            let mut out = Vec::new();
            for i in 0..self.beams {
                let b = i as f64 / self.beams as f64 * TAU;
                let (dy, dx) = (at[2] + b).sin_cos();
                let mut range = f64::INFINITY;
                for [p, q] in &self.walls {
                    let e = [q[0] - p[0], q[1] - p[1]];
                    let to = [p[0] - at[0], p[1] - at[1]];
                    let den = dx * e[1] - dy * e[0];
                    let t = (to[0] * e[1] - to[1] * e[0]) / den;
                    let u = (to[0] * dy - to[1] * dx) / den;
                    if t > 0.0 && (0.0..=1.0).contains(&u) {
                        range = range.min(t);
                    }
                }
                if range < 25.0 {
                    let r = range + self.noise * self.normal();
                    out.push([r * b.cos(), r * b.sin()]);
                }
            }
            out
        }

        /// The map points of `n` scans along a short path.
        fn map(&mut self, n: usize) -> Vec<[f64; 2]> {
            let mut out = Vec::new();
            for i in 0..n {
                let at = [-0.7 + 0.05 * i as f64, 0.02 * i as f64, 0.3 * i as f64];
                let (s, c) = at[2].sin_cos();
                out.extend(
                    self.scan(at)
                        .iter()
                        .map(|p| [c * p[0] - s * p[1] + at[0], s * p[0] + c * p[1] + at[1]]),
                );
            }
            out
        }
    }

    const TRUTH: [f64; 3] = [0.313, 0.206, 0.4];

    /// Scans per statistic: a standard deviation to about 7 %.
    const TRIALS: usize = 100;

    /// Truth moved off the cell centres by up to 0.8 cells and 0.2°, as far
    /// as the grid search leaves it.
    fn start(sim: &mut Sim) -> [f64; 3] {
        let mut off = |w: f64| (sim.rng.random::<f64>() - 0.5) * 2.0 * w;
        [
            TRUTH[0] + off(0.008),
            TRUTH[1] + off(0.008),
            TRUTH[2] + off(0.0035),
        ]
    }

    fn grid(map: &[[f64; 2]], anchor: [f64; 3]) -> LikelihoodGrid2d {
        LikelihoodGrid2d::new(map, 0.01, 0.03, [anchor[0], anchor[1]]).unwrap()
    }

    fn refine(grid: &LikelihoodGrid2d, scan: &[[f64; 2]], at: [f64; 3]) -> CorrelativeRefineResult {
        correlative_refine(
            grid,
            scan,
            &planar_pose(at),
            &CorrelativeRefineParams::default(),
            &mut CorrelativeRefineScratch::default(),
        )
        .unwrap()
    }

    fn xyt(p: &SE3F64) -> [f64; 3] {
        let r = p.r.matrix();
        [p.t.x, p.t.y, r.x_axis.y.atan2(r.x_axis.x)]
    }

    /// Standard deviation per axis, and the distance and the angle from the
    /// mean that 95 % of the poses stay within.
    fn scatter(poses: &[[f64; 3]]) -> ([f64; 3], f64, f64) {
        let n = poses.len() as f64;
        let mean: [f64; 3] = std::array::from_fn(|a| poses.iter().map(|p| p[a]).sum::<f64>() / n);
        let sd = std::array::from_fn(|a| {
            (poses.iter().map(|p| (p[a] - mean[a]).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
        });
        let within = |f: &dyn Fn(&[f64; 3]) -> f64| {
            let mut d: Vec<f64> = poses.iter().map(f).collect();
            d.sort_by(f64::total_cmp);
            d[d.len() * 95 / 100]
        };
        (
            sd,
            within(&|p| (p[0] - mean[0]).hypot(p[1] - mean[1])),
            within(&|p| (p[2] - mean[2]).abs()),
        )
    }

    #[test]
    fn standstill_jitter_is_far_below_a_cell() {
        for turn in [0.0, 0.35] {
            let mut sim = Sim::new(room(turn), 1);
            let map = sim.map(20);
            let guess = [TRUTH[0] - 0.004, TRUTH[1] + 0.003, TRUTH[2] + 0.002];
            let grid = grid(&map, guess);
            let (mut coarse, mut fine) = (Vec::new(), Vec::new());
            for _ in 0..TRIALS {
                let scan = sim.scan(TRUTH);
                let params = CorrelativeParams::default();
                let m = correlative_match(&grid, &scan, &planar_pose(guess), &params).unwrap();
                coarse.push(xyt(&m.pose));
                let r = refine(&grid, &scan, xyt(&m.pose));
                assert!(r.converged && r.rank == 3);
                fine.push(xyt(&r.pose));
            }
            // 95 % of the poses: the largest shift is a property of the draw.
            let (_, hop, _) = scatter(&coarse);
            let (_, shift, angle) = scatter(&fine);
            // The grid search alone hops between cells.
            assert!(hop > 0.004, "{hop}");
            assert!(shift <= 0.002, "{shift}");
            assert!(angle <= 0.05f64.to_radians(), "{angle}");
        }
    }

    #[test]
    fn information_matches_the_real_scatter() {
        // The map is scanned again every few trials, so its noise is in the
        // scatter too.
        for (scans, noise) in [(1usize, 0.01), (20, 0.01), (20, 0.003)] {
            let mut sim = Sim::new(room(0.35), 2);
            sim.noise = noise;
            let (mut poses, mut variance, mut nees) = (Vec::new(), [0.0; 3], 0.0);
            let mut map = Vec::new();
            for k in 0..TRIALS {
                // About the same number of map points for each count.
                if k % scans.div_ceil(4) == 0 {
                    map = sim.map(scans);
                }
                let at = start(&mut sim);
                let r = refine(&grid(&map, at), &sim.scan(TRUTH), at);
                assert!(r.converged && r.rank == 3);
                let info = Matrix3::from_fn(|i, j| r.information[i][j]);
                assert_eq!(info, info.transpose());
                let cov = info.try_inverse().unwrap();
                (0..3).for_each(|a| variance[a] += cov[(a, a)] / TRIALS as f64);
                let p = xyt(&r.pose);
                let d = Vector3::from_fn(|a, _| p[a] - TRUTH[a]);
                nees += d.dot(&(info * d)) / (3 * TRIALS) as f64;
                poses.push(p);
            }
            let (sd, ..) = scatter(&poses);
            let ratio: [f64; 3] = std::array::from_fn(|a| variance[a].sqrt() / sd[a]);
            assert!(
                ratio.iter().all(|r| (0.5..=2.0).contains(r)),
                "{ratio:?}, {scans} scans"
            );
            // The same bound on whole poses, cross terms and bias included.
            assert!((0.25..=4.0).contains(&nees), "{nees}");
        }
    }

    #[test]
    fn a_perfect_match_is_no_better_than_a_cell() {
        // Every point on a cell centre: all residuals are 0.
        let mut points: Vec<[f64; 2]> = (0..200).map(|i| [0.01 * i as f64, 1.0]).collect();
        points.extend((0..200).map(|i| [2.0, 0.99 - 0.01 * i as f64]));
        let r = refine(&grid(&points, [0.0; 3]), &points, [0.0; 3]);
        assert!(r.converged && r.rank == 3);
        let best = r.points as f64 / (0.01 * 0.01 / 12.0);
        for a in 0..2 {
            let i = r.information[a][a];
            assert!(i > 0.1 * best && i < best, "{i} {best}");
        }
    }

    #[test]
    fn a_corridor_gives_no_information_along_its_axis() {
        for (turn, scans) in [(0.0, 1), (0.35, 1), (0.0, 20), (0.35, 20)] {
            let mut sim = Sim::new(corridor(turn), 3);
            let map = sim.map(scans);
            let axis = [f64::cos(turn), f64::sin(turn)];
            for _ in 0..20 {
                let mut at = start(&mut sim);
                at[0] += 0.02 * axis[0];
                at[1] += 0.02 * axis[1];
                let r = refine(&grid(&map, at), &sim.scan(TRUTH), at);
                assert!(r.converged);
                assert_eq!(r.rank, 2, "turn {turn}, {scans} scans");
                let info = Matrix3::from_fn(|i, j| r.information[i][j]);
                let eigen = SymmetricEigen::new(info);
                let k = eigen.eigenvalues.imin();
                assert!(eigen.eigenvalues[k].abs() < 1e-9 * eigen.eigenvalues.max());
                let u = eigen.eigenvectors.column(k);
                let along = (u[0] * axis[0] + u[1] * axis[1]).abs();
                assert!(along > 2f64.to_radians().cos(), "{along}");
                // Along the axis the pose stays where it came in; across it
                // is found.
                let p = xyt(&r.pose);
                let d = [p[0] - at[0], p[1] - at[1]];
                assert!((d[0] * axis[0] + d[1] * axis[1]).abs() < 1e-3, "{d:?}");
                let e = [p[0] - TRUTH[0], p[1] - TRUTH[1]];
                assert!((e[1] * axis[0] - e[0] * axis[1]).abs() < 4e-3, "{e:?}");
            }
        }
    }

    #[test]
    fn a_direction_lost_on_the_way_keeps_the_input() {
        // The end of a short wall fixes the axis of the corridor for some
        // steps and not for the last one.
        let axis = [f64::cos(0.35), f64::sin(0.35)];
        let place = |x: f64, y: f64| [axis[0] * x - axis[1] * y, axis[1] * x + axis[0] * y];
        let mut lost = 0;
        for seed in 0..14 {
            let mut walls = corridor(0.35);
            walls.push([place(4.6, -1.0), place(4.6, -0.45)]);
            let mut sim = Sim::new(walls, seed);
            let map = sim.map(4);
            let mut at = start(&mut sim);
            at[0] += 0.03 * axis[0];
            at[1] += 0.03 * axis[1];
            let r = refine(&grid(&map, at), &sim.scan(TRUTH), at);
            if !r.converged || r.rank != 2 {
                continue;
            }
            lost += 1;
            let p = xyt(&r.pose);
            let d = [p[0] - at[0], p[1] - at[1]];
            assert!((d[0] * axis[0] + d[1] * axis[1]).abs() < 1e-3, "{d:?}");
            let e = [p[0] - TRUTH[0], p[1] - TRUTH[1]];
            assert!((e[1] * axis[0] - e[0] * axis[1]).abs() < 4e-3, "{e:?}");
        }
        assert!(lost > 0);
    }

    #[test]
    fn noise_alone_is_not_information() {
        // Normals of so many beams on a near wall are poor, and their noise
        // adds up along the corridor.
        let mut sim = Sim::new(corridor(0.0), 3);
        (sim.beams, sim.noise) = (12_000, 0.015);
        let map = sim.map(1);
        for _ in 0..4 {
            let at = start(&mut sim);
            let r = refine(&grid(&map, at), &sim.scan(TRUTH), at);
            assert_eq!(r.rank, 2);
        }
        // Map points without any surface.
        let mut sim = Sim::new(room(0.35), 3);
        let map: Vec<[f64; 2]> = (0..200_000)
            .map(|_| [0, 1].map(|_| 10.0 * sim.rng.random::<f64>() - 5.0))
            .collect();
        let clutter = grid(&map, TRUTH);
        // A test at three standard deviations lets a few in a thousand
        // through in each direction.
        let mut claims = 0;
        for _ in 0..TRIALS {
            let at = [0, 1, 2].map(|a| TRUTH[a] + 0.5 * sim.rng.random::<f64>());
            claims += refine(&clutter, &sim.scan(TRUTH), at).rank;
        }
        assert!(claims <= TRIALS / 33, "{claims}");
    }

    #[test]
    fn the_pose_never_moves_past_the_smear() {
        // The scan is a whole smear and more away: a neighbouring wall or
        // nothing, never a confident pose far from the input.
        let mut sim = Sim::new(room(0.35), 10);
        let map = sim.map(2);
        let grid = grid(&map, TRUTH);
        for k in 0..60 {
            let (s, c) = (k as f64).sin_cos();
            let far = 0.04 + 0.002 * k as f64;
            let at = [TRUTH[0] + far * c, TRUTH[1] + far * s, TRUTH[2]];
            let r = refine(&grid, &sim.scan(TRUTH), at);
            assert!((r.pose.t.x - at[0]).hypot(r.pose.t.y - at[1]) <= 0.06);
        }
    }

    #[test]
    fn a_round_room_gives_no_information_on_yaw() {
        let circle: Vec<Wall> = (0..360)
            .map(|i| {
                [i, i + 1].map(|k| {
                    let (s, c) = f64::from(k).to_radians().sin_cos();
                    [TRUTH[0] + 3.0 * c, TRUTH[1] + 3.0 * s]
                })
            })
            .collect();
        let mut sim = Sim::new(circle, 4);
        let map = sim.map(5);
        let at = start(&mut sim);
        let r = refine(&grid(&map, at), &sim.scan(TRUTH), at);
        assert!(r.converged);
        assert_eq!(r.rank, 2);
        assert!(r.information[2][2] < 1e-3 * r.information[0][0]);
        assert!((r.pose.t.x - TRUTH[0]).hypot(r.pose.t.y - TRUTH[1]) < 2e-3);
    }

    #[test]
    fn the_start_is_not_in_the_result() {
        let mut sim = Sim::new(room(0.35), 5);
        let map = sim.map(10);
        let grid = grid(&map, TRUTH);
        let scan = sim.scan(TRUTH);
        let want = refine(&grid, &scan, TRUTH);
        for _ in 0..20 {
            let at = start(&mut sim);
            let got = refine(&grid, &scan, at);
            let (a, b) = (xyt(&want.pose), xyt(&got.pose));
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-4, "{a:?} {b:?}");
            assert!((a[2] - b[2]).abs() < 1e-4, "{a:?} {b:?}");
            let (a, b) = (want.information[0][0], got.information[0][0]);
            assert!((a / b - 1.0).abs() < 0.05, "{a} {b}");
        }
    }

    #[test]
    fn what_does_not_settle_returns_the_input_with_no_information() {
        let mut sim = Sim::new(room(0.0), 6);
        let map = sim.map(1);
        let grid = grid(&map, TRUTH);
        let scan = sim.scan(TRUTH);
        // Off the map, too few points for a line, all in one place, and on
        // the sensor.
        let cases: [(&[[f64; 2]], [f64; 3]); 4] = [
            (&scan, [900.0, -900.0, 0.0]),
            (&scan[..4], TRUTH),
            (&[[1.0, 1.0]; 2000], TRUTH),
            (&[[0.0, 0.0]; 50], TRUTH),
        ];
        for (scan, at) in cases {
            let r = refine(&grid, scan, at);
            assert!(!r.converged);
            assert_eq!((r.rank, r.information), (0, [[0.0; 3]; 3]));
            let p = xyt(&r.pose);
            assert!((0..3).all(|a| (p[a] - at[a]).abs() < 1e-12), "{p:?}");
        }
        // Points far from the map do not count as used.
        assert_eq!(refine(&grid, &scan, [900.0, -900.0, 0.0]).points, 0);
        // An empty map.
        let empty = LikelihoodGrid2d::new(&[], 0.01, 0.03, [0.0, 0.0]).unwrap();
        assert!(!refine(&empty, &scan, TRUTH).converged);
    }

    #[test]
    fn rejects_bad_params_and_inputs() {
        let mut sim = Sim::new(room(0.0), 7);
        let map = sim.map(1);
        let grid = grid(&map, TRUTH);
        let good = CorrelativeRefineParams::default();
        let run = |scan: &[[f64; 2]], pose: [f64; 3], params: &CorrelativeRefineParams| {
            let mut scratch = CorrelativeRefineScratch::default();
            correlative_refine(&grid, scan, &planar_pose(pose), params, &mut scratch).unwrap_err()
        };
        let one = [[1.0, 1.0]];
        for normal_reach in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let bad = CorrelativeRefineParams {
                normal_reach,
                ..good
            };
            let want = CorrelativeError::InvalidParams("normal_reach");
            assert_eq!(run(&one, TRUTH, &bad), want);
        }
        let bad = CorrelativeRefineParams {
            max_iterations: 0,
            ..good
        };
        let want = CorrelativeError::InvalidParams("max_iterations");
        assert_eq!(run(&one, TRUTH, &bad), want);
        assert_eq!(run(&[], TRUTH, &good), CorrelativeError::EmptyScan);
        for v in [f64::NAN, f64::INFINITY] {
            assert_eq!(run(&[[1.0, v]], TRUTH, &good), CorrelativeError::NonFinite);
            assert_eq!(run(&one, [v, 0.0, 0.0], &good), CorrelativeError::NonFinite);
        }
        assert_eq!(run(&[[1e300, 0.0]], TRUTH, &good), CorrelativeError::TooFar);
        assert_eq!(
            run(&one, [0.0, -1e300, 0.0], &good),
            CorrelativeError::TooFar
        );
    }

    #[test]
    fn any_finite_scan_gives_finite_output() {
        let mut sim = Sim::new(room(0.35), 8);
        let map = sim.map(2);
        let grid = grid(&map, TRUTH);
        for case in 0..300 {
            // Random points at every scale, in with real ones.
            let mut scan = sim.scan(TRUTH);
            scan.truncate(sim.rng.random_range(1..=720));
            let size = 10f64.powi(case % 14 - 5);
            for q in scan.iter_mut() {
                if sim.rng.random_bool(0.3) {
                    *q = [0, 1].map(|_| size * (sim.rng.random::<f64>() - 0.5));
                }
            }
            let r = refine(&grid, &scan, TRUTH);
            let info = Matrix3::from_fn(|i, j| r.information[i][j]);
            assert!(info.iter().all(|v| v.is_finite()));
            let eigen = SymmetricEigen::new(info).eigenvalues;
            assert!(eigen.min() >= -1e-9 * eigen.max(), "{eigen:?}");
            assert!(xyt(&r.pose).iter().all(|v| v.is_finite()));
        }
    }
}
