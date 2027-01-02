//! Generalized P3P (gP3P): the rig pose from three matches whose rays may
//! come from different cameras.
//!
//! The matches `(o_i, d_i, X_i)` (ray origin, unit bearing, world point) put
//! the rig-frame points at `P_i = o_i + λ_i d_i`. A rigid motion keeps the
//! distances, so each pair of matches gives a quadric in two depths,
//!
//! ```text
//! f_ij = |o_i + λ_i d_i − o_j − λ_j d_j|² − |X_i − X_j|² = 0,
//! ```
//!
//! Grunert's P3P equations when the origins coincide. The system has up to 8
//! solutions, the roots of an octic (Chen and Chang, "On pose recovery for
//! generalized visual sensors", TPAMI 2004; Nistér and Stewénius, "A minimal
//! solution to the generalised 3-point pose problem", JMIV 2007). Here the
//! octic comes from norms. For a fixed `λ1`, `f12` and `f13` are monic
//! quadratics `λ2² + p₁₂ λ2 + q₁₂` and `λ3² + p₁₃ λ3 + q₁₃`, and `f23` reduced
//! by them is `u + v λ3` with `u` and `v` linear in `λ2`. Its product over the
//! two roots `λ3` is `u² − p₁₃ u v + q₁₃ v²`, which `f12` reduces to `α + β λ2`;
//! the product of that over the two roots `λ2`, `α² − p₁₂ α β + q₁₂ β²`, is the
//! octic in `λ1`. Each positive root, and each critical point where the octic
//! nearly vanishes (a double root whose sign change rounding can hide), gives
//! with the positive roots of the two quadratics depths that Newton's method on
//! the three quadrics polishes and checks. The pose maps the world triangle onto
//! the rig one.
//!
//! [`generalized_dlt`] is the linear solve over six or more rays from any
//! cameras.

use super::{ray_residual_sq, spread_enough, PrefixSampler, RayMatch, RigPnPResult};
use crate::ba_affine::centroid_and_rms;
use crate::camera::{roots_between, roots_in};
use crate::pnp::PnPError;
use crate::pose::{quadratic_roots, Pose3d, ROOT_EPS};
use crate::ransac::{run, Estimator, RansacConfig, ThresholdConsensus};
use kornia_algebra::{Mat3F64, Vec3F64, SO3F64};
use nalgebra::{Matrix3, SMatrix, SVector, SymmetricEigen, Vector3};
use std::ops::{Add, Mul, Sub};

/// Solutions of the three quadrics at most (Bézout).
const MAX_SOLUTIONS: usize = 8;
/// Largest first depth searched, in units of the world points' spread.
const MAX_DEPTH: f64 = 1e6;
/// Largest residual, relative to the squared depths, of a root combination
/// worth polishing; a wrong branch is off by about the squared depths.
const NEAR_TOL: f64 = 1e-3;
/// Largest residual, relative to the squared depths, of a polished solution.
const SOLVED_TOL: f64 = 1e-9;
/// Relative difference of depths below which two solutions are one. Two
/// solutions near a double root can be 1e-6 apart and both exact.
const SAME_TOL: f64 = 1e-9;
/// Largest value of the octic at a critical point, relative to `Σ |cₖ xᵏ|`,
/// for the point to be tried as a double root whose sign change rounding hid.
/// The coefficients carry rounding from their construction, well above the
/// error of evaluating them; [`polish`] rejects the points that are no root.
const DOUBLE_ROOT_TOL: f64 = 1e-10;
/// Newton steps on the three quadrics at most, from a root of the octic.
const POLISH_STEPS: usize = 4;
/// Newton steps at most from a double-root candidate, where the Jacobian is
/// nearly singular and Newton's method converges only linearly.
const DOUBLE_ROOT_POLISH_STEPS: usize = 40;

/// A polynomial in `λ1` of degree at most 8, from the constant term up. Every
/// product below stays within degree 8, so `*` drops nothing.
#[derive(Clone, Copy)]
struct Poly([f64; 9]);

impl Poly {
    fn new(low: &[f64]) -> Self {
        let mut c = [0.0; 9];
        c[..low.len()].copy_from_slice(low);
        Self(c)
    }

    fn at(&self, x: f64) -> f64 {
        self.0.iter().rev().fold(0.0, |acc, &k| acc * x + k)
    }
}

impl Add for Poly {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|k| self.0[k] + rhs.0[k]))
    }
}

impl Sub for Poly {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|k| self.0[k] - rhs.0[k]))
    }
}

impl Mul for Poly {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut c = [0.0; 9];
        for (i, &a) in self.0.iter().enumerate() {
            for (j, &b) in rhs.0.iter().enumerate().take(9 - i) {
                c[i + j] += a * b;
            }
        }
        Self(c)
    }
}

impl Mul<f64> for Poly {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self(self.0.map(|c| c * rhs))
    }
}

/// `f_ij` as `λi² + λj² − 2 c λi λj + 2 a λi − 2 b λj + e`.
pub(super) struct Pair {
    c: f64,
    a: f64,
    b: f64,
    e: f64,
}

impl Pair {
    /// From the origins, unit bearings and world points of matches `i` and `j`.
    pub(super) fn new(
        o: &[Vec3F64; 3],
        d: &[Vec3F64; 3],
        x: &[Vec3F64; 3],
        i: usize,
        j: usize,
    ) -> Self {
        let w = o[i] - o[j];
        let side = x[i] - x[j];
        Self {
            c: d[i].dot(d[j]),
            a: d[i].dot(w),
            b: d[j].dot(w),
            e: w.dot(w) - side.dot(side),
        }
    }

    fn value(&self, li: f64, lj: f64) -> f64 {
        li * li + lj * lj - 2.0 * self.c * li * lj + 2.0 * self.a * li - 2.0 * self.b * lj + self.e
    }

    /// `(∂f/∂λi, ∂f/∂λj)`.
    fn gradient(&self, li: f64, lj: f64) -> (f64, f64) {
        (
            2.0 * (li - self.c * lj + self.a),
            2.0 * (lj - self.c * li - self.b),
        )
    }

    /// `(p, q)` with `f = λj² + p λj + q` over `λ1 = λi`.
    fn over_first(&self) -> (Poly, Poly) {
        (
            Poly::new(&[-2.0 * self.b, -2.0 * self.c]),
            Poly::new(&[self.e, 2.0 * self.a, 1.0]),
        )
    }
}

/// The largest absolute residual, or infinity if one is not finite (`f64::max`
/// alone drops NaN).
pub(super) fn residual_size(r: [f64; 3]) -> f64 {
    match r.iter().all(|v| v.is_finite()) {
        true => r.iter().fold(0.0f64, |m, v| m.max(v.abs())),
        false => f64::INFINITY,
    }
}

/// At most `steps` steps of Newton's method on the three quadrics from `l`:
/// the depths if they then hold to [`SOLVED_TOL`], `None` for a start on a
/// wrong branch, one that is not finite, or one whose iterates stop being
/// finite.
pub(super) fn polish(
    mut l: [f64; 3],
    [f12, f13, f23]: &[Pair; 3],
    steps: usize,
) -> Option<[f64; 3]> {
    let worst = |l: &[f64; 3]| {
        let r = [
            f12.value(l[0], l[1]),
            f13.value(l[0], l[2]),
            f23.value(l[1], l[2]),
        ];
        (r, residual_size(r))
    };
    let scale = 1.0 + l.iter().map(|v| v * v).sum::<f64>();
    // False for NaN depths and for depths whose squares overflow.
    let near = scale.is_finite() && worst(&l).1 <= NEAR_TOL * scale;
    if !near {
        return None;
    }
    for _ in 0..steps {
        let (r, size) = worst(&l);
        if size <= 4.0 * f64::EPSILON * scale {
            break;
        }
        if size == f64::INFINITY {
            return None;
        }
        let (a0, a1) = f12.gradient(l[0], l[1]);
        let (b0, b2) = f13.gradient(l[0], l[2]);
        let (c1, c2) = f23.gradient(l[1], l[2]);
        let jacobian = Mat3F64::from_cols(
            Vec3F64::new(a0, b0, 0.0),
            Vec3F64::new(a1, 0.0, c1),
            Vec3F64::new(0.0, b2, c2),
        );
        if jacobian.determinant() == 0.0 {
            break;
        }
        let step = jacobian.inverse() * Vec3F64::new(r[0], r[1], r[2]);
        l = [l[0] - step.x, l[1] - step.y, l[2] - step.z];
    }
    (worst(&l).1 <= SOLVED_TOL * scale).then_some(l)
}

/// The rotation and translation taking the triangle `from` onto the congruent
/// triangle `to`, from the orthonormal frame each one spans: exact for
/// congruent triangles, where the SVD of the rank-2 cross-covariance of three
/// point pairs loses digits.
fn align(from: &[Vec3F64; 3], to: &[Vec3F64; 3]) -> Option<(Mat3F64, Vec3F64)> {
    let frame = |t: &[Vec3F64; 3]| {
        let normal = (t[1] - t[0]).cross(t[2] - t[0]);
        if !spread_enough(normal.length()) {
            return None;
        }
        let (e1, e3) = ((t[1] - t[0]).normalize(), normal.normalize());
        Some(Mat3F64::from_cols(e1, e3.cross(e1), e3))
    };
    let r = frame(to)? * frame(from)?.transpose();
    let centroid = |t: &[Vec3F64; 3]| (t[0] + t[1] + t[2]) / 3.0;
    Some((r, centroid(to) - r * centroid(from)))
}

/// World-to-rig poses from three matches whose rays may come from different
/// cameras: generalized P3P.
///
/// Solves the distance constraints for the depths along the rays (an octic in
/// the first depth; see the module docs) and maps the world triangle onto the
/// three rig-frame points. The world points and ray origins are centred and
/// scaled by the world points' spread first, so the result does not depend on
/// units. With one shared origin it returns the poses of P3P (near a double
/// root, possibly both of two nearly equal poses).
///
/// # Arguments
///
/// * `matches` - Three matches from any cameras of the rig. The ray
///   directions need not be unit.
///
/// # Returns
///
/// Up to 8 world-to-rig poses, each with every point at a positive depth
/// along its ray; empty when a value is not finite, a direction's length is
/// zero or not finite in `f64`, the world points are coincident or collinear,
/// the three rays are parallel, or no real solution exists. Solutions whose
/// first depth (along the first ray, from its origin to its point) exceeds 1e6
/// times the world points' spread (their RMS distance from their centroid) are
/// not searched.
///
/// # Errors
///
/// This function is infallible; degenerate input returns no pose.
///
/// # Example
///
/// ```rust
/// use kornia_3d::camera::Ray;
/// use kornia_3d::pnp::rig::{gp3p, RayMatch};
/// use kornia_algebra::Vec3F64;
///
/// // Three cameras of a rig at the world origin, each seeing one point.
/// let seen = [
///     (Vec3F64::new(0.0, 0.0, 0.0), Vec3F64::new(0.3, -0.2, 4.0)),
///     (Vec3F64::new(0.2, 0.0, 0.0), Vec3F64::new(3.5, 0.4, 1.0)),
///     (Vec3F64::new(-0.2, 0.0, 0.0), Vec3F64::new(-3.0, 0.1, 2.0)),
/// ];
/// let matches = seen.map(|(origin, point)| RayMatch {
///     ray: Ray { origin, direction: (point - origin).normalize() },
///     axis: (point - origin).normalize(),
///     point_world: point,
///     pixel_scale: 450.0,
/// });
/// let poses = gp3p(&matches);
/// assert!(poses.iter().any(|pose| pose.translation.length() < 1e-9));
/// ```
pub fn gp3p(matches: &[RayMatch; 3]) -> Vec<Pose3d> {
    let mut poses = Vec::with_capacity(MAX_SOLUTIONS);
    gp3p_into(matches, &mut poses);
    poses
}

/// [`gp3p`], pushing the poses onto `out`.
fn gp3p_into(matches: &[RayMatch; 3], out: &mut Vec<Pose3d>) {
    let finite = |v: Vec3F64| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
    if !matches
        .iter()
        .all(|m| finite(m.ray.origin) && finite(m.ray.direction) && finite(m.point_world))
    {
        return;
    }
    let (centre, size) = centroid_and_rms(matches.map(|m| m.point_world));
    let (origin_centre, _) = centroid_and_rms(matches.map(|m| m.ray.origin));
    // Only finite and nonzero here: the degeneracy checks below are relative.
    let usable = |length: f64| length.is_finite() && length > 0.0;
    if !usable(size) || matches.iter().any(|m| !usable(m.ray.direction.length())) {
        return;
    }
    let x = matches.map(|m| (m.point_world - centre) / size);
    let o = matches.map(|m| (m.ray.origin - origin_centre) / size);
    let d = matches.map(|m| m.ray.direction.normalize());
    // Three parallel rays leave the shift along them free.
    let parallel = |k: usize| !spread_enough(d[0].cross(d[k]).length());
    if !spread_enough((x[1] - x[0]).cross(x[2] - x[0]).length()) || parallel(1) && parallel(2) {
        return;
    }
    let pairs = [
        Pair::new(&o, &d, &x, 0, 1),
        Pair::new(&o, &d, &x, 0, 2),
        Pair::new(&o, &d, &x, 1, 2),
    ];
    let [f12, f13, f23] = &pairs;
    let (p12, q12) = f12.over_first();
    let (p13, q13) = f13.over_first();
    // f23 reduced by f12 and f13: u + v λ3 with u = a + b λ2, v = c + dd λ2.
    let a = Poly::new(&[f23.e]) - q12 - q13;
    let b = Poly::new(&[2.0 * f23.a]) - p12;
    let c = Poly::new(&[-2.0 * f23.b]) - p13;
    let dd = -2.0 * f23.c;
    // u² − p13 u v + q13 v² = n0 + n1 λ2 + n2 λ2², then reduced by f12.
    let n0 = a * a - p13 * a * c + q13 * c * c;
    let n1 = a * b * 2.0 - p13 * (a * dd + b * c) + q13 * c * (2.0 * dd);
    let n2 = b * b - p13 * b * dd + q13 * (dd * dd);
    let (alpha, beta) = (n0 - q12 * n2, n1 - p12 * n2);
    let octic = (alpha * alpha - p12 * alpha * beta + q12 * beta * beta).0;

    let Some(degree) = (1..=8).rev().find(|&k| octic[k] != 0.0) else {
        return;
    };
    let lead = octic[degree];
    // Fujiwara's bound on the roots.
    let bound = (1..=degree)
        .map(|k| (octic[degree - k] / lead).abs().powf(1.0 / k as f64))
        .fold(0.0, f64::max);
    let (octic, hi) = (&octic[..=degree], (2.0 * bound).min(MAX_DEPTH));
    // The derivative has at most `MAX_SOLUTIONS` coefficients.
    let derivative: [f64; MAX_SOLUTIONS] =
        std::array::from_fn(|k| (k + 1) as f64 * octic.get(k + 1).unwrap_or(&0.0));
    let derivative = &derivative[..degree];
    let mut critical = [0.0; MAX_SOLUTIONS - 1];
    let critical_count = roots_in::<MAX_SOLUTIONS>(derivative, 0.0, hi, &mut critical);
    let critical = &critical[..critical_count];
    let mut roots = [0.0; 2 * MAX_SOLUTIONS - 1];
    let simple = roots_between(octic, derivative, 0.0, hi, critical, &mut roots);
    let mut count = simple;
    // Rounding can hide the sign change of a double root: also try each
    // critical point where the octic nearly vanishes.
    for &x in critical {
        let (value, size) = octic
            .iter()
            .rev()
            .fold((0.0f64, 0.0f64), |(v, s), &k| (v * x + k, s * x + k.abs()));
        if value.abs() <= DOUBLE_ROOT_TOL * size {
            roots[count] = x;
            count += 1;
        }
    }

    let (mut found, mut solutions) = ([[0.0; 3]; MAX_SOLUTIONS], 0);
    for (i, &l1) in roots[..count].iter().enumerate() {
        let steps = if i < simple {
            POLISH_STEPS
        } else {
            DOUBLE_ROOT_POLISH_STEPS
        };
        let positive = |p: &Poly, q: &Poly| {
            let (r, n) = quadratic_roots(1.0, p.at(l1), q.at(l1), ROOT_EPS);
            r.into_iter().take(n).filter(|&v| v > 0.0)
        };
        for l2 in positive(&p12, &q12) {
            for l3 in positive(&p13, &q13) {
                let Some(l) = polish([l1, l2, l3], &pairs, steps) else {
                    continue;
                };
                let same =
                    |s: &[f64; 3]| (0..3).all(|k| (s[k] - l[k]).abs() <= SAME_TOL * (1.0 + l[k]));
                if l.iter().any(|&v| v <= 0.0) || found[..solutions].iter().any(same) {
                    continue;
                }
                let rig = std::array::from_fn(|k| o[k] + d[k] * l[k]);
                let Some((r, t)) = align(&x, &rig) else {
                    continue;
                };
                // P − ō = s (R (X − c)/s + t')  ⇒  t = s t' + ō − R c.
                out.push(Pose3d::new(r, t * size + origin_centre - r * centre));
                found[solutions] = l;
                solutions += 1;
                if solutions == MAX_SOLUTIONS {
                    return;
                }
            }
        }
    }
}

/// [`gp3p`] as a RANSAC [`Estimator`] over matches from any cameras, with
/// [`ray_residual_sq`] as its residual.
///
/// It has no non-minimal solver: the default [`Estimator::refit`] is a no-op,
/// so LO-RANSAC and the final refit do not refine the pose beyond the best
/// minimal sample.
pub struct Gp3pEstimator;

impl Estimator for Gp3pEstimator {
    type Model = Pose3d;
    type Sample = RayMatch;
    const SAMPLE_SIZE: usize = 3;

    fn fit(&self, samples: &[RayMatch], out: &mut Vec<Pose3d>) {
        if let Ok(triple) = <&[RayMatch; 3]>::try_from(samples) {
            gp3p_into(triple, out);
        }
    }

    fn residual(&self, model: &Pose3d, sample: &RayMatch) -> f64 {
        ray_residual_sq(model, sample)
    }
}

/// RANSAC rig pose from triples drawn over every camera.
///
/// Runs [`crate::ransac::run`] with [`Gp3pEstimator`] and
/// [`ThresholdConsensus`]: each draw is three matches from anywhere in
/// `matches`, solved by [`gp3p`], and each pose is scored on all matches by
/// [`ray_residual_sq`]. Unlike [`super::ransac_lifted_ap3p`] the matches need
/// no ordering by camera, and the driver's adaptive stop applies (confidence
/// 0.9999). The pose is that of the best minimal sample, not refined.
///
/// # Arguments
///
/// * `matches` - All matches, from any cameras.
/// * `threshold_px` - Finite, non-negative inlier threshold in pixels.
/// * `max_iterations` - Upper bound on draws.
/// * `seed` - Sampler seed.
///
/// # Returns
///
/// The best pose with its inlier mask over `matches`, or `Ok(None)` when no
/// draw gives a pose with at least one inlier.
///
/// # Errors
///
/// [`PnPError::InsufficientCorrespondences`] for fewer than 3 matches.
/// [`PnPError::InvalidInput`] when `threshold_px` is negative or not finite.
///
/// # Example
///
/// ```rust
/// use kornia_3d::camera::Ray;
/// use kornia_3d::pnp::rig::{ransac_gp3p, RayMatch};
/// use kornia_algebra::Vec3F64;
///
/// // Two cameras 20 cm apart, each seeing its own points; the rig sits at the world origin.
/// let matches: Vec<RayMatch> = (0..16)
///     .map(|i| {
///         let origin = Vec3F64::new(if i < 8 { 0.1 } else { -0.1 }, 0.0, 0.0);
///         let point = Vec3F64::new((i % 4) as f64 * 0.6 - 0.9, (i / 4 % 2) as f64 - 0.5, 3.0 + (i % 3) as f64);
///         let direction = (point - origin).normalize();
///         RayMatch { ray: Ray { origin, direction }, axis: Vec3F64::new(0.0, 0.0, 1.0), point_world: point, pixel_scale: 450.0 }
///     })
///     .collect();
/// let result = ransac_gp3p(&matches, 2.0, 100, 7)?.unwrap();
/// assert!(result.pose_world_to_rig.translation.length() < 1e-9);
/// assert!(result.inliers.iter().all(|&inlier| inlier));
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn ransac_gp3p(
    matches: &[RayMatch],
    threshold_px: f64,
    max_iterations: usize,
    seed: u64,
) -> Result<Option<RigPnPResult>, PnPError> {
    if !threshold_px.is_finite() || threshold_px < 0.0 {
        return Err(PnPError::InvalidInput(format!(
            "RANSAC threshold must be finite and non-negative, got {threshold_px}"
        )));
    }
    if matches.len() < Gp3pEstimator::SAMPLE_SIZE {
        return Err(PnPError::InsufficientCorrespondences {
            required: Gp3pEstimator::SAMPLE_SIZE,
            actual: matches.len(),
        });
    }
    let threshold = threshold_px * threshold_px;
    let config = RansacConfig {
        max_iterations,
        ..RansacConfig::default()
    };
    let result = run(
        &Gp3pEstimator,
        &ThresholdConsensus { threshold },
        &mut PrefixSampler {
            state: seed,
            prefix: matches.len(),
        },
        matches,
        &config,
    );
    Ok(result.model.map(|pose_world_to_rig| RigPnPResult {
        pose_world_to_rig,
        inliers: result.inliers,
    }))
}

/// Fewest matches [`generalized_dlt`] solves from. Each ray gives two
/// independent equations, and the homogeneous system has 12 degrees of
/// freedom (11 for central rays, where the homogenizing unknown drops out).
const DLT_MIN_MATCHES: usize = 6;
/// Unknowns of the stacked system: the translation (3), the homogenizing
/// scale (1) and the 9 entries of the rotation, row by row.
const DLT_UNKNOWNS: usize = 13;
/// Sum over the rays of the squared distances from their lines to the lines'
/// nearest common point, relative to the sum over the rays of the squared
/// distances of their given origins from that point, at or below which the
/// rays count as central. A line is only known to about `ε` times the
/// distance of its origin, so lines through one point give at most 1.2e-32
/// (measured with one origin, origins jittered by 1e-15, and origins slid up
/// to 3e9 spreads back along the rays). A rig counted central by this lies
/// within about 3e-15 of one point, as a root mean square over its origins'
/// distances, and the pose moves by about that much.
///
/// Both sums pool every ray, so one origin far along its ray raises the
/// budget for all the lines. With one of 30 origins of a three-camera rig slid
/// back 1e13 spreads, 0 of 100 rigs counted central (the pose off by up to
/// 1.8e-4 rad, from that line's own rounding); at 3e13, 13; at 1e14, 98 (off
/// by up to 4.9e-2 rad); at 1e15, all. A test per ray would instead count
/// central rays with slid origins as not central.
const DLT_CENTRAL_REL_TOL: f64 = 1e-29;
/// Mean squared distance from the ray lines to their nearest common point, in
/// units of the world points' squared spread, at which the rays count as
/// central. It covers origins that coincide up to rounding, which leave the
/// relative test above nothing to compare with: they give at most 1e-31, and
/// the three-camera rigs of the tests at least 1e-5. Treating lines within
/// 1e-10 spreads of one point as central moves the pose by about that much.
const DLT_CENTRAL_ABS_TOL: f64 = 1e-20;
/// Smallest ratio of the second-smallest to the largest eigenvalue of the
/// rotation system for its null direction to count as one. Coplanar or
/// collinear world points give at most 4e-16 (rounding). The system is a
/// normal matrix, so the ratio is the square of the stacked rows' singular
/// value ratio, and on noise-free rays a ratio `ρ` left a pose error of about
/// `1e-16 / ρ`: a few 1e-6 at this one. Raising it refuses more minimal sets
/// and lowering it accepts worse ones; at 1e-10, 2 of 2000 random 6-ray
/// three-camera sets are refused and the worst accepted error is 1.3e-6.
const DLT_RANK_TOL: f64 = 1e-10;
/// Iterations at most of the 9×9 symmetric eigensolver.
const DLT_MAX_EIGEN_ITERATIONS: usize = 1000;

/// World-to-rig pose from six or more matches, from any cameras, by a linear
/// generalized DLT.
///
/// A match puts its rig-frame point `R X + t` on the line of its ray, the
/// Plücker constraint `d × (R X + t − o) = 0` (two independent equations).
/// In `(A, u, κ) = κ (R, t, 1)` the constraints are homogeneous,
/// `d × (A X + u − κ o) = 0`, and the rows of every ray stack into one
/// system in 13 unknowns. The world points are centred and scaled to unit RMS
/// spread. The solve's rig frame is centred on the point nearest to every ray
/// line in least squares and scaled alike, and each ray origin is replaced by
/// the foot of the perpendicular from that point, so the solve sees only the
/// lines: where the origins sit along them changes the pose by rounding
/// alone.
/// Least squares eliminates `u` and `κ`, which leaves a 9×9 symmetric system
/// in `A`; its eigenvector of smallest eigenvalue (the smallest right singular
/// vector of the rows with `u` and `κ` projected out) is `A` up to scale.
/// Forming the normal matrix squares the condition number of the rows, which
/// halves the digits of a nearly degenerate solve: the rank test
/// (`DLT_RANK_TOL`) refuses the worst of those, and the noise-free error of
/// the ones it accepts reaches about 1.3e-6 on six rays. `det A > 0` fixes
/// the sign, the only sign freedom: the constraints see lines, not
/// half-lines, so which side of its origin a point falls on cannot pick it.
/// `A` is projected onto SO(3) ([`Mat3F64::nearest_rotation`]), the
/// translation is the least-squares one for that rotation, and the
/// normalization is undone.
///
/// The error minimised is algebraic: the distance of each point from its ray's
/// line, every ray weighted alike, not the pixel error of [`ray_residual_sq`].
/// The pose is a start for a nonlinear refinement.
///
/// Central rays (every line through one point, as when one camera sees every
/// point) are solved, not refused. There the column of `κ` is the translation
/// columns applied to the common point, so the 13-unknown system has a second
/// null direction and `κ` is not observable. It is not needed: `A = κ R`
/// gives the scale, and with `κ` dropped the system is the central DLT, whose
/// rotation system has a one-dimensional null space for six or more rays on
/// points that are not coplanar. `κ` is dropped when the lines pass within
/// 1e-10 spreads of one point, or through one point up to the rounding of
/// lines given by origins that far from it.
///
/// # Arguments
///
/// * `matches` - At least 6 matches from any cameras of the rig, in the rig
///   frame. The ray directions need not be unit: lengths from 1e-150 to
///   1e150 give the same pose. A length whose square overflows (above about
///   1.3e154) gives `None`; below about 1e-154 the square is subnormal and
///   the rays' weights lose digits, down to about 2e-162, where it is zero and
///   gives `None`. Points and origins in units that put their values beyond
///   about 1e150 or below about 1e-160 give `None`.
///
/// # Returns
///
/// The world-to-rig pose, `X_rig = R X_world + t`, with `R` in SO(3), or
/// `None` when:
///
/// - there are fewer than 6 matches;
/// - a value is not finite, or a direction's length is zero or not finite in
///   `f64`;
/// - the rotation system has more than one null direction (coincident,
///   collinear or coplanar world points, all rays parallel);
/// - the pose is not finite;
/// - the pose, which fits lines, puts half of the points or more behind their
///   rays. This reads the rays, so moving an origin past its point along the
///   line can change it.
///
/// # Errors
///
/// This function is infallible; degenerate input returns `None`.
///
/// # Example
///
/// ```rust
/// use kornia_3d::camera::Ray;
/// use kornia_3d::pnp::rig::{generalized_dlt, RayMatch};
/// use kornia_algebra::Vec3F64;
///
/// // Two cameras 20 cm apart see eight points; the rig sits at the world origin.
/// let matches: Vec<RayMatch> = (0..8)
///     .map(|i| {
///         let origin = Vec3F64::new(if i % 2 == 0 { 0.1 } else { -0.1 }, 0.0, 0.0);
///         let point = Vec3F64::new((i % 4) as f64 - 1.5, (i / 4) as f64 - 0.5, 3.0 + (i % 3) as f64);
///         let direction = (point - origin).normalize();
///         RayMatch { ray: Ray { origin, direction }, axis: direction, point_world: point, pixel_scale: 450.0 }
///     })
///     .collect();
/// let pose = generalized_dlt(&matches).unwrap();
/// assert!(pose.translation.length() < 1e-9);
/// assert!(pose.rotation_defect() < 1e-12);
/// ```
pub fn generalized_dlt(matches: &[RayMatch]) -> Option<Pose3d> {
    if matches.len() < DLT_MIN_MATCHES {
        return None;
    }
    let count = matches.len() as f64;
    let (centre, size) = centroid_and_rms(matches.iter().map(|m| m.point_world));
    let (origin_centre, _) = centroid_and_rms(matches.iter().map(|m| m.ray.origin));
    // Only finite and nonzero here: the degeneracy checks below are relative.
    // A direction whose length overflows would normalize to zero and drop its ray.
    let usable = |length: f64| length.is_finite() && length > 0.0;
    if !usable(size) || matches.iter().any(|m| !usable(m.ray.direction.length())) {
        return None;
    }
    // The point nearest to every line in least squares, from Σ Q (c − ō) = Σ Q (o − ō)
    // with Q = I − d dᵀ: it depends on the lines only, not on where the origins sit
    // along them. Σ Q is positive definite unless every ray is parallel.
    let (mut lines_sum, mut moments_sum) = (Matrix3::<f64>::zeros(), Vector3::<f64>::zeros());
    for m in matches {
        let d = Vector3::from(m.ray.direction.normalize());
        let across = Matrix3::identity() - d * d.transpose();
        lines_sum += across;
        moments_sum += across * Vector3::from(m.ray.origin - origin_centre);
    }
    let line_centre = origin_centre + Vec3F64::from(lines_sum.cholesky()?.solve(&moments_sum));

    // Each ray adds the rows of [d]ₓ [I | −o | I ⊗ Xᵀ] over y = [u, κ, A by rows],
    // with o its line's offset from the line centre (the foot of the perpendicular).
    let mut normal = SMatrix::<f64, DLT_UNKNOWNS, DLT_UNKNOWNS>::zeros();
    let mut row = SVector::<f64, DLT_UNKNOWNS>::zeros();
    // The given origins' squared distances from the line centre, in spreads².
    let mut origin_reach = 0.0;
    for m in matches {
        let x = ((m.point_world - centre) / size).to_array();
        let d = m.ray.direction.normalize();
        let from_centre = (m.ray.origin - line_centre) / size;
        origin_reach += from_centre.dot(from_centre);
        let o = from_centre - d * d.dot(from_centre);
        // The columns of [d]ₓᵀ are the rows of [d]ₓ.
        let skew_rows = SO3F64::hat(d).transpose();
        for s in [skew_rows.x_axis(), skew_rows.y_axis(), skew_rows.z_axis()] {
            let s_entries = s.to_array();
            row.fixed_rows_mut::<3>(0).copy_from_slice(&s_entries);
            row[3] = -s.dot(o);
            for (r, &sr) in s_entries.iter().enumerate() {
                for (c, &xc) in x.iter().enumerate() {
                    row[4 + 3 * r + c] = sr * xc;
                }
            }
            normal.ger(1.0, &row, &row, 1.0);
        }
    }
    if !normal.iter().all(|v| v.is_finite()) {
        return None;
    }

    // Σ (I − d dᵀ) again, but factored from this system's own block, so the
    // elimination below carries one matrix's rounding.
    let translation_solve = normal.fixed_view::<3, 3>(0, 0).into_owned().cholesky()?;
    let coupling = normal.fixed_view::<3, 10>(0, 3).into_owned();
    let reduced = normal.fixed_view::<10, 10>(3, 3).into_owned()
        - coupling.transpose() * translation_solve.solve(&coupling);
    // Σ |d × (o − v)|² at the point v nearest to every line: zero for central rays.
    let central_residual = reduced[(0, 0)];
    let mut rotation_system = reduced.fixed_view::<9, 9>(1, 1).into_owned();
    if central_residual > DLT_CENTRAL_REL_TOL * origin_reach
        && central_residual > DLT_CENTRAL_ABS_TOL * count
    {
        let scale_column = reduced.fixed_view::<9, 1>(1, 0);
        rotation_system -= scale_column * scale_column.transpose() / central_residual;
    }

    let eigen = SymmetricEigen::try_new(rotation_system, f64::EPSILON, DLT_MAX_EIGEN_ITERATIONS)?;
    let values = eigen.eigenvalues.as_slice();
    let smallest_but = |skip: Option<usize>| {
        (0..values.len())
            .filter(|&k| Some(k) != skip)
            .min_by(|&i, &j| values[i].total_cmp(&values[j]))
    };
    let smallest = smallest_but(None)?;
    let second = values[smallest_but(Some(smallest))?];
    let largest = values.iter().copied().max_by(f64::total_cmp)?;
    if !(largest.is_finite() && second > DLT_RANK_TOL * largest) {
        return None;
    }
    let a = eigen.eigenvectors.column(smallest);
    let scaled_rotation =
        Mat3F64::from_cols_array(&[a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]);
    let det = scaled_rotation.determinant();
    if !(det.is_finite() && det != 0.0) {
        return None;
    }
    let rotation = (scaled_rotation * det.signum()).nearest_rotation()?;

    // The least-squares u for A = R and κ = 1.
    let mut known = SVector::<f64, 10>::zeros();
    known[0] = 1.0;
    known
        .fixed_rows_mut::<9>(1)
        .copy_from_slice(&rotation.transpose().to_cols_array());
    let u = -translation_solve.solve(&(coupling * known));
    // P − c_lines = s (R (X − c)/s + t')  ⇒  t = s t' + c_lines − R c.
    let translation = Vec3F64::new(u[0], u[1], u[2]) * size + line_centre - rotation * centre;
    if !(rotation.is_finite() && translation.to_array().iter().all(|v| v.is_finite())) {
        return None;
    }
    let pose = Pose3d::new(rotation, translation);
    let in_front = matches
        .iter()
        .filter(|m| {
            let p = pose.transform_point(&m.point_world) - m.ray.origin;
            p.dot(m.ray.direction) > 0.0
        })
        .count();
    (2 * in_front > matches.len()).then_some(pose)
}
