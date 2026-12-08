//! P3P solver of Ding, Yang, Larsson, Olsson and Åström.
//!
//! Paper: ["Revisiting the P3P Problem", CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Ding_Revisiting_the_P3P_Problem_CVPR_2023_paper.pdf).
//!
//! Reference: the authors' adjoint solver `ding/ding_adjoint.h` in
//! <https://github.com/yaqding/P3P> (Apache-2.0), the refined method 2 of the
//! paper. PoseLib ships the same algorithm as `PoseLib/solvers/p3p.cc`.
//!
//! With unit bearings `m_i`, the depths `d_i` of the three points satisfy
//! the law of cosines. Dividing by the third depth leaves two conics in two
//! unknowns. Their pencil `C1 + s C2` contains a degenerate conic for each
//! root `s` of a cubic. The solver takes one real root, splits that conic
//! into its two lines through the adjugate of `C` and intersects each line
//! with one conic: a quadratic per line. A few Newton steps polish the
//! depths, and the rotation follows from two edge vectors and their cross
//! product. The sign of the cubic's discriminant says whether the second
//! line can be skipped. Up to four poses are returned, all with positive
//! depths.
//!
//! On well-posed samples it returns the same poses as [`super::ap3p`] (as
//! many over a million random scenes of the paper's protocol, the same sets
//! in this module's tests). On real samples it also finds the roots AP3P's
//! quartic misses: on random triples of EPOS and PoseBench queries where the
//! two disagree, 16,268 of P3P's 16,275 poses reproject their three points
//! within 1 px, against 16 of AP3P's 1,366. Per call it takes 4–5 % less
//! time than AP3P on those triples and 11 % less on synthetic ones (Apple
//! Silicon, no output allocation). The paper's larger gap (2.3× on this
//! machine in the authors' C++ benchmark) is measured against OpenCV's AP3P
//! code, which is slower than the Rust port of it.
//!
//! # Departures from the reference
//!
//! - Image points arrive in pixels with `K`, as for [`super::ap3p`]. The
//!   bearings are `normalize(K⁻¹ [u, v, 1])` with `fx`, `fy`, `cx`, `cy`
//!   (skew is ignored, as in AP3P).
//! - The trigonometric branch of the cubic clamps its `acos` argument to
//!   `[-1, 1]`; rounding can push it outside, where the reference gets NaN.
//! - The Newton polish stops relative to the summed squared depths, not at
//!   the reference's absolute `1e-10`: residuals round at that scale, so in
//!   millimetres (EPOS object scenes) or at tens of metres (PoseBench) the
//!   absolute stop was never met and all five steps ran, making the solver
//!   38 % slower than AP3P on EPOS samples instead of 4 % faster.
//! - Comparisons are written so that NaN roots and depths are dropped, the
//!   polished depths must stay positive, and non-finite poses (collinear or
//!   coincident world points) are discarded.

use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec3AF32, Vec3F64};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;

use super::ap3p::to_pnp_result;
use super::{PnPError, PnPResult, PnPSolver};

/// Number of correspondences the solver takes.
const P3P_POINTS: usize = 3;
/// Most poses one call returns: two lines with two intersections each.
const MAX_P3P_SOLUTIONS: usize = 4;
/// Newton steps on the depths after the closed-form solve.
const REFINE_ITERATIONS: usize = 5;
/// Stop the Newton steps once the summed law-of-cosines residuals drop below
/// this fraction of the summed squared depths.
const REFINE_RESIDUAL_TOL: f64 = 1e-10;
/// A quadratic discriminant in `[-DOUBLE_ROOT_TOL, 0)` is rounding of a double root.
const DOUBLE_ROOT_TOL: f64 = 1e-12;

/// Marker type for the Ding et al. (CVPR 2023) P3P solver.
///
/// [`PnPSolver::solve`] takes exactly three correspondences, ignores
/// `distortion` (pass undistorted pixels) and returns the first of up to
/// four poses. Three points do not tell those poses apart; use
/// [`solve_p3p_multi`] to get all of them.
pub struct P3P;

impl PnPSolver for P3P {
    type Param = ();

    fn solve(
        points_world: &[Vec3AF32],
        points_image: &[Vec2F32],
        k: &Mat3AF32,
        _distortion: Option<&PolynomialDistortion>,
        _params: &Self::Param,
    ) -> Result<PnPResult, PnPError> {
        solve_p3p_multi(points_world, points_image, k)?
            .into_iter()
            .next()
            .ok_or_else(|| {
                PnPError::InvalidInput(
                    "P3P: no pose with positive depths fits the three correspondences".to_string(),
                )
            })
    }
}

/// Solve P3P and return every pose with positive depths (at most four).
///
/// The rotation maps **world → camera**. The three world points must not be
/// collinear.
///
/// # Arguments
///
/// * `points_world` - Three points in the world frame.
/// * `points_image` - Their undistorted pixel coordinates.
/// * `k` - Pinhole intrinsics (`fx`, `fy`, `cx`, `cy` are read; skew is ignored).
///
/// # Returns
///
/// All poses that place the three points in front of the camera. The list is
/// empty when no real pose exists (noisy or mismatched correspondences) or
/// the world points are degenerate (collinear or coincident).
///
/// # Errors
///
/// * [`PnPError::MismatchedArrayLengths`] - The slices differ in length.
/// * [`PnPError::InsufficientCorrespondences`] - They do not hold exactly three points.
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::p3p::solve_p3p_multi;
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
///
/// let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
/// // Identity pose: pixels are the pinhole projections of the world points.
/// let world = [
///     Vec3AF32::new(0.0, 0.0, 4.0),
///     Vec3AF32::new(1.0, 0.0, 5.0),
///     Vec3AF32::new(0.0, 1.0, 6.0),
/// ];
/// let image = world.map(|p| Vec2F32::new(800.0 * p.x / p.z + 640.0, 800.0 * p.y / p.z + 480.0));
/// let poses = solve_p3p_multi(&world, &image, &k)?;
/// assert!(poses.iter().any(|pose| pose.translation.length() < 1e-4));
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn solve_p3p_multi(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
) -> Result<Vec<PnPResult>, PnPError> {
    let mut poses = Vec::with_capacity(MAX_P3P_SOLUTIONS);
    solve_p3p_multi_into(points_world, points_image, k, &mut poses)?;
    Ok(poses)
}

/// Clear `out` and fill it with the poses of [`solve_p3p_multi`].
///
/// Return the number of poses written.
pub(super) fn solve_p3p_multi_into(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
    out: &mut Vec<PnPResult>,
) -> Result<usize, PnPError> {
    out.clear();
    if points_world.len() != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: points_world.len(),
            right_name: "image points",
            right_len: points_image.len(),
        });
    }
    if points_world.len() != P3P_POINTS {
        return Err(PnPError::InsufficientCorrespondences {
            required: P3P_POINTS,
            actual: points_world.len(),
        });
    }

    let fx = f64::from(k.x_axis().x);
    let fy = f64::from(k.y_axis().y);
    let cx = f64::from(k.z_axis().x);
    let cy = f64::from(k.z_axis().y);
    let bearing = |uv: Vec2F32| {
        let m = Vec3F64::new(
            (f64::from(uv.x) - cx) / fx,
            (f64::from(uv.y) - cy) / fy,
            1.0,
        );
        m / m.dot(m).sqrt()
    };
    let world = |p: Vec3AF32| Vec3F64::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));

    p3p_from_bearings(
        [
            bearing(points_image[0]),
            bearing(points_image[1]),
            bearing(points_image[2]),
        ],
        [
            world(points_world[0]),
            world(points_world[1]),
            world(points_world[2]),
        ],
        out,
    );
    Ok(out.len())
}

/// Push onto `out` every pose with `d_i x_i = R X_i + t`, `d_i > 0`, for
/// unit bearings `x` and world points `big_x`.
fn p3p_from_bearings(x: [Vec3F64; 3], big_x: [Vec3F64; 3], out: &mut Vec<PnPResult>) {
    let [mut x0, mut x1, mut x2] = x;
    let [mut big_x0, big_x1, big_x2] = big_x;
    let mut x01 = big_x0 - big_x1;
    let mut x02 = big_x0 - big_x2;
    let x12 = big_x1 - big_x2;
    let mut a01 = x01.dot(x01);
    let mut a02 = x02.dot(x02);
    let mut a12 = x12.dot(x12);

    // Relabel so that the side opposite point 0, |X1 - X2|, is the longest.
    // After the edge vectors, only the new X0 is needed (for t).
    if a01 > a02 {
        if a01 > a12 {
            core::mem::swap(&mut x0, &mut x2);
            big_x0 = big_x2;
            core::mem::swap(&mut a01, &mut a12);
            x01 = -x12;
            x02 = -x02;
        }
    } else if a02 > a12 {
        core::mem::swap(&mut x0, &mut x1);
        big_x0 = big_x1;
        core::mem::swap(&mut a02, &mut a12);
        x01 = -x01;
        x02 = x12;
    }
    let a12d = 1.0 / a12;
    let a = a01 * a12d;
    let b = a02 * a12d;

    let m01 = x0.dot(x1);
    let m02 = x0.dot(x2);
    let m12 = x1.dot(x2);

    // Coefficients of the monic cubic det(C1 + s C2) = 0.
    let m12sq = 1.0 - m12 * m12;
    let m02sq = m02 * m02 - 1.0;
    let m01sq = m01 * m01 - 1.0;
    let m013 = 2.0 * m01 * m02 * m12 - 2.0;
    let bsqm12sq = b * b * m12sq;
    let asqm12sq = a * a * m12sq;
    let abm12sq = 2.0 * a * b * m12sq;
    let k3_inv = 1.0 / (bsqm12sq + b * m02sq);
    let k2 = k3_inv * ((a - 1.0) * m02sq + abm12sq + bsqm12sq + b * m013);
    let k1 = k3_inv * (asqm12sq + abm12sq + a * m013 + (b - 1.0) * m01sq);
    let k0 = k3_inv * (asqm12sq + a * m01sq);

    let (s, single_real_root) = cubic_one_real_root(k2, k1, k0);

    // The degenerate conic C (symmetric) for that root.
    let c00 = -a + s * (1.0 - b);
    let c01 = -m02 * s;
    let c02 = a * m12 + b * m12 * s;
    let c11 = s + 1.0;
    let c12 = -m01;
    let c22 = -a - b * s + 1.0;

    // -adj(C) = v vᵀ, with v the intersection point of the two lines.
    let adj00 = c12 * c12 - c11 * c22;
    let adj11 = c02 * c02 - c00 * c22;
    let adj22 = c01 * c01 - c00 * c11;
    let adj01 = c01 * c22 - c02 * c12;
    let adj02 = c02 * c11 - c01 * c12;
    let adj12 = c00 * c12 - c02 * c01;

    // Read v from the column with the largest diagonal entry (only v1, v2 are used).
    let (v1, v2) = if adj00 > adj11 {
        if adj00 > adj22 {
            let inv = 1.0 / adj00.sqrt();
            (adj01 * inv, adj02 * inv)
        } else {
            let inv = 1.0 / adj22.sqrt();
            (adj12 * inv, adj22 * inv)
        }
    } else if adj11 > adj22 {
        let inv = 1.0 / adj11.sqrt();
        (adj11 * inv, adj12 * inv)
    } else {
        let inv = 1.0 / adj22.sqrt();
        (adj12 * inv, adj22 * inv)
    };

    // C + [v]x = 2 p qᵀ: its first column and first row are the two lines.
    let lines = [[c00, c01 + v2, c02 - v1], [c00, c01 - v2, c02 + v1]];

    let xx_inv = Mat3F64::from_cols(x01, x02, x01.cross(x02)).inverse();
    let cosines = Cosines {
        a01,
        a02,
        a12,
        m01,
        m02,
        m12,
    };
    let start = out.len();

    for [p0, p1, p2] in lines {
        // The line is p0 d2 + p1 d0 + p2 d1 = 0. Eliminate whichever of d0
        // and d2 has the larger coefficient; p0 = p1 = 0 is degenerate.
        if p0.abs() <= p1.abs() {
            let w0 = -p0 / p1;
            let w1 = -p2 / p1;
            let ca = 1.0 / (w1 * w1 - b);
            let cb = 2.0 * (b * m12 - m02 * w1 + w0 * w1) * ca;
            let cc = (w0 * w0 - 2.0 * m02 * w0 - b + 1.0) * ca;
            let (taus, n_taus) = quadratic_real_roots(cb, cc);
            // `tau > 0.0` and `d0 >= 0.0` also drop NaN.
            for &tau in taus[..n_taus].iter().filter(|&&tau| tau > 0.0) {
                let d2 = (a12 / (tau * (tau - 2.0 * m12) + 1.0)).sqrt();
                let d1 = tau * d2;
                let d0 = w0 * d2 + w1 * d1;
                if d0 >= 0.0 {
                    push_pose([d0, d1, d2], &cosines, [x0, x1, x2], big_x0, &xx_inv, out);
                }
            }
        } else {
            let w0 = -p1 / p0;
            let w1 = -p2 / p0;
            let ca = 1.0 / (-a * w1 * w1 + 2.0 * a * m12 * w1 - a + 1.0);
            let cb = 2.0 * (a * m12 * w0 - m01 - a * w0 * w1) * ca;
            let cc = (1.0 - a * w0 * w0) * ca;
            let (taus, n_taus) = quadratic_real_roots(cb, cc);
            for &tau in taus[..n_taus].iter().filter(|&&tau| tau > 0.0) {
                let d0 = (a01 / (tau * (tau - 2.0 * m01) + 1.0)).sqrt();
                let d1 = tau * d0;
                let d2 = w0 * d0 + w1 * d1;
                if d2 >= 0.0 {
                    push_pose([d0, d1, d2], &cosines, [x0, x1, x2], big_x0, &xx_inv, out);
                }
            }
        }
        // With a single real cubic root, one line already holds every real
        // intersection once it has any.
        if single_real_root && out.len() > start {
            break;
        }
    }
}

/// Squared side lengths `a_ij = |X_i - X_j|²` and bearing cosines `m_ij = x_i · x_j`.
struct Cosines {
    a01: f64,
    a02: f64,
    a12: f64,
    m01: f64,
    m02: f64,
    m12: f64,
}

/// Polish the depths `d`, then push the pose they fix if it is finite.
///
/// `xx_inv` is the inverse of `[X0 - X1, X0 - X2, (X0 - X1) × (X0 - X2)]`.
fn push_pose(
    mut d: [f64; 3],
    c: &Cosines,
    x: [Vec3F64; 3],
    big_x0: Vec3F64,
    xx_inv: &Mat3F64,
    out: &mut Vec<PnPResult>,
) {
    refine_depths(&mut d, c);
    if !(d[0] > 0.0 && d[1] > 0.0 && d[2] > 0.0) {
        return;
    }
    let v1 = d[0] * x[0] - d[1] * x[1];
    let v2 = d[0] * x[0] - d[2] * x[2];
    let r = Mat3F64::from_cols(v1, v2, v1.cross(v2)) * *xx_inv;
    let t = d[0] * x[0] - r * big_x0;
    if !(r.is_finite() && t.x.is_finite() && t.y.is_finite() && t.z.is_finite()) {
        return;
    }
    let (c0, c1, c2) = (r.x_axis(), r.y_axis(), r.z_axis());
    let r_rows = [[c0.x, c1.x, c2.x], [c0.y, c1.y, c2.y], [c0.z, c1.z, c2.z]];
    out.push(to_pnp_result(&r_rows, &[t.x, t.y, t.z], None));
}

/// Newton steps on the three law-of-cosines equations
/// `d_i² - 2 d_i d_j m_ij + d_j² = a_ij`, with the closed-form Jacobian inverse.
///
/// Return the number of steps taken.
fn refine_depths(d: &mut [f64; 3], c: &Cosines) -> usize {
    let [mut l1, mut l2, mut l3] = *d;
    // Residuals round at the scale of the squared depths, so the stop is
    // relative to it (see the module's departures).
    let scale = l1 * l1 + l2 * l2 + l3 * l3;
    let mut steps = 0;
    for _ in 0..REFINE_ITERATIONS {
        let r1 = l1 * l1 - 2.0 * l1 * l2 * c.m01 + l2 * l2 - c.a01;
        let r2 = l1 * l1 - 2.0 * l1 * l3 * c.m02 + l3 * l3 - c.a02;
        let r3 = l2 * l2 - 2.0 * l2 * l3 * c.m12 + l3 * l3 - c.a12;
        if r1.abs() + r2.abs() + r3.abs() < REFINE_RESIDUAL_TOL * scale {
            break;
        }
        let x11 = l1 - l2 * c.m01;
        let x12 = l2 - l1 * c.m01;
        let x21 = l1 - l3 * c.m02;
        let x23 = l3 - l1 * c.m02;
        let x32 = l2 - l3 * c.m12;
        let x33 = l3 - l2 * c.m12;
        let det_j = 0.5 / (x11 * x23 * x32 + x12 * x21 * x33);
        l1 += (-x23 * x32 * r1 - x12 * x33 * r2 + x12 * x23 * r3) * det_j;
        l2 += (-x21 * x33 * r1 + x11 * x33 * r2 - x11 * x23 * r3) * det_j;
        l3 += (x21 * x32 * r1 - x11 * x32 * r2 - x12 * x21 * r3) * det_j;
        steps += 1;
    }
    *d = [l1, l2, l3];
    steps
}

/// One real root of `s³ + c2 s² + c1 s + c0 = 0`, and whether it is the
/// only real root (negative discriminant).
fn cubic_one_real_root(c2: f64, c1: f64, c0: f64) -> (f64, bool) {
    // Depressed cubic γ³ + a γ + b with s = γ - c2 / 3.
    let a = c1 - c2 * c2 / 3.0;
    let b = (2.0 * c2 * c2 * c2 - 9.0 * c2 * c1) / 27.0 + c0;
    let c = b * b / 4.0 + a * a * a / 27.0;
    if c > 0.0 {
        // Cardano: one real root.
        let c = c.sqrt();
        let b = -0.5 * b;
        ((b + c).cbrt() + (b - c).cbrt() - c2 / 3.0, true)
    } else if c < 0.0 {
        // Three real roots (here a < 0); take the trigonometric one.
        let arg = (3.0 * b / (2.0 * a) * (-3.0 / a).sqrt()).clamp(-1.0, 1.0);
        (
            2.0 * (-a / 3.0).sqrt() * (arg.acos() / 3.0).cos() - c2 / 3.0,
            false,
        )
    } else {
        // Repeated roots: the simple one, or the triple root when a = 0.
        let simple = if a != 0.0 { 3.0 * b / a } else { 0.0 };
        (simple - c2 / 3.0, false)
    }
}

/// Real roots of `τ² + b τ + c = 0` and how many of the two slots hold one.
///
/// A discriminant just below zero counts as one double root.
fn quadratic_real_roots(b: f64, c: f64) -> ([f64; 2], usize) {
    let v = b * b - 4.0 * c;
    if v < -DOUBLE_ROOT_TOL {
        return ([0.0; 2], 0);
    }
    if v < 0.0 {
        return ([-0.5 * b, 0.0], 1);
    }
    let y = v.sqrt();
    // Pick the formula that avoids cancellation.
    if b < 0.0 {
        ([0.5 * (-b + y), 0.5 * (-b - y)], 2)
    } else {
        ([2.0 * c / (-b + y), 2.0 * c / (-b - y)], 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pnp::ap3p::solve_ap3p_multi;
    use crate::pnp::{solve_pnp, PnPMethod};
    use kornia_algebra::QuatF32;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    /// f = 800 px, principal point (640, 480).
    fn k_default() -> Mat3AF32 {
        Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0])
    }

    /// A random world → camera pose and three points in front of it, seen
    /// anywhere in a 1280 × 960 image at depths 1–10.
    fn random_scene(rng: &mut StdRng) -> (Mat3AF32, Vec3AF32, [Vec3AF32; 3], [Vec2F32; 3]) {
        let q = QuatF32::from_xyzw(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        )
        .normalize();
        let r = Mat3AF32::from_quat(q);
        let t = Vec3AF32::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        );
        let k_inv = k_default().inverse();
        let mut world = [Vec3AF32::ZERO; 3];
        let mut image = [Vec2F32::ZERO; 3];
        for (w, uv) in world.iter_mut().zip(&mut image) {
            *uv = Vec2F32::new(rng.random_range(0.0..1280.0), rng.random_range(0.0..960.0));
            let depth: f32 = rng.random_range(1.0..10.0);
            let p_cam = depth * (k_inv * Vec3AF32::new(uv.x, uv.y, 1.0));
            *w = r.transpose() * (p_cam - t);
        }
        (r, t, world, image)
    }

    fn pose_distance(a: &PnPResult, r: &Mat3AF32, t: &Vec3AF32) -> f32 {
        let dr: f32 = (a.rotation - *r)
            .to_cols_array()
            .iter()
            .map(|v| v.abs())
            .sum();
        let dt = a.translation - *t;
        dr + dt.x.abs() + dt.y.abs() + dt.z.abs()
    }

    /// Largest pixel reprojection error of the three points under `pose`.
    fn max_reprojection_px(pose: &PnPResult, world: &[Vec3AF32; 3], image: &[Vec2F32; 3]) -> f32 {
        let k = k_default();
        world
            .iter()
            .zip(image)
            .map(|(w, uv)| {
                let p = k * (pose.rotation * *w + pose.translation);
                (Vec2F32::new(p.x / p.z, p.y / p.z) - *uv).length()
            })
            .fold(0.0, f32::max)
    }

    const SCENES: usize = 1000;
    /// The f32 pose rounds to at most 0.02 px over these scenes, for AP3P as well.
    const MAX_REPROJECTION_PX: f32 = 0.05;

    #[test]
    fn recovers_the_true_pose_on_random_scenes() -> Result<(), PnPError> {
        let mut rng = StdRng::seed_from_u64(0);
        let k = k_default();
        for _ in 0..SCENES {
            let (r, t, world, image) = random_scene(&mut rng);
            let poses = solve_p3p_multi(&world, &image, &k)?;
            assert!(!poses.is_empty() && poses.len() <= MAX_P3P_SOLUTIONS);
            for pose in &poses {
                assert!(max_reprojection_px(pose, &world, &image) < MAX_REPROJECTION_PX);
            }
            let best = poses
                .iter()
                .map(|p| pose_distance(p, &r, &t))
                .fold(f32::INFINITY, f32::min);
            // f32 inputs: the worst of these scenes is off by 2e-3.
            assert!(best < 5e-3, "true pose missed by {best}");
        }
        Ok(())
    }

    #[test]
    fn returns_the_same_poses_as_ap3p() -> Result<(), PnPError> {
        let mut rng = StdRng::seed_from_u64(1);
        let k = k_default();
        let mut four_solution_scenes = 0;
        let covers = |a: &[PnPResult], b: &[PnPResult]| {
            a.iter().all(|x| {
                b.iter()
                    .any(|y| pose_distance(x, &y.rotation, &y.translation) < 1e-3)
            })
        };
        for _ in 0..SCENES {
            let (_, _, world, image) = random_scene(&mut rng);
            let p3p = solve_p3p_multi(&world, &image, &k)?;
            let ap3p = solve_ap3p_multi(&world, &image, &k)?;
            assert_eq!(p3p.len(), ap3p.len());
            assert!(covers(&p3p, &ap3p) && covers(&ap3p, &p3p));
            four_solution_scenes += usize::from(p3p.len() == MAX_P3P_SOLUTIONS);
        }
        // Both lines of the degenerate conic were used.
        assert!(four_solution_scenes > 0);
        Ok(())
    }

    #[test]
    fn solve_returns_one_pose_through_the_dispatcher() -> Result<(), PnPError> {
        let mut rng = StdRng::seed_from_u64(2);
        let (_, _, world, image) = random_scene(&mut rng);
        let k = k_default();
        let pose = solve_pnp(&world, &image, &k, None, PnPMethod::P3P)?;
        assert!(max_reprojection_px(&pose, &world, &image) < MAX_REPROJECTION_PX);
        let first = &solve_p3p_multi(&world, &image, &k)?[0];
        assert_eq!(pose.rotation, first.rotation);
        assert_eq!(pose.translation, first.translation);
        Ok(())
    }

    #[test]
    fn degenerate_inputs_give_no_pose() -> Result<(), PnPError> {
        let k = k_default();
        let image = [
            Vec2F32::new(600.0, 400.0),
            Vec2F32::new(700.0, 450.0),
            Vec2F32::new(650.0, 560.0),
        ];
        let collinear = [
            Vec3AF32::new(0.0, 0.0, 4.0),
            Vec3AF32::new(1.0, 0.0, 4.0),
            Vec3AF32::new(2.0, 0.0, 4.0),
        ];
        let coincident = [Vec3AF32::new(0.0, 0.0, 4.0); 3];
        let spread = [
            Vec3AF32::new(0.0, 0.0, 4.0),
            Vec3AF32::new(1.0, 0.0, 5.0),
            Vec3AF32::new(0.0, 1.0, 6.0),
        ];
        let mut non_finite = spread;
        non_finite[1].x = f32::NAN;
        for world in [collinear, coincident, non_finite] {
            assert!(solve_p3p_multi(&world, &image, &k)?.is_empty());
        }
        // Coincident rays cannot see three distinct points.
        assert!(solve_p3p_multi(&spread, &[image[0]; 3], &k)?.is_empty());
        assert!(matches!(
            P3P::solve(&collinear, &image, &k, None, &()),
            Err(PnPError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn wrong_lengths_are_errors() {
        let k = k_default();
        let world = [Vec3AF32::new(0.0, 0.0, 4.0); 4];
        let image = [Vec2F32::new(640.0, 480.0); 4];
        assert!(matches!(
            solve_p3p_multi(&world[..3], &image[..2], &k),
            Err(PnPError::MismatchedArrayLengths {
                left_len: 3,
                right_len: 2,
                ..
            })
        ));
        assert!(matches!(
            solve_p3p_multi(&world, &image, &k),
            Err(PnPError::InsufficientCorrespondences {
                required: 3,
                actual: 4
            })
        ));
    }

    #[test]
    fn multi_into_reuses_and_replaces_the_output_buffer() -> Result<(), PnPError> {
        let mut rng = StdRng::seed_from_u64(3);
        let (_, _, world, image) = random_scene(&mut rng);
        let k = k_default();
        let mut out = Vec::with_capacity(MAX_P3P_SOLUTIONS);
        let allocation = out.as_ptr();
        let first = solve_p3p_multi_into(&world, &image, &k, &mut out)?;
        assert!(first > 0);
        assert_eq!(solve_p3p_multi_into(&world, &image, &k, &mut out)?, first);
        assert_eq!(out.len(), first);
        assert_eq!(out.as_ptr(), allocation);
        assert!(solve_p3p_multi_into(&world[..2], &image[..2], &k, &mut out).is_err());
        assert!(out.is_empty());
        Ok(())
    }

    #[test]
    fn polish_stop_does_not_depend_on_the_scene_scale() {
        // Exact depths of a triangle seen from the origin, in metres and in
        // millimetres: neither needs a Newton step.
        let points = [[0.3, -0.2, 4.0], [1.1, 0.4, 5.0], [-0.6, 0.9, 6.0]];
        for unit in [1.0, 1e3] {
            let p = points.map(|q: [f64; 3]| Vec3F64::new(q[0], q[1], q[2]) * unit);
            let d = p.map(|q| q.dot(q).sqrt());
            let m = p.map(|q| q / q.dot(q).sqrt());
            let side = |i: usize, j: usize| (p[i] - p[j]).dot(p[i] - p[j]);
            let cosines = Cosines {
                a01: side(0, 1),
                a02: side(0, 2),
                a12: side(1, 2),
                m01: m[0].dot(m[1]),
                m02: m[0].dot(m[2]),
                m12: m[1].dot(m[2]),
            };
            let mut polished = d;
            assert_eq!(refine_depths(&mut polished, &cosines), 0, "unit {unit}");
            assert_eq!(polished, d);
        }
    }

    #[test]
    fn cubic_root_covers_each_discriminant_sign() {
        // s³ - 1: one real root.
        let (s, single) = cubic_one_real_root(0.0, 0.0, -1.0);
        assert!((s - 1.0).abs() < 1e-12 && single);
        // (s - 1)(s - 2)(s - 3): three real roots.
        let (s, single) = cubic_one_real_root(-6.0, 11.0, -6.0);
        assert!([1.0, 2.0, 3.0].iter().any(|r| (s - r).abs() < 1e-9) && !single);
        // (s - 2)³: triple root.
        let (s, single) = cubic_one_real_root(-6.0, 12.0, -8.0);
        assert!((s - 2.0).abs() < 1e-9 && !single);
        // (s - 1)²(s + 2): the simple root of a double-root cubic.
        let (s, single) = cubic_one_real_root(0.0, -3.0, 2.0);
        assert!((s + 2.0).abs() < 1e-9 && !single);
    }

    #[test]
    fn quadratic_roots_cover_each_branch() {
        let sorted = |(r, n): ([f64; 2], usize)| {
            let mut r = r[..n].to_vec();
            r.sort_by(f64::total_cmp);
            r
        };
        // (τ - 2)(τ - 3), b < 0.
        assert_eq!(sorted(quadratic_real_roots(-5.0, 6.0)), [2.0, 3.0]);
        // (τ + 2)(τ + 3), b > 0.
        assert_eq!(sorted(quadratic_real_roots(5.0, 6.0)), [-3.0, -2.0]);
        // τ² + 1: no real root.
        assert_eq!(quadratic_real_roots(0.0, 1.0).1, 0);
        // A discriminant of -1e-13 is a rounded double root.
        assert_eq!(sorted(quadratic_real_roots(2.0, 1.0 + 2.5e-14)), [-1.0]);
    }
}
