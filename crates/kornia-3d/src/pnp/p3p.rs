//! P3P solver of Ding, Yang, Larsson, Olsson and Åström.
//!
//! Paper: ["Revisiting the P3P Problem", CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Ding_Revisiting_the_P3P_Problem_CVPR_2023_paper.pdf).
//!
//! Reference: the authors' adjoint solver `ding/ding_adjoint.h` in
//! <https://github.com/yaqding/P3P> (Apache-2.0), the refined method 2 of the
//! paper. PoseLib ships the same algorithm as `PoseLib/solvers/p3p.cc`. That
//! repository builds on the Lambda Twist benchmark code (GPL-3.0); its
//! polynomial-root and depth-polish helpers come from there, so this port
//! takes the roots from kornia's shared helpers and writes the Newton polish
//! from its equations instead.
//!
//! With unit bearings `m_i`, the depths `d_i` of the three points satisfy
//! the law of cosines. Dividing by the third depth leaves two conics in two
//! unknowns. Their pencil `C1 + s C2` contains a degenerate conic for each
//! root `s` of a cubic. The solver takes a real root, splits that conic
//! into its two lines through the adjugate of `C` and intersects each line
//! with one conic: a quadratic per line. A few Newton steps polish the
//! depths, and the rotation maps the world triangle's frame onto the camera
//! one. The sign of the cubic's discriminant says whether the second line
//! can be skipped. Up to four poses are returned, all with positive depths.
//!
//! On well-posed samples it returns the same poses as [`super::ap3p`] (as
//! many over a million random scenes of the paper's protocol, the same sets
//! in this module's tests). On real samples it also finds the roots AP3P's
//! quartic misses: on 300,000 random triples of EPOS queries, 585,585 of its
//! poses reproject their three points within 1 px and 2 do not, against
//! 568,569 and 3,859 for AP3P. On those triples a call inside RANSAC takes
//! about 210 ns against AP3P's 232 ns (Apple Silicon, no output allocation)
//! because RANSAC candidates skip the Rodrigues vector, which is about 35 ns
//! of AP3P's call; the two solvers themselves take about the same time. The
//! paper's 2.3× (on this machine, in the authors' C++ benchmark) is measured
//! against OpenCV's AP3P code, which is slower than the Rust port of it.
//!
//! # Departures from the reference
//!
//! The reference fails on degenerate but valid inputs that exact data
//! produces (symmetric or thin triangles); each case below has a test that
//! runs it in all six correspondence orders.
//!
//! - Image points arrive in pixels with `K`, as for [`super::ap3p`]. The
//!   bearings are `normalize(K⁻¹ [u, v, 1])` with `fx`, `fy`, `cx`, `cy`
//!   (skew is ignored, as in AP3P).
//! - The cubic and the line quadratics are solved by the shared helpers of
//!   the seven-point solver (`cubic_roots`, `quadratic_roots`): Cardano with
//!   one cube root, a clamped `acos` and relative double-root bands.
//! - Each real root of the cubic is tried in turn until its conic splits
//!   into real lines (the reference takes the first, whose lines are
//!   imaginary at a double root). When `det(C2)` vanishes (an isosceles
//!   triangle whose apex is seen symmetrically) the cubic drops to a
//!   quadratic, where the reference divides by zero; its finite roots are
//!   tried, then `C2` itself (the root `s = ∞`).
//! - The two lines are the first column and row of `C + [v]x`, as in the
//!   reference, unless one of them cancels to zero; then those through its
//!   largest entry.
//! - A line quadratic is made monic only while its leading term is not
//!   negligible (it vanishes on symmetric triangles, where the reference
//!   loses the linear root), and a line that lies in its conic (a line of a
//!   degenerate `C2`) is intersected with the other conic.
//! - The Newton polish solves its 3×3 system directly. It stops once the
//!   residuals are small against the squared sides or reach their rounding
//!   floor, which grows with the squared depths. The reference's absolute
//!   `1e-10` was rarely met in millimetres or at tens of metres (3.1 to 3.5
//!   polish iterations per call against 1.02, 38 % slower than AP3P on EPOS
//!   samples).
//! - The rotation maps an orthonormal frame of the world triangle onto one
//!   of the camera-side edges, so it is a rotation whatever error the depths
//!   keep; the reference's `Y X⁻¹` amplifies that error on thin triangles
//!   into a non-rigid matrix. The translation fits the centroids.
//! - The second line of a single-root cubic is skipped only once the first
//!   line gave a pose that passed the polish and finiteness checks (the
//!   reference counts poses before those checks).
//! - Non-finite inputs and collinear or coincident world points are
//!   reported as [`PnPError::InvalidInput`] (the reference returns NaN
//!   poses); NaN roots and depths are dropped, the polished depths must stay
//!   positive, and non-finite poses are discarded.
//! - [`solve_p3p_multi`] fills `rvec`; the RANSAC path leaves it zero and
//!   RANSAC sets it on the pose it returns.

use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec3AF32, Vec3F64, SO3F32};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;

use super::ops::{vec2_is_finite, vec3_is_finite};
use super::{PnPError, PnPResult, PnPSolver};
use crate::pose::{cubic_roots, quadratic_roots, ROOT_EPS};

/// Number of correspondences the solver takes.
const P3P_POINTS: usize = 3;
/// Most poses one call returns: two lines with two intersections each.
const MAX_P3P_SOLUTIONS: usize = 4;
/// A first row or column of `C + [v]x` below this fraction of the terms it
/// is made of has cancelled to zero; the largest entry is used instead.
const LINE_PIVOT_TOL: f64 = 1e-3;
/// World triangles whose edge angle has `sin²` below this are collinear.
const COLLINEAR_SIN2_TOL: f64 = 1e-12;
/// Newton steps on the depths after the closed-form solve.
const REFINE_ITERATIONS: usize = 5;
/// Stop the Newton steps once the summed law-of-cosines residuals drop below
/// this fraction of the summed squared sides ...
const REFINE_RESIDUAL_TOL: f64 = 1e-10;
/// ... plus this fraction of the summed squared depths, where they round.
const ROUNDING_FLOOR: f64 = 64.0 * f64::EPSILON;

/// Marker type for the Ding et al. (CVPR 2023) P3P solver.
///
/// [`PnPSolver::solve`] takes exactly three correspondences, ignores
/// `distortion` (pass undistorted pixels) and returns the first of up to
/// four poses. Three points do not tell those poses apart; use
/// [`solve_p3p_multi`] to get all of them.
///
/// Besides the errors of [`solve_p3p_multi`], `solve` returns
/// [`PnPError::CheiralityCheckFailed`] when no pose with positive depths fits
/// the three correspondences, as [`super::AP3P`] does.
pub struct P3P;

impl PnPSolver for P3P {
    type Param = ();

    /// Return the first pose of [`solve_p3p_multi`] (see [`P3P`]).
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
            .ok_or(PnPError::CheiralityCheckFailed)
    }
}

/// Solve P3P and return every pose with positive depths (at most four).
///
/// The rotation maps **world → camera**.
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
/// empty when no real pose exists (noisy or mismatched correspondences).
///
/// # Errors
///
/// * [`PnPError::MismatchedArrayLengths`] - The slices differ in length.
/// * [`PnPError::InsufficientCorrespondences`] - They do not hold exactly three points.
/// * [`PnPError::InvalidInput`] - A coordinate is not finite, or the world
///   points are coincident, collinear or nearly so: the triangle's largest
///   angle has a squared sine of at most `1e-12`.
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
    // RANSAC filters its correspondences before sampling; check them here.
    if !(points_world.iter().all(|&p| vec3_is_finite(p))
        && points_image.iter().all(|&p| vec2_is_finite(p)))
    {
        return Err(PnPError::InvalidInput(
            "P3P: the correspondences are not finite".to_string(),
        ));
    }
    let mut poses = Vec::with_capacity(MAX_P3P_SOLUTIONS);
    solve_p3p_multi_into(points_world, points_image, k, &mut poses)?;
    for pose in &mut poses {
        pose.rvec = SO3F32::from_matrix(&pose.rotation).log();
    }
    Ok(poses)
}

/// Clear `out` and fill it with the poses of [`solve_p3p_multi`], leaving
/// their `rvec` zero: RANSAC scores the candidates by `rotation` and
/// `translation` and sets `rvec` on the pose it returns. The rotation
/// vector costs about a sixth of a call. Unlike [`solve_p3p_multi`] it does
/// not check that the coordinates are finite (RANSAC filters them first);
/// non-finite world points still return [`PnPError::InvalidInput`].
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
        Vec3F64::new(
            (f64::from(uv.x) - cx) / fx,
            (f64::from(uv.y) - cy) / fy,
            1.0,
        )
        .normalize()
    };
    let world = Vec3F64::from;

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
    )?;
    Ok(out.len())
}

/// Push onto `out` every pose with `d_i x_i = R X_i + t`, `d_i > 0`, for
/// unit bearings `x` and world points `big_x`.
///
/// Return [`PnPError::InvalidInput`] when the world points are collinear or
/// coincident.
fn p3p_from_bearings(
    x: [Vec3F64; 3],
    big_x: [Vec3F64; 3],
    out: &mut Vec<PnPResult>,
) -> Result<(), PnPError> {
    let [mut x0, mut x1, mut x2] = x;
    let mut big_x = big_x;
    let mut x01 = big_x[0] - big_x[1];
    let mut x02 = big_x[0] - big_x[2];
    let x12 = big_x[1] - big_x[2];
    let mut a01 = x01.dot(x01);
    let mut a02 = x02.dot(x02);
    let mut a12 = x12.dot(x12);

    // Relabel so that the side opposite point 0, |X1 - X2|, is the longest.
    if a01 > a02 {
        if a01 > a12 {
            core::mem::swap(&mut x0, &mut x2);
            big_x.swap(0, 2);
            core::mem::swap(&mut a01, &mut a12);
            x01 = -x12;
            x02 = -x02;
        }
    } else if a02 > a12 {
        core::mem::swap(&mut x0, &mut x1);
        big_x.swap(0, 1);
        core::mem::swap(&mut a02, &mut a12);
        x01 = -x01;
        x02 = x12;
    }
    // |X01 × X02|² = a01 a02 sin²θ: a collinear or coincident triangle fixes no pose.
    let normal = x01.cross(x02);
    let spread = normal.dot(normal) > COLLINEAR_SIN2_TOL * a01 * a02;
    if !spread {
        return Err(PnPError::InvalidInput(
            "P3P: the world points are coincident, collinear or nearly collinear".to_string(),
        ));
    }
    let world_frame = Triangle {
        frame_t: orthonormal_frame(x01, normal).transpose(),
        centroid: (big_x[0] + big_x[1] + big_x[2]) * (1.0 / 3.0),
    };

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
    // det(C1 + s C2) = k3 s³ + k2 s² + k1 s + k0, with k3 = det(C2).
    let k3 = bsqm12sq + b * m02sq;
    let k2 = (a - 1.0) * m02sq + abm12sq + bsqm12sq + b * m013;
    let k1 = asqm12sq + abm12sq + a * m013 + (b - 1.0) * m01sq;
    let k0 = asqm12sq + a * m01sq;

    // The pencil member C1 + s C2, or C2 itself for s = ∞.
    let pencil = |s: f64| {
        [
            -a + s * (1.0 - b),
            -m02 * s,
            m12 * (a + b * s),
            s + 1.0,
            -m01,
            1.0 - a - b * s,
        ]
    };
    let c2 = [1.0 - b, -m02, b * m12, 1.0, 0.0, -b];

    // Any real root gives a degenerate conic through the solutions, except a
    // double root, whose lines can be imaginary: take the first root whose
    // lines are real (the trigonometric one first when there are three). A
    // single real root means one line already holds every real intersection.
    let (roots, root_count, with_c2, single_real_root) =
        if k3.abs() > ROOT_EPS * k2.abs().max(k1.abs()).max(k0.abs()) {
            let inv = 1.0 / k3;
            let (roots, n) = cubic_roots(1.0, k2 * inv, k1 * inv, k0 * inv);
            (roots, n, false, n == 1)
        } else {
            // C2 is degenerate (e.g. an isosceles triangle seen symmetrically):
            // s = ∞ is a root and the rest solve the remaining quadratic; C2
            // itself comes last, and is the single real root when there is
            // no other.
            let (roots, n) = line_quadratic_roots(k2, k1, k0);
            (roots, n, true, n == 0)
        };
    let mut lines = None;
    for &s in &roots[..root_count] {
        lines = conic_lines(pencil(s));
        if lines.is_some() {
            break;
        }
    }
    if lines.is_none() && with_c2 {
        lines = conic_lines(c2);
    }
    let Some(lines) = lines else {
        return Ok(());
    };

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
            // The line meets the second conic (E02 in τ = d1 / d2) where
            // the quadratic vanishes; it is not normalised by its leading
            // term, which vanishes on symmetric triangles. A line of a
            // degenerate C2 lies in that conic, then E01 is used.
            let e02 = [
                w1 * w1 - b,
                2.0 * (b * m12 - m02 * w1 + w0 * w1),
                w0 * w0 - 2.0 * m02 * w0 - b + 1.0,
            ];
            let quadratic = if vanishes(e02, w0, w1) {
                [
                    w1 * w1 + 1.0 - 2.0 * m01 * w1 - a,
                    2.0 * (w0 * w1 - m01 * w0 + a * m12),
                    w0 * w0 - a,
                ]
            } else {
                e02
            };
            let (taus, n_taus) = line_quadratic_roots(quadratic[0], quadratic[1], quadratic[2]);
            // `tau > 0.0` and `d0 >= 0.0` also drop NaN.
            for &tau in taus[..n_taus].iter().filter(|&&tau| tau > 0.0) {
                let d2 = (a12 / (tau * (tau - 2.0 * m12) + 1.0)).sqrt();
                let d1 = tau * d2;
                let d0 = w0 * d2 + w1 * d1;
                if d0 >= 0.0 {
                    push_pose([d0, d1, d2], &cosines, [x0, x1, x2], &world_frame, out);
                }
            }
        } else {
            let w0 = -p1 / p0;
            let w1 = -p2 / p0;
            // The first conic (E01 in τ = d1 / d0), or E02 when the line lies in it.
            let e01 = [
                -a * w1 * w1 + 2.0 * a * m12 * w1 - a + 1.0,
                2.0 * (a * m12 * w0 - m01 - a * w0 * w1),
                1.0 - a * w0 * w0,
            ];
            let quadratic = if vanishes(e01, w0, w1) {
                [
                    (1.0 - b) * w1 * w1 + 2.0 * b * m12 * w1 - b,
                    2.0 * ((1.0 - b) * w0 * w1 - m02 * w1 + b * m12 * w0),
                    1.0 + (1.0 - b) * w0 * w0 - 2.0 * m02 * w0,
                ]
            } else {
                e01
            };
            let (taus, n_taus) = line_quadratic_roots(quadratic[0], quadratic[1], quadratic[2]);
            for &tau in taus[..n_taus].iter().filter(|&&tau| tau > 0.0) {
                let d0 = (a01 / (tau * (tau - 2.0 * m01) + 1.0)).sqrt();
                let d1 = tau * d0;
                let d2 = w0 * d0 + w1 * d1;
                if d2 >= 0.0 {
                    push_pose([d0, d1, d2], &cosines, [x0, x1, x2], &world_frame, out);
                }
            }
        }
        // With a single real cubic root, one line already holds every real
        // intersection once it has any (counted after the polish and
        // finiteness checks, see the module's departures).
        if single_real_root && out.len() > start {
            break;
        }
    }
    Ok(())
}

/// Whether a line quadratic is identically zero (the line lies in that
/// conic): its coefficients are negligible against the magnitude of their
/// terms, which grows with `w0² + w1²`.
fn vanishes([qa, qb, qc]: [f64; 3], w0: f64, w1: f64) -> bool {
    qa.abs().max(qb.abs()).max(qc.abs()) <= ROOT_EPS * (1.0 + w0 * w0 + w1 * w1)
}

/// Real roots of `a τ² + b τ + c` through [`quadratic_roots`]: made monic
/// unless the leading term is negligible against the others, in which case
/// the linear root is kept. A non-finite or all-zero quadratic has none.
fn line_quadratic_roots(a: f64, b: f64, c: f64) -> ([f64; 3], usize) {
    let scale = a.abs().max(b.abs()).max(c.abs());
    if a.abs() > ROOT_EPS * scale {
        let inv = 1.0 / a;
        quadratic_roots(1.0, b * inv, c * inv, ROOT_EPS)
    } else if scale > 0.0 && scale.is_finite() {
        let inv = 1.0 / scale;
        quadratic_roots(0.0, b * inv, c * inv, ROOT_EPS)
    } else {
        ([0.0; 3], 0)
    }
}

/// The two real lines of the degenerate conic `C` given by its upper
/// triangle `[c00, c01, c02, c11, c12, c22]`, or `None` when they are
/// imaginary or not finite.
#[inline(always)]
fn conic_lines([c00, c01, c02, c11, c12, c22]: [f64; 6]) -> Option<[[f64; 3]; 2]> {
    // -adj(C) = v vᵀ, with v the intersection point of the two lines.
    let adj00 = c12 * c12 - c11 * c22;
    let adj11 = c02 * c02 - c00 * c22;
    let adj22 = c01 * c01 - c00 * c11;
    let adj01 = c01 * c22 - c02 * c12;
    let adj02 = c02 * c11 - c01 * c12;
    let adj12 = c00 * c12 - c02 * c01;
    // v from the column with the largest diagonal entry; none positive means
    // imaginary lines (a double root of the cubic).
    let (largest, column) = if adj00 > adj11 {
        if adj00 > adj22 {
            (adj00, [adj00, adj01, adj02])
        } else {
            (adj22, [adj02, adj12, adj22])
        }
    } else if adj11 > adj22 {
        (adj11, [adj01, adj11, adj12])
    } else {
        (adj22, [adj02, adj12, adj22])
    };
    if largest.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
        return None;
    }
    let inv = 1.0 / largest.sqrt();
    let (v1, v2) = (column[1] * inv, column[2] * inv);
    // C + [v]x = 2 p qᵀ: its first column and first row are the two lines, as
    // in the reference, unless one of them cancels to zero (p0 or q0 = 0).
    let lines = [[c00, c01 + v2, c02 - v1], [c00, c01 - v2, c02 + v1]];
    let terms = c00.abs() + c01.abs() + c02.abs() + v1.abs() + v2.abs();
    let vanishing =
        |l: &[f64; 3]| l[0].abs().max(l[1].abs()).max(l[2].abs()) <= LINE_PIVOT_TOL * terms;
    if !(vanishing(&lines[0]) || vanishing(&lines[1])) {
        return terms.is_finite().then_some(lines);
    }
    // Then the column and the row through the largest entry.
    let v0 = column[0] * inv;
    let d = [
        [c00, c01 - v2, c02 + v1],
        [c01 + v2, c11, c12 - v0],
        [c02 - v1, c12 + v0, c22],
    ];
    let mut pivot = (0, 0);
    for (i, row) in d.iter().enumerate() {
        for (j, entry) in row.iter().enumerate() {
            if entry.abs() > d[pivot.0][pivot.1].abs() {
                pivot = (i, j);
            }
        }
    }
    let (i, j) = pivot;
    let largest_entry = d[i][j].abs();
    (largest_entry > 0.0 && largest_entry.is_finite())
        .then_some([[d[0][j], d[1][j], d[2][j]], d[i]])
}

/// Columns of an orthonormal frame with its first axis along `edge` and its
/// third along `normal` (perpendicular to `edge`).
fn orthonormal_frame(edge: Vec3F64, normal: Vec3F64) -> Mat3F64 {
    let e1 = edge.normalize();
    let e3 = normal.normalize();
    Mat3F64::from_cols(e1, e3.cross(e1), e3)
}

/// The world triangle as [`push_pose`] needs it: the transposed frame of
/// [`orthonormal_frame`] on `X0 - X1` and the triangle normal, and the centroid.
struct Triangle {
    frame_t: Mat3F64,
    centroid: Vec3F64,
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
/// The rotation maps the world frame of the triangle onto the frame of the
/// camera-side edges `d0 x0 - d1 x1` and `d0 x0 - d2 x2`, so it is a rotation
/// whatever errors the depths keep (`Y X⁻¹`, as in the reference, is not
/// once those errors are amplified by a thin triangle). The translation fits
/// the centroids.
fn push_pose(
    mut d: [f64; 3],
    c: &Cosines,
    x: [Vec3F64; 3],
    world: &Triangle,
    out: &mut Vec<PnPResult>,
) {
    refine_depths(&mut d, c);
    if !(d[0] > 0.0 && d[1] > 0.0 && d[2] > 0.0) {
        return;
    }
    let v1 = d[0] * x[0] - d[1] * x[1];
    let v2 = d[0] * x[0] - d[2] * x[2];
    let r = orthonormal_frame(v1, v1.cross(v2)) * world.frame_t;
    let t = (d[0] * x[0] + d[1] * x[1] + d[2] * x[2]) * (1.0 / 3.0) - r * world.centroid;
    // Checked after the f32 cast, which overflows a translation past f32::MAX.
    let translation = Vec3AF32::new(t.x as f32, t.y as f32, t.z as f32);
    if !(r.is_finite() && vec3_is_finite(translation)) {
        return;
    }
    out.push(PnPResult {
        rotation: Mat3AF32::from_cols_array(&r.to_cols_array().map(|v| v as f32)),
        translation,
        rvec: Vec3AF32::ZERO,
        reproj_rmse: None,
        num_iterations: None,
        converged: Some(true),
    });
}

/// Newton steps on the law-of-cosines residuals
/// `f_ij(d) = d_i² + d_j² - 2 m_ij d_i d_j - a_ij` for the pairs (0, 1),
/// (0, 2) and (1, 2), stopping once their summed magnitude is below
/// [`REFINE_RESIDUAL_TOL`] times the summed squared depths.
///
/// Return the number of steps taken.
fn refine_depths(d: &mut [f64; 3], c: &Cosines) -> usize {
    let pairs = [
        (0, 1, c.m01, c.a01),
        (0, 2, c.m02, c.a02),
        (1, 2, c.m12, c.a12),
    ];
    // Stop once the residuals are small against the sides, which fix the
    // shape, or at their rounding floor, which grows with the squared depths
    // (see the module's departures).
    let tolerance = REFINE_RESIDUAL_TOL * (c.a01 + c.a02 + c.a12)
        + ROUNDING_FLOOR * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for step in 0..REFINE_ITERATIONS {
        let residuals =
            pairs.map(|(i, j, m, a)| d[i] * d[i] + d[j] * d[j] - 2.0 * m * d[i] * d[j] - a);
        if residuals.iter().map(|r| r.abs()).sum::<f64>() < tolerance {
            return step;
        }
        // Row k of the Jacobian: ∂f_ij/∂d_i = 2 (d_i - m_ij d_j), and the
        // same with i and j swapped; zero for the third depth.
        let mut jacobian = [[0.0; 3]; 3];
        for (row, &(i, j, m, _)) in jacobian.iter_mut().zip(&pairs) {
            row[i] = 2.0 * (d[i] - m * d[j]);
            row[j] = 2.0 * (d[j] - m * d[i]);
        }
        let [r0, r1, r2] = jacobian;
        let columns = Mat3F64::from_cols_array(&[
            r0[0], r1[0], r2[0], r0[1], r1[1], r2[1], r0[2], r1[2], r2[2],
        ]);
        let delta = columns.inverse() * Vec3F64::new(residuals[0], residuals[1], residuals[2]);
        *d = [d[0] - delta.x, d[1] - delta.y, d[2] - delta.z];
    }
    REFINE_ITERATIONS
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

    /// Largest pixel reprojection error of the three points under `pose`,
    /// computed in `f64` from the `f32` pose.
    fn max_reprojection_px(pose: &PnPResult, world: &[Vec3AF32; 3], image: &[Vec2F32; 3]) -> f64 {
        let r = pose.rotation.to_cols_array().map(f64::from);
        let t = Vec3F64::from(pose.translation);
        world
            .iter()
            .zip(image)
            .map(|(w, uv)| {
                let w = Vec3F64::from(*w);
                let p = Vec3F64::new(
                    r[0] * w.x + r[3] * w.y + r[6] * w.z,
                    r[1] * w.x + r[4] * w.y + r[7] * w.z,
                    r[2] * w.x + r[5] * w.y + r[8] * w.z,
                ) + t;
                let u = 800.0 * p.x / p.z + 640.0 - f64::from(uv.x);
                let v = 800.0 * p.y / p.z + 480.0 - f64::from(uv.y);
                (u * u + v * v).sqrt()
            })
            .fold(0.0, f64::max)
    }

    const SCENES: usize = 1000;
    /// The true pose, rounded to `f32`, reprojects well within this. Other
    /// roots can put a point next to the camera plane, where rounding is
    /// magnified, so only the true pose is held to it.
    const MAX_REPROJECTION_PX: f64 = 0.05;

    #[test]
    fn recovers_the_true_pose_on_random_scenes() -> Result<(), PnPError> {
        let mut rng = StdRng::seed_from_u64(0);
        let k = k_default();
        for _ in 0..SCENES {
            let (r, t, world, image) = random_scene(&mut rng);
            let poses = solve_p3p_multi(&world, &image, &k)?;
            assert!(!poses.is_empty() && poses.len() <= MAX_P3P_SOLUTIONS);
            for pose in &poses {
                assert!(rigidity_error(&pose.rotation) < 1e-5);
            }
            let best = poses
                .iter()
                .min_by(|p, q| pose_distance(p, &r, &t).total_cmp(&pose_distance(q, &r, &t)))
                .ok_or(PnPError::CheiralityCheckFailed)?;
            // f32 inputs: the worst of these scenes is off by 2e-3.
            let distance = pose_distance(best, &r, &t);
            assert!(distance < 5e-3, "true pose missed by {distance}");
            assert!(max_reprojection_px(best, &world, &image) < MAX_REPROJECTION_PX);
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
    fn rvec_is_filled_by_the_public_solver_only() -> Result<(), PnPError> {
        let mut rng = StdRng::seed_from_u64(4);
        let (_, _, world, image) = random_scene(&mut rng);
        let k = k_default();
        let public = solve_p3p_multi(&world, &image, &k)?;
        let mut internal = Vec::new();
        solve_p3p_multi_into(&world, &image, &k, &mut internal)?;
        assert_eq!(public.len(), internal.len());
        for (p, i) in public.iter().zip(&internal) {
            assert_eq!(p.rvec, SO3F32::from_matrix(&p.rotation).log());
            assert_ne!(p.rvec, Vec3AF32::ZERO);
            assert_eq!(i.rvec, Vec3AF32::ZERO);
            assert_eq!((p.rotation, p.translation), (i.rotation, i.translation));
        }
        Ok(())
    }

    #[test]
    fn degenerate_inputs_are_errors() -> Result<(), PnPError> {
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
            assert!(matches!(
                solve_p3p_multi(&world, &image, &k),
                Err(PnPError::InvalidInput(_))
            ));
        }
        let mut nan_image = image;
        nan_image[2].y = f32::INFINITY;
        assert!(matches!(
            solve_p3p_multi(&spread, &nan_image, &k),
            Err(PnPError::InvalidInput(_))
        ));
        assert!(matches!(
            P3P::solve(&collinear, &image, &k, None, &()),
            Err(PnPError::InvalidInput(_))
        ));
        // Coincident rays are valid input that no pose fits.
        assert!(solve_p3p_multi(&spread, &[image[0]; 3], &k)?.is_empty());
        assert!(matches!(
            P3P::solve(&spread, &[image[0]; 3], &k, None, &()),
            Err(PnPError::CheiralityCheckFailed)
        ));
        Ok(())
    }

    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    /// Largest entry of `RᵀR - I`.
    fn rigidity_error(r: &Mat3AF32) -> f32 {
        (r.transpose() * *r - Mat3AF32::IDENTITY)
            .to_cols_array()
            .iter()
            .fold(0.0, |m, v| m.max(v.abs()))
    }

    /// Solve every correspondence order of `world` seen from `(r, t)` with
    /// `K = I`. Every pose must be a rotation, and the true one must be within
    /// `tolerance` (rotation L1 plus translation error relative to `1 + |t|`).
    fn assert_recovered_in_every_order(
        world: [[f32; 3]; 3],
        r: Mat3AF32,
        t: Vec3AF32,
        tolerance: f32,
    ) -> Result<(), PnPError> {
        let world = world.map(|p| Vec3AF32::new(p[0], p[1], p[2]));
        for order in ORDERS {
            let w = order.map(|i| world[i]);
            let image = w.map(|p| {
                let c = r * p + t;
                Vec2F32::new(c.x / c.z, c.y / c.z)
            });
            let poses = solve_p3p_multi(&w, &image, &Mat3AF32::IDENTITY)?;
            for pose in &poses {
                assert!(
                    rigidity_error(&pose.rotation) < 1e-5,
                    "{order:?}: not a rotation"
                );
            }
            let best = poses
                .iter()
                .map(|p| {
                    let dr: f32 = (p.rotation - r)
                        .to_cols_array()
                        .iter()
                        .map(|v| v.abs())
                        .sum();
                    dr + (p.translation - t).length() / (1.0 + t.length())
                })
                .fold(f32::INFINITY, f32::min);
            assert!(
                best < tolerance,
                "{order:?}: true pose missed by {best} among {} poses",
                poses.len()
            );
        }
        Ok(())
    }

    #[test]
    fn degenerate_valid_triangles_in_every_order() -> Result<(), PnPError> {
        let (identity, origin) = (Mat3AF32::IDENTITY, Vec3AF32::ZERO);
        // det(C2) = 0: the pencil's cubic has no s³ term.
        let isosceles = [[-1.0, 0.0, 4.0], [1.0, 0.0, 4.0], [0.0, 2.0, 4.0]];
        assert_recovered_in_every_order(isosceles, identity, origin, 1e-5)?;
        // A line's quadratic loses its leading term.
        let tall = [[-0.5, 0.0, 4.0], [0.5, 0.0, 4.0], [0.0, 4.0, 4.0]];
        assert_recovered_in_every_order(tall, identity, origin, 1e-5)?;
        // C2 is degenerate, a line of it lies in the conic used for it, and
        // a first row or column of C + [v]x vanishes.
        let pivot = [[-1.0, 0.0, 4.0], [0.0, -1.0, 4.0], [-2.0, -2.0, 4.0]];
        assert_recovered_in_every_order(pivot, identity, origin, 1e-5)?;
        // The first real root of the cubic gives imaginary lines.
        let root = [[-2.0, -1.0, 4.0], [0.0, 0.0, 4.0], [1.0, 0.0, 4.0]];
        assert_recovered_in_every_order(root, identity, origin, 1e-5)?;
        // A thin triangle 300 units away, where `Y X⁻¹` is far from a
        // rotation. The problem itself is ill-conditioned in f32: AP3P misses
        // the true pose by 1.4e-2 here, P3P by at most 5.6e-2.
        let thin = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.001, 0.0]];
        assert_recovered_in_every_order(thin, identity, Vec3AF32::new(1.875, 0.625, 300.0), 0.1)?;
        Ok(())
    }

    #[test]
    fn conic_lines_split_any_real_line_pair() {
        // C = p qᵀ + q pᵀ for two lines; q has no first coefficient, so the
        // first column or row of C + [v]x vanishes.
        let parallel = |a: [f64; 3], b: [f64; 3]| {
            let (a, b) = (
                Vec3F64::new(a[0], a[1], a[2]),
                Vec3F64::new(b[0], b[1], b[2]),
            );
            a.length() > 0.0 && a.cross(b).length() <= 1e-12 * a.length() * b.length()
        };
        for (p, q) in [
            ([1.0, 2.0, -1.0], [0.0, 1.0, 3.0]),
            ([0.0, -1.0, 2.0], [2.0, 0.5, -1.0]),
            ([1.0, 2.0, -1.0], [3.0, -1.0, 0.5]),
        ] {
            let c = |i: usize, j: usize| p[i] * q[j] + q[i] * p[j];
            let lines = conic_lines([c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)])
                .unwrap_or_else(|| panic!("{p:?} {q:?}: no lines"));
            assert!(
                (parallel(lines[0], p) && parallel(lines[1], q))
                    || (parallel(lines[0], q) && parallel(lines[1], p)),
                "{p:?} {q:?}: got {lines:?}"
            );
        }
        // x² + y² = 0 is a pair of imaginary lines.
        assert!(conic_lines([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).is_none());
    }

    #[test]
    fn symmetric_line_keeps_its_linear_root() -> Result<(), PnPError> {
        // A line's quadratic loses its leading term here (w1² = b = 1): the
        // pose with depths (4.0570, 3.8802, 5.6562) is its linear root.
        let world = [
            Vec3AF32::new(-0.5, 0.0, 4.0),
            Vec3AF32::new(0.5, 0.0, 4.0),
            Vec3AF32::new(0.0, 4.0, 4.0),
        ];
        let image = [
            Vec2F32::new(-0.125, 0.0),
            Vec2F32::new(0.125, 0.0),
            Vec2F32::new(0.0, 1.0),
        ];
        let poses = solve_p3p_multi(&world, &image, &Mat3AF32::IDENTITY)?;
        let expected = [4.057_015_3_f32, 3.880_238_6, 5.656_163_7];
        let found = poses.iter().any(|pose| {
            world.iter().zip(expected).all(|(w, depth)| {
                ((pose.rotation * *w + pose.translation).length() - depth).abs() < 1e-4
            })
        });
        assert!(found, "linear-root pose missing from {} poses", poses.len());
        Ok(())
    }

    #[test]
    fn matches_the_reference_pose_set() -> Result<(), PnPError> {
        // Generated with the authors' `ding/ding_adjoint.h`
        // (github.com/yaqding/P3P at a677f969, f64) on this f32-exact input,
        // K = I: its four poses, rotation row-major and translation.
        let world = [
            Vec3AF32::new(-3.625, 1.25, 7.0625),
            Vec3AF32::new(1.625, 0.75, 5.25),
            Vec3AF32::new(-1.3125, 3.6875, 9.75),
        ];
        let image = [
            Vec2F32::new(-0.109375, -0.484375),
            Vec2F32::new(0.453125, 0.09375),
            Vec2F32::new(-0.40625, 0.09375),
        ];
        #[rustfmt::skip]
        let reference: [([f64; 9], [f64; 3]); 4] = [
            ([0.41227388901418016, -0.4550365773894058, -0.789285723724216,
              0.5608934731018379, 0.8094623656994036, -0.1736928045374413,
              0.7179336684324539, -0.3710962028289427, 0.5889472437978284],
             [7.148735272400992, 0.08305983702304776, 3.3767339111565815]),
            ([0.19422940823839938, -0.9787440832782408, -0.0658403859587845,
              0.8221860086673403, 0.12581641463859647, 0.5551399796079923,
              -0.535056169132766, -0.1619575538693088, 0.829146939099241],
             [1.703099578602376, -4.150623134574823, -1.2898061001028251]),
            ([0.48456203583093516, 0.169866449891303, -0.8581054845604384,
              0.871009022055306, -0.0029832540133197757, 0.4912579604380488,
              0.08088829908978686, -0.9854625763552959, -0.14940078203792564],
             [6.928697492133147, -3.3015413035604126, 8.75963644868309]),
            ([0.45269077072725206, -0.43235981517650496, -0.7798307869781146,
              0.831710601124434, 0.5200308960337405, 0.1944873855744329,
              0.3214475728258024, -0.7366361770853265, 0.5950114289099976],
             [6.996137398108789, -2.0770851060445406, 4.218598207314507]),
        ];
        let poses = solve_p3p_multi(&world, &image, &Mat3AF32::IDENTITY)?;
        assert_eq!(poses.len(), reference.len());
        for (rows, t) in reference {
            let rows = rows.map(|v| v as f32);
            let r = Mat3AF32::from_cols_array(&[
                rows[0], rows[3], rows[6], rows[1], rows[4], rows[7], rows[2], rows[5], rows[8],
            ]);
            let t = Vec3AF32::new(t[0] as f32, t[1] as f32, t[2] as f32);
            assert!(
                poses.iter().any(|pose| pose_distance(pose, &r, &t) < 1e-5),
                "reference pose t = {t:?} missing"
            );
        }
        Ok(())
    }

    #[test]
    fn translations_beyond_f32_are_dropped() -> Result<(), PnPError> {
        // A well-shaped camera-side triangle (depths ~1e30) whose world frame
        // is offset by 1e39: the f64 translation is finite, its f32 cast is not.
        let camera = [[0.2, -0.1, 4.0], [1.1, 0.4, 5.0], [-0.6, 0.9, 6.0]]
            .map(|p: [f64; 3]| Vec3F64::new(p[0], p[1], p[2]) * 1e30);
        let world = camera.map(|p| p + Vec3F64::new(1e39, 0.0, 0.0));
        let mut out = Vec::new();
        p3p_from_bearings(camera.map(|p| p.normalize()), world, &mut out)?;
        assert!(out.iter().all(|pose| vec3_is_finite(pose.translation)));
        assert!(out.is_empty());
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
    fn polish_steps_back_to_the_exact_depths() {
        // Exact depths in metres and in millimetres, each perturbed by 1e-3
        // of itself: the polish must take a step and recover them.
        let points = [[0.3, -0.2, 4.0], [1.1, 0.4, 5.0], [-0.6, 0.9, 6.0]];
        for unit in [1.0, 1e3] {
            let p = points.map(|q: [f64; 3]| Vec3F64::new(q[0], q[1], q[2]) * unit);
            let exact = p.map(|q| q.length());
            let m = p.map(|q| q.normalize());
            let side = |i: usize, j: usize| (p[i] - p[j]).dot(p[i] - p[j]);
            let cosines = Cosines {
                a01: side(0, 1),
                a02: side(0, 2),
                a12: side(1, 2),
                m01: m[0].dot(m[1]),
                m02: m[0].dot(m[2]),
                m12: m[1].dot(m[2]),
            };
            let mut d = [exact[0] * 1.001, exact[1] * 0.999, exact[2] * 1.001];
            let steps = refine_depths(&mut d, &cosines);
            assert!(
                (1..REFINE_ITERATIONS).contains(&steps),
                "unit {unit}: {steps} steps"
            );
            for (got, want) in d.iter().zip(exact) {
                assert!(
                    (got - want).abs() < 1e-9 * want,
                    "unit {unit}: {got} vs {want}"
                );
            }
        }
    }
}
