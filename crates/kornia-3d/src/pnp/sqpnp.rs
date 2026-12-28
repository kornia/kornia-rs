//! SQPnP: least-squares pose from four or more correspondences, flat targets included.
//!
//! Paper: [Terzakis and Lourakis, "A Consistently Fast and Globally Optimal Solution to the
//! Perspective-n-Point Problem", ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1969_ECCV_2020_paper.php).
//!
//! # Method
//!
//! With `mᵢ = (uᵢ, vᵢ, 1)` the viewing ray of world point `Mᵢ`, the solver minimizes the
//! distances between ray and point in the plane of the point,
//! `Σ ‖(R Mᵢ + t) − mᵢ·(R Mᵢ + t)_z‖²`. The best `t` is linear in `r = vec(R)`, which leaves
//! `rᵀ Ω r` over the rotations. The eigenvectors of the 9×9 matrix `Ω` are the stationary points
//! without the rotation constraint. The rotations nearest to them and to their negatives start a
//! sequential quadratic program each, in order of increasing eigenvalue `s`, until the best cost
//! is at most `3 s`, the least any later start could reach without the constraint.
//!
//! Beyond the paper, a flat target gets one more start: the best pose with its tilt mirrored about
//! the line of sight. On small noisy flat targets of 20 points the search missed the lowest minimum
//! in 1 to 2 % of the scenes without it and in none of 3,000 with it. It is not a guarantee: with
//! four or five points it still missed in up to 2 of 3,000 scenes.
//!
//! # When to use it
//!
//! Use it on outlier-free matches of a flat target (a tag, a checkerboard, points on a wall) that
//! is small in the image or noisy. There a pose from three points often picks the wrong tilt.
//! [EPnP](crate::pnp::epnp#flat-targets) hands flat points to this solver. For 20 points on a 2 m
//! square 20 m away (f = 800 px, 1 px noise) the rotation is off by more than 5° in 16 % of the
//! scenes, against 27 % with P3P in RANSAC, at 2 to 3 times the time. `benchmarks.md` in this
//! crate has the table.
//!
//! Use something else when
//! - there may be outliers: every match counts, so one bad match ruins the pose. Call
//!   [`solve_pnp_ransac`](crate::pnp::solve_pnp_ransac);
//! - the points are not flat: [`solve_pnp_ransac`](crate::pnp::solve_pnp_ransac) with
//!   [`PnPMethod::P3P`](crate::pnp::PnPMethod::P3P) is as accurate and faster;
//! - there are three points: they fit up to four poses. Call
//!   [`solve_p3p_multi`](crate::pnp::p3p::solve_p3p_multi).
//!
//! # Limits
//!
//! The tilt of a flat target seen from far away can be wrong by many degrees. Mostly the noisy
//! pixels just fix it poorly. There is also a second pose, tilted the other way, that fits almost
//! as well, and with enough noise better. The solver returns the pose with the lowest cost, without
//! a warning.
//!
//! The cost weights each match by its depth, so it is not the reprojection error. Pass the pose to
//! [`refine_pose_lm`](crate::pnp::refine_pose_lm) to minimize that.

use super::ops::{centroid_and_covariance, compute_rmse_f64};
use super::{PnPError, PnPIntrinsics, PnPResult, PnPSolver};
use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec3AF32, Vec3F64};
use kornia_imgproc::calibration::{distortion::PolynomialDistortion, CameraIntrinsic};
use nalgebra::{Matrix3, SMatrix, SVector, Vector2, Vector3};

/// Fewest matches with a single pose in general.
const MIN_POINTS: usize = 4;
/// Points closer than this many rounding steps of their largest coordinate are not told apart.
const ROUNDING_STEPS: f64 = 4.0;
/// Rounding error of the eigenvalues of a covariance, in `f64` steps of the largest.
const EIGENVALUE_ROUNDING_STEPS: f64 = 16.0;
/// Cap on the steps of one search. The paper's experiments use 15.
const MAX_STEPS: usize = 50;
/// A search has converged once a step changes the rotation matrix by less than this.
const STEP_TOL: f64 = 1e-8;
/// Also try the mirrored tilt when the RMS distance of the points from their best plane is below
/// this fraction of their RMS radius.
const MIRROR_MAX_THICKNESS: f64 = 0.1;
/// Largest standard deviation (radians) of the rotation, estimated from the residuals, at which
/// the points still determine it.
const MAX_ROTATION_STD: f64 = 0.5;

type Vector9 = SVector<f64, 9>;

/// Marker type for the SQPnP solver, see [`solve_sqpnp`]. It has no parameters.
pub struct SQPnP;

impl PnPSolver for SQPnP {
    type Param = ();

    fn solve(
        points_world: &[Vec3AF32],
        points_image: &[Vec2F32],
        k: &Mat3AF32,
        distortion: Option<&PolynomialDistortion>,
        _params: &Self::Param,
    ) -> Result<PnPResult, PnPError> {
        solve_sqpnp(points_world, points_image, k, distortion)
    }
}

/// Solve for the camera pose that fits all matches best (see the [module docs](self) for when).
///
/// The type of `k` selects the precision: [`Mat3AF32`] with `f32` points or [`Mat3F64`] with `f64`
/// points. Use `f64` far from the origin: 1 km away, `f32` coordinates are 0.06 mm apart.
///
/// # Arguments
///
/// * `points_world` - At least four points in the world frame, in any unit.
/// * `points_image` - Their pixel coordinates, without outliers.
/// * `k` - Pinhole intrinsics (`fx`, `fy`, `cx`, `cy` are read; skew is ignored).
/// * `distortion` - Lens distortion of `points_image`, or `None` when they are undistorted.
///
/// # Returns
///
/// The world-to-camera pose, with every point in front of the camera. `reproj_rmse` is in pixels
/// of the input image; a value far above the expected noise means that the matches do not fit any
/// pose. A low value does not prove the tilt of a distant flat target, see [Limits](self#limits).
/// `converged` is `Some(false)` when the search for this pose reached its step limit.
///
/// # Errors
///
/// * [`PnPError::MismatchedArrayLengths`] - The slices differ in length.
/// * [`PnPError::InsufficientCorrespondences`] - There are fewer than four matches.
/// * [`PnPError::InvalidInput`] - A value is not finite, a focal length is zero, or a pixel cannot
///   be undistorted. Also when the matches do not determine the pose: up to rounding there
///   are fewer than four different world points, they lie on a line, or all pixels coincide; or
///   the residuals are too large to fix the rotation, as for noisy points close to a line; or
///   the points or the pose overflow.
/// * [`PnPError::CheiralityCheckFailed`] - No pose found has all points in front of the camera.
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::sqpnp::solve_sqpnp;
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
///
/// let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
/// // The corners of a 20 cm tag, 2 m straight ahead.
/// let world = [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)]
///     .map(|(x, y)| Vec3AF32::new(x, y, 0.0));
/// let image = world.map(|p| Vec2F32::new(400.0 * p.x + 640.0, 400.0 * p.y + 480.0));
/// let pose = solve_sqpnp(&world, &image, &k, None)?;
/// assert!((pose.translation - Vec3AF32::new(0.0, 0.0, 2.0)).length() < 1e-4);
/// assert!(pose.rvec.length() < 1e-3);
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn solve_sqpnp<K: PnPIntrinsics>(
    points_world: &[K::Vec3],
    points_image: &[K::Vec2],
    k: &K,
    distortion: Option<&PolynomialDistortion>,
) -> Result<K::Result, PnPError> {
    let n = points_world.len();
    if n != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: n,
            right_name: "image points",
            right_len: points_image.len(),
        });
    }
    if n < MIN_POINTS {
        return Err(PnPError::InsufficientCorrespondences {
            required: MIN_POINTS,
            actual: n,
        });
    }
    let k: Mat3F64 = (*k).into();
    let camera = CameraIntrinsic {
        fx: k.x_axis().x,
        fy: k.y_axis().y,
        cx: k.z_axis().x,
        cy: k.z_axis().y,
    };
    if !k.is_finite() || camera.fx == 0.0 || camera.fy == 0.0 {
        return Err(invalid(
            "the intrinsics are not finite or have no focal length",
        ));
    }
    let world = points_world.iter().map(|&p| p.into());
    let image = points_image.iter().map(|&p| p.into());
    let pixels = image.clone().flat_map(|p| p.to_array());
    let coordinates = world.clone().flat_map(|p| p.to_array());
    if !coordinates.chain(pixels.clone()).all(f64::is_finite) {
        return Err(invalid("the correspondences are not finite"));
    }

    let WorldFrame {
        centroid,
        scale,
        normal,
    } = world_frame::<K>(points_world)?;
    let points = world.clone().zip(points_image).map(|(p, &uv)| {
        let uv = match distortion {
            Some(d) => K::undistort(uv, &camera, d)
                .ok_or_else(|| invalid("a pixel cannot be undistorted"))?,
            None => uv.into(),
        };
        let ray = Vector2::new(
            (uv.x - camera.cx) / camera.fx,
            (uv.y - camera.cy) / camera.fy,
        );
        Ok((((p - centroid) / scale).into(), ray))
    });
    let points = points.collect::<Result<Vec<_>, PnPError>>()?;
    let pixel_floor = rounding_floor(pixels, K::EPSILON);
    let ray_floor = pixel_floor / camera.fx.abs().min(camera.fy.abs());
    let objective = Objective::new(&points, ray_floor)?;
    let best = objective.minimize(&points, normal)?;

    let center = Vec3F64::from(objective.translation * vec(&best.rotation)) * scale;
    let (rotation, translation) = K::round_pose(best.rotation.into(), center, centroid);
    let points = world.map(|p| rotation * p + translation);
    let rmse = compute_rmse_f64(points.zip(image), &camera, distortion)?;
    let pose = K::finish_sqpnp(rotation, translation, rmse, best.steps, best.converged);
    pose.ok_or_else(|| invalid(K::OVERFLOW))
}

fn invalid(reason: &str) -> PnPError {
    PnPError::InvalidInput(format!("SQPnP: {reason}"))
}

/// Distance below which points with these coordinates may be the same point.
fn rounding_floor(coordinates: impl Iterator<Item = f64>, epsilon: f64) -> f64 {
    let largest = coordinates.fold(0.0, |largest: f64, c| largest.max(c.abs()));
    ROUNDING_STEPS * epsilon * largest
}

/// Position, size and shape of the world points.
struct WorldFrame {
    centroid: Vec3F64,
    /// RMS distance from the centroid.
    scale: f64,
    /// Normal of the best plane, when the points are flat.
    normal: Option<Vector3<f64>>,
}

/// Measure the world points, or return an error when they cannot fix a rotation.
fn world_frame<K: PnPIntrinsics>(points: &[K::Vec3]) -> Result<WorldFrame, PnPError> {
    let coordinates = points.iter().flat_map(|&p| p.into().to_array());
    let floor = rounding_floor(coordinates, K::EPSILON);
    let mut distinct = Vec::with_capacity(MIN_POINTS);
    for p in points.iter().map(|&p| p.into()) {
        if distinct.iter().all(|&q| (p - q).length() > floor) {
            distinct.push(p);
            if distinct.len() == MIN_POINTS {
                break;
            }
        }
    }
    if distinct.len() < MIN_POINTS {
        return Err(invalid("fewer than four different world points"));
    }

    let (centroid, covariance) = centroid_and_covariance::<K>(points);
    if !covariance.trace().is_finite() {
        return Err(invalid("the world points overflow their covariance"));
    }
    let eigen = covariance.symmetric_eigen();
    let (thinnest, thickness) = eigen.eigenvalues.argmin();
    // The middle eigenvalue is about the squared RMS distance from the best line.
    let middle = eigen.eigenvalues.sum() - eigen.eigenvalues.max() - thickness;
    let rounding = EIGENVALUE_ROUNDING_STEPS * f64::EPSILON * eigen.eigenvalues.max();
    let is_wide = middle > rounding.max(floor * floor);
    if !is_wide {
        return Err(invalid("the world points lie on a line"));
    }
    let variance = covariance.trace();
    let is_flat = thickness < MIRROR_MAX_THICKNESS.powi(2) * variance;
    Ok(WorldFrame {
        centroid,
        scale: variance.sqrt(),
        normal: is_flat.then(|| eigen.eigenvectors.column(thinnest).into_owned()),
    })
}

/// The entries of `m`, column by column.
fn vec(m: &Matrix3<f64>) -> Vector9 {
    Vector9::from_column_slice(m.as_slice())
}

/// The 9×3 matrix `G` with `G·y = vec(a·[y]ₓ)`: the directions of the rotations around `a`.
fn tangent(a: &Matrix3<f64>) -> SMatrix<f64, 9, 3> {
    let axes = [Vector3::x(), Vector3::y(), Vector3::z()];
    SMatrix::from_columns(&axes.map(|axis| vec(&(a * axis.cross_matrix()))))
}

/// A local minimum of the cost over the rotations.
struct Minimum {
    rotation: Matrix3<f64>,
    cost: f64,
    steps: usize,
    converged: bool,
}

/// The mean squared distance `vec(R)ᵀ Ω vec(R)` and the translation that goes with `R`.
struct Objective {
    omega: SMatrix<f64, 9, 9>,
    translation: SMatrix<f64, 3, 9>,
}

impl Objective {
    /// Build the cost of centred world points and their rays `(u, v)`.
    ///
    /// Each match gives two residuals `x·r + t_x − u·t_z` and `y·r + t_y − v·t_z`. Rays relative
    /// to their mean make the normal equations of `t` diagonal.
    fn new(points: &[(Vector3<f64>, Vector2<f64>)], ray_floor: f64) -> Result<Self, PnPError> {
        let n = points.len() as f64;
        let ray_mean = points.iter().map(|(_, ray)| ray).sum::<Vector2<f64>>() / n;
        let spread = points
            .iter()
            .map(|(_, ray)| (ray - ray_mean).norm_squared());
        let spread = spread.sum::<f64>() / n;
        // Summing equal rays can move their mean by up to `n` rounding steps.
        let mean_rounding = n * f64::EPSILON * ray_mean.norm();
        if spread <= ray_floor.max(mean_rounding).powi(2) {
            return Err(invalid("the image points coincide"));
        }
        let rows = points.iter().map(|(p, ray)| {
            let x: Vector9 = p.kronecker(&Vector3::new(1.0, 0.0, -ray.x));
            let y: Vector9 = p.kronecker(&Vector3::new(0.0, 1.0, -ray.y));
            (x, y, ray - ray_mean)
        });
        let (mut x_mean, mut y_mean, mut depth) =
            (Vector9::zeros(), Vector9::zeros(), Vector9::zeros());
        for (x, y, ray) in rows.clone() {
            x_mean += x / n;
            y_mean += y / n;
            depth += (x * ray.x + y * ray.y) / (n * spread);
        }
        let mut omega = SMatrix::zeros();
        for (x, y, ray) in rows {
            let x = x - x_mean - depth * ray.x;
            let y = y - y_mean - depth * ray.y;
            omega += (x * x.transpose() + y * y.transpose()) / n;
        }
        if !omega.iter().all(|v: &f64| v.is_finite()) {
            return Err(invalid("the correspondences overflow the cost"));
        }
        let translation = SMatrix::from_rows(&[
            (depth * ray_mean.x - x_mean).transpose(),
            (depth * ray_mean.y - y_mean).transpose(),
            depth.transpose(),
        ]);
        Ok(Self { omega, translation })
    }

    /// The lowest minimum found that has all `points` in front of the camera. `normal` is the
    /// normal of a flat set.
    fn minimize(
        &self,
        points: &[(Vector3<f64>, Vector2<f64>)],
        normal: Option<Vector3<f64>>,
    ) -> Result<Minimum, PnPError> {
        let eigen = self.omega.symmetric_eigen();
        let mut order: [usize; 9] = core::array::from_fn(|i| i);
        order.sort_unstable_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let mut best = None;
        for i in order {
            let bound = 3.0 * eigen.eigenvalues[i];
            if best.as_ref().is_some_and(|b: &Minimum| b.cost <= bound) {
                break;
            }
            let start = Matrix3::from_column_slice(eigen.eigenvectors.column(i).as_slice());
            best = self.lower(best, &start, points);
            best = self.lower(best, &-start, points);
        }
        if let (Some(b), Some(normal)) = (&best, normal) {
            // Mirror the camera-frame points about the plane through their centre that faces the
            // camera; mirroring the world about its own plane keeps this a rotation.
            let sight = (self.translation * vec(&b.rotation)).normalize();
            let mirror = |n: Vector3<f64>| Matrix3::identity() - n * n.transpose() * 2.0;
            let start = mirror(sight) * b.rotation * mirror(normal);
            best = self.lower(best, &start, points);
        }
        let best = best.ok_or(PnPError::CheiralityCheckFailed)?;

        // Covariance of the rotation: residual variance over the curvature of the cost.
        let g = tangent(&best.rotation);
        let curvature = (g.transpose() * self.omega * g)
            .symmetric_eigenvalues()
            .min();
        let degrees_of_freedom = (2 * points.len() - 6) as f64;
        if best.cost > MAX_ROTATION_STD.powi(2) * degrees_of_freedom * curvature {
            return Err(invalid("the residuals leave the rotation undetermined"));
        }
        Ok(best)
    }

    /// `best`, or the minimum reached from `start` if it costs less and is in front of the camera.
    fn lower(
        &self,
        best: Option<Minimum>,
        start: &Matrix3<f64>,
        points: &[(Vector3<f64>, Vector2<f64>)],
    ) -> Option<Minimum> {
        let found = self.descend(start).filter(|found| {
            // The cost does not see the sign of the depths.
            let t_z = (self.translation * vec(&found.rotation)).z;
            let mut depths = points.iter().map(|(p, _)| (found.rotation * p).z + t_z);
            best.as_ref().is_none_or(|b| found.cost < b.cost) && depths.all(|z| z > 0.0)
        });
        found.or(best)
    }

    /// Descend from the rotation nearest to `start` by sequential quadratic programming.
    ///
    /// Each step minimizes the cost subject to `RᵀR = I` linearized at the current `R`. With
    /// `A = R⁻ᵀ` those matrices are `(R + A)/2 + A·[y]ₓ`, which leaves a 3×3 system for `y`. The
    /// paper leaves the curvature of the constraint out of that system. Here it is included while
    /// the system stays positive definite: it converges faster, and also where two minima merge.
    /// `None` when that system is singular.
    fn descend(&self, start: &Matrix3<f64>) -> Option<Minimum> {
        let nearest = |m: Matrix3<f64>| Mat3F64::from(m).nearest_rotation().map(Matrix3::from);
        let mut r = nearest(*start)?;
        let (mut steps, mut converged) = (0, false);
        while steps < MAX_STEPS && !converged {
            let a = r.try_inverse()?.transpose();
            let feasible = (r + a) * 0.5;
            let g = tangent(&a);
            let omega_g = self.omega * g;
            let gauss_newton = g.tr_mul(&omega_g);
            // `½·yᵀ(M − tr(M)·I)y` is the bending of the rotations under the cost gradient.
            let gradient = Matrix3::from_column_slice((self.omega * vec(&r)).as_slice());
            let m = (r.tr_mul(&gradient)).symmetric_part();
            let newton = gauss_newton + m - Matrix3::identity() * m.trace();
            let system = newton.cholesky().or_else(|| gauss_newton.cholesky())?;
            let y = system.solve(&-omega_g.tr_mul(&vec(&feasible)));
            let next = feasible + a * y.cross_matrix();
            converged = (next - r).norm() < STEP_TOL;
            r = next;
            steps += 1;
        }
        let rotation = nearest(r)?;
        let cost = vec(&rotation).dot(&(self.omega * vec(&rotation)));
        Some(Minimum {
            rotation,
            cost,
            steps,
            converged,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Vec2F64, SO3F64};
    use kornia_imgproc::calibration::distortion::distort_point_polynomial;
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    use std::error::Error;

    const FLAT: [[f32; 3]; 8] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.3, -0.6, 0.0],
        [-0.4, 0.2, 0.0],
        [0.7, 0.4, 0.0],
        [0.0, 0.9, 0.0],
    ];
    const SOLID: [[f32; 3]; 6] = [
        [-1.0, -1.0, 0.5],
        [1.0, -1.0, -0.5],
        [1.0, 1.0, 0.25],
        [-1.0, 1.0, -0.75],
        [0.3, -0.6, 0.9],
        [-0.4, 0.2, -0.1],
    ];

    fn camera() -> Mat3AF32 {
        Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 820.0, 0.0, 640.0, 480.0, 1.0])
    }

    fn project(r: &Mat3F64, t: Vec3F64, world: &[Vec3F64]) -> Vec<Vec2F32> {
        let pixel = |&p: &Vec3F64| {
            let q = *r * p + t;
            Vec2F32::new(
                (800.0 * q.x / q.z + 640.0) as f32,
                (820.0 * q.y / q.z + 480.0) as f32,
            )
        };
        world.iter().map(pixel).collect()
    }

    fn degrees_between(a: &Mat3F64, b: &Mat3F64) -> f64 {
        let d = *a * b.transpose();
        let sine = SO3F64::vee(d - d.transpose()).length() / 2.0;
        sine.atan2((d.x_axis().x + d.y_axis().y + d.z_axis().z - 1.0) / 2.0)
            .to_degrees()
    }

    /// Poses of the same cost from an independent implementation, on data with pixel noise.
    #[test]
    fn matches_reference_poses() -> Result<(), Box<dyn Error>> {
        type Case<'a> = (&'a [[f32; 3]], &'a [[f32; 2]], [f64; 3], [f64; 3]);
        let cases: [Case; 3] = [
            (
                &FLAT,
                &[
                    [647.0, 387.1],
                    [756.3, 414.0],
                    [696.9, 518.5],
                    [587.9, 504.7],
                    [706.2, 432.6],
                    [645.8, 466.4],
                    [698.6, 486.0],
                    [647.5, 506.6],
                ],
                [0.603951603, -0.509733045, 0.311730076],
                [0.494355919, -0.300927055, 11.906336208],
            ),
            (
                &SOLID,
                &[
                    [819.8, 338.6],
                    [821.7, 597.8],
                    [569.0, 570.7],
                    [566.9, 559.4],
                    [732.8, 422.4],
                    [673.3, 494.4],
                ],
                [0.59180861, -0.899803985, 1.300398026],
                [0.404563458, 0.200905952, 5.988642782],
            ),
            (
                &FLAT[..4],
                &[
                    [514.7, 446.4],
                    [649.0, 442.3],
                    [573.0, 642.1],
                    [438.2, 614.2],
                ],
                [-0.499635025, 0.700165945, 0.197569285],
                [-1.000551849, 0.502333138, 8.001128428],
            ),
        ];
        for (world, image, rvec, translation) in cases {
            let world: Vec<_> = world.iter().map(|&p| Vec3AF32::from(p)).collect();
            let image: Vec<_> = image.iter().map(|&p| Vec2F32::from(p)).collect();
            let pose = solve_sqpnp(&world, &image, &camera(), None)?;
            let expected = SO3F64::exp(Vec3F64::from(rvec)).matrix();
            let error = degrees_between(&pose.rotation.into(), &expected);
            assert!(error < 2e-5, "rotation {error} deg");
            let error = (Vec3F64::from(pose.translation) - Vec3F64::from(translation)).length();
            assert!(error < 2e-6, "translation {error}");
            assert_eq!(pose.converged, Some(true));
        }
        Ok(())
    }

    /// Exact data in mm, m and km, near the origin and far from it.
    #[test]
    fn recovers_exact_poses_at_any_scale() -> Result<(), Box<dyn Error>> {
        let mut rng = StdRng::seed_from_u64(0);
        for (scale, offset) in [
            (1.0, 0.0),
            (1e3, 0.0),
            (1e-3, 0.0),
            (1e-20, 0.0),
            (1e20, 0.0),
            (1.0, 1e3),
        ] {
            for points in [&FLAT[..4], &FLAT, &SOLID[..4], &SOLID] {
                for _ in 0..50 {
                    let mut draw =
                        |limit: f64| Vec3F64::from([0; 3].map(|_| rng.random_range(-limit..limit)));
                    let r = SO3F64::exp(draw(1.0)).matrix();
                    let origin = Vec3F64::new(offset, -offset, 0.5 * offset);
                    let world: Vec<_> = points
                        .iter()
                        .map(|&p| Vec3F64::from(Vec3AF32::from(p)) * scale + origin)
                        .collect();
                    let world_f32: Vec<_> = world.iter().map(|p| p.as_vec3af32()).collect();
                    // Solve for the points that survive the rounding.
                    let world: Vec<_> = world_f32.iter().map(|&p| Vec3F64::from(p)).collect();
                    let center = (draw(1.0) + Vec3F64::new(0.0, 0.0, 6.0)) * scale;
                    let t = center - r * origin;
                    let image = project(&r, t, &world);
                    let pose = solve_sqpnp(&world_f32, &image, &camera(), None)?;
                    let error = degrees_between(&pose.rotation.into(), &r);
                    assert!(error < 0.05, "{error} deg, scale {scale}, offset {offset}");
                    let moved = Mat3F64::from(pose.rotation) * origin
                        + Vec3F64::from(pose.translation)
                        - center;
                    // Rounding `t` to `f32` moves the points by up to half a step of its length.
                    let limit = 5e-6 * scale + 0.5 * f64::from(f32::EPSILON) * t.length();
                    assert!(moved.length() < limit, "{moved:?}, limit {limit}");
                    assert!(pose.reproj_rmse.is_some_and(|e| e < 0.05));
                }
            }
        }
        Ok(())
    }

    /// Descents from random rotations find nothing lower on small noisy flat targets, whose two
    /// tilts cost almost the same, nor on four points, where `Ω` has a null space. Four flat points
    /// have both problems, and the search may miss there in a few scenes.
    #[test]
    fn search_reaches_the_lowest_minimum() -> Result<(), Box<dyn Error>> {
        let mut rng = StdRng::seed_from_u64(2);
        for (n, thickness, distance, allowed) in
            [(20, 0.0, 15.0, 0), (4, 1.0, 8.0, 0), (4, 0.0, 8.0, 2)]
        {
            let mut missed = 0;
            for _ in 0..200 {
                let mut draw =
                    |limit: f64| Vector3::from_fn(|_, _| rng.random_range(-limit..limit));
                let r = Matrix3::from(SO3F64::exp(draw(0.8).into()).matrix());
                let mut points: Vec<_> = (0..n)
                    .map(|_| {
                        let p = draw(1.0).component_mul(&Vector3::new(1.0, 1.0, thickness));
                        let q = r * p + Vector3::new(1.0, -2.0, distance);
                        (p, (q / q.z + draw(2e-3)).xy())
                    })
                    .collect();
                let mean = points.iter().map(|(p, _)| p).sum::<Vector3<f64>>() / n as f64;
                points.iter_mut().for_each(|(p, _)| *p -= mean);
                let objective = Objective::new(&points, 0.0)?;
                let normal = (thickness == 0.0).then(Vector3::z);
                let Ok(best) = objective.minimize(&points, normal) else {
                    continue;
                };
                let mut lower = false;
                for _ in 0..30 {
                    let start = SO3F64::exp(draw(2.0).into()).matrix();
                    let other = objective.lower(None, &start.into(), &points);
                    lower |= other.is_some_and(|other| other.cost < best.cost * (1.0 - 1e-6));
                }
                missed += usize::from(lower);
            }
            assert!(
                missed <= allowed,
                "{n} points, thickness {thickness}: {missed} missed"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_input_without_a_pose() {
        let world: Vec<_> = SOLID.iter().map(|&p| Vec3AF32::from(p)).collect();
        let r = SO3F64::exp(Vec3F64::new(0.2, 0.1, 0.0)).matrix();
        let t = Vec3F64::new(0.0, 0.0, 6.0);
        let image = project(&r, t, &world.iter().map(|&p| p.into()).collect::<Vec<_>>());
        let solve = |world: &[Vec3AF32], image: &[Vec2F32]| {
            solve_sqpnp(world, image, &camera(), None).map(|pose| pose.rvec)
        };
        assert!(solve(&world, &image).is_ok());
        assert!(matches!(
            solve(&world, &image[1..]),
            Err(PnPError::MismatchedArrayLengths { .. })
        ));
        for n in 0..4 {
            assert!(matches!(
                solve(&world[..n], &image[..n]),
                Err(PnPError::InsufficientCorrespondences { required: 4, actual }) if actual == n
            ));
        }

        let is_invalid = |world: &[Vec3AF32], image: &[Vec2F32], reason: &str| {
            let result = solve(world, image);
            let found = matches!(&result, Err(PnPError::InvalidInput(m)) if m.contains(reason));
            assert!(found, "expected {reason:?}, got {result:?}");
        };
        let mut bad = world.clone();
        bad[2].y = f32::NAN;
        is_invalid(&bad, &image, "not finite");
        let mut bad = image.clone();
        bad[3].x = f32::INFINITY;
        is_invalid(&world, &bad, "not finite");
        is_invalid(&world, &[image[0]; 6], "coincide");
        // 0.1 is not exact in binary, so the centroid is not exactly the point.
        is_invalid(&[Vec3AF32::new(0.1, 0.1, 0.1); 6], &image, "four different");
        let step_apart = [0.1, 0.1f32.next_up(), 0.1f32.next_down()].map(|x| [x, 0.1, 0.1].into());
        is_invalid(&[step_apart, step_apart].concat(), &image, "four different");
        let three = [0, 1, 2, 0, 1, 2].map(|i| world[i]);
        is_invalid(&three, &image, "four different");
        for origin in [Vec3AF32::ZERO, Vec3AF32::new(1e4, -3e3, 700.0)] {
            let step = Vec3AF32::new(0.1, 0.2, 0.7);
            let line: Vec<_> = (0..6).map(|i| origin + step * i as f32).collect();
            is_invalid(&line, &image, "on a line");
        }
        let mut huge = world.clone();
        huge[0] = Vec3AF32::new(3e38, 3e38, 3e38);
        is_invalid(&huge, &image, "");
        // The same pixels at 1e38 times the size: the points fit in `f32`, their depth does not.
        let huge: Vec<_> = world.iter().map(|&p| p * 1e38).collect();
        is_invalid(&huge, &image, "does not fit in f32");
        let mut huge = image.clone();
        huge[2].y = 1e30;
        assert!(!solve_sqpnp(&world, &huge, &camera(), None)
            .is_ok_and(|pose| pose.reproj_rmse.is_none_or(|e| e < 1e6)));
        for (i, value) in [(0, f32::NAN), (0, 0.0), (4, 0.0), (8, f32::INFINITY)] {
            let mut k = camera().to_cols_array();
            k[i] = value;
            let result = solve_sqpnp(&world, &image, &Mat3AF32::from_cols_array(&k), None);
            assert!(
                matches!(result, Err(PnPError::InvalidInput(_))),
                "{i} {value}"
            );
        }
    }

    /// A 2 m rod 1 mm thick: one pixel of noise hides its roll.
    #[test]
    fn rejects_a_thin_set_only_when_noise_hides_its_rotation() -> Result<(), Box<dyn Error>> {
        let world: Vec<_> = SOLID
            .iter()
            .map(|&[x, y, z]| Vec3AF32::new(x + 0.1 * y, 1e-3 * y, 1e-3 * z))
            .collect();
        let world_f64: Vec<_> = world.iter().map(|&p| p.into()).collect();
        let r = SO3F64::exp(Vec3F64::new(0.4, 0.3, 0.2)).matrix();
        let mut image = project(&r, Vec3F64::new(0.0, 0.0, 5.0), &world_f64);
        let pose = solve_sqpnp(&world, &image, &camera(), None)?;
        assert!(degrees_between(&pose.rotation.into(), &r) < 1.0);
        for (i, uv) in image.iter_mut().enumerate() {
            uv.y += if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let noisy = solve_sqpnp(&world, &image, &camera(), None);
        assert!(matches!(noisy, Err(PnPError::InvalidInput(_))), "{noisy:?}");
        Ok(())
    }

    /// Pixels of points behind the camera fit no pose in front of it, unless the points are flat.
    #[test]
    fn points_behind_the_camera_never_fit() {
        let world: Vec<_> = SOLID
            .iter()
            .map(|&p| Vec3F64::from(Vec3AF32::from(p)))
            .collect();
        let world_f32: Vec<_> = world.iter().map(|p| p.as_vec3af32()).collect();
        for (rvec, z) in [
            ([0.3, -0.5, 0.2], -4.0),
            ([1.0, 0.2, -2.0], -7.0),
            ([0.1; 3], 0.0),
        ] {
            let r = SO3F64::exp(Vec3F64::from(rvec)).matrix();
            let image = project(&r, Vec3F64::new(0.1, 0.2, z), &world);
            if let Ok(pose) = solve_sqpnp(&world_f32, &image, &camera(), None) {
                assert!(pose.reproj_rmse.is_some_and(|e| e > 5.0), "{pose:?}");
                let depths = world_f32
                    .iter()
                    .map(|&p| (pose.rotation * p + pose.translation).z);
                assert!(depths.into_iter().all(|z| z > 0.0));
            }
        }
    }

    #[test]
    fn undoes_distortion() -> Result<(), Box<dyn Error>> {
        let distortion = PolynomialDistortion {
            k1: -0.25,
            k2: 0.08,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 1e-3,
            p2: -5e-4,
        };
        let camera_f64 = CameraIntrinsic {
            fx: 800.0,
            fy: 820.0,
            cx: 640.0,
            cy: 480.0,
        };
        let world: Vec<_> = FLAT.iter().map(|&p| Vec3AF32::from(p)).collect();
        let r = SO3F64::exp(Vec3F64::new(0.5, -0.4, 0.2)).matrix();
        let t = Vec3F64::new(0.3, 0.2, 3.0);
        let mut image = project(&r, t, &world.iter().map(|&p| p.into()).collect::<Vec<_>>());
        for uv in &mut image {
            let (u, v) = (f64::from(uv.x), f64::from(uv.y));
            let (u, v) = distort_point_polynomial(u, v, &camera_f64, &distortion);
            *uv = Vec2F32::new(u as f32, v as f32);
        }
        let pose = SQPnP::solve(&world, &image, &camera(), Some(&distortion), &())?;
        assert!(degrees_between(&pose.rotation.into(), &r) < 0.05);
        assert!(pose.reproj_rmse.is_some_and(|e| e < 0.05));
        let ignored = SQPnP::solve(&world, &image, &camera(), None, &())?;
        assert!(ignored.reproj_rmse.is_some_and(|e| e > 1.0));
        image[0] = Vec2F32::new(1e6, 1e6);
        let far = SQPnP::solve(&world, &image, &camera(), Some(&distortion), &());
        assert!(matches!(far, Err(PnPError::InvalidInput(_))), "{far:?}");
        Ok(())
    }

    /// 1 km from the origin one `f32` step is 6.1e-5 m, almost a third of the smallest target.
    #[test]
    fn f64_recovers_exact_poses_with_and_without_distortion() -> Result<(), Box<dyn Error>> {
        let lens = PolynomialDistortion {
            k1: -0.25,
            p1: 1e-3,
            ..Default::default()
        };
        // No `f32` holds these values.
        let [fx, fy, cx, cy] = [800.123456789, 820.987654321, 640.1234567, 480.9876543];
        let k = Mat3F64::from_cols_array(&[fx, 0.0, 0.0, 0.0, fy, 0.0, cx, cy, 1.0]);
        let intrinsic = CameraIntrinsic { fx, fy, cx, cy };
        let r = SO3F64::exp(Vec3F64::new(0.5, -0.4, 0.2)).matrix();
        let target = FLAT.map(|p| Vec3F64::from(Vec3AF32::from(p)));
        // The second corner is seen at x = 1.06, y = 0: at 99 % of the largest distorted radius.
        let center = Vec3F64::new(6.36, 0.0, 6.0) - r * target[1];
        for (scale, offset) in [(1., 0.), (1., 1e3), (1e-4, 1e3), (1., 1e6), (5e153, 0.)] {
            // The rounding of the coordinates, relative to the size of the target.
            let rounding = f64::EPSILON * (1e2 + offset / scale);
            let origin = Vec3F64::new(offset, -offset, 0.5 * offset);
            let t = center * scale - r * origin;
            let world = target.map(|p| p * scale + origin);
            for distortion in [None, Some(&lens)] {
                let image = world.map(|p| {
                    let q = r * p + t;
                    let (u, v) = (fx * q.x / q.z + cx, fy * q.y / q.z + cy);
                    let distort = |d| distort_point_polynomial(u, v, &intrinsic, d);
                    <[f64; 2]>::from(distortion.map_or((u, v), distort)).into()
                });
                let pose = solve_sqpnp(&world, &image, &k, distortion)?;
                let moved = ((pose.rotation - r) * origin + pose.translation - t).length();
                let rmse = pose.reproj_rmse.ok_or("no error")?;
                let context = format!("scale {scale}, offset {offset}: {moved:e}, {rmse:e} px");
                assert!(moved < 1e2 * rounding * scale, "{context}");
                assert!(rmse < 1e4 * rounding, "{context}");
                assert!(degrees_between(&pose.rotation, &r) < 1e4 * rounding);
                assert_eq!(pose.rvec, SO3F64::from_matrix(&pose.rotation).log());
                assert_eq!(pose.converged, Some(true), "{context}");
            }
        }
        // Past the fold the iteration converges to a ray on the other side.
        for u in [1722.0, 2790.0] {
            let far = solve_sqpnp(&target, &[Vec2F64::new(u, 480.0); 8], &k, Some(&lens));
            assert!(matches!(far, Err(PnPError::InvalidInput(m)) if m.contains("undistorted")));
        }
        Ok(())
    }

    #[test]
    fn f64_rejects_input_without_a_pose() {
        let world = SOLID.map(|p| Vec3F64::from(Vec3AF32::from(p)));
        let image = world.map(|p| Vec2F64::new(p.x, p.y));
        let k = |f: f64| Mat3F64::from_cols_array(&[f, 0., 0., 0., f, 0., 640., 480., 1.]);
        let is_invalid = |world: &[Vec3F64], image: &[Vec2F64], f: f64, reason: &str| {
            let result = solve_sqpnp(world, image, &k(f), None);
            let found = matches!(&result, Err(PnPError::InvalidInput(m)) if m.contains(reason));
            assert!(found, "expected {reason:?}, got {result:?}");
        };
        is_invalid(&world, &image, 0.0, "no focal length");
        is_invalid(&world, &image, f64::NAN, "intrinsics are not finite");
        is_invalid(&world.map(|p| p * f64::NAN), &image, 800.0, "not finite");
        is_invalid(&world, &image.map(|p| p / 0.0), 800.0, "not finite");
        is_invalid(&world.map(|p| p * 1e200), &image, 800.0, "overflow");
        // The depth is the size of the target times the focal length.
        is_invalid(&world.map(|p| p * 5e153), &image, 1e156, "not fit in f64");
        for origin in [Vec3F64::ZERO, Vec3F64::new(1e6, -3e5, 700.0)] {
            is_invalid(&[origin; 6], &image, 800.0, "four different");
            let line = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
            let line = line.map(|i| origin + Vec3F64::new(0.1, 0.2, 0.7) * i);
            is_invalid(&line, &image, 800.0, "on a line");
        }
        // Summing many equal pixels rounds their mean away from them.
        let equal = [Vec2F64::new(0.1, 0.7); 6000];
        is_invalid(&world.repeat(1000), &equal, 800.0, "coincide");
    }
}
