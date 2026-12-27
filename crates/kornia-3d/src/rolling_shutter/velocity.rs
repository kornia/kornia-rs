//! Pose together with the velocity of the camera during the readout.
//!
//! With the pose `(R, t)` at `t_ref` (world to camera) and the velocity `v` of the
//! camera centre in the camera frame, constant over the readout, the camera at
//! `t_ref + tau` sees the world point `X` along `R X + t - v tau`, up to the
//! rotation that de-rotation took out.

use crate::pnp::{
    minimize, pinhole_point_jacobian, pose_jacobian_rows, LMRefineParams, PnPError, PnPResult,
};
use crate::ransac::{CauchyKernel, RobustKernel};
use kornia_algebra::{
    Mat3AF32, Mat3F64, Mat9F64, Vec2F32, Vec3AF32, Vec3F64, Vec9F64, SE3F64, SO3F32, SO3F64,
};

#[cfg(test)]
mod tests;

/// Multiplier on the zero-motion residual per match. The quadratic penalty uses its square.
///
/// The errors of a map and of a calibration are shared by many matches. With little
/// depth in view they look like a velocity, and the more matches agree on it, the
/// surer it seems. A term per match keeps up with that; one term per frame does not.
const STILL: f64 = 0.04;

/// A match counts nothing while its projection is further than this from its image
/// point, on the `z = 1` plane, or its point is behind the camera. Otherwise one wrong
/// match just ahead of the camera, whose residual has no bound, could block the solver.
const LOST: f64 = 1.0;

/// Matches closer than this fraction of the typical depth are left out: a step of the
/// camera moves them so far in the image that a few wrong ones outweigh all others.
const NEAREST: f64 = 0.05;

/// Pose and velocity of a camera, from [`refine_pose_velocity`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PoseVelocity {
    /// Pose at `t_ref`, world to camera. `reproj_rmse` is `None`.
    pub pose: PnPResult,
    /// Time of the pose.
    pub t_ref: f64,
    /// Velocity of the camera centre, in the camera frame at `t_ref`, map units per second.
    pub velocity: Vec3F64,
}

impl PoseVelocity {
    /// Camera-to-world pose at a time near `t_ref`. The centre moves at the fitted
    /// velocity in the reference camera frame. The callback supplies the relative turn.
    ///
    /// # Arguments
    ///
    /// * `t` - Time in seconds, in the clock of `t_ref`.
    /// * `rotation_at` - The orientation over time that
    ///   [`derotate_normalized`](super::derotate_normalized) took.
    pub fn pose_at(&self, t: f64, rotation_at: impl Fn(f64) -> SO3F64) -> SE3F64 {
        let rotation = SO3F64::from_matrix(&self.pose.rotation.into());
        let camera_from_world = SE3F64::new(rotation, self.pose.translation.into());
        let turn = rotation_at(self.t_ref).inverse() * rotation_at(t);
        camera_from_world.inverse() * SE3F64::new(turn, self.velocity * (t - self.t_ref))
    }
}

/// Refines the pose of a frame whose points were moved to `t_ref` by
/// [`derotate_normalized`](super::derotate_normalized), together with the velocity of
/// the camera during the readout.
///
/// De-rotation leaves in the points what the translation of the camera did between
/// `t_ref` and their rows. Near points move more than far ones. With little variation in
/// depth the matches constrain velocity weakly. A prior per match penalizes image motion
/// from translation, pulling the velocity toward zero and the pose toward the de-rotated
/// estimate. If every match was captured at `t_ref`, the velocity is zero.
///
/// Give it all matches, not only the inliers of the RANSAC that found the start pose:
/// the RANSAC held the camera still, so it also drops correct matches that moved. A
/// Cauchy kernel takes care of the wrong ones.
///
/// # Arguments
///
/// * `points_world` - World point of each match.
/// * `derotated` - Its image point on the `z = 1` plane, moved to `t_ref`. Matches that
///   are not finite, or not ahead of the camera at the start, are left out.
/// * `times` - Its capture time ([`Readout::time_at`](super::Readout::time_at)).
/// * `t_ref` - Time of the pose. The middle of the readout is best.
/// * `rotation`, `translation` - Start pose, world to camera, e.g. from
///   [`solve_pnp_ransac_normalized`](crate::pnp::solve_pnp_ransac_normalized).
/// * `noise` - Standard deviation of a correct match on the `z = 1` plane, e.g.
///   `0.5 / fx` for half a pixel.
///
/// # Errors
///
/// * [`PnPError::MismatchedArrayLengths`] if the slices differ in length.
/// * [`PnPError::InvalidInput`] if the start pose, `t_ref` or `noise` is not finite, or
///   `noise` is not positive.
/// * [`PnPError::InsufficientCorrespondences`] if fewer than 3 matches can be used.
/// * [`PnPError::RefinementFailed`] if the damped system cannot yield a finite step.
///
/// # Example
///
/// ```
/// use kornia_3d::rolling_shutter::{refine_pose_velocity, Readout};
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
///
/// // A camera that slides to the right at 0.5 m/s and passes the origin at `t_ref`.
/// let readout = Readout::new(50e-6).with_stamp_row(240.0);
/// let world = [
///     [-1.0, -0.8, 4.0], [0.9, -0.7, 2.0], [0.1, 0.9, 4.5], [-0.8, 0.6, 3.0],
///     [1.0, 0.2, 2.2], [-0.2, -0.3, 1.5], [0.3, 0.4, 5.0], [0.0, -0.9, 3.5],
/// ].map(|p| Vec3AF32::from_array(p));
/// let times = world.map(|p| readout.time_at(0.0, 240.0 + 500.0 * f64::from(p.y / p.z)));
/// let seen = |(p, &t): (&Vec3AF32, &f64)| Vec2F32::new((p.x - 0.5 * t as f32) / p.z, p.y / p.z);
/// let points: Vec<Vec2F32> = world.iter().zip(&times).map(seen).collect();
///
/// let start = Vec3AF32::new(0.02, -0.01, 0.03);
/// let fit = refine_pose_velocity(
///     &world, &points, &times, 0.0, &Mat3AF32::IDENTITY, &start, 0.5 / 500.0,
/// )?;
/// assert!(fit.pose.translation.length() < 1e-3);
/// assert!((fit.velocity.x - 0.5).abs() < 0.05);
/// // No rotation in this example. Over 10 ms the centre moves about 5 mm.
/// let rotation = |_| kornia_algebra::SO3F64::IDENTITY;
/// let start = fit.pose_at(0.0, rotation);
/// let later = fit.pose_at(0.01, rotation);
/// assert!(((later.t - start.t).x - 0.005).abs() < 0.0005);
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn refine_pose_velocity(
    points_world: &[Vec3AF32],
    derotated: &[Vec2F32],
    times: &[f64],
    t_ref: f64,
    rotation: &Mat3AF32,
    translation: &Vec3AF32,
    noise: f64,
) -> Result<PoseVelocity, PnPError> {
    let left_len = points_world.len();
    for (right_name, right_len) in [("derotated", derotated.len()), ("times", times.len())] {
        if left_len != right_len {
            return Err(PnPError::MismatchedArrayLengths {
                left_name: "world points",
                left_len,
                right_name,
                right_len,
            });
        }
    }
    // A start that is not quite a rotation, e.g. a prediction, goes through its unit quaternion.
    let start = SO3F64::from_matrix(&Mat3F64::from(*rotation)).q.normalize();
    let start = SE3F64::new(SO3F64::from_quaternion(start), (*translation).into());
    let finite = start.to_array().iter().all(|v| v.is_finite()) && t_ref.is_finite();
    if !(finite && noise.is_finite() && noise > 0.0) {
        return Err(PnPError::InvalidInput(
            "the start pose, t_ref or noise is not finite, or noise is not positive".to_string(),
        ));
    }

    let depth_of = |m: &Match| (start * m.world).z;
    let mut matches: Vec<Match> = (points_world.iter().zip(derotated).zip(times))
        .map(|((&world, image), t)| Match {
            world: world.into(),
            image: [image.x.into(), image.y.into()],
            tau: t - t_ref,
        })
        .filter(|m| {
            depth_of(m) > 0.0 && (depth_of(m) + m.image[0] + m.image[1] + m.tau).is_finite()
        })
        .collect();
    // The geometric mean: a few wrong matches change it little, however close or far.
    let log_depth: f64 = matches.iter().map(|m| depth_of(m).ln()).sum();
    let depth = (log_depth / matches.len() as f64).exp();
    matches.retain(|m| depth_of(m) > NEAREST * depth);
    enough(matches.len())?;

    // The unknown is the way the camera makes in the longest `tau`, so that a step of it
    // moves the points about as much as the same step of the pose.
    let longest = matches.iter().fold(0.0, |t, m| f64::max(t, m.tau.abs()));
    let longest = if longest > 0.0 { longest } else { 1.0 };
    matches.iter_mut().for_each(|m| m.tau /= longest);
    let problem = Problem {
        still: matches.len() as f64 * (STILL / (noise * depth)).powi(2),
        weight: 1.0 / noise,
        matches,
    };
    let params = LMRefineParams::new().with_cost_tolerance(1e-5);
    let (state, iterations, converged) = minimize(
        (start, Vec3F64::ZERO),
        |state| Some(problem.cost(state)),
        |state| problem.normal_equations(state),
        |(pose, way), step| {
            let part = |i: usize| Vec3F64::new(step[i], step[i + 1], step[i + 2]);
            (SE3F64::lplus(part(0), part(3), pose), *way + part(6))
        },
        &params,
        true,
    )?;
    enough(problem.residuals(&state).filter(|r| r.weight > 0.0).count())?;

    let (pose, way) = state;
    let rotation = pose.r.matrix().as_mat3af32();
    Ok(PoseVelocity {
        pose: PnPResult {
            rotation,
            translation: pose.t.as_vec3af32(),
            rvec: SO3F32::from_matrix(&rotation).log(),
            reproj_rmse: None,
            num_iterations: Some(iterations),
            converged: Some(converged),
        },
        t_ref,
        velocity: way / longest,
    })
}

/// Fewer than 3 matches do not fix a pose.
fn enough(actual: usize) -> Result<(), PnPError> {
    let required = 3;
    if actual < required {
        return Err(PnPError::InsufficientCorrespondences { required, actual });
    }
    Ok(())
}

struct Match {
    world: Vec3F64,
    image: [f64; 2],
    /// Time from `t_ref`, over the longest one.
    tau: f64,
}

/// Pose at `t_ref` and the way the camera makes in the longest `tau`.
type State = (SE3F64, Vec3F64);

/// Residual of a match in units of the noise, its cost and its weight, and its point in
/// the camera frame at `t_ref` and at its own time.
struct Residual {
    error: [f64; 2],
    cost: f64,
    weight: f64,
    at_ref: Vec3F64,
    seen: Vec3F64,
    tau: f64,
}

struct Problem {
    matches: Vec<Match>,
    /// `1 / noise`.
    weight: f64,
    /// Weight of a camera that stands still, for all matches together ([`STILL`]).
    still: f64,
}

impl Problem {
    fn residuals<'a>(&'a self, (pose, way): &'a State) -> impl Iterator<Item = Residual> + 'a {
        let lost = (LOST * self.weight).powi(2);
        self.matches.iter().map(move |m| {
            let at_ref = *pose * m.world;
            let seen = at_ref - *way * m.tau;
            let error = [
                (seen.x / seen.z - m.image[0]) * self.weight,
                (seen.y / seen.z - m.image[1]) * self.weight,
            ];
            let e = error[0] * error[0] + error[1] * error[1];
            let (e, weight) = if seen.z > 0.0 && e < lost {
                (e, CauchyKernel.weight(e, 1.0))
            } else {
                (lost, 0.0)
            };
            Residual {
                error,
                cost: 0.5 * CauchyKernel.rho(e, 1.0),
                weight,
                at_ref,
                seen,
                tau: m.tau,
            }
        })
    }

    fn cost(&self, state: &State) -> f64 {
        let matches: f64 = self.residuals(state).map(|r| r.cost).sum();
        matches + 0.5 * self.still * state.1.dot(state.1)
    }

    /// Weighted normal equations `(J^T W J, J^T W r)`.
    fn normal_equations(&self, state: &State) -> (Mat9F64, Vec9F64) {
        let (mut h, mut g) = (Mat9F64::zeros(), Vec9F64::zeros());
        for r in self.residuals(state).filter(|r| r.weight > 0.0) {
            let rows = pinhole_point_jacobian(self.weight, self.weight, r.seen);
            // The pose is perturbed in the camera frame: the origin of the map does not matter.
            let pose = pose_jacobian_rows(&Mat3F64::IDENTITY, r.at_ref, rows);
            for k in 0..2 {
                let way = rows[k] * -r.tau;
                let [a, b, c, d, e, f] = pose[k];
                let j = Vec9F64::from([a, b, c, d, e, f, way.x, way.y, way.z]);
                g.axpy(r.weight * r.error[k], &j, 1.0);
                h.syger(r.weight, &j, &j, 1.0);
            }
        }
        h.fill_upper_triangle_with_lower_triangle();
        for (i, way) in (6..9).zip(state.1.to_array()) {
            h[(i, i)] += self.still;
            g[i] += self.still * way;
        }
        (h, g)
    }
}
