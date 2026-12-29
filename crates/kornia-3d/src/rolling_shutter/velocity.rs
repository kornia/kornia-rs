//! After de-rotation, a point `X` at `t_ref + tau` projects along `R X + t - v tau`.
//! The world-to-camera pose `(R, t)` and constant centre velocity `v` use the
//! reference camera frame.

use crate::pnp::{
    minimize, pinhole_point_jacobian, pose_jacobian_rows, LMRefineParams, PnPError, PnPResult,
};
use crate::ransac::{CauchyKernel, RobustKernel};
use kornia_algebra::{
    Mat3AF32, Mat3F64, Mat9F64, Vec2F32, Vec3AF32, Vec3F64, Vec9F64, SE3F64, SO3F32, SO3F64,
};

#[cfg(test)]
mod tests;

/// Scale the zero-motion residual per match so that adding matches with a shared
/// map or calibration error does not dilute the quadratic penalty.
const STILL: f64 = 0.04;

/// Cap the residual on the `z = 1` plane so a point crossing the camera plane
/// cannot block a step. Capped and behind-camera points have zero weight.
const LOST: f64 = 1.0;

/// Reject points below this fraction of typical depth to limit their leverage.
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
    /// Camera-to-world pose at time `t` in seconds near `t_ref`, assuming constant
    /// centre velocity in the reference camera frame. Pass the same orientation
    /// function used for [`derotate_normalized`](super::derotate_normalized).
    pub fn pose_at(&self, t: f64, rotation_at: impl Fn(f64) -> SO3F64) -> SE3F64 {
        let rotation = SO3F64::from_matrix(&self.pose.rotation.into());
        let camera_from_world = SE3F64::new(rotation, self.pose.translation.into());
        let turn = rotation_at(self.t_ref).inverse() * rotation_at(t);
        camera_from_world.inverse() * SE3F64::new(turn, self.velocity * (t - self.t_ref))
    }
}

/// Fits pose and linear velocity after [`derotate_normalized`](super::derotate_normalized).
///
/// Translation moves near points more than distant ones. When depth varies little,
/// velocity is weakly constrained. A per-match prior on image motion pulls velocity
/// toward zero and the pose toward the de-rotated estimate. If all capture times
/// equal `t_ref`, velocity is zero.
///
/// Pass all matches. RANSAC can discard correct matches displaced by translation.
/// A Cauchy kernel limits the influence of outliers.
///
/// # Arguments
///
/// * `points_world` - World point of each match.
/// * `derotated` - Its image point on the `z = 1` plane, moved to `t_ref`. Matches that
///   are not finite are left out. So are those that, at the start, are not ahead of the
///   camera or are at 5 % of the typical depth or less.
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
/// * [`PnPError::InsufficientCorrespondences`] if fewer than 3 matches can be used
///   at the start, after the fit, or at the returned `f32` pose.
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

    let rows = points_world.iter().zip(derotated).zip(times);
    let matches = rows.map(|((&world, image), t)| Match {
        world: world.into(),
        image: [image.x.into(), image.y.into()],
        tau: t - t_ref,
    });
    let depth_of = |m: &Match| {
        let z = (start * m.world).z;
        (z > 0.0 && (z + m.image[0] + m.image[1] + m.tau).is_finite()).then_some(z)
    };
    let depths = matches.clone().filter_map(|m| depth_of(&m));
    let n = depths.clone().count();
    let depth = (depths.map(f64::ln).sum::<f64>() / n.max(1) as f64).exp();
    let keep = |m: &Match| depth_of(m).is_some_and(|z| z > NEAREST * depth);
    let (count, longest) = matches
        .clone()
        .filter(keep)
        .fold((0, 0.0), |(n, t), m| (n + 1, f64::max(t, m.tau.abs())));
    enough(count)?;
    // Solve for displacement over the longest offset to keep steps on the pose scale.
    let longest = if longest > 0.0 { longest } else { 1.0 };
    // Replay the borrowed slices on each pass. Skip rechecking depth if all points passed.
    let matches = matches.filter(|m| count == left_len || keep(m));
    let problem = Problem {
        still: count as f64 * (STILL / (noise * depth)).powi(2),
        weight: 1.0 / noise,
        matches: matches.clone().map(|m| Match {
            tau: m.tau / longest,
            ..m
        }),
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
    let translation = pose.t.as_vec3af32();
    let velocity = way / longest;
    // Check again at the pose the caller gets. Far from the map origin, rounding the
    // translation to f32 can erase the depth of every point.
    let (r, t) = (Mat3F64::from(rotation), Vec3F64::from(translation));
    let usable = |m: &Match| m.residual(r * m.world + t, velocity, problem.weight).weight > 0.0;
    enough(matches.filter(usable).count())?;
    Ok(PoseVelocity {
        pose: PnPResult {
            rotation,
            translation,
            rvec: SO3F32::from_matrix(&rotation).log(),
            reproj_rmse: None,
            num_iterations: Some(iterations),
            converged: Some(converged),
        },
        t_ref,
        velocity,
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
    /// Time from `t_ref`, normalized by the longest offset before fitting.
    tau: f64,
}

/// Reference pose and displacement over the longest row offset.
type State = (SE3F64, Vec3F64);

/// Noise-scaled residual with the point at the reference and capture times.
struct Residual {
    error: [f64; 2],
    cost: f64,
    weight: f64,
    at_ref: Vec3F64,
    seen: Vec3F64,
    tau: f64,
}

impl Match {
    /// Residual, times `scale`, of the point at `at_ref` in the reference camera when
    /// the camera moves by `way` per unit of `tau`.
    fn residual(&self, at_ref: Vec3F64, way: Vec3F64, scale: f64) -> Residual {
        let lost = (LOST * scale).powi(2);
        let seen = at_ref - way * self.tau;
        let error = [
            (seen.x / seen.z - self.image[0]) * scale,
            (seen.y / seen.z - self.image[1]) * scale,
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
            tau: self.tau,
        }
    }
}

struct Problem<I> {
    matches: I,
    weight: f64,
    /// Total quadratic weight of the zero-motion prior.
    still: f64,
}

impl<I: Iterator<Item = Match> + Clone> Problem<I> {
    /// Residual of every match at the given pose and velocity, with the prior weight.
    fn residuals<'a>(&'a self, (pose, way): &'a State) -> impl Iterator<Item = Residual> + 'a {
        let matches = self.matches.clone();
        matches.map(move |m| m.residual(*pose * m.world, *way, self.weight))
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
