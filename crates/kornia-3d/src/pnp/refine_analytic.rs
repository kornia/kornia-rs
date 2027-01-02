//! Pose-only Levenberg-Marquardt that does not allocate.
//!
//! Same objective, closed-form Jacobian, damping, gradient test and step-size test as
//! [`refine_pose_lm`](crate::pnp::refine_pose_lm) on kornia-algebra's LM (Huber, Tukey or L2
//! reprojection cost), but each residual is accumulated straight into a 6x6 normal matrix in
//! `f64`. The generic solver allocates per factor in every iteration and solves in `f32`; a
//! tracker's per-frame hot path needs neither.
//!
//! Departures from [`refine_pose_lm`](crate::pnp::refine_pose_lm): no distortion model (pixels must
//! be undistorted), no work-frame recentring, only the Identity, Tukey and Huber
//! kernels, no allocation on a successful solve, and the cost test. Here any cost
//! change within `cost_tolerance`, also an increase, ends the solve as converged,
//! and `monotone` only selects whether an uphill last step is kept. The generic
//! solver always undoes an uphill step, and stops there only if the linearized
//! problem predicts no decrease worth having.
//!
//! [`refine_rig_pose_lm_analytic`] runs the same solve over [`RigObservation`]s, each
//! with its own pinhole intrinsics and optional camera-from-primary extrinsic, so one
//! entry covers a single camera, a multi-camera rig and a generalized camera.

// Fixed-size matrix loops read as the math they implement.
#![allow(clippy::needless_range_loop)]

use super::ops::vec3_is_finite;
use super::refine::{checked_intrinsics, validate_image_points};
use super::{LMRefineParams, PnPError, PnPResult};
use crate::camera::PinholeCamera;
use crate::pose::Pose3d;
use crate::ransac::{RobustKernel, RobustKernelKind};
use kornia_algebra::{
    Mat3AF32, Mat3F64, Mat6F64, SMatF64, SVecF64, Vec2F32, Vec3AF32, Vec3F64, Vec6F64, SE3F64,
    SO3F32, SO3F64,
};

const LAMBDA_FACTOR: f64 = 10.0;
const LAMBDA_MIN: f64 = 1e-10;
const LAMBDA_MAX: f64 = 1e10;

/// The robust kernel and squared scale `params` select, or `None` for an
/// unsupported kernel or invalid scale.
fn kernel_from_params(params: &LMRefineParams) -> Option<(RobustKernelKind, f64)> {
    if params.robust == RobustKernelKind::Identity || !params.robust_scale_sq.is_finite() {
        return Some((RobustKernelKind::Identity, 0.0));
    }
    match params.robust {
        RobustKernelKind::Huber | RobustKernelKind::Tukey if params.robust_scale_sq > 0.0 => {
            Some((params.robust, f64::from(params.robust_scale_sq)))
        }
        _ => None,
    }
}

/// The kernel of `params`, or the error both entry points return for one they do not implement.
fn kernel_or_error(params: &LMRefineParams) -> Result<(RobustKernelKind, f64), PnPError> {
    kernel_from_params(params).ok_or_else(|| {
        PnPError::InvalidInput(format!(
            "analytic refinement does not support {:?} with robust_scale_sq = {}",
            params.robust, params.robust_scale_sq
        ))
    })
}

#[derive(Clone, Copy)]
struct Pose {
    r: Mat3F64,
    t: Vec3F64,
}

impl Pose {
    fn transform(&self, p: Vec3F64) -> Vec3F64 {
        self.r * p + self.t
    }

    /// `self * exp(delta)` with `delta = (upsilon, omega)`: kornia's SE3
    /// `retract`, so the damped steps follow the generic solver's path.
    fn right_update(&self, delta: &Vec6F64) -> Self {
        let upsilon = Vec3F64::new(delta[0], delta[1], delta[2]);
        let omega = Vec3F64::new(delta[3], delta[4], delta[5]);
        // Compose as matrices, not `SE3F64 *`: a quaternion product would move
        // the pinned output bits.
        let increment = SE3F64::exp(upsilon, omega);
        Self {
            r: self.r * increment.r.matrix(),
            t: self.t + self.r * increment.t,
        }
    }
}

/// One residual's data in `f64`: a world point, the pixel it was seen at, the
/// observing camera's intrinsics and, for a camera other than the one whose
/// pose is refined, its camera-from-primary pose.
#[derive(Clone, Copy)]
struct Observation {
    point: Vec3F64,
    uv: [f64; 2],
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    camera_from_primary: Option<Pose>,
}

impl Observation {
    /// The point in the observing camera's frame at the world-to-primary `pose`.
    fn in_camera(&self, pose: &Pose) -> Vec3F64 {
        let p = pose.transform(self.point);
        match &self.camera_from_primary {
            Some(extrinsic) => extrinsic.transform(p),
            None => p,
        }
    }

    /// The pinhole reprojection residual in pixels at the camera-frame point `pc`.
    /// Cost and normal equations share its rounding, so they agree at Tukey's cutoff.
    fn residual(&self, pc: Vec3F64) -> [f64; 2] {
        let iz = 1.0 / pc.z;
        [
            self.fx * pc.x * iz + self.cx - self.uv[0],
            self.fy * pc.y * iz + self.cy - self.uv[1],
        ]
    }

    /// Rows `d(u)/d(p_p)` and `d(v)/d(p_p)` with respect to the point `p_p` in the
    /// primary frame, at the camera-frame point `point_cam`.
    fn point_jacobian(&self, point_cam: Vec3F64) -> [Vec3F64; 2] {
        let rows = pinhole_point_jacobian(self.fx, self.fy, point_cam);
        match &self.camera_from_primary {
            // p_c = R_cp p_p + t_cp, so d(pixel)/d(p_p) = d(pixel)/d(p_c) R_cp.
            Some(extrinsic) => rows.map(|row| extrinsic.r.transpose() * row),
            None => rows,
        }
    }
}

/// The residuals of a solve, iterated without allocating.
trait Observations {
    fn observations(&self) -> impl Iterator<Item = Observation> + '_;
}

/// One pinhole camera on the caller's `f32` slices: each point and pixel is
/// widened to `f64` (exactly) where it is used, so a solve allocates nothing.
struct SingleCamera<'a> {
    points: &'a [Vec3AF32],
    pixels: &'a [Vec2F32],
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl Observations for SingleCamera<'_> {
    fn observations(&self) -> impl Iterator<Item = Observation> + '_ {
        self.points
            .iter()
            .zip(self.pixels)
            .map(|(p, uv)| Observation {
                point: Vec3F64::from(*p),
                uv: [f64::from(uv.x), f64::from(uv.y)],
                fx: self.fx,
                fy: self.fy,
                cx: self.cx,
                cy: self.cy,
                camera_from_primary: None,
            })
    }
}

impl Observations for [RigObservation<'_>] {
    fn observations(&self) -> impl Iterator<Item = Observation> + '_ {
        self.iter().map(|o| Observation {
            point: o.point_world,
            uv: o.pixel,
            fx: o.camera.fx,
            fy: o.camera.fy,
            cx: o.camera.cx,
            cy: o.camera.cy,
            camera_from_primary: o.camera_from_primary.map(|e| Pose {
                r: e.rotation,
                t: e.translation,
            }),
        })
    }
}

/// The residuals and the robust kernel.
struct Problem<'a, O: Observations + ?Sized> {
    data: &'a O,
    kernel: (RobustKernelKind, f64),
}

impl<O: Observations + ?Sized> Problem<'_, O> {
    /// Robust cost at `pose`; `None` when a point is not in front of its camera or
    /// Tukey supports no residual, which the generic solver treats as an infeasible step.
    fn cost(&self, pose: &Pose) -> Option<f64> {
        let (kernel, c_sq) = self.kernel;
        let mut supported = kernel != RobustKernelKind::Tukey;
        let mut total = 0.0;
        for o in self.data.observations() {
            let pc = o.in_camera(pose);
            if pc.z <= 0.0 {
                return None;
            }
            let [ru, rv] = o.residual(pc);
            let s = ru * ru + rv * rv;
            supported |= s < c_sq;
            total += kernel.rho(s, c_sq);
        }
        supported.then_some(total)
    }

    /// Whether every point is strictly in front of its camera at `pose`
    /// (`false` for a non-finite depth).
    fn in_front(&self, pose: &Pose) -> bool {
        self.data.observations().all(|o| o.in_camera(pose).z > 0.0)
    }

    /// `pose` rounded to `f32`, checked again for depth: near `|t| = 2^24`
    /// the rounding can move a point that was in front onto or behind the
    /// camera.
    fn export(&self, pose: &Pose) -> Result<(Mat3AF32, Vec3AF32), PnPError> {
        let (rotation, translation) = (pose.r.as_mat3af32(), pose.t.as_vec3af32());
        let rounded = Pose {
            r: Mat3F64::from(rotation),
            t: Vec3F64::from(translation),
        };
        if !self.in_front(&rounded) {
            return Err(PnPError::CheiralityCheckFailed);
        }
        Ok((rotation, translation))
    }

    /// Weighted normal equations `(J^T W J, J^T W r)` at `pose`.
    fn normal_equations(&self, pose: &Pose) -> (Mat6F64, Vec6F64) {
        let (kernel, c_sq) = self.kernel;
        let mut h = Mat6F64::zeros();
        let mut g = Vec6F64::zeros();
        for o in self.data.observations() {
            let pc = o.in_camera(pose);
            let r = o.residual(pc);
            let w = kernel.weight(r[0] * r[0] + r[1] * r[1], c_sq);
            if w == 0.0 {
                continue;
            }
            let [ju, jv] = pose_jacobian_rows(&pose.r, o.point, o.point_jacobian(pc));
            for i in 0..6 {
                g[i] += w * (ju[i] * r[0] + jv[i] * r[1]);
                for j in i..6 {
                    h[(i, j)] += w * (ju[i] * ju[j] + jv[i] * jv[j]);
                }
            }
        }
        for i in 0..6 {
            for j in 0..i {
                h[(i, j)] = h[(j, i)];
            }
        }
        (h, g)
    }

    /// [`minimize`] from `start` with this problem's cost and normal equations, as
    /// [`refine_pose_lm_analytic`] runs it, with an infeasible Tukey start that has
    /// every point in front reported as `RefinementFailed`. Returns the final pose, the
    /// iterations run and whether a tolerance ended the solve.
    fn solve(
        &self,
        start: Pose,
        params: &LMRefineParams,
        monotone: bool,
    ) -> Result<(Pose, usize, bool), PnPError> {
        minimize(
            start,
            |pose| self.cost(pose),
            |pose| self.normal_equations(pose),
            Pose::right_update,
            params,
            monotone,
        )
        // The shared loop reports an infeasible start as a depth failure.
        // Only Tukey can also reject a start with every point in front.
        .map_err(|err| match err {
            PnPError::CheiralityCheckFailed
                if self.kernel.0 == RobustKernelKind::Tukey && self.in_front(&start) =>
            {
                PnPError::RefinementFailed("Tukey rejected every correspondence".into())
            }
            other => other,
        })
    }
}

/// Rows `d(u)/d(p_c)` and `d(v)/d(p_c)` of a pinhole projection at the camera-frame
/// point `point_cam` (`z > 0`), in pixels per metre.
pub(crate) fn pinhole_point_jacobian(fx: f64, fy: f64, point_cam: Vec3F64) -> [Vec3F64; 2] {
    let iz = 1.0 / point_cam.z;
    [
        Vec3F64::new(fx * iz, 0.0, -fx * point_cam.x * iz * iz),
        Vec3F64::new(0.0, fy * iz, -fy * point_cam.y * iz * iz),
    ]
}

/// Pixel Jacobian with respect to a right perturbation `T_cw · exp(δ)`, `δ = (υ, ω)` (the
/// order of `SE3F64::retract`), of the world-to-camera pose with rotation `rotation_cw`,
/// at world point `point_world`. `point_rows` are the derivatives of the pixel with respect
/// to the camera-frame point.
pub(crate) fn pose_jacobian_rows(
    rotation_cw: &Mat3F64,
    point_world: Vec3F64,
    point_rows: [Vec3F64; 2],
) -> [[f64; 6]; 2] {
    // d(pixel)/d(p_c) [R | -R [p]x] for p_c = R exp(delta) p + t.
    point_rows.map(|row| {
        let a = rotation_cw.transpose() * row;
        let b = point_world.cross(a);
        [a.x, a.y, a.z, b.x, b.y, b.z]
    })
}

/// The damped Gauss-Newton step `-(H + lambda I)^-1 g`; `None` when the damped
/// system is not positive definite or the step is not finite.
fn damped_step<const N: usize>(
    h: &SMatF64<N, N>,
    g: &SVecF64<N>,
    lambda: f64,
) -> Option<SVecF64<N>> {
    let damping = SMatF64::<N, N>::identity() * lambda;
    let step = (h + damping).cholesky()?.solve(&(-g));
    step.iter().all(|v| v.is_finite()).then_some(step)
}

/// Whether [`refine_pose_lm_analytic`] implements the robust kernel of `params`.
///
/// # Arguments
///
/// * `params` - LM refinement parameters.
///
/// # Returns
///
/// `true` for the Identity kernel, for any kernel with a non-finite
/// `robust_scale_sq` (plain L2, as in [`super::refine_pose_lm`]), and for Huber
/// or Tukey with a finite positive scale; `false` otherwise.
///
/// # Errors
///
/// This function is infallible.
pub fn refine_pose_lm_analytic_supports(params: &LMRefineParams) -> bool {
    kernel_from_params(params).is_some()
}

/// Refine a PnP pose by Levenberg-Marquardt, without distortion and without allocating.
///
/// Minimises the (Huber, Tukey or L2) pinhole reprojection error over the
/// world-to-camera pose, like [`super::refine_pose_lm`] with the same damping
/// schedule, tolerances and closed-form Jacobian, but with the pose and the
/// normal equations in `f64`. A successful solve does not allocate; an error may
/// (its message). The start rotation is projected onto SO(3) through its unit
/// quaternion first, as the generic solver does. Tukey needs a good start
/// (for example from RANSAC) with some residuals below the cutoff.
///
/// # Arguments
///
/// * `points_world` - 3D points in world coordinates.
/// * `points_image` - Corresponding undistorted pixels.
/// * `k` - Camera intrinsic matrix; only `fx`, `fy`, `cx`, `cy` are read.
/// * `rotation` - Initial world-to-camera rotation.
/// * `translation` - Initial world-to-camera translation.
/// * `params` - LM refinement parameters; see [`refine_pose_lm_analytic_supports`].
/// * `monotone` - When the cost change falls below `cost_tolerance`, adopt the
///   last step only if it does not raise the cost, as the generic solver does.
///   `false` adopts it either way.
///
/// # Returns
///
/// The refined pose with `rvec`, `num_iterations` (LM iterations run) and
/// `converged` (a tolerance, not the iteration cap or the damping limit, ended
/// the solve). `reproj_rmse` is `None`.
///
/// # Errors
///
/// Returns [`PnPError::MismatchedArrayLengths`] if the slices differ in length,
/// [`PnPError::InsufficientCorrespondences`] for fewer than 3 points,
/// [`PnPError::InvalidInput`] if a world point, an image point, the initial
/// pose or `fx`, `fy`, `cx`, `cy` is not finite, the robust kernel or scale
/// fails [`refine_pose_lm_analytic_supports`], a focal length is zero, or the
/// start rotation's SO(3) projection is not finite,
/// [`PnPError::CheiralityCheckFailed`] if a point is not in front of the
/// initial camera or of the refined pose rounded to `f32`, and
/// [`PnPError::RefinementFailed`] if the damped system is not positive definite
/// or the computed step is not finite, or if Tukey rejects every correspondence.
///
/// # Example
///
/// ```rust
/// use kornia_3d::pnp::{refine_pose_lm_analytic, LMRefineParams};
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
///
/// let k = Mat3AF32::from_cols(
///     Vec3AF32::new(450.0, 0.0, 0.0),
///     Vec3AF32::new(0.0, 450.0, 0.0),
///     Vec3AF32::new(320.0, 240.0, 1.0),
/// );
/// let world = [
///     Vec3AF32::new(-0.5, -0.4, 2.0),
///     Vec3AF32::new(0.6, -0.3, 2.5),
///     Vec3AF32::new(0.1, 0.5, 3.0),
///     Vec3AF32::new(-0.3, 0.2, 1.5),
/// ];
/// // Seen from a camera at the origin.
/// let image: Vec<Vec2F32> = world
///     .iter()
///     .map(|p| Vec2F32::new(450.0 * p.x / p.z + 320.0, 450.0 * p.y / p.z + 240.0))
///     .collect();
/// let start = Vec3AF32::new(0.05, -0.02, 0.1);
/// let result = refine_pose_lm_analytic(
///     &world, &image, &k, &Mat3AF32::IDENTITY, &start, &LMRefineParams::default(), false,
/// )?;
/// assert!(result.translation.length() < 1e-4);
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn refine_pose_lm_analytic(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
    rotation: &Mat3AF32,
    translation: &Vec3AF32,
    params: &LMRefineParams,
    monotone: bool,
) -> Result<PnPResult, PnPError> {
    if points_world.len() != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: points_world.len(),
            right_name: "image points",
            right_len: points_image.len(),
        });
    }
    if points_world.len() < 3 {
        return Err(PnPError::InsufficientCorrespondences {
            required: 3,
            actual: points_world.len(),
        });
    }
    // As the generic solver: a non-finite input is the caller's data, not a
    // numerical failure of the solve. NaN would otherwise pass `cost` (where
    // `NaN <= 0.0` is false) and surface as a failed damped step.
    if let Some(i) = points_world.iter().position(|&p| !vec3_is_finite(p)) {
        return Err(PnPError::InvalidInput(format!(
            "world point {i} is not finite"
        )));
    }
    validate_image_points(points_image)?;
    if !(rotation.is_finite() && vec3_is_finite(*translation)) {
        return Err(PnPError::InvalidInput(
            "the initial pose is not finite".to_string(),
        ));
    }
    let (fx, fy, cx, cy) = checked_intrinsics(k)?;
    let kernel = kernel_or_error(params)?;
    let camera = SingleCamera {
        points: points_world,
        pixels: points_image,
        fx: fx as f64,
        fy: fy as f64,
        cx: cx as f64,
        cy: cy as f64,
    };
    let problem = Problem {
        data: &camera,
        kernel,
    };
    // The generic solver starts from the start rotation's unit quaternion,
    // which projects a not-quite-orthonormal prediction back onto SO(3).
    // The quaternion of a scaled matrix is not unit: normalize it, or the
    // scale survives into the result and compounds through the motion model.
    let rotation = SO3F32::from_quaternion(SO3F32::from_matrix(rotation).q.normalize()).matrix();
    // A finite matrix with huge entries can overflow its quaternion; the solve
    // would then return the NaN start as a result or fail as a numerical error.
    if !rotation.is_finite() {
        return Err(PnPError::InvalidInput(
            "the initial rotation does not project onto SO(3)".to_string(),
        ));
    }
    let start = Pose {
        r: Mat3F64::from(rotation),
        t: Vec3F64::from(*translation),
    };
    let (pose, iterations, converged) = problem.solve(start, params, monotone)?;
    let (rotation, translation) = problem.export(&pose)?;
    Ok(PnPResult {
        rotation,
        translation,
        rvec: SO3F32::from_matrix(&rotation).log(),
        reproj_rmse: None,
        num_iterations: Some(iterations),
        converged: Some(converged),
    })
}

/// The LM loop of [`refine_pose_lm_analytic`] for `N` unknowns: a pose and what is solved
/// with it. The kernel of `params` belongs to `cost_at` and `equations_at`.
///
/// Returns the solution, the iterations run and whether a tolerance ended the solve.
pub(crate) fn minimize<const N: usize, S: Copy>(
    mut pose: S,
    cost_at: impl Fn(&S) -> Option<f64>,
    equations_at: impl Fn(&S) -> (SMatF64<N, N>, SVecF64<N>),
    update: impl Fn(&S, &SVecF64<N>) -> S,
    params: &LMRefineParams,
    monotone: bool,
) -> Result<(S, usize, bool), PnPError> {
    let mut cost = cost_at(&pose).ok_or(PnPError::CheiralityCheckFailed)?;
    let mut lambda = params.initial_lambda as f64;
    let mut converged = false;
    let mut iterations = 0;
    // A rejected step changes only the damping. Reuse the linearization until the pose moves.
    let mut equations = None;
    for _ in 0..params.max_iterations {
        iterations += 1;
        let (h, g) = equations.get_or_insert_with(|| equations_at(&pose));
        if g.norm() < params.gradient_tolerance as f64 {
            converged = true;
            break;
        }
        let delta = damped_step(h, g, lambda).ok_or_else(|| {
            PnPError::RefinementFailed(
                "damped normal equations are not positive definite or the step is not finite"
                    .to_string(),
            )
        })?;
        if delta.norm() < f64::from(params.step_tolerance) {
            converged = true;
            break;
        }
        let candidate = update(&pose, &delta);
        let new_cost = cost_at(&candidate).unwrap_or(f64::INFINITY);
        let relative_change = if cost > 0.0 {
            (cost - new_cost).abs() / cost
        } else {
            (cost - new_cost).abs()
        };
        if relative_change < params.cost_tolerance as f64 {
            // `monotone` keeps this last step only downhill, as the generic
            // solver does, so a converged pose never costs more than its start.
            if new_cost.is_finite() && (!monotone || new_cost <= cost) {
                pose = candidate;
            }
            converged = true;
            break;
        }
        if new_cost < cost {
            pose = candidate;
            equations = None;
            cost = new_cost;
            lambda = (lambda / LAMBDA_FACTOR).max(LAMBDA_MIN);
        } else {
            lambda *= LAMBDA_FACTOR;
            if lambda > LAMBDA_MAX {
                break;
            }
        }
    }
    Ok((pose, iterations, converged))
}

/// One 2D-3D match seen by one camera of a rig.
///
/// With `camera_from_primary: None` the observing camera is the primary one,
/// so observations that all share one `camera` and have no extrinsic are the
/// single-camera problem of [`refine_pose_lm_analytic`]. A different extrinsic
/// or `camera` per observation covers a multi-camera rig or a generalized camera.
#[derive(Debug, Clone, Copy)]
pub struct RigObservation<'a> {
    /// The point in world coordinates.
    pub point_world: Vec3F64,
    /// The undistorted pixel `[u, v]` the camera observed the point at.
    pub pixel: [f64; 2],
    /// The observing camera; only `fx`, `fy`, `cx` and `cy` are read. Its
    /// distortion coefficients are ignored: `pixel` must already be undistorted.
    pub camera: &'a PinholeCamera,
    /// The rigid primary-to-camera transform `T_cp` of the observing camera
    /// (`p_c = R_cp p_p + t_cp`), or `None` for the primary camera itself. It is
    /// used as given (not re-orthonormalized); a transform that is not finite and
    /// rigid is refused with `InvalidInput`.
    pub camera_from_primary: Option<&'a Pose3d>,
}

/// The outcome of [`refine_rig_pose_lm_analytic`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RigRefineResult {
    /// The refined world-to-primary-camera pose.
    pub pose: Pose3d,
    /// LM iterations run.
    pub num_iterations: usize,
    /// Whether a tolerance, not the iteration cap or the damping limit, ended the solve.
    pub converged: bool,
}

/// Refine the world-to-primary pose of a camera rig by Levenberg-Marquardt,
/// from matches seen by any of its cameras, without distortion and without allocating.
///
/// The solve of [`refine_pose_lm_analytic`] (cost, kernels, damping schedule,
/// tolerances and `monotone` rule) over [`RigObservation`]s: each world point
/// goes through the world-to-primary pose being refined, then through its
/// camera's fixed `camera_from_primary` when there is one, and is projected
/// with that camera's pinhole intrinsics. The pose stays in `f64`; its accuracy is
/// set by `step_tolerance` and `cost_tolerance` of `params`, not by the `f64` precision.
/// The start rotation is projected onto SO(3) through its unit quaternion first.
///
/// With one camera and no extrinsic the solve runs the same operations as
/// [`refine_pose_lm_analytic`] on the same values: from an identity start
/// rotation the result rounded to `f32` is bit-identical to its result. From
/// another start the results agree to `f32` rounding, because that function
/// projects the start rotation in `f32` and this one in `f64`.
///
/// # Arguments
///
/// * `observations` - The matches; each pixel is undistorted.
/// * `initial` - Initial world-to-primary-camera pose.
/// * `params` - LM refinement parameters; see [`refine_pose_lm_analytic_supports`].
/// * `monotone` - As in [`refine_pose_lm_analytic`].
///
/// # Returns
///
/// The refined world-to-primary pose, the LM iterations run and whether the solve converged.
///
/// # Errors
///
/// Returns [`PnPError::InsufficientCorrespondences`] for fewer than 3
/// observations, [`PnPError::InvalidInput`] if a `point_world`, a `pixel`, an
/// observing camera's `fx`, `fy`, `cx`, `cy` or the initial pose is not finite,
/// if the initial rotation's SO(3) projection is not finite,
/// if an observing camera's `fx` or `fy` is zero, if a `camera_from_primary` is not
/// finite, has a determinant that is not positive or a [`Pose3d::rotation_defect`]
/// above `1e-5`, or if the robust kernel or scale fails
/// [`refine_pose_lm_analytic_supports`], [`PnPError::CheiralityCheckFailed`] if
/// a point is not in front of its camera at the initial pose, and
/// [`PnPError::RefinementFailed`] if the damped system is not positive definite
/// or the computed step is not finite, or if Tukey rejects every correspondence.
/// The sign of `fx` and `fy` is not checked, as in [`refine_pose_lm_analytic`]:
/// a camera with a negative `fx` or `fy` is not refused.
///
/// # Example
///
/// ```rust
/// use kornia_3d::camera::PinholeCamera;
/// use kornia_3d::pnp::{refine_rig_pose_lm_analytic, LMRefineParams, RigObservation};
/// use kornia_3d::pose::Pose3d;
/// use kornia_algebra::{Mat3F64, Vec3F64};
///
/// let camera = PinholeCamera {
///     fx: 450.0, fy: 450.0, cx: 320.0, cy: 240.0, k1: 0.0, k2: 0.0, p1: 0.0, p2: 0.0,
/// };
/// // A second camera 20 cm to the right of the primary, with the same orientation.
/// let right_from_primary = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-0.2, 0.0, 0.0));
/// let points = [
///     Vec3F64::new(-0.5, -0.4, 2.0),
///     Vec3F64::new(0.6, -0.3, 2.5),
///     Vec3F64::new(0.1, 0.5, 3.0),
///     Vec3F64::new(-0.3, 0.2, 1.5),
/// ];
/// // The primary camera sits at the world origin.
/// let mut observations = Vec::new();
/// for p in &points {
///     for extrinsic in [None, Some(&right_from_primary)] {
///         let pc = extrinsic.map_or(*p, |e| e.transform_point(p));
///         observations.push(RigObservation {
///             point_world: *p,
///             pixel: [450.0 * pc.x / pc.z + 320.0, 450.0 * pc.y / pc.z + 240.0],
///             camera: &camera,
///             camera_from_primary: extrinsic,
///         });
///     }
/// }
/// let start = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.05, -0.02, 0.1));
/// let result =
///     refine_rig_pose_lm_analytic(&observations, &start, &LMRefineParams::default(), false)?;
/// assert!(result.pose.translation.length() < 1e-6);
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn refine_rig_pose_lm_analytic(
    observations: &[RigObservation<'_>],
    initial: &Pose3d,
    params: &LMRefineParams,
    monotone: bool,
) -> Result<RigRefineResult, PnPError> {
    if observations.len() < 3 {
        return Err(PnPError::InsufficientCorrespondences {
            required: 3,
            actual: observations.len(),
        });
    }
    let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
    let pose_is_finite = |p: &Pose3d| p.rotation.is_finite() && finite(&p.translation.to_array());
    for (i, o) in observations.iter().enumerate() {
        let c = o.camera;
        let problem = if !finite(&o.point_world.to_array()) {
            "point_world is not finite"
        } else if !finite(&o.pixel) {
            "pixel is not finite"
        } else if !finite(&[c.fx, c.fy, c.cx, c.cy]) {
            "the intrinsics are not finite"
        } else if c.fx == 0.0 || c.fy == 0.0 {
            "a focal length is zero"
        } else if !o.camera_from_primary.is_none_or(Pose3d::is_rigid) {
            "camera_from_primary is not a finite rigid transform"
        } else {
            continue;
        };
        return Err(PnPError::InvalidInput(format!(
            "observation {i}: {problem}"
        )));
    }
    if !pose_is_finite(initial) {
        return Err(PnPError::InvalidInput(
            "the initial pose is not finite".to_string(),
        ));
    }
    let problem = Problem {
        data: observations,
        kernel: kernel_or_error(params)?,
    };
    let rotation =
        SO3F64::from_quaternion(SO3F64::from_matrix(&initial.rotation).q.normalize()).matrix();
    // A finite matrix with huge entries can overflow its quaternion; the solve
    // would then return the NaN start as a result or fail as a numerical error.
    if !rotation.is_finite() {
        return Err(PnPError::InvalidInput(
            "the initial rotation does not project onto SO(3)".to_string(),
        ));
    }
    let start = Pose {
        r: rotation,
        t: initial.translation,
    };
    // Every accepted step has a finite cost, so the final pose keeps every point in front.
    let (pose, num_iterations, converged) = problem.solve(start, params, monotone)?;
    Ok(RigRefineResult {
        pose: Pose3d::new(pose.r, pose.t),
        num_iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    mod tukey;

    use super::*;
    use crate::pnp::refine_pose_lm;
    use kornia_algebra::SO3F64;

    /// Independent reference implementations used as oracles.
    mod oracle {
        fn skew(w: [f64; 3]) -> [[f64; 3]; 3] {
            [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
        }

        fn identity_plus(a: f64, b: f64, w: [f64; 3]) -> [[f64; 3]; 3] {
            let k = skew(w);
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let kk: f64 = (0..3).map(|l| k[i][l] * k[l][j]).sum();
                    f64::from(u8::from(i == j)) + a * k[i][j] + b * kk
                })
            })
        }

        pub fn so3_exp(w: [f64; 3]) -> [[f64; 3]; 3] {
            let theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            let (a, b) = if theta2 < 1e-12 {
                (1.0 - theta2 / 6.0, 0.5 - theta2 / 24.0)
            } else {
                let theta = theta2.sqrt();
                (theta.sin() / theta, (1.0 - theta.cos()) / theta2)
            };
            identity_plus(a, b, w)
        }

        /// `V(w)` of the SE3 exponential, `t = V(w) upsilon`.
        pub fn se3_v(w: [f64; 3]) -> [[f64; 3]; 3] {
            let theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            let (b, c) = if theta2 < 1e-12 {
                (0.5 - theta2 / 24.0, 1.0 / 6.0 - theta2 / 120.0)
            } else {
                let theta = theta2.sqrt();
                (
                    (1.0 - theta.cos()) / theta2,
                    (theta - theta.sin()) / (theta2 * theta),
                )
            };
            identity_plus(b, c, w)
        }

        /// Solves `a x = b` for a symmetric positive-definite 6x6 `a` (Cholesky).
        pub fn solve6(a: &[[f64; 6]; 6], b: &[f64; 6]) -> Option<[f64; 6]> {
            let mut l = [[0.0; 6]; 6];
            for i in 0..6 {
                for j in 0..=i {
                    let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
                    if i == j {
                        let d = a[i][i] - s;
                        if d <= 0.0 || !d.is_finite() {
                            return None;
                        }
                        l[i][i] = d.sqrt();
                    } else {
                        l[i][j] = (a[i][j] - s) / l[j][j];
                    }
                }
            }
            let mut y = [0.0; 6];
            for i in 0..6 {
                y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
            }
            let mut x = [0.0; 6];
            for i in (0..6).rev() {
                x[i] = (y[i] - (i + 1..6).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
            }
            Some(x)
        }
    }

    /// Row `i`, column `j` of `m`.
    fn at(m: &Mat3F64, i: usize, j: usize) -> f64 {
        m.to_cols_array()[3 * j + i]
    }

    fn max_abs_difference(m: &Mat3F64, oracle: &[[f64; 3]; 3]) -> f64 {
        (0..9)
            .map(|n| (at(m, n / 3, n % 3) - oracle[n / 3][n % 3]).abs())
            .fold(0.0, f64::max)
    }

    fn rotation(w: [f64; 3]) -> Mat3F64 {
        SO3F64::exp(Vec3F64::from_array(w)).matrix()
    }

    fn scene(outlier: bool) -> (Vec<Vec3AF32>, Vec<Vec2F32>, Mat3AF32, Pose) {
        let k = Mat3AF32::from_cols(
            Vec3AF32::new(450.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 450.0, 0.0),
            Vec3AF32::new(376.0, 240.0, 1.0),
        );
        let truth = Pose {
            r: rotation([0.02, -0.03, 0.01]),
            t: Vec3F64::new(0.05, -0.02, 0.1),
        };
        let mut world = Vec::new();
        let mut image = Vec::new();
        for i in 0..60 {
            let p = Vec3F64::new(
                ((i * 37) % 17) as f64 * 0.1 - 0.8,
                ((i * 11) % 13) as f64 * 0.08 - 0.5,
                1.0 + ((i * 7) % 5) as f64 * 0.3,
            );
            let pc = truth.transform(p);
            let u = 450.0 * pc.x / pc.z + 376.0;
            let v = 450.0 * pc.y / pc.z + 240.0;
            // One gross outlier for the robust kernel to discount.
            let (du, dv) = if outlier && i == 5 {
                (40.0, -30.0)
            } else {
                (0.0, 0.0)
            };
            world.push(p.as_vec3af32());
            image.push(Vec2F32::new((u + du) as f32, (v + dv) as f32));
        }
        (world, image, k, truth)
    }

    fn params() -> LMRefineParams {
        LMRefineParams {
            robust: RobustKernelKind::Huber,
            robust_scale_sq: 25.0,
            ..LMRefineParams::default()
        }
    }

    #[test]
    fn the_jacobian_matches_central_differences() {
        let pose = Pose {
            r: rotation([0.3, -0.2, 0.1]),
            t: Vec3F64::new(0.2, -0.1, 0.5),
        };
        let point = [Vec3AF32::new(0.4, -0.3, 2.0)];
        let pixel = [Vec2F32::new(100.0, 80.0)];
        let camera = SingleCamera {
            points: &point,
            pixels: &pixel,
            fx: 450.0,
            fy: 440.0,
            cx: 376.0,
            cy: 240.0,
        };
        let problem = Problem {
            data: &camera,
            kernel: (RobustKernelKind::Identity, 0.0),
        };
        let residual = |pose: &Pose| {
            let pc = pose.transform(Vec3F64::from(point[0]));
            [
                450.0 * pc.x / pc.z + 376.0 - f64::from(pixel[0].x),
                440.0 * pc.y / pc.z + 240.0 - f64::from(pixel[0].y),
            ]
        };
        let r0 = residual(&pose);
        let (h, g) = problem.normal_equations(&pose);
        // With one residual, g = J^T r and H = J^T J; recover J by differences.
        for k in 0..6 {
            let mut d = Vec6F64::zeros();
            d[k] = 1e-6;
            let plus = residual(&pose.right_update(&d));
            d[k] = -1e-6;
            let minus = residual(&pose.right_update(&d));
            let jk = [(plus[0] - minus[0]) / 2e-6, (plus[1] - minus[1]) / 2e-6];
            let gk = jk[0] * r0[0] + jk[1] * r0[1];
            assert!(
                (gk - g[k]).abs() < 1e-3 * (1.0 + gk.abs()),
                "g[{k}] {} vs {gk}",
                g[k]
            );
            let hkk = jk[0] * jk[0] + jk[1] * jk[1];
            assert!(
                (hkk - h[(k, k)]).abs() < 1e-3 * (1.0 + hkk),
                "h[{k}] {} vs {hkk}",
                h[(k, k)]
            );
        }
    }

    /// J read directly, not through `JᵀJ`.
    #[test]
    fn pose_jacobian_rows_match_central_differences() {
        let pose = Pose {
            r: rotation([0.3, -0.2, 0.1]),
            t: Vec3F64::new(0.2, -0.1, 0.5),
        };
        let point = Vec3F64::new(0.4, -0.3, 2.0);
        let (fx, fy) = (450.0, 440.0);
        let pixel = |pose: &Pose| {
            let pc = pose.transform(point);
            [fx * pc.x / pc.z, fy * pc.y / pc.z]
        };
        let point_rows = pinhole_point_jacobian(fx, fy, pose.transform(point));
        let jacobian = pose_jacobian_rows(&pose.r, point, point_rows);
        for k in 0..6 {
            let mut d = Vec6F64::zeros();
            d[k] = 1e-6;
            let plus = pixel(&pose.right_update(&d));
            d[k] = -1e-6;
            let minus = pixel(&pose.right_update(&d));
            for row in 0..2 {
                let numeric = (plus[row] - minus[row]) / 2e-6;
                let analytic = jacobian[row][k];
                assert!(
                    (numeric - analytic).abs() < 1e-6 * (1.0 + analytic.abs()),
                    "J[{row}][{k}] {analytic} vs {numeric}"
                );
            }
        }
    }

    /// `Q diag(eigenvalues) Qᵀ` for a fixed orthogonal `Q`.
    fn symmetric_with(eigenvalues: [f64; 6]) -> Mat6F64 {
        let seed = Mat6F64::from_fn(|r, c| ((r * 5 + c * 11) as f64 * 0.29).cos());
        let q = seed.qr().q();
        q * Mat6F64::from_diagonal(&Vec6F64::from(eigenvalues)) * q.transpose()
    }

    fn rows(m: &Mat6F64) -> [[f64; 6]; 6] {
        std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]))
    }

    #[test]
    fn the_cholesky_step_matches_the_local_solver() {
        let g = Vec6F64::new(0.3, -1.2, 0.7, 2.0, -0.4, 0.9);
        for kappa in [1.0f64, 1e2, 1e4] {
            let h = symmetric_with(std::array::from_fn(|i| kappa.powf(i as f64 / 5.0)));
            let new = damped_step(&h, &g, 0.0).unwrap();
            let old = Vec6F64::from(oracle::solve6(&rows(&h), &(-g).into()).unwrap());
            let relative = (new - old).norm() / old.norm();
            assert!(relative <= 1e-12, "kappa {kappa}: {relative:e}");
        }
    }

    #[test]
    fn a_system_that_is_not_positive_definite_is_refused_by_both_solvers() {
        let h = symmetric_with([1.0, 2.0, 3.0, 4.0, 5.0, -1.0]);
        let g = Vec6F64::new(0.3, -1.2, 0.7, 2.0, -0.4, 0.9);
        assert!(damped_step(&h, &g, 0.0).is_none());
        assert!(oracle::solve6(&rows(&h), &(-g).into()).is_none());
    }

    #[test]
    fn so3_exp_and_left_jacobian_match_the_local_bodies() {
        let axis = Vec3F64::new(0.3, -0.2, 0.9).normalize();
        for theta in [1e-7, 1e-5, 1e-3, 0.05, 0.5, 2.0, 3.0] {
            let w = axis * theta;
            let w_array = w.to_array();
            let exp = SO3F64::exp(w).matrix();
            let exp_error = max_abs_difference(&exp, &oracle::so3_exp(w_array));
            assert!(exp_error <= 1e-15, "exp at {theta}: {exp_error:e}");
            let jacobian = SO3F64::left_jacobian(w);
            let jacobian_error = max_abs_difference(&jacobian, &oracle::se3_v(w_array));
            let bound = 4e-16 / theta + 1e-15;
            assert!(
                jacobian_error <= bound,
                "left Jacobian at {theta}: {jacobian_error:e} > {bound:e}"
            );
        }
    }

    #[test]
    fn huber_matches_the_local_loss() {
        let (c_sq, delta) = (25.0f64, 5.0f64);
        for squared in [0.0f64, 1.0, 24.9, 25.0, 25.1, 400.0, 1e6] {
            let s = squared.sqrt();
            let old_rho = if s <= delta {
                squared
            } else {
                2.0 * delta * s - delta * delta
            };
            let old_weight = if squared <= delta * delta {
                1.0
            } else {
                delta / s
            };
            let rho = RobustKernelKind::Huber.rho(squared, c_sq);
            let weight = RobustKernelKind::Huber.weight(squared, c_sq);
            assert!(
                (rho - old_rho).abs() <= 1e-15 * old_rho.max(1.0),
                "{squared}"
            );
            assert!(
                (weight - old_weight).abs() <= 1e-15 * old_weight,
                "{squared}"
            );
        }
    }

    #[test]
    fn recovers_a_perturbed_pose() {
        let (world, image, k, truth) = scene(false);
        let start = Mat3AF32::IDENTITY;
        let refined = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &start,
            &Vec3AF32::ZERO,
            &params(),
            false,
        )
        .unwrap();
        let (r, t) = (refined.rotation, refined.translation);
        assert_eq!(refined.converged, Some(true));
        for i in 0..3 {
            for j in 0..3 {
                let col = [r.x_axis(), r.y_axis(), r.z_axis()][j].to_array();
                assert!((col[i] as f64 - at(&truth.r, i, j)).abs() < 1e-4);
            }
        }
        assert!((t.x as f64 - truth.t.x).abs() < 1e-4);
        assert!((t.y as f64 - truth.t.y).abs() < 1e-4);
        assert!((t.z as f64 - truth.t.z).abs() < 1e-4);
    }

    #[test]
    fn agrees_with_the_generic_solver() {
        let (world, image, k, _) = scene(true);
        let start = Mat3AF32::IDENTITY;
        let refined = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &start,
            &Vec3AF32::ZERO,
            &params(),
            false,
        )
        .unwrap();
        let (r, t) = (refined.rotation, refined.translation);
        let generic =
            refine_pose_lm(&world, &image, &k, &start, &Vec3AF32::ZERO, None, &params()).unwrap();
        assert!((t - generic.translation).length() < 1e-3);
        for (a, b) in [
            (r.x_axis(), generic.rotation.x_axis()),
            (r.y_axis(), generic.rotation.y_axis()),
            (r.z_axis(), generic.rotation.z_axis()),
        ] {
            assert!((a - b).length() < 1e-3);
        }
    }

    #[test]
    fn a_scaled_start_rotation_is_projected_onto_so3_like_the_generic_solver() {
        let (world, image, k, truth) = scene(false);
        // A prediction that drifted off SO(3): a rotation scaled by 0.9.
        let rotation = rotation([0.03, -0.01, 0.02]);
        let col = |j: usize| {
            Vec3AF32::new(
                0.9 * at(&rotation, 0, j) as f32,
                0.9 * at(&rotation, 1, j) as f32,
                0.9 * at(&rotation, 2, j) as f32,
            )
        };
        let scaled = Mat3AF32::from_cols(col(0), col(1), col(2));
        let refined = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &scaled,
            &Vec3AF32::ZERO,
            &params(),
            false,
        )
        .unwrap();
        let t = refined.translation;
        assert!((t.x as f64 - truth.t.x).abs() < 1e-4);
        assert!((t.y as f64 - truth.t.y).abs() < 1e-4);
        assert!((t.z as f64 - truth.t.z).abs() < 1e-4);
        let r = refined.rotation;
        for column in [r.x_axis(), r.y_axis(), r.z_axis()] {
            assert!((column.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn a_point_behind_the_start_pose_fails_in_both_refiners() {
        let (mut world, image, k, _) = scene(true);
        world[0] = Vec3AF32::new(0.0, 0.0, -1.0);
        let out = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            &params(),
            false,
        );
        assert!(matches!(out, Err(PnPError::CheiralityCheckFailed)));
        let generic = refine_pose_lm(
            &world,
            &image,
            &k,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            None,
            &params(),
        );
        assert!(
            matches!(&generic, Err(PnPError::RefinementFailed(reason))
                if reason.contains("Point behind or too close to camera")),
            "{generic:?}"
        );
    }

    #[test]
    fn singular_undamped_step_reports_refinement_failure() {
        // Repeated points leave the pose underdetermined. A nonzero residual forces a step.
        let result = refine_pose_lm_analytic(
            &[Vec3AF32::new(0.0, 0.0, 1.0); 3],
            &[Vec2F32::new(1.0, 0.0); 3],
            &Mat3AF32::IDENTITY,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            &LMRefineParams::default().with_initial_lambda(0.0),
            false,
        );
        assert!(
            matches!(result, Err(PnPError::RefinementFailed(_))),
            "{result:?}"
        );
    }

    #[test]
    fn invalid_robust_loss_is_invalid_input() {
        let (world, image, k, _) = scene(true);
        for (robust, robust_scale_sq) in [
            (RobustKernelKind::Tukey, -1.0),
            (RobustKernelKind::Cauchy, 25.0),
            (RobustKernelKind::Huber, 0.0),
            (RobustKernelKind::Huber, -1.0),
        ] {
            let params = LMRefineParams {
                robust,
                robust_scale_sq,
                ..LMRefineParams::default()
            };
            assert!(!refine_pose_lm_analytic_supports(&params));
            let result = refine_pose_lm_analytic(
                &world,
                &image,
                &k,
                &Mat3AF32::IDENTITY,
                &Vec3AF32::ZERO,
                &params,
                false,
            );
            assert!(
                matches!(result, Err(PnPError::InvalidInput(_))),
                "{params:?}: {result:?}"
            );
        }
    }

    #[test]
    fn mismatched_and_too_few_points_are_refused() {
        let (world, image, k, _) = scene(false);
        let refine = |world: &[Vec3AF32], image: &[Vec2F32]| {
            refine_pose_lm_analytic(
                world,
                image,
                &k,
                &Mat3AF32::IDENTITY,
                &Vec3AF32::ZERO,
                &params(),
                false,
            )
        };
        assert!(matches!(
            refine(&world, &image[1..]),
            Err(PnPError::MismatchedArrayLengths {
                left_len: 60,
                right_len: 59,
                ..
            })
        ));
        assert!(matches!(
            refine(&world[..2], &image[..2]),
            Err(PnPError::InsufficientCorrespondences {
                required: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn non_finite_input_is_invalid_like_the_generic_solver() {
        let (world, image, k, _) = scene(false);
        let refine = |world: &[Vec3AF32], image: &[Vec2F32], translation: Vec3AF32| {
            refine_pose_lm_analytic(
                world,
                image,
                &k,
                &Mat3AF32::IDENTITY,
                &translation,
                &params(),
                false,
            )
        };
        let mut bad_world = world.clone();
        bad_world[7].y = f32::NAN;
        let generic = refine_pose_lm(
            &bad_world,
            &image,
            &k,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            None,
            &params(),
        );
        let ours = refine(&bad_world, &image, Vec3AF32::ZERO);
        assert!(
            matches!(&ours, Err(PnPError::InvalidInput(r)) if r == "world point 7 is not finite"),
            "{ours:?}"
        );
        assert_eq!(format!("{ours:?}"), format!("{generic:?}"));
        assert!(matches!(
            refine(&world, &image, Vec3AF32::new(0.0, f32::NAN, 0.0)),
            Err(PnPError::InvalidInput(r)) if r == "the initial pose is not finite"
        ));
        let huge = Mat3AF32::IDENTITY * f32::MAX;
        for max_iterations in [0, 10] {
            let params = params().with_max_iterations(max_iterations);
            let result =
                refine_pose_lm_analytic(&world, &image, &k, &huge, &Vec3AF32::ZERO, &params, false);
            assert!(
                matches!(&result, Err(PnPError::InvalidInput(r))
                    if r == "the initial rotation does not project onto SO(3)"),
                "{result:?}"
            );
        }
    }

    #[test]
    fn non_finite_image_point_is_invalid_in_both_refiners() {
        let (world, mut image, k, _) = scene(false);
        image[3].x = f32::INFINITY;
        let (r, t) = (Mat3AF32::IDENTITY, Vec3AF32::ZERO);
        for result in [
            refine_pose_lm(&world, &image, &k, &r, &t, None, &params()),
            refine_pose_lm_analytic(&world, &image, &k, &r, &t, &params(), false),
        ] {
            assert!(
                matches!(&result, Err(PnPError::InvalidInput(reason)) if reason == "image point 3 is not finite"),
                "{result:?}"
            );
        }
    }

    #[test]
    fn non_finite_intrinsics_are_invalid_even_without_iterations() {
        let (world, image, k, _) = scene(false);
        let no_iterations = LMRefineParams {
            max_iterations: 0,
            ..params()
        };
        let (r, t) = (Mat3AF32::IDENTITY, Vec3AF32::ZERO);
        let mut bad = [k; 4];
        bad[0].x_axis.x = f32::NAN;
        bad[1].y_axis.y = f32::INFINITY;
        bad[2].z_axis.x = f32::NEG_INFINITY;
        bad[3].z_axis.y = f32::NAN;
        for k in &bad {
            for result in [
                refine_pose_lm(&world, &image, k, &r, &t, None, &no_iterations),
                refine_pose_lm_analytic(&world, &image, k, &r, &t, &no_iterations, false),
            ] {
                assert!(
                    matches!(&result, Err(PnPError::InvalidInput(reason))
                        if reason == "the intrinsics are not finite"),
                    "{k:?}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn zero_focal_lengths_are_invalid_even_without_iterations() {
        let (world, image, k, _) = scene(false);
        let params = params().with_max_iterations(0);
        let (r, t) = (Mat3AF32::IDENTITY, Vec3AF32::ZERO);
        let distortion = Default::default();
        let mut zero_fx = k;
        zero_fx.x_axis.x = 0.0;
        let mut zero_fy = k;
        zero_fy.y_axis.y = 0.0;
        for k in [&zero_fx, &zero_fy] {
            for result in [
                refine_pose_lm(&world, &image, k, &r, &t, Some(&distortion), &params),
                refine_pose_lm_analytic(&world, &image, k, &r, &t, &params, false),
            ] {
                assert!(
                    matches!(&result, Err(PnPError::InvalidInput(reason))
                        if reason == "a focal length is zero"),
                    "{k:?}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn a_pose_that_rounds_onto_the_camera_is_refused() {
        // 2^24 - 1 is exact in f32; the 0.25 of the f64 depth is not.
        let points = [Vec3AF32::new(0.0, 0.0, -16_777_215.0); 3];
        let pixels = [Vec2F32::new(376.0, 240.0); 3];
        let camera = SingleCamera {
            points: &points,
            pixels: &pixels,
            fx: 450.0,
            fy: 450.0,
            cx: 376.0,
            cy: 240.0,
        };
        let problem = Problem {
            data: &camera,
            kernel: (RobustKernelKind::Identity, 0.0),
        };
        let pose = Pose {
            r: Mat3F64::IDENTITY,
            t: Vec3F64::new(0.0, 0.0, 16_777_215.25),
        };
        assert!(problem.in_front(&pose));
        assert!(matches!(
            problem.export(&pose),
            Err(PnPError::CheiralityCheckFailed)
        ));
    }

    #[test]
    fn the_iteration_cap_ends_the_solve_unconverged() {
        let (world, image, k, _) = scene(false);
        let capped = LMRefineParams {
            max_iterations: 1,
            ..LMRefineParams::default()
        };
        let result = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            &capped,
            false,
        )
        .unwrap();
        assert_eq!(result.num_iterations, Some(1));
        assert_eq!(result.converged, Some(false));
    }

    /// A start (Huber, the outlier) whose first damped step raises the cost by
    /// about 3 %, with `cost_tolerance` loose enough to stop on that step. The rule is
    /// the same at the default 1e-6; the loose tolerance makes the step visible.
    fn uphill_start() -> (Vec<Vec3AF32>, Vec<Vec2F32>, Mat3AF32, Pose, LMRefineParams) {
        let (world, image, k, _) = scene(true);
        let start = Pose {
            r: rotation([0.6, -0.1, 0.05]),
            t: Vec3F64::new(0.0, 0.0, 2.0),
        };
        let params = LMRefineParams {
            initial_lambda: 1e3,
            cost_tolerance: 0.05,
            ..params()
        };
        (world, image, k, start, params)
    }

    fn cost_at(world: &[Vec3AF32], image: &[Vec2F32], k: &Mat3AF32, pose: &Pose) -> f64 {
        let camera = SingleCamera {
            points: world,
            pixels: image,
            fx: k.x_axis().x as f64,
            fy: k.y_axis().y as f64,
            cx: k.z_axis().x as f64,
            cy: k.z_axis().y as f64,
        };
        let problem = Problem {
            data: &camera,
            kernel: kernel_from_params(&params()).unwrap(),
        };
        problem.cost(pose).unwrap()
    }

    /// The start cost and the cost of the refined pose, `monotone` as given.
    fn refined_cost(monotone: bool) -> (f64, f64) {
        let (world, image, k, start, params) = uphill_start();
        let refined = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &start.r.as_mat3af32(),
            &start.t.as_vec3af32(),
            &params,
            monotone,
        )
        .unwrap();
        assert_eq!(refined.converged, Some(true));
        let pose = Pose {
            r: Mat3F64::from(refined.rotation),
            t: Vec3F64::from(refined.translation),
        };
        (
            cost_at(&world, &image, &k, &start),
            cost_at(&world, &image, &k, &pose),
        )
    }

    #[test]
    fn rejected_step_retries_at_the_same_pose_with_more_damping() -> Result<(), PnPError> {
        let (world, image, k, start, mut params) = uphill_start();
        params.cost_tolerance = 0.0;
        let solve = |params: &LMRefineParams| {
            refine_pose_lm_analytic(
                &world,
                &image,
                &k,
                &start.r.as_mat3af32(),
                &start.t.as_vec3af32(),
                params,
                true,
            )
        };
        // The first proposal is uphill. Retrying it must agree with starting
        // directly at the increased damping, including subsequent accepted steps.
        params.max_iterations = 5;
        let retried = solve(&params)?;
        params.initial_lambda *= LAMBDA_FACTOR as f32;
        params.max_iterations -= 1;
        let direct = solve(&params)?;
        assert_eq!(retried.rotation, direct.rotation);
        assert_eq!(retried.translation, direct.translation);
        assert_ne!(retried.translation, start.t.as_vec3af32());
        Ok(())
    }

    #[test]
    fn the_monotone_rule_refuses_an_uphill_step_inside_the_cost_tolerance() {
        let (start, refined) = refined_cost(true);
        assert!(refined <= start * (1.0 + 1e-6), "{start} -> {refined}");
    }

    #[test]
    fn without_the_monotone_rule_an_uphill_step_inside_the_cost_tolerance_is_kept() {
        let (start, refined) = refined_cost(false);
        let rise = refined / start - 1.0;
        assert!((0.01..0.05).contains(&rise), "{start} -> {refined}");
    }

    /// The `to_bits` of the refined rotation (column-major) and translation.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    fn output_bits(outlier: bool, params: &LMRefineParams) -> ([u32; 9], [u32; 3]) {
        let (world, image, k, _) = scene(outlier);
        let refined = refine_pose_lm_analytic(
            &world,
            &image,
            &k,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            params,
            false,
        )
        .unwrap();
        (
            refined.rotation.to_cols_array().map(f32::to_bits),
            refined.translation.to_array().map(f32::to_bits),
        )
    }

    /// Pins the refined pose bit for bit, so a change to the arithmetic (such as
    /// where the points are converted to `f64`) cannot move it silently.
    /// Captured on x86_64 Linux (glibc libm). The f32 cast absorbs most f64
    /// last-ulp differences in `sin`/`cos`, but another libm (aarch64, a newer
    /// glibc) can still flip a bit, so it runs only on the capture platform;
    /// the tolerance tests cover the others.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn output_bits_are_pinned() {
        assert_eq!(
            output_bits(false, &LMRefineParams::default()),
            (
                [
                    0x3f7fdf3c, 0x3c1ee317, 0x3cf68591, 0xbc28b761, 0x3f7fef9e, 0x3ca292b4,
                    0xbcf4e22f, 0xbca507c6, 0x3f7fd568,
                ],
                [0x3d4cccc9, 0xbca3d711, 0x3dcccccf],
            )
        );
        assert_eq!(
            output_bits(true, &params()),
            (
                [
                    0x3f7fdfce, 0x3c1a3dd9, 0x3cf4e252, 0xbc23d81d, 0x3f7ff03d, 0x3c9fe3e1,
                    0xbcf351e8, 0xbca242b1, 0x3f7fd639,
                ],
                [0x3d4cf2f1, 0xbca9563d, 0x3dc9cda7],
            )
        );
    }

    #[test]
    fn refinement_honors_step_tolerance() {
        let k = Mat3AF32::from_cols(
            Vec3AF32::new(450.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 450.0, 0.0),
            Vec3AF32::new(320.0, 240.0, 1.0),
        );

        let world = [
            Vec3AF32::new(-0.5, -0.4, 2.0),
            Vec3AF32::new(0.6, -0.3, 2.5),
            Vec3AF32::new(0.1, 0.5, 3.0),
            Vec3AF32::new(-0.3, 0.2, 1.5),
        ];

        let image: Vec<Vec2F32> = world
            .iter()
            .map(|p| Vec2F32::new(450.0 * p.x / p.z + 320.0, 450.0 * p.y / p.z + 240.0))
            .collect();

        let start = Vec3AF32::new(0.05, -0.02, 0.1);

        let tight = LMRefineParams::default()
            .with_max_iterations(1)
            .with_gradient_tolerance(0.0)
            .with_cost_tolerance(0.0)
            .with_step_tolerance(1e-12);

        let loose = tight.clone().with_step_tolerance(1.0);

        for analytic in [false, true] {
            let solve = |params: &LMRefineParams| {
                if analytic {
                    refine_pose_lm_analytic(
                        &world,
                        &image,
                        &k,
                        &Mat3AF32::IDENTITY,
                        &start,
                        params,
                        true,
                    )
                } else {
                    crate::pnp::refine_pose_lm(
                        &world,
                        &image,
                        &k,
                        &Mat3AF32::IDENTITY,
                        &start,
                        None,
                        params,
                    )
                }
                .unwrap()
            };

            let stopped = solve(&loose);
            let progressed = solve(&tight);

            assert_eq!(stopped.converged, Some(true), "analytic={analytic}");
            assert_eq!(progressed.converged, Some(false), "analytic={analytic}");

            assert!(
                (stopped.translation - start).length() < 1e-6,
                "analytic={analytic}"
            );

            assert!(
                progressed.translation.length() < start.length(),
                "analytic={analytic}"
            );
        }
    }

    fn rig_camera() -> PinholeCamera {
        PinholeCamera {
            fx: 450.0,
            fy: 450.0,
            cx: 376.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    /// The single-camera inputs as rig observations, widened to `f64` exactly.
    fn as_rig<'a>(
        world: &[Vec3AF32],
        image: &[Vec2F32],
        camera: &'a PinholeCamera,
    ) -> Vec<RigObservation<'a>> {
        world
            .iter()
            .zip(image)
            .map(|(p, uv)| RigObservation {
                point_world: Vec3F64::from(*p),
                pixel: [f64::from(uv.x), f64::from(uv.y)],
                camera,
                camera_from_primary: None,
            })
            .collect()
    }

    /// `scene` with deterministic sub-pixel noise on every pixel.
    fn noisy_scene(outlier: bool) -> (Vec<Vec3AF32>, Vec<Vec2F32>, Mat3AF32) {
        let (world, mut image, k, _) = scene(outlier);
        for (i, uv) in image.iter_mut().enumerate() {
            uv.x += ((i * 7919) % 13) as f32 * 0.1 - 0.6;
            uv.y += ((i * 104_729) % 11) as f32 * 0.1 - 0.5;
        }
        (world, image, k)
    }

    #[test]
    fn the_rig_jacobian_matches_central_differences() {
        let pose = Pose {
            r: rotation([0.3, -0.2, 0.1]),
            t: Vec3F64::new(0.2, -0.1, 0.5),
        };
        let point = Vec3F64::new(0.4, -0.3, 2.0);
        for extrinsic in [
            Pose {
                r: rotation([0.0, 1.2, 0.0]),
                t: Vec3F64::new(-0.11, 0.0, 0.3),
            },
            Pose {
                r: rotation([-0.4, 0.2, 0.7]),
                t: Vec3F64::new(0.05, 0.2, -0.1),
            },
        ] {
            let observation = Observation {
                point,
                uv: [0.0; 2],
                fx: 450.0,
                fy: 440.0,
                cx: 0.0,
                cy: 0.0,
                camera_from_primary: Some(extrinsic),
            };
            let pixel = |pose: &Pose| {
                let pc = observation.in_camera(pose);
                [450.0 * pc.x / pc.z, 440.0 * pc.y / pc.z]
            };
            let point_rows = observation.point_jacobian(observation.in_camera(&pose));
            let jacobian = pose_jacobian_rows(&pose.r, point, point_rows);
            for k in 0..6 {
                let mut d = Vec6F64::zeros();
                d[k] = 1e-6;
                let plus = pixel(&pose.right_update(&d));
                d[k] = -1e-6;
                let minus = pixel(&pose.right_update(&d));
                for row in 0..2 {
                    let numeric = (plus[row] - minus[row]) / 2e-6;
                    let analytic = jacobian[row][k];
                    assert!(
                        (numeric - analytic).abs() < 1e-6 * (1.0 + analytic.abs()),
                        "J[{row}][{k}] {analytic} vs {numeric}"
                    );
                }
            }
        }
    }

    /// The `to_bits` of a rotation (column-major) and a translation.
    fn pose_bits(rotation: Mat3AF32, translation: Vec3AF32) -> ([u32; 9], [u32; 3]) {
        (
            rotation.to_cols_array().map(f32::to_bits),
            translation.to_array().map(f32::to_bits),
        )
    }

    #[test]
    fn a_one_camera_rig_is_bit_identical_to_the_single_camera_refine() -> Result<(), PnPError> {
        let camera = rig_camera();
        for outlier in [false, true] {
            let (world, image, k) = noisy_scene(outlier);
            let observations = as_rig(&world, &image, &camera);
            for params in [LMRefineParams::default(), params()] {
                for monotone in [false, true] {
                    let mono = refine_pose_lm_analytic(
                        &world,
                        &image,
                        &k,
                        &Mat3AF32::IDENTITY,
                        &Vec3AF32::ZERO,
                        &params,
                        monotone,
                    )?;
                    let rig = refine_rig_pose_lm_analytic(
                        &observations,
                        &Pose3d::IDENTITY,
                        &params,
                        monotone,
                    )?;
                    let case = format!(
                        "outlier {outlier}, {:?}, monotone {monotone}",
                        params.robust
                    );
                    assert_eq!(
                        pose_bits(
                            rig.pose.rotation.as_mat3af32(),
                            rig.pose.translation.as_vec3af32()
                        ),
                        pose_bits(mono.rotation, mono.translation),
                        "{case}"
                    );
                    assert_eq!(Some(rig.num_iterations), mono.num_iterations, "{case}");
                    assert_eq!(Some(rig.converged), mono.converged, "{case}");
                }
            }
        }
        Ok(())
    }

    /// From a start that is not the identity the two entry points project the start
    /// rotation in different precisions, so they agree to `f32` rounding.
    #[test]
    fn a_one_camera_rig_agrees_with_the_single_camera_refine_from_any_start() -> Result<(), PnPError>
    {
        let camera = rig_camera();
        let (world, image, k) = noisy_scene(true);
        let observations = as_rig(&world, &image, &camera);
        for w in [[0.0, 2f64.to_radians(), 0.0], [0.03, -0.12, 0.05]] {
            let (r, t) = (rotation(w).as_mat3af32(), Vec3AF32::new(0.1, -0.05, 0.2));
            let mono = refine_pose_lm_analytic(&world, &image, &k, &r, &t, &params(), true)?;
            let start = Pose3d::new(Mat3F64::from(r), Vec3F64::from(t));
            let rig = refine_rig_pose_lm_analytic(&observations, &start, &params(), true)?;
            let rotation_error = SO3F64::from_matrix(
                &(rig.pose.rotation * Mat3F64::from(mono.rotation).transpose()),
            )
            .log()
            .length();
            let translation_error =
                (rig.pose.translation - Vec3F64::from(mono.translation)).length();
            assert!(rotation_error < 1e-6, "{w:?}: {rotation_error:e} rad");
            assert!(translation_error < 1e-6, "{w:?}: {translation_error:e}");
        }
        Ok(())
    }

    /// Below the entry points the solve is one function: from the same `f64` start,
    /// any start, both inputs give the same pose bits.
    #[test]
    fn the_shared_solve_is_bit_identical_for_both_inputs() -> Result<(), PnPError> {
        let camera = rig_camera();
        let (world, image, k) = noisy_scene(true);
        let observations = as_rig(&world, &image, &camera);
        let single = SingleCamera {
            points: &world,
            pixels: &image,
            fx: f64::from(k.x_axis().x),
            fy: f64::from(k.y_axis().y),
            cx: f64::from(k.z_axis().x),
            cy: f64::from(k.z_axis().y),
        };
        let kernel = kernel_or_error(&params())?;
        let start = Pose {
            r: rotation([0.03, -0.12, 0.05]),
            t: Vec3F64::new(0.1, -0.05, 0.2),
        };
        let bits = |(pose, iterations, converged): (Pose, usize, bool)| {
            (
                pose.r.to_cols_array().map(f64::to_bits),
                pose.t.to_array().map(f64::to_bits),
                iterations,
                converged,
            )
        };
        let mono = Problem {
            data: &single,
            kernel,
        }
        .solve(start, &params(), false)?;
        let rig = Problem {
            data: observations.as_slice(),
            kernel,
        }
        .solve(start, &params(), false)?;
        assert_eq!(bits(rig), bits(mono));
        Ok(())
    }

    /// Two cameras of one rig, the second turned 70° to the side and 11 cm away: the
    /// rig scene, start and tolerances of the tracker's rig PnP test.
    #[test]
    fn recovers_the_rig_pose_from_both_cameras() -> Result<(), PnPError> {
        let camera = PinholeCamera {
            fx: 240.0,
            fy: 240.0,
            cx: 320.0,
            ..rig_camera()
        };
        let yaw = |deg: f64| rotation([0.0, deg.to_radians(), 0.0]);
        let camera1_from_primary = Pose3d::new(yaw(70.0), Vec3F64::new(0.11, 0.0, 0.0)).inverse();
        let truth = Pose3d::new(yaw(5.0), Vec3F64::new(0.2, -0.1, 0.3));
        let mut points = Vec::new();
        for i in 0..40 {
            let (x, y) = ((i % 8) as f64 * 0.5 - 2.0, (i / 8) as f64 * 0.4 - 1.0);
            points.push((Vec3F64::new(x, y, 5.0 + (i % 3) as f64), None));
            points.push((
                Vec3F64::new(6.0 + (i % 3) as f64, y, x),
                Some(&camera1_from_primary),
            ));
        }
        let size = kornia_image::ImageSize {
            width: 640,
            height: 480,
        };
        let observations: Vec<RigObservation> = points
            .iter()
            .filter_map(|(p_primary, extrinsic)| {
                let p_camera = extrinsic.map_or(*p_primary, |t| t.transform_point(p_primary));
                let pixel = camera.project_to_image(&p_camera, 0.1, size).ok()?;
                Some(RigObservation {
                    point_world: truth.inverse().transform_point(p_primary),
                    pixel: [pixel.x, pixel.y],
                    camera: &camera,
                    camera_from_primary: *extrinsic,
                })
            })
            .collect();
        let seen_by_camera1 = observations
            .iter()
            .filter(|o| o.camera_from_primary.is_some())
            .count();
        assert!(seen_by_camera1 > 0 && seen_by_camera1 < observations.len());
        let start = Pose3d::new(yaw(8.0), Vec3F64::new(0.25, -0.05, 0.2));
        let refined = refine_rig_pose_lm_analytic(&observations, &start, &params(), true)?;
        assert!(refined.converged);
        let pose = refined.pose;
        assert!((pose.translation - truth.translation).length() < 1e-6);
        let dr = SO3F64::from_matrix(&(pose.rotation * truth.rotation.transpose())).log();
        assert!(dr.length() < 1e-8, "{:e} rad", dr.length());
        Ok(())
    }

    /// A generalized camera: each observation has its own intrinsics.
    #[test]
    fn recovers_the_pose_with_different_intrinsics_per_observation() -> Result<(), PnPError> {
        let primary = rig_camera();
        let side = PinholeCamera {
            fx: 610.0,
            fy: 590.0,
            cx: 300.0,
            cy: 260.0,
            ..primary
        };
        let side_from_primary =
            Pose3d::new(rotation([0.0, 0.5, 0.0]), Vec3F64::new(-0.12, 0.0, 0.0));
        let truth = Pose3d::new(
            rotation([0.02, -0.03, 0.01]),
            Vec3F64::new(0.05, -0.02, 0.1),
        );
        let (world, _, _, _) = scene(false);
        let observations: Vec<RigObservation> = world
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let (camera, extrinsic) = if i % 2 == 0 {
                    (&primary, None)
                } else {
                    (&side, Some(&side_from_primary))
                };
                let point_world = Vec3F64::from(*p);
                let p_primary = truth.transform_point(&point_world);
                let pc = extrinsic.map_or(p_primary, |e| e.transform_point(&p_primary));
                RigObservation {
                    point_world,
                    pixel: [
                        camera.fx * pc.x / pc.z + camera.cx,
                        camera.fy * pc.y / pc.z + camera.cy,
                    ],
                    camera,
                    camera_from_primary: extrinsic,
                }
            })
            .collect();
        let start = Pose3d::new(rotation([0.05, 0.02, -0.04]), Vec3F64::new(0.1, 0.03, 0.0));
        let refined =
            refine_rig_pose_lm_analytic(&observations, &start, &LMRefineParams::default(), false)?;
        assert!(refined.converged);
        let pose = refined.pose;
        assert!((pose.translation - truth.translation).length() < 1e-6);
        let dr = SO3F64::from_matrix(&(pose.rotation * truth.rotation.transpose())).log();
        assert!(dr.length() < 1e-8, "{:e} rad", dr.length());
        Ok(())
    }

    /// `scene`'s points and truth on a two-camera rig: even observations in the primary
    /// camera, odd ones in a second camera turned 0.5 rad and 12 cm to the side. `offset`
    /// moves the pixels of the observations it returns `Some` for.
    fn two_camera_scene<'a>(
        camera: &'a PinholeCamera,
        side_from_primary: &'a Pose3d,
        offset: impl Fn(usize) -> Option<[f64; 2]>,
    ) -> (Vec<RigObservation<'a>>, Pose3d) {
        let (world, _, _, truth) = scene(false);
        let truth = Pose3d::new(truth.r, truth.t);
        let observations = world
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let extrinsic = (i % 2 == 1).then_some(side_from_primary);
                let point_world = Vec3F64::from(*p);
                let p_primary = truth.transform_point(&point_world);
                let pc = extrinsic.map_or(p_primary, |e| e.transform_point(&p_primary));
                let [du, dv] = offset(i).unwrap_or([0.0; 2]);
                RigObservation {
                    point_world,
                    pixel: [
                        camera.fx * pc.x / pc.z + camera.cx + du,
                        camera.fy * pc.y / pc.z + camera.cy + dv,
                    ],
                    camera,
                    camera_from_primary: extrinsic,
                }
            })
            .collect();
        (observations, truth)
    }

    fn tukey_params() -> LMRefineParams {
        LMRefineParams {
            robust: RobustKernelKind::Tukey,
            ..params()
        }
    }

    /// Tukey (5 px cutoff) on a two-camera rig with gross outliers in both cameras
    /// recovers the pose; L2 from the same start does not.
    #[test]
    fn tukey_recovers_the_rig_pose_with_outliers_in_both_cameras() -> Result<(), PnPError> {
        let camera = rig_camera();
        let side_from_primary =
            Pose3d::new(rotation([0.0, 0.5, 0.0]), Vec3F64::new(-0.12, 0.0, 0.0));
        let outliers = [4, 5, 22, 37];
        let (observations, truth) = two_camera_scene(&camera, &side_from_primary, |i| {
            outliers.contains(&i).then_some([40.0, -30.0])
        });
        assert!(outliers.iter().any(|i| i % 2 == 0) && outliers.iter().any(|i| i % 2 == 1));
        let start = Pose3d::new(
            rotation([0.003, -0.002, 0.001]) * truth.rotation,
            truth.translation + Vec3F64::new(0.004, -0.003, 0.002),
        );
        let pose_error = |pose: &Pose3d| {
            let dr = SO3F64::from_matrix(&(pose.rotation * truth.rotation.transpose())).log();
            (dr.length(), (pose.translation - truth.translation).length())
        };
        let params = tukey_params();
        let refined = refine_rig_pose_lm_analytic(&observations, &start, &params, true)?;
        assert!(refined.converged && refined.num_iterations > 1);
        let (dr, dt) = pose_error(&refined.pose);
        assert!(dr < 1e-8 && dt < 1e-6, "{dr:e} rad, {dt:e}");
        // At the refined pose the outliers, and only they, get zero Tukey weight.
        let pose = Pose {
            r: refined.pose.rotation,
            t: refined.pose.translation,
        };
        for (i, o) in observations.observations().enumerate() {
            let [ru, rv] = o.residual(o.in_camera(&pose));
            let weight = RobustKernelKind::Tukey.weight(ru * ru + rv * rv, 25.0);
            if outliers.contains(&i) {
                assert_eq!(weight, 0.0, "observation {i}");
            } else {
                assert!(weight > 0.999, "observation {i}: {weight}");
            }
        }
        let l2 =
            refine_rig_pose_lm_analytic(&observations, &start, &LMRefineParams::default(), true)?;
        let (_, dt) = pose_error(&l2.pose);
        assert!(dt > 1e-3, "L2 {dt:e}");
        Ok(())
    }

    /// Every pixel of both cameras 50 px off with every point in front: Tukey rejects all
    /// of them at the start pose, so the solve fails before its first iteration whatever
    /// `max_iterations` is.
    #[test]
    fn tukey_rejecting_every_rig_observation_is_a_refinement_failure() {
        let camera = rig_camera();
        let side_from_primary =
            Pose3d::new(rotation([0.0, 0.5, 0.0]), Vec3F64::new(-0.12, 0.0, 0.0));
        let (observations, truth) =
            two_camera_scene(&camera, &side_from_primary, |_| Some([50.0, 0.0]));
        let problem = Problem {
            data: observations.as_slice(),
            kernel: (RobustKernelKind::Tukey, 25.0),
        };
        let start = Pose {
            r: truth.rotation,
            t: truth.translation,
        };
        assert!(problem.in_front(&start));
        for max_iterations in [0, 10] {
            let params = tukey_params().with_max_iterations(max_iterations);
            let result = refine_rig_pose_lm_analytic(&observations, &truth, &params, false);
            assert!(
                matches!(&result, Err(PnPError::RefinementFailed(reason))
                    if reason == "Tukey rejected every correspondence"),
                "{max_iterations}: {result:?}"
            );
        }
    }

    #[test]
    fn invalid_rig_input_is_refused() {
        let camera = rig_camera();
        let (world, image, _, _) = scene(false);
        let observations = as_rig(&world, &image, &camera);
        let refine = |observations: &[RigObservation], start: &Pose3d, params: &LMRefineParams| {
            refine_rig_pose_lm_analytic(observations, start, params, false)
        };
        let start = Pose3d::IDENTITY;
        let invalid = |observations: &[RigObservation], start: &Pose3d| match refine(
            observations,
            start,
            &params(),
        ) {
            Err(PnPError::InvalidInput(message)) => message,
            other => format!("{other:?}"),
        };
        assert!(matches!(
            refine(&observations[..2], &start, &params()),
            Err(PnPError::InsufficientCorrespondences {
                required: 3,
                actual: 2
            })
        ));
        let broken = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.0, f64::NAN, 0.0));
        let nan_camera = PinholeCamera {
            cy: f64::NAN,
            ..camera
        };
        let mut bad = observations.clone();
        bad[3].point_world.z = f64::INFINITY;
        bad[4].camera = &nan_camera;
        bad[5].pixel[1] = f64::NAN;
        bad[6].camera_from_primary = Some(&broken);
        // A scaled rotation is not rigid.
        let scaled = Pose3d::new(Mat3F64::IDENTITY * 1.001, Vec3F64::ZERO);
        let mirrored = Pose3d::new(
            Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0)),
            Vec3F64::ZERO,
        );
        bad[7].camera_from_primary = Some(&scaled);
        bad[8].camera_from_primary = Some(&mirrored);
        let zero_fx = PinholeCamera { fx: 0.0, ..camera };
        let zero_fy = PinholeCamera { fy: 0.0, ..camera };
        bad[9].camera = &zero_fx;
        bad[10].camera = &zero_fy;
        // The first invalid observation is reported.
        for (first, message) in [
            (3, "observation 3: point_world is not finite"),
            (4, "observation 4: the intrinsics are not finite"),
            (5, "observation 5: pixel is not finite"),
            (
                6,
                "observation 6: camera_from_primary is not a finite rigid transform",
            ),
            (
                7,
                "observation 7: camera_from_primary is not a finite rigid transform",
            ),
            (
                8,
                "observation 8: camera_from_primary is not a finite rigid transform",
            ),
            (9, "observation 9: a focal length is zero"),
            (10, "observation 10: a focal length is zero"),
        ] {
            let mut tail = observations[..first].to_vec();
            tail.extend_from_slice(&bad[first..]);
            assert_eq!(invalid(&tail, &start), message);
        }
        assert_eq!(
            invalid(&observations, &broken),
            "the initial pose is not finite"
        );
        // Finite, but its quaternion overflows: without iterations the start would be returned.
        let huge = Pose3d::new(Mat3F64::IDENTITY * f64::MAX, Vec3F64::ZERO);
        assert!(matches!(
            refine(&observations, &huge, &params().with_max_iterations(0)),
            Err(PnPError::InvalidInput(m)) if m == "the initial rotation does not project onto SO(3)"
        ));
        let tukey = LMRefineParams {
            robust: RobustKernelKind::Tukey,
            robust_scale_sq: -1.0,
            ..params()
        };
        assert!(matches!(
            refine(&observations, &start, &tukey),
            Err(PnPError::InvalidInput(_))
        ));
        // Behind the primary camera at the start.
        let behind = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.0, 0.0, -10.0));
        assert!(matches!(
            refine(&observations, &behind, &params()),
            Err(PnPError::CheiralityCheckFailed)
        ));
    }
}
