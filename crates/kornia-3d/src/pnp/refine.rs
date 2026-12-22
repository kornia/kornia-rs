//! Levenberg-Marquardt pose refinement for PnP solutions.
//!
//! This module provides LM-based nonlinear refinement for camera pose estimates,
//! leveraging the optimization infrastructure from `kornia-algebra` using factor graph.

use crate::ransac::RobustKernelKind;
use kornia_algebra::optim::{CauchyLoss, HuberLoss, RobustLoss};
use kornia_algebra::optim::{
    Factor, FactorError, FactorResult, LevenbergMarquardt, LinearizationResult, Problem, Variable,
    VariableType,
};
use kornia_algebra::{
    Mat3AF32, Mat3F64, QuatF32, QuatF64, Vec2F32, Vec3AF32, Vec3F64, SE3F32, SO3F32,
};
use kornia_imgproc::calibration::{
    distortion::{distort_point_polynomial, PolynomialDistortion},
    CameraIntrinsic,
};
use std::sync::Arc;

use super::ops::vec3_is_finite;
use super::refine_analytic::{pinhole_point_jacobian, pose_jacobian_rows};
use super::{PnPError, PnPResult};

const MIN_Z_DEPTH: f64 = 1e-10;

/// Parameters controlling the LM pose refinement.
#[derive(Debug, Clone)]
pub struct LMRefineParams {
    /// Maximum number of LM iterations.
    pub max_iterations: usize,
    /// Convergence threshold on cost function change.
    pub cost_tolerance: f32,
    /// Convergence threshold on gradient norm.
    pub gradient_tolerance: f32,
    /// Initial damping factor (lambda).
    pub initial_lambda: f32,
    /// M-estimator kernel applied per-residual (pixel-space, unlike
    /// lightweight_vio's chi-square-whitened residuals — this crate's
    /// `ReprojectionFactor` residual is raw pixel error). `Identity`
    /// collapses to plain L2 (today's behavior, so this field is
    /// backward-compatible).
    pub robust: RobustKernelKind,
    /// Squared scale for `robust`; its square root is the linear delta fed
    /// to `HuberLoss::new`/`CauchyLoss::new`. Default `f32::INFINITY`
    /// collapses to L2 regardless of `robust`.
    pub robust_scale_sq: f32,
}

impl Default for LMRefineParams {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-6,
            initial_lambda: 1e-3,
            robust: RobustKernelKind::Identity,
            robust_scale_sq: f32::INFINITY,
        }
    }
}

impl LMRefineParams {
    /// Create default refinement parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set maximum iterations.
    pub fn with_max_iterations(self, max_iters: usize) -> Self {
        Self {
            max_iterations: max_iters,
            ..self
        }
    }

    /// Set cost tolerance.
    pub fn with_cost_tolerance(self, tol: f32) -> Self {
        Self {
            cost_tolerance: tol,
            ..self
        }
    }

    /// Set gradient tolerance.
    pub fn with_gradient_tolerance(self, tol: f32) -> Self {
        Self {
            gradient_tolerance: tol,
            ..self
        }
    }

    /// Set initial lambda.
    pub fn with_initial_lambda(self, lambda: f32) -> Self {
        Self {
            initial_lambda: lambda,
            ..self
        }
    }
}

/// A reprojection factor for PnP optimization.
///
/// This factor computes the residual between observed 2D image points and
/// the projection of 3D world points through the camera model.
///
/// Residual: `r = [u - u_hat, v - v_hat]`
/// where `(u_hat, v_hat) = project(R * P_world + t)`
pub struct ReprojectionFactor {
    /// 3D point in world coordinates.
    point_world: Vec3AF32,
    /// Observed 2D point in image coordinates.
    point_image: Vec2F32,
    /// Camera intrinsics
    k: CameraIntrinsic,
    /// Optional camera distortion model
    distortion: Option<PolynomialDistortion>,
    /// Optional robust loss applied to this observation's residual by the optimizer
    /// via 'Factor::get_loss'.
    loss: Option<Arc<dyn RobustLoss>>,
}

impl ReprojectionFactor {
    /// Create a new reprojection factor.
    ///
    /// # Arguments
    ///
    /// * `point_world` - 3D point in world coordinates
    /// * `point_image` - Observed 2D point in image coordinates
    /// * `k` - Camera intrinsic matrix
    /// * `distortion` - Optional camera distortion model
    pub fn new(
        point_world: Vec3AF32,
        point_image: Vec2F32,
        k: &Mat3AF32,
        distortion: Option<&PolynomialDistortion>,
    ) -> Self {
        Self {
            point_world,
            point_image,
            k: CameraIntrinsic {
                fx: f64::from(k.x_axis().x),
                fy: f64::from(k.y_axis().y),
                cx: f64::from(k.z_axis().x),
                cy: f64::from(k.z_axis().y),
            },
            distortion: distortion.copied(),
            loss: None,
        }
    }

    /// Attach a shared robust loss; called per-factor once `LMRefineParams`
    /// has been translated into a concrete `RobustLoss` impl.
    pub fn with_loss(mut self, loss: Option<Arc<dyn RobustLoss>>) -> Self {
        self.loss = loss;
        self
    }

    /// The pixel of a camera-frame point.
    fn project(&self, point_cam: Vec3F64) -> (f64, f64) {
        let u = self.k.fx * point_cam.x / point_cam.z + self.k.cx;
        let v = self.k.fy * point_cam.y / point_cam.z + self.k.cy;
        match &self.distortion {
            Some(d) => distort_point_polynomial(u, v, &self.k, d),
            None => (u, v),
        }
    }

    /// Derivatives of [`Self::project`] with respect to the camera-frame point, one row per pixel
    /// coordinate.
    fn point_jacobian(&self, point_cam: Vec3F64) -> [Vec3F64; 2] {
        let CameraIntrinsic { fx, fy, .. } = self.k;
        let Some(d) = &self.distortion else {
            return pinhole_point_jacobian(fx, fy, point_cam);
        };
        let [dx, dy] = pinhole_point_jacobian(1.0, 1.0, point_cam);
        let [[xx, xy], [yx, yy]] =
            distortion_jacobian(d, point_cam.x / point_cam.z, point_cam.y / point_cam.z);
        [(dx * xx + dy * xy) * fx, (dx * yx + dy * yy) * fy]
    }
}

/// Derivatives of the distorted point on the `z = 1` plane with respect to the undistorted one,
/// for the model of [`distort_point_polynomial`].
fn distortion_jacobian(d: &PolynomialDistortion, x: f64, y: f64) -> [[f64; 2]; 2] {
    let r2 = x * x + y * y;
    let num = 1.0 + r2 * (d.k1 + r2 * (d.k2 + r2 * d.k3));
    let den = 1.0 + r2 * (d.k4 + r2 * (d.k5 + r2 * d.k6));
    let radial = num / den;
    // Twice the derivative of `radial` in r²: d(radial)/dx = x · slope.
    let slope = 2.0
        * ((d.k1 + r2 * (2.0 * d.k2 + r2 * 3.0 * d.k3))
            - radial * (d.k4 + r2 * (2.0 * d.k5 + r2 * 3.0 * d.k6)))
        / den;
    let cross = x * y * slope + 2.0 * (d.p1 * x + d.p2 * y);
    [
        [
            radial + x * x * slope + 2.0 * d.p1 * y + 6.0 * d.p2 * x,
            cross,
        ],
        [
            cross,
            radial + y * y * slope + 6.0 * d.p1 * y + 2.0 * d.p2 * x,
        ],
    ]
}

impl Factor for ReprojectionFactor {
    fn linearize(
        &self,
        params: &[&[f32]],
        compute_jacobian: bool,
    ) -> FactorResult<LinearizationResult> {
        if params.len() != 1 {
            return Err(FactorError::DimensionMismatch {
                expected: 1,
                actual: params.len(),
            });
        }

        let pose_params = params[0];
        if pose_params.len() < 7 {
            return Err(FactorError::DimensionMismatch {
                expected: 7,
                actual: pose_params.len(),
            });
        }

        // [qw, qx, qy, qz, tx, ty, tz]. In f64, so that rounding of the projection does not hide
        // the small cost changes near the solution.
        let [qw, qx, qy, qz, tx, ty, tz] = std::array::from_fn(|i| f64::from(pose_params[i]));
        let rotation = Mat3F64::from_quat(QuatF64::from_xyzw(qx, qy, qz, qw).normalize());
        let point_world = Vec3F64::from(self.point_world);
        let point_cam = rotation * point_world + Vec3F64::new(tx, ty, tz);
        if point_cam.z < MIN_Z_DEPTH {
            return Err(FactorError::InvalidParameters(
                "Point behind or too close to camera".to_string(),
            ));
        }

        // Residual: predicted - observed (convention for minimization)
        let (u_hat, v_hat) = self.project(point_cam);
        let residual = vec![
            (u_hat - f64::from(self.point_image.x)) as f32,
            (v_hat - f64::from(self.point_image.y)) as f32,
        ];

        // Closed form: a finite-difference step fits either the near points or the far ones.
        let jacobian = compute_jacobian.then(|| {
            pose_jacobian_rows(&rotation, point_world, self.point_jacobian(point_cam))
                .iter()
                .flatten()
                .map(|&v| v as f32)
                .collect()
        });

        Ok(LinearizationResult::new(residual, jacobian, 6))
    }

    fn get_loss(&self) -> Option<&dyn RobustLoss> {
        self.loss.as_deref()
    }

    fn residual_dim(&self) -> usize {
        2
    }

    fn num_variables(&self) -> usize {
        1
    }

    fn variable_local_dim(&self, _idx: usize) -> usize {
        6 // SE3 local tangent dimension
    }
}

/// Translate `LMRefineParams::robust`/`robust_scale_sq` into a concrete
/// `RobustLoss` shared across all reprojection factors, or `None` for plain L2.
fn build_robust_loss(params: &LMRefineParams) -> Result<Option<Arc<dyn RobustLoss>>, PnPError> {
    if params.robust == RobustKernelKind::Identity || !params.robust_scale_sq.is_finite() {
        return Ok(None);
    }

    let delta = params.robust_scale_sq.sqrt();
    let loss: Arc<dyn RobustLoss> = match params.robust {
        RobustKernelKind::Identity => unreachable!("handled above"),
        RobustKernelKind::Huber => Arc::new(HuberLoss::new(delta).map_err(|e| {
            PnPError::SvdFailed(format!("Invalid Huber robust loss parameters: {e}"))
        })?),
        RobustKernelKind::Cauchy => Arc::new(CauchyLoss::new(delta).map_err(|e| {
            PnPError::SvdFailed(format!("Invalid Cauchy robust loss parameters: {e}"))
        })?),
        RobustKernelKind::Tukey => {
            return Err(PnPError::SvdFailed(
                "Tukey robust kernel is not supported for LM pose refinement".to_string(),
            ));
        }
    };

    Ok(Some(loss))
}

/// Number of points nearest the starting camera that set the work frame (the PnP minimum).
const NEAR_POINTS: usize = 3;

/// The world frame the solver works in: `x' = scale · (x − centre)`, with `centre` the per-axis
/// median of the [`NEAR_POINTS`] points nearest the starting camera and `scale` one over the
/// distance of the farthest of them.
///
/// Reprojection does not change when the world and the camera move together by a similarity, but
/// the `f32` solver does: with large coordinates its pose updates are lost in rounding. In this
/// frame the nearest points sit about 1 from the camera, so LM's fixed step tolerance stays far
/// below a pixel for them, however many far points there are; a few far outliers do not move the
/// frame. The centre is on the points, not on the camera: the pose update rotates about the frame
/// origin, and about the camera a small rotation and a sideways shift move a narrow view almost
/// the same way, so the `f32` normal equations cannot tell them apart.
struct WorkFrame {
    centre: Vec3AF32,
    scale: f32,
}

impl WorkFrame {
    /// The frame for the camera pose `(rotation, translation)` (world → camera).
    ///
    /// # Errors
    ///
    /// Returns [`PnPError::InvalidInput`] if a world point or the pose is not finite, or if the
    /// median distance of the points from the camera is zero (most points sit on the camera) or
    /// not finite.
    fn new(
        points_world: &[Vec3AF32],
        rotation: Mat3AF32,
        translation: Vec3AF32,
    ) -> Result<Self, PnPError> {
        if let Some(i) = points_world.iter().position(|&p| !vec3_is_finite(p)) {
            return Err(PnPError::InvalidInput(format!(
                "world point {i} is not finite"
            )));
        }
        if !(rotation.is_finite() && vec3_is_finite(translation)) {
            return Err(PnPError::InvalidInput(
                "the initial pose is not finite".to_string(),
            ));
        }
        let camera = -(rotation.transpose() * translation);
        let distance = |p: &Vec3AF32| (*p - camera).length();
        // One buffer for the four medians.
        let mut values: Vec<f32> = points_world.iter().map(distance).collect();
        let median_distance = median(&mut values);
        let median_scale = 1.0 / median_distance;
        if !(median_scale.is_finite() && median_scale > 0.0) {
            return Err(PnPError::InvalidInput(
                "the median distance of the points from the initial camera is zero or not finite"
                    .to_string(),
            ));
        }
        // The points nearest the camera set the frame: a point's pixel moves with the pose in
        // proportion to one over its distance, so they decide which steps matter. Three, the PnP
        // minimum, so one or two stray points at the camera do not.
        let near_distance = *values
            .select_nth_unstable_by(NEAR_POINTS - 1, f32::total_cmp)
            .1;
        let near_scale = 1.0 / near_distance;
        let (scale, near_distance) = if near_scale.is_finite() && near_scale > 0.0 {
            (near_scale, near_distance)
        } else {
            (median_scale, median_distance)
        };
        // `<=` keeps the point at that distance itself, so the near set is never empty.
        let mut near_median = |axis: fn(&Vec3AF32) -> f32| {
            values.clear();
            values.extend(
                points_world
                    .iter()
                    .filter(|p| distance(p) <= near_distance)
                    .map(axis),
            );
            median(&mut values)
        };
        let centre = Vec3AF32::new(
            near_median(|p| p.x),
            near_median(|p| p.y),
            near_median(|p| p.z),
        );
        Ok(Self { centre, scale })
    }

    /// A world point in this frame.
    fn point(&self, p: Vec3AF32) -> Vec3AF32 {
        (p - self.centre) * self.scale
    }

    /// The translation of a world → camera pose with this rotation, in this frame.
    fn translation_in(&self, rotation: Mat3AF32, translation: Vec3AF32) -> Vec3AF32 {
        (translation + rotation * self.centre) * self.scale
    }

    /// The translation of a pose in this frame, back in the world frame.
    fn translation_out(&self, rotation: Mat3AF32, translation: Vec3AF32) -> Vec3AF32 {
        // In f64, so the result is rounded to f32 once rather than after each large term.
        let t = Vec3F64::from(translation) / f64::from(self.scale)
            - Mat3F64::from(rotation) * Vec3F64::from(self.centre);
        t.as_vec3af32()
    }
}

/// The median of `values` (the upper one for an even count), reordering them. `values` must not
/// be empty.
fn median(values: &mut [f32]) -> f32 {
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// Refine a PnP pose estimate using Levenberg-Marquardt optimization.
///
/// This function takes an initial pose estimate (typically from EPnP or similar)
/// and refines it by minimizing the reprojection error across all correspondences.
///
/// The solver works in a frame centred on the points nearest the initial camera and scaled by their
/// distance from that camera, so large world coordinates (points far from the origin, a far camera,
/// or millimetre units) do not break its `f32` steps. The returned pose is in the original world
/// frame. The LM settings that depend on the pose units (`initial_lambda`, `gradient_tolerance`)
/// act in that frame.
///
/// # Arguments
///
/// * `points_world` - 3D points in world coordinates
/// * `points_image` - Corresponding 2D points in image coordinates
/// * `k` - Camera intrinsic matrix
/// * `initial_rotation` - Initial rotation estimate
/// * `initial_translation` - Initial translation estimate
/// * `distortion` - Optional camera distortion model
/// * `params` - LM refinement parameters
///
/// # Returns
///
/// Refined `PnPResult` with updated rotation, translation, and convergence info.
///
/// # Errors
///
/// Returns [`PnPError::MismatchedArrayLengths`] if the slices differ in length,
/// [`PnPError::InsufficientCorrespondences`] for fewer than 3 points, [`PnPError::InvalidInput`]
/// if a world point or the initial pose is not finite or most points sit on the initial camera,
/// and [`PnPError::SvdFailed`] if the robust loss is invalid or not supported, or the
/// optimization fails.
pub fn refine_pose_lm(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
    initial_rotation: &Mat3AF32,
    initial_translation: &Vec3AF32,
    distortion: Option<&PolynomialDistortion>,
    params: &LMRefineParams,
) -> Result<PnPResult, PnPError> {
    let n = points_world.len();
    if n != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: n,
            right_name: "image points",
            right_len: points_image.len(),
        });
    }

    if n < 3 {
        return Err(PnPError::InsufficientCorrespondences {
            required: 3,
            actual: n,
        });
    }

    // Convert initial pose to SE3 and then to parameter array, in the work frame. The quaternion
    // is normalised so the frame uses the same rotation as the factors (they normalise it too).
    let initial_so3 = SO3F32::from_quaternion(SO3F32::from_matrix(initial_rotation).q.normalize());
    let start_rotation = initial_so3.matrix();
    let frame = WorkFrame::new(points_world, start_rotation, *initial_translation)?;
    let points_work: Vec<Vec3AF32> = points_world.iter().map(|&p| frame.point(p)).collect();
    let initial_se3 = SE3F32::new(
        initial_so3,
        frame.translation_in(start_rotation, *initial_translation),
    );
    let initial_params = initial_se3.to_params().to_vec();

    // Create optimization problem
    let mut problem = Problem::new();

    // Add SE3 pose variable (7 DOF: quaternion + translation)
    let pose_var = Variable {
        name: "pose".to_string(),
        var_type: VariableType::SE3,
        values: vec![0.0; 7],
    };
    problem
        .add_variable(pose_var, initial_params)
        .map_err(|e| PnPError::SvdFailed(format!("Failed to add variable: {}", e)))?;

    // Add reprojection factors for each correspondence
    let loss = build_robust_loss(params)?;
    for (pw, pi) in points_work.iter().zip(points_image.iter()) {
        let factor =
            Box::new(ReprojectionFactor::new(*pw, *pi, k, distortion).with_loss(loss.clone()));
        problem
            .add_factor(factor, vec!["pose".to_string()])
            .map_err(|e| PnPError::SvdFailed(format!("Failed to add factor: {}", e)))?;
    }

    // Configure and run LM optimizer
    let optimizer = LevenbergMarquardt {
        lambda_init: params.initial_lambda,
        lambda_max: 1e10,
        lambda_factor: 10.0,
        max_iterations: params.max_iterations,
        cost_tolerance: params.cost_tolerance,
        gradient_tolerance: params.gradient_tolerance,
    };

    let result = optimizer
        .optimize(&mut problem)
        .map_err(|e| PnPError::SvdFailed(format!("Optimization failed: {}", e)))?;

    // Extract refined pose
    let pose_values = problem
        .get_variables()
        .get("pose")
        .ok_or_else(|| PnPError::SvdFailed("Pose variable not found in result".to_string()))?
        .values
        .clone();

    // Normalize quaternion before creating SE3 (optimizer may have made it non-normalized)
    // pose_values is [qw, qx, qy, qz, tx, ty, tz] from to_params()
    let q = QuatF32::from_xyzw(
        pose_values[1],
        pose_values[2],
        pose_values[3],
        pose_values[0],
    );
    let q_normalized = q.normalize();
    let t = Vec3AF32::new(pose_values[4], pose_values[5], pose_values[6]);

    let refined_se3 = SE3F32::from_qxyz(q_normalized, t);
    let refined_rotation = refined_se3.r.matrix();
    let refined_rvec = refined_se3.r.log();

    let refined_translation = frame.translation_out(refined_rotation, refined_se3.t);

    // Compute final RMSE of the returned pose
    let rmse = compute_rmse(
        points_world,
        points_image,
        &refined_rotation,
        &refined_translation,
        k,
        distortion,
    )?;

    let converged = matches!(
        result.termination_reason,
        kornia_algebra::optim::TerminationReason::CostConverged
            | kornia_algebra::optim::TerminationReason::GradientConverged
    );

    Ok(PnPResult {
        rotation: refined_rotation,
        translation: refined_translation,
        rvec: refined_rvec,
        reproj_rmse: Some(rmse),
        num_iterations: Some(result.iterations),
        converged: Some(converged),
    })
}

/// Compute root-mean-square reprojection error, in `f64` so that large world coordinates add no
/// rounding of their own.
fn compute_rmse(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    rotation: &Mat3AF32,
    translation: &Vec3AF32,
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
) -> Result<f32, PnPError> {
    let fx = f64::from(k.x_axis().x);
    let fy = f64::from(k.y_axis().y);
    let cx = f64::from(k.z_axis().x);
    let cy = f64::from(k.z_axis().y);
    let rotation = Mat3F64::from(*rotation);
    let translation = Vec3F64::from(*translation);

    let mut sum_sq = 0.0f64;
    let mut valid_count = 0;

    // Prepare camera intrinsic for distortion if needed
    let cam_intr = if distortion.is_some() {
        Some(CameraIntrinsic { fx, fy, cx, cy })
    } else {
        None
    };

    for (pw, pi) in points_world.iter().zip(points_image.iter()) {
        let pc = rotation * Vec3F64::from(*pw) + translation;

        if pc.z <= 0.0 {
            continue;
        }

        let inv_z = 1.0 / pc.z;
        let u_undist = fx * pc.x * inv_z + cx;
        let v_undist = fy * pc.y * inv_z + cy;

        // Apply distortion if provided
        let (u_hat, v_hat) = if let (Some(d), Some(intr)) = (distortion, cam_intr.as_ref()) {
            distort_point_polynomial(u_undist, v_undist, intr, d)
        } else {
            (u_undist, v_undist)
        };

        let du = u_hat - f64::from(pi.x);
        let dv = v_hat - f64::from(pi.y);
        sum_sq += du * du + dv * dv;
        valid_count += 1;
    }

    if valid_count == 0 {
        return Err(PnPError::SvdFailed(
            "No valid points for RMSE computation".to_string(),
        ));
    }

    Ok((sum_sq / valid_count as f64).sqrt() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::CameraModel;
    use kornia_algebra::optim::Factor;
    use kornia_algebra::{Mat3F64, Vec3F64, SE3F64, SO3F64};

    fn k_default() -> Mat3AF32 {
        Mat3AF32::from_cols(
            Vec3AF32::new(800.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 800.0, 0.0),
            Vec3AF32::new(640.0, 480.0, 1.0),
        )
    }

    #[test]
    fn test_reprojection_factor_linearize() {
        let k = k_default();
        let point_world = Vec3AF32::new(0.0, 0.0, 1.0);
        let point_image = Vec2F32::new(640.0, 480.0);

        let factor = ReprojectionFactor::new(point_world, point_image, &k, None);
        let pose_params = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let params = vec![pose_params.as_slice()];

        let result = factor.linearize(&params, false).unwrap();
        assert_eq!(result.residual.len(), 2);
        assert!(result.residual[0].abs() < 1e-5);
        assert!(result.residual[1].abs() < 1e-5);
    }

    #[test]
    fn test_reprojection_factor_jacobian() {
        let k = k_default();
        let point_world = Vec3AF32::new(0.1, 0.1, 1.0);
        let point_image = Vec2F32::new(720.0, 560.0);

        let factor = ReprojectionFactor::new(point_world, point_image, &k, None);
        let pose_params = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let params = vec![pose_params.as_slice()];

        let result = factor.linearize(&params, true).unwrap();
        let jacobian = result.jacobian.unwrap();

        assert_eq!(jacobian.len(), 12); // 2 residuals x 6 tangent dimensions
        assert!(jacobian.iter().all(|x| x.is_finite()));
        let jacobian_norm: f32 = jacobian.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(jacobian_norm > 1e-6);
    }

    /// The Jacobian against `f64` central differences of an independent projection, with and
    /// without distortion, down to a point 1 mm from the camera.
    #[test]
    fn the_jacobian_matches_central_differences() {
        let k = Mat3AF32::from_cols(
            Vec3AF32::new(800.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 700.0, 0.0),
            Vec3AF32::new(640.0, 480.0, 1.0),
        );
        let intrinsic = CameraIntrinsic {
            fx: 800.0,
            fy: 700.0,
            cx: 640.0,
            cy: 480.0,
        };
        let lens = PolynomialDistortion {
            k1: -0.2,
            k2: 0.05,
            k3: 0.02,
            k4: 0.03,
            k5: -0.01,
            k6: 0.004,
            p1: 0.003,
            p2: -0.002,
        };
        let q = QuatF32::from_xyzw(0.1, -0.2, 0.3, 0.9).normalize();
        let t = Vec3AF32::new(0.2, -0.1, 0.5);
        let params = SE3F32::from_qxyz(q, t).to_params();
        let pose = SE3F64::from_qxyz(
            QuatF64::from_xyzw(q.x.into(), q.y.into(), q.z.into(), q.w.into()).normalize(),
            t.into(),
        );
        for depth in [1e-3, 1.0, 100.0] {
            let point_cam = Vec3F64::new(0.3, -0.4, 1.0) * depth;
            let point = (pose.inverse() * point_cam).as_vec3af32();
            for distortion in [None, Some(&lens)] {
                let pixel = |step: [f64; 6]| {
                    let [vx, vy, vz, wx, wy, wz] = step;
                    let step = SE3F64::exp(Vec3F64::new(vx, vy, vz), Vec3F64::new(wx, wy, wz));
                    let pc = pose * step * Vec3F64::from(point);
                    let (u, v) = (800.0 * pc.x / pc.z + 640.0, 700.0 * pc.y / pc.z + 480.0);
                    distortion.map_or((u, v), |d| distort_point_polynomial(u, v, &intrinsic, d))
                };
                let jacobian =
                    ReprojectionFactor::new(point, Vec2F32::new(0.0, 0.0), &k, distortion)
                        .linearize(&[&params[..]], true)
                        .unwrap()
                        .jacobian
                        .unwrap();
                let h = 1e-5 * depth.min(1.0);
                for i in 0..6 {
                    let at = |s| pixel(std::array::from_fn(|j| if i == j { s } else { 0.0 }));
                    let (plus, minus) = (at(h), at(-h));
                    for (got, want) in [
                        (jacobian[i], (plus.0 - minus.0) / (2.0 * h)),
                        (jacobian[6 + i], (plus.1 - minus.1) / (2.0 * h)),
                    ] {
                        assert!(
                            (f64::from(got) - want).abs() < 1e-5 * 800.0 / depth,
                            "depth {depth}, column {i}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// Many noisy points, and a few with one more point 1/500 as far from the camera: a solved pose
    /// must report convergence, not run out of damping. For a point closer than that, the `f32`
    /// resolution of the pose itself is a visible part of a pixel.
    #[test]
    fn noisy_scenes_converge() -> Result<(), PnPError> {
        for (n, sigma, stray) in [
            (500, 3.0, false),
            (1000, 1.0, false),
            (1000, 3.0, false),
            (50, 1.0, true),
        ] {
            let mut unconverged = Vec::new();
            for seed in 0..50 {
                let scene = crate::ba::tests::noisy_pose_scene(n, sigma, seed);
                let mut world: Vec<_> = scene.points.iter().map(|p| p.as_vec3af32()).collect();
                let mut image: Vec<_> = scene
                    .pixels
                    .iter()
                    .map(|p| Vec2F32::new(p[0], p[1]))
                    .collect();
                let camera = &scene.camera;
                let mut start = scene.start;
                if stray {
                    // The near point allows only a small start error: 1/500 of the shift, no turn.
                    start.translation *= 2e-3;
                    start.rotation = Mat3F64::IDENTITY;
                    let point = Vec3F64::new(0.001, -0.0006, 0.006);
                    let pixel = camera.project(&point).unwrap();
                    world.push(point.as_vec3af32());
                    image.push(Vec2F32::new(pixel.x as f32, pixel.y as f32));
                }
                let result = refine_pose_lm(
                    &world,
                    &image,
                    &camera.intrinsic_matrix().as_mat3af32(),
                    &start.rotation.as_mat3af32(),
                    &start.translation.as_vec3af32(),
                    None,
                    &LMRefineParams::default(),
                )?;
                if result.converged != Some(true) {
                    unconverged.push(seed);
                }
            }
            assert!(
                unconverged.is_empty(),
                "{n} points, {sigma} px, stray {stray}: seeds {unconverged:?} did not converge"
            );
        }
        Ok(())
    }

    #[test]
    fn test_refine_pose_lm_convergence() -> Result<(), PnPError> {
        let points_world: [Vec3AF32; 6] = [
            Vec3AF32::new(0.0315, 0.03333, -0.10409),
            Vec3AF32::new(-0.0315, 0.03333, -0.10409),
            Vec3AF32::new(0.0, -0.00102, -0.12977),
            Vec3AF32::new(0.02646, -0.03167, -0.1053),
            Vec3AF32::new(-0.02646, -0.031667, -0.1053),
            Vec3AF32::new(0.0, 0.04515, -0.11033),
        ];

        let points_image: [Vec2F32; 6] = [
            Vec2F32::new(722.96466, 502.0828),
            Vec2F32::new(669.88837, 498.61877),
            Vec2F32::new(707.0025, 478.48975),
            Vec2F32::new(728.05634, 447.56918),
            Vec2F32::new(682.6069, 443.91776),
            Vec2F32::new(696.4414, 511.96442),
        ];

        let k = k_default();
        let initial_rotation = Mat3AF32::IDENTITY;
        let initial_translation = Vec3AF32::new(0.0, 0.0, 1.0);

        let params = LMRefineParams::default();
        let result = refine_pose_lm(
            &points_world,
            &points_image,
            &k,
            &initial_rotation,
            &initial_translation,
            None,
            &params,
        )?;

        assert!(result.converged.is_some());
        assert!(result.reproj_rmse.is_some());
        assert!(result.num_iterations.is_some());
        assert!(result.reproj_rmse.unwrap().is_finite());
        assert!(result.num_iterations.unwrap() > 0);

        Ok(())
    }

    // TEMP verification test (Claude): checks that `robust: Huber` actually
    // suppresses a gross outlier's influence on the LM solve, vs. plain L2.
    // Not part of the requested scaffold — delete or keep at your discretion.
    #[test]
    fn temp_huber_suppresses_outlier_influence() -> Result<(), PnPError> {
        let points_world: [Vec3AF32; 6] = [
            Vec3AF32::new(0.0315, 0.03333, -0.10409),
            Vec3AF32::new(-0.0315, 0.03333, -0.10409),
            Vec3AF32::new(0.0, -0.00102, -0.12977),
            Vec3AF32::new(0.02646, -0.03167, -0.1053),
            Vec3AF32::new(-0.02646, -0.031667, -0.1053),
            Vec3AF32::new(0.0, 0.04515, -0.11033),
        ];
        let points_image: [Vec2F32; 6] = [
            Vec2F32::new(722.96466, 502.0828),
            Vec2F32::new(669.88837, 498.61877),
            Vec2F32::new(707.0025, 478.48975),
            Vec2F32::new(728.05634, 447.56918),
            Vec2F32::new(682.6069, 443.91776),
            Vec2F32::new(696.4414, 511.96442),
        ];
        let k = k_default();
        let initial_rotation = Mat3AF32::IDENTITY;
        let initial_translation = Vec3AF32::new(0.0, 0.0, 1.0);

        // Baseline: LM on the 6 clean correspondences only.
        let clean = refine_pose_lm(
            &points_world,
            &points_image,
            &k,
            &initial_rotation,
            &initial_translation,
            None,
            &LMRefineParams::default(),
        )?;

        // Same 6 points plus one gross outlier (300px pixel error on an
        // otherwise-valid world point).
        let mut points_world_out = points_world.to_vec();
        let mut points_image_out = points_image.to_vec();
        points_world_out.push(points_world[0]);
        points_image_out.push(Vec2F32::new(
            points_image[0].x + 300.0,
            points_image[0].y - 300.0,
        ));

        let no_robust = refine_pose_lm(
            &points_world_out,
            &points_image_out,
            &k,
            &initial_rotation,
            &initial_translation,
            None,
            &LMRefineParams::default(),
        )?;

        let huber_params = LMRefineParams {
            robust: RobustKernelKind::Huber,
            robust_scale_sq: 25.0, // delta = 5px
            ..LMRefineParams::default()
        };
        let with_huber = refine_pose_lm(
            &points_world_out,
            &points_image_out,
            &k,
            &initial_rotation,
            &initial_translation,
            None,
            &huber_params,
        )?;

        // Score both outlier-contaminated solves against the CLEAN
        // correspondence set only, using the clean-only solve as ground
        // truth. A solve dragged toward the outlier will fit the clean data
        // worse than one that suppressed it.
        let rmse_no_robust_vs_clean = compute_rmse(
            &points_world,
            &points_image,
            &no_robust.rotation,
            &no_robust.translation,
            &k,
            None,
        )?;
        let rmse_huber_vs_clean = compute_rmse(
            &points_world,
            &points_image,
            &with_huber.rotation,
            &with_huber.translation,
            &k,
            None,
        )?;
        let rmse_clean_baseline = compute_rmse(
            &points_world,
            &points_image,
            &clean.rotation,
            &clean.translation,
            &k,
            None,
        )?;

        println!(
            "clean_baseline_rmse={rmse_clean_baseline:.4} \
             no_robust_vs_clean_rmse={rmse_no_robust_vs_clean:.4} \
             huber_vs_clean_rmse={rmse_huber_vs_clean:.4}"
        );

        // Huber should fit the clean data much closer to the outlier-free
        // baseline than plain L2 does.
        assert!(
            rmse_huber_vs_clean < rmse_no_robust_vs_clean,
            "Huber ({rmse_huber_vs_clean}) did not fit the clean set better than L2 ({rmse_no_robust_vs_clean})"
        );
        assert!(
            rmse_huber_vs_clean < 5.0,
            "Huber result ({rmse_huber_vs_clean}) still far from outlier-free baseline ({rmse_clean_baseline})"
        );

        Ok(())
    }

    #[test]
    fn test_refine_pose_lm_insufficient_correspondences() {
        let k = k_default();
        let points_world = vec![Vec3AF32::new(0.1, 0.0, 1.0)];
        let points_image = vec![Vec2F32::new(720.0, 480.0)];

        let result = refine_pose_lm(
            &points_world,
            &points_image,
            &k,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::new(0.0, 0.0, 1.0),
            None,
            &LMRefineParams::default(),
        );

        assert!(result.is_err());
        assert!(matches!(
            result,
            Err(PnPError::InsufficientCorrespondences { .. })
        ));
    }

    /// Point `i` (0..27) of the 3×3×3 grid filling [-1, 1]³.
    fn grid_point(i: u8) -> Vec3F64 {
        Vec3F64::new(
            f64::from(i % 3) - 1.0,
            f64::from(i / 3 % 3) - 1.0,
            f64::from(i / 9) - 1.0,
        )
    }

    /// A refined pose and its errors against the true pose.
    struct MovedSceneResult {
        pose: PnPResult,
        /// Rotation error in degrees.
        rotation_deg: f64,
        /// Camera-centre error relative to the depth.
        centre: f64,
        /// Reprojection RMSE of the returned pose.
        returned_rmse: f32,
        /// Reprojection RMSE of the true pose rounded to `f32`: no `f32` pose can do much better.
        floor_rmse: f32,
    }

    /// Refines a pose that starts 0.5° and 1% of the depth away from the truth. The scene is a
    /// 3×3×3 grid filling a cube of half-size `size`, seen from `depth` units, and the whole scene
    /// is moved `offset` units from the world origin. With `outlier`, one more point that far
    /// along the view is added at a wrong pixel, and a Cauchy loss is used.
    fn refine_moved_scene(
        offset: f64,
        depth: f64,
        size: f64,
        outlier: Option<f64>,
    ) -> Result<MovedSceneResult, PnPError> {
        let rotation = SO3F64::exp(Vec3F64::new(0.2, -0.4, 0.7)).matrix();
        let centre = Vec3F64::new(1.0, 0.5, 0.25).normalize() * offset;
        let translation = Vec3F64::new(0.0, 0.0, depth) - rotation * centre;
        let (mut world, mut image) = (Vec::new(), Vec::new());
        for i in 0..27u8 {
            let point = (centre + grid_point(i) * size).as_vec3af32();
            // Project the stored f32 point, so the data is exact for the true pose.
            let pc = rotation * Vec3F64::from(point) + translation;
            world.push(point);
            image.push(Vec2F32::new(
                (800.0 * pc.x / pc.z + 640.0) as f32,
                (800.0 * pc.y / pc.z + 480.0) as f32,
            ));
        }

        let camera_centre = -(rotation.transpose() * translation);
        let mut params = LMRefineParams::default();
        if let Some(distance) = outlier {
            let view = rotation.transpose() * Vec3F64::new(0.05, 0.02, 1.0).normalize();
            world.push((camera_centre + view * distance).as_vec3af32());
            image.push(Vec2F32::new(100.0, 100.0));
            params.robust = RobustKernelKind::Cauchy;
            params.robust_scale_sq = 4.0;
        }
        let start_rotation =
            SO3F64::exp(Vec3F64::new(0.0, 0.5f64.to_radians(), 0.0)).matrix() * rotation;
        let start_centre =
            camera_centre + Vec3F64::new(0.3, -0.5, 0.8).normalize() * (0.01 * depth);
        let start_translation = -(start_rotation * start_centre);

        let result = refine_pose_lm(
            &world,
            &image,
            &k_default(),
            &start_rotation.as_mat3af32(),
            &start_translation.as_vec3af32(),
            None,
            &params,
        )?;

        let estimate = Mat3F64::from(result.rotation);
        let rotation_error_deg = SO3F64::from_matrix(&(estimate.transpose() * rotation))
            .log()
            .length()
            .to_degrees();
        let estimated_centre = -(estimate.transpose() * Vec3F64::from(result.translation));
        let centre_error = (estimated_centre - camera_centre).length() / depth;
        let rmse_of =
            |r: &Mat3AF32, t: &Vec3AF32| compute_rmse(&world, &image, r, t, &k_default(), None);
        let returned_rmse = rmse_of(&result.rotation, &result.translation)?;
        let floor_rmse = rmse_of(&rotation.as_mat3af32(), &translation.as_vec3af32())?;
        Ok(MovedSceneResult {
            pose: result,
            rotation_deg: rotation_error_deg,
            centre: centre_error,
            returned_rmse,
            floor_rmse,
        })
    }

    /// The same scene and start, moved away from the world origin, seen from far away, or in
    /// millimetres. Large coordinates used to swallow the f32 pose update: of the 0.5° start error,
    /// 0.33° was left 100 m from the origin and almost all of it at 10 km. A very close scene must
    /// keep working.
    #[test]
    fn refinement_does_not_depend_on_the_world_origin_or_scale() -> Result<(), PnPError> {
        for (offset, depth, size) in [
            (0.0, 6.0, 1.0),
            (100.0, 6.0, 1.0),
            (1_000.0, 6.0, 1.0),
            (10_000.0, 6.0, 1.0),
            (0.0, 100.0, 10.0),
            (0.0, 300.0, 30.0),
            (10_000.0, 300.0, 30.0),
            (0.0, 6_000.0, 1_000.0),
            (0.0, 0.3, 0.05),
        ] {
            let MovedSceneResult {
                pose: result,
                rotation_deg,
                centre,
                returned_rmse,
                floor_rmse,
            } = refine_moved_scene(offset, depth, size, None)?;
            let scene = format!("scene {depth} away, {offset} from the origin");
            assert!(
                rotation_deg < 1e-3 && centre < 1e-3,
                "{scene}: {rotation_deg}°, centre off by {centre} of the depth"
            );
            assert_eq!(result.converged, Some(true), "{scene}");
            // The reported error is that of the returned pose, and the data is exact, so it is as
            // small as an f32 pose allows: within one f32 step of the translation, in pixels.
            assert_eq!(result.reproj_rmse, Some(returned_rmse), "{scene}");
            let f32_step_px =
                (800.0 * f64::from(f32::EPSILON) * Vec3F64::from(result.translation).length()
                    / depth) as f32;
            assert!(
                returned_rmse < floor_rmse + f32_step_px + 1e-2,
                "{scene}: RMSE {returned_rmse} px, true pose in f32 {floor_rmse} px"
            );
        }
        Ok(())
    }

    /// One gross outlier far behind the scene, with a robust loss: the frame must stay on the
    /// inliers. A mean centre followed the outlier and lost the pose from 10 km on.
    #[test]
    fn a_far_outlier_does_not_move_the_work_frame() -> Result<(), PnPError> {
        for distance in [1e4, 1e5, 1e6] {
            let MovedSceneResult {
                pose: result,
                rotation_deg,
                centre,
                ..
            } = refine_moved_scene(0.0, 6.0, 1.0, Some(distance))?;
            assert!(
                rotation_deg < 1e-2 && centre < 1e-3,
                "outlier {distance} m away: {rotation_deg}°, centre off by {centre} of the depth"
            );
            assert_eq!(result.converged, Some(true), "outlier {distance} m away");
        }
        Ok(())
    }

    /// Half of the points 1 m from the camera and half 500 m away, as in an outdoor view of the
    /// ground and far buildings. A frame centred on all the points sits among the far ones and
    /// costs the near ones their f32 precision; LM then stalls short of the pose.
    #[test]
    fn near_points_keep_their_precision_next_to_far_ones() -> Result<(), PnPError> {
        let rotation = SO3F64::exp(Vec3F64::new(0.2, -0.4, 0.7)).matrix();
        let camera_centre = Vec3F64::new(0.3, -0.2, 0.1);
        let translation = -(rotation * camera_centre);
        let (mut world, mut image) = (Vec::new(), Vec::new());
        for (depth, size) in [(1.0, 0.3), (500.0, 100.0)] {
            for i in 0..27u8 {
                let in_camera = grid_point(i) * size + Vec3F64::new(0.0, 0.0, depth);
                let point = (rotation.transpose() * (in_camera - translation)).as_vec3af32();
                let pc = rotation * Vec3F64::from(point) + translation;
                world.push(point);
                image.push(Vec2F32::new(
                    (800.0 * pc.x / pc.z + 640.0) as f32,
                    (800.0 * pc.y / pc.z + 480.0) as f32,
                ));
            }
        }
        let start_rotation =
            SO3F64::exp(Vec3F64::new(0.0, 0.5f64.to_radians(), 0.0)).matrix() * rotation;
        let start_centre = camera_centre + Vec3F64::new(0.6, -0.48, 0.64) * 0.01;
        let result = refine_pose_lm(
            &world,
            &image,
            &k_default(),
            &start_rotation.as_mat3af32(),
            &(-(start_rotation * start_centre)).as_vec3af32(),
            None,
            &LMRefineParams::default(),
        )?;
        let estimate = Mat3F64::from(result.rotation);
        let rotation_deg = SO3F64::from_matrix(&(estimate.transpose() * rotation))
            .log()
            .length()
            .to_degrees();
        let rmse = result.reproj_rmse.unwrap_or(f32::NAN);
        assert!(
            rotation_deg < 1e-3 && rmse < 1e-2,
            "{rotation_deg}°, RMSE {rmse} px"
        );
        Ok(())
    }

    /// Near points at 1 m and far ones from 1 km, with a start only 0.5 mm off: the frame must
    /// follow the near points, or LM's fixed step tolerance mistakes the needed step for
    /// convergence and returns the start. Half, and then only a fifth, of the points are near.
    #[test]
    fn a_small_start_error_next_to_far_points_is_corrected() -> Result<(), PnPError> {
        for depths in [&[1.0, 1000.0][..], &[1.0, 1000.0, 1200.0, 1400.0, 1600.0]] {
            let mut world = Vec::new();
            for &z in depths {
                for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    world.push(Vec3AF32::new(sx * 0.2 * z, sy * 0.2 * z, z));
                }
            }
            let image: Vec<Vec2F32> = world
                .iter()
                .map(|p| Vec2F32::new(800.0 * p.x / p.z + 640.0, 800.0 * p.y / p.z + 480.0))
                .collect();
            let result = refine_pose_lm(
                &world,
                &image,
                &k_default(),
                &Mat3AF32::IDENTITY,
                &Vec3AF32::new(0.0005, 0.0, 0.0),
                None,
                &LMRefineParams::default(),
            )?;
            let rmse = result.reproj_rmse.unwrap_or(f32::NAN);
            assert!(
                rmse < 1e-2,
                "{} points: RMSE {rmse} px after {:?} iterations",
                world.len(),
                result.num_iterations
            );
        }
        Ok(())
    }

    /// Points all at the same distance from the start camera: the near set used for the centre
    /// must still hold the third-nearest point, not be empty.
    #[test]
    fn points_at_one_distance_from_the_camera() -> Result<(), PnPError> {
        let world = [
            Vec3AF32::new(1.0, 0.0, 5.0),
            Vec3AF32::new(-1.0, 0.0, 5.0),
            Vec3AF32::new(0.0, 1.0, 5.0),
            Vec3AF32::new(0.0, -1.0, 5.0),
        ];
        let image: Vec<Vec2F32> = world
            .iter()
            .map(|p| Vec2F32::new(800.0 * p.x / p.z + 640.0, 800.0 * p.y / p.z + 480.0))
            .collect();
        let result = refine_pose_lm(
            &world,
            &image,
            &k_default(),
            &Mat3AF32::IDENTITY,
            &Vec3AF32::ZERO,
            None,
            &LMRefineParams::default(),
        )?;
        let rmse = result.reproj_rmse.unwrap_or(f32::NAN);
        assert!(rmse < 1e-3, "RMSE {rmse} px");
        Ok(())
    }

    /// The work frame must map the pose back to f32 rounding: with no LM iteration the start
    /// translation comes back, also 10 km from the origin and for a start rotation that is not quite
    /// orthonormal (the frame must use the normalised rotation the solver uses).
    #[test]
    fn zero_iterations_return_the_start_translation() -> Result<(), PnPError> {
        let rotation = SO3F64::exp(Vec3F64::new(0.2, -0.4, 0.7)).matrix();
        let centre = Vec3F64::new(1.0, 0.5, 0.25).normalize() * 10_000.0;
        let translation = Vec3F64::new(0.0, 0.0, 6.0) - rotation * centre;
        let world: Vec<Vec3AF32> = (0..27u8)
            .map(|i| (centre + grid_point(i)).as_vec3af32())
            .collect();
        // Without iterations only the start pose matters, not the pixels.
        let image = vec![Vec2F32::new(640.0, 480.0); world.len()];
        for stretch in [1.0, 1.01] {
            let start = Mat3F64::from_cols_array(&rotation.to_cols_array().map(|v| v * stretch));
            let result = refine_pose_lm(
                &world,
                &image,
                &k_default(),
                &start.as_mat3af32(),
                &translation.as_vec3af32(),
                None,
                &LMRefineParams::default().with_max_iterations(0),
            )?;
            // |t| is about 10 km, where f32 steps are 1 mm.
            let moved = (Vec3F64::from(result.translation) - translation).length();
            assert!(
                moved < 0.05,
                "stretch {stretch}: the translation moved by {moved} m"
            );
        }
        Ok(())
    }

    /// Input the work frame cannot be built from is an error: a non-finite world point, a
    /// non-finite start rotation or translation, or all or most points on the start camera.
    #[test]
    fn non_finite_or_degenerate_input_is_an_error() {
        let world: Vec<Vec3AF32> = (0..6)
            .map(|i| Vec3AF32::new(0.1 * i as f32, 0.05 * (i % 2) as f32, 5.0))
            .collect();
        let mut nan_point = world.clone();
        nan_point[2].x = f32::NAN;
        let mut inf_point = world.clone();
        inf_point[4].z = f32::INFINITY;
        let on_camera = vec![Vec3AF32::ZERO; world.len()];
        let mut most_on_camera = world.clone();
        most_on_camera[..4].fill(Vec3AF32::ZERO);
        let image = vec![Vec2F32::new(640.0, 480.0); world.len()];
        let no_distance =
            "the median distance of the points from the initial camera is zero or not finite";
        let mut nan_rotation = Mat3AF32::IDENTITY;
        nan_rotation.x_axis.y = f32::NAN;
        let (identity, zero) = (Mat3AF32::IDENTITY, Vec3AF32::ZERO);
        for (points, rotation, translation, reason) in [
            (&nan_point, identity, zero, "world point 2 is not finite"),
            (&inf_point, identity, zero, "world point 4 is not finite"),
            (&world, nan_rotation, zero, "the initial pose is not finite"),
            (
                &world,
                identity,
                Vec3AF32::new(f32::NAN, 0.0, 0.0),
                "the initial pose is not finite",
            ),
            (&on_camera, identity, zero, no_distance),
            (&most_on_camera, identity, zero, no_distance),
        ] {
            let result = refine_pose_lm(
                points,
                &image,
                &k_default(),
                &rotation,
                &translation,
                None,
                &LMRefineParams::default(),
            );
            assert!(
                matches!(&result, Err(PnPError::InvalidInput(r)) if r == reason),
                "{reason}: {result:?}"
            );
        }
    }
}
