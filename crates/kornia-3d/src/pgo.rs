//! SE(3) pose graph optimization.
//!
//! Each constraint is a [`RelPoseFactor`] linking two SE(3) pose variables
//! `T_a`, `T_b` (world→cam) with a measured relative transform
//! `T_ab_meas` (cam_a → cam_b). The 6-dimensional residual is
//!
//! ```text
//!     r = log(T_ab_meas⁻¹ · T_b · T_a⁻¹)
//! ```
//!
//! in `se(3)` tangent (right-perturbation convention, `[ρ; ω]` =
//! `[upsilon; omega]`).
//!
//! Jacobians are computed numerically (central differences in the SE(3)
//! tangent, evaluated via `SE3F32::retract`). For pose-graph problems the
//! residual evaluation is cheap and Jacobians end up well-conditioned —
//! analytical Jacobians (via the SE(3) adjoint) can be plugged in later
//! as an optimization.

use kornia_algebra::optim::{
    Factor, FactorError, FactorResult, LevenbergMarquardt, LinearizationResult, OptimizerError,
    Problem, ProblemError, RobustLoss, TerminationReason, Variable, VariableType,
};
use kornia_algebra::{QuatF64, Vec3AF32, Vec3F64, SE3F32, SO3F64};
use std::sync::Arc;
use thiserror::Error;

use crate::pose::Pose3d;

const NUM_JACOBIAN_EPS: f32 = 1e-3;
const MAX_ANCHOR_ROTATION_DEFECT: f64 = 1e-12;

/// Errors raised by [`pose_graph_optimize`].
#[derive(Debug, Error)]
pub enum PgoError {
    /// Problem setup error.
    #[error("Problem setup error: {0}")]
    Problem(#[from] ProblemError),
    /// Optimizer error.
    #[error("Optimizer error: {0}")]
    Optimizer(#[from] OptimizerError),
    /// Invalid input.
    #[error("Invalid input: {0}")]
    InvalidInput(String),
}

/// One pose graph edge.
pub struct PgoEdge {
    /// Index of pose A in the poses slice.
    pub pose_a: usize,
    /// Index of pose B in the poses slice.
    pub pose_b: usize,
    /// Measured relative transform `T_ab` taking cam_a's frame to cam_b's
    /// frame (i.e. `T_b · T_a⁻¹` if `T_a`, `T_b` are world→cam).
    pub t_ab_meas: SE3F32,
    /// Edge weight (multiplies the residual). Use 1.0 for sequential
    /// odometry edges and ≤1 for less-trusted loop edges.
    pub weight: f32,
}

/// Parameters for [`pose_graph_optimize`].
pub struct PgoParams {
    /// Maximum LM iterations.
    pub max_iterations: usize,
    /// Cost convergence tolerance.
    pub cost_tolerance: f32,
    /// Gradient convergence tolerance.
    pub gradient_tolerance: f32,
    /// Initial LM damping (λ).
    pub initial_lambda: f32,
}

impl Default for PgoParams {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-6,
            initial_lambda: 1e-3,
        }
    }
}

/// Result of [`pose_graph_optimize`].
pub struct PgoResult {
    /// Optimized poses (world→cam).
    pub poses: Vec<Pose3d>,
    /// LM iterations performed.
    pub iterations: usize,
    /// Whether the optimizer converged.
    pub converged: bool,
}

// ───── f32 ↔ f64 conversion helpers (shared shape with ba.rs) ─────────────

fn pose_to_se3_params(pose: &Pose3d) -> Vec<f32> {
    use kornia_algebra::{Mat3AF32, SO3F32};
    let r_f32 = Mat3AF32::from_cols(
        Vec3AF32::new(
            pose.rotation.col(0).x as f32,
            pose.rotation.col(0).y as f32,
            pose.rotation.col(0).z as f32,
        ),
        Vec3AF32::new(
            pose.rotation.col(1).x as f32,
            pose.rotation.col(1).y as f32,
            pose.rotation.col(1).z as f32,
        ),
        Vec3AF32::new(
            pose.rotation.col(2).x as f32,
            pose.rotation.col(2).y as f32,
            pose.rotation.col(2).z as f32,
        ),
    );
    let so3 = SO3F32::from_matrix(&r_f32);
    let se3 = SE3F32::new(
        so3,
        Vec3AF32::new(
            pose.translation.x as f32,
            pose.translation.y as f32,
            pose.translation.z as f32,
        ),
    );
    se3.to_params().to_vec()
}

/// Reconstruct a [`Pose3d`] in `f64` from `[qw, qx, qy, qz, tx, ty, tz]` `f32` parameters.
///
/// Rebuilds the rotation in `f64` from the normalized quaternion so composing
/// with a distant local reference frame avoids `O(1e-7 * ||t_ref||)`
/// orthogonality drift.
///
/// # Arguments
///
/// * `params` - Slice of 7 SE(3) parameters ordered `[qw, qx, qy, qz, tx, ty, tz]`.
///
/// # Returns
///
/// A rigid [`Pose3d`] in `f64` corresponding to `params`.
fn se3_params_to_pose(params: &[f32]) -> Pose3d {
    let q = QuatF64::from_xyzw(
        params[1] as f64,
        params[2] as f64,
        params[3] as f64,
        params[0] as f64,
    )
    .normalize();
    let r = SO3F64::new(q).matrix();
    let t = Vec3F64::new(params[4] as f64, params[5] as f64, params[6] as f64);
    Pose3d::new(r, t)
}

/// Project `pose` onto SO(3) when its rotation defect exceeds `MAX_ANCHOR_ROTATION_DEFECT`.
fn sanitized_pose(pose: &Pose3d) -> Pose3d {
    if pose.rotation_defect() > MAX_ANCHOR_ROTATION_DEFECT {
        pose.orthonormalized()
    } else {
        *pose
    }
}

/// Choose an orthonormal `f64` reference pose (preferring an active fixed
/// anchor, else any active pose) so SE(3) variables stay near the local origin.
fn select_reference_pose(
    poses: &[Pose3d],
    fixed_pose_indices: &[usize],
    pose_touched: &[bool],
) -> Pose3d {
    let anchor_idx = fixed_pose_indices
        .iter()
        .copied()
        .find(|&idx| idx < poses.len() && pose_touched[idx])
        .or_else(|| pose_touched.iter().position(|&touched| touched))
        .unwrap_or(0);
    sanitized_pose(&poses[anchor_idx])
}

// ───── Factor ─────────────────────────────────────────────────────────────

struct RelPoseFactor {
    t_ab_meas_inv: SE3F32,
    weight: f32,
    fixed_a: Option<[f32; 7]>,
    fixed_b: Option<[f32; 7]>,
    loss: Option<Arc<dyn RobustLoss>>,
}

impl RelPoseFactor {
    fn new(t_ab_meas: SE3F32, weight: f32) -> Self {
        Self {
            t_ab_meas_inv: t_ab_meas.inverse(),
            weight,
            fixed_a: None,
            fixed_b: None,
            loss: None,
        }
    }

    fn with_fixed_a(mut self, params: [f32; 7]) -> Self {
        self.fixed_a = Some(params);
        self
    }

    fn with_fixed_b(mut self, params: [f32; 7]) -> Self {
        self.fixed_b = Some(params);
        self
    }

    /// Compute the 6-d residual `weight · log(T_ab_meas⁻¹ · T_b · T_a⁻¹)`.
    fn residual_at(&self, params_a: &[f32], params_b: &[f32]) -> [f32; 6] {
        let t_a = SE3F32::from_params(params_a);
        let t_b = SE3F32::from_params(params_b);
        let t_err = self.t_ab_meas_inv * (t_b * t_a.inverse());
        let (rho, omega) = t_err.log();
        [
            self.weight * rho.x,
            self.weight * rho.y,
            self.weight * rho.z,
            self.weight * omega.x,
            self.weight * omega.y,
            self.weight * omega.z,
        ]
    }
}

impl Factor for RelPoseFactor {
    fn linearize(
        &self,
        params: &[&[f32]],
        compute_jacobian: bool,
    ) -> FactorResult<LinearizationResult> {
        // Resolve (params_a, params_b) accounting for fixed-pose variants.
        let (params_a, params_b, n_free): (&[f32], &[f32], usize) =
            match (&self.fixed_a, &self.fixed_b) {
                (None, None) => {
                    if params.len() != 2 {
                        return Err(FactorError::DimensionMismatch {
                            expected: 2,
                            actual: params.len(),
                        });
                    }
                    (params[0], params[1], 2)
                }
                (Some(fa), None) => {
                    if params.len() != 1 {
                        return Err(FactorError::DimensionMismatch {
                            expected: 1,
                            actual: params.len(),
                        });
                    }
                    (fa.as_slice(), params[0], 1)
                }
                (None, Some(fb)) => {
                    if params.len() != 1 {
                        return Err(FactorError::DimensionMismatch {
                            expected: 1,
                            actual: params.len(),
                        });
                    }
                    (params[0], fb.as_slice(), 1)
                }
                (Some(_), Some(_)) => {
                    // Both fixed → constant factor, contributes nothing.
                    return Err(FactorError::DimensionMismatch {
                        expected: 1,
                        actual: 0,
                    });
                }
            };

        let r0 = self.residual_at(params_a, params_b);
        let residual = r0.to_vec();

        if !compute_jacobian {
            return Ok(LinearizationResult::new(residual, None, n_free * 6));
        }

        // Numerical Jacobian: central differences in the SE(3) tangent of each
        // free variable. 6 deltas per free pose, 6-dim residual → 6 × (n_free*6).
        let mut jacobian = vec![0.0_f32; 6 * n_free * 6];

        let perturb_a = self.fixed_a.is_none();
        let perturb_b = self.fixed_b.is_none();

        let t_a_base = SE3F32::from_params(params_a);
        let t_b_base = SE3F32::from_params(params_b);
        let mut col_start_b = 0;

        if perturb_a {
            for j in 0..6 {
                let mut dp = [0.0_f32; 6];
                let mut dm = [0.0_f32; 6];
                dp[j] = NUM_JACOBIAN_EPS;
                dm[j] = -NUM_JACOBIAN_EPS;
                let pa_plus = t_a_base.retract(&dp).to_params();
                let pa_minus = t_a_base.retract(&dm).to_params();
                let rp = self.residual_at(&pa_plus, params_b);
                let rm = self.residual_at(&pa_minus, params_b);
                let inv = 1.0 / (2.0 * NUM_JACOBIAN_EPS);
                for i in 0..6 {
                    jacobian[i * (n_free * 6) + j] = (rp[i] - rm[i]) * inv;
                }
            }
            col_start_b = 6;
        }
        if perturb_b {
            for j in 0..6 {
                let mut dp = [0.0_f32; 6];
                let mut dm = [0.0_f32; 6];
                dp[j] = NUM_JACOBIAN_EPS;
                dm[j] = -NUM_JACOBIAN_EPS;
                let pb_plus = t_b_base.retract(&dp).to_params();
                let pb_minus = t_b_base.retract(&dm).to_params();
                let rp = self.residual_at(params_a, &pb_plus);
                let rm = self.residual_at(params_a, &pb_minus);
                let inv = 1.0 / (2.0 * NUM_JACOBIAN_EPS);
                for i in 0..6 {
                    jacobian[i * (n_free * 6) + col_start_b + j] = (rp[i] - rm[i]) * inv;
                }
            }
        }

        Ok(LinearizationResult::new(
            residual,
            Some(jacobian),
            n_free * 6,
        ))
    }

    fn residual_dim(&self) -> usize {
        6
    }

    fn num_variables(&self) -> usize {
        match (&self.fixed_a, &self.fixed_b) {
            (None, None) => 2,
            (Some(_), None) | (None, Some(_)) => 1,
            (Some(_), Some(_)) => 0,
        }
    }

    fn variable_local_dim(&self, _idx: usize) -> usize {
        6
    }

    fn get_loss(&self) -> Option<&dyn RobustLoss> {
        self.loss.as_deref()
    }
}

// ───── Driver ─────────────────────────────────────────────────────────────

/// Solve an SE(3) pose graph. Each edge contributes a 6-d residual
/// `weight · log(T_ab_meas⁻¹ · T_b · T_a⁻¹)`. Poses listed in
/// `fixed_pose_indices` are held constant (use this to anchor the graph;
/// `[0]` is typical).
///
/// Input poses are re-anchored into a local `f64` reference frame before
/// optimization (`T'_i = T_i · T_ref⁻¹`) and mapped back in `f64` afterward so
/// `f32` finite-difference tangent steps (`1e-3`) do not lose precision when
/// poses sit far from the world origin. Active poses (including fixed anchors)
/// whose [`Pose3d::rotation_defect`] exceeds `1e-12` are projected onto `SO(3)`
/// via [`Pose3d::orthonormalized`] so the solver frame and returned poses stay
/// rigid and consistent; untouched poses are returned unmodified.
///
/// # Arguments
///
/// * `poses` - Initial `f64` world-to-camera poses (`T_i`).
/// * `edges` - Relative pose constraints `(pose_a, pose_b, T_ab_meas, weight)`.
/// * `fixed_pose_indices` - Indices into `poses` held constant during LM.
/// * `params` - Levenberg-Marquardt iteration and tolerance settings.
///
/// # Returns
///
/// [`PgoResult`] with optimized `f64` world-to-camera poses, iteration count,
/// and convergence flag.
///
/// # Errors
///
/// Returns [`PgoError::InvalidInput`] if `poses` or `edges` is empty, or
/// [`PgoError::Problem`] / [`PgoError::Optimizer`] if LM setup or solving fails.
///
/// # Example
///
/// ```
/// use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
/// use kornia_3d::pose::Pose3d;
/// use kornia_algebra::{Mat3F64, Vec3AF32, Vec3F64, SE3F32, SO3F32};
///
/// let poses = vec![
///     Pose3d::IDENTITY,
///     Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-1.1, 0.0, 0.0)),
/// ];
/// let edges = vec![PgoEdge {
///     pose_a: 0,
///     pose_b: 1,
///     t_ab_meas: SE3F32::new(SO3F32::IDENTITY, Vec3AF32::new(-1.0, 0.0, 0.0)),
///     weight: 1.0,
/// }];
/// let res = pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default())?;
/// assert!(res.converged);
/// assert!((res.poses[1].translation.x + 1.0).abs() < 1e-4);
/// # Ok::<(), kornia_3d::pgo::PgoError>(())
/// ```
pub fn pose_graph_optimize(
    poses: &[Pose3d],
    edges: &[PgoEdge],
    fixed_pose_indices: &[usize],
    params: &PgoParams,
) -> Result<PgoResult, PgoError> {
    if poses.is_empty() {
        return Err(PgoError::InvalidInput("empty poses".into()));
    }
    if edges.is_empty() {
        return Err(PgoError::InvalidInput("empty edges".into()));
    }

    let fixed_set: std::collections::HashSet<usize> = fixed_pose_indices.iter().copied().collect();

    let mut problem = Problem::new();

    // Track which poses are touched by valid edges and which are free.
    let mut pose_touched = vec![false; poses.len()];
    let mut pose_is_free = vec![false; poses.len()];
    for edge in edges {
        if edge.pose_a >= poses.len() || edge.pose_b >= poses.len() {
            continue;
        }
        pose_touched[edge.pose_a] = true;
        pose_touched[edge.pose_b] = true;
        if !fixed_set.contains(&edge.pose_a) {
            pose_is_free[edge.pose_a] = true;
        }
        if !fixed_set.contains(&edge.pose_b) {
            pose_is_free[edge.pose_b] = true;
        }
    }

    let ref_pose = select_reference_pose(poses, fixed_pose_indices, &pose_touched);

    // Re-anchor in f64 (`T'_i = T_i · T_ref⁻¹`) so every edge residual
    // `T'_b · (T'_a)⁻¹ = T_b · T_a⁻¹` stays invariant while translations remain O(1).
    // Orthonormalize drifted active poses up front so fixed anchors solved inside LM
    // match what we return and non-rigid matrices do not rescale `T_ref⁻¹`.
    let local_params: Vec<[f32; 7]> = poses
        .iter()
        .enumerate()
        .map(|(i, pose)| {
            if !pose_touched[i] {
                return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            }
            let rigid_pose = sanitized_pose(pose);
            let local_pose = Pose3d::between(&ref_pose, &rigid_pose);
            let p = pose_to_se3_params(&local_pose);
            [p[0], p[1], p[2], p[3], p[4], p[5], p[6]]
        })
        .collect();

    // Add free pose variables.
    for (i, &p) in local_params.iter().enumerate() {
        if !pose_is_free[i] {
            continue;
        }
        let var = Variable::new(format!("pose_{i}"), VariableType::SE3, vec![0.0; 7]);
        problem.add_variable(var, p.to_vec())?;
    }

    // Add factors.
    for edge in edges {
        if edge.pose_a >= poses.len() || edge.pose_b >= poses.len() {
            continue;
        }
        let a_free = pose_is_free[edge.pose_a];
        let b_free = pose_is_free[edge.pose_b];

        let mut factor = RelPoseFactor::new(edge.t_ab_meas, edge.weight);
        let mut vars: Vec<String> = Vec::with_capacity(2);

        match (a_free, b_free) {
            (true, true) => {
                vars.push(format!("pose_{}", edge.pose_a));
                vars.push(format!("pose_{}", edge.pose_b));
            }
            (false, true) => {
                factor = factor.with_fixed_a(local_params[edge.pose_a]);
                vars.push(format!("pose_{}", edge.pose_b));
            }
            (true, false) => {
                factor = factor.with_fixed_b(local_params[edge.pose_b]);
                vars.push(format!("pose_{}", edge.pose_a));
            }
            (false, false) => continue, // both fixed — skip
        }

        problem.add_factor(Box::new(factor), vars)?;
    }

    // Run LM.
    let optimizer = LevenbergMarquardt {
        lambda_init: params.initial_lambda,
        lambda_max: 1e10,
        lambda_factor: 10.0,
        max_iterations: params.max_iterations,
        cost_tolerance: params.cost_tolerance,
        gradient_tolerance: params.gradient_tolerance,
    };
    let result = optimizer.optimize(&mut problem)?;

    let vars = problem.get_variables();
    let mut out_poses = Vec::with_capacity(poses.len());
    for i in 0..poses.len() {
        if pose_is_free[i] {
            let name = format!("pose_{i}");
            let values = &vars[&name].values;
            out_poses.push(se3_params_to_pose(values).compose(&ref_pose));
        } else if pose_touched[i] {
            out_poses.push(sanitized_pose(&poses[i]));
        } else {
            out_poses.push(poses[i]);
        }
    }

    let converged = matches!(
        result.termination_reason,
        TerminationReason::CostConverged | TerminationReason::GradientConverged
    );

    Ok(PgoResult {
        poses: out_poses,
        iterations: result.iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3AF32, Mat3F64, SO3F32};

    fn mat64_to_32(m: Mat3F64) -> Mat3AF32 {
        Mat3AF32::from_cols(
            Vec3AF32::new(m.col(0).x as f32, m.col(0).y as f32, m.col(0).z as f32),
            Vec3AF32::new(m.col(1).x as f32, m.col(1).y as f32, m.col(1).z as f32),
            Vec3AF32::new(m.col(2).x as f32, m.col(2).y as f32, m.col(2).z as f32),
        )
    }

    fn build_loop_graph(
        scale: f64,
        shift_m: f64,
        world_rot: Mat3F64,
    ) -> (Vec<Pose3d>, Vec<Pose3d>, Vec<PgoEdge>) {
        let rel_c = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(0.6, 0.05, -0.05),
            Vec3F64::new(1.2, -0.04, 0.08),
            Vec3F64::new(1.8, 0.06, 0.02),
        ];
        let rel_r = [
            Mat3F64::IDENTITY,
            SO3F64::exp(Vec3F64::new(0.02, -0.05, 0.01)).matrix(),
            SO3F64::exp(Vec3F64::new(-0.03, -0.10, 0.02)).matrix(),
            SO3F64::exp(Vec3F64::new(0.01, -0.15, -0.02)).matrix(),
        ];
        let shift = Vec3F64::new(shift_m, -0.5 * shift_m, 0.125 * shift_m);
        let gt: Vec<Pose3d> = (0..4)
            .map(|i| {
                let c = world_rot * ((rel_c[i] + shift) * scale);
                let r = rel_r[i] * world_rot.transpose();
                Pose3d::new(r, -(r * c))
            })
            .collect();

        let edges: Vec<PgoEdge> = [(0, 1), (1, 2), (2, 3), (0, 3)]
            .into_iter()
            .map(|(a, b)| {
                let rel = Pose3d::between(&gt[a], &gt[b]);
                PgoEdge {
                    pose_a: a,
                    pose_b: b,
                    t_ab_meas: SE3F32::new(
                        SO3F32::from_matrix(&mat64_to_32(rel.rotation)),
                        Vec3AF32::new(
                            rel.translation.x as f32,
                            rel.translation.y as f32,
                            rel.translation.z as f32,
                        ),
                    ),
                    weight: 1.0,
                }
            })
            .collect();

        let dr = SO3F64::exp(Vec3F64::new(0.05, -0.04, 0.03)).matrix();
        let mut init = gt.clone();
        for i in 1..4 {
            let c = world_rot
                * ((rel_c[i] + shift + Vec3F64::new(0.1 * i as f64, -0.05, 0.08)) * scale);
            let r = gt[i].rotation * dr;
            init[i] = Pose3d::new(r, -(r * c));
        }
        (gt, init, edges)
    }

    fn relative_pose_errors(a: &Pose3d, b: &Pose3d, expected: &Pose3d) -> (f64, f64) {
        let rel = Pose3d::between(a, b);
        let t_err = (rel.translation - expected.translation).length();
        let r_err = SO3F64::from_matrix(&(rel.rotation.transpose() * expected.rotation))
            .log()
            .length();
        (t_err, r_err)
    }

    #[test]
    fn origin_and_translated_graphs_match_convergence_and_relative_poses() -> Result<(), PgoError> {
        let (_gt_origin, init_origin, edges_origin) = build_loop_graph(1.0, 0.0, Mat3F64::IDENTITY);
        let origin_res =
            pose_graph_optimize(&init_origin, &edges_origin, &[0], &PgoParams::default())?;
        assert!(origin_res.converged, "origin solve failed to converge");

        let world_rot = SO3F64::exp(Vec3F64::new(0.7, -0.4, 1.1)).matrix();
        let cases = [
            ("87 m", 1.0_f64, 87.0_f64, Mat3F64::IDENTITY),
            ("1 km", 1.0, 1_000.0, Mat3F64::IDENTITY),
            ("10 km", 1.0, 10_000.0, Mat3F64::IDENTITY),
            ("16384 m", 1.0, 16_384.0, Mat3F64::IDENTITY),
            ("6400 km rotated", 1.0, 6_400_000.0, world_rot),
        ];

        for (label, scale, shift_m, rot) in cases {
            let (gt, init, edges) = build_loop_graph(scale, shift_m, rot);
            let res = pose_graph_optimize(&init, &edges, &[0], &PgoParams::default())?;

            assert!(res.converged, "{label}: did not converge");
            assert_eq!(
                res.iterations, origin_res.iterations,
                "{label}: iteration count diverged from origin"
            );
            assert_eq!(
                res.poses[0], init[0],
                "{label}: fixed anchor pose should stay unchanged"
            );

            for (i, (pose_out, pose_gt)) in res.poses.iter().zip(&gt).enumerate() {
                assert!(
                    pose_out.rotation_defect() < 1e-12,
                    "{label}: pose {i} rotation defect {}",
                    pose_out.rotation_defect()
                );
                let c_err = (pose_out.camera_centre() - pose_gt.camera_centre()).length() / scale;
                assert!(c_err < 1e-4, "{label}: pose {i} centre error {c_err:.3e}");
            }

            for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
                let gt_rel = Pose3d::between(&gt[a], &gt[b]);
                let (t_gt, r_gt) = relative_pose_errors(&res.poses[a], &res.poses[b], &gt_rel);
                assert!(
                    t_gt / scale < 1e-4 && r_gt < 1e-5,
                    "{label}: edge ({a},{b}) vs gt: t_err={:.3e}, r_err={r_gt:.3e}",
                    t_gt / scale
                );

                let origin_rel = Pose3d::between(&origin_res.poses[a], &origin_res.poses[b]);
                let scaled_origin_rel =
                    Pose3d::new(origin_rel.rotation, origin_rel.translation * scale);
                let (t_orig, r_orig) =
                    relative_pose_errors(&res.poses[a], &res.poses[b], &scaled_origin_rel);
                assert!(
                    t_orig / scale < 1e-5 && r_orig < 1e-6,
                    "{label}: edge ({a},{b}) drifted from origin solution: t_err={:.3e}, r_err={r_orig:.3e}",
                    t_orig / scale
                );
            }
        }

        // Millimeter-scale graph (local baseline 600–1800 mm): shifted 87,000 mm
        // must match the origin millimeter solve rather than failing at `f32` ULP limits.
        let (_gt_mm0, init_mm0, edges_mm0) = build_loop_graph(1_000.0, 0.0, Mat3F64::IDENTITY);
        let res_mm0 = pose_graph_optimize(&init_mm0, &edges_mm0, &[0], &PgoParams::default())?;
        let (_gt_mm87, init_mm87, edges_mm87) = build_loop_graph(1_000.0, 87.0, Mat3F64::IDENTITY);
        let res_mm87 = pose_graph_optimize(&init_mm87, &edges_mm87, &[0], &PgoParams::default())?;
        assert_eq!(res_mm87.converged, res_mm0.converged);
        assert_eq!(res_mm87.iterations, res_mm0.iterations);
        for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            let mm0_rel = Pose3d::between(&res_mm0.poses[a], &res_mm0.poses[b]);
            let (t_diff, r_diff) =
                relative_pose_errors(&res_mm87.poses[a], &res_mm87.poses[b], &mm0_rel);
            assert!(
                t_diff < 1e-2 && r_diff < 1e-5,
                "mm edge ({a},{b}) drifted under shift: t_diff={t_diff:.3e}, r_diff={r_diff:.3e}"
            );
        }
        Ok(())
    }

    #[test]
    fn non_zero_anchor_and_empty_fixed_indices_work_at_large_offset() -> Result<(), PgoError> {
        let world_rot = SO3F64::exp(Vec3F64::new(-0.3, 0.8, 0.5)).matrix();
        let (gt, init, edges) = build_loop_graph(1.0, 10_000.0, world_rot);

        // Anchor on pose 2 instead of pose 0.
        let anchored_two = pose_graph_optimize(&init, &edges, &[2], &PgoParams::default())?;
        assert!(anchored_two.converged);
        assert_eq!(anchored_two.poses[2], init[2]);
        for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            let expected = Pose3d::between(&gt[a], &gt[b]);
            let (t_err, r_err) =
                relative_pose_errors(&anchored_two.poses[a], &anchored_two.poses[b], &expected);
            assert!(
                t_err < 1e-4 && r_err < 1e-5,
                "edge ({a},{b}): {t_err} {r_err}"
            );
        }

        // No fixed poses: relative geometry must still converge near 10 km.
        let unfixed = pose_graph_optimize(&init, &edges, &[], &PgoParams::default())?;
        assert!(unfixed.converged);
        for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            let expected = Pose3d::between(&gt[a], &gt[b]);
            let (t_err, r_err) =
                relative_pose_errors(&unfixed.poses[a], &unfixed.poses[b], &expected);
            assert!(
                t_err < 1e-4 && r_err < 1e-5,
                "unfixed ({a},{b}): {t_err} {r_err}"
            );
        }
        Ok(())
    }

    #[test]
    fn empty_poses_and_edges_return_invalid_input() {
        let poses = [Pose3d::IDENTITY];
        let edges = [PgoEdge {
            pose_a: 0,
            pose_b: 0,
            t_ab_meas: SE3F32::IDENTITY,
            weight: 1.0,
        }];
        assert!(matches!(
            pose_graph_optimize(&[], &edges, &[0], &PgoParams::default()),
            Err(PgoError::InvalidInput(_))
        ));
        assert!(matches!(
            pose_graph_optimize(&poses, &[], &[0], &PgoParams::default()),
            Err(PgoError::InvalidInput(_))
        ));
    }

    #[test]
    fn drifted_anchor_pose_still_converges_at_large_offset() -> Result<(), PgoError> {
        let (gt, mut init, edges) = build_loop_graph(1.0, 10_000.0, Mat3F64::IDENTITY);
        // Scale anchor rotation slightly off SO(3) while keeping `t = -R_drifted * C`
        // so without `orthonormalized()`, `ref.inverse()` would mis-scale by (1.001^2 - 1) * 10 km.
        let r_drifted = init[0].rotation * 1.001;
        let c0 = init[0].camera_centre();
        init[0] = Pose3d::new(r_drifted, -(r_drifted * c0));
        assert!(init[0].rotation_defect() > MAX_ANCHOR_ROTATION_DEFECT);

        let res = pose_graph_optimize(&init, &edges, &[0], &PgoParams::default())?;
        assert!(res.converged);
        assert_eq!(res.poses[0], init[0].orthonormalized());
        assert!(res.poses[0].rotation_defect() <= MAX_ANCHOR_ROTATION_DEFECT);
        for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            let expected = Pose3d::between(&gt[a], &gt[b]);
            let (t_err, r_err) = relative_pose_errors(&res.poses[a], &res.poses[b], &expected);
            assert!(
                t_err < 1e-4 && r_err < 1e-5,
                "edge ({a},{b}) after drifted anchor: t_err={t_err:.3e}, r_err={r_err:.3e}"
            );
        }
        Ok(())
    }

    #[test]
    fn untouched_pose_and_out_of_range_indices_do_not_affect_reference() -> Result<(), PgoError> {
        let (gt, mut init, mut edges) = build_loop_graph(1.0, 10_000.0, Mat3F64::IDENTITY);
        let untouched = Pose3d::new(Mat3F64::IDENTITY * 1.001, Vec3F64::new(0.0, 0.0, 0.0));
        init.push(untouched);
        edges.push(PgoEdge {
            pose_a: 0,
            pose_b: 99,
            t_ab_meas: SE3F32::IDENTITY,
            weight: 1.0,
        });

        // `99` is out of range and `4` is untouched, so `select_reference_pose` skips both to `0`.
        let res = pose_graph_optimize(&init, &edges, &[99, 4, 0], &PgoParams::default())?;
        assert!(res.converged);
        assert_eq!(res.poses[4], untouched);
        for (a, b) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            let expected = Pose3d::between(&gt[a], &gt[b]);
            let (t_err, r_err) = relative_pose_errors(&res.poses[a], &res.poses[b], &expected);
            assert!(
                t_err < 1e-4 && r_err < 1e-5,
                "edge ({a},{b}): {t_err} {r_err}"
            );
        }

        // Every edge endpoint out of range leaves the LM problem empty and returns
        // the optimizer's empty-problem error cleanly without panicking in frame selection.
        assert!(matches!(
            pose_graph_optimize(
                &init,
                &edges[edges.len() - 1..],
                &[0],
                &PgoParams::default()
            ),
            Err(PgoError::Optimizer(OptimizerError::NumericalInstability(_)))
        ));
        Ok(())
    }
}
