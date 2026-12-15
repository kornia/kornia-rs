//! SE(3) pose graph optimization in `f64`.
//!
//! Each constraint is a [`PgoEdge`] linking two world→camera poses `T_a`,
//! `T_b` with a measured relative transform `M = T_ab_meas` (cam_a → cam_b).
//! Its 6-dimensional residual, in the `[ρ; ω]` tangent order of [`SE3F64`], is
//!
//! ```text
//!     r = w · log(M⁻¹ · T_b · T_a⁻¹)
//! ```
//!
//! with `w` the edge weight.
//!
//! # Uses
//!
//! The solver is intended to back loop closure in SFM
//! (`kornia-calib::reconstruct`, issue #1365) and in kornia-slam's
//! scalar-weight pose graph. Both feed a chain of odometry edges plus a few
//! verified loop edges, fix one pose to remove the gauge, and use the returned
//! [`PgoResult::initial_cost`] / [`PgoResult::final_cost`] to check that the
//! correction improved the graph.
//!
//! Variable-edge costs are evaluated in the component-local frame; constant
//! self-loop and fixed–fixed edges use world coordinates. The reported costs
//! are comparable only while `f64::EPSILON * |t_world|` stays below the
//! residual scale; at larger world coordinates the round trip to the caller's
//! frame can dominate and invert the comparison.
//!
//! # Parameterisation
//!
//! Poses move by a left perturbation `T ← Exp(δ) · T`, a twist in the camera
//! frame. With `E = M⁻¹ · T_b · T_a⁻¹ = Exp(r / w)` the Jacobians are analytic
//! (Solà, Deray and Atchuthan, "A micro Lie theory for state estimation in
//! robotics", 2018, eqs. 41–44 and 179):
//!
//! ```text
//!     ∂r/∂δ_a = −w · Jᵣ⁻¹(r / w)
//!     ∂r/∂δ_b =  w · Jₗ⁻¹(r / w) · Ad(M⁻¹)
//! ```
//!
//! Both depend only on the residual and the measurement, never on the absolute
//! poses, so the normal equations do not change when the whole graph is moved
//! away from the world origin.
//!
//! The solver is Levenberg–Marquardt with Marquardt damping on the
//! block-sparse normal equations, factorised by `faer`'s sparse Cholesky with
//! the symbolic analysis reused across trials. The f32 dense LM in
//! `kornia-algebra::optim` is not reused: it cannot represent these f64 sparse
//! normal equations or analytic Jacobians.
//!
//! # Cost
//!
//! An edge costs `w² · ‖log(M⁻¹ · T_b · T_a⁻¹)‖²` (no ½ factor): variable
//! edges in the component-local frame, self-loop and fixed–fixed constants in
//! world coordinates. Self-loops, zero-weight edges and edges whose two
//! endpoints are fixed are constants: they are included in
//! [`PgoResult::initial_cost`] and [`PgoResult::final_cost`], but excluded from
//! the stop test, so a large constant cannot hide a small improvement.
//!
//! # Errors
//!
//! [`pose_graph_optimize`] rejects empty inputs, non-finite poses or edges, and
//! parameters that would make the iteration undefined. Out-of-range edge
//! endpoints and fixed-pose indices, and negative weights, are rejected;
//! zero-weight edges are ignored.
//!
//! # Example
//!
//! ```
//! use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
//! use kornia_3d::pose::Pose3d;
//! use kornia_algebra::{Mat3F64, SO3F64, Vec3F64, SE3F64};
//!
//! // Pose 1 should sit at camera centre (1, 0, 0); it starts 0.1 m too far.
//! let poses = [
//!     Pose3d::IDENTITY,
//!     Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-1.1, 0.0, 0.0)),
//! ];
//! let edges = [PgoEdge {
//!     pose_a: 0,
//!     pose_b: 1,
//!     t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(-1.0, 0.0, 0.0)),
//!     weight: 1.0,
//! }];
//!
//! let result = pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default())?;
//! assert!(result.converged);
//! assert!(result.final_cost < result.initial_cost);
//! assert!((result.poses[1].translation.x + 1.0).abs() < 1e-9);
//! # Ok::<(), kornia_3d::pgo::PgoError>(())
//! ```

use std::collections::HashMap;

use faer::prelude::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};
use kornia_algebra::{Mat6F64, Vec3F64, Vec6F64, SE3F64};
use thiserror::Error;

use crate::pose::Pose3d;

/// Tangent dimension of SE(3).
const DOF: usize = 6;

/// Factor by which LM damping grows after a rejected step, and shrinks after an
/// accepted one.
const LAMBDA_FACTOR: f64 = 10.0;

/// Smallest LM damping.
const LAMBDA_MIN: f64 = 1e-12;

/// LM gives up once damping exceeds this.
const LAMBDA_MAX: f64 = 1e12;

/// Rounding steps, in units of `f64::EPSILON` times an edge's coordinate
/// magnitude, that one residual component may accumulate through composition
/// and `log`. Below the resulting cost the solver cannot tell steps apart.
///
/// A few operations contribute a step each; 16 leaves a 4× margin over the
/// usual 2–4, while a larger factor risks hiding a real improvement.
const COST_FLOOR_ULPS: f64 = 16.0;

/// Errors raised by [`pose_graph_optimize`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PgoError {
    /// `poses` is empty.
    #[error("pose graph has no poses")]
    EmptyPoses,
    /// `edges` is empty.
    #[error("pose graph has no edges")]
    EmptyEdges,
    /// A pose has a non-finite rotation or translation.
    #[error("pose {pose} is not finite")]
    NonFinitePose {
        /// Index of the offending pose.
        pose: usize,
    },
    /// An edge has a non-finite measurement or weight.
    #[error("edge {edge} has a non-finite measurement or weight")]
    NonFiniteEdge {
        /// Index of the offending edge.
        edge: usize,
    },
    /// An edge endpoint is outside the pose slice.
    #[error("edge {edge} has an endpoint out of range (poses: {num_poses})")]
    EdgeOutOfRange {
        /// Index of the offending edge.
        edge: usize,
        /// Number of poses.
        num_poses: usize,
    },
    /// An edge weight is negative.
    #[error("edge {edge} has a negative weight")]
    NegativeWeight {
        /// Index of the offending edge.
        edge: usize,
    },
    /// No pose is constrained by a non-constant edge.
    #[error("no pose is constrained by a non-constant edge")]
    NoFreePoses,
    /// A fixed-pose index is out of range.
    #[error("fixed pose index {index} is out of range (poses: {num_poses})")]
    FixedPoseOutOfRange {
        /// Offending index.
        index: usize,
        /// Number of poses.
        num_poses: usize,
    },
    /// A numeric parameter is not finite or outside its valid range.
    #[error("invalid parameter {name} = {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// The initial or final cost is not finite.
    #[error("pose graph cost is not finite")]
    NonFiniteCost,
    /// The gradient norm is not finite. Defensive: with finite costs this
    /// requires an extreme local extent whose gradient overflows.
    #[error("pose graph gradient is not finite")]
    NonFiniteGradient,
    /// Building the sparse pattern or its symbolic Cholesky failed.
    #[error("sparse normal equations failed")]
    Sparse(#[source] Box<dyn std::error::Error + Send + Sync>),
}

/// One relative-pose edge of the graph.
///
/// Its residual is `weight · log(t_ab_meas⁻¹ · T_b · T_a⁻¹)`.
#[derive(Debug, Clone, Copy)]
pub struct PgoEdge {
    /// Index of pose A in the poses slice.
    pub pose_a: usize,
    /// Index of pose B in the poses slice.
    pub pose_b: usize,
    /// Measured relative transform taking cam_a's frame to cam_b's frame, i.e.
    /// `T_b · T_a⁻¹` for world→camera `T_a`, `T_b`.
    pub t_ab_meas: SE3F64,
    /// Edge weight (multiplies the residual, so the cost by `weight²`). Must be
    /// non-negative. Use 1.0 for sequential odometry edges and ≤1 for
    /// less-trusted loop edges; 0.0 ignores the edge.
    ///
    /// The residual stacks translation (metres) and rotation (radians); one
    /// scalar weight cannot make them commensurate. On inconsistent data the
    /// solution therefore depends on the units until the 6×6 information
    /// follow-up.
    pub weight: f64,
}

/// Parameters for [`pose_graph_optimize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgoParams {
    /// Maximum LM trials (accepted plus rejected steps).
    pub max_iterations: usize,
    /// Stop when an accepted step lowers the variable cost by less than this
    /// fraction of the previous cost and either the accepted gradient passes
    /// `gradient_tolerance` or damping is back near its floor. A tiny,
    /// damping-shrunk step alone never converges. Must be finite and
    /// non-negative.
    pub cost_tolerance: f64,
    /// Stop when the gradient norm falls below this fraction of its value at
    /// the initial poses, so the test does not depend on the graph's units.
    /// Must be finite and non-negative.
    pub gradient_tolerance: f64,
    /// Initial LM damping (λ), as a fraction of `diag(H)`: the solver adds
    /// `λ · diag(H)` to the normal equations. Must be finite and positive.
    pub initial_lambda: f64,
}

impl Default for PgoParams {
    /// Default: 30 trials, 1e-6 relative cost, 1e-10 relative gradient, 1e-3 damping.
    fn default() -> Self {
        Self {
            max_iterations: 30,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-10,
            initial_lambda: 1e-3,
        }
    }
}

/// Result of [`pose_graph_optimize`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PgoResult {
    /// Optimised world→camera poses. Fixed poses, isolated poses, and poses
    /// touched only by zero-weight or self-loop edges are returned unchanged.
    pub poses: Vec<Pose3d>,
    /// Cost at the rigid projection of the input poses, constants included.
    /// Variable-edge costs are in the component-local frame; constant edges
    /// use world coordinates.
    pub initial_cost: f64,
    /// Cost at the rigid projection of the returned poses, constants
    /// included. Variable-edge costs are in the component-local frame;
    /// constant edges use world coordinates.
    pub final_cost: f64,
    /// LM trials performed (accepted plus rejected steps).
    pub iterations: usize,
    /// Whether a stop test fired (cost at the rounding floor, relative cost
    /// with a small accepted gradient or damping near its floor, or relative
    /// gradient). Exhausting `max_iterations` or the damping ceiling leaves
    /// this `false`. A component with no fixed pose is anchored at its
    /// lowest-index pose, so its gauge is fixed.
    pub converged: bool,
}

// ───── Driver ─────────────────────────────────────────────────────────────

/// Solve an SE(3) pose graph. Each edge contributes a 6-d residual
/// `weight · log(T_ab_meas⁻¹ · T_b · T_a⁻¹)`. Poses listed in
/// `fixed_pose_indices` are held constant (use this to anchor the graph;
/// `[0]` is typical).
///
/// # Arguments
///
/// * `poses` - World→camera poses, one per graph node.
/// * `edges` - Relative-pose constraints. An out-of-range endpoint is
///   rejected; a zero-weight edge is ignored; a negative weight is rejected.
/// * `fixed_pose_indices` - Poses to hold constant. An out-of-range index is
///   rejected; a component with no fixed pose is anchored at its
///   lowest-index pose.
/// * `params` - Trial budget, tolerances and initial damping.
///
/// # Returns
///
/// The optimised poses, the initial and final costs, the trial count and the
/// convergence flag. Self-loops and fixed–fixed edges add to both costs but do
/// not affect the stop test.
///
/// # Errors
///
/// Returns [`PgoError::EmptyPoses`] or [`PgoError::EmptyEdges`] for empty
/// input, [`PgoError::NonFinitePose`] / [`PgoError::NonFiniteEdge`] for
/// non-finite values, [`PgoError::EdgeOutOfRange`] for an edge endpoint past
/// the last pose, [`PgoError::NegativeWeight`] for a negative weight,
/// [`PgoError::NoFreePoses`] when no pose is constrained by a non-constant
/// edge (every pose is fixed, or only zero-weight or self-loop edges remain),
/// [`PgoError::FixedPoseOutOfRange`] for a fixed index past the last pose,
/// [`PgoError::InvalidParameter`] for invalid tolerances or initial damping,
/// [`PgoError::NonFiniteCost`] when the initial or final cost is not finite,
/// [`PgoError::NonFiniteGradient`] when the gradient norm is not finite, and
/// [`PgoError::Sparse`] when the sparse pattern or its symbolic Cholesky
/// cannot be built.
pub fn pose_graph_optimize(
    poses: &[Pose3d],
    edges: &[PgoEdge],
    fixed_pose_indices: &[usize],
    params: &PgoParams,
) -> Result<PgoResult, PgoError> {
    validate_params(params)?;
    if poses.is_empty() {
        return Err(PgoError::EmptyPoses);
    }
    if let Some(&index) = fixed_pose_indices
        .iter()
        .find(|&&index| index >= poses.len())
    {
        return Err(PgoError::FixedPoseOutOfRange {
            index,
            num_poses: poses.len(),
        });
    }
    let world_se3 = poses
        .iter()
        .enumerate()
        .map(|(index, pose)| pose.to_se3().ok_or(PgoError::NonFinitePose { pose: index }))
        .collect::<Result<Vec<_>, _>>()?;
    let (local_se3, output_reference, anchors) =
        localize_components(&world_se3, edges, fixed_pose_indices);
    let mut fixed = fixed_pose_indices.to_vec();
    for anchor in anchors {
        if !fixed.contains(&anchor) {
            fixed.push(anchor);
        }
    }
    let graph = Graph::new(local_se3, &world_se3, edges, &fixed)?;
    let mut states = graph.initial_states();
    let mut trial = states.clone();
    let initial_variable = graph
        .variable_cost(&states)
        .ok_or(PgoError::NonFiniteCost)?;
    let initial_cost = graph.constant_cost + initial_variable;
    if !initial_cost.is_finite() {
        return Err(PgoError::NonFiniteCost);
    }
    let variable_floor = graph.variable_floor;
    let mut variable_cost = initial_variable;
    let mut iterations = 0;
    let mut converged = false;

    if variable_cost <= variable_floor || params.max_iterations == 0 {
        return Ok(PgoResult {
            poses: poses.to_vec(),
            initial_cost,
            final_cost: initial_cost,
            iterations,
            converged: variable_cost <= variable_floor,
        });
    }

    let mut lambda = params.initial_lambda;
    let mut normal = NormalSystem::new(&graph)?;
    let mut normal_assembled = false;
    let mut gradient_stop: Option<f64> = None;

    'outer: while iterations < params.max_iterations {
        if variable_cost <= variable_floor {
            converged = true;
            break;
        }
        if !normal_assembled {
            normal.assemble(&graph, &states);
        }
        let gradient_norm = norm(&normal.gradient);
        if !gradient_norm.is_finite() {
            return Err(PgoError::NonFiniteGradient);
        }
        let threshold = *gradient_stop.get_or_insert(params.gradient_tolerance * gradient_norm);
        if gradient_norm <= threshold {
            converged = true;
            break;
        }

        loop {
            if !normal.solve(lambda) {
                lambda *= LAMBDA_FACTOR;
                if lambda > LAMBDA_MAX {
                    break 'outer;
                }
                continue;
            }

            graph.retract(&states, &normal.step, &mut trial);
            iterations += 1;

            match graph.variable_cost(&trial) {
                Some(trial_cost) if trial_cost < variable_cost => {
                    let relative_decrease = (variable_cost - trial_cost) / variable_cost;
                    std::mem::swap(&mut states, &mut trial);
                    variable_cost = trial_cost;
                    lambda = (lambda / LAMBDA_FACTOR).max(LAMBDA_MIN);
                    normal_assembled = false;
                    if relative_decrease < params.cost_tolerance {
                        // A tiny step after a run of rejected, heavily damped trials is not
                        // convergence on its own: either the accepted state's gradient must
                        // pass the relative-gradient test, or damping must be back near its
                        // floor so the step is not damping-shrunk.
                        normal.assemble(&graph, &states);
                        normal_assembled = true;
                        let accepted_gradient_norm = norm(&normal.gradient);
                        if !accepted_gradient_norm.is_finite() {
                            return Err(PgoError::NonFiniteGradient);
                        }
                        if variable_cost <= variable_floor
                            || lambda <= LAMBDA_MIN * LAMBDA_FACTOR
                            || accepted_gradient_norm <= threshold
                        {
                            converged = true;
                            break 'outer;
                        }
                    }
                    break;
                }
                _ => {
                    lambda *= LAMBDA_FACTOR;
                    if lambda > LAMBDA_MAX || iterations >= params.max_iterations {
                        break 'outer;
                    }
                }
            }
        }
    }

    if variable_cost <= variable_floor {
        converged = true;
    }

    let mut out_poses = poses.to_vec();
    for (index, pose) in out_poses.iter_mut().enumerate() {
        if let Some(block) = graph.pose_to_block[index] {
            *pose = Pose3d::from(states[block] * output_reference[index]);
        }
    }
    let mut final_states = graph.initial_states();
    for (index, block) in graph.pose_to_block.iter().enumerate() {
        if let Some(block) = *block {
            let local = out_poses[index]
                .to_se3()
                .ok_or(PgoError::NonFinitePose { pose: index })?
                * output_reference[index].inverse();
            final_states[block] = local;
        }
    }
    let final_variable = graph
        .variable_cost(&final_states)
        .ok_or(PgoError::NonFiniteCost)?;
    let final_cost = graph.constant_cost + final_variable;
    if !final_cost.is_finite() {
        return Err(PgoError::NonFiniteCost);
    }

    Ok(PgoResult {
        poses: out_poses,
        initial_cost,
        final_cost,
        iterations,
        converged,
    })
}

// ───── Graph ──────────────────────────────────────────────────────────────

/// A validated edge with its endpoints resolved to free blocks or constants.
struct ActiveEdge {
    a: Endpoint,
    b: Endpoint,
    t_ab_meas_inv: SE3F64,
    /// `Ad(M⁻¹)`, the constant part of `∂r/∂δ_b`.
    ad_meas_inv: Mat6F64,
    weight: f64,
}

/// One edge endpoint: a free block, or a fixed pose in the local frame.
#[derive(Clone, Copy)]
enum Endpoint {
    /// The pose is optimized in the given block.
    Free(usize),
    /// The pose is held at this local transform.
    Fixed(SE3F64),
}

/// A validated graph in the solver's local frame.
struct Graph {
    edges: Vec<ActiveEdge>,
    /// Cost of self-loops and fixed–fixed edges; constant across the solve.
    constant_cost: f64,
    /// Variable cost below which rounding hides any step.
    variable_floor: f64,
    /// Validated local-frame `f64` poses, indexed like the input.
    se3: Vec<SE3F64>,
    pose_to_block: Vec<Option<usize>>,
    num_blocks: usize,
}

/// Weighted residual and its Jacobians with respect to both endpoints.
struct EdgeLinearization {
    residual: Vec6F64,
    jac_a: Mat6F64,
    jac_b: Mat6F64,
}

/// Map every pose touched by an active edge into its own component's local
/// frame. Returns the local poses, the reference used for each pose, and the
/// anchor pose of each component.
fn localize_components(
    world_se3: &[SE3F64],
    edges: &[PgoEdge],
    fixed_pose_indices: &[usize],
) -> (Vec<SE3F64>, Vec<SE3F64>, Vec<usize>) {
    let num_poses = world_se3.len();
    let mut fixed = vec![false; num_poses];
    for &index in fixed_pose_indices {
        if let Some(slot) = fixed.get_mut(index) {
            *slot = true;
        }
    }

    let mut adjacency = vec![Vec::new(); num_poses];
    for edge in edges {
        if edge.pose_a >= num_poses
            || edge.pose_b >= num_poses
            || edge.weight == 0.0
            || edge.pose_a == edge.pose_b
            || (fixed[edge.pose_a] && fixed[edge.pose_b])
        {
            continue;
        }
        adjacency[edge.pose_a].push(edge.pose_b);
        adjacency[edge.pose_b].push(edge.pose_a);
    }

    let mut local = world_se3.to_vec();
    let mut reference = vec![SE3F64::IDENTITY; num_poses];
    let mut anchors = Vec::new();
    let mut visited = vec![false; num_poses];
    for start in 0..num_poses {
        if visited[start] || adjacency[start].is_empty() {
            continue;
        }
        let mut members = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(pose) = stack.pop() {
            members.push(pose);
            for &next in &adjacency[pose] {
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
        // Prefer a fixed pose in this component, then the lowest-index pose.
        let anchor_index = members
            .iter()
            .copied()
            .filter(|&pose| fixed[pose])
            .min()
            .or_else(|| members.iter().copied().min())
            .unwrap_or(start);
        let anchor = world_se3[anchor_index];
        let anchor_inv = anchor.inverse();
        for &pose in &members {
            local[pose] = world_se3[pose] * anchor_inv;
            reference[pose] = anchor;
        }
        anchors.push(anchor_index);
    }
    (local, reference, anchors)
}

impl Graph {
    /// Validate the edges, resolve free blocks, and collect the constant-edge
    /// cost. `local_se3` is the component-local input; self-loops and
    /// fixed–fixed edges are evaluated on `world_se3` so two components never
    /// share an assumed frame.
    fn new(
        local_se3: Vec<SE3F64>,
        world_se3: &[SE3F64],
        edges: &[PgoEdge],
        fixed_pose_indices: &[usize],
    ) -> Result<Self, PgoError> {
        debug_assert_eq!(local_se3.len(), world_se3.len());
        let num_poses = local_se3.len();
        if num_poses == 0 {
            return Err(PgoError::EmptyPoses);
        }
        if edges.is_empty() {
            return Err(PgoError::EmptyEdges);
        }

        for (index, edge) in edges.iter().enumerate() {
            if edge.pose_a >= num_poses || edge.pose_b >= num_poses {
                return Err(PgoError::EdgeOutOfRange {
                    edge: index,
                    num_poses,
                });
            }
            if edge.weight == 0.0 {
                continue;
            }
            if !se3_is_finite(&edge.t_ab_meas) || !edge.weight.is_finite() {
                return Err(PgoError::NonFiniteEdge { edge: index });
            }
            if edge.weight < 0.0 {
                return Err(PgoError::NegativeWeight { edge: index });
            }
        }

        let mut fixed = vec![false; num_poses];
        for &index in fixed_pose_indices {
            if let Some(slot) = fixed.get_mut(index) {
                *slot = true;
            }
        }

        let mut pose_to_block = vec![None; num_poses];
        let mut num_blocks = 0;
        for edge in edges.iter().filter(|edge| {
            edge.pose_a < num_poses
                && edge.pose_b < num_poses
                && edge.pose_a != edge.pose_b
                && edge.weight != 0.0
        }) {
            for pose in [edge.pose_a, edge.pose_b] {
                if !fixed[pose] && pose_to_block[pose].is_none() {
                    pose_to_block[pose] = Some(num_blocks);
                    num_blocks += 1;
                }
            }
        }
        if num_blocks == 0 {
            return Err(PgoError::NoFreePoses);
        }

        let endpoint = |pose: usize| match pose_to_block[pose] {
            Some(block) => Endpoint::Free(block),
            None => Endpoint::Fixed(local_se3[pose]),
        };

        let mut active = Vec::with_capacity(edges.len());
        let mut constant_cost = 0.0;
        let mut variable_floor = 0.0;
        for edge in edges {
            if edge.pose_a >= num_poses || edge.pose_b >= num_poses || edge.weight == 0.0 {
                continue;
            }
            let a = endpoint(edge.pose_a);
            let b = endpoint(edge.pose_b);
            let t_ab_meas_inv = edge.t_ab_meas.inverse();
            let resolved = ActiveEdge {
                a,
                b,
                t_ab_meas_inv,
                ad_meas_inv: t_ab_meas_inv.adjoint(),
                weight: edge.weight,
            };
            let constant = edge.pose_a == edge.pose_b
                || matches!((a, b), (Endpoint::Fixed(_), Endpoint::Fixed(_)));
            if constant {
                constant_cost += resolved
                    .cost(&world_se3[edge.pose_a], &world_se3[edge.pose_b])
                    .ok_or(PgoError::NonFiniteCost)?;
            } else {
                let magnitude = local_se3[edge.pose_a].t.length()
                    + local_se3[edge.pose_b].t.length()
                    + edge.t_ab_meas.t.length()
                    + 1.0;
                variable_floor +=
                    (COST_FLOOR_ULPS * f64::EPSILON * edge.weight.abs() * magnitude).powi(2);
                active.push(resolved);
            }
        }

        Ok(Self {
            edges: active,
            constant_cost,
            variable_floor,
            se3: local_se3,
            pose_to_block,
            num_blocks,
        })
    }

    /// The free-block states at the input poses, in local-frame order.
    fn initial_states(&self) -> Vec<SE3F64> {
        let mut states = vec![SE3F64::IDENTITY; self.num_blocks];
        for (pose, block) in self.pose_to_block.iter().enumerate() {
            if let Some(block) = *block {
                states[block] = self.se3[pose];
            }
        }
        states
    }

    /// The current state of an endpoint: a free block or its fixed constant.
    fn pose<'s>(&self, endpoint: &'s Endpoint, states: &'s [SE3F64]) -> &'s SE3F64 {
        match endpoint {
            Endpoint::Free(block) => &states[*block],
            Endpoint::Fixed(t) => t,
        }
    }

    /// Sum of the non-constant edge costs, or `None` if it is not finite.
    fn variable_cost(&self, states: &[SE3F64]) -> Option<f64> {
        let mut total = 0.0;
        for edge in &self.edges {
            total += edge.cost(self.pose(&edge.a, states), self.pose(&edge.b, states))?;
        }
        total.is_finite().then_some(total)
    }

    /// `out[i] = Exp(δ_i) · states[i]` for every free block.
    fn retract(&self, states: &[SE3F64], step: &[f64], out: &mut [SE3F64]) {
        for ((pose, state), delta) in out
            .iter_mut()
            .zip(states)
            .zip(step.as_chunks::<DOF>().0.iter())
        {
            *pose = SE3F64::lplus(
                Vec3F64::new(delta[0], delta[1], delta[2]),
                Vec3F64::new(delta[3], delta[4], delta[5]),
                state,
            );
        }
    }
}

impl ActiveEdge {
    /// Unweighted residual `log(M⁻¹ · T_b · T_a⁻¹)` as `(ρ, ω)`.
    fn raw_residual(&self, t_a: &SE3F64, t_b: &SE3F64) -> (Vec3F64, Vec3F64) {
        (self.t_ab_meas_inv * (*t_b * t_a.inverse())).log()
    }

    /// Weighted residual `w · log(M⁻¹ · T_b · T_a⁻¹)`.
    fn residual(&self, t_a: &SE3F64, t_b: &SE3F64) -> Vec6F64 {
        let (rho, omega) = self.raw_residual(t_a, t_b);
        Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z) * self.weight
    }

    /// Cost `w² · ‖log(M⁻¹ · T_b · T_a⁻¹)‖²`, or `None` if it is not finite.
    fn cost(&self, t_a: &SE3F64, t_b: &SE3F64) -> Option<f64> {
        let cost = self.residual(t_a, t_b).norm_squared();
        cost.is_finite().then_some(cost)
    }

    /// Weighted residual and its analytic Jacobians at the two endpoints.
    fn linearize(&self, t_a: &SE3F64, t_b: &SE3F64) -> EdgeLinearization {
        let (rho, omega) = self.raw_residual(t_a, t_b);
        let residual = Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z) * self.weight;
        let jac_a = SE3F64::right_jacobian_inverse(rho, omega) * -self.weight;
        let jac_b = SE3F64::left_jacobian_inverse(rho, omega) * self.ad_meas_inv * self.weight;
        EdgeLinearization {
            residual,
            jac_a,
            jac_b,
        }
    }
}

// ───── Sparse normal equations ────────────────────────────────────────────

/// `H = Σ JᵀJ` and `g = Σ Jᵀr` over free blocks, with the sparse pattern and
/// its symbolic Cholesky built once.
///
/// Deliberately separate from `ba_schur::BlockAccum`: BA keys its reduced
/// camera blocks through an O(P²) dense pair index and carries a bit-identity
/// contract, while a pose graph's pattern comes from its edge list and the
/// symbolic analysis is cached across LM trials. Sharing the two is a
/// follow-up.
struct NormalSystem {
    /// Lower-triangular blocks `H[row, col]`, `row ≥ col`.
    blocks: Vec<Mat6F64>,
    /// Per active edge, the block slots it writes.
    edge_slots: Vec<EdgeSlots>,
    gradient: Vec<f64>,
    /// Solution of the last successful [`NormalSystem::solve`].
    step: Vec<f64>,
    rhs: Mat<f64>,
    /// Lower triangle of `H` in CSC form; values refilled before each solve.
    matrix: SparseColMat<usize, f64>,
    /// Per stored value: `(block slot, row in block, col in block, diagonal)`.
    value_source: Vec<(usize, usize, usize, bool)>,
    symbolic: SymbolicLlt<usize>,
}

#[derive(Clone, Copy)]
struct EdgeSlots {
    a: Option<usize>,
    b: Option<usize>,
    /// Off-diagonal slot and whether `b` is its row block (`H[b, a]`).
    ab: Option<(usize, bool)>,
}

impl NormalSystem {
    /// Build the block sparsity, its symbolic Cholesky, and the per-edge slots.
    fn new(graph: &Graph) -> Result<Self, PgoError> {
        let mut slot_of: HashMap<(usize, usize), usize> = HashMap::new();
        let mut keys: Vec<(usize, usize)> = Vec::new();
        let mut slot = |row: usize, col: usize| {
            *slot_of.entry((row, col)).or_insert_with(|| {
                keys.push((row, col));
                keys.len() - 1
            })
        };

        for block in 0..graph.num_blocks {
            slot(block, block);
        }
        let free = |endpoint: &Endpoint| match endpoint {
            Endpoint::Free(block) => Some(*block),
            Endpoint::Fixed(_) => None,
        };
        let mut edge_slots = Vec::with_capacity(graph.edges.len());
        for edge in &graph.edges {
            let (a, b) = (free(&edge.a), free(&edge.b));
            let ab = match (a, b) {
                (Some(a), Some(b)) => {
                    debug_assert_ne!(a, b, "self-loops must be constant edges");
                    Some((slot(a.max(b), a.min(b)), b > a))
                }
                _ => None,
            };
            edge_slots.push(EdgeSlots {
                a: a.map(|block| slot(block, block)),
                b: b.map(|block| slot(block, block)),
                ab,
            });
        }

        let dim = graph.num_blocks * DOF;
        let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(keys.len() * 21);
        for &(row_block, col_block) in &keys {
            for row in 0..DOF {
                for col in 0..DOF {
                    let (row, col) = (row_block * DOF + row, col_block * DOF + col);
                    if row >= col {
                        triplets.push(Triplet::new(row, col, 0.0));
                    }
                }
            }
        }

        let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(dim, dim, &triplets)
            .map_err(|error| PgoError::Sparse(Box::new(error)))?;
        let mut value_source = Vec::with_capacity(triplets.len());
        {
            let symbolic = matrix.symbolic();
            let (col_ptr, row_idx) = (symbolic.col_ptr(), symbolic.row_idx());
            for col in 0..dim {
                for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
                    if let Some(&block) = slot_of.get(&(row / DOF, col / DOF)) {
                        value_source.push((block, row % DOF, col % DOF, row == col));
                    }
                }
            }
        }
        debug_assert_eq!(value_source.len(), matrix.val().len());
        let symbolic = SymbolicLlt::try_new(matrix.symbolic(), Side::Lower)
            .map_err(|error| PgoError::Sparse(Box::new(error)))?;

        Ok(Self {
            blocks: vec![Mat6F64::zeros(); keys.len()],
            edge_slots,
            gradient: vec![0.0; dim],
            step: vec![0.0; dim],
            rhs: Mat::zeros(dim, 1),
            matrix,
            value_source,
            symbolic,
        })
    }

    /// Refill `H` and `g` from the current states; allocates nothing.
    fn assemble(&mut self, graph: &Graph, states: &[SE3F64]) {
        self.blocks.iter_mut().for_each(|block| block.fill(0.0));
        self.gradient.fill(0.0);

        for (edge, slots) in graph.edges.iter().zip(&self.edge_slots) {
            let lin = edge.linearize(graph.pose(&edge.a, states), graph.pose(&edge.b, states));
            if let (Some(slot), Endpoint::Free(block)) = (slots.a, edge.a) {
                self.blocks[slot] += lin.jac_a.transpose() * lin.jac_a;
                add_to(
                    &mut self.gradient,
                    block,
                    &(lin.jac_a.transpose() * lin.residual),
                );
            }
            if let (Some(slot), Endpoint::Free(block)) = (slots.b, edge.b) {
                self.blocks[slot] += lin.jac_b.transpose() * lin.jac_b;
                add_to(
                    &mut self.gradient,
                    block,
                    &(lin.jac_b.transpose() * lin.residual),
                );
            }
            if let Some((slot, b_is_row)) = slots.ab {
                self.blocks[slot] += if b_is_row {
                    lin.jac_b.transpose() * lin.jac_a
                } else {
                    lin.jac_a.transpose() * lin.jac_b
                };
            }
        }
    }

    /// Solves `(H + λ·diag(H)) δ = −g` into `self.step`; `false` if the
    /// factorisation or the step is not usable at this damping.
    fn solve(&mut self, lambda: f64) -> bool {
        for (value, &(slot, row, col, diagonal)) in
            self.matrix.val_mut().iter_mut().zip(&self.value_source)
        {
            let h = self.blocks[slot][(row, col)];
            *value = if diagonal {
                if h > 0.0 {
                    h * (1.0 + lambda)
                } else {
                    lambda
                }
            } else {
                h
            };
        }

        // faer 0.24.4 has no public API to refactor into an existing numeric
        // buffer: `try_new_with_symbolic` allocates its `numeric` vector.
        // Revisit when faer exposes a reusable factor.
        let Ok(factor) =
            Llt::try_new_with_symbolic(self.symbolic.clone(), self.matrix.as_ref(), Side::Lower)
        else {
            return false;
        };

        for (i, gradient) in self.gradient.iter().enumerate() {
            self.rhs[(i, 0)] = -gradient;
        }
        factor.solve_in_place(&mut self.rhs);
        for (step, rhs) in self.step.iter_mut().zip(self.rhs.col(0).iter()) {
            *step = *rhs;
        }
        self.step.iter().all(|value| value.is_finite())
    }
}

/// Add a 6-vector to one block of the flat gradient.
fn add_to(gradient: &mut [f64], block: usize, value: &Vec6F64) {
    for (gradient, value) in gradient[block * DOF..(block + 1) * DOF]
        .iter_mut()
        .zip(value.iter())
    {
        *gradient += value;
    }
}

/// Scaled Euclidean norm (`hypot`), safe against overflow and underflow.
fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |norm, &value| norm.hypot(value))
}

/// Reject non-finite or out-of-range tolerances and damping.
fn validate_params(params: &PgoParams) -> Result<(), PgoError> {
    for (name, value, positive) in [
        ("cost_tolerance", params.cost_tolerance, false),
        ("gradient_tolerance", params.gradient_tolerance, false),
        ("initial_lambda", params.initial_lambda, true),
    ] {
        let valid = value.is_finite() && if positive { value > 0.0 } else { value >= 0.0 };
        if !valid {
            return Err(PgoError::InvalidParameter { name, value });
        }
    }
    Ok(())
}

/// Whether every quaternion and translation component is finite.
fn se3_is_finite(t: &SE3F64) -> bool {
    t.to_array().iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3F64, SO3F64};
    use std::f64::consts::{FRAC_PI_2, PI};

    fn pose_at(yaw: f64, center: Vec3F64) -> Pose3d {
        let rotation = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)).matrix();
        Pose3d::new(rotation, -(rotation * center))
    }

    fn se3(pose: &Pose3d) -> SE3F64 {
        pose.to_se3().expect("test pose is finite")
    }

    fn measurement(poses: &[Pose3d], a: usize, b: usize) -> SE3F64 {
        se3(&poses[b]) * se3(&poses[a]).inverse()
    }

    fn square(offset: Vec3F64, scale: f64) -> Vec<Pose3d> {
        let centers = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(0.6, 0.05, -0.05),
            Vec3F64::new(1.2, -0.04, 0.08),
            Vec3F64::new(1.8, 0.06, 0.02),
        ];
        let yaws = [0.0, 0.02, -0.03, 0.01];
        (0..4)
            .map(|index| pose_at(yaws[index], (centers[index] + offset) * scale))
            .collect()
    }

    fn loop_edges(truth: &[Pose3d]) -> Vec<PgoEdge> {
        [(0, 1), (1, 2), (2, 3), (0, 3)]
            .into_iter()
            .map(|(a, b)| PgoEdge {
                pose_a: a,
                pose_b: b,
                t_ab_meas: measurement(truth, a, b),
                weight: 1.0,
            })
            .collect()
    }

    fn perturbed(truth: &[Pose3d], scale: f64) -> Vec<Pose3d> {
        truth
            .iter()
            .enumerate()
            .map(|(index, pose)| {
                if index == 0 {
                    return *pose;
                }
                let center =
                    pose.camera_centre() + Vec3F64::new(0.1 * index as f64, -0.05, 0.08) * scale;
                let rotation =
                    pose.rotation * SO3F64::exp(Vec3F64::new(0.05, -0.04, 0.03)).matrix();
                Pose3d::new(rotation, -(rotation * center))
            })
            .collect()
    }

    fn max_pose_error(actual: &[Pose3d], expected: &[Pose3d]) -> f64 {
        actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual.camera_centre() - expected.camera_centre()).length())
            .fold(0.0, f64::max)
    }

    fn normal_cost(poses: &[Pose3d], edges: &[PgoEdge]) -> f64 {
        edges
            .iter()
            .map(|edge| {
                let (rho, omega) = (edge.t_ab_meas.inverse()
                    * (se3(&poses[edge.pose_b]) * se3(&poses[edge.pose_a]).inverse()))
                .log();
                let residual =
                    Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z) * edge.weight;
                residual.norm_squared()
            })
            .sum()
    }

    fn local_cost(poses: &[Pose3d], edges: &[PgoEdge], reference: SE3F64) -> f64 {
        let reference_inv = reference.inverse();
        edges
            .iter()
            .map(|edge| {
                let t_a = se3(&poses[edge.pose_a]) * reference_inv;
                let t_b = se3(&poses[edge.pose_b]) * reference_inv;
                let (rho, omega) = (edge.t_ab_meas.inverse() * (t_b * t_a.inverse())).log();
                let residual =
                    Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z) * edge.weight;
                residual.norm_squared()
            })
            .sum()
    }

    fn edge_residual(poses: &[Pose3d], edge: &PgoEdge) -> f64 {
        let (rho, omega) = (edge.t_ab_meas.inverse()
            * (se3(&poses[edge.pose_b]) * se3(&poses[edge.pose_a]).inverse()))
        .log();
        Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z).norm()
    }

    fn solve(poses: &[Pose3d], edges: &[PgoEdge], fixed: &[usize]) -> Result<PgoResult, PgoError> {
        pose_graph_optimize(poses, edges, fixed, &PgoParams::default())
    }

    #[test]
    fn analytic_jacobians_match_finite_differences() {
        const ANGLES: [f64; 4] = [0.01, 1.0, 2.6, PI - 1e-3];
        const EPSILON: f64 = 1e-6;
        let truth: Vec<Pose3d> = (0..5)
            .map(|index| pose_at(0.0, Vec3F64::new(index as f64, 0.0, 0.0)))
            .collect();
        let edges: Vec<PgoEdge> = (0..4)
            .map(|index| PgoEdge {
                pose_a: index,
                pose_b: index + 1,
                t_ab_meas: measurement(&truth, index, index + 1),
                weight: 1.0,
            })
            .collect();
        let axis = Vec3F64::new(0.3, -0.2, 1.0).normalize();

        for angle in ANGLES {
            let mut poses = truth.clone();
            for (index, pose) in poses.iter_mut().enumerate().skip(1) {
                let rotation = pose.rotation * SO3F64::exp(axis * (angle * index as f64)).matrix();
                let center = pose.camera_centre() + Vec3F64::new(0.1 * index as f64, -0.05, 0.08);
                *pose = Pose3d::new(rotation, -(rotation * center));
            }
            let local_se3: Vec<SE3F64> = poses.iter().map(se3).collect();
            let graph = Graph::new(local_se3.clone(), &local_se3, &edges, &[]).expect("graph");
            let states = graph.initial_states();

            for (edge_index, edge) in graph.edges.iter().enumerate() {
                let t_a = *graph.pose(&edge.a, &states);
                let t_b = *graph.pose(&edge.b, &states);
                let (_, omega) = edge.raw_residual(&t_a, &t_b);
                assert!(
                    (omega.length() - angle).abs() < 1e-9,
                    "{angle}: edge {edge_index} residual rotation {}",
                    omega.length()
                );
                let linearization = edge.linearize(&t_a, &t_b);

                for axis_index in 0..DOF {
                    let mut plus = [0.0; DOF];
                    let mut minus = [0.0; DOF];
                    plus[axis_index] = EPSILON;
                    minus[axis_index] = -EPSILON;
                    let a_plus = SE3F64::lplus(
                        Vec3F64::new(plus[0], plus[1], plus[2]),
                        Vec3F64::new(plus[3], plus[4], plus[5]),
                        &t_a,
                    );
                    let a_minus = SE3F64::lplus(
                        Vec3F64::new(minus[0], minus[1], minus[2]),
                        Vec3F64::new(minus[3], minus[4], minus[5]),
                        &t_a,
                    );
                    let finite_difference = (edge.residual(&a_plus, &t_b)
                        - edge.residual(&a_minus, &t_b))
                        / (2.0 * EPSILON);
                    for row in 0..DOF {
                        let expected = linearization.jac_a[(row, axis_index)];
                        assert!(
                            (finite_difference[row] - expected).abs() < 1e-4,
                            "{angle}: a[{row}, {axis_index}] finite {} analytic {expected}",
                            finite_difference[row]
                        );
                    }

                    let b_plus = SE3F64::lplus(
                        Vec3F64::new(plus[0], plus[1], plus[2]),
                        Vec3F64::new(plus[3], plus[4], plus[5]),
                        &t_b,
                    );
                    let b_minus = SE3F64::lplus(
                        Vec3F64::new(minus[0], minus[1], minus[2]),
                        Vec3F64::new(minus[3], minus[4], minus[5]),
                        &t_b,
                    );
                    let finite_difference = (edge.residual(&t_a, &b_plus)
                        - edge.residual(&t_a, &b_minus))
                        / (2.0 * EPSILON);
                    for row in 0..DOF {
                        let expected = linearization.jac_b[(row, axis_index)];
                        assert!(
                            (finite_difference[row] - expected).abs() < 1e-4,
                            "{angle}: b[{row}, {axis_index}] finite {} analytic {expected}",
                            finite_difference[row]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn loop_graph_converges_to_truth() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1.0);
        let result = solve(&initial, &edges, &[0]).expect("solve");

        assert!(result.converged);
        assert!(result.initial_cost > 1e-6);
        assert!(result.final_cost < result.initial_cost);
        assert!(max_pose_error(&result.poses, &truth) < 1e-8);
        assert_eq!(result.poses[0], initial[0]);
    }

    #[test]
    fn far_from_origin_converges_like_at_origin() {
        let origin_truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let origin_edges = loop_edges(&origin_truth);
        let origin_initial = perturbed(&origin_truth, 1.0);
        let origin = solve(&origin_initial, &origin_edges, &[0]).expect("origin solve");

        for offset in [
            Vec3F64::new(87.0, -43.5, 10.875),
            Vec3F64::new(1_000.0, -500.0, 125.0),
            Vec3F64::new(10_000.0, -5_000.0, 1_250.0),
            Vec3F64::new(16_384.0, -8_192.0, 2_048.0),
            Vec3F64::new(6_400_000.0, -3_200_000.0, 800_000.0),
        ] {
            let truth = square(offset, 1.0);
            let edges = loop_edges(&truth);
            let initial = perturbed(&truth, 1.0);
            let result = solve(&initial, &edges, &[0]).expect("far solve");
            assert!(result.converged, "{offset:?}");
            assert!(
                (result.initial_cost - origin.initial_cost).abs() < 1e-6 * origin.initial_cost,
                "{offset:?}"
            );
            assert!(max_pose_error(&result.poses, &truth) < 1e-6, "{offset:?}");
        }

        let scale = 1_000.0;
        let truth = square(Vec3F64::new(87.0, -43.5, 10.875), scale);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, scale);
        let result = solve(&initial, &edges, &[0]).expect("mm solve");
        assert!(result.converged);
        assert!(max_pose_error(&result.poses, &truth) < 1e-6 * scale);
    }

    #[test]
    fn small_weights_still_move_the_graph() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let mut edges = loop_edges(&truth);
        for edge in &mut edges {
            edge.weight *= 1e-8;
        }
        let initial = perturbed(&truth, 1.0);
        let result = solve(&initial, &edges, &[0]).expect("solve");
        assert!(result.converged);
        assert!(result.final_cost < result.initial_cost);
        assert!(max_pose_error(&result.poses, &truth) < 1e-6);
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        for params in [
            PgoParams {
                initial_lambda: 0.0,
                ..PgoParams::default()
            },
            PgoParams {
                cost_tolerance: -1.0,
                ..PgoParams::default()
            },
            PgoParams {
                gradient_tolerance: f64::NAN,
                ..PgoParams::default()
            },
        ] {
            assert!(matches!(
                pose_graph_optimize(&truth, &edges, &[0], &params),
                Err(PgoError::InvalidParameter { .. })
            ));
        }
    }

    #[test]
    fn exact_measurements_stop_immediately() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let result = solve(&truth, &edges, &[0]).expect("solve");
        assert!(result.converged);
        assert_eq!(result.iterations, 0);
        assert!(result.initial_cost < 1e-20);
        assert_eq!(result.final_cost, result.initial_cost);
    }

    #[test]
    fn consistent_measurements_converge_in_a_few_trials() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1e-3);
        let result = solve(&initial, &edges, &[0]).expect("solve");
        assert!(result.converged);
        assert!(result.iterations >= 1);
        assert!(result.iterations <= 5, "{}", result.iterations);
        assert!(result.final_cost < result.initial_cost);
    }

    #[test]
    fn fixed_and_isolated_poses_are_unchanged() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let mut initial = perturbed(&truth, 1.0);
        initial[2] = truth[2];
        let isolated = pose_at(0.3, Vec3F64::new(5.0, 5.0, 5.0));
        initial.push(isolated);
        let result = solve(&initial, &edges, &[0, 2]).expect("solve");
        assert_eq!(result.poses[0], initial[0]);
        assert_eq!(result.poses[2], initial[2]);
        assert_eq!(result.poses[4], isolated);
    }

    #[test]
    fn constant_edges_add_constant_cost() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let self_loop = PgoEdge {
            pose_a: 1,
            pose_b: 1,
            t_ab_meas: SE3F64::new(
                SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.4)),
                Vec3F64::new(0.1, 0.2, 0.3),
            ),
            weight: 1.0,
        };
        let fixed_fixed = PgoEdge {
            pose_a: 0,
            pose_b: 2,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.2, -0.1, 0.3)),
            weight: 1.0,
        };
        let zero_weight = PgoEdge {
            pose_a: 1,
            pose_b: 3,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.5, 0.0, 0.0)),
            weight: 0.0,
        };
        let mut edges = loop_edges(&truth);
        edges.extend([self_loop, fixed_fixed, zero_weight]);

        let mut initial = perturbed(&truth, 1.0);
        initial[2] = truth[2];
        let result = solve(&initial, &edges, &[0, 2]).expect("solve");
        assert!((result.initial_cost - normal_cost(&initial, &edges)).abs() < 1e-12);
        assert!((result.final_cost - normal_cost(&result.poses, &edges)).abs() < 1e-12);
        assert!(result.final_cost < result.initial_cost);
        assert_eq!(result.poses[0], initial[0]);
        assert_eq!(result.poses[2], initial[2]);

        assert!(matches!(
            pose_graph_optimize(
                &initial,
                &[self_loop, fixed_fixed, zero_weight],
                &[0, 2],
                &PgoParams::default(),
            ),
            Err(PgoError::NoFreePoses)
        ));
    }

    #[test]
    fn out_of_range_edge_indices_are_rejected() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let initial = perturbed(&truth, 1.0);
        for bad in [
            PgoEdge {
                pose_a: 99,
                pose_b: 0,
                t_ab_meas: SE3F64::IDENTITY,
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 0,
                pose_b: 100,
                t_ab_meas: SE3F64::IDENTITY,
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 101,
                pose_b: 0,
                t_ab_meas: SE3F64::IDENTITY,
                weight: f64::NAN,
            },
        ] {
            assert!(matches!(
                solve(&initial, &[bad], &[0]),
                Err(PgoError::EdgeOutOfRange { .. })
            ));
        }
    }

    #[test]
    fn out_of_range_fixed_indices_are_rejected() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1.0);
        assert!(matches!(
            solve(&initial, &edges, &[0, 42]),
            Err(PgoError::FixedPoseOutOfRange {
                index: 42,
                num_poses: 4
            })
        ));
    }

    #[test]
    fn negative_weights_are_rejected() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let mut edges = loop_edges(&truth);
        edges[0].weight = -1.0;
        let initial = perturbed(&truth, 1.0);
        assert!(matches!(
            solve(&initial, &edges, &[0]),
            Err(PgoError::NegativeWeight { edge: 0 })
        ));
    }

    #[test]
    fn zero_weight_nan_measurement_is_ignored() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let mut edges = loop_edges(&truth);
        edges.push(PgoEdge {
            pose_a: 1,
            pose_b: 3,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(f64::NAN, 0.0, 0.0)),
            weight: 0.0,
        });
        let initial = perturbed(&truth, 1.0);
        let result = solve(&initial, &edges, &[0]).expect("zero-weight NaN edge is ignored");
        assert!(result.converged);
        assert!(max_pose_error(&result.poses, &truth) < 1e-8);
    }

    #[test]
    fn damping_shrunk_steps_do_not_converge_without_a_small_gradient() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1.0);
        let params = PgoParams {
            max_iterations: 4,
            // High but below LAMBDA_MAX, so the first tiny step is accepted
            // rather than the solve failing at the damping ceiling.
            initial_lambda: 1e9,
            ..PgoParams::default()
        };
        let result = pose_graph_optimize(&initial, &edges, &[0], &params).expect("solve");
        assert!(
            result.final_cost < result.initial_cost,
            "the tiny step must be accepted"
        );
        assert!(
            !result.converged,
            "a tiny, heavily damped accepted step must not count as convergence"
        );
        assert!(result.iterations > 0);
        assert!(result.final_cost > result.initial_cost * 0.5);
        assert!(max_pose_error(&result.poses, &truth) > 0.01);
    }

    #[test]
    fn unanchored_component_is_anchored_at_its_reference() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1.0);
        let result = solve(&initial, &edges, &[]).expect("solve");
        assert!(result.converged);
        assert_eq!(result.poses[0], initial[0]);
        assert!(max_pose_error(&result.poses, &truth) < 1e-8);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        assert!(matches!(
            pose_graph_optimize(&[], &edges, &[], &PgoParams::default()),
            Err(PgoError::EmptyPoses)
        ));
        assert!(matches!(
            pose_graph_optimize(&truth, &[], &[], &PgoParams::default()),
            Err(PgoError::EmptyEdges)
        ));

        let mut bad_pose = truth.clone();
        bad_pose[1].translation.x = f64::NAN;
        assert!(matches!(
            pose_graph_optimize(&bad_pose, &edges, &[0], &PgoParams::default()),
            Err(PgoError::NonFinitePose { pose: 1 })
        ));

        let mut bad_edge = edges.clone();
        bad_edge[0].weight = f64::NAN;
        assert!(matches!(
            pose_graph_optimize(&truth, &bad_edge, &[0], &PgoParams::default()),
            Err(PgoError::NonFiniteEdge { edge: 0 })
        ));

        let all_fixed: Vec<usize> = (0..truth.len()).collect();
        assert!(matches!(
            pose_graph_optimize(&truth, &edges, &all_fixed, &PgoParams::default()),
            Err(PgoError::NoFreePoses)
        ));
    }

    #[test]
    fn weight_scales_the_cost_quadratically() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let mut heavier = edges.clone();
        for edge in &mut heavier {
            edge.weight *= 3.0;
        }
        let initial = perturbed(&truth, 1.0);
        let light = solve(&initial, &edges, &[0]).expect("light");
        let heavy = solve(&initial, &heavier, &[0]).expect("heavy");
        assert!((heavy.initial_cost - 9.0 * light.initial_cost).abs() < 1e-9 * heavy.initial_cost);
        assert!(max_pose_error(&light.poses, &heavy.poses) < 1e-9);
    }

    #[test]
    fn max_iterations_caps_and_reports_not_converged() {
        let truth = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1.0);
        let params = PgoParams {
            max_iterations: 1,
            ..PgoParams::default()
        };
        let result = pose_graph_optimize(&initial, &edges, &[0], &params).expect("solve");
        assert!(!result.converged);
        assert!(result.iterations <= 1);
        assert!(result.final_cost <= result.initial_cost);
    }

    #[test]
    fn unit_scale_recovers_consistent_measurements() {
        let truth_m = square(Vec3F64::new(0.0, 0.0, 0.0), 1.0);
        let truth_mm = square(Vec3F64::new(0.0, 0.0, 0.0), 1_000.0);
        let edges_m = loop_edges(&truth_m);
        let edges_mm = loop_edges(&truth_mm);
        let initial_m = perturbed(&truth_m, 1.0);
        let initial_mm = perturbed(&truth_mm, 1_000.0);
        let metric = solve(&initial_m, &edges_m, &[0]).expect("metric");
        let millimetres = solve(&initial_mm, &edges_mm, &[0]).expect("mm");

        assert!(metric.converged && millimetres.converged);
        let metric_error = max_pose_error(&metric.poses, &truth_m);
        let millimetre_error = max_pose_error(&millimetres.poses, &truth_mm) / 1_000.0;
        assert!((metric_error - millimetre_error).abs() < 1e-6);
        assert!(metric.final_cost < 1e-6 * metric.initial_cost);
        assert!(millimetres.final_cost < 1e-6 * millimetres.initial_cost);
    }

    #[test]
    fn scalar_weights_are_unit_dependent_on_an_inconsistent_loop() {
        let truth_m = square(Vec3F64::ZERO, 1.0);
        let truth_mm = square(Vec3F64::ZERO, 1_000.0);
        let mut edges_m = loop_edges(&truth_m);
        let mut edges_mm = loop_edges(&truth_mm);
        // The loop edge (0, 3) disagrees with the chain by 0.2 m.
        edges_m[3].t_ab_meas.t += Vec3F64::new(0.2, 0.0, 0.0);
        edges_mm[3].t_ab_meas.t += Vec3F64::new(200.0, 0.0, 0.0);

        let metric = solve(&perturbed(&truth_m, 1.0), &edges_m, &[0]).expect("metric");
        let millimetres = solve(&perturbed(&truth_mm, 1_000.0), &edges_mm, &[0]).expect("mm");
        assert!(metric.converged && millimetres.converged);

        let metric_center = metric.poses[3].camera_centre();
        let millimetre_center = millimetres.poses[3].camera_centre() / 1_000.0;
        let difference = (metric_center - millimetre_center).length();
        assert!(
            difference > 1e-6,
            "scalar weights made the two scales agree: {difference:e}"
        );
    }

    #[test]
    fn monocular_orbit_loop_closes() {
        let truth: Vec<Pose3d> = (0..30)
            .map(|index| {
                let angle = index as f64 * 2.0 * PI / 30.0;
                let center =
                    Vec3F64::new(2.0 * angle.cos(), 2.0 * angle.sin(), 0.05 * index as f64);
                pose_at(angle + FRAC_PI_2, center)
            })
            .collect();
        let mut initial: Vec<Pose3d> = truth
            .iter()
            .enumerate()
            .map(|(index, pose)| {
                let drift = index as f64;
                let center = pose.camera_centre()
                    + Vec3F64::new(0.01 * drift, -0.005 * drift, 0.002 * drift);
                let rotation = pose.rotation
                    * SO3F64::exp(Vec3F64::new(0.002 * drift, -0.001 * drift, 0.003 * drift))
                        .matrix();
                Pose3d::new(rotation, -(rotation * center))
            })
            .collect();
        initial[0] = truth[0];

        let mut edges: Vec<PgoEdge> = (0..29)
            .map(|index| PgoEdge {
                pose_a: index,
                pose_b: index + 1,
                t_ab_meas: measurement(&initial, index, index + 1),
                weight: 1.0,
            })
            .collect();
        let mut loop_edge = PgoEdge {
            pose_a: 0,
            pose_b: 29,
            t_ab_meas: measurement(&truth, 0, 29),
            weight: 0.5,
        };
        let baseline = (initial[0].camera_centre() - initial[29].camera_centre()).length();
        let direction = loop_edge.t_ab_meas.t / loop_edge.t_ab_meas.t.length();
        loop_edge.t_ab_meas.t = direction * baseline;
        edges.push(loop_edge);

        let before = edge_residual(&initial, &edges[29]);
        let result = solve(&initial, &edges, &[0]).expect("solve");
        let after = edge_residual(&result.poses, &edges[29]);
        assert!(result.converged);
        assert!(after < before, "loop residual {before} -> {after}");
        assert!(result.final_cost < result.initial_cost);
        assert!(max_pose_error(&result.poses, &truth) < max_pose_error(&initial, &truth));
    }

    #[test]
    fn costs_match_an_independent_recomputation() {
        let truth = square(Vec3F64::new(3.0, -2.0, 0.5), 1.0);
        let mut edges = loop_edges(&truth);
        edges.push(PgoEdge {
            pose_a: 2,
            pose_b: 2,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.3, -0.2, 0.1)),
            weight: 0.75,
        });
        let initial = perturbed(&truth, 1.0);
        let result = solve(&initial, &edges, &[0]).expect("solve");
        assert!((result.initial_cost - normal_cost(&initial, &edges)).abs() < 1e-12);
        assert!((result.final_cost - normal_cost(&result.poses, &edges)).abs() < 1e-12);
    }

    #[test]
    fn solve_is_deterministic() {
        let truth = square(Vec3F64::new(1.0, 2.0, 3.0), 1.0);
        let edges = loop_edges(&truth);
        let initial = perturbed(&truth, 1.0);
        let first = solve(&initial, &edges, &[0]).expect("first");
        let second = solve(&initial, &edges, &[0]).expect("second");
        assert_eq!(first.poses, second.poses);
        assert_eq!(first.initial_cost, second.initial_cost);
        assert_eq!(first.final_cost, second.final_cost);
        assert_eq!(first.iterations, second.iterations);
        assert_eq!(first.converged, second.converged);
    }

    #[test]
    fn matches_kornia_slam_lap_golden() {
        // kornia-slam's 24-keyframe drifting square lap (`drifting_lap_map` in
        // its `loop_closure/tests.rs`) with its two loop edges at weight 0.5.
        // The reference arrays are kornia-slam's f32 solver output on that
        // graph (`pose_graph_output_matches_its_golden_fingerprint`), printed
        // once from kornia-slam `upstream/main` (commit 1b346e6) by adding a
        // print to that test; it only pins a fingerprint, so the values are
        // recorded here.
        const SLAM: [(usize, [f64; 3]); 4] = [
            (6, [0.384_557_78, 0.580_773_17, 2.735_000_6]),
            (12, [2.632_081, -1.884_942_2, -0.930_136_56]),
            (18, [-0.626_423_1, -2.006_812_1, 0.350_632_1]),
            (23, [-0.217_562_42, 0.356_705_3, 0.336_248_34]),
        ];
        // Column-major rotations from the same kornia-slam f32 reference run.
        const SLAM_ROT: [(usize, [f64; 9]); 4] = [
            (
                6,
                [
                    -0.582_546_6,
                    -0.402_570_8,
                    -0.706_099_7,
                    -0.394_602_06,
                    0.899_557_2,
                    -0.187_312_81,
                    0.710_583_75,
                    0.169_509_95,
                    -0.682_889_2,
                ],
            ),
            (
                12,
                [
                    -0.324_528_93,
                    -0.545_133_35,
                    0.772_987_84,
                    -0.183_481_51,
                    0.837_977_77,
                    0.513_933_6,
                    -0.927_909_0,
                    0.024_957_404,
                    -0.371_969_82,
                ],
            ),
            (
                18,
                [
                    0.895_875_75,
                    -0.203_788_7,
                    -0.394_812_38,
                    0.274_481_42,
                    0.952_610_1,
                    0.131_125_72,
                    0.349_380_28,
                    -0.225_841_02,
                    0.909_356_46,
                ],
            ),
            (
                23,
                [
                    0.317_091_3,
                    -0.055_018_388,
                    -0.946_797_67,
                    0.157_180_01,
                    0.987_558_54,
                    -0.004_745_975,
                    0.935_279_3,
                    -0.147_312_78,
                    0.321_794_03,
                ],
            ),
        ];
        const TOLERANCE_M: f64 = 5e-4;
        const TOLERANCE_RAD: f64 = 1e-3;

        let gravity_axis = Vec3F64::new(0.1, -9.7, 0.4).normalize();
        let tilt = SO3F64::exp(Vec3F64::new(0.04, -0.03, 0.02)).matrix();
        let truth: Vec<Pose3d> = (0..24)
            .map(|index| {
                let side = index / 6;
                let along = (index % 6) as f64 * 0.5;
                let (x, y) = match side {
                    0 => (along, 0.0),
                    1 => (3.0, along),
                    2 => (3.0 - along, 3.0),
                    _ => (0.0, 3.0 - along),
                };
                let drift = index as f64;
                let yaw = side as f64 * FRAC_PI_2 + 0.004 * drift;
                let rotation = tilt * SO3F64::exp(gravity_axis * -yaw).matrix();
                let center = Vec3F64::new(x + 0.01 * drift, y - 0.006 * drift, 0.002 * drift);
                Pose3d::new(rotation, -(rotation * center))
            })
            .collect();
        let mut edges: Vec<PgoEdge> = (0..23)
            .map(|index| PgoEdge {
                pose_a: index,
                pose_b: index + 1,
                t_ab_meas: measurement(&truth, index, index + 1),
                weight: 1.0,
            })
            .collect();
        let quarter = SO3F64::exp(gravity_axis * -FRAC_PI_2);
        for (a, b, translation) in [
            (1, 23, Vec3F64::new(0.1, -0.2, 0.05)),
            (0, 22, Vec3F64::new(-0.3, 0.4, 0.0)),
        ] {
            edges.push(PgoEdge {
                pose_a: a,
                pose_b: b,
                t_ab_meas: SE3F64::new(quarter, translation),
                weight: 0.5,
            });
        }

        let result = solve(&truth, &edges, &[0]).expect("solve");
        assert!(result.converged);
        assert!(result.iterations <= 12, "{}", result.iterations);
        for (index, expected) in SLAM {
            let error = (result.poses[index].translation - Vec3F64::from_array(expected)).length();
            assert!(error < TOLERANCE_M, "pose {index}: {error:e}");
            assert!((result.poses[index].translation - truth[index].translation).length() > 0.05);
        }
        for (index, expected) in SLAM_ROT {
            let expected = Mat3F64::from_cols_array(&expected);
            let delta = result.poses[index].rotation.transpose() * expected;
            let trace = delta.x_axis().x + delta.y_axis().y + delta.z_axis().z;
            let angle = (((trace - 1.0) * 0.5).clamp(-1.0, 1.0)).acos();
            assert!(angle < TOLERANCE_RAD, "pose {index}: {angle:e} rad");
        }
    }

    #[test]
    fn combined_constant_cost_overflow_is_rejected() {
        let huge = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1e154, 0.0, 0.0));
        let poses = [Pose3d::IDENTITY, Pose3d::IDENTITY];
        let edges = [
            PgoEdge {
                pose_a: 0,
                pose_b: 1,
                t_ab_meas: SE3F64::IDENTITY,
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 0,
                pose_b: 0,
                t_ab_meas: huge,
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 1,
                pose_b: 1,
                t_ab_meas: huge,
                weight: 1.0,
            },
        ];
        assert!(matches!(
            pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default()),
            Err(PgoError::NonFiniteCost)
        ));
    }

    #[test]
    fn constant_edge_cost_overflow_is_rejected() {
        let huge = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1e200, 0.0, 0.0));
        let poses = [Pose3d::IDENTITY, Pose3d::IDENTITY];
        let edges = [
            PgoEdge {
                pose_a: 0,
                pose_b: 1,
                t_ab_meas: SE3F64::IDENTITY,
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 0,
                pose_b: 0,
                t_ab_meas: huge,
                weight: 1.0,
            },
        ];
        assert!(matches!(
            pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default()),
            Err(PgoError::NonFiniteCost)
        ));
    }

    #[test]
    fn zero_weight_edges_are_ignored_without_evaluating_their_residual() {
        let poses = [
            Pose3d::IDENTITY,
            Pose3d::IDENTITY,
            Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1e308, 0.0, 0.0)),
            Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-1e308, 0.0, 0.0)),
        ];
        let edges = [
            PgoEdge {
                pose_a: 0,
                pose_b: 1,
                t_ab_meas: SE3F64::IDENTITY,
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 2,
                pose_b: 3,
                t_ab_meas: SE3F64::IDENTITY,
                weight: 0.0,
            },
        ];
        let result = solve(&poses, &edges, &[0]).expect("zero-weight edge must be skipped");
        assert_eq!(result.poses[2], poses[2]);
        assert_eq!(result.poses[3], poses[3]);
    }

    #[test]
    fn huge_weight_gradient_still_takes_a_step() {
        let poses = [
            Pose3d::IDENTITY,
            Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-2.0, 0.0, 0.0)),
        ];
        let edges = [PgoEdge {
            pose_a: 0,
            pose_b: 1,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(-1.0, 0.0, 0.0)),
            weight: 1e80,
        }];
        let result = solve(&poses, &edges, &[0]).expect("solve");
        assert!(result.converged);
        assert!(result.iterations >= 1);
        assert!((result.poses[1].translation.x + 1.0).abs() < 1e-6);
    }

    #[test]
    fn multi_component_translation_does_not_change_the_stop() {
        let truth_a = [
            pose_at(0.0, Vec3F64::ZERO),
            pose_at(0.0, Vec3F64::new(1.0, 0.0, 0.0)),
        ];
        let truth_b = [
            pose_at(0.0, Vec3F64::new(1e6, 0.0, 0.0)),
            pose_at(0.0, Vec3F64::new(1e6 + 1.0, 0.0, 0.0)),
        ];
        let initial_b = pose_at(0.0, Vec3F64::new(1e6 + 1.0, 1e-9, 0.0));
        let poses = [truth_a[0], truth_a[1], truth_b[0], initial_b];
        let edges = [
            PgoEdge {
                pose_a: 0,
                pose_b: 1,
                t_ab_meas: measurement(&truth_a, 0, 1),
                weight: 1.0,
            },
            PgoEdge {
                pose_a: 2,
                pose_b: 3,
                t_ab_meas: measurement(&truth_b, 0, 1),
                weight: 1.0,
            },
        ];
        let result = solve(&poses, &edges, &[0, 2]).expect("solve");
        assert!(result.converged);
        assert!(result.iterations >= 1, "{}", result.iterations);
        let error = (result.poses[3].camera_centre() - truth_b[1].camera_centre()).length();
        assert!(error < 5e-10, "{error:e}");
    }

    #[test]
    fn final_cost_matches_the_returned_poses_at_a_large_offset() {
        let truth = square(Vec3F64::new(1e12, 0.0, 0.0), 1.0);
        let edges = loop_edges(&truth);
        let mut initial = truth.clone();
        for (index, pose) in initial.iter_mut().enumerate().skip(1) {
            let center = pose.camera_centre() + Vec3F64::new(1e-7 * index as f64, 0.0, 0.0);
            *pose = Pose3d::new(pose.rotation, -(pose.rotation * center));
        }
        let result = solve(&initial, &edges, &[0]).expect("solve");
        assert!(result.converged);
        let packed = local_cost(&result.poses, &edges, se3(&initial[0]));
        assert!(
            (result.final_cost - packed).abs() < 1e-15,
            "reported {}, packed {}",
            result.final_cost,
            packed
        );
    }
}
