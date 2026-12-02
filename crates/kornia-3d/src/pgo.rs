//! SE(3) pose graph optimization in `f64`.
//!
//! Each constraint is a [`PgoEdge`] linking two world→camera poses `T_a`,
//! `T_b` with a measured relative transform `M = T_ab_meas` (cam_a → cam_b).
//! Its 6-dimensional residual, in the `[υ; ω]` tangent order of [`SE3F64`], is
//!
//! ```text
//!     r = S · log(M⁻¹ · T_b · T_a⁻¹)
//! ```
//!
//! with `S` the edge's square-root information. The solver minimises
//! `Σ ρ(‖r‖²)`, where `ρ(s) = s` for least squares and
//! `ρ(s) = c² · ln(1 + s / c²)` for an edge with a Cauchy scale `c`.
//!
//! # Parameterisation
//!
//! Poses move by a left perturbation `T ← Exp(δ) · T`, a twist in the camera
//! frame. With `E = M⁻¹ · T_b · T_a⁻¹ = Exp(r)` the Jacobians are analytic:
//!
//! ```text
//!     ∂r/∂δ_a = −S · Jᵣ⁻¹(r)
//!     ∂r/∂δ_b =  S · Jₗ⁻¹(r) · Ad(M⁻¹)
//! ```
//!
//! Both depend only on the residual and the measurement, never on the absolute
//! poses, so the normal equations do not change when the whole graph is moved
//! far from the world origin.
//!
//! The solver is Levenberg–Marquardt with additive damping on the block-sparse
//! normal equations, factorised by `faer`'s sparse Cholesky with the symbolic
//! analysis reused across iterations. Robust edges use iteratively reweighted
//! least squares: the Cauchy weight `ρ'(‖r‖²)` scales each edge's normal block.

use std::collections::HashMap;

use faer::prelude::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};
use kornia_algebra::{Mat6F64, Vec3F64, Vec6F64, SE3F64, SO3F64};
use thiserror::Error;

use crate::pose::Pose3d;
use crate::ransac::{CauchyKernel, RobustKernel};

/// Tangent dimension of SE(3).
const DOF: usize = 6;
/// Factor by which LM damping grows after a rejected step and shrinks after an
/// accepted one.
const LAMBDA_FACTOR: f64 = 10.0;
/// Smallest LM damping; keeps a gauge-free graph factorisable.
const LAMBDA_MIN: f64 = 1e-12;
/// LM gives up once damping exceeds this.
const LAMBDA_MAX: f64 = 1e12;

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
    /// An edge references a pose that does not exist.
    #[error("edge {edge} references pose {pose}, but there are {num_poses} poses")]
    EdgePoseOutOfRange {
        /// Index of the offending edge.
        edge: usize,
        /// The out-of-range pose index.
        pose: usize,
        /// Number of poses.
        num_poses: usize,
    },
    /// A fixed pose index does not exist.
    #[error("fixed pose index {index} is out of range for {num_poses} poses")]
    FixedPoseOutOfRange {
        /// The out-of-range index.
        index: usize,
        /// Number of poses.
        num_poses: usize,
    },
    /// A pose has a non-finite rotation or translation.
    #[error("pose {pose} is not finite")]
    NonFinitePose {
        /// Index of the offending pose.
        pose: usize,
    },
    /// An edge has a non-finite measurement or square-root information.
    #[error("edge {edge} has a non-finite measurement or square-root information")]
    NonFiniteEdge {
        /// Index of the offending edge.
        edge: usize,
    },
    /// An edge has a Cauchy scale that is not finite and positive.
    #[error("edge {edge} has Cauchy scale {scale}; it must be finite and positive")]
    InvalidCauchyScale {
        /// Index of the offending edge.
        edge: usize,
        /// The rejected scale.
        scale: f64,
    },
    /// A parameter in [`PgoParams`] is out of range.
    #[error("invalid parameter {name} = {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// Every edge has both endpoints fixed, so there is nothing to optimise.
    #[error("no edge touches a free pose")]
    NoFreePoses,
    /// The cost at the initial poses is not finite.
    #[error("initial pose graph cost is not finite")]
    NonFiniteCost,
    /// The sparse normal equations could not be assembled or analysed.
    #[error("sparse normal equations: {0}")]
    Sparse(String),
}

/// One relative-pose edge of the graph.
///
/// Build it with [`PgoEdge::new`] and the `with_*` setters. Its residual is
/// `sqrt_information · log(t_ab_meas⁻¹ · T_b · T_a⁻¹)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgoEdge {
    /// Index of pose A in the poses slice.
    pub pose_a: usize,
    /// Index of pose B in the poses slice.
    pub pose_b: usize,
    /// Measured relative transform taking cam_a's frame to cam_b's frame, i.e.
    /// `T_b · T_a⁻¹` for world→camera `T_a`, `T_b`.
    pub t_ab_meas: SE3F64,
    /// Square-root information `S` (information `SᵀS`), rows and columns in
    /// `[υ; ω]` order. The identity for an unweighted edge.
    pub sqrt_information: Mat6F64,
    /// Cauchy scale `c` on the whitened squared residual; `None` is least
    /// squares.
    pub cauchy_scale: Option<f64>,
}

impl PgoEdge {
    /// An unweighted least-squares edge.
    ///
    /// # Arguments
    ///
    /// * `pose_a` - Index of pose A.
    /// * `pose_b` - Index of pose B.
    /// * `t_ab_meas` - Measured `T_b · T_a⁻¹` (cam_a → cam_b).
    ///
    /// # Returns
    ///
    /// An edge with identity square-root information and no robust kernel.
    ///
    /// # Errors
    ///
    /// This function is infallible; [`pose_graph_optimize`] validates edges.
    pub fn new(pose_a: usize, pose_b: usize, t_ab_meas: SE3F64) -> Self {
        Self {
            pose_a,
            pose_b,
            t_ab_meas,
            sqrt_information: Mat6F64::identity(),
            cauchy_scale: None,
        }
    }

    /// Sets the square-root information to `weight · I`, so the residual is
    /// scaled by `weight` and the cost by `weight²`.
    ///
    /// # Arguments
    ///
    /// * `weight` - Scalar residual weight.
    ///
    /// # Returns
    ///
    /// The edge with the new square-root information.
    ///
    /// # Errors
    ///
    /// This function is infallible; a non-finite weight is rejected by
    /// [`pose_graph_optimize`].
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.sqrt_information = Mat6F64::identity() * weight;
        self
    }

    /// Sets the full 6×6 square-root information `S`.
    ///
    /// # Arguments
    ///
    /// * `sqrt_information` - `S` with information `SᵀS`, in `[υ; ω]` order.
    ///
    /// # Returns
    ///
    /// The edge with the new square-root information.
    ///
    /// # Errors
    ///
    /// This function is infallible.
    pub fn with_sqrt_information(mut self, sqrt_information: Mat6F64) -> Self {
        self.sqrt_information = sqrt_information;
        self
    }

    /// Applies a Cauchy kernel with scale `c` to the whitened squared residual.
    ///
    /// # Arguments
    ///
    /// * `scale` - Cauchy scale `c`; must be finite and positive.
    ///
    /// # Returns
    ///
    /// The edge with the robust kernel set.
    ///
    /// # Errors
    ///
    /// This function is infallible; [`pose_graph_optimize`] rejects an invalid
    /// scale with [`PgoError::InvalidCauchyScale`].
    pub fn with_cauchy_scale(mut self, scale: f64) -> Self {
        self.cauchy_scale = Some(scale);
        self
    }
}

/// Parameters for [`pose_graph_optimize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgoParams {
    /// Maximum number of LM trials (accepted plus rejected steps).
    pub max_iterations: usize,
    /// Stop when an accepted step lowers the cost by less than this fraction.
    pub cost_tolerance: f64,
    /// Stop when the gradient norm falls below this.
    pub gradient_tolerance: f64,
    /// Stop when the step norm (stacked tangent, metres and radians) falls
    /// below this.
    pub step_tolerance: f64,
    /// Initial additive LM damping (λ).
    pub initial_lambda: f64,
}

impl Default for PgoParams {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            cost_tolerance: 1e-6,
            gradient_tolerance: 1e-10,
            step_tolerance: 1e-10,
            initial_lambda: 1e-3,
        }
    }
}

/// Result of [`pose_graph_optimize`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PgoResult {
    /// Optimised world→camera poses. Fixed poses and poses no edge touches are
    /// returned unchanged.
    pub poses: Vec<Pose3d>,
    /// Robust cost `Σ ρ(‖r‖²)` at the input poses.
    pub initial_cost: f64,
    /// Robust cost at the returned poses.
    pub final_cost: f64,
    /// LM trials evaluated (accepted plus rejected steps).
    pub iterations: usize,
    /// Whether a cost, gradient or step tolerance was met.
    pub converged: bool,
}

/// Solve an SE(3) pose graph with Levenberg–Marquardt in `f64`.
///
/// See the [module documentation](self) for the residual, the robust cost and
/// the parameterisation. Poses listed in `fixed_pose_indices` are held
/// constant; fix at least one pose (typically `[0]`) to remove the gauge
/// freedom, otherwise only the damping keeps the system solvable.
///
/// # Arguments
///
/// * `poses` - Initial world→camera poses.
/// * `edges` - Relative-pose constraints between `poses`.
/// * `fixed_pose_indices` - Poses to hold constant.
/// * `params` - Iteration cap, tolerances and initial damping.
///
/// # Returns
///
/// A [`PgoResult`] with the optimised poses and the initial and final cost.
///
/// # Errors
///
/// Returns [`PgoError`] when the inputs are empty, out of range or not finite,
/// when a Cauchy scale or parameter is invalid, when no edge touches a free
/// pose, or when the sparse normal equations cannot be analysed.
///
/// # Example
///
/// ```
/// use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
/// use kornia_3d::pose::Pose3d;
/// use kornia_algebra::{Mat3F64, SE3F64, Vec3F64};
///
/// // Pose 1 sits 1 m along x of pose 0, but starts at 0.8 m.
/// let poses = [
///     Pose3d::IDENTITY,
///     Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-0.8, 0.0, 0.0)),
/// ];
/// let t_10 = SE3F64::exp(Vec3F64::new(-1.0, 0.0, 0.0), Vec3F64::ZERO);
/// let edges = [PgoEdge::new(0, 1, t_10)];
///
/// let result = pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default())?;
/// assert!(result.converged);
/// assert!(result.final_cost < 1e-12 && result.initial_cost > 0.0);
/// assert!((result.poses[1].translation.x + 1.0).abs() < 1e-9);
/// # Ok::<(), kornia_3d::pgo::PgoError>(())
/// ```
pub fn pose_graph_optimize(
    poses: &[Pose3d],
    edges: &[PgoEdge],
    fixed_pose_indices: &[usize],
    params: &PgoParams,
) -> Result<PgoResult, PgoError> {
    validate_params(params)?;
    let graph = Graph::new(poses, edges, fixed_pose_indices)?;

    let mut states = graph.initial_states(poses)?;
    let initial_cost = graph.cost(&states).ok_or(PgoError::NonFiniteCost)?;
    let mut cost = initial_cost;
    let mut lambda = params.initial_lambda;
    let mut iterations = 0;
    let mut converged = false;
    let mut normal = NormalSystem::new(&graph)?;

    'outer: while iterations < params.max_iterations {
        normal.assemble(&graph, &states);
        if norm(&normal.gradient) < params.gradient_tolerance {
            converged = true;
            break;
        }
        loop {
            let Some(step) = normal.solve(lambda) else {
                // Not positive definite at this damping: damp harder.
                lambda *= LAMBDA_FACTOR;
                if lambda > LAMBDA_MAX {
                    break 'outer;
                }
                continue;
            };
            if norm(&step) < params.step_tolerance {
                converged = true;
                break 'outer;
            }
            let trial = graph.retract(&states, &step);
            iterations += 1;
            match graph.cost(&trial) {
                Some(trial_cost) if trial_cost < cost => {
                    let relative_decrease = (cost - trial_cost) / cost;
                    states = trial;
                    cost = trial_cost;
                    lambda = (lambda / LAMBDA_FACTOR).max(LAMBDA_MIN);
                    if relative_decrease < params.cost_tolerance {
                        converged = true;
                        break 'outer;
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

    let mut out_poses = poses.to_vec();
    for (pose, block) in out_poses.iter_mut().zip(&graph.pose_to_block) {
        if let Some(block) = *block {
            *pose = pose_from_se3(&states[block]);
        }
    }
    Ok(PgoResult {
        poses: out_poses,
        initial_cost,
        final_cost: cost,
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
    sqrt_information: Mat6F64,
    /// Cauchy `c²`, `None` for least squares.
    cauchy_c_sq: Option<f64>,
}

#[derive(Clone, Copy)]
enum Endpoint {
    Free(usize),
    Fixed(SE3F64),
}

struct Graph {
    edges: Vec<ActiveEdge>,
    /// Constant cost of self-loops and edges whose endpoints are both fixed.
    fixed_cost: f64,
    pose_to_block: Vec<Option<usize>>,
    num_blocks: usize,
}

/// Whitened residual, its Jacobians w.r.t. the free endpoints, and the IRLS
/// weight.
struct EdgeLinearization {
    residual: Vec6F64,
    jac_a: Mat6F64,
    jac_b: Mat6F64,
    weight: f64,
}

impl Graph {
    fn new(
        poses: &[Pose3d],
        edges: &[PgoEdge],
        fixed_pose_indices: &[usize],
    ) -> Result<Self, PgoError> {
        let num_poses = poses.len();
        if num_poses == 0 {
            return Err(PgoError::EmptyPoses);
        }
        if edges.is_empty() {
            return Err(PgoError::EmptyEdges);
        }
        let mut fixed = vec![false; num_poses];
        for &index in fixed_pose_indices {
            *fixed
                .get_mut(index)
                .ok_or(PgoError::FixedPoseOutOfRange { index, num_poses })? = true;
        }
        for (i, edge) in edges.iter().enumerate() {
            for pose in [edge.pose_a, edge.pose_b] {
                if pose >= num_poses {
                    return Err(PgoError::EdgePoseOutOfRange {
                        edge: i,
                        pose,
                        num_poses,
                    });
                }
            }
            if !se3_is_finite(&edge.t_ab_meas)
                || edge.sqrt_information.iter().any(|v| !v.is_finite())
            {
                return Err(PgoError::NonFiniteEdge { edge: i });
            }
            if let Some(scale) = edge.cauchy_scale {
                if !(scale.is_finite() && scale > 0.0) {
                    return Err(PgoError::InvalidCauchyScale { edge: i, scale });
                }
            }
        }

        let mut pose_to_block = vec![None; num_poses];
        let mut num_blocks = 0;
        for edge in edges.iter().filter(|e| e.pose_a != e.pose_b) {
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

        let mut se3 = Vec::with_capacity(num_poses);
        for (i, pose) in poses.iter().enumerate() {
            se3.push(se3_from_pose(pose).ok_or(PgoError::NonFinitePose { pose: i })?);
        }
        let endpoint = |pose: usize| match pose_to_block[pose] {
            Some(block) => Endpoint::Free(block),
            None => Endpoint::Fixed(se3[pose]),
        };

        let mut active = Vec::with_capacity(edges.len());
        let mut fixed_cost = 0.0;
        for (i, edge) in edges.iter().enumerate() {
            let t_ab_meas_inv = edge.t_ab_meas.inverse();
            let candidate = ActiveEdge {
                a: endpoint(edge.pose_a),
                b: endpoint(edge.pose_b),
                t_ab_meas_inv,
                ad_meas_inv: t_ab_meas_inv.adjoint(),
                sqrt_information: edge.sqrt_information,
                cauchy_c_sq: edge.cauchy_scale.map(|c| c * c),
            };
            // A self-loop's residual `log(M⁻¹)` does not depend on the pose.
            if edge.pose_a == edge.pose_b {
                fixed_cost += candidate
                    .cost(&se3[edge.pose_a], &se3[edge.pose_a])
                    .ok_or(PgoError::NonFiniteEdge { edge: i })?;
                continue;
            }
            match (candidate.a, candidate.b) {
                (Endpoint::Fixed(t_a), Endpoint::Fixed(t_b)) => {
                    fixed_cost += candidate
                        .cost(&t_a, &t_b)
                        .ok_or(PgoError::NonFiniteEdge { edge: i })?;
                }
                _ => active.push(candidate),
            }
        }

        Ok(Self {
            edges: active,
            fixed_cost,
            pose_to_block,
            num_blocks,
        })
    }

    fn initial_states(&self, poses: &[Pose3d]) -> Result<Vec<SE3F64>, PgoError> {
        let mut states = vec![SE3F64::IDENTITY; self.num_blocks];
        for (i, block) in self.pose_to_block.iter().enumerate() {
            if let Some(block) = *block {
                states[block] =
                    se3_from_pose(&poses[i]).ok_or(PgoError::NonFinitePose { pose: i })?;
            }
        }
        Ok(states)
    }

    fn pose<'s>(&self, endpoint: &'s Endpoint, states: &'s [SE3F64]) -> &'s SE3F64 {
        match endpoint {
            Endpoint::Free(block) => &states[*block],
            Endpoint::Fixed(t) => t,
        }
    }

    /// Total robust cost, or `None` if it is not finite.
    fn cost(&self, states: &[SE3F64]) -> Option<f64> {
        let mut total = self.fixed_cost;
        for edge in &self.edges {
            total += edge.cost(self.pose(&edge.a, states), self.pose(&edge.b, states))?;
        }
        total.is_finite().then_some(total)
    }

    /// `Exp(δ_i) · T_i` for every free block.
    fn retract(&self, states: &[SE3F64], step: &[f64]) -> Vec<SE3F64> {
        states
            .iter()
            .zip(step.as_chunks::<DOF>().0)
            .map(|(t, d)| {
                SE3F64::lplus(
                    Vec3F64::new(d[0], d[1], d[2]),
                    Vec3F64::new(d[3], d[4], d[5]),
                    t,
                )
            })
            .collect()
    }
}

impl ActiveEdge {
    /// Unwhitened residual `log(M⁻¹ · T_b · T_a⁻¹)` as `(υ, ω)`.
    fn raw_residual(&self, t_a: &SE3F64, t_b: &SE3F64) -> (Vec3F64, Vec3F64) {
        (self.t_ab_meas_inv * (*t_b * t_a.inverse())).log()
    }

    fn whiten(&self, (upsilon, omega): (Vec3F64, Vec3F64)) -> Vec6F64 {
        self.sqrt_information
            * Vec6F64::new(upsilon.x, upsilon.y, upsilon.z, omega.x, omega.y, omega.z)
    }

    fn robust_cost(&self, squared: f64) -> f64 {
        match self.cauchy_c_sq {
            Some(c_sq) => CauchyKernel.rho(squared, c_sq),
            None => squared,
        }
    }

    fn cost(&self, t_a: &SE3F64, t_b: &SE3F64) -> Option<f64> {
        let cost = self.robust_cost(self.whiten(self.raw_residual(t_a, t_b)).norm_squared());
        cost.is_finite().then_some(cost)
    }

    fn linearize(&self, t_a: &SE3F64, t_b: &SE3F64) -> EdgeLinearization {
        let (upsilon, omega) = self.raw_residual(t_a, t_b);
        let residual = self.whiten((upsilon, omega));
        let jac_a = -(self.sqrt_information * SE3F64::right_jacobian_inverse(upsilon, omega));
        let jac_b = self.sqrt_information
            * SE3F64::left_jacobian_inverse(upsilon, omega)
            * self.ad_meas_inv;
        let weight = match self.cauchy_c_sq {
            Some(c_sq) => CauchyKernel.weight(residual.norm_squared(), c_sq),
            None => 1.0,
        };
        EdgeLinearization {
            residual,
            jac_a,
            jac_b,
            weight,
        }
    }
}

// ───── Sparse normal equations ────────────────────────────────────────────

/// `H = Σ w JᵀJ` and `g = Σ w Jᵀr` over free blocks, with the sparse pattern
/// and its symbolic Cholesky built once.
struct NormalSystem {
    /// Lower-triangular blocks `H[row, col]`, `row ≥ col`.
    blocks: Vec<Mat6F64>,
    /// Per edge, the block slots `(aa, bb, ab)` it writes, where `ab` holds
    /// `H[max, min]` of its two free blocks.
    edge_slots: Vec<EdgeSlots>,
    gradient: Vec<f64>,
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
    /// Off-diagonal slot and whether `b` is the row block (`H[b, a]`).
    ab: Option<(usize, bool)>,
}

impl NormalSystem {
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
        let mut edge_slots = Vec::with_capacity(graph.edges.len());
        for edge in &graph.edges {
            let a = match edge.a {
                Endpoint::Free(i) => Some(i),
                Endpoint::Fixed(_) => None,
            };
            let b = match edge.b {
                Endpoint::Free(i) => Some(i),
                Endpoint::Fixed(_) => None,
            };
            let ab = match (a, b) {
                (Some(a), Some(b)) => Some((slot(a.max(b), a.min(b)), b > a)),
                _ => None,
            };
            edge_slots.push(EdgeSlots {
                a: a.map(|i| slot(i, i)),
                b: b.map(|i| slot(i, i)),
                ab,
            });
        }

        let dim = graph.num_blocks * DOF;
        let mut triplets = Vec::with_capacity(keys.len() * DOF * DOF);
        for &(row_block, col_block) in &keys {
            for r in 0..DOF {
                for c in 0..DOF {
                    let (row, col) = (row_block * DOF + r, col_block * DOF + c);
                    if row >= col {
                        triplets.push(Triplet::new(row, col, 0.0));
                    }
                }
            }
        }
        let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(dim, dim, &triplets)
            .map_err(|e| PgoError::Sparse(format!("{e:?}")))?;
        let mut value_source = Vec::with_capacity(triplets.len());
        {
            let symbolic = matrix.symbolic();
            let col_ptr = symbolic.col_ptr();
            let row_idx = symbolic.row_idx();
            for col in 0..dim {
                for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
                    let key = (row / DOF, col / DOF);
                    let slot = *slot_of
                        .get(&key)
                        .ok_or_else(|| PgoError::Sparse("pattern lost a block".into()))?;
                    value_source.push((slot, row % DOF, col % DOF, row == col));
                }
            }
        }
        let symbolic = SymbolicLlt::try_new(matrix.symbolic(), Side::Lower)
            .map_err(|e| PgoError::Sparse(format!("{e:?}")))?;

        Ok(Self {
            blocks: vec![Mat6F64::zeros(); keys.len()],
            edge_slots,
            gradient: vec![0.0; dim],
            matrix,
            value_source,
            symbolic,
        })
    }

    fn assemble(&mut self, graph: &Graph, states: &[SE3F64]) {
        self.blocks.iter_mut().for_each(|b| b.fill(0.0));
        self.gradient.iter_mut().for_each(|g| *g = 0.0);
        for (edge, slots) in graph.edges.iter().zip(&self.edge_slots) {
            let lin = edge.linearize(graph.pose(&edge.a, states), graph.pose(&edge.b, states));
            let wr = lin.residual * lin.weight;
            let wj_a = lin.jac_a * lin.weight;
            let wj_b = lin.jac_b * lin.weight;
            if let (Some(slot), Endpoint::Free(block)) = (slots.a, edge.a) {
                self.blocks[slot] += lin.jac_a.transpose() * wj_a;
                add_to(&mut self.gradient, block, &(lin.jac_a.transpose() * wr));
            }
            if let (Some(slot), Endpoint::Free(block)) = (slots.b, edge.b) {
                self.blocks[slot] += lin.jac_b.transpose() * wj_b;
                add_to(&mut self.gradient, block, &(lin.jac_b.transpose() * wr));
            }
            match slots.ab {
                Some((slot, true)) => self.blocks[slot] += lin.jac_b.transpose() * wj_a,
                Some((slot, false)) => self.blocks[slot] += lin.jac_a.transpose() * wj_b,
                None => {}
            }
        }
    }

    /// Solves `(H + λI) δ = −g`, or `None` if the factorisation or the step is
    /// not usable at this damping.
    fn solve(&mut self, lambda: f64) -> Option<Vec<f64>> {
        let values = self.matrix.val_mut();
        for (value, &(slot, r, c, diagonal)) in values.iter_mut().zip(&self.value_source) {
            *value = self.blocks[slot][(r, c)] + if diagonal { lambda } else { 0.0 };
        }
        let factor =
            Llt::try_new_with_symbolic(self.symbolic.clone(), self.matrix.as_ref(), Side::Lower)
                .ok()?;
        let mut rhs = Mat::from_fn(self.gradient.len(), 1, |row, _| -self.gradient[row]);
        factor.solve_in_place(&mut rhs);
        let step: Vec<f64> = (0..self.gradient.len()).map(|i| rhs[(i, 0)]).collect();
        step.iter().all(|v| v.is_finite()).then_some(step)
    }
}

fn add_to(gradient: &mut [f64], block: usize, value: &Vec6F64) {
    for (g, v) in gradient[block * DOF..(block + 1) * DOF]
        .iter_mut()
        .zip(value.iter())
    {
        *g += v;
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn validate_params(params: &PgoParams) -> Result<(), PgoError> {
    let checks = [
        ("cost_tolerance", params.cost_tolerance),
        ("gradient_tolerance", params.gradient_tolerance),
        ("step_tolerance", params.step_tolerance),
        ("initial_lambda", params.initial_lambda),
    ];
    for (name, value) in checks {
        if !(value.is_finite() && value >= 0.0) {
            return Err(PgoError::InvalidParameter { name, value });
        }
    }
    Ok(())
}

// ───── Pose3d ↔ SE3F64 ────────────────────────────────────────────────────

fn se3_is_finite(t: &SE3F64) -> bool {
    t.to_array().iter().all(|v| v.is_finite())
}

/// The rigid transform nearest `pose` in rotation (via its quaternion), or
/// `None` if it is not finite.
fn se3_from_pose(pose: &Pose3d) -> Option<SE3F64> {
    if !(pose.rotation.is_finite() && pose.translation.to_array().iter().all(|v| v.is_finite())) {
        return None;
    }
    let se3 = SE3F64::new(SO3F64::from_matrix(&pose.rotation), pose.translation);
    se3_is_finite(&se3).then_some(se3)
}

fn pose_from_se3(t: &SE3F64) -> Pose3d {
    Pose3d::new(t.r.matrix(), t.t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose_at(yaw: f64, center: Vec3F64) -> Pose3d {
        // World→camera: camera turned by `yaw` about z, centred at `center`.
        let r_wc = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)).matrix();
        let r_cw = r_wc.transpose();
        Pose3d::new(r_cw, -(r_cw * center))
    }

    fn se3(pose: &Pose3d) -> SE3F64 {
        se3_from_pose(pose).unwrap()
    }

    fn measurement(poses: &[Pose3d], a: usize, b: usize) -> SE3F64 {
        se3(&poses[b]) * se3(&poses[a]).inverse()
    }

    fn twist(v: [f64; 6]) -> SE3F64 {
        SE3F64::exp(
            Vec3F64::new(v[0], v[1], v[2]),
            Vec3F64::new(v[3], v[4], v[5]),
        )
    }

    /// A square loop of side 2 m with odometry and one loop-closure edge.
    fn square(offset: Vec3F64) -> Vec<Pose3d> {
        let corners = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)];
        corners
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                pose_at(
                    i as f64 * std::f64::consts::FRAC_PI_2,
                    Vec3F64::new(x, y, 0.1 * i as f64) + offset,
                )
            })
            .collect()
    }

    fn loop_edges(truth: &[Pose3d]) -> Vec<PgoEdge> {
        let n = truth.len();
        (0..n)
            .map(|i| PgoEdge::new(i, (i + 1) % n, measurement(truth, i, (i + 1) % n)))
            .collect()
    }

    fn perturbed(truth: &[Pose3d]) -> Vec<Pose3d> {
        truth
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i == 0 {
                    return *p;
                }
                let k = i as f64;
                pose_from_se3(&(twist([0.05 * k, -0.03, 0.02 * k, 0.01, -0.02 * k, 0.04]) * se3(p)))
            })
            .collect()
    }

    fn max_pose_error(a: &[Pose3d], b: &[Pose3d]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(p, q)| {
                let (u, w) = SE3F64::lminus(&se3(p), &se3(q));
                u.length().max(w.length())
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn analytic_jacobians_match_finite_differences() {
        const EPS: f64 = 1e-6;
        let t_a = twist([0.3, -1.2, 0.7, 0.4, -0.2, 0.9]);
        let t_b = twist([-0.5, 0.8, 1.1, -0.3, 0.6, 0.2]);
        let meas = twist([0.1, 0.2, -0.3, 0.2, 0.1, -0.4]);
        let mut sqrt_information = Mat6F64::identity() * 2.0;
        sqrt_information[(0, 3)] = 0.5;
        let edge = PgoEdge::new(0, 1, meas)
            .with_sqrt_information(sqrt_information)
            .with_cauchy_scale(1.0);
        let graph = Graph::new(&[Pose3d::IDENTITY; 2], &[edge], &[]).unwrap();
        let active = &graph.edges[0];
        let lin = active.linearize(&t_a, &t_b);

        for k in 0..DOF {
            let mut d = [0.0; DOF];
            d[k] = EPS;
            let plus = twist(d);
            d[k] = -EPS;
            let minus = twist(d);
            let fd_a = (active.whiten(active.raw_residual(&(plus * t_a), &t_b))
                - active.whiten(active.raw_residual(&(minus * t_a), &t_b)))
                / (2.0 * EPS);
            let fd_b = (active.whiten(active.raw_residual(&t_a, &(plus * t_b)))
                - active.whiten(active.raw_residual(&t_a, &(minus * t_b))))
                / (2.0 * EPS);
            for row in 0..DOF {
                assert!(
                    (lin.jac_a[(row, k)] - fd_a[row]).abs() < 1e-7,
                    "a ({row},{k})"
                );
                assert!(
                    (lin.jac_b[(row, k)] - fd_b[row]).abs() < 1e-7,
                    "b ({row},{k})"
                );
            }
        }
    }

    #[test]
    fn gradient_matches_cost_finite_difference() {
        const EPS: f64 = 1e-6;
        let truth = square(Vec3F64::ZERO);
        let poses = perturbed(&truth);
        let mut edges = loop_edges(&truth);
        edges[3] = edges[3].with_cauchy_scale(0.1).with_weight(3.0);
        let graph = Graph::new(&poses, &edges, &[0]).unwrap();
        let states = graph.initial_states(&poses).unwrap();
        let mut normal = NormalSystem::new(&graph).unwrap();
        normal.assemble(&graph, &states);
        let mut step = vec![0.0; normal.gradient.len()];
        for i in 0..step.len() {
            step[i] = EPS;
            let plus = graph.cost(&graph.retract(&states, &step)).unwrap();
            step[i] = -EPS;
            let minus = graph.cost(&graph.retract(&states, &step)).unwrap();
            step[i] = 0.0;
            // cost = Σρ(‖r‖²), so ∂cost/∂δ = 2 Σ w Jᵀr = 2 g.
            let fd = (plus - minus) / (2.0 * EPS);
            assert!((fd - 2.0 * normal.gradient[i]).abs() < 1e-5, "{i}: {fd}");
        }
    }

    #[test]
    fn consistent_measurement_has_zero_residual() {
        let truth = square(Vec3F64::ZERO);
        let edges = loop_edges(&truth);
        let result = pose_graph_optimize(&truth, &edges, &[0], &PgoParams::default()).unwrap();
        assert!(result.initial_cost < 1e-20);
        assert!(result.converged);
        assert_eq!(result.iterations, 0);
    }

    #[test]
    fn loop_graph_converges_to_truth() {
        let truth = square(Vec3F64::ZERO);
        let poses = perturbed(&truth);
        let edges = loop_edges(&truth);
        let result = pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default()).unwrap();
        assert!(result.converged);
        assert!(result.initial_cost > 1e-3);
        assert!(result.final_cost < 1e-16, "{}", result.final_cost);
        assert!(max_pose_error(&result.poses, &truth) < 1e-8);
        assert_eq!(result.poses[0], poses[0]);
    }

    // Regression for #1441: the f32 solver stopped converging once the graph sat
    // kilometres from the world origin.
    #[test]
    fn far_from_origin_converges_like_at_origin() {
        let edges = loop_edges(&square(Vec3F64::ZERO));
        let params = PgoParams::default();
        let near =
            pose_graph_optimize(&perturbed(&square(Vec3F64::ZERO)), &edges, &[0], &params).unwrap();
        // 1 km to 1000 km. Up to 10 km the solve takes the same steps as at the
        // origin; further out the absolute coordinates' rounding (~1e-10 m at
        // 1000 km) sets a cost floor that costs a few rejected trials.
        for (offset, same_trials) in [(1e3, true), (1e4, true), (1e6, false)] {
            let offset = Vec3F64::new(offset, -0.5 * offset, 0.25 * offset);
            let truth = square(offset);
            let far = pose_graph_optimize(&perturbed(&truth), &edges, &[0], &params).unwrap();
            assert!(far.converged);
            assert!((far.initial_cost - near.initial_cost).abs() < 1e-6 * near.initial_cost);
            if same_trials {
                assert_eq!(far.iterations, near.iterations);
            }
            assert!(max_pose_error(&far.poses, &truth) < 1e-8);
        }
    }

    #[test]
    fn cauchy_down_weights_a_false_loop_edge() {
        let truth = square(Vec3F64::ZERO);
        let mut edges = loop_edges(&truth);
        // A wrong loop closure: claims pose 2 coincides with pose 0.
        edges.push(PgoEdge::new(0, 2, SE3F64::IDENTITY));
        let params = PgoParams {
            max_iterations: 100,
            ..PgoParams::default()
        };
        let least_squares = pose_graph_optimize(&truth, &edges, &[0], &params).unwrap();
        let last = edges.len() - 1;
        edges[last] = edges[last].with_cauchy_scale(0.01);
        let robust = pose_graph_optimize(&truth, &edges, &[0], &params).unwrap();
        let ls_error = max_pose_error(&least_squares.poses, &truth);
        let robust_error = max_pose_error(&robust.poses, &truth);
        assert!(
            robust_error < 0.05 * ls_error,
            "{robust_error} vs {ls_error}"
        );
    }

    #[test]
    fn weight_matches_scaled_sqrt_information() {
        let truth = square(Vec3F64::ZERO);
        let poses = perturbed(&truth);
        let mut weighted = loop_edges(&truth);
        weighted[1] = weighted[1].with_weight(4.0);
        let mut info = weighted.clone();
        info[1] = info[1].with_sqrt_information(Mat6F64::identity() * 4.0);
        let params = PgoParams::default();
        let a = pose_graph_optimize(&poses, &weighted, &[0], &params).unwrap();
        let b = pose_graph_optimize(&poses, &info, &[0], &params).unwrap();
        assert_eq!(a.final_cost, b.final_cost);
        assert_eq!(a.poses, b.poses);
    }

    #[test]
    fn fixed_and_isolated_poses_are_unchanged() {
        let truth = square(Vec3F64::ZERO);
        let mut poses = perturbed(&truth);
        let isolated = pose_at(0.3, Vec3F64::new(5.0, 5.0, 5.0));
        poses.push(isolated);
        let edges = loop_edges(&truth);
        let result = pose_graph_optimize(&poses, &edges, &[0, 2], &PgoParams::default()).unwrap();
        assert_eq!(result.poses[0], poses[0]);
        assert_eq!(result.poses[2], poses[2]);
        assert_eq!(result.poses[4], isolated);
        assert!(result.final_cost < result.initial_cost);
    }

    #[test]
    fn fixed_fixed_edge_adds_constant_cost() {
        let truth = square(Vec3F64::ZERO);
        let mut edges = loop_edges(&truth);
        // Off by a 0.1 m translation in cam_2's frame: residual norm 0.1.
        let off = twist([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]) * measurement(&truth, 0, 2);
        edges.push(PgoEdge::new(0, 2, off));
        // A self-loop is constant too: log(M⁻¹) with |ω| = 0.2.
        edges.push(PgoEdge::new(1, 1, twist([0.0, 0.0, 0.0, 0.2, 0.0, 0.0])));
        let result = pose_graph_optimize(&truth, &edges, &[0, 2], &PgoParams::default()).unwrap();
        assert!((result.initial_cost - 0.05).abs() < 1e-12);
        assert!((result.final_cost - 0.05).abs() < 1e-12);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let truth = square(Vec3F64::ZERO);
        let edges = loop_edges(&truth);
        let params = PgoParams::default();
        let run = |poses: &[Pose3d], edges: &[PgoEdge], fixed: &[usize], params: &PgoParams| {
            pose_graph_optimize(poses, edges, fixed, params).unwrap_err()
        };
        assert!(matches!(
            run(&[], &edges, &[], &params),
            PgoError::EmptyPoses
        ));
        assert!(matches!(
            run(&truth, &[], &[], &params),
            PgoError::EmptyEdges
        ));
        assert!(matches!(
            run(
                &truth,
                &[PgoEdge::new(0, 9, SE3F64::IDENTITY)],
                &[],
                &params
            ),
            PgoError::EdgePoseOutOfRange {
                edge: 0,
                pose: 9,
                num_poses: 4
            }
        ));
        assert!(matches!(
            run(&truth, &edges, &[7], &params),
            PgoError::FixedPoseOutOfRange { index: 7, .. }
        ));
        assert!(matches!(
            run(&truth, &[edges[0].with_weight(f64::NAN)], &[], &params),
            PgoError::NonFiniteEdge { edge: 0 }
        ));
        assert!(matches!(
            run(&truth, &[edges[0].with_cauchy_scale(0.0)], &[], &params),
            PgoError::InvalidCauchyScale { edge: 0, .. }
        ));
        assert!(matches!(
            run(&truth, &edges, &[0, 1, 2, 3], &params),
            PgoError::NoFreePoses
        ));
        let mut bad = truth.clone();
        bad[1].translation.x = f64::INFINITY;
        assert!(matches!(
            run(&bad, &edges, &[], &params),
            PgoError::NonFinitePose { pose: 1 }
        ));
        let bad_params = PgoParams {
            initial_lambda: -1.0,
            ..params
        };
        assert!(matches!(
            run(&truth, &edges, &[], &bad_params),
            PgoError::InvalidParameter {
                name: "initial_lambda",
                ..
            }
        ));
    }

    #[test]
    fn gauge_free_graph_still_reduces_cost() {
        let truth = square(Vec3F64::ZERO);
        let poses = perturbed(&truth);
        let result =
            pose_graph_optimize(&poses, &loop_edges(&truth), &[], &PgoParams::default()).unwrap();
        assert!(result.final_cost < 1e-12, "{}", result.final_cost);
    }
}
