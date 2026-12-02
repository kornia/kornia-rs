//! SE(3) pose graph optimization in `f64`.
//!
//! Each constraint is a [`PgoEdge`] linking two world→camera poses `T_a`,
//! `T_b` with a measured relative transform `M = T_ab_meas` (cam_a → cam_b).
//! Its 6-dimensional residual, in the `[υ; ω]` tangent order of [`SE3F64`], is
//!
//! ```text
//!     r = w · log(M⁻¹ · T_b · T_a⁻¹)
//! ```
//!
//! with `w` the edge weight. The solver minimises `Σ ρ(‖r‖²)`, where
//! `ρ(s) = s` for least squares and `ρ(s) = c² · ln(1 + s / c²)` for an edge
//! with a Cauchy scale `c`.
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
//! The solver is Levenberg–Marquardt with additive damping on the block-sparse
//! normal equations, factorised by `faer`'s sparse Cholesky with the symbolic
//! analysis reused across iterations. Robust edges use iteratively reweighted
//! least squares: the Cauchy weight `ρ'(‖r‖²)` scales each edge's normal block.

use std::collections::HashMap;

use faer::prelude::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{CreationError, SparseColMat, Triplet};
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
/// Rounding steps, in units of `f64::EPSILON` times an edge's coordinate
/// magnitude, that one residual component may accumulate through composition
/// and `log`. Below the resulting cost the solver cannot tell steps apart.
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
    /// An edge has a Cauchy scale that is not finite and positive.
    #[error("edge {edge} has Cauchy scale {scale}; it must be finite and positive")]
    InvalidCauchyScale {
        /// Index of the offending edge.
        edge: usize,
        /// The rejected scale.
        scale: f64,
    },
    /// A parameter in [`PgoParams`] is negative or not finite.
    #[error("invalid parameter {name} = {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// No in-range edge touches a free pose, so there is nothing to optimise.
    #[error("no edge touches a free pose")]
    NoFreePoses,
    /// The cost at the initial poses is not finite.
    #[error("initial pose graph cost is not finite")]
    NonFiniteCost,
    /// The sparse normal equations could not be allocated or analysed.
    #[error("sparse normal equations: {0:?}")]
    Sparse(CreationError),
}

/// One relative-pose edge of the graph.
///
/// Its residual is `weight · log(t_ab_meas⁻¹ · T_b · T_a⁻¹)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgoEdge {
    /// Index of pose A in the poses slice.
    pub pose_a: usize,
    /// Index of pose B in the poses slice.
    pub pose_b: usize,
    /// Measured relative transform taking cam_a's frame to cam_b's frame, i.e.
    /// `T_b · T_a⁻¹` for world→camera `T_a`, `T_b`.
    pub t_ab_meas: SE3F64,
    /// Edge weight (multiplies the residual, so the cost by `weight²`). Use 1.0
    /// for sequential odometry edges and ≤1 for less-trusted loop edges.
    pub weight: f64,
    /// Cauchy scale `c` on the weighted squared residual; `None` is least
    /// squares.
    pub cauchy_scale: Option<f64>,
}

impl PgoEdge {
    /// A least-squares edge with weight 1.
    ///
    /// # Arguments
    ///
    /// * `pose_a` - Index of pose A.
    /// * `pose_b` - Index of pose B.
    /// * `t_ab_meas` - Measured `T_b · T_a⁻¹` (cam_a → cam_b).
    ///
    /// # Returns
    ///
    /// An edge with `weight = 1.0` and no robust kernel.
    ///
    /// # Errors
    ///
    /// This function is infallible; [`pose_graph_optimize`] validates edges.
    pub fn new(pose_a: usize, pose_b: usize, t_ab_meas: SE3F64) -> Self {
        Self {
            pose_a,
            pose_b,
            t_ab_meas,
            weight: 1.0,
            cauchy_scale: None,
        }
    }

    /// Sets the edge weight.
    ///
    /// # Arguments
    ///
    /// * `weight` - Residual weight.
    ///
    /// # Returns
    ///
    /// The edge with the new weight.
    ///
    /// # Errors
    ///
    /// This function is infallible; [`pose_graph_optimize`] rejects a
    /// non-finite weight with [`PgoError::NonFiniteEdge`].
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// Applies a Cauchy kernel with scale `c` to the weighted squared residual.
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
    /// Stop when the gradient norm falls below this fraction of its value at the
    /// initial poses, so the test does not depend on the graph's units.
    pub gradient_tolerance: f64,
    /// Initial additive LM damping (λ).
    pub initial_lambda: f64,
}

impl Default for PgoParams {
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
    /// Optimised world→camera poses. Fixed poses and poses no edge touches are
    /// returned unchanged.
    pub poses: Vec<Pose3d>,
    /// Robust cost `Σ ρ(‖r‖²)` at the input poses.
    pub initial_cost: f64,
    /// Robust cost at the returned poses.
    pub final_cost: f64,
    /// LM trials evaluated (accepted plus rejected steps).
    pub iterations: usize,
    /// Whether the cost or gradient tolerance was met, or the cost reached the
    /// rounding floor of the graph's coordinates.
    pub converged: bool,
}

/// Solve an SE(3) pose graph with Levenberg–Marquardt in `f64`.
///
/// See the [module documentation](self) for the residual, the robust cost and
/// the parameterisation. Poses listed in `fixed_pose_indices` are held
/// constant; fix at least one pose (typically `[0]`) to remove the gauge
/// freedom, otherwise only the damping keeps the system solvable. Edges with an
/// out-of-range pose index and out-of-range fixed indices are ignored.
///
/// Besides `params`' tolerances, the solve stops as converged once the cost
/// falls to the rounding floor set by the magnitudes of the graph's
/// coordinates, where no step can be resolved.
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
/// Returns [`PgoError`] when the inputs are empty or not finite, when a Cauchy
/// scale or parameter is invalid, when no edge touches a free pose, or when the
/// sparse normal equations cannot be analysed.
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
    let mut trial = states.clone();
    let initial_cost = graph.cost(&states).ok_or(PgoError::NonFiniteCost)?;
    let mut cost = initial_cost;
    let mut lambda = params.initial_lambda;
    let mut iterations = 0;
    let mut converged = false;
    let mut normal = NormalSystem::new(&graph)?;
    let mut gradient_stop = None;

    'outer: while iterations < params.max_iterations {
        if cost <= graph.cost_floor {
            converged = true;
            break;
        }
        normal.assemble(&graph, &states);
        let gradient_norm = norm(&normal.gradient);
        let threshold = *gradient_stop.get_or_insert(params.gradient_tolerance * gradient_norm);
        if gradient_norm < threshold {
            converged = true;
            break;
        }
        loop {
            if !normal.solve(lambda) {
                // Not positive definite at this damping: damp harder.
                lambda *= LAMBDA_FACTOR;
                if lambda > LAMBDA_MAX {
                    break 'outer;
                }
                continue;
            }
            graph.retract(&states, &normal.step, &mut trial);
            iterations += 1;
            match graph.cost(&trial) {
                Some(trial_cost) if trial_cost < cost => {
                    let relative_decrease = (cost - trial_cost) / cost;
                    std::mem::swap(&mut states, &mut trial);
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
    converged |= cost <= graph.cost_floor;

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
    weight: f64,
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
    /// Cost below which rounding of the coordinates hides any step.
    cost_floor: f64,
    pose_to_block: Vec<Option<usize>>,
    num_blocks: usize,
}

/// Weighted residual, its Jacobians w.r.t. both endpoints, and the IRLS weight.
struct EdgeLinearization {
    residual: Vec6F64,
    jac_a: Mat6F64,
    jac_b: Mat6F64,
    robust_weight: f64,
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
            if let Some(f) = fixed.get_mut(index) {
                *f = true;
            }
        }
        let in_range = |e: &&PgoEdge| e.pose_a < num_poses && e.pose_b < num_poses;
        for (i, edge) in edges.iter().enumerate() {
            if !(se3_is_finite(&edge.t_ab_meas) && edge.weight.is_finite()) {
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
        for edge in edges
            .iter()
            .filter(in_range)
            .filter(|e| e.pose_a != e.pose_b)
        {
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
        let mut cost_floor = 0.0;
        for (i, edge) in edges.iter().enumerate() {
            if !in_range(&edge) {
                continue;
            }
            let t_ab_meas_inv = edge.t_ab_meas.inverse();
            let candidate = ActiveEdge {
                a: endpoint(edge.pose_a),
                b: endpoint(edge.pose_b),
                t_ab_meas_inv,
                ad_meas_inv: t_ab_meas_inv.adjoint(),
                weight: edge.weight,
                cauchy_c_sq: edge.cauchy_scale.map(|c| c * c),
            };
            let (t_a, t_b) = (&se3[edge.pose_a], &se3[edge.pose_b]);
            // A self-loop's residual `log(M⁻¹)` does not depend on the pose.
            let constant = edge.pose_a == edge.pose_b
                || matches!(
                    (candidate.a, candidate.b),
                    (Endpoint::Fixed(_), Endpoint::Fixed(_))
                );
            if constant {
                fixed_cost += candidate
                    .cost(t_a, t_b)
                    .ok_or(PgoError::NonFiniteEdge { edge: i })?;
                continue;
            }
            let magnitude = t_a.t.length() + t_b.t.length() + edge.t_ab_meas.t.length() + 1.0;
            cost_floor += (COST_FLOOR_ULPS * f64::EPSILON * edge.weight * magnitude).powi(2);
            active.push(candidate);
        }

        Ok(Self {
            edges: active,
            fixed_cost,
            cost_floor: fixed_cost + cost_floor,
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

    /// `out[i] = Exp(δ_i) · states[i]` for every free block.
    fn retract(&self, states: &[SE3F64], step: &[f64], out: &mut [SE3F64]) {
        for ((o, t), d) in out.iter_mut().zip(states).zip(step.as_chunks::<DOF>().0) {
            *o = SE3F64::lplus(
                Vec3F64::new(d[0], d[1], d[2]),
                Vec3F64::new(d[3], d[4], d[5]),
                t,
            );
        }
    }
}

impl ActiveEdge {
    /// Unweighted residual `log(M⁻¹ · T_b · T_a⁻¹)` as `(υ, ω)`.
    fn raw_residual(&self, t_a: &SE3F64, t_b: &SE3F64) -> (Vec3F64, Vec3F64) {
        (self.t_ab_meas_inv * (*t_b * t_a.inverse())).log()
    }

    fn weighted(&self, (upsilon, omega): (Vec3F64, Vec3F64)) -> Vec6F64 {
        Vec6F64::new(upsilon.x, upsilon.y, upsilon.z, omega.x, omega.y, omega.z) * self.weight
    }

    fn robust_cost(&self, squared: f64) -> f64 {
        match self.cauchy_c_sq {
            Some(c_sq) => CauchyKernel.rho(squared, c_sq),
            None => squared,
        }
    }

    fn cost(&self, t_a: &SE3F64, t_b: &SE3F64) -> Option<f64> {
        let cost = self.robust_cost(self.weighted(self.raw_residual(t_a, t_b)).norm_squared());
        cost.is_finite().then_some(cost)
    }

    fn linearize(&self, t_a: &SE3F64, t_b: &SE3F64) -> EdgeLinearization {
        let (upsilon, omega) = self.raw_residual(t_a, t_b);
        let residual = self.weighted((upsilon, omega));
        let jac_a = SE3F64::right_jacobian_inverse(upsilon, omega) * -self.weight;
        let jac_b = SE3F64::left_jacobian_inverse(upsilon, omega) * self.ad_meas_inv * self.weight;
        let robust_weight = match self.cauchy_c_sq {
            Some(c_sq) => CauchyKernel.weight(residual.norm_squared(), c_sq),
            None => 1.0,
        };
        EdgeLinearization {
            residual,
            jac_a,
            jac_b,
            robust_weight,
        }
    }
}

// ───── Sparse normal equations ────────────────────────────────────────────

/// `H = Σ ρ' JᵀJ` and `g = Σ ρ' Jᵀr` over free blocks, with the sparse pattern
/// and its symbolic Cholesky built once.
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
        let free = |e: &Endpoint| match e {
            Endpoint::Free(i) => Some(*i),
            Endpoint::Fixed(_) => None,
        };
        let mut edge_slots = Vec::with_capacity(graph.edges.len());
        for edge in &graph.edges {
            let (a, b) = (free(&edge.a), free(&edge.b));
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
            .map_err(PgoError::Sparse)?;
        let mut value_source = Vec::with_capacity(triplets.len());
        {
            let symbolic = matrix.symbolic();
            let (col_ptr, row_idx) = (symbolic.col_ptr(), symbolic.row_idx());
            for col in 0..dim {
                for &row in &row_idx[col_ptr[col]..col_ptr[col + 1]] {
                    // Every stored entry came from a triplet of a keyed block.
                    if let Some(&slot) = slot_of.get(&(row / DOF, col / DOF)) {
                        value_source.push((slot, row % DOF, col % DOF, row == col));
                    }
                }
            }
        }
        let symbolic = SymbolicLlt::try_new(matrix.symbolic(), Side::Lower)
            .map_err(|e| PgoError::Sparse(CreationError::Generic(e)))?;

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

    fn assemble(&mut self, graph: &Graph, states: &[SE3F64]) {
        self.blocks.iter_mut().for_each(|b| b.fill(0.0));
        self.gradient.fill(0.0);
        for (edge, slots) in graph.edges.iter().zip(&self.edge_slots) {
            let lin = edge.linearize(graph.pose(&edge.a, states), graph.pose(&edge.b, states));
            let wr = lin.residual * lin.robust_weight;
            let wj_a = lin.jac_a * lin.robust_weight;
            let wj_b = lin.jac_b * lin.robust_weight;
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

    /// Solves `(H + λI) δ = −g` into `self.step`; `false` if the factorisation
    /// or the step is not usable at this damping.
    fn solve(&mut self, lambda: f64) -> bool {
        let values = self.matrix.val_mut();
        for (value, &(slot, r, c, diagonal)) in values.iter_mut().zip(&self.value_source) {
            *value = self.blocks[slot][(r, c)] + if diagonal { lambda } else { 0.0 };
        }
        let Ok(factor) =
            Llt::try_new_with_symbolic(self.symbolic.clone(), self.matrix.as_ref(), Side::Lower)
        else {
            return false;
        };
        for (i, g) in self.gradient.iter().enumerate() {
            self.rhs[(i, 0)] = -g;
        }
        factor.solve_in_place(&mut self.rhs);
        for (i, s) in self.step.iter_mut().enumerate() {
            *s = self.rhs[(i, 0)];
        }
        self.step.iter().all(|v| v.is_finite())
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
    let translation_finite = pose.translation.to_array().iter().all(|v| v.is_finite());
    if !(pose.rotation.is_finite() && translation_finite) {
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

    /// A square loop of side `2 · scale` with a rising z.
    fn square(offset: Vec3F64, scale: f64) -> Vec<Pose3d> {
        let corners = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)];
        corners
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| {
                pose_at(
                    i as f64 * std::f64::consts::FRAC_PI_2,
                    Vec3F64::new(x, y, 0.1 * i as f64) * scale + offset,
                )
            })
            .collect()
    }

    /// Odometry around the loop, closing back to pose 0.
    fn loop_edges(truth: &[Pose3d]) -> Vec<PgoEdge> {
        let n = truth.len();
        (0..n)
            .map(|i| PgoEdge::new(i, (i + 1) % n, measurement(truth, i, (i + 1) % n)))
            .collect()
    }

    /// Every pose but the first moved by a camera-frame twist, translation
    /// scaled by `scale`.
    fn perturbed(truth: &[Pose3d], scale: f64) -> Vec<Pose3d> {
        truth
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i == 0 {
                    return *p;
                }
                let k = i as f64;
                let s = scale;
                let delta = twist([0.05 * k * s, -0.03 * s, 0.02 * k * s, 0.01, -0.02 * k, 0.04]);
                pose_from_se3(&(delta * se3(p)))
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
        let edge = PgoEdge::new(0, 1, meas).with_weight(2.0);
        let graph = Graph::new(&[Pose3d::IDENTITY; 2], &[edge], &[]).unwrap();
        let active = &graph.edges[0];
        let lin = active.linearize(&t_a, &t_b);

        for k in 0..DOF {
            let mut d = [0.0; DOF];
            d[k] = EPS;
            let plus = twist(d);
            d[k] = -EPS;
            let minus = twist(d);
            let fd_a = (active.weighted(active.raw_residual(&(plus * t_a), &t_b))
                - active.weighted(active.raw_residual(&(minus * t_a), &t_b)))
                / (2.0 * EPS);
            let fd_b = (active.weighted(active.raw_residual(&t_a, &(plus * t_b)))
                - active.weighted(active.raw_residual(&t_a, &(minus * t_b))))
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
        let truth = square(Vec3F64::ZERO, 1.0);
        let poses = perturbed(&truth, 1.0);
        let mut edges = loop_edges(&truth);
        edges[3] = edges[3].with_cauchy_scale(0.1).with_weight(3.0);
        let graph = Graph::new(&poses, &edges, &[0]).unwrap();
        let states = graph.initial_states(&poses).unwrap();
        let mut trial = states.clone();
        let mut normal = NormalSystem::new(&graph).unwrap();
        normal.assemble(&graph, &states);
        let mut step = vec![0.0; normal.gradient.len()];
        for i in 0..step.len() {
            step[i] = EPS;
            graph.retract(&states, &step, &mut trial);
            let plus = graph.cost(&trial).unwrap();
            step[i] = -EPS;
            graph.retract(&states, &step, &mut trial);
            let minus = graph.cost(&trial).unwrap();
            step[i] = 0.0;
            // cost = Σρ(‖r‖²), so ∂cost/∂δ = 2 Σ ρ' Jᵀr = 2 g.
            let fd = (plus - minus) / (2.0 * EPS);
            assert!((fd - 2.0 * normal.gradient[i]).abs() < 1e-5, "{i}: {fd}");
        }
    }

    #[test]
    fn consistent_measurements_stop_at_once() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let edges = loop_edges(&truth);
        let result = pose_graph_optimize(&truth, &edges, &[0], &PgoParams::default()).unwrap();
        assert!(result.initial_cost < 1e-20);
        assert!(result.converged);
        assert_eq!(result.iterations, 0);
    }

    #[test]
    fn loop_graph_converges_to_truth() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let poses = perturbed(&truth, 1.0);
        let edges = loop_edges(&truth);
        let result = pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default()).unwrap();
        assert!(result.converged);
        assert!(result.initial_cost > 1e-3);
        assert!(result.final_cost < 1e-16, "{}", result.final_cost);
        assert!(max_pose_error(&result.poses, &truth) < 1e-8);
        assert_eq!(result.poses[0], poses[0]);
    }

    // The f32 solver stopped converging once the graph sat kilometres from the
    // world origin (#1441). Here the Jacobians see only relative transforms.
    #[test]
    fn far_from_origin_converges_like_at_origin() {
        let edges = loop_edges(&square(Vec3F64::ZERO, 1.0));
        let params = PgoParams::default();
        let near = pose_graph_optimize(
            &perturbed(&square(Vec3F64::ZERO, 1.0), 1.0),
            &edges,
            &[0],
            &params,
        )
        .unwrap();
        for offset in [1e3, 1e4, 1e6] {
            let offset = Vec3F64::new(offset, -0.5 * offset, 0.25 * offset);
            let truth = square(offset, 1.0);
            let far = pose_graph_optimize(&perturbed(&truth, 1.0), &edges, &[0], &params).unwrap();
            assert!(far.converged);
            assert!((far.initial_cost - near.initial_cost).abs() < 1e-6 * near.initial_cost);
            assert!(far.iterations <= near.iterations, "{offset:?}");
            assert!(max_pose_error(&far.poses, &truth) < 1e-8);
        }
    }

    // The same graph in millimetres: the cost reaches the rounding floor of
    // its larger coordinates and must stop there as converged rather than
    // spend the trial budget on steps it cannot resolve. (Unit weights make
    // millimetre translations dominate the radian rotations, so this takes
    // more steps than in metres; that is the weighting, not the stop test.)
    #[test]
    fn millimetre_graph_stops_at_the_rounding_floor() {
        let params = PgoParams {
            max_iterations: 100,
            ..PgoParams::default()
        };
        for offset in [0.0, 87_000.0] {
            let truth = square(Vec3F64::new(offset, 0.0, 0.0), 1000.0);
            let poses = perturbed(&truth, 1000.0);
            let edges = loop_edges(&truth);
            let result = pose_graph_optimize(&poses, &edges, &[0], &params).unwrap();
            assert!(result.converged, "{offset}: {result:?}");
            assert!(result.iterations < 60, "{offset}: {}", result.iterations);
            assert!(max_pose_error(&result.poses, &truth) < 1e-6);
        }
    }

    #[test]
    fn cauchy_down_weights_a_false_loop_edge() {
        let truth = square(Vec3F64::ZERO, 1.0);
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
    fn weight_scales_the_cost_quadratically() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let poses = perturbed(&truth, 1.0);
        let edges = loop_edges(&truth);
        let weighted: Vec<_> = edges.iter().map(|e| e.with_weight(3.0)).collect();
        let params = PgoParams {
            max_iterations: 0,
            ..PgoParams::default()
        };
        let a = pose_graph_optimize(&poses, &edges, &[0], &params).unwrap();
        let b = pose_graph_optimize(&poses, &weighted, &[0], &params).unwrap();
        assert!((b.initial_cost - 9.0 * a.initial_cost).abs() < 1e-12 * b.initial_cost);
    }

    #[test]
    fn fixed_and_isolated_poses_are_unchanged() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let mut poses = perturbed(&truth, 1.0);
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
    fn constant_edges_add_constant_cost() {
        let truth = square(Vec3F64::ZERO, 1.0);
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
    fn out_of_range_indices_are_ignored() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let poses = perturbed(&truth, 1.0);
        let mut edges = loop_edges(&truth);
        let params = PgoParams::default();
        let reference = pose_graph_optimize(&poses, &edges, &[0], &params).unwrap();
        edges.push(PgoEdge::new(0, 9, SE3F64::IDENTITY));
        let result = pose_graph_optimize(&poses, &edges, &[0, 7], &params).unwrap();
        assert_eq!(result.poses, reference.poses);
        assert_eq!(result.final_cost, reference.final_cost);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let truth = square(Vec3F64::ZERO, 1.0);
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
        let truth = square(Vec3F64::ZERO, 1.0);
        let poses = perturbed(&truth, 1.0);
        let result =
            pose_graph_optimize(&poses, &loop_edges(&truth), &[], &PgoParams::default()).unwrap();
        assert!(result.final_cost < 1e-12, "{}", result.final_cost);
    }

    /// kornia-slam's 24-keyframe drifting square lap (`drifting_lap_map` in its
    /// `loop_closure/tests.rs`) with its two loop edges at weight 0.5, as its
    /// `ScalarWeights` graph builds it.
    fn kornia_slam_lap() -> (Vec<Pose3d>, Vec<PgoEdge>) {
        let gravity_axis = Vec3F64::new(0.1, -9.7, 0.4).normalize();
        let tilt = SO3F64::exp(Vec3F64::new(0.04, -0.03, 0.02)).matrix();
        let poses: Vec<Pose3d> = (0..24)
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
                let yaw = side as f64 * std::f64::consts::FRAC_PI_2 + 0.004 * drift;
                let rotation = tilt * SO3F64::exp(gravity_axis * -yaw).matrix();
                let center = Vec3F64::new(x + 0.01 * drift, y - 0.006 * drift, 0.002 * drift);
                Pose3d::new(rotation, -(rotation * center))
            })
            .collect();
        let mut edges: Vec<PgoEdge> = (0..23)
            .map(|i| PgoEdge::new(i, i + 1, measurement(&poses, i, i + 1)))
            .collect();
        let quarter = SO3F64::exp(gravity_axis * -std::f64::consts::FRAC_PI_2);
        for (a, b, t) in [
            (1, 23, Vec3F64::new(0.1, -0.2, 0.05)),
            (0, 22, Vec3F64::new(-0.3, 0.4, 0.0)),
        ] {
            edges.push(PgoEdge::new(a, b, SE3F64::new(quarter, t)).with_weight(0.5));
        }
        (poses, edges)
    }

    #[test]
    fn matches_kornia_slam_lap_golden() {
        // kornia-slam's f32 solver output on this graph (9 trials), at the commit
        // whose `pose_graph_output_matches_its_golden_fingerprint` passes.
        const SLAM: [(usize, [f64; 3]); 4] = [
            (6, [0.384_557_78, 0.580_773_17, 2.735_000_6]),
            (12, [2.632_081, -1.884_942_2, -0.930_136_56]),
            (18, [-0.626_423_1, -2.006_812_1, 0.350_632_1]),
            (23, [-0.217_562_42, 0.356_705_3, 0.336_248_34]),
        ];
        // f32 rounding and its earlier relative-cost stop bound the agreement.
        const TOLERANCE_M: f64 = 3e-4;
        let (poses, edges) = kornia_slam_lap();
        let result = pose_graph_optimize(&poses, &edges, &[0], &PgoParams::default()).unwrap();
        assert!(result.converged);
        assert!(result.iterations <= 9, "{}", result.iterations);
        for (i, [x, y, z]) in SLAM {
            let error = (result.poses[i].translation - Vec3F64::new(x, y, z)).length();
            assert!(error < TOLERANCE_M, "pose {i}: {error:e}");
            assert!((result.poses[i].translation - poses[i].translation).length() > 0.05);
        }
    }
}
