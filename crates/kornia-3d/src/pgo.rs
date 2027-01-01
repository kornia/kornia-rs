//! SE(3) pose-graph optimization.
//!
//! Each [`PgoEdge`] links two world→camera poses `T_a`, `T_b` with a measured
//! relative transform `M` (cam_a → cam_b). [`pose_graph_optimize`] minimises
//! `Σ ‖r‖²` over the residuals
//!
//! ```text
//!     r = weight · log(M⁻¹ · T_b · T_a⁻¹),   ordered [ρ; ω]
//! ```
//!
//! by Levenberg–Marquardt on left perturbations `T ← Exp(δ)·T`. With
//! `E = M⁻¹·T_b·T_a⁻¹` and `log E = (ρ, ω)`, perturbing `T_b` gives
//! `Exp(Ad(M⁻¹)·δ)·E` and perturbing `T_a` gives `E·Exp(−δ)`, hence
//!
//! ```text
//!     ∂r/∂δ_a = −weight · Jᵣ⁻¹(ρ, ω)
//!     ∂r/∂δ_b =  weight · Jₗ⁻¹(ρ, ω) · Ad(M⁻¹)
//! ```
//!
//! The damping falls tenfold after an accepted step and grows by 2, 4, 8, …
//! over consecutive rejections, so it also recovers from a tiny value.

use crate::pose::Pose3d;
use faer::prelude::Solve;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{Argsort, Pair, SparseColMat, SymbolicSparseColMat};
use faer::{Mat, Side};
use kornia_algebra::{SMatF64, Vec3F64, Vec6F64, SE3F64};
use thiserror::Error;

/// Tangent dimension of one pose.
const DOF: usize = 6;

/// Damping above which a solve gives up without converging.
const LAMBDA_MAX: f64 = 1e10;

/// Damping cut after an accepted step.
const LAMBDA_CUT: f64 = 0.1;

/// Rounding error assumed for a residual, in ulps of the translations it is computed from.
const NOISE_ULPS: f64 = 16.0;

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
    /// A fixed-pose index is outside the pose slice.
    #[error("fixed pose index {index} is out of range (poses: {num_poses})")]
    FixedPoseOutOfRange {
        /// Offending index.
        index: usize,
        /// Number of poses.
        num_poses: usize,
    },
    /// No edge constrains a free pose.
    #[error("no edge constrains a free pose")]
    NoFreePoses,
    /// A parameter is not finite or outside its valid range.
    #[error("invalid parameter {name} = {value}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// The cost or its derivatives overflow `f64`.
    #[error("pose graph cost or its derivatives are not finite")]
    NonFiniteCost,
    /// Building the sparsity pattern or its symbolic Cholesky failed.
    #[error("sparse normal equations failed")]
    Sparse(#[source] Box<dyn std::error::Error + Send + Sync>),
}

/// One relative-pose edge, with residual `weight · log(t_ab_meas⁻¹ · T_b · T_a⁻¹)`.
#[derive(Debug, Clone, Copy)]
pub struct PgoEdge {
    /// Index of pose A in the poses slice.
    pub pose_a: usize,
    /// Index of pose B in the poses slice.
    pub pose_b: usize,
    /// Measured transform from cam_a's frame to cam_b's frame, i.e.
    /// `T_b · T_a⁻¹` for world→camera `T_a`, `T_b`.
    pub t_ab_meas: SE3F64,
    /// Residual weight, so the cost scales with `weight²`. Must be finite and
    /// non-negative; `0.0` ignores the edge. Use 1.0 for sequential odometry
    /// edges and ≤1 for less-trusted loop edges.
    ///
    /// One scalar weighs translation (pose units) and rotation (radians)
    /// alike, so on inconsistent data the solution depends on the length unit.
    /// Pick one in which both errors have a similar size: with millimetres
    /// the solve can also need many more trials.
    pub weight: f64,
}

/// Parameters for [`pose_graph_optimize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgoParams {
    /// Maximum LM trials (accepted plus rejected steps).
    pub max_iterations: usize,
    /// Converged when the undamped Gauss–Newton step is predicted to lower the
    /// cost by at most this fraction. Must be finite and non-negative.
    pub cost_tolerance: f64,
    /// Converged when every gradient entry `|g_i|` is below this fraction of
    /// `√(H_ii · cost)`, i.e. when the residual is orthogonal to every column
    /// of the Jacobian. It depends neither on the scale of the weights nor on
    /// the initial poses. Must be finite and non-negative.
    pub gradient_tolerance: f64,
    /// Initial LM damping λ, a dimensionless fraction of `diag(H)`: the solver
    /// adds `λ · diag(H)` to `H = JᵀJ`. Must be finite and positive; values
    /// above `1e10` act as `1e10`.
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
    /// Optimized world→camera poses. Fixed, anchored and unconstrained poses,
    /// and all poses when the cost did not drop, equal the input exactly.
    pub poses: Vec<Pose3d>,
    /// Cost `Σ ‖r‖²` of the input poses.
    pub initial_cost: f64,
    /// Cost `Σ ‖r‖²` of the returned `poses`, never above `initial_cost`.
    pub final_cost: f64,
    /// LM trials performed (accepted plus rejected steps).
    pub iterations: usize,
    /// Whether the solve reached a stationary point within the tolerances of
    /// [`PgoParams`] or the rounding error of the cost. `false` when
    /// `max_iterations` or the damping limit ended it first, which may include
    /// graphs too ill-conditioned to factorize without damping.
    pub converged: bool,
}

/// Solve an SE(3) pose graph.
///
/// Self-loops and edges between two fixed poses add a constant to both costs
/// and do not affect convergence. Each connected component is solved relative
/// to its lowest-index pose, so the distance to the world origin does not
/// degrade the solve.
///
/// # Arguments
///
/// * `poses` - World→camera poses, the initial guess. Rotations are projected
///   onto SO(3).
/// * `edges` - Relative-pose constraints.
/// * `fixed_pose_indices` - Poses to hold constant; `[0]` is typical. A
///   connected component without one is anchored at its lowest-index pose.
/// * `params` - Trial budget, tolerances and initial damping.
///
/// # Returns
///
/// The optimized poses with the costs before and after. A solve that runs out
/// of trials is not an error: check [`PgoResult::converged`].
///
/// # Errors
///
/// * [`PgoError::EmptyPoses`], [`PgoError::EmptyEdges`] - empty input.
/// * [`PgoError::NonFinitePose`], [`PgoError::NonFiniteEdge`],
///   [`PgoError::NegativeWeight`], [`PgoError::InvalidParameter`] - bad values.
/// * [`PgoError::EdgeOutOfRange`], [`PgoError::FixedPoseOutOfRange`] - bad indices.
/// * [`PgoError::NoFreePoses`] - no edge has a pose to move.
/// * [`PgoError::NonFiniteCost`] - the cost or its derivatives overflow.
/// * [`PgoError::Sparse`] - the sparse system cannot be set up.
///
/// # Example
///
/// ```
/// use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
/// use kornia_3d::pose::Pose3d;
/// use kornia_algebra::{Mat3F64, Vec3F64, SE3F64, SO3F64};
///
/// // Two cameras measured 1 m apart along x, the second one starting 0.2 m off.
/// let at = |x| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0));
/// let edge = PgoEdge {
///     pose_a: 0,
///     pose_b: 1,
///     t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1.0, 0.0, 0.0)),
///     weight: 1.0,
/// };
/// let result = pose_graph_optimize(&[at(0.0), at(1.2)], &[edge], &[0], &PgoParams::default())?;
/// assert!(result.converged && result.final_cost < result.initial_cost);
/// assert!((result.poses[1].translation.x - 1.0).abs() < 1e-9);
/// # Ok::<(), kornia_3d::pgo::PgoError>(())
/// ```
pub fn pose_graph_optimize(
    poses: &[Pose3d],
    edges: &[PgoEdge],
    fixed_pose_indices: &[usize],
    params: &PgoParams,
) -> Result<PgoResult, PgoError> {
    if poses.is_empty() {
        return Err(PgoError::EmptyPoses);
    }
    if edges.is_empty() {
        return Err(PgoError::EmptyEdges);
    }
    for (name, value, lowest) in [
        ("cost_tolerance", params.cost_tolerance, 0.0),
        ("gradient_tolerance", params.gradient_tolerance, 0.0),
        ("initial_lambda", params.initial_lambda, f64::MIN_POSITIVE),
    ] {
        if !value.is_finite() || value < lowest {
            return Err(PgoError::InvalidParameter { name, value });
        }
    }

    let num_poses = poses.len();
    let mut held = vec![false; num_poses];
    for &index in fixed_pose_indices {
        *held
            .get_mut(index)
            .ok_or(PgoError::FixedPoseOutOfRange { index, num_poses })? = true;
    }
    let world = rigid_poses(poses)?;
    let (constant, edges): (Vec<Edge>, Vec<Edge>) = validated_edges(edges, num_poses)?
        .into_iter()
        .partition(|&Edge { a, b, .. }| a == b || (held[a] && held[b]));
    if edges.is_empty() {
        return Err(PgoError::NoFreePoses);
    }

    // Hold the root of every component that has no fixed pose.
    let roots = component_roots(num_poses, &edges);
    let mut anchored = vec![false; num_poses];
    for (index, &root) in roots.iter().enumerate() {
        anchored[root] |= held[index];
    }
    for (index, &root) in roots.iter().enumerate() {
        held[index] |= index == root && !anchored[root];
    }

    // World coordinates far from the origin would round away small steps.
    let localize = |world: &[SE3F64]| -> Vec<SE3F64> {
        let relative = |(pose, &root): (&SE3F64, &usize)| *pose * world[root].inverse();
        world.iter().zip(&roots).map(relative).collect()
    };
    let mut states = localize(&world);
    let mut trial = states.clone();

    let constant_cost = cost_and_noise(&constant, &world).0;
    let (mut cost, mut noise) = cost_and_noise(&edges, &states);
    let start_cost = cost;
    let initial_cost = constant_cost + cost;
    // An infinite noise bound would pass every stop test.
    if !(initial_cost + noise).is_finite() {
        return Err(PgoError::NonFiniteCost);
    }

    let mut system = NormalEquations::new(&edges, &held)?;
    system.linearize(&edges, &states)?;
    let mut lambda = params.initial_lambda.min(LAMBDA_MAX);
    let mut lambda_growth = 2.0;
    let mut iterations = 0;
    let mut accepted = false;
    let mut converged = cost < noise || system.is_stationary(cost, params.gradient_tolerance);
    while !converged && iterations < params.max_iterations && lambda <= LAMBDA_MAX {
        iterations += 1;
        if let Some((step, predicted)) = system.solve(lambda) {
            // Damping alone can make a step small, so the undamped one decides.
            let negligible = |decrease: f64| decrease <= params.cost_tolerance * cost + noise;
            converged = negligible(predicted)
                && system
                    .solve(0.0)
                    .is_some_and(|(_, decrease)| negligible(decrease));

            system.retract(&states, &step, &mut trial);
            let (trial_cost, trial_noise) = cost_and_noise(&edges, &trial);
            if trial_cost < cost && trial_noise.is_finite() {
                lambda *= LAMBDA_CUT;
                lambda_growth = 2.0;
                std::mem::swap(&mut states, &mut trial);
                (cost, noise) = (trial_cost, trial_noise);
                accepted = true;
                if !converged {
                    system.linearize(&edges, &states)?;
                    converged =
                        cost < noise || system.is_stationary(cost, params.gradient_tolerance);
                }
                continue;
            }
        }
        lambda *= lambda_growth;
        lambda_growth *= 2.0;
    }

    let mut poses = poses.to_vec();
    let mut final_cost = initial_cost;
    if accepted {
        let mut optimized = poses.clone();
        for (index, pose) in optimized.iter_mut().enumerate().filter(|(i, _)| !held[*i]) {
            *pose = (states[index] * world[roots[index]]).into();
        }
        // World coordinates round the solution, which can undo a tiny gain.
        let packed = localize(&rigid_poses(&optimized)?);
        // Compared without the constant cost, which could absorb the gain.
        let optimized_cost = cost_and_noise(&edges, &packed).0;
        if optimized_cost < start_cost {
            (poses, final_cost) = (optimized, constant_cost + optimized_cost);
        }
    }
    Ok(PgoResult {
        poses,
        initial_cost,
        final_cost,
        iterations,
        converged,
    })
}

/// The poses with their rotations projected onto SO(3).
fn rigid_poses(poses: &[Pose3d]) -> Result<Vec<SE3F64>, PgoError> {
    let rigid = |(pose, p): (usize, &Pose3d)| p.to_se3().ok_or(PgoError::NonFinitePose { pose });
    poses.iter().enumerate().map(rigid).collect()
}

/// Checks every edge and drops the zero-weight ones.
fn validated_edges(edges: &[PgoEdge], num_poses: usize) -> Result<Vec<Edge>, PgoError> {
    let mut valid = Vec::with_capacity(edges.len());
    for (edge, e) in edges.iter().enumerate() {
        if e.pose_a.max(e.pose_b) >= num_poses {
            return Err(PgoError::EdgeOutOfRange { edge, num_poses });
        }
        if e.weight == 0.0 {
            continue;
        }
        let mut values = e.t_ab_meas.to_array().into_iter().chain([e.weight]);
        if !values.all(f64::is_finite) {
            return Err(PgoError::NonFiniteEdge { edge });
        }
        if e.weight < 0.0 {
            return Err(PgoError::NegativeWeight { edge });
        }
        valid.push(Edge {
            a: e.pose_a,
            b: e.pose_b,
            m_inv: e.t_ab_meas.inverse(),
            weight: e.weight,
        });
    }
    Ok(valid)
}

/// Lowest pose index in the connected component of each pose.
fn component_roots(num_poses: usize, edges: &[Edge]) -> Vec<usize> {
    fn find(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        index
    }
    let mut parent: Vec<usize> = (0..num_poses).collect();
    for edge in edges {
        let (a, b) = (find(&mut parent, edge.a), find(&mut parent, edge.b));
        parent[a.max(b)] = a.min(b);
    }
    (0..num_poses).map(|i| find(&mut parent, i)).collect()
}

/// Cost `Σ ‖r‖²` and a bound on its rounding error.
fn cost_and_noise(edges: &[Edge], poses: &[SE3F64]) -> (f64, f64) {
    edges.iter().fold((0.0, 0.0), |(cost, noise), edge| {
        let (rho, omega) = edge.error(poses);
        let residual = edge.weight * (rho.dot(rho) + omega.dot(omega)).sqrt();
        let lengths = [poses[edge.a].t, poses[edge.b].t, edge.m_inv.t].map(|t| t.length());
        let extent = 1.0 + lengths.iter().sum::<f64>();
        let rounding = edge.weight * NOISE_ULPS * f64::EPSILON * extent;
        (
            cost + residual * residual,
            noise + rounding * (2.0 * residual + rounding),
        )
    })
}

/// A validated edge with a positive weight.
struct Edge {
    a: usize,
    b: usize,
    /// Inverse of the measured `T_b · T_a⁻¹`.
    m_inv: SE3F64,
    weight: f64,
}

impl Edge {
    /// Unweighted residual `(ρ, ω) = log(M⁻¹ · T_b · T_a⁻¹)`.
    fn error(&self, poses: &[SE3F64]) -> (Vec3F64, Vec3F64) {
        (self.m_inv * (poses[self.b] * poses[self.a].inverse())).log()
    }

    /// Weighted residual and its Jacobian `[∂r/∂δ_a, ∂r/∂δ_b]` (see the module docs).
    fn linearize(&self, poses: &[SE3F64]) -> (Vec6F64, SMatF64<DOF, { 2 * DOF }>) {
        let (rho, omega) = self.error(poses);
        let residual = Vec6F64::new(rho.x, rho.y, rho.z, omega.x, omega.y, omega.z);
        let mut jacobian = SMatF64::<DOF, { 2 * DOF }>::zeros();
        jacobian
            .fixed_columns_mut::<DOF>(0)
            .copy_from(&-SE3F64::right_jacobian_inverse(rho, omega));
        jacobian
            .fixed_columns_mut::<DOF>(DOF)
            .copy_from(&(SE3F64::left_jacobian_inverse(rho, omega) * self.m_inv.adjoint()));
        (residual * self.weight, jacobian * self.weight)
    }
}

/// Normal equations `H·δ = −g` of the free poses, with `H = JᵀJ` and `g = Jᵀr`.
struct NormalEquations {
    /// First column of each pose in `H`; `None` for a held pose.
    columns: Vec<Option<usize>>,
    pattern: SymbolicSparseColMat<usize>,
    order: Argsort<usize>,
    symbolic: SymbolicLlt<usize>,
    /// Entries of the damped lower triangle: the damping `λ·diag(H)`, then
    /// `JᵀJ` of each edge. The pattern sums duplicates.
    values: Vec<f64>,
    diagonal: Vec<f64>,
    gradient: Vec<f64>,
}

impl NormalEquations {
    /// Sparsity pattern and symbolic Cholesky, reused by every solve.
    fn new(edges: &[Edge], held: &[bool]) -> Result<Self, PgoError> {
        let mut dim = 0;
        let columns: Vec<Option<usize>> = held
            .iter()
            .map(|&held| {
                (!held).then(|| {
                    dim += DOF;
                    dim - DOF
                })
            })
            .collect();
        let mut entries: Vec<_> = (0..dim).map(|i| Pair::new(i, i)).collect();
        for edge in edges {
            let free = || free_columns([columns[edge.a], columns[edge.b]]);
            for (_, col) in free() {
                entries.extend(
                    free()
                        .filter(|&(_, row)| row >= col)
                        .map(|(_, row)| Pair::new(row, col)),
                );
            }
        }
        let (pattern, order) = SymbolicSparseColMat::try_new_from_indices(dim, dim, &entries)
            .map_err(|e| PgoError::Sparse(Box::new(e)))?;
        let symbolic = SymbolicLlt::try_new(pattern.as_ref(), Side::Lower)
            .map_err(|e| PgoError::Sparse(Box::new(e)))?;
        Ok(Self {
            columns,
            pattern,
            order,
            symbolic,
            values: vec![0.0; entries.len()],
            diagonal: vec![0.0; dim],
            gradient: vec![0.0; dim],
        })
    }

    /// Fills `H` and `g` at `poses`.
    fn linearize(&mut self, edges: &[Edge], poses: &[SE3F64]) -> Result<(), PgoError> {
        self.values.truncate(self.diagonal.len());
        self.diagonal.fill(0.0);
        self.gradient.fill(0.0);
        for edge in edges {
            let free = || free_columns([self.columns[edge.a], self.columns[edge.b]]);
            let (residual, jacobian) = edge.linearize(poses);
            for (local, col) in free() {
                let column = jacobian.column(local);
                self.gradient[col] += column.dot(&residual);
                self.diagonal[col] += column.norm_squared();
                for (local, row) in free() {
                    if row >= col {
                        self.values.push(column.dot(&jacobian.column(local)));
                    }
                }
            }
        }
        let mut entries = self.diagonal.iter().chain(&self.gradient);
        if entries.all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(PgoError::NonFiniteCost)
        }
    }

    /// Whether every gradient entry is below `tolerance · √(H_ii · cost)`.
    fn is_stationary(&self, cost: f64, tolerance: f64) -> bool {
        let mut entries = self.gradient.iter().zip(&self.diagonal);
        // Two square roots, as the product can overflow.
        entries.all(|(g, h)| g.abs() < tolerance * h.sqrt() * cost.sqrt())
    }

    /// Solves `(H + λ·D)·δ = −g`, `D = diag(H)`, and returns `δ` with the cost
    /// decrease `−g·δ + λ·δᵀDδ` it promises on the linearized residuals.
    /// `None` when the factorization fails or overflows.
    fn solve(&mut self, lambda: f64) -> Option<(Mat<f64>, f64)> {
        for (value, h) in self.values.iter_mut().zip(&self.diagonal) {
            *value = lambda * h;
        }
        let damped =
            SparseColMat::new_from_argsort(self.pattern.clone(), &self.order, &self.values).ok()?;
        let llt =
            Llt::try_new_with_symbolic(self.symbolic.clone(), damped.as_ref(), Side::Lower).ok()?;
        let step = llt.solve(Mat::from_fn(self.gradient.len(), 1, |i, _| {
            -self.gradient[i]
        }));
        let decrease = |i: usize| {
            let delta = step[(i, 0)];
            delta * (lambda * self.diagonal[i] * delta - self.gradient[i])
        };
        let predicted: f64 = (0..self.gradient.len()).map(decrease).sum();
        predicted.is_finite().then_some((step, predicted))
    }

    /// Writes `Exp(δ)·T` of every free pose into `out`.
    fn retract(&self, poses: &[SE3F64], step: &Mat<f64>, out: &mut [SE3F64]) {
        for (index, column) in self.columns.iter().enumerate() {
            if let Some(column) = *column {
                let [x, y, z, rx, ry, rz] = std::array::from_fn(|i| step[(column + i, 0)]);
                let (rho, omega) = (Vec3F64::new(x, y, z), Vec3F64::new(rx, ry, rz));
                out[index] = SE3F64::lplus(rho, omega, &poses[index]);
            }
        }
    }
}

/// `(column of the edge Jacobian, column of H)` for each free coordinate of an
/// edge, given the first column of its two poses.
fn free_columns(columns: [Option<usize>; 2]) -> impl Iterator<Item = (usize, usize)> {
    (0..2 * DOF).filter_map(move |k| Some((k, columns[k / DOF]? + k % DOF)))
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
            let states: Vec<SE3F64> = poses.iter().map(se3).collect();

            for edge in validated_edges(&edges, poses.len()).expect("edges") {
                let (_, omega) = edge.error(&states);
                assert!(
                    (omega.length() - angle).abs() < 1e-9,
                    "{angle}: edge {} residual rotation {}",
                    edge.a,
                    omega.length()
                );
                let (_, jacobian) = edge.linearize(&states);

                for (block, pose) in [edge.a, edge.b].into_iter().enumerate() {
                    for axis_index in 0..DOF {
                        let residual_at = |step: f64| {
                            let mut delta = [0.0; DOF];
                            delta[axis_index] = step;
                            let mut moved = states.clone();
                            moved[pose] = SE3F64::lplus(
                                Vec3F64::new(delta[0], delta[1], delta[2]),
                                Vec3F64::new(delta[3], delta[4], delta[5]),
                                &states[pose],
                            );
                            edge.linearize(&moved).0
                        };
                        let finite_difference =
                            (residual_at(EPSILON) - residual_at(-EPSILON)) / (2.0 * EPSILON);
                        for row in 0..DOF {
                            let expected = jacobian[(row, block * DOF + axis_index)];
                            assert!(
                                (finite_difference[row] - expected).abs() < 1e-4,
                                "{angle}: pose {pose} [{row}, {axis_index}] finite {} analytic {expected}",
                                finite_difference[row]
                            );
                        }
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

    /// A drifting helix whose loop edges disagree with the odometry by `error`.
    fn inconsistent_helix(n: usize, error: f64) -> (Vec<Pose3d>, Vec<PgoEdge>) {
        let truth: Vec<Pose3d> = (0..n)
            .map(|index| {
                let angle = index as f64 * 0.3;
                let center = Vec3F64::new(2.0 * angle.cos(), 2.0 * angle.sin(), 0.1 * angle);
                pose_at(angle, center)
            })
            .collect();
        let chain = (1..n).map(|b| (b - 1, b, 1.0));
        let loops = (20..n).step_by(7).map(|b| (b - 20, b, 0.5));
        let edges = chain
            .chain(loops)
            .map(|(pose_a, pose_b, weight)| {
                // A different direction per edge, so no pose offset explains them all.
                let k = pose_b as f64;
                let noise = Vec3F64::new(k.sin(), (2.0 * k).cos(), (3.0 * k).sin()) * error;
                PgoEdge {
                    pose_a,
                    pose_b,
                    t_ab_meas: SE3F64::exp(noise, noise * 0.3)
                        * measurement(&truth, pose_a, pose_b),
                    weight,
                }
            })
            .collect();
        (perturbed(&truth, 0.1), edges)
    }

    #[test]
    fn solving_an_optimized_inconsistent_graph_again_converges() {
        for (n, error) in [(25, 0.2), (40, 0.05), (60, 1e-2), (100, 1e-3), (200, 0.02)] {
            for cost_tolerance in [1e-6, 1e-12, 0.0] {
                let params = PgoParams {
                    cost_tolerance,
                    ..PgoParams::default()
                };
                let (initial, edges) = inconsistent_helix(n, error);
                let mut previous =
                    pose_graph_optimize(&initial, &edges, &[0], &params).expect("first solve");
                assert!(previous.converged, "{n}, {error}, {cost_tolerance}");
                assert!(previous.final_cost > 1e-2 * error * error);
                for round in 0..5 {
                    let again = pose_graph_optimize(&previous.poses, &edges, &[0], &params)
                        .expect("warm start");
                    let case = format!("{n}, {error}, {cost_tolerance}, round {round}");
                    assert!(again.converged, "{case}: {} trials", again.iterations);
                    assert!(again.iterations <= 2, "{case}: {} trials", again.iterations);
                    let change = (again.final_cost - previous.final_cost).abs();
                    assert!(change <= 2e-6 * previous.final_cost, "{case}: {change:e}");
                    previous = again;
                }
            }
        }
    }

    #[test]
    fn converged_means_no_better_minimum_nearby() {
        let tight = PgoParams {
            max_iterations: 200,
            cost_tolerance: 0.0,
            ..PgoParams::default()
        };
        // The shorter caps replay prefixes of the same solve. Sweep those in release,
        // keeping the full damping and weight grid in debug.
        let caps: &[usize] = if cfg!(debug_assertions) {
            &[30]
        } else {
            &[3, 6, 12, 30]
        };
        // Strong damping hides the soft modes of a long chain; mixed weights
        // shrink the gradient by many orders before the light edges are met.
        for initial_lambda in [1e-6, 1e-3, 1.0, 1e3, 1e6] {
            for odometry_weight in [1.0, 1e3, 1e6] {
                for &max_iterations in caps {
                    let (initial, mut edges) = inconsistent_helix(200, 0.02);
                    for edge in edges.iter_mut().filter(|e| e.pose_b == e.pose_a + 1) {
                        edge.weight = odometry_weight;
                    }
                    let params = PgoParams {
                        initial_lambda,
                        max_iterations,
                        ..PgoParams::default()
                    };
                    let result =
                        pose_graph_optimize(&initial, &edges, &[0], &params).expect("solve");
                    if result.converged {
                        let best = pose_graph_optimize(&result.poses, &edges, &[0], &tight)
                            .expect("tight solve");
                        assert!(
                            result.final_cost <= best.final_cost * (1.0 + 1e-5),
                            "λ {initial_lambda}, weight {odometry_weight}, {} trials: {} > {}",
                            result.iterations,
                            result.final_cost,
                            best.final_cost
                        );
                    } else {
                        assert!(max_iterations < 30 || initial_lambda != 1e-3);
                    }
                }
            }
        }
    }

    #[test]
    fn reversed_edges_and_a_fixed_pose_that_is_not_the_first() {
        let truth = square(Vec3F64::ZERO, 1.0);
        let mut edges = loop_edges(&truth);
        for edge in &mut edges[1..] {
            (edge.pose_a, edge.pose_b) = (edge.pose_b, edge.pose_a);
            edge.t_ab_meas = edge.t_ab_meas.inverse();
        }
        let mut initial = perturbed(&truth, 1.0);
        (initial[0], initial[2]) = (initial[1], truth[2]);
        let result = solve(&initial, &edges, &[2]).expect("solve");
        assert!(result.converged);
        assert_eq!(result.poses[2], truth[2]);
        assert!(max_pose_error(&result.poses, &truth) < 1e-8);
    }

    #[test]
    fn an_overflowing_rounding_bound_is_not_convergence() {
        let at = |x| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0));
        let edge = PgoEdge {
            pose_a: 0,
            pose_b: 1,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1e160, 0.0, 0.0)),
            weight: 1e-10,
        };
        let result = solve(&[at(0.0), at(1e160 + 1e150)], &[edge], &[0]);
        assert!(matches!(result, Err(PgoError::NonFiniteCost)));
    }

    #[test]
    fn a_large_constant_cost_does_not_discard_the_solution() {
        let at = |x| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0));
        let edge = |pose_a, pose_b, weight| PgoEdge {
            pose_a,
            pose_b,
            t_ab_meas: SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1.0, 0.0, 0.0)),
            weight,
        };
        // The edge between the fixed poses is 1 m off; pose 2 starts 1 mm off.
        let poses = [at(0.0), at(2.0), at(3.001)];
        let edges = [edge(0, 1, 1e6), edge(1, 2, 1.0)];
        let result = solve(&poses, &edges, &[0, 1]).expect("solve");
        assert!(result.converged);
        assert!((result.poses[2].translation.x - 3.0).abs() < 1e-9);
        assert!(result.final_cost <= result.initial_cost);
    }
}
