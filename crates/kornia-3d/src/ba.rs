//! Dedicated bundle adjustment solver.
//!
//! Provides [`bundle_adjust`] which jointly optimizes camera poses and 3D point
//! positions by minimizing reprojection error using Levenberg-Marquardt with
//! analytical Jacobians.
//!
//! **Note:** The reprojection model uses only the pinhole parameters
//! (`fx`, `fy`, `cx`, `cy`). Distortion coefficients on [`PinholeCamera`] are
//! ignored. Pixel observations must be **undistorted** before being passed in,
//! otherwise the optimizer will minimize the wrong objective.

use std::sync::Arc;

use kornia_algebra::optim::{
    CauchyLoss, Factor, FactorError, FactorResult, HuberLoss, LevenbergMarquardt,
    LinearizationResult, OptimizerError, Problem, ProblemError, RobustLoss, Variable, VariableType,
};
use kornia_algebra::{Mat3F64, QuatF64, Vec3AF32, Vec3F64, SE3F32, SO3F32};

use crate::camera::PinholeCamera;
use crate::pose::Pose3d;
use crate::ransac::RobustKernelKind;

/// Errors that can occur during bundle adjustment.
#[derive(Debug, thiserror::Error)]
pub enum BaError {
    /// Failed to set up the optimization problem (e.g. duplicate variable).
    #[error("Problem setup error: {0}")]
    Problem(#[from] ProblemError),

    /// The optimizer failed during solving.
    #[error("Optimization error: {0}")]
    Optimizer(#[from] OptimizerError),

    /// Invalid input to bundle adjustment.
    #[error("Invalid input: {0}")]
    InvalidInput(String),
}

/// A single observation linking a pose to a 3D point via a pixel measurement.
#[derive(Debug, Clone, Copy)]
pub struct BaObservation {
    /// Index into the poses slice.
    pub pose_idx: usize,
    /// Index into the points slice.
    pub point_idx: usize,
    /// Observed pixel `[u, v]` (**must be undistorted**).
    pub pixel: [f32; 2],
    /// If true, this observation's pose is held fixed during optimization. Give every observation
    /// of a pose the same value; [`crate::ba_schur::bundle_adjust_schur`] says what happens when
    /// they differ. The same holds for `fixed_point`.
    pub fixed_pose: bool,
    /// If true, this observation's 3D point is held fixed during optimization
    /// — used for "motion-only" BA where pose is refined against a known map.
    pub fixed_point: bool,
    /// Optional metric depth measurement at this observation pixel.
    /// When `Some(d)`, the BA cost gains a depth residual:
    ///   `r_depth = (Z_pred - d) / depth_sigma`
    /// where `Z_pred = (R · X + t)[2]` in the camera frame. This anchors the
    /// global scale of the reconstruction and prevents the scale-drift mode
    /// that pure reprojection BA cannot constrain.
    ///
    /// Currently only honoured by [`crate::ba_schur::bundle_adjust_schur`].
    pub depth_meas: Option<f32>,
    /// Standard deviation (metres) for the depth residual. Ignored when
    /// `depth_meas` is `None`.
    pub depth_sigma: f32,
}

impl Default for BaObservation {
    fn default() -> Self {
        Self {
            pose_idx: 0,
            point_idx: 0,
            pixel: [0.0, 0.0],
            fixed_pose: false,
            fixed_point: false,
            depth_meas: None,
            depth_sigma: 1.0,
        }
    }
}

impl BaObservation {
    /// Attach a metric depth measurement and its uncertainty (sigma in metres).
    pub fn with_depth(mut self, depth: f32, sigma: f32) -> Self {
        self.depth_meas = Some(depth);
        self.depth_sigma = sigma;
        self
    }
}

/// Optional per-pose translation prior. When present, BA cost gains a
/// residual per pose `i`:
///
/// ```text
///     r_pos_i = (C_i_world - prior_i) / σ
/// ```
///
/// where `C_i_world = -R_CW_i^T · t_CW_i` is the camera centre in the world
/// frame (the inverse-transformed origin of the camera-frame). Use this to
/// anchor BA to a known metric trajectory (e.g. RGB-D PnP chain-VO output)
/// so lateral / vertical drift doesn't accumulate during LM. Unlike
/// `BaObservation::depth_meas` (which only constrains the cam-frame Z of
/// the pose translation), this residual constrains all three axes of the
/// pose's world-frame position simultaneously.
///
/// Currently only honoured by [`crate::ba_schur::bundle_adjust_schur`].
///
/// An optional ORIENTATION term rides along on the same struct — see [`BaPosePrior::up_world`].
#[derive(Debug, Clone, Copy)]
pub struct BaPosePrior {
    /// Prior camera centre in world frame.
    pub center_world: [f32; 3],
    /// Standard deviation (metres). Clamped to ≥ 1e-6 internally. Smaller
    /// σ → tighter anchor.
    pub sigma: f32,
    /// Optional orientation (up-vector) prior: the world-frame direction that this camera's
    /// camera's IMAGE-UP axis `(0, −1, 0)` is claimed to point along. When `Some`, the BA cost gains
    ///
    /// ```text
    ///     r_up_i = (R_i^T · (0, −1, 0) − up_world) / up_sigma
    /// ```
    ///
    /// `None` — the default — disables the term entirely.
    ///
    /// # Why the solver needs it
    ///
    /// The centre prior above constrains position and nothing else. On a single forward pass
    /// with no revisits, **nothing in the image data observes absolute orientation**: the
    /// reprojection objective is invariant to a global rotation, and along a monocular chain the
    /// small per-frame rotation errors integrate into unbounded tilt drift that no amount of
    /// reprojection refinement can see, let alone remove. A soft per-view up prior is the only
    /// term in this solver that bounds it.
    ///
    /// Purely rotational: the Jacobian is `[R^T·(0,−1,0)]×` in the ω block and zero in the ρ block,
    /// so like the centre prior it augments only the on-diagonal camera block `A_ii` in the Schur
    /// reduction.
    pub up_world: Option<[f32; 3]>,
    /// Standard deviation of the up prior, in unit-vector units (e.g. 0.25 ≈ tolerating ~14° of
    /// tilt at 1σ). Clamped to ≥ 1e-6 internally. Ignored when [`Self::up_world`] is `None`.
    pub up_sigma: f32,
}

impl Default for BaPosePrior {
    fn default() -> Self {
        Self {
            center_world: [0.0; 3],
            sigma: 1.0,
            up_world: None,
            up_sigma: 0.25,
        }
    }
}

impl BaPosePrior {
    /// A centre-only prior: anchor the camera centre at `center_world` with standard deviation
    /// `sigma`, no orientation term.
    pub fn new(center_world: [f32; 3], sigma: f32) -> Self {
        Self {
            center_world,
            sigma,
            ..Default::default()
        }
    }

    /// An ORIENTATION-ONLY prior: constrain which way the camera is facing, and nothing about
    /// where it is.
    ///
    /// There is no "disable the centre term" flag; the centre residual is disabled by making its
    /// sigma large enough that its contribution vanishes. That convention lives here rather than
    /// at each call site so it is stated — and picked — once: `1e6` puts a metre of centre error
    /// at `1e-6` of whitened residual, which is below the solver's own convergence tolerances.
    pub fn orientation_only(up_world: [f32; 3], up_sigma: f32) -> Self {
        Self {
            center_world: [0.0; 3],
            sigma: 1e6,
            up_world: Some(up_world),
            up_sigma,
        }
    }

    /// Attach an orientation prior claiming that image-up `(0, −1, 0)` points along `up_world`.
    pub fn with_up(mut self, up_world: [f32; 3], up_sigma: f32) -> Self {
        self.up_world = Some(up_world);
        self.up_sigma = up_sigma;
        self
    }
}

/// Constant-velocity motion prior over a triplet of consecutive shots (OpenSfM's
/// `LinearMotionError`).
///
/// Encodes "shot `i1` lies a fraction `alpha` of the way from `i0` to `i2`, and rotation advances
/// at constant angular velocity". The translation term deliberately uses the norm-RATIO form
/// `alpha − ‖C1−C0‖/‖C2−C0‖` rather than a position difference: a raw difference is degenerate
/// while scale is itself being estimated (shrinking the whole map satisfies it), whereas the
/// ratio is scale-invariant and constrains only the SHAPE of the motion.
///
/// # Why the solver needs it
///
/// Reprojection alone leaves a keyframe's baseline nearly unconstrained when its neighbours sit
/// close together — the near-zero-baseline mode, where a frame's translation wanders along the
/// viewing direction at almost no cost and the whole trajectory picks up scale drift. The
/// triplet prior couples three consecutive poses so a middle frame that jumps off the local
/// trajectory pays for it, while asserting no absolute scale of its own.
///
/// Unlike every other residual family in this solver it touches THREE pose blocks, so it is the
/// only one that contributes off-diagonal pose-pose blocks to the reduced camera system.
///
/// Currently only honoured by [`crate::ba_schur::bundle_adjust_schur_with_all_priors`].
#[derive(Debug, Clone, Copy)]
pub struct BaMotionPrior {
    /// First pose index of the triplet, in temporal order.
    pub i0: usize,
    /// Middle pose index.
    pub i1: usize,
    /// Last pose index.
    pub i2: usize,
    /// Fractional position of `i1` between `i0` and `i2` (0..1), e.g. from frame timestamps.
    pub alpha: f32,
    /// Sigma of the translation-ratio residual (unitless). Clamped to ≥ 1e-6 internally.
    pub position_sigma: f32,
    /// Sigma of the angular-velocity residual (radians). Clamped to ≥ 1e-6 internally.
    pub orientation_sigma: f32,
}

/// Parameters for bundle adjustment.
pub struct BaParams {
    /// Maximum number of LM iterations.
    pub max_iterations: usize,
    /// Cost convergence tolerance.
    pub cost_tolerance: f32,
    /// Gradient convergence tolerance.
    pub gradient_tolerance: f32,
    /// Initial LM damping parameter.
    pub initial_lambda: f32,
    /// M-estimator kernel applied per-residual in the IRLS normal
    /// equations. Plumbed through [`kornia_algebra::optim::Factor::get_loss`]
    /// to the LM solver:
    /// - `Identity` → no loss (plain L2 fast path).
    /// - `Huber`    → [`kornia_algebra::optim::HuberLoss`].
    /// - `Cauchy`   → [`kornia_algebra::optim::CauchyLoss`].
    /// - `Tukey`    → currently maps to `CauchyLoss` (Tukey isn't yet
    ///   exposed by `kornia_algebra::optim::losses`; both are smooth
    ///   redescenders and produce qualitatively similar weight curves).
    pub robust: RobustKernelKind,
    /// Squared scale parameter for [`Self::robust`]. The square root is
    /// the linear scale fed to `HuberLoss::new`/`CauchyLoss::new`. Default
    /// `f32::INFINITY` collapses to the L2 fast path even for non-Identity
    /// kernel choices.
    pub robust_scale_sq: f32,
    /// Robust-kernel scale (squared) for the σ-WHITENED residual families — the per-observation
    /// depth residual ([`BaObservation::depth_meas`]) and the constant-velocity motion prior
    /// ([`BaMotionPrior`]). `0.0` (the default) reuses [`Self::robust_scale_sq`], preserving the
    /// historical single-knee behaviour.
    ///
    /// These families live in different units from reprojection. Reprojection residuals are in
    /// normalized-camera units, where a sensible Huber knee is ~2 px / fx ≈ 0.004. Sharing one
    /// knee across both therefore gates a perfectly ordinary 1σ depth measurement like a
    /// hundreds-of-σ reprojection outlier: it survives with a few percent of its intended weight,
    /// which silently disables metric anchoring while still injecting a biased gradient.
    ///
    /// # Picking a value — it depends on how the CALLER scaled its sigmas
    ///
    /// The knee is in whatever units the caller's `depth_sigma` and prior sigmas leave the
    /// residuals in, and there are two conventions in use:
    ///
    /// * **Fully whitened** — the caller divides each residual by its own sigma, so `1.0` already
    ///   means one standard deviation. Use the textbook knee directly:
    ///   `depth_robust_scale_sq = 1.345² ≈ 1.81` (95% Gaussian efficiency).
    /// * **Deflated into reprojection units** — the caller folds a reference reprojection sigma
    ///   `σ_r` into its sigmas so every family shares one numeric range. The knee must be deflated
    ///   to match: `depth_robust_scale_sq = (1.345 · σ_r)²`. This is what
    ///   `kornia_calib::sfm::reconstruct` does, and with `σ_r ≈ 0.005` it lands near `4.5e-5` —
    ///   four orders of magnitude from the whitened value, which is correct, not a typo.
    ///
    /// Both are consistent; what is NOT consistent is mixing them. Whichever the caller chose, the
    /// sigmas fed to the residuals and the knee fed here must come from the same convention.
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub depth_robust_scale_sq: f32,
    /// Score depth measurements in LOG space, `r = ln(z / (s·m)) / σ`, instead of the absolute
    /// `r = (z − m) / σ`. **`false` by default**, which keeps the existing behaviour.
    ///
    /// The absolute form makes `σ` a distance in metres, so the same fractional depth error costs
    /// ten times more at 10 m than at 1 m and far structure dominates the solve. A monocular depth
    /// network's error is not shaped like that — it is roughly proportional to depth — so the log
    /// form, where `σ` is a FRACTION of depth, is the one that matches it and is comparable across
    /// near and far points.
    ///
    /// Turning this on also makes [`Self::depth_scale_prior`] and [`Self::depth_scales_init`] live,
    /// because a relative residual is only meaningful once each view's depth scale is free.
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub depth_log_residual: bool,
    /// Weight `λ` of the prior pulling each per-view depth scale toward **1.0** — the claim that
    /// the metric network's own scale is correct. Negative FREEZES the scales at their seed.
    ///
    /// Inert unless [`Self::depth_log_residual`] is set. Note the anchor is absolute and NOT the
    /// seed: callers typically re-fit the seed against the current geometry before every solve, so
    /// shrinking toward the seed means "stay near wherever the geometry already is" — the prior
    /// then tracks drift instead of resisting it. Measured on a 365-keyframe walk, seed-anchored
    /// `λ = 1` doubled the map (54.8 m → 108 m of trajectory) while every scale-INVARIANT metric
    /// improved: the signature of a reconstruction whose shape is fine and whose gauge came loose.
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub depth_scale_prior: f32,
    /// Starting value for each view's depth scale; a robust median fit is the intended seed.
    /// Missing or short entries default to `1.0`.
    ///
    /// This only sets where the solve STARTS — worth having, since it puts the log residual near
    /// its optimum on iteration one instead of making the solver discover the scale — and does not
    /// change what it is pulled toward. See [`Self::depth_scale_prior`].
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub depth_scales_init: Vec<f32>,
    /// Assemble and factorise the reduced camera system SPARSELY instead of densely.
    ///
    /// Two cameras occupy a nonzero 6×6 block of `M = A − B C⁻¹ Bᵀ` only if they share a point, or
    /// are coupled by a [`BaMotionPrior`]. On a small problem nearly every pair does, and the dense
    /// path is the right one — which is why this defaults to `false`. On a long sequential capture
    /// it is the opposite: cameras hundreds of frames apart share nothing, the block pattern is
    /// overwhelmingly zero, and the dense path pays `O(dim²)` memory and `O(dim³)` factorisation
    /// for structure that is not there.
    ///
    /// This changes HOW the reduced system is stored and factorised, not WHAT it contains: the
    /// lower triangle handed to the Cholesky is bit-identical either way. Two tests pin that at
    /// different levels, and neither alone is the whole claim —
    /// `sparse_lower_triangle_is_bit_identical_to_the_dense_one` compares the two STORAGE layers
    /// bit-for-bit via `f64::to_bits` on a hand-built system, while
    /// `sparse_reduced_system_matches_dense_on_a_sequential_capture` runs the real driver both ways
    /// and compares at 1e-6. So the assembly is bit-tested and the driver is A/B-tested.
    ///
    /// The two *solutions* still differ at roundoff, because a fill-reducing sparse Cholesky and a
    /// dense one do not perform the same floating-point operations in the same order.
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub sparse_reduced_system: bool,
    /// Refine the focal length as a SHARED parameter across every camera.
    ///
    /// The free variable is a dimensionless scale `α` on the seed focals, not an absolute `fx`:
    /// `fx = α·fx₀`, `fy = α·fy₀`, seeded at `α = 1`. That fixes the aspect ratio (COLMAP's
    /// `SIMPLE_RADIAL` carries one focal for both axes) and stays meaningful for callers that
    /// bundle-adjust in NORMALISED coordinates, where `fx₀ = 1` and an absolute focal is not a
    /// focal. `cx`/`cy` stay fixed — the principal point is the least observable intrinsic, and
    /// `SIMPLE_RADIAL` fixes it too.
    ///
    /// SHARED means exactly that: [`BaObservation`] carries no camera index, so every observation
    /// is assumed to come from the one physical camera named by the solver's `camera` argument.
    ///
    /// `α` is clamped to `[0.1, 10]` — COLMAP's `min_focal_length_ratio` / `max_focal_length_ratio`
    /// band, read as a ratio to the SEED, since no image dimensions are available here and the
    /// band therefore cannot be expressed against the sensor.
    ///
    /// Use this WITH A GAUGE. With every pose free and no depth or pose prior, focal trades
    /// against map scale — the classic focal/depth ambiguity — so the fit is only as determined as
    /// the fixed poses, pose priors or depth measurements make it. On a degenerate segment (pure
    /// rotation, a single plane) the intrinsic step falls back to zero rather than failing.
    ///
    /// Default `false`, and with both this and [`Self::refine_k1`] false the solve is bit-identical
    /// to one run before either parameter existed.
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub refine_focal: bool,
    /// Refine the radial distortion coefficient `k1` as a SHARED parameter across every camera.
    ///
    /// Seeded from `camera.k1` when this is set — and ONLY when it is set. With this `false` the
    /// solver pins `k1 = 0` as it always has, whatever the camera carries; that is what keeps
    /// existing callers bit-identical.
    ///
    /// `k1` is clamped so `1 + k1·r²` stays positive over the largest `r²` seen in the
    /// linearisation pass: past that bound the radial map folds the image over on itself and the
    /// residual stops being a function of the geometry.
    ///
    /// Default `false`. The shared-camera assumption in [`Self::refine_focal`] applies identically.
    ///
    /// Only read by [`crate::ba_schur`]; ignored by [`bundle_adjust`].
    pub refine_k1: bool,
}

impl Default for BaParams {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            cost_tolerance: 1e-5,
            gradient_tolerance: 1e-5,
            initial_lambda: 1e-3,
            robust: RobustKernelKind::Identity,
            robust_scale_sq: f32::INFINITY,
            depth_robust_scale_sq: 0.0,
            depth_log_residual: false,
            depth_scale_prior: -1.0,
            depth_scales_init: Vec::new(),
            sparse_reduced_system: false,
            refine_focal: false,
            refine_k1: false,
        }
    }
}

/// Result of bundle adjustment.
pub struct BaResult {
    /// Optimized poses.
    pub poses: Vec<Pose3d>,
    /// Optimized 3D points.
    pub points: Vec<Vec3F64>,
    /// Fitted per-view depth scale, one per pose. EMPTY unless
    /// [`BaParams::depth_log_residual`] was set.
    pub depth_scales: Vec<f32>,
    /// Fitted shared intrinsics — the seed camera with `fx`/`fy` scaled by the fitted `α` and `k1`
    /// replaced by the fitted coefficient. `None` unless [`BaParams::refine_focal`] or
    /// [`BaParams::refine_k1`] was set, so nothing is invented for callers that did not ask.
    ///
    /// `cx`, `cy`, `k2`, `p1`, `p2` are copied through untouched; this solver does not fit them.
    pub camera: Option<PinholeCamera>,
    /// Number of LM iterations performed.
    pub iterations: usize,
    /// Whether the optimizer converged.
    pub converged: bool,
    /// Value of the objective at the returned solution — `Σ ½ρ(‖r‖²)` over every residual the
    /// solver scored, with `ρ` the robust loss selected by [`BaParams::robust`] (identity when
    /// none). For an unrobustified problem this is the familiar `½Σ‖r‖²`.
    ///
    /// This is the quantity the optimiser minimises and the quantity its accept test compares,
    /// so it is the only way a caller can check that the two agree. That matters more than it
    /// sounds: this solver previously scored an IRLS surrogate `½ρ'(s)·s` instead of `½ρ(s)`,
    /// which is half the true value on every downweighted observation, and the discrepancy was
    /// invisible from outside because nothing reported the cost.
    pub final_cost: f32,
}

// ---------------------------------------------------------------------------
// f32 ↔ f64 conversion helpers
// ---------------------------------------------------------------------------

/// Translation alone preserves the units of depth measurements and priors.
pub(crate) struct BaFrame {
    origin: Vec3F64,
}

impl BaFrame {
    #[cfg(test)]
    pub(crate) const IDENTITY: Self = Self {
        origin: Vec3F64::ZERO,
    };

    pub(crate) fn new(
        poses: &[Pose3d],
        points: &[Vec3F64],
        observations: &[BaObservation],
    ) -> Self {
        let finite = |p: &Vec3F64| p.to_array().into_iter().all(f64::is_finite);
        // Count each observed pose once, excluding unregistered placeholder poses.
        // Fixed pairs still constrain shared intrinsics in Schur BA.
        let mut observed = vec![false; poses.len()];
        for obs in observations {
            if obs.pose_idx < poses.len() && points.get(obs.point_idx).is_some_and(finite) {
                observed[obs.pose_idx] = true;
            }
        }

        let centres = poses
            .iter()
            .enumerate()
            .filter(|(i, pose)| {
                observed[*i] && pose.rotation.is_finite() && finite(&pose.translation)
            })
            .map(|(_, pose)| pose.camera_centre())
            .filter(finite);
        let origin = Self::median(centres).unwrap_or(Vec3F64::ZERO);
        Self { origin }
    }

    fn median(points: impl Iterator<Item = Vec3F64> + Clone) -> Option<Vec3F64> {
        let (lower, upper) = points.size_hint();
        let mut values = Vec::with_capacity(upper.unwrap_or(lower));
        let mut axis = |component: fn(Vec3F64) -> f64| {
            values.clear();
            values.extend(points.clone().map(component));
            if values.is_empty() {
                return None;
            }
            let mid = values.len() / 2;
            Some(*values.select_nth_unstable_by(mid, f64::total_cmp).1)
        };
        Some(Vec3F64::new(axis(|p| p.x)?, axis(|p| p.y)?, axis(|p| p.z)?))
    }

    pub(crate) fn point_in(&self, point: Vec3F64) -> Vec3F64 {
        point - self.origin
    }

    pub(crate) fn point_out(&self, point: Vec3F64) -> Vec3F64 {
        point + self.origin
    }

    pub(crate) fn pose_to_se3(&self, pose: &Pose3d) -> SE3F32 {
        // Preserve R * p + t before rounding either large term to f32.
        let t = pose.translation + pose.rotation * self.origin;
        SE3F32::new(
            SO3F32::from_matrix(&pose.rotation.as_mat3af32()),
            t.as_vec3af32(),
        )
    }

    pub(crate) fn se3_to_pose(&self, se3: &SE3F32) -> Pose3d {
        // Normalize in f64 to prevent (R^T R - I) * origin drift in camera_centre().
        let q64 = QuatF64::from_array(se3.r.q.to_array().map(f64::from)).normalize();
        let r = Mat3F64::from_quat(q64);
        Pose3d::new(r, Vec3F64::from(se3.t) - r * self.origin)
    }

    fn se3_params_to_pose(&self, params: &[f32]) -> Pose3d {
        self.se3_to_pose(&SE3F32::from_params(params))
    }

    pub(crate) fn prior_in(&self, prior: BaPosePrior) -> BaPosePrior {
        let centre = Vec3F64::from_array(prior.center_world.map(f64::from));
        BaPosePrior {
            center_world: self.point_in(centre).as_vec3af32().to_array(),
            ..prior
        }
    }
}

// ---------------------------------------------------------------------------
// Reprojection factor with analytical Jacobians
// ---------------------------------------------------------------------------

/// Fix the floor for the whole solve so trial costs use the same projection as the Jacobians.
/// Count every scored sighting, transforming in f64 before rounding the floor to solver precision.
pub(crate) fn reprojection_floor<'a>(
    poses: &[Pose3d],
    points: &[Vec3F64],
    observations: impl Iterator<Item = &'a BaObservation>,
) -> f32 {
    const LEGACY_FLOOR: f64 = 1e-3;
    let mut depths = Vec::with_capacity(observations.size_hint().1.unwrap_or(0));
    for obs in observations {
        let (Some(pose), Some(point)) = (poses.get(obs.pose_idx), points.get(obs.point_idx)) else {
            continue;
        };
        let z = pose.transform_point(point).z;
        if z.is_finite() && z > 0.0 {
            depths.push(z);
        }
    }
    if depths.is_empty() {
        return LEGACY_FLOOR as f32;
    }
    let mid = depths.len() / 2;
    let even = depths.len().is_multiple_of(2);
    let (lower, upper, _) = depths.select_nth_unstable_by(mid, f64::total_cmp);
    let median = if even {
        upper.midpoint(lower.iter().copied().fold(0.0, f64::max))
    } else {
        *upper
    };
    // sqrt(f32::MIN_POSITIVE) = 2^-63 keeps (1 / z)^2 at most 2^126 in both Jacobians.
    let floor = LEGACY_FLOOR * median.min(1.0);
    floor.max(f64::from(f32::MIN_POSITIVE.sqrt())) as f32
}

#[inline]
pub(crate) fn clamp_signed_z(z: f32, min_z: f32) -> f32 {
    if z.abs() < min_z {
        if z >= 0.0 {
            min_z
        } else {
            -min_z
        }
    } else {
        z
    }
}

/// Internal reprojection factor for the BA solver.
struct ReprojFactor {
    obs_u: f32,
    obs_v: f32,
    min_z: f32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    /// When set, the pose is fixed and only the point is optimized.
    fixed_pose: Option<[f32; 7]>,
    /// When set, the 3D point is fixed and only the pose is optimized
    /// (motion-only BA: refines a single pose against a known map).
    fixed_point: Option<[f32; 3]>,
    /// Optional robust loss applied to this observation's residual by the
    /// optimiser via `Factor::get_loss`. Shared across every factor in the
    /// BA problem (one Arc allocation per `bundle_adjust` call).
    loss: Option<Arc<dyn RobustLoss>>,
}

impl ReprojFactor {
    fn new(obs: [f32; 2], camera: &PinholeCamera, min_z: f32) -> Self {
        Self {
            obs_u: obs[0],
            obs_v: obs[1],
            min_z,
            fx: camera.fx as f32,
            fy: camera.fy as f32,
            cx: camera.cx as f32,
            cy: camera.cy as f32,
            fixed_pose: None,
            fixed_point: None,
            loss: None,
        }
    }

    /// Project a world point through an SE3 pose, returning `(u, v, z_cam)`.
    ///
    /// Clamps the effective z to ±min_z so cheirality violations (z ≤ 0) and
    /// near-zero depths don't blow up the analytical Jacobian's 1/z and 1/z²
    /// terms. The robust loss attached to the factor saturates the inflated
    /// residual that results, so bad observations have bounded influence on
    /// the linear solve rather than aborting it.
    fn project(
        &self,
        pose_params: &[f32],
        point_params: &[f32],
    ) -> Result<(f32, f32, f32), FactorError> {
        let se3 = SE3F32::from_params(pose_params);
        let pw = Vec3AF32::new(point_params[0], point_params[1], point_params[2]);
        let pc = se3 * pw;
        let z_clamped = clamp_signed_z(pc.z, self.min_z);
        let inv_z = 1.0 / z_clamped;
        Ok((
            self.fx * pc.x * inv_z + self.cx,
            self.fy * pc.y * inv_z + self.cy,
            z_clamped,
        ))
    }

    /// Analytical Jacobian for pose (6 DOF) + point (3 DOF).
    ///
    /// Returns a row-major 2×9 flat array.
    /// Tangent convention: `[upsilon(0..3), omega(3..6)]` matching `SE3F32::retract`.
    fn analytical_jacobian_full(
        &self,
        pose_params: &[f32],
        point_params: &[f32],
    ) -> FactorResult<Vec<f32>> {
        let se3 = SE3F32::from_params(pose_params);
        let r = se3.r.matrix();
        let pw = Vec3AF32::new(point_params[0], point_params[1], point_params[2]);
        let pc = se3 * pw;

        // Clamp z to match the forward projection (keeps Jacobian finite).
        let z = clamp_signed_z(pc.z, self.min_z);
        let inv_z = 1.0 / z;
        let inv_z2 = inv_z * inv_z;

        // J_proj row coefficients
        let a0 = self.fx * inv_z;
        let a2 = -self.fx * pc.x * inv_z2;
        let b1 = self.fy * inv_z;
        let b2 = -self.fy * pc.y * inv_z2;

        // Rotation matrix elements: R[row][col]
        let r00 = r.col(0).x;
        let r01 = r.col(1).x;
        let r02 = r.col(2).x;
        let r10 = r.col(0).y;
        let r11 = r.col(1).y;
        let r12 = r.col(2).y;
        let r20 = r.col(0).z;
        let r21 = r.col(1).z;
        let r22 = r.col(2).z;

        let (px, py, pz) = (pw.x, pw.y, pw.z);

        // S = -R * skew(p_w)
        // S[i][j] columns:
        //   col 0: -pz*R[:,1] + py*R[:,2]
        //   col 1:  pz*R[:,0] - px*R[:,2]
        //   col 2: -py*R[:,0] + px*R[:,1]
        let s00 = -pz * r01 + py * r02;
        let s10 = -pz * r11 + py * r12;
        let s20 = -pz * r21 + py * r22;

        let s01 = pz * r00 - px * r02;
        let s11 = pz * r10 - px * r12;
        let s21 = pz * r20 - px * r22;

        let s02 = -py * r00 + px * r01;
        let s12 = -py * r10 + px * r11;
        let s22 = -py * r20 + px * r21;

        // J_pt = J_proj * R (also equals upsilon part of pose jacobian)
        let jpt_00 = a0 * r00 + a2 * r20;
        let jpt_01 = a0 * r01 + a2 * r21;
        let jpt_02 = a0 * r02 + a2 * r22;
        let jpt_10 = b1 * r10 + b2 * r20;
        let jpt_11 = b1 * r11 + b2 * r21;
        let jpt_12 = b1 * r12 + b2 * r22;

        // J_omega = J_proj * S
        let jom_00 = a0 * s00 + a2 * s20;
        let jom_01 = a0 * s01 + a2 * s21;
        let jom_02 = a0 * s02 + a2 * s22;
        let jom_10 = b1 * s10 + b2 * s20;
        let jom_11 = b1 * s11 + b2 * s21;
        let jom_12 = b1 * s12 + b2 * s22;

        // Row-major 2×9: [pose(6), point(3)]
        Ok(vec![
            // Row 0 (du)
            jpt_00, jpt_01, jpt_02, // upsilon
            jom_00, jom_01, jom_02, // omega
            jpt_00, jpt_01, jpt_02, // point (same as upsilon)
            // Row 1 (dv)
            jpt_10, jpt_11, jpt_12, // upsilon
            jom_10, jom_11, jom_12, // omega
            jpt_10, jpt_11, jpt_12, // point (same as upsilon)
        ])
    }

    /// Analytical Jacobian for pose only (fixed point).
    ///
    /// Returns a row-major 2×6 flat array. Columns are the first 6 columns of
    /// `analytical_jacobian_full` (upsilon then omega).
    fn analytical_jacobian_pose_only(
        &self,
        pose_params: &[f32],
        point_params: &[f32],
    ) -> FactorResult<Vec<f32>> {
        let full = self.analytical_jacobian_full(pose_params, point_params)?;
        // Row 0: full[0..6]; Row 1: full[9..15]
        Ok(vec![
            full[0], full[1], full[2], full[3], full[4], full[5], full[9], full[10], full[11],
            full[12], full[13], full[14],
        ])
    }

    /// Analytical Jacobian for point only (fixed pose).
    ///
    /// Returns a row-major 2×3 flat array.
    fn analytical_jacobian_point_only(
        &self,
        pose_params: &[f32],
        point_params: &[f32],
    ) -> FactorResult<Vec<f32>> {
        let se3 = SE3F32::from_params(pose_params);
        let r = se3.r.matrix();
        let pw = Vec3AF32::new(point_params[0], point_params[1], point_params[2]);
        let pc = se3 * pw;

        let z = clamp_signed_z(pc.z, self.min_z);
        let inv_z = 1.0 / z;
        let inv_z2 = inv_z * inv_z;

        let a0 = self.fx * inv_z;
        let a2 = -self.fx * pc.x * inv_z2;
        let b1 = self.fy * inv_z;
        let b2 = -self.fy * pc.y * inv_z2;

        let r00 = r.col(0).x;
        let r01 = r.col(1).x;
        let r02 = r.col(2).x;
        let r10 = r.col(0).y;
        let r11 = r.col(1).y;
        let r12 = r.col(2).y;
        let r20 = r.col(0).z;
        let r21 = r.col(1).z;
        let r22 = r.col(2).z;

        Ok(vec![
            a0 * r00 + a2 * r20,
            a0 * r01 + a2 * r21,
            a0 * r02 + a2 * r22,
            b1 * r10 + b2 * r20,
            b1 * r11 + b2 * r21,
            b1 * r12 + b2 * r22,
        ])
    }
}

impl Factor for ReprojFactor {
    fn linearize(
        &self,
        params: &[&[f32]],
        compute_jacobian: bool,
    ) -> FactorResult<LinearizationResult> {
        // Resolve pose + point params from either the optimizer's `params` or
        // the factor's internal fixed buffers. Three variants are valid:
        //   fixed_pose only       → params = [point]
        //   fixed_point only      → params = [pose]
        //   neither fixed (joint) → params = [pose, point]
        let (pose_params, point_params): (&[f32], &[f32]) =
            match (&self.fixed_pose, &self.fixed_point) {
                (Some(fp), None) => {
                    if params.len() != 1 {
                        return Err(FactorError::DimensionMismatch {
                            expected: 1,
                            actual: params.len(),
                        });
                    }
                    (fp.as_slice(), params[0])
                }
                (None, Some(fpt)) => {
                    if params.len() != 1 {
                        return Err(FactorError::DimensionMismatch {
                            expected: 1,
                            actual: params.len(),
                        });
                    }
                    (params[0], fpt.as_slice())
                }
                (None, None) => {
                    if params.len() != 2 {
                        return Err(FactorError::DimensionMismatch {
                            expected: 2,
                            actual: params.len(),
                        });
                    }
                    (params[0], params[1])
                }
                (Some(_), Some(_)) => {
                    // Both fixed → factor is a constant; shouldn't be added.
                    return Err(FactorError::DimensionMismatch {
                        expected: 1,
                        actual: 0,
                    });
                }
            };

        // Cheirality (z ≤ 0) is no longer an abort. The robust loss attached
        // to this factor saturates the residual for bad projections, while
        // clamping z to the solve floor keeps the analytical Jacobian finite so
        // the linear solve stays well-conditioned (no NaN/Inf from 1/z).
        let (u, v, _z) = self.project(pose_params, point_params)?;
        let residual = vec![u - self.obs_u, v - self.obs_v];

        match (&self.fixed_pose, &self.fixed_point) {
            (Some(_), None) => {
                let jacobian = if compute_jacobian {
                    Some(self.analytical_jacobian_point_only(pose_params, point_params)?)
                } else {
                    None
                };
                Ok(LinearizationResult::new(residual, jacobian, 3))
            }
            (None, Some(_)) => {
                let jacobian = if compute_jacobian {
                    Some(self.analytical_jacobian_pose_only(pose_params, point_params)?)
                } else {
                    None
                };
                Ok(LinearizationResult::new(residual, jacobian, 6))
            }
            (None, None) => {
                let jacobian = if compute_jacobian {
                    Some(self.analytical_jacobian_full(pose_params, point_params)?)
                } else {
                    None
                };
                Ok(LinearizationResult::new(residual, jacobian, 9))
            }
            (Some(_), Some(_)) => Err(FactorError::DimensionMismatch {
                expected: 1,
                actual: 0,
            }),
        }
    }

    fn residual_dim(&self) -> usize {
        2
    }

    fn num_variables(&self) -> usize {
        match (&self.fixed_pose, &self.fixed_point) {
            (None, None) => 2,
            (Some(_), None) | (None, Some(_)) => 1,
            (Some(_), Some(_)) => 0,
        }
    }

    fn variable_local_dim(&self, idx: usize) -> usize {
        match (&self.fixed_pose, &self.fixed_point) {
            (Some(_), None) => 3, // point only
            (None, Some(_)) => 6, // pose only
            (None, None) => match idx {
                0 => 6,
                1 => 3,
                _ => 0,
            },
            (Some(_), Some(_)) => 0,
        }
    }

    fn get_loss(&self) -> Option<&dyn RobustLoss> {
        self.loss.as_deref()
    }
}

/// Translate a [`BaParams`] robust kernel choice into a shared
/// [`RobustLoss`] instance. Identity returns `None` so factors fall back
/// to plain L2 (the optim solver's fast path). Tukey isn't yet exposed
/// by `kornia-algebra::optim::losses` — caller falls back to Cauchy.
fn build_robust_loss(params: &BaParams) -> Option<Arc<dyn RobustLoss>> {
    use crate::ransac::RobustKernelKind;
    if !params.robust_scale_sq.is_finite() || params.robust_scale_sq <= 0.0 {
        return None;
    }
    // BaParams stores the *squared* scale (matches the kornia-3d kernel
    // surface); kornia-algebra's losses take the linear scale.
    let scale = params.robust_scale_sq.sqrt();
    match params.robust {
        RobustKernelKind::Identity => None,
        RobustKernelKind::Huber => HuberLoss::new(scale).ok().map(|l| {
            let arc: Arc<dyn RobustLoss> = Arc::new(l);
            arc
        }),
        // Tukey not yet in kornia-algebra; fall back to Cauchy which is
        // also a smooth redescender. Documented in BaParams::robust doc.
        RobustKernelKind::Cauchy | RobustKernelKind::Tukey => {
            CauchyLoss::new(scale).ok().map(|l| {
                let arc: Arc<dyn RobustLoss> = Arc::new(l);
                arc
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Run bundle adjustment over a set of poses, points, and observations.
///
/// Jointly optimizes camera poses (SE3) and 3D point positions by minimizing
/// reprojection error using Levenberg-Marquardt with analytical Jacobians.
///
/// Only the pinhole intrinsics (`fx`, `fy`, `cx`, `cy`) are used for
/// projection; distortion coefficients are **ignored**. All pixel observations
/// in [`BaObservation::pixel`] must therefore be undistorted.
///
/// Poses and landmarks are recentered on a scene reference point in `f64`
/// before the `f32` solve. Results use the original world frame.
/// Reprojection preserves the sign of depth and floors its magnitude at `1e-3`
/// times the median finite positive initial camera-space depth of scored observations.
/// The multiplier is capped at one and defaults to one without such observations.
/// The floor is at least `2^-63` so its squared reciprocal stays finite in `f32`.
///
/// Observations with `fixed_pose = true` hold the referenced pose constant.
pub fn bundle_adjust(
    poses: &[Pose3d],
    points: &[Vec3F64],
    observations: &[BaObservation],
    camera: &PinholeCamera,
    params: &BaParams,
) -> Result<BaResult, BaError> {
    let mut problem = Problem::new();

    // Track which poses / points are free (touched by at least one obs that
    // doesn't fix them) vs fully fixed.
    let mut pose_is_free = vec![false; poses.len()];
    let mut point_is_free = vec![false; points.len()];
    for obs in observations {
        if obs.pose_idx >= poses.len() || obs.point_idx >= points.len() {
            continue;
        }
        if !obs.fixed_pose {
            pose_is_free[obs.pose_idx] = true;
        }
        if !obs.fixed_point {
            point_is_free[obs.point_idx] = true;
        }
    }

    let frame = BaFrame::new(poses, points, observations);
    // A free pose can also be held fixed by individual observations.
    let pose_params: Vec<_> = poses
        .iter()
        .map(|p| frame.pose_to_se3(p).to_params())
        .collect();
    for (i, params) in pose_params.iter().enumerate() {
        if pose_is_free[i] {
            let var = Variable::new(format!("pose_{i}"), VariableType::SE3, vec![0.0; 7]);
            problem.add_variable(var, params.to_vec())?;
        }
    }

    // Add free point variables only.
    for (i, pt) in points.iter().enumerate() {
        if !point_is_free[i] {
            continue;
        }
        let var = Variable::euclidean(format!("pt_{i}"), 3);
        let init = frame.point_in(*pt).as_vec3af32().to_array().to_vec();
        problem.add_variable(var, init)?;
    }

    // Translate the BaParams robust kernel choice into a shared loss
    // instance once (cloned by Arc into every factor). Identity → None,
    // skipping the loss path entirely on the optim solver's L2 fast path.
    let robust_loss = build_robust_loss(params);

    // Fully fixed pairs never enter this solver's objective.
    let reprojections = observations
        .iter()
        .filter(|o| !(o.fixed_pose && o.fixed_point));
    let min_z = reprojection_floor(poses, points, reprojections.clone());
    for obs in reprojections {
        if obs.pose_idx >= poses.len() || obs.point_idx >= points.len() {
            continue;
        }

        let mut factor = ReprojFactor::new(obs.pixel, camera, min_z);
        factor.loss = robust_loss.clone();
        let names = if obs.fixed_pose {
            factor.fixed_pose = Some(pose_params[obs.pose_idx]);
            vec![format!("pt_{}", obs.point_idx)]
        } else if obs.fixed_point {
            let pt = frame.point_in(points[obs.point_idx]);
            factor.fixed_point = Some(pt.as_vec3af32().to_array());
            vec![format!("pose_{}", obs.pose_idx)]
        } else {
            vec![
                format!("pose_{}", obs.pose_idx),
                format!("pt_{}", obs.point_idx),
            ]
        };
        problem.add_factor(Box::new(factor), names)?;
    }

    // Run optimizer.
    let optimizer = LevenbergMarquardt {
        lambda_init: params.initial_lambda,
        lambda_max: 1e10,
        lambda_factor: 10.0,
        max_iterations: params.max_iterations,
        cost_tolerance: params.cost_tolerance,
        gradient_tolerance: params.gradient_tolerance,
        ..Default::default()
    };

    let result = optimizer.optimize(&mut problem)?;

    let converged = matches!(
        result.termination_reason,
        kornia_algebra::optim::TerminationReason::CostConverged
            | kornia_algebra::optim::TerminationReason::GradientConverged
    );

    // Extract results.
    let vars = problem.get_variables();

    let mut out_poses = Vec::with_capacity(poses.len());
    for i in 0..poses.len() {
        if pose_is_free[i] {
            let name = format!("pose_{i}");
            let values = &vars[&name].values;
            out_poses.push(frame.se3_params_to_pose(values));
        } else {
            out_poses.push(poses[i]);
        }
    }

    let mut out_points = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        if point_is_free[i] {
            let name = format!("pt_{i}");
            let values = &vars[&name].values;
            out_points.push(frame.point_out(Vec3F64::new(
                values[0] as f64,
                values[1] as f64,
                values[2] as f64,
            )));
        } else {
            out_points.push(points[i]);
        }
    }

    Ok(BaResult {
        // `bundle_adjust` does not implement the log-depth path; see `BaParams::depth_log_residual`.
        depth_scales: Vec::new(),
        // Nor does it free any intrinsic; see `BaParams::refine_focal`.
        camera: None,
        poses: out_poses,
        points: out_points,
        iterations: result.iterations,
        converged,
        final_cost: result.final_cost,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ba_schur::bundle_adjust_schur;
    use crate::ransac::test_rng::XorShift;
    use kornia_algebra::{Mat3AF32, Mat3F64, Vec3F64};
    use rand::RngExt;

    #[test]
    fn reprojection_floor_uses_finite_positive_camera_depths() {
        // The depth differences would disappear if the inputs were rounded to f32 first.
        let poses = [Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.0, 0.0, -1e9))];
        let points = [-1.0, 0.0, f64::NAN, f64::INFINITY, 0.25, 0.75, 1.0]
            .map(|z| Vec3F64::new(0.0, 0.0, 1e9 + z));
        let rows = [0, 1, 2, 3, usize::MAX, 4, 5, 6].map(|point_idx| BaObservation {
            point_idx,
            ..Default::default()
        });
        let floor = |rows: &[BaObservation]| reprojection_floor(&poses, &points, rows.iter());
        assert_eq!(floor(&rows[..5]), 1e-3);
        assert_eq!(floor(&rows[..7]), 5e-4);
        assert_eq!(floor(&rows[7..]), 1e-3);
        assert_eq!(clamp_signed_z(-1e-5, floor(&rows[..7])), -5e-4);
    }

    #[test]
    fn reprojection_floor_keeps_the_squared_reciprocal_finite() {
        // Without a lower bound, the first floor rounds to zero in f32 and the
        // second is representable but its squared reciprocal overflows.
        let obs = [BaObservation::default()];
        let floors = [1e-50, 1e-20].map(|z| {
            let points = [Vec3F64::new(0.0, 0.0, z)];
            reprojection_floor(&[Pose3d::IDENTITY], &points, obs.iter())
        });
        assert_eq!(floors, [2.0_f32.powi(-63); 2]);
        for floor in floors {
            let inv_z = 1.0 / floor;
            assert!((inv_z * inv_z).is_finite());
        }
    }

    #[test]
    fn reprojection_floor_preserves_exact_scene_at_two_scales() {
        let camera = PinholeCamera::IDENTITY;
        let poses = [0.0, -0.00012, 0.00008]
            .map(|x| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0)));
        let points: [_; 30] = std::array::from_fn(|i| {
            Vec3F64::new(
                (i % 6) as f64 * 0.00005 - 0.00013,
                (i / 6) as f64 * 0.00005 - 0.0001,
                0.0004 + (i % 7) as f64 * 0.00005,
            )
        });
        let mut observations = Vec::new();
        let mut exact = Vec::new();
        for (point_idx, point) in points.iter().enumerate() {
            for (pose_idx, pose) in poses.iter().enumerate() {
                let uv = camera
                    .project_to_pixel(&pose.transform_point(point), 0.0)
                    .unwrap();
                exact.push(uv);
                observations.push(BaObservation {
                    pose_idx,
                    point_idx,
                    pixel: [uv.x as f32, uv.y as f32],
                    fixed_pose: pose_idx < 2,
                    ..Default::default()
                });
            }
        }
        let params = BaParams {
            max_iterations: 100,
            robust: RobustKernelKind::Huber,
            robust_scale_sq: 0.01_f32.powi(2),
            ..Default::default()
        };

        // All 90 depths cross the old floor. Score without the solver's clamp at 500 px focal length.
        let [small, large] = [1.0, 16.0].map(|scale| {
            let poses = poses.map(|p| Pose3d::new(p.rotation, p.translation * scale));
            let points = points.map(|p| p * scale);
            let rms_px = |result: BaResult| {
                let mut sum = 0.0;
                for (o, uv) in observations.iter().zip(&exact) {
                    let pc = result.poses[o.pose_idx].transform_point(&result.points[o.point_idx]);
                    let Some(projected) = camera.project_to_pixel(&pc, 0.0) else {
                        return f64::INFINITY;
                    };
                    let error = projected - *uv;
                    sum += error.dot(error);
                }
                500.0 * (sum / observations.len() as f64).sqrt()
            };
            [
                rms_px(bundle_adjust(&poses, &points, &observations, &camera, &params).unwrap()),
                rms_px(
                    bundle_adjust_schur(&poses, &points, &observations, &camera, &params).unwrap(),
                ),
            ]
        });
        for (a, b) in small.into_iter().zip(large) {
            assert!(
                a < 0.01 && b < 0.01 && (a - b).abs() < 1e-4,
                "RMS px at 1× {small:?}, 16× {large:?}"
            );
        }
    }

    #[test]
    fn reprojection_floor_keeps_legacy_cost_at_median_depth_two() {
        let camera = PinholeCamera::IDENTITY;
        let poses = [Pose3d::IDENTITY];
        let points = [
            Vec3F64::new(0.0005, 0.0, 0.0005),
            Vec3F64::new(0.0, 0.0, 2.0),
            Vec3F64::new(0.0, 0.0, 3.0),
        ];
        let mut obs = [0, 1, 2].map(|point_idx| BaObservation {
            point_idx,
            fixed_pose: true,
            ..Default::default()
        });
        obs[0].pixel = [1.0, 0.0];

        // Only the shallow point contributes a residual of −0.5. Dense BA skips
        // fully fixed pairs, so score its initial state before allowing the point to move.
        let params = BaParams {
            max_iterations: 0,
            ..Default::default()
        };
        let dense = bundle_adjust(&poses, &points, &obs, &camera, &params).unwrap();
        obs[0].fixed_point = true;
        let schur =
            bundle_adjust_schur(&poses, &points, &obs, &camera, &BaParams::default()).unwrap();
        // Dense BA sums squared residuals, Schur sums half their squares.
        assert_eq!(dense.final_cost.to_bits(), 0.25_f32.to_bits());
        assert_eq!(schur.final_cost.to_bits(), 0.125_f32.to_bits());
    }

    #[test]
    fn frame_uses_the_per_axis_median_of_observed_finite_camera_centres() {
        let at = |x, y, z| Pose3d::new(Mat3F64::IDENTITY, -Vec3F64::new(x, y, z));
        // Finite rotation and translation can still overflow in -Rᵀt.
        let rotation = Mat3F64::from_cols_array(&[0.6, 0.8, 0., -0.8, 0.6, 0., 0., 0., 1.]);
        let poses = [
            at(10., -3., 2.),
            at(20., -1., 3.),
            at(30., -2., 1.),
            Pose3d::IDENTITY,
            at(f64::NAN, 0., 0.),
            Pose3d::new(Mat3F64::from_cols_array(&[f64::NAN; 9]), Vec3F64::ZERO),
            Pose3d::new(rotation, Vec3F64::new(f64::MAX, f64::MAX, 0.)),
        ];
        let points = [
            Vec3F64::new(11., 3., 2.),
            Vec3F64::new(f64::NAN, 0., 0.),
            Vec3F64::new(0., 0., f64::MAX),
        ];
        let origin = |pairs: &[(usize, usize)]| {
            let observations: Vec<_> = pairs
                .iter()
                .map(|&(pose_idx, point_idx)| BaObservation {
                    pose_idx,
                    point_idx,
                    // Fixed pairs still constrain shared intrinsics.
                    fixed_pose: true,
                    fixed_point: true,
                    ..Default::default()
                })
                .collect();
            BaFrame::new(&poses, &points, &observations).origin
        };
        // Each camera counts once, even when it observes multiple points.
        let valid = [(0, 0), (1, 0), (1, 2), (2, 0)];
        assert_eq!(origin(&valid), Vec3F64::new(20., -2., 2.));
        assert_eq!(origin(&[(0, 2)]), poses[0].camera_centre());

        let invalid = [
            (4, 0),
            (5, 0),
            (6, 0),
            (poses.len(), 0),
            (0, 1),
            (1, points.len()),
        ];
        assert_eq!(origin(&invalid), Vec3F64::ZERO);
        assert_eq!(origin(&[]), Vec3F64::ZERO);
    }

    fn test_camera() -> PinholeCamera {
        PinholeCamera {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    #[test]
    fn test_reproj_factor_zero_residual() {
        let cam = test_camera();
        let factor = ReprojFactor::new([320.0, 240.0], &cam, 1e-3);
        let pose = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f32];
        let point = [0.0, 0.0, 5.0f32];
        let result = factor.linearize(&[&pose, &point], false).unwrap();
        assert!(result.residual[0].abs() < 1e-4);
        assert!(result.residual[1].abs() < 1e-4);
    }

    #[test]
    fn test_reproj_factor_jacobian_finite() {
        let cam = test_camera();
        let factor = ReprojFactor::new([350.0, 260.0], &cam, 1e-3);
        let pose = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f32];
        let point = [0.5, 0.3, 4.0f32];
        let result = factor.linearize(&[&pose, &point], true).unwrap();
        let jac = result.jacobian.unwrap();
        assert_eq!(jac.len(), 2 * 9);
        assert!(jac.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_fixed_pose_factor() {
        let cam = test_camera();
        let pose = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f32];
        let mut factor = ReprojFactor::new([320.0, 240.0], &cam, 1e-3);
        factor.fixed_pose = Some(pose);
        let point = [0.0, 0.0, 5.0f32];
        let result = factor.linearize(&[&point], true).unwrap();
        assert!(result.residual[0].abs() < 1e-4);
        assert!(result.residual[1].abs() < 1e-4);
        let jac = result.jacobian.unwrap();
        assert_eq!(jac.len(), 6);
        assert!(jac.iter().all(|x| x.is_finite()));
    }

    // TODO: rewrite numerical Jacobian in f64 (f64 SE3 exp + f64 projection) so we
    // can use eps~1e-8 and tighten the tolerance from 5% to ~1e-4. Currently limited
    // by f32 catastrophic cancellation.

    /// Compute numerical Jacobian via central differences.
    ///
    /// Uses eps=1e-3 which is near-optimal for f32 (balances truncation and rounding).
    fn numerical_jacobian(
        factor: &ReprojFactor,
        pose_params: &[f32],
        point_params: &[f32],
    ) -> Vec<f32> {
        let eps: f32 = 1e-3;
        let mut numerical = vec![0.0f32; 18];

        let se3 = SE3F32::from_params(pose_params);

        // Pose tangent (6 DOF)
        for i in 0..6 {
            let mut dp = [0.0f32; 6];
            let mut dm = [0.0f32; 6];
            dp[i] = eps;
            dm[i] = -eps;
            let pp = se3.retract(&dp).to_params();
            let pm = se3.retract(&dm).to_params();
            let (up, vp, _) = factor.project(&pp, point_params).unwrap();
            let (um, vm, _) = factor.project(&pm, point_params).unwrap();
            let inv = 1.0 / (2.0 * eps);
            numerical[i] = (up - um) * inv;
            numerical[9 + i] = (vp - vm) * inv;
        }

        // Point (3 DOF)
        for i in 0..3 {
            let mut pp = [point_params[0], point_params[1], point_params[2]];
            let mut pm = pp;
            pp[i] += eps;
            pm[i] -= eps;
            let (up, vp, _) = factor.project(pose_params, &pp).unwrap();
            let (um, vm, _) = factor.project(pose_params, &pm).unwrap();
            let inv = 1.0 / (2.0 * eps);
            numerical[6 + i] = (up - um) * inv;
            numerical[9 + 6 + i] = (vp - vm) * inv;
        }

        numerical
    }

    #[test]
    fn test_analytical_vs_numerical_jacobian() {
        let cam = test_camera();
        let factor = ReprojFactor::new([350.0, 260.0], &cam, 1e-3);
        let pose = [1.0, 0.0, 0.0, 0.0, 0.1, -0.05, 0.2f32];
        let point = [0.5, 0.3, 4.0f32];

        let analytical = factor.analytical_jacobian_full(&pose, &point).unwrap();
        let numerical = numerical_jacobian(&factor, &pose, &point);

        for (j, (&a, &n)) in analytical.iter().zip(numerical.iter()).enumerate() {
            let diff = (a - n).abs();
            let scale = n.abs().max(1.0);
            assert!(
                diff / scale < 5e-2,
                "Jacobian mismatch at index {j}: analytical={a}, numerical={n}, rel_err={}",
                diff / scale
            );
        }
    }

    #[test]
    fn test_analytical_vs_numerical_jacobian_rotated() {
        let cam = test_camera();

        // Build a rotated pose (~28.6° around Y axis).
        let angle = 0.5f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let r = Mat3AF32::from_cols(
            Vec3AF32::new(cos_a, 0.0, -sin_a),
            Vec3AF32::new(0.0, 1.0, 0.0),
            Vec3AF32::new(sin_a, 0.0, cos_a),
        );
        let so3 = SO3F32::from_matrix(&r);
        let se3 = SE3F32::new(so3, Vec3AF32::new(0.2, -0.1, 0.3));
        let pose = se3.to_params();
        let point = [1.0, -0.5, 6.0f32];

        let factor = ReprojFactor::new([300.0, 250.0], &cam, 1e-3);
        let analytical = factor.analytical_jacobian_full(&pose, &point).unwrap();
        let numerical = numerical_jacobian(&factor, &pose, &point);

        for (j, (&a, &n)) in analytical.iter().zip(numerical.iter()).enumerate() {
            let diff = (a - n).abs();
            let scale = n.abs().max(1.0);
            assert!(
                diff / scale < 5e-2,
                "Jacobian mismatch at index {j}: analytical={a}, numerical={n}, rel_err={}",
                diff / scale
            );
        }
    }

    #[test]
    fn test_bundle_adjust_converges() {
        let cam = test_camera();

        let pose0 = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO);
        let pose1 = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.5, 0.0, 0.0));

        let true_points = [
            Vec3F64::new(-1.0, -1.0, 5.0),
            Vec3F64::new(1.0, -1.0, 5.0),
            Vec3F64::new(1.0, 1.0, 5.0),
            Vec3F64::new(-1.0, 1.0, 5.0),
        ];

        let project = |pose: &Pose3d, pw: &Vec3F64| -> [f32; 2] {
            let pc = pose.transform_point(pw);
            let u = cam.fx * pc.x / pc.z + cam.cx;
            let v = cam.fy * pc.y / pc.z + cam.cy;
            [u as f32, v as f32]
        };

        let mut observations = Vec::new();
        for (pi, pt) in true_points.iter().enumerate() {
            observations.push(BaObservation {
                pose_idx: 0,
                point_idx: pi,
                pixel: project(&pose0, pt),
                fixed_pose: true,
                fixed_point: false,
                ..BaObservation::default()
            });
            observations.push(BaObservation {
                pose_idx: 1,
                point_idx: pi,
                pixel: project(&pose1, pt),
                fixed_pose: false,
                fixed_point: false,
                ..BaObservation::default()
            });
        }

        let perturbed: Vec<Vec3F64> = true_points
            .iter()
            .map(|p| *p + Vec3F64::new(0.05, -0.03, 0.02))
            .collect();

        let result = bundle_adjust(
            &[pose0, pose1],
            &perturbed,
            &observations,
            &cam,
            &BaParams {
                max_iterations: 20,
                ..BaParams::default()
            },
        )
        .unwrap();

        for (i, refined) in result.points.iter().enumerate() {
            let err = (*refined - true_points[i]).length();
            assert!(err < 0.1, "point {i} error {err} too large");
        }
    }

    /// With a single outlier observation injected, plain L2 BA pulls the
    /// 3D points off-target while a Cauchy robust kernel downweights the
    /// outlier and converges close to the truth. Exercises the
    /// `BaParams::robust` plumbing through `Factor::get_loss`.
    #[test]
    fn test_bundle_adjust_robust_kernel_resists_outlier() {
        use crate::ransac::RobustKernelKind;

        let cam = test_camera();
        let pose0 = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::ZERO);
        let pose1 = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.5, 0.0, 0.0));

        let true_points = [
            Vec3F64::new(-1.0, -1.0, 5.0),
            Vec3F64::new(1.0, -1.0, 5.0),
            Vec3F64::new(1.0, 1.0, 5.0),
            Vec3F64::new(-1.0, 1.0, 5.0),
        ];
        let project = |pose: &Pose3d, pw: &Vec3F64| -> [f32; 2] {
            let pc = pose.transform_point(pw);
            let u = cam.fx * pc.x / pc.z + cam.cx;
            let v = cam.fy * pc.y / pc.z + cam.cy;
            [u as f32, v as f32]
        };
        let mut observations = Vec::new();
        for (pi, pt) in true_points.iter().enumerate() {
            observations.push(BaObservation {
                pose_idx: 0,
                point_idx: pi,
                pixel: project(&pose0, pt),
                fixed_pose: true,
                fixed_point: false,
                ..BaObservation::default()
            });
            observations.push(BaObservation {
                pose_idx: 1,
                point_idx: pi,
                pixel: project(&pose1, pt),
                fixed_pose: false,
                fixed_point: false,
                ..BaObservation::default()
            });
        }
        // Inject one outlier on point 0, view 1 — 30 px off (≫ the 2 px
        // Cauchy scale, but small enough that the L2 LM doesn't punch
        // the perturbed point behind the camera mid-iteration).
        observations[1].pixel[0] += 30.0;
        observations[1].pixel[1] -= 30.0;

        let perturbed: Vec<Vec3F64> = true_points
            .iter()
            .map(|p| *p + Vec3F64::new(0.05, -0.03, 0.02))
            .collect();

        // L2 (Identity kernel) — should pull the outlier-related point off.
        let l2 = bundle_adjust(
            &[pose0, pose1],
            &perturbed,
            &observations,
            &cam,
            &BaParams {
                max_iterations: 20,
                ..BaParams::default()
            },
        )
        .unwrap();

        // Huber with delta=5 px — bounded-influence kernel that keeps
        // inliers at full weight (squared residual ≤ 25 → w=1) while
        // downweighting the 30 px outlier (squared norm ≈ 1800,
        // w = 5/√1800 ≈ 0.12). Cauchy at this scale is *too* aggressive
        // and discards legitimate inliers during early LM iters; that's
        // a known limitation of redescending kernels at perturbed inits.
        let robust = bundle_adjust(
            &[pose0, pose1],
            &perturbed,
            &observations,
            &cam,
            &BaParams {
                max_iterations: 20,
                robust: RobustKernelKind::Huber,
                robust_scale_sq: 25.0,
                ..BaParams::default()
            },
        )
        .unwrap();

        // The point hit by the outlier (index 0) is what we measure.
        let l2_err = (l2.points[0] - true_points[0]).length();
        let robust_err = (robust.points[0] - true_points[0]).length();
        // Robust must do better than L2 on the contaminated point.
        assert!(
            robust_err < l2_err,
            "robust BA didn't beat L2 on outlier-contaminated point: \
             l2_err={l2_err:.3} robust_err={robust_err:.3}"
        );
    }

    #[test]
    fn tukey_falls_back_to_cauchy() -> Result<(), BaError> {
        let poses = [
            Pose3d::IDENTITY,
            Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.5, 0.0, 0.0)),
        ];
        let points = [Vec3F64::new(0.0, 0.0, 5.0)];
        // The second view is 30 px off vertically, well beyond the 2 px loss scale.
        let observations = [
            BaObservation {
                fixed_pose: true,
                pixel: [320.0, 240.0],
                ..BaObservation::default()
            },
            BaObservation {
                pose_idx: 1,
                fixed_pose: true,
                pixel: [400.0, 270.0],
                ..BaObservation::default()
            },
        ];
        let solve = |robust| {
            let params = BaParams {
                robust,
                robust_scale_sq: 4.0,
                ..BaParams::default()
            };
            bundle_adjust(&poses, &points, &observations, &test_camera(), &params)
        };
        let cauchy = solve(RobustKernelKind::Cauchy)?;
        let tukey = solve(RobustKernelKind::Tukey)?;
        let l2 = solve(RobustKernelKind::Identity)?;
        assert!(cauchy.points[0].y.abs() < l2.points[0].y.abs());
        assert_eq!(tukey.points, cauchy.points);
        assert_eq!(tukey.final_cost, cauchy.final_cost);
        Ok(())
    }

    /// Pose-only BA with 1 px noise and default parameters: rounding of the cost at the optimum
    /// must not be mistaken for uphill steps, which would run the solve to `max_iterations`.
    #[test]
    fn pose_only_bundle_adjust_converges_on_noisy_observations() {
        let camera = test_camera();
        for n in [50, 1000, 5000] {
            let mut unconverged = Vec::new();
            for seed in 0..50 {
                let mut rng = XorShift(seed * 7919 + n);
                let mut uniform = || rng.random::<f64>();
                let gaussian = |uniform: &mut dyn FnMut() -> f64| {
                    (-2.0 * (1.0 - uniform()).ln()).sqrt()
                        * (std::f64::consts::TAU * uniform()).cos()
                };
                let (mut points, mut observations) = (Vec::new(), Vec::new());
                for point_idx in 0..n as usize {
                    let z = 3.0 + 7.0 * uniform();
                    let (x, y) = ((uniform() - 0.5) * 0.8, (uniform() - 0.5) * 0.6);
                    points.push(Vec3F64::new(x, y, 1.0) * z);
                    observations.push(BaObservation {
                        point_idx,
                        pixel: [
                            (camera.fx * x + camera.cx + gaussian(&mut uniform)) as f32,
                            (camera.fy * y + camera.cy + gaussian(&mut uniform)) as f32,
                        ],
                        fixed_point: true,
                        ..BaObservation::default()
                    });
                }
                // The true pose is the identity.
                let (s, c) = (0.02 * gaussian(&mut uniform)).sin_cos();
                let start = Pose3d::new(
                    Mat3F64::from_cols(
                        Vec3F64::new(c, s, 0.0),
                        Vec3F64::new(-s, c, 0.0),
                        Vec3F64::new(0.0, 0.0, 1.0),
                    ),
                    Vec3F64::new(
                        0.05 * gaussian(&mut uniform),
                        0.05 * gaussian(&mut uniform),
                        0.05 * gaussian(&mut uniform),
                    ),
                );
                let params = BaParams::default();
                let result =
                    bundle_adjust(&[start], &points, &observations, &camera, &params).unwrap();
                if !result.converged {
                    unconverged.push(seed);
                }
            }
            assert!(
                unconverged.is_empty(),
                "{n} points: seeds {unconverged:?} did not converge"
            );
        }
    }
}
