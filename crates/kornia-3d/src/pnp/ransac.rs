//! RANSAC-based robust wrapper for PnP solvers.

use super::ap3p::solve_ap3p_multi_into;
use super::epnp::solve_epnp;
use super::ops::{
    intrinsics_as_vectors, project_sq_error, undistorted_normalized_from_pixel, vec2_is_finite,
    vec3_is_finite,
};
use super::p3p::solve_p3p_multi_into;
use super::refine::refine_pose_lm;
use super::refine_analytic::{refine_pose_lm_analytic, refine_pose_lm_analytic_supports};
use super::reprojection::{
    f32_bound_at_most, has_simd_kernel, is_pinhole_inlier, score_pinhole, PinholePoints,
};
use super::sqpnp::solve_sqpnp;
use super::{EPnPParams, LMRefineParams, PnPError, PnPMethod, PnPResult, SQPnPParams};
use crate::ransac::engine::lo::{
    early_lo_start, LocalFit, Loss, PolishStep, ResidualScale, RobustLm, RobustPolish, RobustRefine,
};
use crate::ransac::engine::plan::{RunWith, SamplerPlan};
use crate::ransac::engine::{
    self, AdaptiveCap, Components, Incumbent, InlierCount, LoOnNewBest, MinimalSampler, Problem,
    Schedule, Score, Scorer, StageContext, Termination, TerminationReason, Ties, Workspace,
};
use crate::ransac::{
    is_valid_confidence, sample_distinct_indices, Guidance, GuidanceError, Sampling,
};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32, SO3F32};
use kornia_imgproc::calibration::{
    distortion::{distort_point_polynomial, PolynomialDistortion},
    CameraIntrinsic,
};
use rand::Rng;
use std::cell::RefCell;
use thiserror::Error;

/// Exact minimal sample size for the three-point solvers (AP3P, P3P).
const THREE_POINT_SAMPLE_SIZE: usize = 3;
/// Maximum number of cheirality-passing roots of a three-point solver.
const MAX_THREE_POINT_SOLUTIONS: usize = 4;

/// Whether `base` draws three-point samples (AP3P or P3P).
fn is_three_point(base: &PnPMethod) -> bool {
    matches!(
        base,
        PnPMethod::AP3P(_) | PnPMethod::AP3PDefault | PnPMethod::P3P
    )
}

/// Minimal samples and periodic refits share the linear EPnP solve.
/// A refit applies any requested LM separately on the raw inliers.
fn linear_epnp_params(base: &PnPMethod) -> EPnPParams {
    match base {
        PnPMethod::EPnP(params) => EPnPParams {
            tol: params.tol.clone(),
            refine_lm: None,
        },
        _ => EPnPParams::default(),
    }
}

/// Minimal SQPnP solves skip inner LM, like EPnP's: refits and the final polish
/// run LM on the consensus set.
fn minimal_sqpnp_params(base: &PnPMethod) -> SQPnPParams {
    match base {
        PnPMethod::SQPnP(params) => SQPnPParams {
            refine_lm: None,
            ..params.clone()
        },
        _ => SQPnPParams::default(),
    }
}

/// Minimal sample size for EPnP. Against 5-point samples under the same
/// defaults it recovers as many or more synthetic poses (15%–90% inliers and
/// planar scenes) in as many or fewer draws, since an all-inlier sample is
/// likelier, and on real data stays within 0.006 recall for 13–33% less time.
const EPNP_MIN_SAMPLE_SIZE: usize = 4;
/// Sample size for SQPnP. It solves from 3 points (`sqpnp::MIN_CORRESPONDENCES`),
/// but 3 points can have up to four poses and SQPnP returns one, so it samples 4.
const SQPNP_SAMPLE_SIZE: usize = 4;
/// Multiple of the inlier threshold allowed for each pinhole EPnP sample
/// point before scoring. Screening for #1463 favored 4× over 2× at low budgets.
const EPNP_SAMPLE_REPROJECTION_FACTOR: f64 = 4.0;
/// Fewest inliers required for non-minimal EPnP refit and 6-DOF LM polish.
const REFIT_MIN_INLIERS: usize = 4;

/// Maximum Levenberg–Marquardt iterations for the final incumbent polish.
const POLISH_MAX_ITERATIONS: usize = 20;
/// The final polish refines on the correspondences within this many
/// thresholds of the winner (#1463: 1.5–2 beat the inliers alone on EPOS).
const POLISH_RADIUS: f64 = 1.5;
/// Cost-change convergence tolerance for the final incumbent polish.
const POLISH_COST_TOLERANCE: f32 = 1e-6;
/// The pinhole polish keeps a last step below the cost tolerance only if it
/// does not raise the cost (see [`refine_pose_lm_analytic`]).
const POLISH_MONOTONE: bool = true;

const DEFAULT_MAX_ITERATIONS: usize = 1000;
const DEFAULT_THRESHOLD_PX: f64 = 4.0;
const DEFAULT_THRESHOLD_NORMALIZED: f64 = 0.01;
const DEFAULT_CONFIDENCE: f64 = 0.9999;

/// Error type for the RANSAC-based PnP solver.
///
/// This encapsulates both underlying base-solver errors (`PnPError`) as well as
/// RANSAC-specific failure modes.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PnPRansacError {
    /// Error returned by the underlying PnP solver used inside RANSAC.
    #[error(transparent)]
    Base(#[from] PnPError),

    /// RANSAC failed to find a valid model with enough inliers.
    #[error("RANSAC found insufficient inliers: required {required}, got {actual}")]
    InsufficientInliers {
        /// Minimum number of inliers required to accept a model.
        required: usize,
        /// Actual number of inliers found.
        actual: usize,
    },

    /// The requested confidence is outside the open unit interval.
    #[error(
        "RANSAC confidence must be finite and strictly between zero and one, got {confidence}"
    )]
    InvalidConfidence {
        /// The requested confidence.
        confidence: f64,
    },

    /// The requested reprojection threshold is negative or non-finite.
    #[error("RANSAC threshold must be finite and non-negative, got {threshold}")]
    InvalidThreshold {
        /// The requested threshold.
        threshold: f64,
    },
    /// The guided-sampling options are invalid (see
    /// [`crate::ransac::sampling`]).
    #[error(transparent)]
    Guidance(#[from] GuidanceError),
}

/// Parameters for RANSAC over PnP.
///
/// Shared defaults for both Rust and Python: 1000 iterations, 4.0 px inclusive
/// threshold (or 0.01 in normalized coordinates via [`Self::DEFAULT_NORMALIZED`]),
/// 0.9999 confidence, deterministic seed `Some(0)` (pass `None` for randomness),
/// refinement on, no periodic LO (`lo_every = 0`).
#[derive(Debug, Clone, Copy)]
pub struct RansacParams {
    /// Maximum number of RANSAC minimal-sample draws.
    pub max_iterations: usize,
    /// Inclusive inlier reprojection-error threshold (`error <= threshold`,
    /// unsquared) in the entry point's coordinate units: pixels for
    /// [`solve_pnp_ransac`], normalized image coordinates for
    /// [`solve_pnp_ransac_normalized`].
    pub threshold: f64,
    /// Desired probability that at least one sample set is outlier-free.
    ///
    /// Must be finite and strictly between zero and one; returns
    /// [`PnPRansacError::InvalidConfidence`] otherwise.
    pub confidence: f64,
    /// Optional fixed seed for reproducible sampling (`Some(0)` by default;
    /// `None` draws a random seed).
    pub random_seed: Option<u64>,
    /// Whether to run LO-RANSAC (a Huber Levenberg–Marquardt refinement of
    /// every new best minimal pose from draw `min(25, max_iterations)` on),
    /// then polish the winner once with Huber Levenberg–Marquardt on the
    /// correspondences within 1.5 thresholds of it. Set to `false` (together
    /// with the default `lo_every: 0`) to return the raw minimal-sample pose
    /// (e.g. when the caller owns downstream refinement). Does not disable
    /// periodic LO when `lo_every > 0`.
    pub refit: bool,
    /// With [`Self::refit`], adapt pinhole AP3P and P3P refinement to the
    /// requested draw cap (default false). Through 250 draws, skip local optimization
    /// on new best poses and take two single Huber LM steps on the winner,
    /// reselecting nearby matches between steps. Each step uses at most 128
    /// matches through 25 draws, 256 through 100, and 512 through 250.
    /// Larger caps, EPnP, SQPnP and distorted cameras keep full refinement.
    /// Adaptive stopping never changes this choice. Latency can jump at a
    /// cutoff. Explicit periodic LO ([`Self::lo_every`]) stays independent.
    pub auto_refit: bool,
    /// Run a local-optimisation non-minimal refit every `lo_every` *accepted*
    /// minimal-sample hypotheses (`0` disables periodic LO).
    pub lo_every: u32,
}

impl RansacParams {
    /// Inclusive draw limits and point caps from the #1463 AP3P sweeps.
    /// At 100 draws on PoseBench, raising 128 to 256 and 512 points gained
    /// 0.006 and 0.009 position AUC for about 10 and 26 µs on Apple Silicon.
    /// EPOS gains were smaller. These are latency tradeoffs, not optima.
    const SHORT_FIT_BUDGETS: [(usize, usize); 3] = [(25, 128), (100, 256), (250, 512)];

    /// The point cap of the short `auto_refit` schedule, for pinhole
    /// three-point solvers with `refit` and `auto_refit` at a draw cap within
    /// [`Self::SHORT_FIT_BUDGETS`]; `None` keeps full refinement.
    fn short_fit_cap(&self, pinhole_three_point: bool) -> Option<usize> {
        if !(self.refit && self.auto_refit && pinhole_three_point) {
            return None;
        }
        Self::SHORT_FIT_BUDGETS
            .into_iter()
            .find_map(|(limit, cap)| (self.max_iterations <= limit).then_some(cap))
    }

    /// Canonical pixel-space defaults shared by Rust and Python.
    pub const DEFAULT: Self = Self {
        max_iterations: DEFAULT_MAX_ITERATIONS,
        threshold: DEFAULT_THRESHOLD_PX,
        confidence: DEFAULT_CONFIDENCE,
        random_seed: Some(0),
        refit: true,
        auto_refit: false,
        lo_every: 0,
    };

    /// Canonical normalized-coordinate defaults for [`solve_pnp_ransac_normalized`]:
    /// threshold `0.01` in normalized image units (matching SfM's normalized
    /// reprojection bound, ≈ 8 px at f = 800 px).
    pub const DEFAULT_NORMALIZED: Self = Self {
        threshold: DEFAULT_THRESHOLD_NORMALIZED,
        ..Self::DEFAULT
    };
}

impl Default for RansacParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What happened to the final refinement stage, so the caller can tell which
/// solver produced [`PnPRansacResult::pose`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Refinement {
    /// `RansacParams::refit` was `false`; final refinement did not run (when
    /// `lo_every == 0`, the pose is the best minimal-sample estimate).
    Skipped,
    /// `RansacParams::refit` was `true`, but fewer than 4 correspondences lay
    /// within the polish radius (e.g. 3-point AP3P), so the polish could not run.
    InsufficientInliers,
    /// Not produced by [`solve_pnp_ransac`] since the final non-minimal refit
    /// was replaced by the Levenberg–Marquardt polish ([`Self::Polished`]);
    /// kept so that matching code still compiles.
    #[deprecated(note = "no longer produced; the final refinement reports `Polished`")]
    Applied(PnPMethod),
    /// The Levenberg–Marquardt polish of the winner was returned.
    Polished,
    /// The polish kept fewer than `max(min support, 4)` inliers, so the
    /// RANSAC pose was returned.
    RejectedWorse,
    /// The polish failed (non-finite or degenerate input), so the RANSAC pose
    /// was returned.
    Failed,
}

/// RANSAC result for PnP.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PnPRansacResult {
    /// Best pose found by RANSAC (world to camera), with `reproj_rmse`
    /// computed over [`Self::inliers`].
    pub pose: PnPResult,
    /// Indices of the inlier correspondences of [`Self::pose`], in increasing
    /// order, at the run's inclusive threshold.
    pub inliers: Vec<usize>,
    /// Per-correspondence boolean inlier mask of [`Self::pose`], aligned to
    /// the input slices (`inlier_mask[i]` iff `i` is in [`Self::inliers`]).
    pub inlier_mask: Vec<bool>,
    /// Which refinement stage produced [`Self::pose`] — see [`Refinement`].
    pub refinement: Refinement,
    /// Number of minimal-sample draws actually executed before stopping.
    pub num_iterations: usize,
    /// Why the sampling loop stopped.
    pub termination_reason: TerminationReason,
}

/// Solve PnP robustly using RANSAC in pixel coordinates.
///
/// # Behaviour
///
/// - **Minimal sample size:** 3 for AP3P and P3P (scoring every algebraic
///   root that passes cheirality), 4 for EPnP and SQPnP. SQPnP is the
///   slowest kernel per run (`crates/kornia-3d/benchmarks.md`).
/// - **Model rejection:** With pinhole EPnP and a positive threshold, each
///   sample point must reproject within four times `params.threshold` before
///   consensus scoring. This bound was benchmarked for pinhole cameras and
///   is only applied when no distortion model is supplied.
/// - **Camera model consistency:** When `distortion` is `Some`, image points
///   are undistorted once up front for minimal hypothesis generation (so
///   AP3P, P3P, EPnP and SQPnP generate undistorted hypotheses), while scoring,
///   refinement, and `reproj_rmse` evaluate exact distorted reprojection error
///   against the observed `image` pixels. When `distortion` is `None`, scoring
///   runs the pinhole projection directly with zero overhead.
/// - **Scoring:** Inclusive Euclidean reprojection error `error <= params.threshold`
///   in pixels (`sq_error <= threshold²`); points behind the camera (`z <= 0`)
///   are always outliers. Objective is inlier count (higher is better).
/// - **Stopping:** Exact adaptive without-replacement bound in `f64` at
///   `params.confidence`, stopping immediately at full support or once
///   `params.max_iterations` draws are reached.
/// - [`RansacParams::auto_refit`] can shorten the following local optimization
///   and final refinement stages for pinhole AP3P and P3P at small draw caps.
/// - **Local optimization (default LO-RANSAC, with `params.refit`):** every minimal
///   pose that beats all earlier minimal poses is refined, from draw
///   `min(25, max_iterations)` on (the best pose found earlier at that draw,
///   or when sampling stops), by Levenberg–Marquardt with a Huber loss at the
///   threshold over at most 128 correspondences within 1.5 thresholds of it
///   (ten iterations); the refined pose replaces the incumbent only if it has
///   more inliers. Independently, when `params.lo_every > 0`, the incumbent's
///   inliers are refit every `lo_every` accepted minimal hypotheses (strict
///   improvement only).
/// - **Default final refinement (`params.refit`):** the winner is polished once by
///   Levenberg–Marquardt with a Huber loss at the threshold over the
///   correspondences within 1.5 thresholds of it (at most 20 iterations):
///   [`refine_pose_lm_analytic`] without distortion (closed-form Jacobian, no
///   allocation), [`refine_pose_lm`] with it. The polished pose is rescored on
///   all observations and returned whether or not it has more inliers,
///   unless it keeps fewer than `max(min support, 4)` (#1463: on the EPOS
///   T-LESS and YCB-V records this single polish is more accurate at equal
///   time than the previous EPnP refit followed by an LM polish installed only
///   when support held). The returned [`PnPRansacResult::inliers`],
///   [`PnPRansacResult::inlier_mask`], and `pose.reproj_rmse` always describe
///   the returned pose. With fewer than 4 correspondences within the radius
///   (e.g. 3-point AP3P), refinement is skipped cleanly
///   ([`Refinement::InsufficientInliers`]).
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `image` - Pixel observations of `world`, one per point.
/// * `k` - Pinhole intrinsics matrix.
/// * `distortion` - Optional polynomial lens distortion model.
/// * `base` - Kernel for minimal samples (`PnPMethod::EPnP*`, `PnPMethod::AP3P*`,
///   `PnPMethod::P3P` or `PnPMethod::SQPnP*`).
/// * `params` - RANSAC parameters (`params.threshold` in pixels).
///
/// # Returns
///
/// [`PnPRansacResult`] containing the estimated pose, its exact inlier indices
/// and mask, refinement status, draw count, and termination reason.
///
/// # Errors
///
/// Returns [`PnPRansacError::InvalidConfidence`] for confidence outside `(0, 1)`,
/// [`PnPRansacError::InvalidThreshold`] for negative or non-finite threshold,
/// [`PnPRansacError::Base`] for length mismatch, non-finite camera intrinsics
/// `k`, fewer than the minimal sample count (3 for AP3P and P3P, 4 for EPnP
/// and SQPnP) of total or finite/undistortable correspondences, or
/// [`PnPRansacError::InsufficientInliers`] if no pose meets the minimum support.
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::{solve_pnp_ransac, PnPMethod, RansacParams};
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
/// let world = [Vec3AF32::ZERO; 3];
/// let image = [Vec2F32::ZERO; 3];
/// assert!(solve_pnp_ransac(
///     &world,
///     &image,
///     &Mat3AF32::IDENTITY,
///     None,
///     PnPMethod::EPnPDefault,
///     &RansacParams::DEFAULT,
/// ).is_err());
/// ```
pub fn solve_pnp_ransac(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    base: PnPMethod,
    params: &RansacParams,
) -> Result<PnPRansacResult, PnPRansacError> {
    let mut rng = engine::run_rng(params.random_seed);
    solve_pnp_ransac_guided_with_rng(
        world,
        image,
        k,
        distortion,
        base,
        params,
        &Guidance::default(),
        &mut rng,
    )
}

/// [`solve_pnp_ransac`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state, for example a replay RNG seeded
/// once per run. With `rng = StdRng::seed_from_u64(s)` the result is identical
/// to [`solve_pnp_ransac`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `image` - Corresponding 2D points in pixel coordinates.
/// * `k` - Camera intrinsics.
/// * `distortion` - Optional polynomial lens distortion.
/// * `base` - Kernel for minimal samples (`PnPMethod::EPnP*`, `PnPMethod::AP3P*`,
///   `PnPMethod::P3P` or `PnPMethod::SQPnP*`).
/// * `params` - RANSAC parameters (`params.threshold` in pixels).
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`solve_pnp_ransac`].
///
/// # Errors
///
/// The same as [`solve_pnp_ransac`].
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::{solve_pnp_ransac_with_rng, PnPMethod, RansacParams};
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
/// use rand::{rngs::StdRng, SeedableRng};
/// let world = [Vec3AF32::ZERO; 3];
/// let image = [Vec2F32::ZERO; 3];
/// let mut rng = StdRng::seed_from_u64(0);
/// assert!(solve_pnp_ransac_with_rng(
///     &world,
///     &image,
///     &Mat3AF32::IDENTITY,
///     None,
///     PnPMethod::EPnPDefault,
///     &RansacParams::DEFAULT,
///     &mut rng,
/// ).is_err());
/// ```
pub fn solve_pnp_ransac_with_rng<R: Rng>(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    base: PnPMethod,
    params: &RansacParams,
    rng: &mut R,
) -> Result<PnPRansacResult, PnPRansacError> {
    solve_pnp_ransac_guided_with_rng(
        world,
        image,
        k,
        distortion,
        base,
        params,
        &Guidance::default(),
        rng,
    )
}

/// [`solve_pnp_ransac`] drawing its minimal samples as `guidance` selects.
///
/// For the same seed, [`Guidance::default`] gives the same result as
/// [`solve_pnp_ransac`]'s. A ranking sampler draws only from the
/// correspondences the run can sample (finite and, with distortion, validly
/// undistorted). See [`crate::ransac::sampling`] for the
/// samplers and what stopping at `params.confidence` means under each.
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `image` - Observed pixel coordinates (distorted if `distortion` is given).
/// * `k` - Camera intrinsics matrix.
/// * `distortion` - Optional polynomial lens distortion.
/// * `base` - Minimal solver (EPnP, AP3P, P3P or SQPnP).
/// * `params` - RANSAC parameters (`params.threshold` in pixels).
/// * `guidance` - Sampling strategy and optional scores. With no scores,
///   PROSAC assumes the matches are ordered best first.
///
/// # Returns
///
/// The same as [`solve_pnp_ransac`].
///
/// # Errors
///
/// The errors of [`solve_pnp_ransac`], and [`PnPRansacError::Guidance`] for
/// invalid guidance.
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::{solve_pnp_ransac_guided, PnPMethod, RansacParams};
/// use kornia_3d::ransac::{Guidance, Sampling, Scores};
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
/// let world = [
///     [-1., -1., 4.], [1., -1., 5.], [0., 1., 6.],
///     [1., 1., 4.], [-1., 0., 7.], [0., -1., 6.],
/// ].map(Vec3AF32::from_array);
/// let k = Mat3AF32::from_cols_array(&[800., 0., 0., 0., 800., 0., 320., 240., 1.]);
/// let image = world.map(|p| Vec2F32::new(320. + 800. * p.x / p.z, 240. + 800. * p.y / p.z));
/// let guidance = Guidance {
///     sampling: Sampling::Prosac(Default::default()),
///     scores: Some(Scores::HigherIsBetter(&[0.8, 0.9, 0.7, 0.6, 0.4, 0.5])),
/// };
/// let fit = solve_pnp_ransac_guided(
///     &world, &image, &k, None, PnPMethod::P3P, &RansacParams::DEFAULT, &guidance,
/// )?;
/// assert_eq!(fit.inliers.len(), world.len());
/// # Ok::<(), kornia_3d::pnp::PnPRansacError>(())
/// ```
pub fn solve_pnp_ransac_guided(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    base: PnPMethod,
    params: &RansacParams,
    guidance: &Guidance<'_>,
) -> Result<PnPRansacResult, PnPRansacError> {
    let mut rng = engine::run_rng(params.random_seed);
    solve_pnp_ransac_guided_with_rng(
        world, image, k, distortion, base, params, guidance, &mut rng,
    )
}

/// Solve PnP robustly using RANSAC on calibrated **normalized** image coordinates.
///
/// Identical to [`solve_pnp_ransac`] except `normalized_image` holds points on
/// the `z = 1` normalized image plane (`K⁻¹ · [u, v, 1]ᵀ`, undistorted) and
/// `params.threshold` is an inclusive Euclidean error cutoff in **normalized
/// image units** (see [`RansacParams::DEFAULT_NORMALIZED`]).
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `normalized_image` - Calibrated normalized image coordinates `(x/z, y/z)`.
/// * `base` - Kernel for minimal samples (`PnPMethod::EPnP*`, `PnPMethod::AP3P*`,
///   `PnPMethod::P3P` or `PnPMethod::SQPnP*`).
/// * `params` - RANSAC parameters (`params.threshold` in normalized units).
///
/// # Returns
///
/// [`PnPRansacResult`] with `pose.reproj_rmse` in normalized units.
///
/// # Errors
///
/// Same failure modes as [`solve_pnp_ransac`].
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::{solve_pnp_ransac_normalized, PnPMethod, RansacParams};
/// use kornia_algebra::{Vec2F32, Vec3AF32};
/// let world = [Vec3AF32::ZERO; 3];
/// let norm = [Vec2F32::ZERO; 3];
/// assert!(solve_pnp_ransac_normalized(
///     &world,
///     &norm,
///     PnPMethod::EPnPDefault,
///     &RansacParams::DEFAULT_NORMALIZED,
/// ).is_err());
/// ```
pub fn solve_pnp_ransac_normalized(
    world: &[Vec3AF32],
    normalized_image: &[Vec2F32],
    base: PnPMethod,
    params: &RansacParams,
) -> Result<PnPRansacResult, PnPRansacError> {
    let mut rng = engine::run_rng(params.random_seed);
    solve_pnp_ransac_normalized_with_rng(world, normalized_image, base, params, &mut rng)
}

/// [`solve_pnp_ransac_normalized`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state. With
/// `rng = StdRng::seed_from_u64(s)` the result is identical to
/// [`solve_pnp_ransac_normalized`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `normalized_image` - Calibrated normalized image coordinates `(x/z, y/z)`.
/// * `base` - Kernel for minimal samples (`PnPMethod::EPnP*`, `PnPMethod::AP3P*`,
///   `PnPMethod::P3P` or `PnPMethod::SQPnP*`).
/// * `params` - RANSAC parameters (`params.threshold` in normalized units).
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`solve_pnp_ransac_normalized`].
///
/// # Errors
///
/// The same as [`solve_pnp_ransac`].
pub fn solve_pnp_ransac_normalized_with_rng<R: Rng>(
    world: &[Vec3AF32],
    normalized_image: &[Vec2F32],
    base: PnPMethod,
    params: &RansacParams,
    rng: &mut R,
) -> Result<PnPRansacResult, PnPRansacError> {
    solve_pnp_ransac_guided_with_rng(
        world,
        normalized_image,
        &Mat3AF32::IDENTITY,
        None,
        base,
        params,
        &Guidance::default(),
        rng,
    )
}

/// [`solve_pnp_ransac_normalized`] drawing its minimal samples as `guidance`
/// selects.
///
/// For the same seed, [`Guidance::default`] gives the same result as
/// [`solve_pnp_ransac_normalized`]'s.
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `normalized_image` - Calibrated normalized image coordinates `(x/z, y/z)`.
/// * `base` - Minimal solver (EPnP, AP3P, P3P or SQPnP).
/// * `params` - RANSAC parameters (`params.threshold` in normalized units).
/// * `guidance` - Sampling strategy and optional scores. With no scores,
///   PROSAC assumes the matches are ordered best first.
///
/// # Returns
///
/// The same as [`solve_pnp_ransac_normalized`].
///
/// # Errors
///
/// The errors of [`solve_pnp_ransac`], and [`PnPRansacError::Guidance`] for
/// invalid guidance.
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::{solve_pnp_ransac_normalized_guided, PnPMethod, RansacParams};
/// use kornia_3d::ransac::{Guidance, Sampling};
/// use kornia_algebra::{Vec2F32, Vec3AF32};
/// let world = [
///     [-1., -1., 4.], [1., -1., 5.], [0., 1., 6.],
///     [1., 1., 4.], [-1., 0., 7.], [0., -1., 6.],
/// ].map(Vec3AF32::from_array);
/// let image = world.map(|p| Vec2F32::new(p.x / p.z, p.y / p.z));
/// let guidance = Guidance {
///     sampling: Sampling::Prosac(Default::default()),
///     scores: None, // Best matches first.
/// };
/// let fit = solve_pnp_ransac_normalized_guided(
///     &world, &image, PnPMethod::P3P, &RansacParams::DEFAULT_NORMALIZED, &guidance,
/// )?;
/// assert_eq!(fit.inliers.len(), world.len());
/// # Ok::<(), kornia_3d::pnp::PnPRansacError>(())
/// ```
pub fn solve_pnp_ransac_normalized_guided(
    world: &[Vec3AF32],
    normalized_image: &[Vec2F32],
    base: PnPMethod,
    params: &RansacParams,
    guidance: &Guidance<'_>,
) -> Result<PnPRansacResult, PnPRansacError> {
    solve_pnp_ransac_normalized_guided_with_rng(
        world,
        normalized_image,
        base,
        params,
        guidance,
        &mut engine::run_rng(params.random_seed),
    )
}

/// [`solve_pnp_ransac_normalized_guided`] with a caller-supplied random generator.
///
/// # Arguments
///
/// * `world` - Points in world coordinates, one per observation.
/// * `normalized_image` - Undistorted coordinates on the `z = 1` image plane.
/// * `base` - Minimal solver (EPnP, AP3P, P3P or SQPnP).
/// * `params` - RANSAC settings with the reprojection threshold in normalized units.
/// * `guidance` - Sampling strategy and optional scores for all input pairs,
///   including any subsequently excluded from sampling.
/// * `rng` - Source of all draws. Its initial state determines the run.
///   The estimator ignores `params.random_seed`.
///
/// # Returns
///
/// The world-to-camera pose, inlier indices and mask in the original input
/// order, refinement status, draw count and stopping reason.
///
/// # Errors
///
/// The same as [`solve_pnp_ransac_normalized_guided`].
pub fn solve_pnp_ransac_normalized_guided_with_rng<R: Rng>(
    world: &[Vec3AF32],
    normalized_image: &[Vec2F32],
    base: PnPMethod,
    params: &RansacParams,
    guidance: &Guidance<'_>,
    rng: &mut R,
) -> Result<PnPRansacResult, PnPRansacError> {
    solve_pnp_ransac_guided_with_rng(
        world,
        normalized_image,
        &Mat3AF32::IDENTITY,
        None,
        base,
        params,
        guidance,
        rng,
    )
}

/// [`solve_pnp_ransac_guided`] with a caller-supplied random generator.
///
/// # Arguments
///
/// * `world` - Points in world coordinates, one per observation.
/// * `image` - Observed pixels, distorted when `distortion` is supplied.
/// * `k` - Camera intrinsic matrix.
/// * `distortion` - Optional polynomial lens distortion.
/// * `base` - Minimal solver (EPnP, AP3P, P3P or SQPnP).
/// * `params` - RANSAC settings with the reprojection threshold in pixels.
/// * `guidance` - Sampling strategy and optional scores for all input pairs,
///   including any subsequently excluded from sampling.
/// * `rng` - Source of all draws. Its initial state determines the run.
///   The estimator ignores `params.random_seed`.
///
/// # Returns
///
/// The world-to-camera pose, inlier indices and mask in the original input
/// order, refinement status, draw count and stopping reason.
///
/// # Errors
///
/// The same as [`solve_pnp_ransac_guided`].
#[allow(clippy::too_many_arguments)] // The guided arguments plus a caller-supplied RNG.
pub fn solve_pnp_ransac_guided_with_rng<R: Rng>(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    base: PnPMethod,
    params: &RansacParams,
    guidance: &Guidance<'_>,
    rng: &mut R,
) -> Result<PnPRansacResult, PnPRansacError> {
    let n = world.len();
    if n != image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: world.len(),
            right_name: "image points",
            right_len: image.len(),
        }
        .into());
    }
    let confidence = params.confidence;
    if !is_valid_confidence(confidence) {
        return Err(PnPRansacError::InvalidConfidence { confidence });
    }
    let threshold = params.threshold;
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(PnPRansacError::InvalidThreshold { threshold });
    }

    let three_point = is_three_point(&base);
    let is_epnp = matches!(base, PnPMethod::EPnP(_) | PnPMethod::EPnPDefault);
    let sample_size = match base {
        PnPMethod::AP3P(_) | PnPMethod::AP3PDefault | PnPMethod::P3P => THREE_POINT_SAMPLE_SIZE,
        PnPMethod::SQPnP(_) | PnPMethod::SQPnPDefault => SQPNP_SAMPLE_SIZE,
        PnPMethod::EPnP(_) | PnPMethod::EPnPDefault => EPNP_MIN_SAMPLE_SIZE,
    };
    let min_correspondences = sample_size;
    if n < min_correspondences {
        return Err(PnPError::InsufficientCorrespondences {
            required: min_correspondences,
            actual: n,
        }
        .into());
    }

    if !k.is_finite() {
        return Err(PnPError::InvalidInput(
            "camera intrinsics matrix contains non-finite values".to_string(),
        )
        .into());
    }

    let guidance = guidance.resolve(n, Sampling::Uniform)?;
    let (intr_x, intr_y) = intrinsics_as_vectors(k);
    let cam_intr = CameraIntrinsic {
        fx: f64::from(k.x_axis().x),
        fy: f64::from(k.y_axis().y),
        cx: f64::from(k.z_axis().x),
        cy: f64::from(k.z_axis().y),
    };

    // Undistort once up front when distortion is supplied so minimal solvers
    // (P3P, AP3P, EPnP and SQPnP) generate hypotheses in ideal-pinhole space while
    // scoring and refinement evaluate exact distorted pixels. Also filter out any
    // non-finite observations so minimal solvers (especially EPnP SVD) never
    // see NaN/Inf.
    let (image_undistorted, valid_sampleable, valid_indices, num_valid) =
        if let Some(d) = distortion {
            let mut undist = Vec::with_capacity(n);
            let mut valid = Vec::with_capacity(n);
            let mut indices = Vec::with_capacity(n);
            for (idx, (&w, &uv)) in world.iter().zip(image).enumerate() {
                let finite = vec3_is_finite(w) && vec2_is_finite(uv);
                if finite && let Some(u) = undistort_point_polynomial(uv, &cam_intr, d) {
                    undist.push(u);
                    valid.push(true);
                    indices.push(idx);
                } else {
                    undist.push(uv);
                    valid.push(false);
                }
            }
            let num_valid = indices.len();
            if num_valid == n {
                (Some(undist), None, None, n)
            } else {
                (Some(undist), Some(valid), Some(indices), num_valid)
            }
        } else if world
            .iter()
            .zip(image)
            .all(|(&w, &uv)| vec3_is_finite(w) && vec2_is_finite(uv))
        {
            (None, None, None, n)
        } else {
            let mut valid = Vec::with_capacity(n);
            let mut indices = Vec::with_capacity(n);
            for (idx, (&w, &uv)) in world.iter().zip(image).enumerate() {
                let ok = vec3_is_finite(w) && vec2_is_finite(uv);
                valid.push(ok);
                if ok {
                    indices.push(idx);
                }
            }
            let num_valid = indices.len();
            (None, Some(valid), Some(indices), num_valid)
        };

    if num_valid < sample_size {
        return Err(PnPError::InvalidInput(format!(
            "fewer than {sample_size} finite, validly undistorted correspondences ({num_valid} valid out of {n})"
        ))
        .into());
    }
    let plan = SamplerPlan::from_validated(&guidance, n, sample_size, valid_indices.as_deref());

    let mut problem = PnpProblem {
        world,
        image,
        image_undistorted,
        valid_sampleable,
        k,
        cam_intr,
        distortion,
        base: &base,
        linear_epnp_params: linear_epnp_params(&base),
        minimal_sqpnp_params: minimal_sqpnp_params(&base),
        sample_reprojection_bound: epnp_sample_bound(is_epnp, distortion.is_some(), threshold),
        sample_size,
        intr_x,
        intr_y,
        w_min: Vec::with_capacity(sample_size),
        i_min: Vec::with_capacity(sample_size),
        minimal_fits: 0,
        candidates: Vec::with_capacity(if three_point {
            MAX_THREE_POINT_SOLUTIONS
        } else {
            1
        }),
        // Only the SIMD kernels (aarch64 NEON, x86_64 AVX2+FMA) read the
        // coordinate arrays; without one, scoring from `world` and `image`
        // directly is faster.
        pinhole: (distortion.is_none() && has_simd_kernel())
            .then(|| PinholePoints::new(world, image)),
        threshold_sq: threshold * threshold,
        lo_scratch: RefCell::new(RefitScratch::default()),
    };

    let threshold_sq = threshold * threshold;
    let scorer = ReprojectionScorer::new(threshold_sq);
    let termination = pnp_termination(params, n, num_valid, sample_size, &plan);
    let cap = params.short_fit_cap(three_point && distortion.is_none());
    let schedule = PnpSchedule {
        refit: params.refit,
        lo_every: params.lo_every,
        min_support: min_correspondences,
        accepted_since_lo: 0,
        best_updated_this_draw: false,
        refinement: Refinement::Skipped,
        scratch: RefitScratch::default(),
        refresh: cap.is_some(),
        polish: match cap {
            Some(n) => RobustPolish::new(Loss::Huber, 1.0, POLISH_RADIUS, 1).with_cap(n),
            None => pnp_polish(),
        },
    };
    let mut best = Incumbent::new(vec![false; n]);
    let mut ws = Workspace::new(vec![false; n]);
    let (draws, termination_reason, refinement) = plan.run(
        ValidIndexSampler { valid_indices },
        PnpRun {
            problem: &mut problem,
            scorer,
            schedule,
            termination,
            best: &mut best,
            ws: &mut ws,
            refit: params.refit && cap.is_none(),
            max_iterations: params.max_iterations,
            rng,
        },
    );

    let mut best_inliers = Vec::with_capacity(best.score.support);
    best_inliers.extend(
        best.inliers
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| keep.then_some(i)),
    );
    if best_inliers.len() < min_correspondences {
        return Err(PnPRansacError::InsufficientInliers {
            required: min_correspondences,
            actual: best_inliers.len(),
        });
    }

    let mut final_pose = match best.model {
        Some(p) => p,
        None => {
            return Err(PnPError::SvdFailed(
                "RANSAC failed to produce a pose despite sufficient inliers".to_string(),
            )
            .into());
        }
    };

    // Reprojection RMSE over the returned pose's own inliers, using the same
    // camera model (including distortion if present).
    let mut sum_sq_inliers: f32 = 0.0;
    for &index in &best_inliers {
        if let Some(squared_error) = problem.squared_error(&final_pose, index) {
            sum_sq_inliers += squared_error;
        }
    }
    let rmse = if !best_inliers.is_empty() {
        (sum_sq_inliers / best_inliers.len() as f32).sqrt()
    } else {
        0.0
    };
    final_pose.reproj_rmse = Some(rmse);
    // P3P candidates leave `rvec` zero (see `solve_p3p_multi_into`); set it
    // once for the returned pose, whichever stage produced it.
    final_pose.rvec = SO3F32::from_matrix(&final_pose.rotation).log();

    Ok(PnPRansacResult {
        pose: final_pose,
        inliers: best_inliers,
        inlier_mask: best.inliers,
        refinement,
        num_iterations: draws,
        termination_reason,
    })
}

/// A PnP preset run, waiting for its sampler ([`SamplerPlan::run`]).
struct PnpRun<'a, 'p, 'r, R> {
    problem: &'a mut PnpProblem<'p>,
    scorer: ReprojectionScorer,
    schedule: PnpSchedule,
    termination: PnpTermination,
    best: &'a mut Incumbent<PnPResult, InlierCount>,
    ws: &'a mut Workspace,
    refit: bool,
    max_iterations: usize,
    rng: &'r mut R,
}

impl<R: Rng> RunWith<R> for PnpRun<'_, '_, '_, R> {
    /// `(draws, termination reason, final refinement)`.
    type Output = (usize, TerminationReason, Refinement);

    /// Run the selected sampler with optional local optimization on each new best pose.
    fn run<S: MinimalSampler<R>>(self, sampler: S) -> Self::Output {
        if self.refit {
            let schedule = LoOnNewBest::new(
                RobustLm::PNP,
                self.schedule,
                early_lo_start(self.max_iterations),
            );
            let mut parts = Components {
                sampler,
                scorer: self.scorer,
                schedule,
                termination: self.termination,
            };
            let (draws, reason) =
                engine::run(self.problem, &mut parts, self.best, self.ws, self.rng);
            (draws, reason, parts.schedule.inner().refinement.clone())
        } else {
            let mut parts = Components {
                sampler,
                scorer: self.scorer,
                schedule: self.schedule,
                termination: self.termination,
            };
            let (draws, reason) =
                engine::run(self.problem, &mut parts, self.best, self.ws, self.rng);
            (draws, reason, parts.schedule.refinement)
        }
    }
}

/// The adaptive cap of a PnP run over `n` correspondences, `num_valid` of
/// them sampleable, counting only the uniform share of a guided `plan`'s
/// draws.
fn pnp_termination(
    params: &RansacParams,
    n: usize,
    num_valid: usize,
    sample_size: usize,
    plan: &SamplerPlan,
) -> PnpTermination {
    PnpTermination::new(
        params.max_iterations,
        n,
        num_valid,
        sample_size,
        params.confidence,
        plan.uniform_fraction(),
    )
}

/// Invert `distort_point_polynomial` for one pixel using
/// [`undistorted_normalized_from_pixel`], returning the undistorted pixel
/// coordinate or `None` if inversion fails to converge to a finite preimage.
fn undistort_point_polynomial(
    uv: Vec2F32,
    intr: &CameraIntrinsic,
    dist: &PolynomialDistortion,
) -> Option<Vec2F32> {
    let res = undistorted_normalized_from_pixel(f64::from(uv.x), f64::from(uv.y), intr, dist)?;
    let u_undist = intr.fx * res.x + intr.cx;
    let v_undist = intr.fy * res.y + intr.cy;
    if u_undist.is_finite() && v_undist.is_finite() {
        Some(Vec2F32::new(u_undist as f32, v_undist as f32))
    } else {
        None
    }
}

/// Return the squared reprojection limit for pinhole EPnP samples with a
/// positive inlier threshold.
fn epnp_sample_bound(is_epnp: bool, has_distortion: bool, threshold: f64) -> Option<f64> {
    (is_epnp && !has_distortion && threshold > 0.0)
        .then(|| (EPNP_SAMPLE_REPROJECTION_FACTOR * threshold).powi(2))
}

fn sample_all_positive_depths(
    r: &Mat3AF32,
    t: &Vec3AF32,
    world: &[Vec3AF32],
    sample: &[usize],
) -> bool {
    sample.iter().all(|&idx| {
        let pc = *r * world[idx] + *t;
        pc.z > 0.0
    })
}

/// Uniform without-replacement sampler over all observations (`valid_indices`
/// is `None`), or over the subset of finite / validly-undistorted observations
/// when some observations cannot form valid minimal samples.
struct ValidIndexSampler {
    valid_indices: Option<Vec<usize>>,
}

impl<R: Rng> MinimalSampler<R> for ValidIndexSampler {
    /// Map a draw from the valid subset back to the original world and image indices.
    #[inline]
    fn sample(&mut self, rng: &mut R, population: usize, _support: usize, out: &mut [usize]) {
        match &self.valid_indices {
            None => sample_distinct_indices(rng, population, out),
            Some(indices) => {
                sample_distinct_indices(rng, indices.len(), out);
                for slot in out.iter_mut() {
                    *slot = indices[*slot];
                }
            }
        }
    }
}

/// Extension hook allowing [`PnpSchedule`] to feed valid-subset support into
/// [`PnpTermination`] while remaining compatible with test termination types.
trait PnpCap: Termination {
    fn on_valid_best(&mut self, _total_support: usize, _valid_support: usize, _draws: usize) {}
}

/// Termination wrapper around [`AdaptiveCap`] that keeps the adaptive bound
/// exact when sampling is restricted to a valid subset of size `num_valid < n`.
struct PnpTermination {
    cap: AdaptiveCap,
    total_population: usize,
    filtered: bool,
}

impl PnpTermination {
    /// `uniform_fraction` is the guided sampler's uniform share λ
    /// ([`AdaptiveCap::with_uniform_fraction`]); 0 keeps the plain bound.
    fn new(
        max_draws: usize,
        total_population: usize,
        num_valid: usize,
        sample_size: usize,
        confidence: f64,
        uniform_fraction: f64,
    ) -> Self {
        Self {
            cap: AdaptiveCap::new(max_draws, num_valid, sample_size, confidence)
                .with_uniform_fraction(uniform_fraction),
            total_population,
            filtered: num_valid < total_population,
        }
    }
}

impl Termination for PnpTermination {
    #[inline]
    fn done(&self, draws: usize) -> bool {
        self.cap.done(draws)
    }

    #[inline]
    fn on_new_best(&mut self, support: usize, draws: usize) {
        if !self.filtered {
            self.cap.on_new_best(support, draws);
        }
    }

    #[inline]
    fn reason(&self, draws: usize) -> TerminationReason {
        self.cap.reason(draws)
    }
}

impl PnpCap for PnpTermination {
    #[inline]
    fn on_valid_best(&mut self, total_support: usize, valid_support: usize, draws: usize) {
        if self.filtered {
            self.cap.on_new_best_filtered(
                total_support,
                valid_support,
                self.total_population,
                draws,
            );
        }
    }
}

/// PnP over 2D-3D correspondences, as an engine [`Problem`].
struct PnpProblem<'a> {
    world: &'a [Vec3AF32],
    image: &'a [Vec2F32],
    /// Undistorted pixel coordinates when `distortion` is `Some`.
    image_undistorted: Option<Vec<Vec2F32>>,
    /// Per-point sampleability mask when any observation is non-finite or fails
    /// up-front undistortion (`None` when all `n` observations are valid).
    valid_sampleable: Option<Vec<bool>>,
    k: &'a Mat3AF32,
    cam_intr: CameraIntrinsic,
    distortion: Option<&'a PolynomialDistortion>,
    base: &'a PnPMethod,
    linear_epnp_params: EPnPParams,
    /// SQPnP parameters for minimal samples: `base`'s, without inner LM.
    minimal_sqpnp_params: SQPnPParams,
    /// Squared error bound for the pinhole EPnP sample before consensus scoring.
    sample_reprojection_bound: Option<f64>,
    sample_size: usize,
    intr_x: Vec3AF32,
    intr_y: Vec3AF32,
    /// The current minimal sample.
    w_min: Vec<Vec3AF32>,
    i_min: Vec<Vec2F32>,
    /// Minimal fits so far.
    minimal_fits: usize,
    /// Its poses: up to four for AP3P and P3P, one for EPnP or SQPnP.
    candidates: Vec<PnPResult>,
    /// The correspondences as coordinate arrays for [`score_pinhole`], when
    /// there is no distortion model and a SIMD kernel runs
    /// ([`has_simd_kernel`]).
    pinhole: Option<PinholePoints>,
    /// Squared inlier threshold.
    threshold_sq: f64,
    /// Inlier buffers of the local optimization's refinements.
    lo_scratch: RefCell<RefitScratch>,
}

impl LocalFit for PnpProblem<'_> {
    #[inline]
    fn min_fit(&self) -> usize {
        REFIT_MIN_INLIERS
    }

    fn scaled_residuals(&self, pose: &PnPResult, out: &mut [f64]) {
        for (o, residual) in out.iter_mut().zip(self.scaled_errors(pose)) {
            *o = residual;
        }
    }

    fn try_collect_near(&self, pose: &PnPResult, bound: f64, out: &mut Vec<usize>) -> bool {
        out.extend(
            self.scaled_errors(pose)
                .enumerate()
                .filter_map(|(i, r)| (r <= bound).then_some(i)),
        );
        true
    }
}

impl PnpProblem<'_> {
    fn scaled_errors(&self, pose: &PnPResult) -> impl Iterator<Item = f64> {
        let scale = ResidualScale::new(self.threshold_sq);
        (0..self.world.len()).map(move |i| {
            self.squared_error(pose, i)
                .map_or(f64::INFINITY, |sq| scale.apply(f64::from(sq)))
        })
    }
}

impl RobustRefine for PnpProblem<'_> {
    /// Levenberg–Marquardt over `idx` from `seed`: the closed-form-Jacobian
    /// solver without distortion, [`refine_pose_lm`] with it. The loss maps
    /// to the [`crate::ransac::RobustKernelKind`] of the same name, of scale
    /// `sqrt(width_sq)` thresholds; the closed-form solver implements Huber
    /// only, so a Cauchy loss without distortion returns `None`.
    fn refine(
        &self,
        seed: &PnPResult,
        idx: &[usize],
        loss: Loss,
        width_sq: f64,
        iterations: usize,
    ) -> Option<PnPResult> {
        let mut scratch = self.lo_scratch.borrow_mut();
        scratch.w_all.clear();
        scratch.i_obs.clear();
        for &i in idx {
            scratch.w_all.push(self.world[i]);
            scratch.i_obs.push(self.image[i]);
        }
        let kind = loss.kernel_kind();
        let mut lm = LMRefineParams::default()
            .with_max_iterations(iterations)
            .with_cost_tolerance(POLISH_COST_TOLERANCE);
        lm.robust = kind;
        lm.robust_scale_sq = (width_sq * self.threshold_sq) as f32;
        match self.distortion {
            None => refine_pose_lm_analytic(
                &scratch.w_all,
                &scratch.i_obs,
                self.k,
                &seed.rotation,
                &seed.translation,
                &lm,
                POLISH_MONOTONE,
            ),
            Some(d) => refine_pose_lm(
                &scratch.w_all,
                &scratch.i_obs,
                self.k,
                &seed.rotation,
                &seed.translation,
                Some(d),
                &lm,
            ),
        }
        .ok()
    }
}

/// Reusable scratch buffers for non-minimal refits and LM polish in [`PnpSchedule`].
#[derive(Default)]
struct RefitScratch {
    /// All inlier 3D points (observed frame, used by distorted/undistorted LM).
    w_all: Vec<Vec3AF32>,
    /// All inlier 2D observations (raw pixels).
    i_obs: Vec<Vec2F32>,
    /// Valid undistorted inlier 3D points (used by linear pinhole EPnP when distorted).
    w_undist: Vec<Vec3AF32>,
    /// Valid undistorted inlier 2D points (used by linear pinhole EPnP when distorted).
    i_undist: Vec<Vec2F32>,
}

impl PnpProblem<'_> {
    /// Squared reprojection error in the observation's coordinate units, or
    /// `None` if the observation is non-finite or lies behind the camera
    /// (`z <= 0`). Applies `self.distortion` when present so scoring matches
    /// refinement.
    #[inline]
    fn squared_error(&self, pose: &PnPResult, index: usize) -> Option<f32> {
        let w = self.world[index];
        let uv = self.image[index];
        let sq = if let Some(d) = self.distortion {
            let pc = pose.rotation * w + pose.translation;
            if !pc.z.is_finite() || pc.z <= 0.0 {
                return None;
            }
            let inv_z = 1.0 / pc.z;
            let u_undist = self.intr_x.dot(pc) * inv_z;
            let v_undist = self.intr_y.dot(pc) * inv_z;
            let (u_hat, v_hat) = distort_point_polynomial(
                f64::from(u_undist),
                f64::from(v_undist),
                &self.cam_intr,
                d,
            );
            let du = u_hat as f32 - uv.x;
            let dv = v_hat as f32 - uv.y;
            du.mul_add(du, dv * dv)
        } else {
            project_sq_error(
                &w,
                &uv,
                &pose.rotation,
                &pose.translation,
                &self.intr_x,
                &self.intr_y,
                true,
            )?
        };
        sq.is_finite().then_some(sq)
    }

    /// Populate `scratch` with inliers for `mask`.
    ///
    /// `scratch.w_all` / `scratch.i_obs` receive every inlier. When distortion
    /// is active, `scratch.w_undist` / `scratch.i_undist` receive only inliers
    /// whose up-front undistortion succeeded, so linear pinhole EPnP never sees
    /// raw distorted fallback pixels.
    fn collect_inliers_into(&self, mask: &[bool], scratch: &mut RefitScratch) {
        scratch.w_all.clear();
        scratch.i_obs.clear();
        scratch.w_undist.clear();
        scratch.i_undist.clear();
        let img_undist = self.image_undistorted.as_deref();
        let valid_sampleable = self.valid_sampleable.as_deref();
        for (idx, &is_inlier) in mask.iter().enumerate() {
            if is_inlier {
                scratch.w_all.push(self.world[idx]);
                scratch.i_obs.push(self.image[idx]);
                if let Some(img_u) = img_undist
                    && valid_sampleable.is_none_or(|v| v[idx])
                {
                    scratch.w_undist.push(self.world[idx]);
                    scratch.i_undist.push(img_u[idx]);
                }
            }
        }
    }

    /// Run a non-minimal EPnP refit over `mask` using reusable `scratch`
    /// buffers.
    ///
    /// The refit is linear EPnP on the inliers' undistorted pixels, then (unless
    /// `base` is `PnPMethod::EPnP` with `refine_lm: None`) Levenberg–Marquardt
    /// from that pose over every raw inlier. Starting LM from the all-inlier
    /// linear pose rather than the minimal-sample pose reaches the better of the
    /// two minima a planar target can have.
    fn run_nonminimal_refit(
        &self,
        mask: &[bool],
        scratch: &mut RefitScratch,
    ) -> Result<PnPResult, PnPError> {
        self.collect_inliers_into(mask, scratch);
        // Linear EPnP needs undistorted pixels: with a distortion model only the
        // inliers whose up-front undistortion succeeded, otherwise every inlier.
        let (linear_world, linear_image) = if self.image_undistorted.is_some() {
            (&scratch.w_undist, &scratch.i_undist)
        } else {
            (&scratch.w_all, &scratch.i_obs)
        };
        if linear_world.len() < REFIT_MIN_INLIERS {
            return Err(PnPError::InsufficientCorrespondences {
                required: REFIT_MIN_INLIERS,
                actual: linear_world.len(),
            });
        }
        let pose = solve_epnp(
            linear_world,
            linear_image,
            self.k,
            None,
            &self.linear_epnp_params,
        )?;
        let lm = match self.base {
            PnPMethod::EPnP(params) => match &params.refine_lm {
                Some(lm) => lm,
                None => return Ok(pose),
            },
            _ => &LMRefineParams::default(),
        };
        // Use the analytic pinhole Jacobian when it supports the requested kernel.
        if self.distortion.is_none() && refine_pose_lm_analytic_supports(lm) {
            refine_pose_lm_analytic(
                &scratch.w_all,
                &scratch.i_obs,
                self.k,
                &pose.rotation,
                &pose.translation,
                lm,
                POLISH_MONOTONE,
            )
        } else {
            refine_pose_lm(
                &scratch.w_all,
                &scratch.i_obs,
                self.k,
                &pose.rotation,
                &pose.translation,
                self.distortion,
                lm,
            )
        }
    }
}

impl Problem for PnpProblem<'_> {
    type Model = PnPResult;

    #[inline]
    fn num_observations(&self) -> usize {
        self.world.len()
    }

    #[inline]
    fn sample_size(&self) -> usize {
        self.sample_size
    }

    #[inline]
    fn check_sample(&self, sample: &[usize]) -> bool {
        match &self.valid_sampleable {
            Some(valid) => sample.iter().all(|&idx| valid[idx]),
            None => true,
        }
    }

    /// Solve the minimal sample with the method's kernel into `candidates`.
    fn fit_minimal(&mut self, sample: &[usize]) {
        self.minimal_fits += 1;
        self.w_min.clear();
        self.i_min.clear();
        let pinhole = self.image_undistorted.as_deref().unwrap_or(self.image);
        for &idx in sample {
            self.w_min.push(self.world[idx]);
            self.i_min.push(pinhole[idx]);
        }
        match self.base {
            PnPMethod::P3P => {
                if solve_p3p_multi_into(&self.w_min, &self.i_min, self.k, &mut self.candidates)
                    .is_err()
                    || self.candidates.is_empty()
                {
                    log::debug!("P3P failed on minimal set at fit {}", self.minimal_fits);
                }
            }
            PnPMethod::AP3P(_) | PnPMethod::AP3PDefault => {
                if solve_ap3p_multi_into(&self.w_min, &self.i_min, self.k, &mut self.candidates)
                    .is_err()
                    || self.candidates.is_empty()
                {
                    log::debug!("AP3P failed on minimal set at fit {}", self.minimal_fits);
                }
            }
            PnPMethod::EPnP(_) | PnPMethod::EPnPDefault => {
                self.candidates.clear();
                match solve_epnp(
                    &self.w_min,
                    &self.i_min,
                    self.k,
                    None,
                    &self.linear_epnp_params,
                ) {
                    Ok(pose) => self.candidates.push(pose),
                    Err(_e) => {
                        log::debug!("EPnP failed on minimal set at fit {}", self.minimal_fits)
                    }
                }
            }
            PnPMethod::SQPnP(_) | PnPMethod::SQPnPDefault => {
                self.candidates.clear();
                match solve_sqpnp(
                    &self.w_min,
                    &self.i_min,
                    self.k,
                    None,
                    &self.minimal_sqpnp_params,
                ) {
                    Ok(pose) => self.candidates.push(pose),
                    Err(_e) => {
                        log::debug!("SQPnP failed on minimal set at fit {}", self.minimal_fits)
                    }
                }
            }
        }
    }

    #[inline]
    fn candidates(&self) -> &[PnPResult] {
        &self.candidates
    }

    /// Require a finite pose and positive sample depths. For pinhole EPnP
    /// with a positive inlier threshold, also check the sample reprojection
    /// errors against the bound before consensus scoring.
    #[inline]
    fn check_model(&self, sample: &[usize], pose: &PnPResult) -> bool {
        let finite = pose.rotation.is_finite() && vec3_is_finite(pose.translation);
        let passed = finite
            && sample_all_positive_depths(&pose.rotation, &pose.translation, self.world, sample);
        if !passed {
            log::debug!("Cheirality check failed on fit {}", self.minimal_fits);
            return false;
        }
        // EPnP's algebraic fit can have large reprojection errors even on
        // its own sample. Use a loose bound to allow noise in minimal fits.
        self.sample_reprojection_bound.is_none_or(|bound| {
            sample.iter().all(|&idx| {
                self.squared_error(pose, idx)
                    .is_some_and(|err| f64::from(err) <= bound)
            })
        })
    }
}

impl PnpProblem<'_> {
    /// Write into `mask` whether each correspondence is an inclusive inlier,
    /// [`Self::squared_error`] `<= bound`, and return the inlier count. `bound`
    /// is the squared threshold as [`f32_bound_at_most`] gives it, so the
    /// decisions are those of the `f64` threshold. `mask` has one entry per
    /// correspondence.
    ///
    /// Without distortion, this is [`is_pinhole_inlier`] over the zipped
    /// slices, so the loop has no bounds checks and no distortion branch.
    fn score_per_point(&self, pose: &PnPResult, bound: f32, mask: &mut [bool]) -> usize {
        debug_assert!(mask.len() == self.world.len() && mask.len() == self.image.len());
        let mut count = 0;
        if self.distortion.is_none() {
            for ((is_inlier, w), uv) in mask.iter_mut().zip(self.world).zip(self.image) {
                *is_inlier = is_pinhole_inlier(
                    w,
                    uv,
                    &pose.rotation,
                    &pose.translation,
                    &self.intr_x,
                    &self.intr_y,
                    bound,
                );
                count += *is_inlier as usize;
            }
        } else {
            for (index, is_inlier) in mask.iter_mut().enumerate() {
                // `squared_error` returns finite errors only.
                *is_inlier = self
                    .squared_error(pose, index)
                    .is_some_and(|sq| sq <= bound);
                count += *is_inlier as usize;
            }
        }
        count
    }
}

/// Counts inclusive inliers, `squared_error <= threshold_sq`, comparing the
/// `f32` squared errors with the largest `f32` that makes the same decisions
/// as the `f64` `threshold_sq`, so values near exact boundaries do not suffer
/// `f32` rounding drift.
struct ReprojectionScorer {
    /// `threshold_sq` as the largest `f32` with the same decisions.
    bound: f32,
}

impl ReprojectionScorer {
    /// Inclusive inliers at squared threshold `threshold_sq` (not NaN).
    fn new(threshold_sq: f64) -> Self {
        Self {
            bound: f32_bound_at_most(threshold_sq),
        }
    }
}

impl Scorer<PnpProblem<'_>> for ReprojectionScorer {
    type Objective = InlierCount;

    #[inline]
    fn score_raw(
        &mut self,
        problem: &PnpProblem<'_>,
        pose: &PnPResult,
        bound: Option<&Score<InlierCount>>,
        ws: &mut Workspace,
    ) -> Option<Score<InlierCount>> {
        if let (Some(points), Some(bound)) = (&problem.pinhole, bound) {
            let count = super::reprojection::score_pinhole_bounded(
                points,
                &pose.rotation,
                &pose.translation,
                &problem.intr_x,
                &problem.intr_y,
                self.bound,
                &mut ws.mask,
                bound.objective.0,
            )?;
            return Some(Score {
                objective: InlierCount(count),
                support: count,
            });
        }
        Some(self.score_full(problem, pose, ws))
    }

    fn score_full(
        &mut self,
        problem: &PnpProblem<'_>,
        pose: &PnPResult,
        ws: &mut Workspace,
    ) -> Score<InlierCount> {
        let count = match &problem.pinhole {
            Some(points) => {
                debug_assert!(
                    problem.distortion.is_none(),
                    "pinhole scoring ignores distortion"
                );
                score_pinhole(
                    points,
                    &pose.rotation,
                    &pose.translation,
                    &problem.intr_x,
                    &problem.intr_y,
                    self.bound,
                    &mut ws.mask,
                )
            }
            None => problem.score_per_point(pose, self.bound, &mut ws.mask),
        };
        Score {
            objective: InlierCount(count),
            support: count,
        }
    }
}

/// PnP schedule: optional periodic LO every `lo_every` accepted hypotheses
/// (a non-minimal EPnP+LM refit over the incumbent inliers with reused
/// scratch buffers), followed by the final Huber LM polish.
struct PnpSchedule {
    refresh: bool,
    refit: bool,
    lo_every: u32,
    min_support: usize,
    accepted_since_lo: u32,
    best_updated_this_draw: bool,
    refinement: Refinement,
    scratch: RefitScratch,
    polish: RobustPolish,
}

/// The final polish: Huber LM of width one threshold on the correspondences
/// within [`POLISH_RADIUS`] thresholds of the winner.
const fn pnp_polish() -> RobustPolish {
    RobustPolish::new(Loss::Huber, 1.0, POLISH_RADIUS, POLISH_MAX_ITERATIONS)
}

impl<'a, T: PnpCap, R> Schedule<PnpProblem<'a>, ReprojectionScorer, T, R> for PnpSchedule {
    #[inline]
    fn on_raw_accept(&mut self) {
        self.accepted_since_lo += 1;
        self.best_updated_this_draw = true;
    }

    #[inline]
    fn after_draw(
        &mut self,
        stage: &mut StageContext<'_, PnpProblem<'a>, ReprojectionScorer, T, R>,
    ) {
        if self.lo_every > 0
            && self.accepted_since_lo >= self.lo_every
            && stage.best.score.support >= REFIT_MIN_INLIERS
        {
            self.accepted_since_lo = 0;
            if let Ok(pose) = stage
                .problem
                .run_nonminimal_refit(&stage.best.inliers, &mut self.scratch)
            {
                stage.consider_derived(&pose, Ties::Strict);
            }
        }
        if self.best_updated_this_draw || stage.improved {
            self.best_updated_this_draw = false;
            if let Some(valid) = stage.problem.valid_sampleable.as_deref() {
                let valid_support = stage
                    .best
                    .inliers
                    .iter()
                    .zip(valid)
                    .filter(|&(&inlier, &ok)| inlier && ok)
                    .count();
                stage.termination.on_valid_best(
                    stage.best.score.support,
                    valid_support,
                    stage.draws,
                );
            }
        }
    }

    fn final_fit(
        &mut self,
        stage: &mut StageContext<'_, PnpProblem<'a>, ReprojectionScorer, T, R>,
    ) {
        if !self.refit {
            self.refinement = Refinement::Skipped;
            return;
        }
        if stage.best.model.is_none() || stage.best.score.support < self.min_support {
            return;
        }
        // The polish radius, not the winner's inlier count, decides whether
        // the polish runs: a winner with 3 inliers and a fourth correspondence
        // within the radius is polished, and the rescored pose must then keep
        // 4 inliers.

        // Huber LM on the correspondences within POLISH_RADIUS thresholds of
        // the winner, returned with its own mask unless it loses the minimum
        // support.
        let Some(pose) = stage.best.model.clone() else {
            return;
        };
        let Some(polished) = self.polish.polish(stage.problem, &pose) else {
            // The polish declines below `min_fit` (REFIT_MIN_INLIERS) selected.
            self.refinement = if self.polish.selected() < REFIT_MIN_INLIERS {
                Refinement::InsufficientInliers
            } else {
                log::debug!("RANSAC final LM polish failed; keeping the best pose");
                Refinement::Failed
            };
            return;
        };
        // Reselect around the first update. Score just the final candidate.
        let polished = if self.refresh {
            self.polish
                .polish(stage.problem, &polished)
                .unwrap_or(polished)
        } else {
            polished
        };
        if stage.install_refit(&polished, self.min_support.max(REFIT_MIN_INLIERS)) {
            self.refinement = Refinement::Polished;
        } else {
            log::debug!("RANSAC final LM polish lost support; keeping the best pose");
            self.refinement = Refinement::RejectedWorse;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ap3p::AP3PParams;
    use super::super::epnp::EPnPParams;
    use super::*;
    use crate::ransac::engine::lo::EARLY_LO_START_DRAWS;
    use crate::ransac::engine::plan::{RunWith, SamplerPlan};
    use crate::ransac::engine::MinimalSampler;
    use crate::ransac::test_rng::XorShift;
    use crate::ransac::{Guidance, ProsacParams, Sampling, Scores};
    use rand::{rngs::StdRng, SeedableRng};

    fn k_default() -> Mat3AF32 {
        // Column-major: [fx, 0, 0,  0, fy, 0,  cx, cy, 1]
        Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0])
    }

    #[test]
    fn short_fit_only_for_enabled_pinhole_three_point() {
        for (max_iterations, expected) in [
            (25, Some(128)),
            (26, Some(256)),
            (100, Some(256)),
            (101, Some(512)),
            (250, Some(512)),
            (251, None),
        ] {
            let mut params = RansacParams {
                max_iterations,
                ..Default::default()
            };
            assert_eq!(params.short_fit_cap(true), None);
            params.auto_refit = true;
            assert_eq!(params.short_fit_cap(true), expected);
            assert_eq!(params.short_fit_cap(false), None);
            params.refit = false;
            assert_eq!(params.short_fit_cap(true), None);
        }
    }

    #[test]
    fn test_ransac_basic_outliers() -> Result<(), PnPRansacError> {
        let points_world: [Vec3AF32; 6] = [
            Vec3AF32::new(0.0315, 0.03333, -0.10409),
            Vec3AF32::new(-0.0315, 0.03333, -0.10409),
            Vec3AF32::new(0.0, -0.00102, -0.12977),
            Vec3AF32::new(0.02646, -0.03167, -0.1053),
            Vec3AF32::new(-0.02646, -0.031667, -0.1053),
            Vec3AF32::new(0.0, 0.04515, -0.11033),
        ];
        let mut points_image: Vec<Vec2F32> = vec![
            Vec2F32::new(722.96466, 502.0828),
            Vec2F32::new(669.88837, 498.61877),
            Vec2F32::new(707.0025, 478.48975),
            Vec2F32::new(728.05634, 447.56918),
            Vec2F32::new(682.6069, 443.91776),
            Vec2F32::new(696.4414, 511.96442),
        ];
        let mut world = points_world.to_vec();
        for (j, &point_world) in points_world.iter().enumerate().take(4) {
            world.push(point_world);
            points_image.push(Vec2F32::new(
                1200.0 + j as f32 * 5.0,
                -300.0 - j as f32 * 3.0,
            ));
        }
        let k = k_default();

        let params = RansacParams {
            max_iterations: 10,
            threshold: 1000.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: false,
            auto_refit: false,
            lo_every: 0,
        };

        let base = PnPMethod::EPnP(EPnPParams::default());
        let res = solve_pnp_ransac(&world, &points_image, &k, None, base, &params)?;
        assert!(res.inliers.len() >= 6);
        assert_eq!(res.inlier_mask.len(), world.len());
        assert_eq!(
            res.inlier_mask.iter().filter(|&&b| b).count(),
            res.inliers.len()
        );
        assert!(res.pose.reproj_rmse.is_some());
        assert!(res.pose.reproj_rmse.unwrap() < 2000.0);
        Ok(())
    }

    #[test]
    fn test_ransac_perfect_data() -> Result<(), PnPRansacError> {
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

        let params = RansacParams {
            max_iterations: 10,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: true,
            auto_refit: false,
            lo_every: 0,
        };

        let base = PnPMethod::EPnP(EPnPParams::default());
        let res = solve_pnp_ransac(&points_world, &points_image, &k, None, base, &params)?;
        assert_eq!(res.inliers.len(), 6);
        assert_eq!(res.termination_reason, TerminationReason::FullSupport);
        assert!(matches!(res.refinement, Refinement::Polished));
        let rmse = res.pose.reproj_rmse.unwrap();
        assert!(rmse < 1e-2, "polished pose reprojects at {rmse} px");
        Ok(())
    }

    #[test]
    fn test_ransac_minimum_points() -> Result<(), PnPRansacError> {
        let points_world: [Vec3AF32; 4] = [
            Vec3AF32::new(0.0315, 0.03333, -0.10409),
            Vec3AF32::new(-0.0315, 0.03333, -0.10409),
            Vec3AF32::new(0.0, -0.00102, -0.12977),
            Vec3AF32::new(0.02646, -0.03167, -0.1053),
        ];
        let points_image: [Vec2F32; 4] = [
            Vec2F32::new(722.96466, 502.0828),
            Vec2F32::new(669.88837, 498.61877),
            Vec2F32::new(707.0025, 478.48975),
            Vec2F32::new(728.05634, 447.56918),
        ];
        let k = k_default();

        let params = RansacParams {
            max_iterations: 5,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: true,
            auto_refit: false,
            lo_every: 0,
        };

        let base = PnPMethod::EPnP(EPnPParams::default());
        let res = solve_pnp_ransac(&points_world, &points_image, &k, None, base, &params)?;
        assert!(res.inliers.len() >= 4);
        Ok(())
    }

    #[test]
    fn test_ransac_error_cases() {
        let points_world: [Vec3AF32; 3] = [
            Vec3AF32::new(0.0, 0.0, 1.0),
            Vec3AF32::new(1.0, 0.0, 1.0),
            Vec3AF32::new(0.0, 1.0, 1.0),
        ];
        let points_image: [Vec2F32; 3] = [
            Vec2F32::new(100.0, 100.0),
            Vec2F32::new(200.0, 100.0),
            Vec2F32::new(100.0, 200.0),
        ];
        let k = Mat3AF32::from_cols(
            Vec3AF32::new(800.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 800.0, 0.0),
            Vec3AF32::new(400.0, 300.0, 1.0),
        );

        let params = RansacParams::default();
        let base = PnPMethod::EPnP(EPnPParams::default());
        let result = solve_pnp_ransac(&points_world, &points_image, &k, None, base, &params);
        assert!(matches!(
            result.unwrap_err(),
            PnPRansacError::Base(PnPError::InsufficientCorrespondences { .. })
        ));

        for bad_thresh in [-1.0, f64::NAN, f64::INFINITY] {
            let err = solve_pnp_ransac(
                &points_world,
                &points_image,
                &k,
                None,
                PnPMethod::AP3PDefault,
                &RansacParams {
                    threshold: bad_thresh,
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert!(matches!(err, PnPRansacError::InvalidThreshold { .. }));
        }
    }

    #[test]
    fn three_point_solvers_register_a_pose_inside_ransac() -> Result<(), PnPRansacError> {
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
        let params = RansacParams {
            max_iterations: 50,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: false,
            auto_refit: false,
            lo_every: 0,
        };

        for base in [PnPMethod::AP3PDefault, PnPMethod::P3P] {
            let res = solve_pnp_ransac(
                &points_world,
                &points_image,
                &k,
                None,
                base.clone(),
                &params,
            )?;
            assert_eq!(
                res.inliers.len(),
                6,
                "{base:?} should register every inlier"
            );
            // With `refit: false` this is a raw minimal pose; P3P candidates
            // leave `rvec` zero, so it must be set on the way out.
            assert_eq!(res.pose.rvec, SO3F32::from_matrix(&res.pose.rotation).log());
            assert_ne!(res.pose.rvec, Vec3AF32::ZERO);
        }
        Ok(())
    }

    fn rot_zyx(ax: f32, ay: f32, az: f32) -> [[f32; 3]; 3] {
        let (sx, cx) = ax.sin_cos();
        let (sy, cy) = ay.sin_cos();
        let (sz, cz) = az.sin_cos();
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ]
    }

    fn pose_gt() -> ([[f32; 3]; 3], [f32; 3]) {
        (rot_zyx(0.1, -0.15, 0.05), [0.02, -0.01, 1.5])
    }

    fn project_exact(world: &[Vec3AF32], r: &[[f32; 3]; 3], t: &[f32; 3]) -> Vec<Vec2F32> {
        world
            .iter()
            .map(|p| {
                let pc = [
                    r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z + t[0],
                    r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z + t[1],
                    r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z + t[2],
                ];
                Vec2F32::new(800.0 * pc[0] / pc[2] + 640.0, 800.0 * pc[1] / pc[2] + 480.0)
            })
            .collect()
    }

    fn pose_deviation(pose: &PnPResult, r: &[[f32; 3]; 3], t: &[f32; 3]) -> (f32, f32) {
        let est = pose.rotation.to_cols_array();
        let dr = (0..3)
            .flat_map(|row| (0..3).map(move |col| (row, col)))
            .map(|(row, col)| (est[col * 3 + row] - r[row][col]).abs())
            .fold(0.0f32, f32::max);
        let dt = (pose.translation.x - t[0])
            .abs()
            .max((pose.translation.y - t[1]).abs())
            .max((pose.translation.z - t[2]).abs());
        (dr, dt)
    }

    fn scene_non_planar() -> [Vec3AF32; 6] {
        [
            Vec3AF32::new(-0.1, -0.1, 0.0),
            Vec3AF32::new(0.1, -0.1, 0.03),
            Vec3AF32::new(0.1, 0.1, -0.04),
            Vec3AF32::new(-0.1, 0.1, 0.05),
            Vec3AF32::new(0.0, -0.05, -0.06),
            Vec3AF32::new(0.05, 0.0, 0.07),
        ]
    }

    fn scene_coplanar() -> [Vec3AF32; 6] {
        [
            Vec3AF32::new(-0.1, -0.1, 0.0),
            Vec3AF32::new(0.1, -0.1, 0.0),
            Vec3AF32::new(0.1, 0.1, 0.0),
            Vec3AF32::new(-0.1, 0.1, 0.0),
            Vec3AF32::new(0.0, -0.05, 0.0),
            Vec3AF32::new(0.05, 0.0, 0.0),
        ]
    }

    #[test]
    fn ap3p_ransac_scores_every_p3p_root() {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        for seed in 0..16u64 {
            let params = RansacParams {
                max_iterations: 1,
                threshold: 1.0,
                confidence: 0.99,
                random_seed: Some(seed),
                refit: false,
                auto_refit: false,
                lo_every: 0,
            };
            let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            assert_eq!(res.inliers.len(), 6);
            let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
            assert!(dr < 1e-3, "seed {seed}: rotation deviates by {dr}");
            assert!(dt < 1e-3, "seed {seed}: translation deviates by {dt}");
        }
    }

    #[test]
    fn ap3p_ransac_final_pose_is_lm_polished() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        let params = RansacParams {
            max_iterations: 30,
            threshold: 1.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: true,
            auto_refit: false,
            lo_every: 0,
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;

        assert_eq!(res.inliers.len(), 6);
        let rmse = res
            .pose
            .reproj_rmse
            .expect("RANSAC always fills in the inlier RMSE");
        assert!(rmse < 0.01, "refined pose reprojects at {rmse} px");
        assert!(matches!(res.refinement, Refinement::Polished));
        assert!(res.pose.num_iterations.is_some(), "LM did not run");
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3, "refined rotation deviates by {dr}");
        assert!(dt < 1e-3, "refined translation deviates by {dt}");
        Ok(())
    }

    /// The polish radius decides eligibility (#1661 review): AP3P on four
    /// points at the identity pose, the fourth shifted 1.2 px in x, so the
    /// winner has 3 inliers at a 1 px threshold and the fourth lies within
    /// the 1.5 px polish radius. The polish runs and the rescored pose keeps
    /// all four (it was `InsufficientInliers` with a 4-inlier gate on the
    /// winner).
    #[test]
    fn a_three_inlier_winner_is_polished_with_a_fourth_point_in_the_radius(
    ) -> Result<(), PnPRansacError> {
        let world = [
            Vec3AF32::new(1.954_436_5, 1.779_292_3, 5.090_551_4),
            Vec3AF32::new(-0.271_256_7, 0.915_545_2, 3.600_438_8),
            Vec3AF32::new(-0.252_589, 1.643_636_7, 2.371_452_3),
            Vec3AF32::new(-1.827_470_1, 1.276_311_4, 2.467_656),
        ];
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 320.0, 240.0, 1.0]);
        let mut image: Vec<Vec2F32> = world
            .iter()
            .map(|p| Vec2F32::new(800.0 * p.x / p.z + 320.0, 800.0 * p.y / p.z + 240.0))
            .collect();
        image[3].x += 1.2;
        let params = RansacParams {
            max_iterations: 1,
            threshold: 1.0,
            random_seed: Some(4),
            refit: true,
            lo_every: 0,
            ..Default::default()
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;
        assert!(
            matches!(res.refinement, Refinement::Polished),
            "{:?}",
            res.refinement
        );
        assert_eq!(res.inliers.len(), 4);
        Ok(())
    }

    #[test]
    fn an_exact_scene_is_polished() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = &scene_non_planar();
        let image = project_exact(world, &r_gt, &t_gt);
        let k = k_default();
        let params = RansacParams {
            max_iterations: 20,
            random_seed: Some(7),
            ..Default::default()
        };
        let res = solve_pnp_ransac(world, &image, &k, None, PnPMethod::EPnPDefault, &params)?;
        assert!(matches!(res.refinement, Refinement::Polished));
        assert_eq!(res.inliers, [0, 1, 2, 3, 4, 5]);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3 && dt < 1e-3, "drift ({dr}, {dt})");
        Ok(())
    }

    /// The final polish runs LM from the RANSAC pose on a jittered scene: the
    /// result reports [`Refinement::Polished`] and carries LM's iteration count.
    #[test]
    fn epnp_default_final_polish_runs_lm() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let (world, mut image) = refit_scene(&[]);
        for (i, uv) in image.iter_mut().enumerate() {
            let jitter = 0.4 * (((i * 7) % 11) as f32 / 10.0 - 0.5);
            *uv = Vec2F32::new(uv.x + jitter, uv.y - jitter);
        }
        let k = k_default();
        let res = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::EPnPDefault,
            &RansacParams::DEFAULT,
        )?;
        assert!(
            matches!(res.refinement, Refinement::Polished),
            "expected the LM polish, got {:?}",
            res.refinement
        );
        assert!(res.pose.num_iterations.is_some(), "LM did not run");
        assert_eq!(res.inliers.len(), world.len());
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-2 && dt < 1e-2, "deviation ({dr}, {dt})");
        Ok(())
    }

    #[test]
    fn exact_points_are_polished_without_epnp_lm() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world: Vec<Vec3AF32> = (0..27)
            .map(|i| {
                let c = |d: i32| 0.1 * (d - 1) as f32;
                Vec3AF32::new(c(i % 3), c(i / 3 % 3), c(i / 9))
            })
            .collect();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();
        let epnp = PnPMethod::EPnP(EPnPParams {
            refine_lm: None,
            ..Default::default()
        });
        let params = RansacParams {
            random_seed: Some(0),
            ..Default::default()
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, epnp, &params)?;
        assert!(matches!(res.refinement, Refinement::Polished));
        assert_eq!(res.inliers.len(), world.len());
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3, "rotation deviates by {dr}");
        assert!(dt < 1e-3, "translation deviates by {dt}");
        Ok(())
    }

    #[test]
    fn ap3p_ransac_solves_a_coplanar_target() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_coplanar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        let res = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::AP3PDefault,
            &RansacParams {
                max_iterations: 30,
                threshold: 1.0,
                confidence: 0.99,
                random_seed: Some(42),
                refit: true,
                auto_refit: false,
                lo_every: 0,
            },
        )?;
        assert_eq!(res.inliers.len(), 6);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.05, "rotation deviates by {dr}");
        assert!(dt < 0.05, "translation deviates by {dt}");
        Ok(())
    }

    /// Every kernel must handle lens distortion consistently across
    /// hypothesis generation, scoring, refit, and polish.
    #[test]
    fn distortion_is_honoured_consistently_by_every_kernel() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let distortion = PolynomialDistortion {
            k1: -0.35,
            k2: 0.08,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.002,
            p2: -0.001,
        };
        let k = k_default();
        let intr = CameraIntrinsic {
            fx: 800.0,
            fy: 800.0,
            cx: 640.0,
            cy: 480.0,
        };
        let mut world: Vec<Vec3AF32> = (0..24)
            .map(|i| {
                Vec3AF32::new(
                    -0.3 + (i % 4) as f32 * 0.2,
                    -0.25 + ((i / 4) % 3) as f32 * 0.25,
                    if i < 12 { -0.1 } else { 0.1 },
                )
            })
            .collect();
        let mut image: Vec<Vec2F32> = project_exact(&world, &r_gt, &t_gt)
            .into_iter()
            .map(|uv| {
                let (ud, vd) =
                    distort_point_polynomial(f64::from(uv.x), f64::from(uv.y), &intr, &distortion);
                Vec2F32::new(ud as f32, vd as f32)
            })
            .collect();
        // Add 6 gross outliers.
        for j in 0..6 {
            world.push(Vec3AF32::new(0.2 * j as f32, -0.3, 0.2));
            image.push(Vec2F32::new(50.0 + 180.0 * j as f32, 40.0));
        }

        let params = RansacParams {
            max_iterations: 200,
            threshold: 1.0,
            confidence: 0.999,
            random_seed: Some(7),
            refit: true,
            auto_refit: false,
            lo_every: 0,
        };
        for base in [
            PnPMethod::EPnPDefault,
            PnPMethod::AP3PDefault,
            PnPMethod::AP3P(AP3PParams::default()),
            PnPMethod::P3P,
            PnPMethod::SQPnPDefault,
            PnPMethod::SQPnP(SQPnPParams::default()),
        ] {
            let res = solve_pnp_ransac(&world, &image, &k, Some(&distortion), base, &params)?;
            assert_eq!(
                res.inliers.len(),
                24,
                "must recover all 24 distorted inliers"
            );
            let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
            assert!(dr < 1e-2 && dt < 1e-2, "distorted pose error ({dr}, {dt})");
            assert!(res.pose.reproj_rmse.unwrap() < 0.05);
        }
        Ok(())
    }

    /// With 4 points and `refit: false` the result is the SQPnP fit of the one
    /// possible sample, on the undistorted pixels when there is a distortion model.
    #[test]
    fn sqpnp_kernel_fits_the_undistorted_sample() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let distortion = PolynomialDistortion {
            k1: -0.35,
            k2: 0.08,
            p1: 0.002,
            p2: -0.001,
            ..Default::default()
        };
        let k = k_default();
        let intr = CameraIntrinsic {
            fx: 800.0,
            fy: 800.0,
            cx: 640.0,
            cy: 480.0,
        };
        let world = &scene_non_planar()[..4];
        // Noise, so SQPnP and EPnP give different poses.
        let image: Vec<Vec2F32> = project_exact(world, &r_gt, &t_gt)
            .into_iter()
            .zip([[0.4, -0.3], [-0.5, 0.2], [0.3, 0.5], [-0.2, -0.4]])
            .map(|(uv, [du, dv])| Vec2F32::new(uv.x + du, uv.y + dv))
            .collect();
        let distorted: Vec<Vec2F32> = image
            .iter()
            .map(|uv| {
                let (ud, vd) =
                    distort_point_polynomial(f64::from(uv.x), f64::from(uv.y), &intr, &distortion);
                Vec2F32::new(ud as f32, vd as f32)
            })
            .collect();
        let params = RansacParams {
            refit: false,
            ..Default::default()
        };
        let expected = solve_sqpnp(world, &image, &k, None, &SQPnPParams::default())?;
        let epnp = solve_epnp(world, &image, &k, None, &EPnPParams::default())?;
        let max_diff = |a: &PnPResult| {
            let r = a.rotation.to_cols_array();
            let r_expected = expected.rotation.to_cols_array();
            let dr = r.iter().zip(r_expected).map(|(x, y)| (x - y).abs());
            dr.fold((a.translation - expected.translation).length(), f32::max)
        };
        assert!(max_diff(&epnp) > 1e-3, "EPnP must differ from SQPnP here");
        for (points, dist) in [(&image, None), (&distorted, Some(&distortion))] {
            let res = solve_pnp_ransac(world, points, &k, dist, PnPMethod::SQPnPDefault, &params)?;
            let diff = max_diff(&res.pose);
            assert!(diff < 1e-4, "not SQPnP's pose: {diff}");
        }
        Ok(())
    }

    /// AP3P accepts 3 correspondences regardless of `refine`: when `refine` is
    /// true and fewer than 4 inliers exist, refit/polish are skipped cleanly.
    #[test]
    fn ap3p_ransac_accepts_exactly_three_correspondences_with_or_without_refine(
    ) -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let all = scene_non_planar();
        let world = [all[0], all[1], all[2]];
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        for (refit, expected_refinement) in [(false, "skipped"), (true, "insufficient")] {
            let params = RansacParams {
                max_iterations: 5,
                threshold: 1.0,
                confidence: 0.99,
                random_seed: Some(42),
                refit,
                auto_refit: false,
                lo_every: 0,
            };
            let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;
            assert_eq!(res.inliers.len(), 3);
            let rmse = res.pose.reproj_rmse.expect("RMSE is always filled in");
            assert!(rmse < 0.01, "3-point AP3P pose reprojects at {rmse} px");
            match expected_refinement {
                "skipped" => assert!(matches!(res.refinement, Refinement::Skipped)),
                "insufficient" => {
                    assert!(matches!(res.refinement, Refinement::InsufficientInliers))
                }
                _ => unreachable!(),
            }
        }

        // EPnP still demands 4 regardless of `refine`.
        let err = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::EPnPDefault,
            &RansacParams {
                refit: false,
                ..Default::default()
            },
        )
        .expect_err("EPnP needs 4 correspondences");
        assert!(matches!(
            err,
            PnPRansacError::Base(PnPError::InsufficientCorrespondences {
                required: EPNP_MIN_SAMPLE_SIZE,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn solve_pnp_ransac_normalized_recovers_pose() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image_px = project_exact(&world, &r_gt, &t_gt);
        let image_norm: Vec<Vec2F32> = image_px
            .iter()
            .map(|p| Vec2F32::new((p.x - 640.0) / 800.0, (p.y - 480.0) / 800.0))
            .collect();
        let res = solve_pnp_ransac_normalized(
            &world,
            &image_norm,
            PnPMethod::EPnPDefault,
            &RansacParams::DEFAULT_NORMALIZED,
        )?;
        assert_eq!(res.inliers.len(), 6);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3 && dt < 1e-3, "drift ({dr}, {dt})");
        Ok(())
    }

    #[test]
    fn lo_every_runs_and_preserves_accuracy() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let mut world = scene_non_planar().to_vec();
        world.extend(scene_non_planar().map(|p| Vec3AF32::new(1.2 * p.x, 1.2 * p.y, p.z + 0.08)));
        let mut image = project_exact(&world, &r_gt, &t_gt);
        for j in 0..8 {
            world.push(Vec3AF32::new(0.4 + 0.05 * j as f32, -0.4, 1.0));
            image.push(Vec2F32::new(50.0 + 100.0 * j as f32, 30.0));
        }
        let params = RansacParams {
            max_iterations: 200,
            threshold: 4.0,
            confidence: 0.999,
            random_seed: Some(7),
            refit: true,
            auto_refit: false,
            lo_every: 1,
        };
        let res = solve_pnp_ransac(
            &world,
            &image,
            &k_default(),
            None,
            PnPMethod::AP3PDefault,
            &params,
        )?;
        assert_eq!(res.inliers.len(), 12);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-2 && dt < 1e-2, "drift ({dr}, {dt})");
        Ok(())
    }

    /// 150 points seen from [`pose_gt`]: `outliers_in_ten` of every ten
    /// observations are uniform over the image, the rest carry uniform
    /// ±1.8 px noise.
    fn noisy_scene_with_outliers(outliers_in_ten: usize) -> (Vec<Vec3AF32>, Vec<Vec2F32>) {
        let (r_gt, t_gt) = pose_gt();
        let mut lcg = 0x9E37_79B9_u64;
        let mut next = || {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (lcg >> 40) as f32 / (1u64 << 24) as f32
        };
        let world: Vec<Vec3AF32> = (0..150)
            .map(|_| Vec3AF32::new(next() - 0.5, next() - 0.5, 0.3 * next() - 0.15))
            .collect();
        let mut image = project_exact(&world, &r_gt, &t_gt);
        for (i, uv) in image.iter_mut().enumerate() {
            if i % 10 < outliers_in_ten {
                *uv = Vec2F32::new(1280.0 * next(), 960.0 * next());
            } else {
                *uv += Vec2F32::new(3.6 * (next() - 0.5), 3.6 * (next() - 0.5));
            }
        }
        (world, image)
    }

    /// With `refit`, the Huber LM local optimization runs during sampling:
    /// its polished support tightens the adaptive cap, so the run stops
    /// earlier than without it (the final refit does not change the draw
    /// count).
    #[test]
    fn lo_ransac_tightens_the_cap_during_sampling() -> Result<(), PnPRansacError> {
        let (world, image) = noisy_scene_with_outliers(7);
        let params = RansacParams {
            max_iterations: 20_000,
            threshold: 2.0,
            confidence: 0.9999,
            random_seed: Some(3),
            refit: false,
            auto_refit: false,
            lo_every: 0,
        };
        let run = |refit| {
            solve_pnp_ransac(
                &world,
                &image,
                &k_default(),
                None,
                PnPMethod::AP3PDefault,
                &RansacParams { refit, ..params },
            )
        };
        let (plain, polished) = (run(false)?, run(true)?);
        assert!(
            plain.num_iterations > EARLY_LO_START_DRAWS,
            "LO must start during sampling"
        );
        assert!(
            polished.num_iterations < plain.num_iterations,
            "the cap did not see LO ({} vs {} draws)",
            polished.num_iterations,
            plain.num_iterations
        );
        assert!(polished.inliers.len() >= plain.inliers.len());
        Ok(())
    }

    /// Local optimization starts at draw 25: on a scene where the run
    /// without `refit` needs more draws, the polished support of that first
    /// local optimization is enough for the adaptive stop, so the run with
    /// `refit` ends at exactly that draw. With a later start it would end
    /// where the plain run does, or at the later start.
    #[test]
    fn lo_ransac_starts_at_draw_25() -> Result<(), PnPRansacError> {
        let (world, image) = noisy_scene_with_outliers(3);
        for seed in 0..3 {
            let params = RansacParams {
                max_iterations: 20_000,
                threshold: 2.0,
                confidence: 0.99,
                random_seed: Some(seed),
                refit: false,
                auto_refit: false,
                lo_every: 0,
            };
            let run = |refit: bool| {
                solve_pnp_ransac(
                    &world,
                    &image,
                    &k_default(),
                    None,
                    PnPMethod::AP3PDefault,
                    &RansacParams { refit, ..params },
                )
            };
            let (plain, polished) = (run(false)?, run(true)?);
            assert!(
                plain.num_iterations > EARLY_LO_START_DRAWS,
                "seed {seed}: {} draws",
                plain.num_iterations
            );
            assert_eq!(polished.num_iterations, EARLY_LO_START_DRAWS, "seed {seed}");
        }
        Ok(())
    }

    /// Inclusive threshold boundary: a point with exact reprojection error
    /// equal to `threshold` counts as an inlier, and one slightly above does not.
    #[test]
    fn threshold_boundary_is_inclusive() -> Result<(), PnPRansacError> {
        // With R = I, t = (0, 0, 4), world (0, 0, 0) projects to exact (cx, cy) = (640, 480).
        // Shifting by +2.0 px gives exact squared error 4.0 == threshold_sq.
        let k = k_default();
        let world = vec![
            Vec3AF32::new(0.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 0.0, 0.0),
        ];
        let image = vec![
            Vec2F32::new(640.0, 480.0),   // exact error = 0.0
            Vec2F32::new(642.0, 480.0),   // exact error = 2.0 == threshold
            Vec2F32::new(642.001, 480.0), // error > 2.0
        ];
        let problem = pnp_problem(&world, &image, &k, &PnPMethod::EPnPDefault);
        let pose = PnPResult {
            rotation: Mat3AF32::IDENTITY,
            translation: Vec3AF32::new(0.0, 0.0, 4.0),
            rvec: Vec3AF32::ZERO,
            reproj_rmse: None,
            num_iterations: None,
            converged: None,
        };
        let mut ws = Workspace::new(vec![false; world.len()]);
        let score = ReprojectionScorer::new(4.0).score_full(&problem, &pose, &mut ws);
        assert_eq!(score.support, 2);
        assert!(ws.mask[0]);
        assert!(ws.mask[1], "error == threshold must be an inlier");
        assert!(!ws.mask[2], "error > threshold must be an outlier");
        Ok(())
    }

    #[test]
    fn test_pnp_50_percent_inliers_accuracy() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world_inliers = scene_non_planar();
        let image_inliers = project_exact(&world_inliers, &r_gt, &t_gt);

        let mut world = world_inliers.to_vec();
        let mut image = image_inliers.clone();
        for j in 0..6 {
            world.push(Vec3AF32::new(
                0.5 + j as f32 * 0.1,
                -0.5 + j as f32 * 0.1,
                1.0 + j as f32 * 0.1,
            ));
            image.push(Vec2F32::new(
                100.0 + j as f32 * 50.0,
                50.0 + j as f32 * 50.0,
            ));
        }

        let k = k_default();
        let params = RansacParams {
            max_iterations: 200,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(7),
            refit: true,
            auto_refit: false,
            lo_every: 0,
        };

        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;
        assert!(res.inliers.len() >= 6);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.1, "rotation deviates by {dr}");
        assert!(dt < 0.1, "translation deviates by {dt}");
        Ok(())
    }

    #[test]
    fn test_pnp_100_percent_outliers() {
        let world = vec![
            Vec3AF32::new(0.1, 0.1, 1.0),
            Vec3AF32::new(-0.1, 0.1, 1.0),
            Vec3AF32::new(0.1, -0.1, 1.0),
            Vec3AF32::new(-0.1, -0.1, 1.0),
            Vec3AF32::new(0.0, 0.2, 1.0),
            Vec3AF32::new(0.2, 0.0, 1.0),
        ];
        let image = vec![
            Vec2F32::new(900.0, 700.0),
            Vec2F32::new(100.0, 700.0),
            Vec2F32::new(900.0, 100.0),
            Vec2F32::new(100.0, 100.0),
            Vec2F32::new(1100.0, 200.0),
            Vec2F32::new(200.0, 1100.0),
        ];
        let k = k_default();
        let params = RansacParams {
            max_iterations: 50,
            threshold: 1.5,
            confidence: 0.99,
            random_seed: Some(0),
            refit: false,
            auto_refit: false,
            lo_every: 0,
        };

        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params);
        if let Ok(r) = res {
            assert!(r.inliers.len() <= 3);
        }
    }

    #[test]
    fn an_invalid_confidence_is_rejected() {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        for confidence in [0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            let params = RansacParams {
                confidence,
                random_seed: Some(1),
                ..Default::default()
            };
            let result = solve_pnp_ransac(
                &world,
                &image,
                &k_default(),
                None,
                PnPMethod::EPnPDefault,
                &params,
            );
            assert!(
                matches!(result, Err(PnPRansacError::InvalidConfidence { .. })),
                "confidence {confidence} was accepted"
            );
        }
    }

    struct Draws(usize);

    impl Termination for Draws {
        fn done(&self, draws: usize) -> bool {
            draws >= self.0
        }

        fn on_new_best(&mut self, _support: usize, _draws: usize) {}
    }

    impl PnpCap for Draws {}

    fn pnp_problem<'a>(
        world: &'a [Vec3AF32],
        image: &'a [Vec2F32],
        k: &'a Mat3AF32,
        base: &'a PnPMethod,
    ) -> PnpProblem<'a> {
        let (intr_x, intr_y) = intrinsics_as_vectors(k);
        let three_point = is_three_point(base);
        PnpProblem {
            world,
            image,
            image_undistorted: None,
            valid_sampleable: None,
            k,
            cam_intr: CameraIntrinsic {
                fx: f64::from(k.x_axis().x),
                fy: f64::from(k.y_axis().y),
                cx: f64::from(k.z_axis().x),
                cy: f64::from(k.z_axis().y),
            },
            distortion: None,
            base,
            linear_epnp_params: linear_epnp_params(base),
            minimal_sqpnp_params: minimal_sqpnp_params(base),
            sample_reprojection_bound: None,
            sample_size: if three_point {
                THREE_POINT_SAMPLE_SIZE
            } else {
                EPNP_MIN_SAMPLE_SIZE
            },
            intr_x,
            intr_y,
            w_min: Vec::new(),
            i_min: Vec::new(),
            minimal_fits: 0,
            candidates: Vec::new(),
            pinhole: Some(PinholePoints::new(world, image)),
            threshold_sq: 1.0,
            lo_scratch: RefCell::new(RefitScratch::default()),
        }
    }

    #[test]
    fn linear_epnp_keeps_custom_tolerances_and_defers_lm() {
        let base = PnPMethod::EPnP(EPnPParams {
            tol: crate::pnp::NumericTol {
                svd: 1e-8,
                eps: 1e-9,
            },
            refine_lm: Some(LMRefineParams::default()),
        });
        let k = k_default();
        let problem = pnp_problem(&[], &[], &k, &base);
        assert_eq!(problem.linear_epnp_params.tol.svd, 1e-8);
        assert_eq!(problem.linear_epnp_params.tol.eps, 1e-9);
        assert!(problem.linear_epnp_params.refine_lm.is_none());
    }

    #[test]
    fn minimal_sqpnp_keeps_custom_params_and_defers_lm() {
        let base = PnPMethod::SQPnP(SQPnPParams {
            sqp_max_iterations: 1,
            refine_lm: Some(LMRefineParams::default()),
            ..Default::default()
        });
        let k = k_default();
        let problem = pnp_problem(&[], &[], &k, &base);
        assert_eq!(problem.minimal_sqpnp_params.sqp_max_iterations, 1);
        assert!(problem.minimal_sqpnp_params.refine_lm.is_none());
    }

    const REFIT_THRESHOLD_PX: f64 = 1.0;

    fn refit_scene(extra: &[([f32; 3], f32)]) -> (Vec<Vec3AF32>, Vec<Vec2F32>) {
        let (r, t) = pose_gt();
        let mut world: Vec<Vec3AF32> = (0..40)
            .map(|i| {
                Vec3AF32::new(
                    -0.2 + (i % 5) as f32 * 0.1,
                    -0.15 + ((i / 5) % 4) as f32 * 0.1,
                    if i < 20 { -0.05 } else { 0.05 },
                )
            })
            .collect();
        let mut image = project_exact(&world, &r, &t);
        for &(p, dx) in extra {
            let p = Vec3AF32::new(p[0], p[1], p[2]);
            let q = project_exact(&[p], &r, &t)[0];
            world.push(p);
            image.push(Vec2F32::new(q.x + dx, q.y));
        }
        (world, image)
    }

    fn shifted_pose_gt(dx: f32) -> PnPResult {
        let (r, t) = pose_gt();
        PnPResult {
            rotation: Mat3AF32::from_cols(
                Vec3AF32::new(r[0][0], r[1][0], r[2][0]),
                Vec3AF32::new(r[0][1], r[1][1], r[2][1]),
                Vec3AF32::new(r[0][2], r[1][2], r[2][2]),
            ),
            translation: Vec3AF32::new(t[0] + dx, t[1], t[2]),
            rvec: Vec3AF32::ZERO,
            reproj_rmse: None,
            num_iterations: None,
            converged: None,
        }
    }

    #[test]
    fn near_indices_preserve_order_and_inclusive_cutoff() {
        let (world, mut image) = refit_scene(&[]);
        image[1].x = f32::NAN;
        let k = k_default();
        let mut problem = pnp_problem(&world, &image, &k, &PnPMethod::AP3PDefault);
        let pose = shifted_pose_gt(0.0);
        for threshold_sq in [0.0, 1.0, f64::MAX] {
            problem.threshold_sq = threshold_sq;
            let mut residuals = vec![0.0; world.len()];
            problem.scaled_residuals(&pose, &mut residuals);
            for bound in [0.0, residuals[2], 2.25] {
                let mut indices = Vec::new();
                assert!(problem.try_collect_near(&pose, bound, &mut indices));
                let expected: Vec<_> = (0..world.len())
                    .filter(|&i| residuals[i] <= bound)
                    .collect();
                assert_eq!(indices, expected);
            }
        }
    }

    #[test]
    fn epnp_sample_bound_requires_pinhole_epnp_and_positive_threshold() {
        assert_eq!(epnp_sample_bound(true, false, 2.5), Some(100.0));
        assert_eq!(epnp_sample_bound(false, false, 2.5), None);
        assert_eq!(epnp_sample_bound(true, true, 2.5), None);
        assert_eq!(epnp_sample_bound(true, false, 0.0), None);
    }

    #[test]
    fn pinhole_epnp_model_check_rejects_large_sample_residuals() {
        let (world, image) = refit_scene(&[]);
        let k = k_default();
        let mut problem = pnp_problem(&world, &image, &k, &PnPMethod::EPnPDefault);
        let sample = [0, 1, 6, 20];
        let inaccurate = shifted_pose_gt(0.02);
        assert!(problem.check_model(&sample, &inaccurate));

        problem.sample_reprojection_bound = epnp_sample_bound(true, false, 1.0);
        assert!(problem.check_model(&sample, &shifted_pose_gt(0.001)));
        assert!(!problem.check_model(&sample, &inaccurate));
    }

    fn pnp_mask(problem: &PnpProblem<'_>, pose: &PnPResult) -> (Vec<bool>, usize) {
        let mut ws = Workspace::new(vec![false; problem.world.len()]);
        let s = ReprojectionScorer::new(REFIT_THRESHOLD_PX * REFIT_THRESHOLD_PX)
            .score_full(problem, pose, &mut ws);
        (ws.mask, s.support)
    }

    /// Both routes of `ReprojectionScorer::score_full`, the coordinate arrays
    /// (`pinhole: Some`) and the per-point loop (`pinhole: None`, taken when
    /// no SIMD kernel runs), decide every point as `squared_error` does: at a
    /// threshold equal to a point's own error and one float below it, and for
    /// behind-camera and non-finite points.
    #[test]
    fn score_full_routes_decide_like_squared_error() {
        let (mut world, mut image) = refit_scene(&[]);
        // Sub-pixel offsets, so that the errors differ from point to point.
        for (i, uv) in image.iter_mut().enumerate() {
            uv.x += 0.37 * (i % 7) as f32 - 1.1;
            uv.y -= 0.23 * (i % 5) as f32;
        }
        // Behind the camera (t.z = 1.5), then a non-finite world and image point.
        world.push(Vec3AF32::new(0.0, 0.0, -2.0));
        image.push(Vec2F32::new(640.0, 480.0));
        world.push(Vec3AF32::new(f32::NAN, 0.0, 0.0));
        image.push(Vec2F32::new(640.0, 480.0));
        world.push(Vec3AF32::new(0.0, 0.0, 0.0));
        image.push(Vec2F32::new(f32::INFINITY, 480.0));
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let arrays = pnp_problem(&world, &image, &k, &base);
        let mut per_point = pnp_problem(&world, &image, &k, &base);
        per_point.pinhole = None;
        let pose = shifted_pose_gt(0.0);
        let n = world.len();
        assert!((n - 3..n).all(|i| arrays.squared_error(&pose, i).is_none()));

        let mut thresholds = vec![0.0, 1.0, 1e6];
        for i in 0..n - 3 {
            let e = arrays.squared_error(&pose, i).expect("finite, in front");
            thresholds.extend([f64::from(e), f64::from(e.next_down())]);
        }
        for thr in thresholds {
            let expected: Vec<bool> = (0..n)
                .map(|j| {
                    arrays
                        .squared_error(&pose, j)
                        .is_some_and(|e| f64::from(e) <= thr)
                })
                .collect();
            for (route, problem) in [("arrays", &arrays), ("per point", &per_point)] {
                let mut ws = Workspace::new(vec![false; n]);
                let s = ReprojectionScorer::new(thr).score_full(problem, &pose, &mut ws);
                assert_eq!(ws.mask, expected, "{route}, threshold {thr}");
                assert_eq!(s.support, expected.iter().filter(|&&b| b).count());
            }
        }
    }

    fn run_pnp_refit(
        world: &[Vec3AF32],
        image: &[Vec2F32],
        incumbent: &PnPResult,
    ) -> (Incumbent<PnPResult, InlierCount>, Refinement) {
        run_pnp_refit_with(world, image, incumbent, EPNP_MIN_SAMPLE_SIZE)
    }

    fn run_pnp_refit_with(
        world: &[Vec3AF32],
        image: &[Vec2F32],
        incumbent: &PnPResult,
        min_support: usize,
    ) -> (Incumbent<PnPResult, InlierCount>, Refinement) {
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(world, image, &k, &base);
        let n = world.len();
        let mut scorer = ReprojectionScorer::new(REFIT_THRESHOLD_PX * REFIT_THRESHOLD_PX);
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let s = scorer.score_full(&problem, incumbent, &mut ws);
        assert!(best.consider(incumbent, s, &mut ws.mask, Ties::Strict));
        let mut termination = Draws(1);
        let mut rng = engine::run_rng(Some(0));
        let mut schedule = PnpSchedule {
            refit: true,
            lo_every: 0,
            min_support,
            accepted_since_lo: 0,
            best_updated_this_draw: false,
            refinement: Refinement::Skipped,
            scratch: RefitScratch::default(),
            refresh: false,
            polish: pnp_polish(),
        };
        let mut stage = StageContext {
            problem: &problem,
            scorer: &mut scorer,
            termination: &mut termination,
            best: &mut best,
            ws: &mut ws,
            rng: &mut rng,
            draws: 1,
            improved: false,
        };
        schedule.final_fit(&mut stage);
        (best, schedule.refinement)
    }

    const INCUMBENT_SHIFT_M: f32 = 0.001_125;
    const POINT_A: ([f32; 3], f32) = ([0.05, 0.05, 0.0], 1.4);
    const POINT_B: ([f32; 3], f32) = ([-0.05, -0.1, 0.0], -0.7);

    /// The polish of a shifted incumbent is returned with its own mask and
    /// lies closer to the ground truth.
    #[test]
    fn pnp_polish_returns_its_own_pose_and_mask() {
        let (world, image) = refit_scene(&[POINT_A, POINT_B]);
        let incumbent = shifted_pose_gt(INCUMBENT_SHIFT_M);
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(&world, &image, &k, &base);

        let (best, refinement) = run_pnp_refit(&world, &image, &incumbent);
        assert!(matches!(refinement, Refinement::Polished));
        let pose = best.model.expect("the polished pose is returned");
        let (mask, support) = pnp_mask(&problem, &pose);
        assert_eq!(best.inliers, mask);
        assert_eq!(best.score.support, support);
        let (r_gt, t_gt) = pose_gt();
        let (_, dt_before) = pose_deviation(&incumbent, &r_gt, &t_gt);
        let (_, dt_after) = pose_deviation(&pose, &r_gt, &t_gt);
        assert!(dt_after < dt_before, "{dt_after} vs {dt_before}");
    }

    /// A polish that keeps fewer inliers than the minimum support is
    /// discarded: the incumbent and its mask are returned, and the result
    /// reports [`Refinement::RejectedWorse`].
    #[test]
    fn pnp_polish_below_the_minimum_support_is_rejected() {
        let (world, image) = refit_scene(&[POINT_A]);
        let incumbent = shifted_pose_gt(INCUMBENT_SHIFT_M);
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(&world, &image, &k, &base);
        let (before, support_before) = pnp_mask(&problem, &incumbent);

        // At its own minimum support the incumbent's polish drops the
        // borderline point A and is rejected.
        let (best, refinement) = run_pnp_refit_with(&world, &image, &incumbent, support_before);
        assert!(
            matches!(refinement, Refinement::RejectedWorse),
            "{refinement:?}"
        );
        assert_eq!(best.inliers, before);
        assert_eq!(best.score.support, support_before);
        // With the default minimum it is returned, one inlier fewer.
        let (best, refinement) = run_pnp_refit(&world, &image, &incumbent);
        assert!(matches!(refinement, Refinement::Polished));
        assert!(best.score.support < support_before);
    }

    /// On a coplanar scene, where linear EPnP degrades, the LM polish of a
    /// shifted incumbent preserves support, improves accuracy and reports
    /// `Refinement::Polished` with a consistent mask.
    #[test]
    fn pnp_polish_on_a_coplanar_scene_preserves_support() {
        // Coplanar points at z = 0: the LM polish starting from the shifted
        // pose recovers the ground-truth pose with full support.
        let (r, t) = pose_gt();
        let mut world = Vec::with_capacity(20);
        for iy in 0..4 {
            for ix in 0..5 {
                world.push(Vec3AF32::new(
                    -0.25 + ix as f32 * 0.125,
                    -0.20 + iy as f32 * 0.133,
                    0.0,
                ));
            }
        }
        let image = project_exact(&world, &r, &t);
        let incumbent = shifted_pose_gt(0.0005);
        let k = k_default();
        let base = PnPMethod::EPnP(EPnPParams {
            refine_lm: None,
            ..Default::default()
        });
        let problem = pnp_problem(&world, &image, &k, &base);
        let n = world.len();
        let mut scorer = ReprojectionScorer::new(REFIT_THRESHOLD_PX * REFIT_THRESHOLD_PX);
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let s_before = scorer.score_full(&problem, &incumbent, &mut ws);
        assert_eq!(s_before.support, n);
        assert!(best.consider(&incumbent, s_before, &mut ws.mask, Ties::Strict));

        let mut termination = Draws(1);
        let mut rng = engine::run_rng(Some(0));
        let mut schedule = PnpSchedule {
            refit: true,
            lo_every: 0,
            min_support: EPNP_MIN_SAMPLE_SIZE,
            accepted_since_lo: 0,
            best_updated_this_draw: false,
            refinement: Refinement::Skipped,
            scratch: RefitScratch::default(),
            refresh: false,
            polish: pnp_polish(),
        };
        let mut stage = StageContext {
            problem: &problem,
            scorer: &mut scorer,
            termination: &mut termination,
            best: &mut best,
            ws: &mut ws,
            rng: &mut rng,
            draws: 1,
            improved: false,
        };
        schedule.final_fit(&mut stage);

        assert!(
            matches!(schedule.refinement, Refinement::Polished),
            "expected Refinement::Polished, got {:?}",
            schedule.refinement
        );
        let pose = best.model.expect("polished pose");
        let (mask, support) = pnp_mask(&problem, &pose);
        assert_eq!(support, n);
        assert_eq!(best.inliers, mask);
        assert_eq!(best.score.support, support);
        let (dr, dt) = pose_deviation(&pose, &r, &t);
        assert!(dr < 1e-3 && dt < 1e-3, "drift ({dr}, {dt})");
    }

    /// The distorted twin of `pnp_polish_runs_when_refit_rejected_and_preserves_support`:
    /// with a distortion model the polish must run the distortion-aware LM
    /// (the analytic solver has no distortion model) and still recover the
    /// pose on coplanar points where the linear refit fails.
    #[test]
    fn pnp_polish_with_distortion_recovers_a_coplanar_pose() {
        let (r, t) = pose_gt();
        let mut world = Vec::with_capacity(20);
        for iy in 0..4 {
            for ix in 0..5 {
                world.push(Vec3AF32::new(
                    -0.25 + ix as f32 * 0.125,
                    -0.20 + iy as f32 * 0.133,
                    0.0,
                ));
            }
        }
        let undistorted = project_exact(&world, &r, &t);
        let distortion = PolynomialDistortion {
            k1: -0.35,
            k2: 0.08,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.002,
            p2: -0.001,
        };
        let k = k_default();
        let base = PnPMethod::EPnP(EPnPParams {
            refine_lm: None,
            ..Default::default()
        });
        let mut problem = pnp_problem(&world, &undistorted, &k, &base);
        let image: Vec<Vec2F32> = undistorted
            .iter()
            .map(|uv| {
                let (u, v) = distort_point_polynomial(
                    f64::from(uv.x),
                    f64::from(uv.y),
                    &problem.cam_intr,
                    &distortion,
                );
                Vec2F32::new(u as f32, v as f32)
            })
            .collect();
        problem.image = &image;
        problem.image_undistorted = Some(undistorted.clone());
        problem.distortion = Some(&distortion);
        // Distorted scoring goes through the per-point path, as in `solve_pnp_ransac`.
        problem.pinhole = None;

        let incumbent = shifted_pose_gt(0.0005);
        let n = world.len();
        let mut scorer = ReprojectionScorer::new(REFIT_THRESHOLD_PX * REFIT_THRESHOLD_PX);
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let s_before = scorer.score_full(&problem, &incumbent, &mut ws);
        assert_eq!(s_before.support, n);
        assert!(best.consider(&incumbent, s_before, &mut ws.mask, Ties::Strict));

        let mut termination = Draws(1);
        let mut rng = engine::run_rng(Some(0));
        let mut schedule = PnpSchedule {
            refit: true,
            lo_every: 0,
            min_support: EPNP_MIN_SAMPLE_SIZE,
            accepted_since_lo: 0,
            best_updated_this_draw: false,
            refinement: Refinement::Skipped,
            scratch: RefitScratch::default(),
            refresh: false,
            polish: pnp_polish(),
        };
        let mut stage = StageContext {
            problem: &problem,
            scorer: &mut scorer,
            termination: &mut termination,
            best: &mut best,
            ws: &mut ws,
            rng: &mut rng,
            draws: 1,
            improved: false,
        };
        schedule.final_fit(&mut stage);

        assert!(
            matches!(schedule.refinement, Refinement::Polished),
            "expected Refinement::Polished, got {:?}",
            schedule.refinement
        );
        let pose = best.model.expect("polished pose");
        assert_eq!(best.score.support, n);
        let (dr, dt) = pose_deviation(&pose, &r, &t);
        assert!(dr < 1e-3 && dt < 1e-3, "drift ({dr}, {dt})");
    }

    /// Keeping `threshold_sq` in `f64` preserves exact comparisons near
    /// boundaries where `f32` rounding would otherwise include an outlier.
    #[test]
    fn threshold_sq_keeps_f64_precision_near_boundary() {
        let k = k_default();
        let world = vec![Vec3AF32::new(0.0, 0.0, 0.0); 2];
        let image = vec![
            Vec2F32::new(640.0, 480.0), // exact error = 0.0
            Vec2F32::new(642.0, 480.0), // exact error = 2.0 (sq = 4.0)
        ];
        let problem = pnp_problem(&world, &image, &k, &PnPMethod::EPnPDefault);
        let pose = PnPResult {
            rotation: Mat3AF32::IDENTITY,
            translation: Vec3AF32::new(0.0, 0.0, 4.0),
            rvec: Vec3AF32::ZERO,
            reproj_rmse: None,
            num_iterations: None,
            converged: None,
        };
        let mut ws = Workspace::new(vec![false; 2]);
        let below = 1.999_999_99_f64;
        assert_eq!(
            (below * below) as f32,
            4.0_f32,
            "f32 truncation would round up to 4.0"
        );
        let score_below =
            ReprojectionScorer::new(below * below).score_full(&problem, &pose, &mut ws);
        assert_eq!(score_below.support, 1);
        assert!(!ws.mask[1], "2.0 px error must fail threshold 1.99999999");

        let score_exact = ReprojectionScorer::new(2.0 * 2.0).score_full(&problem, &pose, &mut ws);
        assert_eq!(score_exact.support, 2);
        assert!(ws.mask[1], "2.0 px error must pass threshold 2.0");
    }

    /// Non-finite inputs (all-NaN world/image or non-finite K) must return an
    /// error immediately without invoking EPnP SVD on NaN matrices.
    #[test]
    fn non_finite_inputs_fail_fast_without_hanging() {
        let k = k_default();
        let nan_world = vec![Vec3AF32::new(f32::NAN, f32::NAN, f32::NAN); 6];
        let ok_image = vec![Vec2F32::new(640.0, 480.0); 6];
        let params = RansacParams {
            max_iterations: 5,
            refit: false,
            ..Default::default()
        };
        for base in [
            PnPMethod::EPnPDefault,
            PnPMethod::AP3PDefault,
            PnPMethod::P3P,
        ] {
            let err = solve_pnp_ransac(&nan_world, &ok_image, &k, None, base.clone(), &params)
                .unwrap_err();
            assert!(matches!(
                err,
                PnPRansacError::Base(PnPError::InvalidInput(_))
            ));

            let ok_world = scene_non_planar();
            let nan_image = vec![Vec2F32::new(f32::NAN, 480.0); 6];
            let err = solve_pnp_ransac(&ok_world, &nan_image, &k, None, base.clone(), &params)
                .unwrap_err();
            assert!(matches!(
                err,
                PnPRansacError::Base(PnPError::InvalidInput(_))
            ));
        }

        // Non-finite world/image points (including +Inf z with cx = cy = 0)
        // must evaluate to `None` in `squared_error` on both pinhole and
        // distorted paths without redundant per-point input checks.
        let bad_world = [
            Vec3AF32::new(f32::NAN, 0.0, 1.0),
            Vec3AF32::new(f32::INFINITY, 0.0, 1.0),
            Vec3AF32::new(0.0, 0.0, f32::INFINITY),
            Vec3AF32::new(0.0, 0.0, 1.0),
        ];
        let bad_image = [
            Vec2F32::new(0.0, 0.0),
            Vec2F32::new(0.0, 0.0),
            Vec2F32::new(0.0, 0.0),
            Vec2F32::new(f32::INFINITY, 0.0),
        ];
        let pose_id = PnPResult {
            rotation: Mat3AF32::IDENTITY,
            translation: Vec3AF32::new(0.0, 0.0, 1.0),
            rvec: Vec3AF32::ZERO,
            reproj_rmse: None,
            num_iterations: None,
            converged: None,
        };
        let eye = Mat3AF32::IDENTITY;
        let base_epnp = PnPMethod::EPnPDefault;
        let pinhole_prob = pnp_problem(&bad_world, &bad_image, &eye, &base_epnp);
        let dist = PolynomialDistortion {
            k1: -0.2,
            k2: 0.05,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let mut dist_prob = pnp_problem(&bad_world, &bad_image, &eye, &base_epnp);
        dist_prob.distortion = Some(&dist);
        for i in 0..bad_world.len() {
            assert!(
                pinhole_prob.squared_error(&pose_id, i).is_none(),
                "pinhole squared_error must reject non-finite entry {i}"
            );
            assert!(
                dist_prob.squared_error(&pose_id, i).is_none(),
                "distorted squared_error must reject non-finite entry {i}"
            );
        }

        // Non-finite intrinsics matrix is rejected immediately.
        let mut bad_k = k.to_cols_array();
        bad_k[0] = f32::NAN;
        let bad_k = Mat3AF32::from_cols_array(&bad_k);
        let ok_world = scene_non_planar();
        let err = solve_pnp_ransac(
            &ok_world,
            &ok_image,
            &bad_k,
            None,
            PnPMethod::EPnPDefault,
            &params,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            PnPRansacError::Base(PnPError::InvalidInput(_))
        ));

        // Mixed finite + NaN observations still recover the pose from finite points.
        let (r_gt, t_gt) = pose_gt();
        let mut world = scene_non_planar().to_vec();
        let mut image = project_exact(&world, &r_gt, &t_gt);
        for _ in 0..4 {
            world.push(Vec3AF32::new(f32::NAN, 0.0, 1.0));
            image.push(Vec2F32::new(640.0, 480.0));
        }
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::EPnPDefault, &params)
            .expect("mixed finite + NaN must still recover pose");
        assert_eq!(res.inliers.len(), 6);
        assert!(res.inliers.iter().all(|&i| i < 6));
        assert_ne!(res.termination_reason, TerminationReason::FullSupport);
    }

    /// When some distorted observations fail up-front undistortion, sampling
    /// draws only from valid observations and `AdaptiveCap` does not report
    /// `FullSupport` unless all `n` observations are inliers.
    #[test]
    fn failed_undistortion_points_do_not_break_recovery_or_termination(
    ) -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let distortion = PolynomialDistortion {
            k1: -0.35,
            k2: 0.08,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let k = k_default();
        let intr = CameraIntrinsic {
            fx: 800.0,
            fy: 800.0,
            cx: 640.0,
            cy: 480.0,
        };
        let mut world: Vec<Vec3AF32> = (0..12)
            .map(|i| {
                Vec3AF32::new(
                    -0.25 + (i % 4) as f32 * 0.16,
                    -0.2 + ((i / 4) % 3) as f32 * 0.2,
                    if i < 6 { -0.08 } else { 0.08 },
                )
            })
            .collect();
        let mut image: Vec<Vec2F32> = project_exact(&world, &r_gt, &t_gt)
            .into_iter()
            .map(|uv| {
                let (ud, vd) =
                    distort_point_polynomial(f64::from(uv.x), f64::from(uv.y), &intr, &distortion);
                Vec2F32::new(ud as f32, vd as f32)
            })
            .collect();
        // Append extreme far-off-axis outliers whose polynomial undistortion fails to converge.
        for j in 0..8 {
            world.push(Vec3AF32::new(0.1 * j as f32, 0.2, 0.5));
            image.push(Vec2F32::new(1.0e7 + j as f32 * 100.0, 1.0e7));
        }
        assert!(
            undistort_point_polynomial(image[12], &intr, &distortion).is_none(),
            "test expects extreme outlier pixel to fail undistortion"
        );

        let res = solve_pnp_ransac(
            &world,
            &image,
            &k,
            Some(&distortion),
            PnPMethod::EPnPDefault,
            &RansacParams {
                max_iterations: 100,
                threshold: 1.0,
                confidence: 0.999,
                random_seed: Some(7),
                refit: true,
                auto_refit: false,
                lo_every: 0,
            },
        )?;
        assert_eq!(res.inliers.len(), 12);
        assert_eq!(res.termination_reason, TerminationReason::ConfidenceReached);
        Ok(())
    }

    /// Periodic LO (`lo_every: 1`) must fire during sampling even when final
    /// refinement is disabled (`refit: false`), improving an incumbent whose
    /// inlier set admits a higher-support refit.
    #[test]
    fn periodic_lo_fires_when_refit_is_false() {
        // 40 exact points + 4 points with -0.7 px offset: under the shifted
        // incumbent (+0.6 px), all 40 base points are inliers (0.6 <= 1.0)
        // while the 4 extra points are outliers (1.3 > 1.0). Periodic LO fits
        // the 40 base points, recovers ground truth, and brings all 4 extra
        // points inside the 1.0 px threshold (40 -> 44).
        let extra = [
            ([-0.05, -0.1, 0.0], -0.7),
            ([0.05, -0.1, 0.0], -0.7),
            ([-0.05, 0.1, 0.0], -0.7),
            ([0.05, 0.1, 0.0], -0.7),
        ];
        let (world, image) = refit_scene(&extra);
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(&world, &image, &k, &base);
        let n = world.len();
        let mut scorer = ReprojectionScorer::new(REFIT_THRESHOLD_PX * REFIT_THRESHOLD_PX);
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let worse = shifted_pose_gt(INCUMBENT_SHIFT_M);
        let s_worse = scorer.score_full(&problem, &worse, &mut ws);
        let (_, s_gt) = pnp_mask(&problem, &shifted_pose_gt(0.0));
        assert_eq!(s_worse.support, 40);
        assert_eq!(s_gt, 44);
        assert!(best.consider(&worse, s_worse, &mut ws.mask, Ties::Strict));

        let mut termination = Draws(1);
        let mut rng = engine::run_rng(Some(0));
        let mut schedule = PnpSchedule {
            refit: false,
            lo_every: 1,
            min_support: EPNP_MIN_SAMPLE_SIZE,
            accepted_since_lo: 0,
            best_updated_this_draw: false,
            refinement: Refinement::Skipped,
            scratch: RefitScratch::default(),
            refresh: false,
            polish: pnp_polish(),
        };
        <PnpSchedule as Schedule<PnpProblem<'_>, ReprojectionScorer, Draws, rand::rngs::StdRng>>::on_raw_accept(
            &mut schedule,
        );
        let mut stage = StageContext {
            problem: &problem,
            scorer: &mut scorer,
            termination: &mut termination,
            best: &mut best,
            ws: &mut ws,
            rng: &mut rng,
            draws: 1,
            improved: false,
        };
        schedule.after_draw(&mut stage);
        assert!(stage.improved, "periodic LO must fire and improve support");
        assert!(stage.best.score.support > s_worse.support);
        schedule.final_fit(&mut stage);
        assert!(matches!(schedule.refinement, Refinement::Skipped));
    }

    #[test]
    fn solve_pnp_ransac_result_describes_its_pose() -> Result<(), PnPRansacError> {
        let (mut world, mut image) = refit_scene(&[]);
        let mut state: u64 = 0x504E_5052;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        for q in image.iter_mut() {
            *q = Vec2F32::new(q.x + (uniform() - 0.5) * 1.6, q.y + (uniform() - 0.5) * 1.6);
        }
        for j in 0..10 {
            world.push(Vec3AF32::new(-0.2 + j as f32 * 0.04, 0.1, 0.0));
            image.push(Vec2F32::new(uniform() * 1280.0, uniform() * 960.0));
        }
        let k = k_default();
        let params = RansacParams {
            max_iterations: 200,
            threshold: REFIT_THRESHOLD_PX,
            confidence: 0.99,
            random_seed: Some(3),
            refit: true,
            auto_refit: false,
            lo_every: 0,
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::EPnPDefault, &params)?;
        assert!(matches!(res.refinement, Refinement::Polished));

        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(&world, &image, &k, &base);
        let (mask, _) = pnp_mask(&problem, &res.pose);
        let expected: Vec<usize> = (0..world.len()).filter(|&i| mask[i]).collect();
        assert_eq!(res.inliers, expected);
        assert_eq!(res.inlier_mask, mask);
        let sum: f32 = res
            .inliers
            .iter()
            .filter_map(|&i| problem.squared_error(&res.pose, i))
            .sum();
        let rmse = (sum / res.inliers.len() as f32).sqrt();
        assert_eq!(res.pose.reproj_rmse, Some(rmse));
        Ok(())
    }

    /// `refit_scene`'s 40 exact projections with every fourth one replaced
    /// by a far-off outlier: enough draws that RNG plumbing changes would show.
    fn grid_scene_with_outliers() -> (Vec<Vec3AF32>, Vec<Vec2F32>) {
        let (world, mut image) = refit_scene(&[]);
        for (j, p) in image.iter_mut().enumerate().step_by(4) {
            *p = Vec2F32::new(100.0 + 37.0 * j as f32, 900.0 - 23.0 * j as f32);
        }
        (world, image)
    }

    fn assert_same_result(a: &PnPRansacResult, b: &PnPRansacResult) {
        assert_eq!(
            a.pose.rotation.to_cols_array().map(f32::to_bits),
            b.pose.rotation.to_cols_array().map(f32::to_bits)
        );
        assert_eq!(
            a.pose.translation.to_array().map(f32::to_bits),
            b.pose.translation.to_array().map(f32::to_bits)
        );
        assert_eq!(a.inlier_mask, b.inlier_mask);
        assert_eq!(a.num_iterations, b.num_iterations);
        assert_eq!(a.termination_reason, b.termination_reason);
    }

    #[test]
    fn with_rng_matches_seeded_solve_pnp_ransac() -> Result<(), PnPRansacError> {
        let (world, image) = grid_scene_with_outliers();
        let k = k_default();
        let normalized: Vec<Vec2F32> = image
            .iter()
            .map(|p| Vec2F32::new((p.x - 640.0) / 800.0, (p.y - 480.0) / 800.0))
            .collect();
        for method in [
            PnPMethod::EPnPDefault,
            PnPMethod::AP3PDefault,
            PnPMethod::P3P,
            PnPMethod::SQPnPDefault,
        ] {
            for seed in 0..4u64 {
                let params = RansacParams {
                    random_seed: Some(seed),
                    ..RansacParams::DEFAULT
                };
                let seeded = solve_pnp_ransac(&world, &image, &k, None, method.clone(), &params)?;
                let mut rng = StdRng::seed_from_u64(seed);
                let injected = solve_pnp_ransac_with_rng(
                    &world,
                    &image,
                    &k,
                    None,
                    method.clone(),
                    &params,
                    &mut rng,
                )?;
                assert_same_result(&seeded, &injected);

                let params_n = RansacParams {
                    random_seed: Some(seed),
                    ..RansacParams::DEFAULT_NORMALIZED
                };
                let seeded =
                    solve_pnp_ransac_normalized(&world, &normalized, method.clone(), &params_n)?;
                let mut rng = StdRng::seed_from_u64(seed);
                let injected = solve_pnp_ransac_normalized_with_rng(
                    &world,
                    &normalized,
                    method.clone(),
                    &params_n,
                    &mut rng,
                )?;
                assert_same_result(&seeded, &injected);
            }
        }
        Ok(())
    }

    #[test]
    fn with_rng_ignores_random_seed() -> Result<(), PnPRansacError> {
        let (world, image) = grid_scene_with_outliers();
        let params = RansacParams {
            random_seed: None,
            ..RansacParams::DEFAULT
        };
        let run = || {
            solve_pnp_ransac_with_rng(
                &world,
                &image,
                &k_default(),
                None,
                PnPMethod::EPnPDefault,
                &params,
                &mut StdRng::seed_from_u64(7),
            )
        };
        assert_same_result(&run()?, &run()?);
        Ok(())
    }

    #[test]
    fn with_rng_accepts_other_rng() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let (world, image) = grid_scene_with_outliers();
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let res = solve_pnp_ransac_with_rng(
            &world,
            &image,
            &k_default(),
            None,
            PnPMethod::AP3PDefault,
            &RansacParams::DEFAULT,
            &mut rng,
        )?;
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3 && dt < 1e-3, "pose deviates by ({dr}, {dt})");
        assert_eq!(res.inliers.len(), 30);
        assert_ne!(
            rng.0, 0x9E37_79B9_7F4A_7C15,
            "the injected RNG was not used"
        );
        Ok(())
    }

    /// A scene whose sampleable observations are not contiguous: 12 exact
    /// inliers, non-finite world points at 1 and 5, a true inlier at 8 whose
    /// distorted pixel lies where undistortion fails (normalized radius about
    /// 1.8), an extreme outlier at 12 that also fails undistortion, and a
    /// sampleable gross outlier at 16. Returns
    /// `(world, image, k, distortion, valid indices)`.
    fn filtered_scene() -> (
        Vec<Vec3AF32>,
        Vec<Vec2F32>,
        Mat3AF32,
        PolynomialDistortion,
        Vec<usize>,
    ) {
        let (r, t) = pose_gt();
        let distortion = PolynomialDistortion {
            k1: -0.35,
            k2: 0.08,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let intr = CameraIntrinsic {
            fx: 800.0,
            fy: 800.0,
            cx: 640.0,
            cy: 480.0,
        };
        let distort = |uv: Vec2F32| {
            let (u, v) =
                distort_point_polynomial(f64::from(uv.x), f64::from(uv.y), &intr, &distortion);
            Vec2F32::new(u as f32, v as f32)
        };
        let good: Vec<Vec3AF32> = (0..12)
            .map(|i| {
                Vec3AF32::new(
                    -0.25 + (i % 4) as f32 * 0.16,
                    -0.2 + ((i / 4) % 3) as f32 * 0.2,
                    if i < 6 { -0.08 } else { 0.08 },
                )
            })
            .collect();
        // World point R^T (p - t) of the camera-frame point p = z (x, 0.1, 1),
        // for the first normalized x in [1.5, 2.5) whose distorted pixel the
        // inverse iteration cannot undistort.
        let world_of = |x: f32| {
            let z = 1.5_f32;
            let pc = [x * z - t[0], 0.1 * z - t[1], z - t[2]];
            Vec3AF32::new(
                r[0][0] * pc[0] + r[1][0] * pc[1] + r[2][0] * pc[2],
                r[0][1] * pc[0] + r[1][1] * pc[1] + r[2][1] * pc[2],
                r[0][2] * pc[0] + r[1][2] * pc[1] + r[2][2] * pc[2],
            )
        };
        let fold = (0..100)
            .map(|step| world_of(1.5 + step as f32 * 0.01))
            .find(|&p| {
                let pixel = distort(project_exact(&[p], &r, &t)[0]);
                undistort_point_polynomial(pixel, &intr, &distortion).is_none()
            })
            .expect("a radius in [1.5, 2.5) fails undistortion");
        let nan = Vec3AF32::new(f32::NAN, 0.0, 1.0);
        let mut world = Vec::new();
        let mut image = Vec::new();
        let mut next_good = good.iter();
        for index in 0..17 {
            match index {
                1 | 5 => {
                    world.push(nan);
                    image.push(Vec2F32::new(320.0, 240.0));
                }
                8 => {
                    world.push(fold);
                    image.push(distort(project_exact(&[fold], &r, &t)[0]));
                }
                12 => {
                    world.push(Vec3AF32::new(0.1, 0.2, 0.5));
                    image.push(Vec2F32::new(1.0e7, 1.0e7));
                }
                16 => {
                    world.push(Vec3AF32::new(0.1, -0.1, 0.0));
                    image.push(Vec2F32::new(100.0, 900.0));
                }
                _ => {
                    let &p = next_good.next().unwrap();
                    world.push(p);
                    image.push(distort(project_exact(&[p], &r, &t)[0]));
                }
            }
        }
        let valid = (0..17).filter(|i| ![1, 5, 8, 12].contains(i)).collect();
        (world, image, k_default(), distortion, valid)
    }

    /// Records every sample a sampler draws.
    struct Probe {
        rng: StdRng,
        population: usize,
        sample_size: usize,
        draws: usize,
    }

    impl RunWith<StdRng> for Probe {
        type Output = Vec<Vec<usize>>;

        fn run<S: MinimalSampler<StdRng>>(mut self, mut sampler: S) -> Self::Output {
            (0..self.draws)
                .map(|_| {
                    let mut out = vec![0; self.sample_size];
                    sampler.sample(&mut self.rng, self.population, 0, &mut out);
                    out
                })
                .collect()
        }
    }

    fn assert_same_pnp(
        a: &Result<PnPRansacResult, PnPRansacError>,
        b: &Result<PnPRansacResult, PnPRansacError>,
        what: &str,
    ) {
        match (a, b) {
            (Ok(a), Ok(b)) => {
                let (pa, pb) = (&a.pose, &b.pose);
                let bits = |m: &Mat3AF32| m.to_cols_array().map(f32::to_bits);
                assert_eq!(bits(&pa.rotation), bits(&pb.rotation), "{what}: rotation");
                let v = |x: &Vec3AF32| [x.x, x.y, x.z].map(f32::to_bits);
                assert_eq!(
                    v(&pa.translation),
                    v(&pb.translation),
                    "{what}: translation"
                );
                assert_eq!(v(&pa.rvec), v(&pb.rvec), "{what}: rvec");
                assert_eq!(
                    pa.reproj_rmse.map(f32::to_bits),
                    pb.reproj_rmse.map(f32::to_bits),
                    "{what}: rmse"
                );
                assert_eq!(
                    pa.num_iterations, pb.num_iterations,
                    "{what}: pose iterations"
                );
                assert_eq!(pa.converged, pb.converged, "{what}: converged");
                assert_eq!(a.inliers, b.inliers, "{what}: inliers");
                assert_eq!(a.inlier_mask, b.inlier_mask, "{what}: mask");
                assert_eq!(a.num_iterations, b.num_iterations, "{what}: iterations");
                assert_eq!(
                    format!("{:?}", a.refinement),
                    format!("{:?}", b.refinement),
                    "{what}: refinement"
                );
                assert_eq!(
                    format!("{:?}", a.termination_reason),
                    format!("{:?}", b.termination_reason),
                    "{what}: reason"
                );
            }
            (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{what}"),
            _ => panic!("{what}: {a:?} vs {b:?}"),
        }
    }

    #[test]
    fn guided_default_matches_base_pnp() {
        let (world, image, k, distortion, _) = filtered_scene();
        let guidance = Guidance::default();
        for method in [
            PnPMethod::AP3PDefault,
            PnPMethod::EPnPDefault,
            PnPMethod::SQPnPDefault,
        ] {
            for distortion in [Some(&distortion), None] {
                for seed in 0..3 {
                    let params = RansacParams {
                        random_seed: Some(seed),
                        threshold: 1.0,
                        ..RansacParams::DEFAULT
                    };
                    assert_same_pnp(
                        &solve_pnp_ransac(&world, &image, &k, distortion, method.clone(), &params),
                        &solve_pnp_ransac_guided(
                            &world,
                            &image,
                            &k,
                            distortion,
                            method.clone(),
                            &params,
                            &guidance,
                        ),
                        &format!("{method:?} distorted={} seed={seed}", distortion.is_some()),
                    );
                }
            }
        }
        let normalized: Vec<Vec2F32> = image
            .iter()
            .map(|uv| Vec2F32::new((uv.x - 640.0) / 800.0, (uv.y - 480.0) / 800.0))
            .collect();
        let params = RansacParams::DEFAULT_NORMALIZED;
        assert_same_pnp(
            &solve_pnp_ransac_normalized(&world, &normalized, PnPMethod::EPnPDefault, &params),
            &solve_pnp_ransac_normalized_guided(
                &world,
                &normalized,
                PnPMethod::EPnPDefault,
                &params,
                &guidance,
            ),
            "normalized",
        );
    }

    #[test]
    fn pnp_scores_require_explicit_prosac() {
        let (world, image, k, distortion, _) = filtered_scene();
        let scores = vec![1.0; world.len()];
        let guidance = Guidance {
            scores: Some(Scores::HigherIsBetter(&scores)),
            ..Guidance::default()
        };
        let result = solve_pnp_ransac_guided(
            &world,
            &image,
            &k,
            Some(&distortion),
            PnPMethod::AP3PDefault,
            &RansacParams::DEFAULT,
            &guidance,
        );
        assert!(matches!(
            result,
            Err(PnPRansacError::Guidance(GuidanceError::UnexpectedScores))
        ));
    }

    #[test]
    fn invalid_guidance_precedes_distortion_filtering() {
        let (mut world, image, k, distortion, _) = filtered_scene();
        world.fill(Vec3AF32::from_array([f32::NAN; 3]));
        let guidance = Guidance {
            sampling: Sampling::Prosac(ProsacParams::DEFAULT),
            scores: Some(Scores::LowerIsBetter(&[])),
        };
        let result = solve_pnp_ransac_guided(
            &world,
            &image,
            &k,
            Some(&distortion),
            PnPMethod::AP3PDefault,
            &RansacParams::DEFAULT,
            &guidance,
        );
        assert!(matches!(
            result,
            Err(PnPRansacError::Guidance(
                GuidanceError::ScoresLengthMismatch { .. }
            ))
        ));
    }

    #[test]
    fn prosac_on_a_filtered_scene_samples_only_valid_indices() {
        let (world, image, k, distortion, valid) = filtered_scene();
        let intr = CameraIntrinsic {
            fx: 800.0,
            fy: 800.0,
            cx: 640.0,
            cy: 480.0,
        };
        assert!(!vec3_is_finite(world[1]) && !vec3_is_finite(world[5]));
        assert!(undistort_point_polynomial(image[8], &intr, &distortion).is_none());
        assert!(undistort_point_polynomial(image[12], &intr, &distortion).is_none());
        for &index in &valid {
            assert!(
                undistort_point_polynomial(image[index], &intr, &distortion).is_some(),
                "{index}"
            );
        }
        // The invalid observations rank best; the valid ones follow in an
        // order whose first four are not collinear (the scene's rows are), so
        // PROSAC's first prefix is not degenerate.
        let valid_order = [0, 9, 4, 13, 6, 15, 2, 11, 3, 14, 7, 10, 16];
        let mut scores = vec![0.0; world.len()];
        for (rank, &index) in valid_order.iter().enumerate() {
            scores[index] = rank as f64 + 1.0;
        }
        let (r_gt, _) = pose_gt();
        for lambda in [0.0, 0.5, 1.0] {
            let guidance = Guidance {
                sampling: Sampling::Prosac(ProsacParams {
                    uniform_fraction: lambda,
                    ..ProsacParams::DEFAULT
                }),
                scores: Some(Scores::LowerIsBetter(&scores)),
            };
            let plan = SamplerPlan::new(&guidance, world.len(), 4, Some(&valid)).unwrap();
            let samples = plan.run(
                ValidIndexSampler {
                    valid_indices: Some(valid.clone()),
                },
                Probe {
                    rng: StdRng::seed_from_u64(5),
                    population: world.len(),
                    sample_size: 4,
                    draws: 300,
                },
            );
            for sample in &samples {
                assert!(sample.iter().all(|i| valid.contains(i)), "{sample:?}");
                let mut distinct = sample.clone();
                distinct.sort();
                distinct.dedup();
                assert_eq!(distinct.len(), 4, "{sample:?}");
            }

            let params = RansacParams {
                threshold: 1.0,
                random_seed: Some(3),
                ..RansacParams::DEFAULT
            };
            let res = solve_pnp_ransac_guided(
                &world,
                &image,
                &k,
                Some(&distortion),
                PnPMethod::EPnPDefault,
                &params,
                &guidance,
            )
            .unwrap();
            let rot = res.pose.rotation;
            for (i, row) in r_gt.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    assert!((rot.col(j)[i] - value).abs() < 1e-3, "lambda {lambda}");
                }
            }
            assert!(res.inlier_mask[8], "the fold-over inlier is scored");
            let valid_support = valid.iter().filter(|&&i| res.inlier_mask[i]).count();
            assert!(valid_support < valid.len(), "the gross outlier stays out");
        }
    }

    #[test]
    fn guided_rng_replays_seeded_prosac() -> Result<(), PnPRansacError> {
        let (world, image) = grid_scene_with_outliers();
        let k = k_default();
        let normalized: Vec<_> = image
            .iter()
            .map(|p| Vec2F32::new((p.x - 640.0) / 800.0, (p.y - 480.0) / 800.0))
            .collect();
        let g = Guidance {
            sampling: Sampling::Prosac(ProsacParams::DEFAULT),
            scores: None,
        };
        let rng = || StdRng::seed_from_u64(7);
        let params = RansacParams {
            random_seed: Some(7),
            ..RansacParams::DEFAULT
        };
        let method = PnPMethod::P3P;
        let seeded =
            solve_pnp_ransac_guided(&world, &image, &k, None, method.clone(), &params, &g)?;
        let replay = solve_pnp_ransac_guided_with_rng(
            &world,
            &image,
            &k,
            None,
            method.clone(),
            &params,
            &g,
            &mut rng(),
        )?;
        assert_same_result(&seeded, &replay);
        let params = RansacParams {
            random_seed: Some(7),
            ..RansacParams::DEFAULT_NORMALIZED
        };
        let seeded =
            solve_pnp_ransac_normalized_guided(&world, &normalized, method.clone(), &params, &g)?;
        let replay = solve_pnp_ransac_normalized_guided_with_rng(
            &world,
            &normalized,
            method,
            &params,
            &g,
            &mut rng(),
        )?;
        assert_same_result(&seeded, &replay);
        Ok(())
    }

    #[test]
    fn presorted_prosac_keeps_original_indices_after_filtering() {
        let (world, image, k, distortion, _) = filtered_scene();
        let scores: Vec<_> = (0..world.len()).map(|i| i as f64).collect();
        let solve = |scores| {
            solve_pnp_ransac_guided(
                &world,
                &image,
                &k,
                Some(&distortion),
                PnPMethod::P3P,
                &RansacParams {
                    threshold: 1.0,
                    random_seed: Some(3),
                    ..RansacParams::DEFAULT
                },
                &Guidance {
                    sampling: Sampling::Prosac(ProsacParams::DEFAULT),
                    scores,
                },
            )
        };
        let ordered = solve(None);
        assert!(ordered.is_ok(), "{ordered:?}");
        let mut supplied = StdRng::seed_from_u64(3);
        let replay = solve_pnp_ransac_guided_with_rng(
            &world,
            &image,
            &k,
            Some(&distortion),
            PnPMethod::P3P,
            &RansacParams {
                threshold: 1.0,
                random_seed: Some(50),
                ..RansacParams::DEFAULT
            },
            &Guidance {
                sampling: Sampling::Prosac(ProsacParams::DEFAULT),
                scores: None,
            },
            &mut supplied,
        );
        assert_same_pnp(&ordered, &replay, "filtered P3P with caller RNG");
        assert_ne!(
            rand::Rng::next_u64(&mut supplied),
            rand::Rng::next_u64(&mut StdRng::seed_from_u64(3))
        );
        assert_same_pnp(
            &ordered,
            &solve(Some(Scores::LowerIsBetter(&scores))),
            "presorted P3P",
        );
    }

    #[test]
    fn pnp_termination_takes_lambda_from_the_plan() {
        let scores = vec![0.0; 28];
        let valid: Vec<usize> = (0..20).collect();
        let params = RansacParams {
            max_iterations: 10_000,
            confidence: 0.9999,
            ..RansacParams::DEFAULT
        };
        for (lambda, stop) in [(0.0, 19), (0.25, 88), (1.0, 19)] {
            let guidance = Guidance {
                sampling: Sampling::Prosac(ProsacParams {
                    uniform_fraction: lambda,
                    ..ProsacParams::DEFAULT
                }),
                scores: Some(Scores::LowerIsBetter(&scores)),
            };
            let plan = SamplerPlan::new(&guidance, 28, 3, Some(&valid)).unwrap();
            let mut termination = pnp_termination(&params, 28, 20, 3, &plan);
            termination.on_valid_best(17, 15, 1);
            assert!(
                !termination.done(stop - 1) && termination.done(stop),
                "lambda {lambda}"
            );
            let mut full = pnp_termination(&params, 28, 20, 3, &plan);
            full.on_valid_best(20, 20, 1);
            assert!(full.done(1));
            assert_eq!(full.reason(1), TerminationReason::ConfidenceReached);
        }
    }

    #[test]
    fn prosac_with_num_valid_equal_to_m() {
        let (r, t) = pose_gt();
        let good = [
            Vec3AF32::new(0.1, 0.05, 0.0),
            Vec3AF32::new(-0.1, 0.08, 0.05),
            Vec3AF32::new(0.02, -0.12, -0.04),
        ];
        let mut world = Vec::new();
        let mut image = Vec::new();
        for index in 0..8 {
            if index % 3 == 0 && index / 3 < 3 {
                let p = good[index / 3];
                world.push(p);
                image.push(project_exact(&[p], &r, &t)[0]);
            } else {
                world.push(Vec3AF32::new(f32::NAN, 0.0, 1.0));
                image.push(Vec2F32::new(320.0, 240.0));
            }
        }
        let scores: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let guidance = Guidance {
            sampling: Sampling::Prosac(ProsacParams::DEFAULT),
            scores: Some(Scores::LowerIsBetter(&scores)),
        };
        let res = solve_pnp_ransac_guided(
            &world,
            &image,
            &k_default(),
            None,
            PnPMethod::AP3PDefault,
            &RansacParams::DEFAULT,
            &guidance,
        );
        assert!(
            matches!(res, Ok(_) | Err(PnPRansacError::InsufficientInliers { .. })),
            "{res:?}"
        );
    }
}
