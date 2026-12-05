//! RANSAC-based robust wrapper for PnP solvers.

use super::ap3p::solve_ap3p_multi;
use super::ops::{intrinsics_as_vectors, project_sq_error, vec2_is_finite, vec3_is_finite};
use super::refine::refine_pose_lm;
use super::refine_analytic::{refine_pose_lm_analytic, refine_pose_lm_analytic_supports};
use super::reprojection::{f32_bound_at_most, score_pinhole, PinholePoints};
use super::{solve_pnp, PnPMethod};
use super::{EPnPParams, LMRefineParams, PnPError, PnPResult};
use crate::ransac::engine::{
    self, AdaptiveCap, Components, Incumbent, InlierCount, MinimalSampler, NoVerifier,
    PointResidual, Problem, Schedule, Score, Scorer, SprtVerifier, StageContext, Termination,
    TerminationReason, Ties, Workspace,
};
use crate::ransac::sprt::SPRTConfig;
use crate::ransac::{is_valid_confidence, sample_distinct_indices};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use kornia_imgproc::calibration::{
    distortion::{
        distort_point_polynomial, undistort_normalized_point_iter, PolynomialDistortion,
        TermCriteria,
    },
    CameraIntrinsic,
};
use rand::Rng;
use thiserror::Error;

/// Exact minimal sample size for AP3P.
const AP3P_SAMPLE_SIZE: usize = 3;
/// Minimal sample size for EPnP. Against 5-point samples under the same
/// defaults it recovers as many or more synthetic poses (15%–90% inliers and
/// planar scenes) in as many or fewer draws, since an all-inlier sample is
/// likelier, and on real data stays within 0.006 recall for 13–33% less time.
const EPNP_MIN_SAMPLE_SIZE: usize = 4;
/// Fewest inliers required for non-minimal EPnP refit and 6-DOF LM polish.
const REFIT_MIN_INLIERS: usize = 4;

/// Maximum Levenberg–Marquardt iterations for the final incumbent polish.
const POLISH_MAX_ITERATIONS: usize = 20;
/// Cost-change convergence tolerance for the final incumbent polish.
const POLISH_COST_TOLERANCE: f32 = 1e-6;
/// The pinhole polish keeps a last step below the cost tolerance only if it
/// does not raise the cost (see [`refine_pose_lm_analytic`]).
const POLISH_MONOTONE: bool = true;

/// Termination criteria when undistorting image points up front.
const UNDISTORT_CRITERIA: TermCriteria = TermCriteria {
    max_iter: 20,
    eps: 1e-2,
};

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
}

/// Which pose survives when the non-minimal refit has been attempted.
///
/// A successful refit is passed to `offer`, which scores it on every observation at the run's
/// threshold and installs it, with its own inlier set, only if it does not lose support against
/// the pose RANSAC already selected. Ties go to the refit, since with equal support the
/// non-minimal fit uses more data.
fn keep_better_of(
    refit: Result<PnPResult, PnPError>,
    method: PnPMethod,
    offer: impl FnOnce(&PnPResult) -> bool,
) -> Refinement {
    match refit {
        Ok(pose) => {
            if offer(&pose) {
                Refinement::Applied(method)
            } else {
                log::debug!(
                    "RANSAC refit scored fewer inliers than the minimal-sample pose; keeping the latter"
                );
                Refinement::RejectedWorse
            }
        }
        Err(e) => {
            log::debug!(
                "RANSAC refit on the consensus set failed ({e}); keeping the best minimal-sample pose"
            );
            Refinement::Failed
        }
    }
}

/// Parameters for RANSAC over PnP.
///
/// Shared defaults for both Rust and Python: 1000 iterations, 4.0 px inclusive
/// threshold (or 0.01 in normalized coordinates via [`Self::DEFAULT_NORMALIZED`]),
/// 0.9999 confidence, deterministic seed `Some(0)` (pass `None` for randomness),
/// refinement on, no periodic LO (`lo_every = 0`), SPRT off.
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
    /// Whether to refit the pose on the consensus inliers (linear EPnP, then
    /// Levenberg–Marquardt from that pose) and, unless that refit was kept with
    /// LM on an unchanged inlier set, polish the incumbent with LM. Set to `false` (together with the
    /// default `lo_every: 0`) to return the raw minimal-sample pose (e.g. when
    /// the caller owns downstream refinement). Does not disable periodic LO
    /// when `lo_every > 0`.
    pub refit: bool,
    /// Run a local-optimisation non-minimal refit every `lo_every` *accepted*
    /// minimal-sample hypotheses (`0` disables periodic LO).
    pub lo_every: u32,
    /// Optional SPRT configuration to enable Wald's Sequential Probability
    /// Ratio Test for early hypothesis rejection. `None` (default) scores
    /// exhaustively. SPRT can also reject good poses at low inlier ratios;
    /// see [`SPRTConfig::epsilon`].
    pub sprt: Option<SPRTConfig>,
}

impl RansacParams {
    /// Canonical pixel-space defaults shared by Rust and Python.
    pub const DEFAULT: Self = Self {
        max_iterations: DEFAULT_MAX_ITERATIONS,
        threshold: DEFAULT_THRESHOLD_PX,
        confidence: DEFAULT_CONFIDENCE,
        random_seed: Some(0),
        refit: true,
        lo_every: 0,
        sprt: None,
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
    /// `RansacParams::refit` was `true`, but the consensus had fewer than 4
    /// inliers (e.g. 3-point AP3P), so non-minimal refit and LM polish could not run.
    InsufficientInliers,
    /// The consensus set was refit with this method and kept (possibly followed
    /// by incumbent-based LM polish on the updated inlier set).
    Applied(PnPMethod),
    /// The non-minimal EPnP refit failed or lost support (e.g. on coplanar
    /// points), and incumbent-based LM polish refined the RANSAC pose directly.
    Polished,
    /// The refit ran but scored fewer inliers, and LM polish did not replace the pose.
    RejectedWorse,
    /// The refit errored, and LM polish did not replace the pose.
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
/// - **Minimal sample size:** 3 for AP3P (scoring every algebraic root that
///   passes cheirality), 4 for EPnP.
/// - **Camera model consistency:** When `distortion` is `Some`, image points
///   are undistorted once up front for minimal hypothesis generation (so both
///   AP3P and EPnP generate undistorted hypotheses), while scoring, SPRT,
///   refinement, and `reproj_rmse` evaluate exact distorted reprojection error
///   against the observed `image` pixels. When `distortion` is `None`, scoring
///   runs the pinhole projection directly with zero overhead.
/// - **Scoring:** Inclusive Euclidean reprojection error `error <= params.threshold`
///   in pixels (`sq_error <= threshold²`); points behind the camera (`z <= 0`)
///   are always outliers. Objective is inlier count (higher is better).
/// - **Stopping:** Exact adaptive without-replacement bound in `f64` at
///   `params.confidence`, stopping immediately at full support or once
///   `params.max_iterations` draws are reached.
/// - **Local optimization:** When `params.lo_every > 0`, refits on the
///   incumbent's inliers every `lo_every` accepted minimal hypotheses (strict
///   improvement only).
/// - **Final refinement (`params.refit`):** When the consensus has at least 4
///   inliers, refits the pose on them: linear EPnP on their undistorted
///   pixels, then Levenberg–Marquardt from that pose over every raw inlier
///   (skipped only when `base` is `PnPMethod::EPnP` with `refine_lm: None`).
///   The refit is kept only if it does not lose support (ties go to the
///   refit). When the refit is rejected, fails (EPnP on coplanar points), ran
///   without LM, or changed the inlier set, LM then polishes the incumbent over its inliers
///   (20 iterations). Without distortion both LM steps use
///   [`refine_pose_lm_analytic`] (closed-form Jacobian, no allocation); with
///   distortion they use [`refine_pose_lm`], which models it. The polished
///   pose is rescored on all observations and installed only if it does not
///   lose inlier support; the returned [`PnPRansacResult::inliers`],
///   [`PnPRansacResult::inlier_mask`], and `pose.reproj_rmse` always describe
///   the returned pose. For 3-point AP3P with fewer than 4 inliers, refinement
///   is skipped cleanly ([`Refinement::InsufficientInliers`]).
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `image` - Pixel observations of `world`, one per point.
/// * `k` - Pinhole intrinsics matrix.
/// * `distortion` - Optional polynomial lens distortion model.
/// * `base` - Kernel for minimal samples (`PnPMethod::EPnP*` or `PnPMethod::AP3P*`).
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
/// `k`, fewer than the minimal sample count (3 for AP3P, 4 for EPnP) of total
/// or finite/undistortable correspondences, or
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
    solve_pnp_ransac_impl(world, image, k, distortion, base, params)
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
/// * `base` - Kernel for minimal samples (`PnPMethod::EPnP*` or `PnPMethod::AP3P*`).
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
    solve_pnp_ransac_impl(
        world,
        normalized_image,
        &Mat3AF32::IDENTITY,
        None,
        base,
        params,
    )
}

fn solve_pnp_ransac_impl(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    base: PnPMethod,
    params: &RansacParams,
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

    let is_ap3p = matches!(base, PnPMethod::AP3P(_) | PnPMethod::AP3PDefault);
    let sample_size = if is_ap3p {
        AP3P_SAMPLE_SIZE
    } else {
        EPNP_MIN_SAMPLE_SIZE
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

    let (intr_x, intr_y) = intrinsics_as_vectors(k);
    let cam_intr = CameraIntrinsic {
        fx: f64::from(k.x_axis().x),
        fy: f64::from(k.y_axis().y),
        cx: f64::from(k.z_axis().x),
        cy: f64::from(k.z_axis().y),
    };

    // Undistort once up front when distortion is supplied so minimal solvers
    // (AP3P and EPnP) generate hypotheses in ideal-pinhole space while scoring
    // and refinement evaluate exact distorted pixels. Also filter out any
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

    // Minimal EPnP solves skip inner LM (minimal 4-point samples are exact and
    // refit/polish handle LM on the consensus set).
    let minimal_epnp_params = match &base {
        PnPMethod::EPnP(p) => EPnPParams {
            refine_lm: None,
            ..p.clone()
        },
        _ => EPnPParams::default(),
    };

    let mut rng = engine::run_rng(params.random_seed);
    let mut problem = PnpProblem {
        world,
        image,
        image_undistorted,
        valid_sampleable,
        k,
        cam_intr,
        distortion,
        base: &base,
        minimal_epnp_params,
        is_ap3p,
        sample_size,
        intr_x,
        intr_y,
        w_min: Vec::with_capacity(sample_size),
        i_min: Vec::with_capacity(sample_size),
        minimal_fits: 0,
        candidates: Vec::new(),
        // Only the aarch64 NEON kernel reads the coordinate arrays; other targets
        // score from `world` and `image` directly.
        pinhole: (cfg!(target_arch = "aarch64") && distortion.is_none())
            .then(|| PinholePoints::new(world, image)),
    };

    let threshold_sq = threshold * threshold;
    let scorer = ReprojectionScorer::new(threshold_sq);
    let termination =
        PnpTermination::new(params.max_iterations, n, num_valid, sample_size, confidence);
    let schedule = PnpSchedule {
        refit: params.refit,
        lo_every: params.lo_every,
        min_support: min_correspondences,
        accepted_since_lo: 0,
        best_updated_this_draw: false,
        refinement: Refinement::Skipped,
        scratch: RefitScratch::default(),
    };
    let mut parts = Components {
        sampler: ValidIndexSampler { valid_indices },
        verifier: NoVerifier,
        scorer,
        schedule,
        termination,
    };
    let mut best = Incumbent::new(vec![false; n]);
    let mut ws = Workspace::new(vec![false; n]);
    let (draws, termination_reason, refinement) = match params.sprt.filter(SPRTConfig::is_valid) {
        Some(sprt) => {
            let verifier = SprtVerifier::new(sprt, threshold_sq, n, sample_size, 0);
            let mut parts = parts.with_verifier(verifier);
            let (draws, reason) =
                engine::run(&mut problem, &mut parts, &mut best, &mut ws, &mut rng);
            (draws, reason, parts.schedule.refinement)
        }
        None => {
            let (draws, reason) =
                engine::run(&mut problem, &mut parts, &mut best, &mut ws, &mut rng);
            (draws, reason, parts.schedule.refinement)
        }
    };

    let best_inliers: Vec<usize> = best
        .inliers
        .iter()
        .enumerate()
        .filter_map(|(i, &keep)| keep.then_some(i))
        .collect();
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

    Ok(PnPRansacResult {
        pose: final_pose,
        inliers: best_inliers,
        inlier_mask: best.inliers,
        refinement,
        num_iterations: draws,
        termination_reason,
    })
}

/// Invert `distort_point_polynomial` for one pixel using
/// [`undistort_normalized_point_iter`], returning the undistorted pixel
/// coordinate or `None` if inversion fails to converge to a finite preimage.
fn undistort_point_polynomial(
    uv: Vec2F32,
    intr: &CameraIntrinsic,
    dist: &PolynomialDistortion,
) -> Option<Vec2F32> {
    if intr.fx.abs() < 1e-12 || intr.fy.abs() < 1e-12 {
        return None;
    }
    let u = f64::from(uv.x);
    let v = f64::from(uv.y);
    let x0 = (u - intr.cx) / intr.fx;
    let y0 = (v - intr.cy) / intr.fy;
    if !(x0.is_finite() && y0.is_finite()) {
        return None;
    }
    let res = undistort_normalized_point_iter(x0, y0, u, v, intr, dist, UNDISTORT_CRITERIA);
    if !res.converged {
        return None;
    }
    let u_undist = intr.fx * res.x + intr.cx;
    let v_undist = intr.fy * res.y + intr.cy;
    if u_undist.is_finite() && v_undist.is_finite() {
        Some(Vec2F32::new(u_undist as f32, v_undist as f32))
    } else {
        None
    }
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
    #[inline]
    fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]) {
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
    fn new(
        max_draws: usize,
        total_population: usize,
        num_valid: usize,
        sample_size: usize,
        confidence: f64,
    ) -> Self {
        Self {
            cap: AdaptiveCap::new(max_draws, num_valid, sample_size, confidence),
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
    minimal_epnp_params: EPnPParams,
    is_ap3p: bool,
    sample_size: usize,
    intr_x: Vec3AF32,
    intr_y: Vec3AF32,
    /// The current minimal sample.
    w_min: Vec<Vec3AF32>,
    i_min: Vec<Vec2F32>,
    /// Minimal fits so far.
    minimal_fits: usize,
    /// Its poses: up to four for AP3P, one for EPnP.
    candidates: Vec<PnPResult>,
    /// The correspondences as coordinate arrays for [`score_pinhole`], when
    /// there is no distortion model.
    pinhole: Option<PinholePoints>,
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
    /// The incumbent's inlier mask before the final refit.
    pre_refit_mask: Vec<bool>,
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
    /// buffers, returning `(pose, method_reported, ran_lm)`.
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
    ) -> (Result<PnPResult, PnPError>, PnPMethod, bool) {
        let refit_method = match self.base {
            PnPMethod::EPnP(_) => self.base.clone(),
            _ => PnPMethod::EPnP(EPnPParams {
                refine_lm: Some(LMRefineParams::default()),
                ..Default::default()
            }),
        };
        self.collect_inliers_into(mask, scratch);
        let (linear_params, refit_lm) = match &refit_method {
            PnPMethod::EPnP(p) => (
                EPnPParams {
                    refine_lm: None,
                    ..p.clone()
                },
                p.refine_lm.clone(),
            ),
            _ => (EPnPParams::default(), None),
        };
        let ran_lm = refit_lm.is_some();
        // Linear EPnP needs undistorted pixels: with a distortion model only the
        // inliers whose up-front undistortion succeeded, otherwise every inlier.
        let (linear_world, linear_image) = if self.image_undistorted.is_some() {
            (&scratch.w_undist, &scratch.i_undist)
        } else {
            (&scratch.w_all, &scratch.i_obs)
        };
        let refit_result = if linear_world.len() < REFIT_MIN_INLIERS {
            Err(PnPError::InsufficientCorrespondences {
                required: REFIT_MIN_INLIERS,
                actual: linear_world.len(),
            })
        } else {
            solve_pnp(
                linear_world,
                linear_image,
                self.k,
                None,
                PnPMethod::EPnP(linear_params),
            )
            .and_then(|pose| match &refit_lm {
                None => Ok(pose),
                // Pinhole: the closed-form-Jacobian solver, unless the requested
                // robust kernel is one it does not implement.
                Some(lm) if self.distortion.is_none() && refine_pose_lm_analytic_supports(lm) => {
                    refine_pose_lm_analytic(
                        &scratch.w_all,
                        &scratch.i_obs,
                        self.k,
                        &pose.rotation,
                        &pose.translation,
                        lm,
                        POLISH_MONOTONE,
                    )
                }
                Some(lm) => refine_pose_lm(
                    &scratch.w_all,
                    &scratch.i_obs,
                    self.k,
                    &pose.rotation,
                    &pose.translation,
                    self.distortion,
                    lm,
                ),
            })
        };
        (refit_result, refit_method, ran_lm)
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

    fn fit_minimal(&mut self, sample: &[usize]) {
        self.minimal_fits += 1;
        self.w_min.clear();
        self.i_min.clear();
        let pinhole = self.image_undistorted.as_deref().unwrap_or(self.image);
        for &idx in sample {
            self.w_min.push(self.world[idx]);
            self.i_min.push(pinhole[idx]);
        }
        self.candidates.clear();
        if self.is_ap3p {
            match solve_ap3p_multi(&self.w_min, &self.i_min, self.k) {
                Ok(roots) => self.candidates = roots,
                Err(_e) => log::debug!("AP3P failed on minimal set at fit {}", self.minimal_fits),
            }
        } else {
            match solve_pnp(
                &self.w_min,
                &self.i_min,
                self.k,
                None,
                PnPMethod::EPnP(self.minimal_epnp_params.clone()),
            ) {
                Ok(pose) => self.candidates.push(pose),
                Err(_e) => log::debug!("EPnP failed on minimal set at fit {}", self.minimal_fits),
            }
        }
    }

    #[inline]
    fn candidates(&self) -> &[PnPResult] {
        &self.candidates
    }

    #[inline]
    fn check_model(&self, sample: &[usize], pose: &PnPResult) -> bool {
        let finite = pose.rotation.is_finite() && vec3_is_finite(pose.translation);
        let passed = finite
            && sample_all_positive_depths(&pose.rotation, &pose.translation, self.world, sample);
        if !passed {
            log::debug!("Cheirality check failed on fit {}", self.minimal_fits);
        }
        passed
    }
}

impl PointResidual for PnpProblem<'_> {
    #[inline]
    fn residual(&self, pose: &PnPResult, index: usize) -> f64 {
        self.squared_error(pose, index).unwrap_or(f32::INFINITY) as f64
    }
}

/// Counts inclusive inliers, `squared_error <= threshold_sq`, keeping
/// `threshold_sq` in `f64` so values near exact boundaries do not suffer `f32`
/// rounding drift.
struct ReprojectionScorer {
    threshold_sq: f64,
    /// `threshold_sq` as the largest `f32` with the same decisions.
    bound: f32,
}

impl ReprojectionScorer {
    /// Inclusive inliers at squared threshold `threshold_sq` (not NaN).
    fn new(threshold_sq: f64) -> Self {
        Self {
            threshold_sq,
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
        _bound: Option<&Score<InlierCount>>,
        ws: &mut Workspace,
    ) -> Option<Score<InlierCount>> {
        if !ws.residuals_complete {
            return Some(self.score_full(problem, pose, ws));
        }
        let mut count = 0;
        for (is_inlier, &squared_error) in ws.mask.iter_mut().zip(&ws.residuals) {
            *is_inlier = squared_error.is_finite() && squared_error <= self.threshold_sq;
            count += *is_inlier as usize;
        }
        Some(Score {
            objective: InlierCount(count),
            support: count,
        })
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
            None => {
                let mut count = 0;
                for (index, is_inlier) in ws.mask.iter_mut().enumerate() {
                    *is_inlier = problem
                        .squared_error(pose, index)
                        .is_some_and(|sq| sq.is_finite() && f64::from(sq) <= self.threshold_sq);
                    count += *is_inlier as usize;
                }
                count
            }
        };
        Score {
            objective: InlierCount(count),
            support: count,
        }
    }
}

/// PnP schedule: optional periodic LO every `lo_every` accepted hypotheses
/// (running the same non-minimal EPnP+LM refit over the incumbent inliers with
/// reused scratch buffers), followed by a guarded non-minimal EPnP refit and
/// guarded incumbent-based LM polish.
struct PnpSchedule {
    refit: bool,
    lo_every: u32,
    min_support: usize,
    accepted_since_lo: u32,
    best_updated_this_draw: bool,
    refinement: Refinement,
    scratch: RefitScratch,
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
            let (refit, _, _) = stage
                .problem
                .run_nonminimal_refit(&stage.best.inliers, &mut self.scratch);
            if let Ok(pose) = refit {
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
        if stage.best.score.support < REFIT_MIN_INLIERS {
            self.refinement = Refinement::InsufficientInliers;
            return;
        }

        // 1. Guarded non-minimal EPnP refit over all inliers (ties to the refit).
        self.scratch.pre_refit_mask.clone_from(&stage.best.inliers);
        let (refit, refit_method_reported, refit_ran_lm) = stage
            .problem
            .run_nonminimal_refit(&stage.best.inliers, &mut self.scratch);
        self.refinement = keep_better_of(refit, refit_method_reported, |pose| {
            stage.consider_derived(pose, Ties::AcceptTies)
        });

        // 2. Incumbent-based LM polish over the incumbent's own inliers.
        //    Skip only when the refit just ran LM on the exact same inlier set.
        let refit_applied = matches!(self.refinement, Refinement::Applied(_));
        let mask_unchanged = refit_applied && stage.best.inliers == self.scratch.pre_refit_mask;
        if refit_applied && refit_ran_lm && mask_unchanged {
            return;
        }
        let pre_polish_support = stage.best.score.support;
        if pre_polish_support < REFIT_MIN_INLIERS {
            return;
        }
        let Some(incumbent_pose) = stage.best.model.as_ref() else {
            return;
        };
        stage
            .problem
            .collect_inliers_into(&stage.best.inliers, &mut self.scratch);
        let lm_params = LMRefineParams::default()
            .with_max_iterations(POLISH_MAX_ITERATIONS)
            .with_cost_tolerance(POLISH_COST_TOLERANCE);
        // Pinhole: the closed-form-Jacobian LM does not allocate and costs a
        // small fraction of the generic solver's numerical Jacobian, which
        // otherwise dominates a high-inlier-ratio call. It has no distortion
        // model, so distorted runs keep the generic solver.
        let polished = match stage.problem.distortion {
            None => refine_pose_lm_analytic(
                &self.scratch.w_all,
                &self.scratch.i_obs,
                stage.problem.k,
                &incumbent_pose.rotation,
                &incumbent_pose.translation,
                &lm_params,
                POLISH_MONOTONE,
            ),
            Some(distortion) => refine_pose_lm(
                &self.scratch.w_all,
                &self.scratch.i_obs,
                stage.problem.k,
                &incumbent_pose.rotation,
                &incumbent_pose.translation,
                Some(distortion),
                &lm_params,
            ),
        };
        if let Ok(polished) = polished
            && stage.consider_polish(&polished)
            && !refit_applied
        {
            self.refinement = Refinement::Polished;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::ap3p::AP3PParams;
    use super::super::epnp::EPnPParams;
    use super::*;
    use crate::ransac::engine::{NoSchedule, UniformDraw};

    fn k_default() -> Mat3AF32 {
        // Column-major: [fx, 0, 0,  0, fy, 0,  cx, cy, 1]
        Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0])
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
            lo_every: 0,
            sprt: None,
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
            lo_every: 0,
            sprt: None,
        };

        let base = PnPMethod::EPnP(EPnPParams::default());
        let res = solve_pnp_ransac(&points_world, &points_image, &k, None, base, &params)?;
        assert_eq!(res.inliers.len(), 6);
        assert_eq!(res.termination_reason, TerminationReason::FullSupport);
        assert!(matches!(res.refinement, Refinement::Applied(_)));
        let rmse = res.pose.reproj_rmse.unwrap();
        assert!(rmse < 1e-2, "refit reprojects at {rmse} px");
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
            lo_every: 0,
            sprt: None,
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
    fn ap3p_registers_a_pose_inside_ransac() -> Result<(), PnPRansacError> {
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
            lo_every: 0,
            sprt: None,
        };

        let res = solve_pnp_ransac(
            &points_world,
            &points_image,
            &k,
            None,
            PnPMethod::AP3PDefault,
            &params,
        )?;
        assert_eq!(res.inliers.len(), 6, "AP3P should register every inlier");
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
                lo_every: 0,
                sprt: None,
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
    fn ap3p_ransac_refit_is_lm_refined() -> Result<(), PnPRansacError> {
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
            lo_every: 0,
            sprt: None,
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;

        assert_eq!(res.inliers.len(), 6);
        let rmse = res
            .pose
            .reproj_rmse
            .expect("RANSAC always fills in the inlier RMSE");
        assert!(rmse < 0.01, "refined pose reprojects at {rmse} px");
        assert!(matches!(
            res.refinement,
            Refinement::Applied(PnPMethod::EPnP(EPnPParams {
                refine_lm: Some(_),
                ..
            }))
        ));
        assert!(res.pose.num_iterations.is_some(), "LM did not run");
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3, "refined rotation deviates by {dr}");
        assert!(dt < 1e-3, "refined translation deviates by {dt}");
        Ok(())
    }

    #[test]
    fn a_failed_refit_keeps_the_minimal_sample_pose() {
        let pose = |t: Vec3AF32, rmse: f32| PnPResult {
            rotation: Mat3AF32::IDENTITY,
            translation: t,
            rvec: Vec3AF32::ZERO,
            reproj_rmse: Some(rmse),
            num_iterations: None,
            converged: None,
        };
        let minimal = pose(Vec3AF32::new(1.0, 2.0, 3.0), 0.25);
        let incumbent = || {
            let mut best = Incumbent::<PnPResult, InlierCount>::new(
                [[true; 6].as_slice(), &[false; 2]].concat(),
            );
            best.model = Some(minimal.clone());
            best.score = Score {
                objective: InlierCount(6),
                support: 6,
            };
            best
        };
        fn offer<'b>(
            best: &'b mut Incumbent<PnPResult, InlierCount>,
            support: usize,
            mask: &[bool],
        ) -> impl FnOnce(&PnPResult) -> bool + 'b {
            let mut mask = mask.to_vec();
            let score = Score {
                objective: InlierCount(support),
                support,
            };
            move |pose| best.consider(pose, score, &mut mask, Ties::AcceptTies)
        }

        let mut best = incumbent();
        let how = keep_better_of(
            Err(PnPError::SvdFailed("degenerate consensus set".to_string())),
            PnPMethod::EPnPDefault,
            |_| unreachable!("a failed refit must not be offered"),
        );
        assert!(matches!(how, Refinement::Failed));
        let kept = best.model.take().unwrap();
        assert_eq!(kept.rotation, minimal.rotation);
        assert_eq!(kept.translation, minimal.translation);

        let refined = pose(Vec3AF32::new(9.0, 9.0, 9.0), 0.01);
        let swapped = [false, true, true, true, true, true, true, false];
        let mut best = incumbent();
        let how = keep_better_of(
            Ok(refined.clone()),
            PnPMethod::EPnPDefault,
            offer(&mut best, 6, &swapped),
        );
        assert!(matches!(how, Refinement::Applied(_)));
        assert_eq!(
            best.model.as_ref().unwrap().translation,
            refined.translation
        );
        assert_eq!(best.inliers, swapped);

        let mut best = incumbent();
        let how = keep_better_of(
            Ok(refined.clone()),
            PnPMethod::EPnPDefault,
            offer(
                &mut best,
                4,
                &[true, true, true, true, false, false, false, false],
            ),
        );
        assert!(matches!(how, Refinement::RejectedWorse));
        assert_eq!(
            best.model.as_ref().unwrap().translation,
            minimal.translation
        );
        assert_eq!(best.inliers, [[true; 6].as_slice(), &[false; 2]].concat());
    }

    #[test]
    fn an_equal_support_refit_is_applied() -> Result<(), PnPRansacError> {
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
        assert!(matches!(res.refinement, Refinement::Applied(_)));
        assert_eq!(res.inliers, [0, 1, 2, 3, 4, 5]);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-3 && dt < 1e-3, "drift ({dr}, {dt})");
        Ok(())
    }

    /// `EPnPDefault` refits like AP3P: linear EPnP on the inliers, then LM from
    /// that pose. The applied refit reports an EPnP method with `refine_lm`
    /// set, and its pose carries LM's iteration count.
    #[test]
    fn epnp_default_refit_runs_lm_from_the_linear_pose() -> Result<(), PnPRansacError> {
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
            matches!(
                res.refinement,
                Refinement::Applied(PnPMethod::EPnP(EPnPParams {
                    refine_lm: Some(_),
                    ..
                }))
            ),
            "expected an EPnP + LM refit, got {:?}",
            res.refinement
        );
        assert!(res.pose.num_iterations.is_some(), "LM did not run");
        assert_eq!(res.inliers.len(), world.len());
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 1e-2 && dt < 1e-2, "deviation ({dr}, {dt})");
        Ok(())
    }

    #[test]
    fn an_epnp_refit_on_exact_points_is_applied() -> Result<(), PnPRansacError> {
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
        assert!(matches!(res.refinement, Refinement::Applied(_)));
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
                lo_every: 0,
                sprt: None,
            },
        )?;
        assert_eq!(res.inliers.len(), 6);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.05, "rotation deviates by {dr}");
        assert!(dt < 0.05, "translation deviates by {dt}");
        Ok(())
    }

    /// Both EPnP and AP3P must handle lens distortion consistently across
    /// hypothesis generation, scoring, refit, and polish.
    #[test]
    fn distortion_is_honoured_consistently_by_epnp_and_ap3p() -> Result<(), PnPRansacError> {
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
            lo_every: 0,
            sprt: None,
        };
        for base in [
            PnPMethod::EPnPDefault,
            PnPMethod::AP3PDefault,
            PnPMethod::AP3P(AP3PParams::default()),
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
                lo_every: 0,
                sprt: None,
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
            lo_every: 1,
            sprt: None,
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
            lo_every: 0,
            sprt: None,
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
            lo_every: 0,
            sprt: None,
        };

        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params);
        if let Ok(r) = res {
            assert!(r.inliers.len() <= 3);
        }
    }

    #[test]
    fn test_invalid_sprt_config_handling() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        let bad_eps = RansacParams {
            max_iterations: 30,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: false,
            lo_every: 0,
            sprt: Some(SPRTConfig {
                epsilon: 0.0,
                delta: 0.01,
                t_M: 1.0,
                t_m: 0.1,
            }),
        };
        let res_bad_eps =
            solve_pnp_ransac(&world, &image, &k, None, PnPMethod::EPnPDefault, &bad_eps)?;
        assert!(res_bad_eps.inliers.len() >= 6);

        let bad_delta = RansacParams {
            sprt: Some(SPRTConfig {
                epsilon: 0.5,
                delta: 1.0,
                t_M: 1.0,
                t_m: 0.1,
            }),
            ..bad_eps
        };
        let res_bad_delta =
            solve_pnp_ransac(&world, &image, &k, None, PnPMethod::EPnPDefault, &bad_delta)?;
        assert!(res_bad_delta.inliers.len() >= 6);
        Ok(())
    }

    #[test]
    fn test_sprt_does_not_regress() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world_inliers = scene_non_planar();
        let image_inliers = project_exact(&world_inliers, &r_gt, &t_gt);

        let mut world = world_inliers.to_vec();
        let mut image = image_inliers.clone();
        for j in 0..3 {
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
        let params_off = RansacParams {
            max_iterations: 200,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refit: true,
            lo_every: 0,
            sprt: None,
        };
        let res_off = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::AP3PDefault,
            &params_off,
        )?;

        let params_on = RansacParams {
            sprt: Some(SPRTConfig {
                epsilon: 0.5,
                delta: 0.01,
                t_M: 1.0,
                t_m: 0.1,
            }),
            ..params_off
        };
        let res_on =
            solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params_on)?;

        assert!(res_off.inliers.len() >= 6);
        assert!(res_on.inliers.len() >= 6);
        let (dr_off, dt_off) = pose_deviation(&res_off.pose, &r_gt, &t_gt);
        let (dr_on, dt_on) = pose_deviation(&res_on.pose, &r_gt, &t_gt);
        assert!(dr_off < 0.05 && dt_off < 0.05);
        assert!(dr_on < 0.05 && dt_on < 0.05);
        Ok(())
    }

    #[test]
    fn test_sprt_wrong_prior_recovers_pose() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world_inliers = scene_non_planar();
        let image_inliers = project_exact(&world_inliers, &r_gt, &t_gt);

        let mut world = world_inliers.to_vec();
        let mut image = image_inliers.clone();
        for j in 0..18 {
            world.push(Vec3AF32::new(
                0.5 + (j % 6) as f32 * 0.05,
                -0.5 + (j % 6) as f32 * 0.05,
                0.8 + (j % 3) as f32 * 0.2,
            ));
            image.push(Vec2F32::new(
                50.0 + (j % 12) as f32 * 60.0,
                60.0 + (j % 9) as f32 * 60.0,
            ));
        }

        let k = k_default();
        let params = RansacParams {
            max_iterations: 1000,
            threshold: 8.0,
            confidence: 0.99,
            random_seed: Some(3),
            refit: false,
            lo_every: 0,
            sprt: Some(SPRTConfig::new(0.9, 0.01)),
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;
        assert!(res.inliers.len() >= 5);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.05 && dt < 0.05);
        Ok(())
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

    struct CheckedReuse {
        scorer: ReprojectionScorer,
        reused: usize,
    }

    impl Scorer<PnpProblem<'_>> for CheckedReuse {
        type Objective = InlierCount;

        fn score_raw(
            &mut self,
            problem: &PnpProblem<'_>,
            pose: &PnPResult,
            bound: Option<&Score<InlierCount>>,
            ws: &mut Workspace,
        ) -> Option<Score<InlierCount>> {
            let reuses = ws.residuals_complete;
            let score = self.scorer.score_raw(problem, pose, bound, ws);
            if reuses {
                self.reused += 1;
                let mask = ws.mask.clone();
                assert_eq!(Some(self.scorer.score_full(problem, pose, ws)), score);
                assert_eq!(ws.mask, mask);
            }
            score
        }

        fn score_full(
            &mut self,
            problem: &PnpProblem<'_>,
            pose: &PnPResult,
            ws: &mut Workspace,
        ) -> Score<InlierCount> {
            self.scorer.score_full(problem, pose, ws)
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

    #[test]
    fn scoring_from_sprt_residuals_matches_exhaustive_scoring() {
        let (r, t) = pose_gt();
        let mut world = scene_non_planar().to_vec();
        world.extend(scene_non_planar().map(|p| Vec3AF32::new(1.5 * p.x, 1.5 * p.y, p.z + 0.1)));
        let mut image = project_exact(&world, &r, &t);
        world.push(world[0]);
        image.push(Vec2F32::new(image[0].x + 40.0, image[0].y));
        world.push(Vec3AF32::new(0.0, 0.0, -3.0));
        image.push(Vec2F32::new(640.0, 480.0));
        for dx in [7.999, 8.0, 8.001] {
            world.push(world[1]);
            image.push(Vec2F32::new(image[1].x + dx, image[1].y));
        }
        let k = k_default();
        let base = PnPMethod::AP3PDefault;
        let mut problem = pnp_problem(&world, &image, &k, &base);
        let n = world.len();
        let sprt = SPRTConfig::new(0.5, 0.01);
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: SprtVerifier::new(sprt, 64.0, n, AP3P_SAMPLE_SIZE, 0),
            scorer: CheckedReuse {
                scorer: ReprojectionScorer::new(64.0),
                reused: 0,
            },
            schedule: NoSchedule,
            termination: Draws(100),
        };
        let mut best = Incumbent::new(vec![false; n]);
        let mut ws = Workspace::new(vec![false; n]);
        engine::run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut engine::run_rng(Some(7)),
        );
        assert!(parts.scorer.reused > 0, "no pose passed SPRT");
        assert!(!best.inliers[13], "a point behind the camera is an outlier");
    }

    fn pnp_problem<'a>(
        world: &'a [Vec3AF32],
        image: &'a [Vec2F32],
        k: &'a Mat3AF32,
        base: &'a PnPMethod,
    ) -> PnpProblem<'a> {
        let (intr_x, intr_y) = intrinsics_as_vectors(k);
        let is_ap3p = matches!(base, PnPMethod::AP3P(_) | PnPMethod::AP3PDefault);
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
            minimal_epnp_params: EPnPParams::default(),
            is_ap3p,
            sample_size: if is_ap3p {
                AP3P_SAMPLE_SIZE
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
        }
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

    fn pnp_mask(problem: &PnpProblem<'_>, pose: &PnPResult) -> (Vec<bool>, usize) {
        let mut ws = Workspace::new(vec![false; problem.world.len()]);
        let s = ReprojectionScorer::new(REFIT_THRESHOLD_PX * REFIT_THRESHOLD_PX)
            .score_full(problem, pose, &mut ws);
        (ws.mask, s.support)
    }

    fn run_pnp_refit(
        world: &[Vec3AF32],
        image: &[Vec2F32],
        incumbent: &PnPResult,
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
            min_support: EPNP_MIN_SAMPLE_SIZE,
            accepted_since_lo: 0,
            best_updated_this_draw: false,
            refinement: Refinement::Skipped,
            scratch: RefitScratch::default(),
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

    #[test]
    fn pnp_refit_swaps_one_inlier_at_equal_count() {
        let (world, image) = refit_scene(&[POINT_A, POINT_B]);
        let (a, b) = (40, 41);
        let incumbent = shifted_pose_gt(INCUMBENT_SHIFT_M);
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(&world, &image, &k, &base);
        let (before, support_before) = pnp_mask(&problem, &incumbent);
        assert_eq!(support_before, 41);
        assert!(before[a] && !before[b]);

        let (best, refinement) = run_pnp_refit(&world, &image, &incumbent);
        assert!(matches!(refinement, Refinement::Applied(_)));
        let pose = best.model.expect("the refit pose is returned");
        let (mask, support) = pnp_mask(&problem, &pose);
        assert!(!mask[a] && mask[b], "the refit must move A out and B in");
        assert_eq!(best.inliers, mask);
        assert_eq!(best.score.support, support);
        assert_eq!(support, support_before);
    }

    /// When both the non-minimal refit and LM polish would drop a borderline
    /// inlier and reduce support below the incumbent, both are rejected so
    /// final refinement never loses inlier support.
    #[test]
    fn pnp_polish_rejects_regression_below_incumbent_support() {
        let (world, image) = refit_scene(&[POINT_A]);
        let incumbent = shifted_pose_gt(INCUMBENT_SHIFT_M);
        let k = k_default();
        let base = PnPMethod::EPnPDefault;
        let problem = pnp_problem(&world, &image, &k, &base);
        let (before, support_before) = pnp_mask(&problem, &incumbent);

        let (best, refinement) = run_pnp_refit(&world, &image, &incumbent);
        assert!(matches!(refinement, Refinement::RejectedWorse));
        let pose = best.model.expect("incumbent pose");
        let (mask, support) = pnp_mask(&problem, &pose);
        assert_eq!(support, support_before);
        assert_eq!(best.inliers, before);
        assert_eq!(best.inliers, mask);
        assert_eq!(best.score.support, support);
    }

    /// On a coplanar scene where non-minimal EPnP degrades and loses support
    /// (so EPnP refit is rejected), incumbent-based LM polish preserves
    /// support, improves accuracy, and exclusively reports
    /// `Refinement::Polished` with a consistent mask.
    #[test]
    fn pnp_polish_runs_when_refit_rejected_and_preserves_support() {
        // Coplanar points with small pixel jitter at z = 0: linear EPnP refit
        // without LM degrades badly on planar points and loses support, while
        // incumbent-based LM polish starting from the shifted pose recovers the
        // ground-truth pose with full support.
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
        for base in [PnPMethod::EPnPDefault, PnPMethod::AP3PDefault] {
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
                lo_every: 0,
                sprt: None,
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
            lo_every: 0,
            sprt: None,
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::EPnPDefault, &params)?;
        assert!(matches!(
            res.refinement,
            Refinement::Applied(_) | Refinement::Polished
        ));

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
}
