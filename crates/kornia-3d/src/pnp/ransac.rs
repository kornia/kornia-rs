//! RANSAC-based robust wrapper for PnP solvers.

use super::ap3p::solve_ap3p_multi;
use super::ops::{intrinsics_as_vectors, project_sq_error};
use super::{solve_pnp, PnPMethod};
use super::{EPnPParams, LMRefineParams, PnPError, PnPResult};
use crate::ransac::engine::{
    self, Components, Incumbent, InlierCount, NoVerifier, PointResidual, Problem, Schedule, Score,
    Scorer, SprtVerifier, StageContext, Termination, Ties, UniformDraw, Workspace,
};
use crate::ransac::is_valid_confidence;
use crate::ransac::sprt::SPRTConfig;
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;
use thiserror::Error;

const MIN_CORRESPONDENCES: usize = 4; // For EPnP and the 4+ point samples (SQPnP alone needs 3)
const AP3P_SAMPLE_SIZE: usize = 3; // AP3P is an exact 3-point solver: it rejects any other count
const PNP_MIN_SAMPLE_SIZE: usize = 5; // EPnP and SQPnP sample size (4 if only 4 points exist)

const DEFAULT_MAX_ITERATIONS: usize = 100;
const DEFAULT_REPROJ_THRESHOLD_PX: f32 = 8.0;
const DEFAULT_CONFIDENCE: f32 = 0.99;

const EPS_PROB_MIN: f32 = 1e-6; // Guard for tiny probabilities
const EPS_LOG_GUARD: f32 = 1e-12; // Guard to avoid log(0) and log(1)

/// Error type for the RANSAC-based PnP solver.
///
/// This encapsulates both underlying base-solver errors (`PnPError`) as well as
/// RANSAC-specific failure modes.
#[derive(Debug, Error)]
pub enum PnPRansacError {
    /// Error returned by the underlying PnP solver used inside RANSAC.
    #[error(transparent)]
    Base(#[from] PnPError),

    /// RANSAC failed to find a valid model with enough inliers.
    #[error("RANSAC found insufficient inliers: required {required}, got {actual}")]
    InsufficientInliers {
        /// Minimum number of inliers required to accept a model
        required: usize,
        /// Actual number of inliers found
        actual: usize,
    },

    /// The AP3P or SQPnP sampling kernel was combined with a lens-distortion model.
    ///
    /// AP3P consumes bearing vectors obtained by inverting `K` alone, so a distortion model
    /// cannot be honoured while generating hypotheses. Silently ignoring it would score the
    /// consensus set under an ideal-pinhole model and then refit it under a distorted one —
    /// two different camera models for one answer. SQPnP, like EPnP, would solve under the
    /// distortion model while the scoring stays pinhole; it is rejected so a new kernel does not
    /// take on that mismatch. Undistort the image points up front and pass
    /// `distortion = None`, or use an EPnP kernel.
    #[error("AP3P or SQPnP inside RANSAC cannot honour a distortion model: undistort the image points first and pass `distortion = None`, or use an EPnP kernel")]
    DistortionUnsupportedByKernel,

    /// The requested confidence is outside the open unit interval.
    #[error(
        "RANSAC confidence must be finite and strictly between zero and one, got {confidence}"
    )]
    InvalidConfidence {
        /// The requested confidence.
        confidence: f32,
    },
}

/// The non-minimal refit over the consensus set.
///
/// Which pose survives when the non-minimal refit has been attempted.
///
/// The refit is only kept if it does not LOSE support against the pose RANSAC already selected.
/// Two separate reasons:
///
/// - A refit that errors must not sink a run that already found a consensus. With an AP3P kernel
///   the consensus set was chosen by a solver that never validated EPnP on it, so a
///   near-degenerate inlier set can fail the refit on a perfectly usable pose.
/// - A refit that SUCCEEDS can still be worse. When the sampling kernel is AP3P the refit is a
///   different solver entirely (EPnP), and EPnP can be wrong where AP3P is exact, e.g. on exactly
///   planar points (see the `epnp` module docs). Accepting it unconditionally silently undoes the
///   caller's choice of kernel.
///
/// Guarding is what the references do: COLMAP's LORANSAC keeps the minimal-sample model when the
/// local estimate does not improve support, and this crate's own `ransac::driver` guards the same
/// way. Ties go to the refit, since with equal support the non-minimal fit uses more data.
fn keep_better_of(
    refit: Result<PnPResult, PnPError>,
    refit_inliers: usize,
    best: &mut Incumbent<PnPResult, InlierCount>,
    method: PnPMethod,
) -> Refinement {
    match refit {
        Ok(pose) => {
            // The legacy refit keeps the minimal pose's inlier set and its
            // support (#1171 phase A preserves that stale mask); only the
            // refit's own count ranks it.
            if best.consider_keeping_mask(&pose, InlierCount(refit_inliers), Ties::AcceptTies) {
                Refinement::Applied(method)
            } else {
                log::debug!(
                    "RANSAC refit scored {refit_inliers} inliers against the minimal-sample pose's \
                     {}; keeping the latter",
                    best.score.support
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
#[derive(Debug, Clone)]
pub struct RansacParams {
    /// Maximum number of RANSAC iterations.
    pub max_iterations: usize,
    /// Pixel error threshold to classify an observation as an inlier.
    pub reproj_threshold_px: f32,
    /// Desired probability that at least one sample set is outlier-free.
    ///
    /// Must be finite and strictly between zero and one; [`solve_pnp_ransac`]
    /// returns [`PnPRansacError::InvalidConfidence`] otherwise.
    pub confidence: f32,
    /// Optional fixed seed for reproducible sampling.
    pub random_seed: Option<u64>,
    /// Whether to refit on all inliers using the base solver.
    pub refine: bool,
    /// Optional SPRT configuration to enable Wald's Sequential Probability
    /// Ratio Test for early hypothesis rejection. `None` (default) keeps
    /// the legacy full-evaluation loop. SPRT can also reject good poses at
    /// low inlier ratios; see [`SPRTConfig::epsilon`].
    pub sprt: Option<SPRTConfig>,
}

impl Default for RansacParams {
    fn default() -> Self {
        Self {
            max_iterations: DEFAULT_MAX_ITERATIONS,
            reproj_threshold_px: DEFAULT_REPROJ_THRESHOLD_PX,
            confidence: DEFAULT_CONFIDENCE,
            random_seed: None,
            refine: true,
            sprt: None,
        }
    }
}

/// What happened to the non-minimal refit, so the caller can tell WHICH solver produced
/// [`PnPRansacResult::pose`].
///
/// This exists because the answer is not always the method you asked for. A minimal solver cannot
/// consume more than its exact correspondence count, so with an AP3P kernel the refit is EPnP --
/// as in OpenCV's `solvePnPRansac` and COLMAP's `LORANSAC<P3PEstimator, EPNPEstimator>`. Reporting
/// it beats leaving the caller to infer it from `RansacParams::refine`, which only says whether a
/// refit was attempted.
#[derive(Debug, Clone)]
pub enum Refinement {
    /// `RansacParams::refine` was false; the pose is the best minimal-sample estimate.
    Skipped,
    /// The consensus set was refit with this method and the result was kept.
    Applied(PnPMethod),
    /// The refit ran but scored fewer inliers, so the minimal-sample pose was kept.
    RejectedWorse,
    /// The refit errored, so the minimal-sample pose was kept.
    Failed,
}

/// RANSAC result for PnP.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PnPRansacResult {
    /// Best pose found by RANSAC.
    pub pose: PnPResult,
    /// Indices of inlier correspondences, in increasing order. These are the
    /// inliers of the best minimal-sample pose: an applied refit (see
    /// [`Self::refinement`]) changes [`Self::pose`] but not this set.
    pub inliers: Vec<usize>,
    /// Which solver produced [`Self::pose`] -- see [`Refinement`]. With an AP3P kernel and
    /// `refine: true` this is `Applied(EPnP(..))`, not the AP3P you passed in.
    pub refinement: Refinement,
}

/// Solve PnP robustly using a legacy RANSAC loop around a base PnP method (e.g., EPnP).
///
/// - Minimal sample size follows the KERNEL: 3 for AP3P (an exact P3P solver), 5 for EPnP and
///   SQPnP (4 when only 4 points are available). The smaller AP3P sample is what makes a P3P
///   kernel worth using here: a sample is outlier-free with probability `w^k` at inlier ratio
///   `w`, so `k = 3` rather than `5` DRAWS a clean sample `w^-2` times as often (16x at
///   `w = 0.25`). That is a probability ratio, not a measured speedup — each AP3P iteration now
///   scores up to four hypotheses instead of one, which the cheaper hypothesis generation has to
///   pay for.
///
///   `w^k` is itself the with-replacement approximation; this loop samples WITHOUT replacement, so
///   the exact figure is the hypergeometric product and `w^k` overstates it, most at small `n`.
/// - **Every** AP3P root is scored. P3P returns up to four algebraic solutions and cheirality on
///   only three points rarely narrows that to one — measured on the synthetic scene in the tests,
///   every triple leaves two, and the first is the wrong pose for 7 of 20 triples. Scoring all of
///   them is not merely an accuracy improvement: `N = log(1-p)/log(1-w^k)` below assumes a trial
///   yields the correct model with probability `w^k`, which holds only if every root is tried.
///   Scoring one root would leave the true probability at `w^k / roots` while the loop kept
///   planning against `w^k`, and stop early. EPnP and SQPnP return one solution and keep the
///   single-hypothesis path.
/// - Scoring counts strict inliers, Euclidean pixel reprojection error `< reproj_threshold_px`;
///   points behind the camera are outliers. A pose replaces the best one only with more inliers.
/// - Iterations adapt from current inlier ratio and desired confidence: after every draw that
///   finds a better pose the cap becomes `⌈log(1-p)/log(1-w^k)⌉` (in `f32`). Once every point is
///   an inlier, where that bound degenerates, sampling stops after the current draw.
/// - With `params.sprt`, Wald's SPRT may reject a hypothesis before every point is scored.
/// - With `params.refine`, the final non-minimal refit over all inliers uses **EPnP even when the
///   sampling kernel was AP3P**, because a minimal solver cannot consume more than its exact
///   correspondence count. This matches OpenCV's `solvePnPRansac`, which refits a P3P/AP3P
///   consensus set with `SOLVEPNP_EPNP`, and COLMAP's `LORANSAC<P3PEstimator, EPNPEstimator>`.
///   LM refinement is enabled on that refit, since a caller who picked AP3P is often in exactly
///   the regime where bare EPnP is ill-conditioned (see the `epnp` module docs).
///
///   The refit is GUARDED: it is kept only if it does not lose inlier support against the pose
///   RANSAC already selected, matching COLMAP's LORANSAC and this crate's own `ransac::driver`.
///   A refit that errors, or that scores fewer inliers, leaves the minimal-sample pose in place.
///   [`PnPRansacResult::refinement`] reports which of those happened, so the caller can see that
///   an AP3P request was answered by an EPnP fit rather than having to infer it. The returned
///   [`PnPRansacResult::inliers`] are the minimal-sample pose's either way.
/// - Minimum correspondence count is kernel- and refine-aware: AP3P with `refine: false` needs
///   only 3; everything else needs 4, because the EPnP and SQPnP kernels sample at least 4 points
///   and the EPnP refit after an AP3P kernel needs 4.
///
/// # Arguments
///
/// * `world` - 3D points in world coordinates.
/// * `image` - Pixel observations of `world`, one per point.
/// * `k` - Pinhole intrinsics.
/// * `distortion` - Lens distortion of `image`, or `None` for undistorted points. Must be `None`
///   with an AP3P or SQPnP kernel (see `# Errors`).
/// * `base` - Kernel for the minimal samples (EPnP, SQPnP or AP3P). An EPnP or SQPnP `base` also
///   configures the final refit. SQPnP is the most expensive kernel per sample.
/// * `params` - RANSAC parameters; `params.confidence` must be finite and strictly between zero
///   and one.
///
/// # Returns
///
/// The best pose, world to camera, with its reprojection RMSE over the inliers in
/// [`PnPResult::reproj_rmse`]; the indices of its inliers; and how the final refit went
/// ([`PnPRansacResult::refinement`]).
///
/// # Errors
///
/// Returns [`PnPRansacError::InvalidConfidence`] when `params.confidence` is not finite and
/// strictly between zero and one, [`PnPRansacError::InsufficientInliers`] when the best pose has
/// fewer inliers than the minimum correspondence count, and [`PnPRansacError::Base`] for
/// mismatched or too few correspondences.
///
/// Returns [`PnPRansacError::DistortionUnsupportedByKernel`] when an AP3P or SQPnP kernel is
/// combined with `distortion = Some(..)`: AP3P inverts `K` alone and cannot consume a distortion
/// model, so it would generate hypotheses from distorted pixels treated as ideal; SQPnP, like
/// EPnP (see below), would solve under the distortion model while the scoring stays pinhole, and
/// is rejected so a new kernel does not take on that mismatch.
///
/// Rejecting is a stopgap, not the reference design. OpenCV and COLMAP both UNDISTORT the
/// correspondences before sampling and then work in a pure pinhole downstream; this crate has no
/// such step wired in here, so undistort the image points up front and pass `None`.
///
/// Note the EPnP path is not model-consistent either, and this error does not fix that: scoring
/// (`project_sq_error`) is pure pinhole and ignores `distortion` entirely,
/// while the EPnP solve and its LM refinement do apply it. So `EPnP + Some(distortion)` selects a
/// consensus set on pinhole residuals and refits it under a distorted model. Undistorting up front
/// is the fix for both.
pub fn solve_pnp_ransac(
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
    if !is_valid_confidence(f64::from(confidence)) {
        return Err(PnPRansacError::InvalidConfidence { confidence });
    }
    let is_ap3p = matches!(base, PnPMethod::AP3P(_) | PnPMethod::AP3PDefault);
    let is_sqpnp = matches!(base, PnPMethod::SQPnP(_) | PnPMethod::SQPnPDefault);

    // AP3P consumes bearing vectors from K alone; it has nowhere to put a distortion model.
    // Accepting one would score hypotheses under an ideal pinhole and then refit the very same
    // consensus set under a distorted model. Reject rather than silently mis-model; SQPnP too,
    // so a new kernel does not repeat EPnP's distorted solve with pinhole scoring.
    if (is_ap3p || is_sqpnp) && distortion.is_some() {
        return Err(PnPRansacError::DistortionUnsupportedByKernel);
    }

    // Minimum correspondences is kernel- and refine-aware: the AP3P kernel itself needs only its
    // 3-point minimal sample, but the non-minimal refit is EPnP, which needs 4.
    let min_correspondences = if is_ap3p && !params.refine {
        AP3P_SAMPLE_SIZE
    } else {
        MIN_CORRESPONDENCES
    };
    if n < min_correspondences {
        return Err(PnPError::InsufficientCorrespondences {
            required: min_correspondences,
            actual: n,
        }
        .into());
    }

    // Minimal set size is a property of the KERNEL: AP3P is an exact 3-point solver (it rejects
    // any other count), while EPnP and SQPnP sample 5 (unless only 4 points exist). Using the
    // kernel's true minimal size is not merely a fix — it is the point of a P3P kernel inside
    // RANSAC: at inlier ratio w a sample is outlier-free with probability w^k, so k=3 vs k=5 draws
    // a clean sample w^-2 times as often (16x at w=0.25).
    let sample_size: usize = if is_ap3p {
        AP3P_SAMPLE_SIZE
    } else if n == MIN_CORRESPONDENCES {
        MIN_CORRESPONDENCES
    } else {
        PNP_MIN_SAMPLE_SIZE
    };

    // Precompute intrinsics vectors
    let (intr_x, intr_y) = intrinsics_as_vectors(k);

    let mut rng = engine::run_rng(params.random_seed);

    let mut problem = PnpProblem {
        world,
        image,
        k,
        distortion,
        base: &base,
        is_ap3p,
        sample_size,
        intr_x,
        intr_y,
        w_min: Vec::with_capacity(sample_size),
        i_min: Vec::with_capacity(sample_size),
        draws: 0,
        candidates: Vec::new(),
    };
    let scorer = ReprojectionScorer {
        threshold_px: params.reproj_threshold_px,
    };
    let termination = PnpCap {
        required: params.max_iterations,
        max_iterations: params.max_iterations,
        confidence,
        population: n,
        sample_size,
    };
    let schedule = PnpRefit {
        refine: params.refine,
        min_support: min_correspondences,
        refinement: Refinement::Skipped,
    };
    let mut parts = Components {
        sampler: UniformDraw,
        verifier: NoVerifier,
        scorer,
        schedule,
        termination,
    };
    let mut best = Incumbent::new(vec![false; n]);
    let mut ws = Workspace::new(vec![false; n]);
    let refinement = match params.sprt.filter(SPRTConfig::is_valid) {
        Some(sprt) => {
            // SPRT tests `sq < t²` in f32, which can disagree with scoring's
            // `sqrt(sq) < t` at the boundary; the scorer re-tests the
            // residuals. The legacy loop counted draws from one.
            let threshold_sq = params.reproj_threshold_px * params.reproj_threshold_px;
            let verifier = SprtVerifier::new(sprt, threshold_sq as f64, n, sample_size, 0);
            let mut parts = parts.with_verifier(verifier);
            engine::run(&mut problem, &mut parts, &mut best, &mut ws, &mut rng);
            parts.schedule.refinement
        }
        None => {
            engine::run(&mut problem, &mut parts, &mut best, &mut ws, &mut rng);
            parts.schedule.refinement
        }
    };

    // An applied refit replaces the score but keeps the minimal pose's mask,
    // so gate on the mask: that is the consensus set the refit started from.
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

    // Recompute reprojection error on inliers only; points the returned pose
    // puts behind the camera are skipped.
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
        refinement,
    })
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

/// PnP over 2D-3D correspondences, as an engine [`Problem`].
struct PnpProblem<'a> {
    world: &'a [Vec3AF32],
    image: &'a [Vec2F32],
    k: &'a Mat3AF32,
    distortion: Option<&'a PolynomialDistortion>,
    base: &'a PnPMethod,
    is_ap3p: bool,
    sample_size: usize,
    intr_x: Vec3AF32,
    intr_y: Vec3AF32,
    /// The current minimal sample.
    w_min: Vec<Vec3AF32>,
    i_min: Vec<Vec2F32>,
    /// Minimal fits so far, i.e. the current draw (every draw is fitted).
    draws: usize,
    /// Its poses: up to four for AP3P, one for EPnP or SQPnP.
    candidates: Vec<PnPResult>,
}

impl PnpProblem<'_> {
    /// Squared pixel reprojection error, or `None` behind the camera.
    #[inline]
    fn squared_error(&self, pose: &PnPResult, index: usize) -> Option<f32> {
        project_sq_error(
            &self.world[index],
            &self.image[index],
            &pose.rotation,
            &pose.translation,
            &self.intr_x,
            &self.intr_y,
            true,
        )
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

    /// AP3P is a polynomial solver returning up to 4 real roots; scoring only
    /// the first cheirality-passing one throws away most clean samples, so
    /// every root is kept. EPnP and SQPnP return one pose.
    fn fit_minimal(&mut self, sample: &[usize]) {
        self.draws += 1;
        self.w_min.clear();
        self.i_min.clear();
        for &idx in sample {
            self.w_min.push(self.world[idx]);
            self.i_min.push(self.image[idx]);
        }
        self.candidates.clear();
        if self.is_ap3p {
            match solve_ap3p_multi(&self.w_min, &self.i_min, self.k) {
                Ok(roots) => self.candidates = roots,
                Err(_e) => log::debug!("AP3P failed on minimal set at iteration {}", self.draws),
            }
        } else {
            match solve_pnp(
                &self.w_min,
                &self.i_min,
                self.k,
                self.distortion,
                self.base.clone(),
            ) {
                Ok(pose) => self.candidates.push(pose),
                Err(_e) => log::debug!(
                    "Base solver failed on minimal set at iteration {}",
                    self.draws
                ),
            }
        }
    }

    #[inline]
    fn candidates(&self) -> &[PnPResult] {
        &self.candidates
    }

    /// Cheirality on the minimal set. Redundant for AP3P -- `solve_ap3p_multi`
    /// already filters its roots by positive depth over these same 3 points, in
    /// f64 -- but EPnP and SQPnP do not.
    #[inline]
    fn check_model(&self, sample: &[usize], pose: &PnPResult) -> bool {
        let passed =
            sample_all_positive_depths(&pose.rotation, &pose.translation, self.world, sample);
        if !passed {
            log::debug!("Cheirality check failed on iteration {}", self.draws);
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

/// Counts strict inliers, `sqrt(squared_error) < threshold_px`.
struct ReprojectionScorer {
    threshold_px: f32,
}

impl Scorer<PnpProblem<'_>> for ReprojectionScorer {
    type Objective = InlierCount;

    /// Re-tests the verifier's residuals when it wrote them all. Each is the
    /// `f32` squared error widened to `f64`, infinite behind the camera, so
    /// narrowing it back gives exactly the error [`Self::score_full`] would
    /// compute, and the same mask.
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
            *is_inlier = (squared_error as f32).sqrt() < self.threshold_px;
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
        let mut count = 0;
        for (index, is_inlier) in ws.mask.iter_mut().enumerate() {
            *is_inlier = problem
                .squared_error(pose, index)
                .is_some_and(|sq| sq.sqrt() < self.threshold_px);
            count += *is_inlier as usize;
        }
        Score {
            objective: InlierCount(count),
            support: count,
        }
    }
}

/// The PnP loop's adaptive cap, `N = log(1-p) / log(1-w^k)` in `f32`,
/// updated once per draw that found a new best. Full support, where the
/// bound degenerates, stops after the current draw.
struct PnpCap {
    required: usize,
    max_iterations: usize,
    confidence: f32,
    population: usize,
    sample_size: usize,
}

impl Termination for PnpCap {
    #[inline]
    fn done(&self, draws: usize) -> bool {
        draws >= self.required || draws >= self.max_iterations
    }

    #[inline]
    fn on_new_best(&mut self, _support: usize, _draws: usize) {}

    fn after_draw(&mut self, draws: usize, improved: bool, best_support: usize) {
        if !improved || best_support < self.sample_size {
            return;
        }
        if best_support == self.population {
            // No later pose can have more inliers, and log(1 - w^k) is -inf
            // here, so stop after this draw.
            self.required = draws;
            return;
        }
        let w = best_support as f32 / self.population as f32;
        let s = self.sample_size as f32;
        // Avoid numerical issues with very small w
        if w > EPS_PROB_MIN {
            let ws = w.powf(s);
            if ws < 1.0 - EPS_LOG_GUARD && ws > EPS_LOG_GUARD {
                // Avoid log(0) and log(1)
                let log_conf = (1.0 - self.confidence).max(EPS_LOG_GUARD).ln();
                let log_denom = (1.0 - ws).ln();
                if log_denom.is_finite() && log_denom.abs() > EPS_LOG_GUARD {
                    let est = (log_conf / log_denom).ceil();
                    if est.is_finite() && est > 0.0 {
                        let est_usize = est.min(self.max_iterations as f32) as usize;
                        if est_usize < self.required {
                            self.required = est_usize;
                        }
                    }
                }
            }
        }
    }
}

/// The PnP final fit: a non-minimal refit over the consensus set.
struct PnpRefit {
    refine: bool,
    min_support: usize,
    refinement: Refinement,
}

impl<'a, T, R> Schedule<PnpProblem<'a>, ReprojectionScorer, T, R> for PnpRefit {
    /// Refit on all inliers. A minimal solver cannot do this — AP3P rejects
    /// any count other than 3 — so the non-minimal refit always uses EPnP,
    /// the standard minimal-kernel / non-minimal-refit split. LM refinement is
    /// switched on for that fallback: a caller who reached for AP3P is often
    /// in the small-object / long-range or near-planar regime where EPnP's PCA
    /// control points are ill-conditioned, and handing back a bare EPnP pose
    /// there would silently undo their choice of kernel.
    fn final_fit(
        &mut self,
        stage: &mut StageContext<'_, PnpProblem<'a>, ReprojectionScorer, T, R>,
    ) {
        if !self.refine || stage.best.score.support < self.min_support {
            return;
        }
        let problem = stage.problem;
        let refit_method = if problem.is_ap3p {
            PnPMethod::EPnP(EPnPParams {
                refine_lm: Some(LMRefineParams::default()),
                ..Default::default()
            })
        } else {
            problem.base.clone()
        };
        let mut w_all = Vec::with_capacity(stage.best.score.support);
        let mut i_all = Vec::with_capacity(stage.best.score.support);
        for (idx, &is_inlier) in stage.best.inliers.iter().enumerate() {
            if is_inlier {
                w_all.push(problem.world[idx]);
                i_all.push(problem.image[idx]);
            }
        }
        let refit_method_reported = refit_method.clone();
        let refit = solve_pnp(&w_all, &i_all, problem.k, problem.distortion, refit_method);
        // Score the refit on the SAME points and threshold that chose the
        // consensus set, so the comparison in `keep_better_of` is like for like.
        let refit_inliers = refit.as_ref().map_or(0, |pose| {
            stage.scorer.score_full(problem, pose, stage.ws).support
        });
        self.refinement = keep_better_of(refit, refit_inliers, stage.best, refit_method_reported);
    }
}

#[cfg(test)]
mod tests {
    use super::super::ap3p::AP3PParams;
    use super::super::epnp::EPnPParams;
    use super::super::sqpnp::SQPnPParams;
    use super::*;
    use crate::ransac::engine::NoSchedule;

    fn k_default() -> Mat3AF32 {
        // Column-major: [fx, 0, 0,  0, fy, 0,  cx, cy, 1]
        Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0])
    }

    #[test]
    fn test_ransac_basic_outliers() -> Result<(), PnPRansacError> {
        // Use the same 6 inlier correspondences from epnp test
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
        // Inject 4 strong outliers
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
            max_iterations: 10,          // Reduce for testing
            reproj_threshold_px: 1000.0, // High threshold needed for this test data with extreme outliers
            confidence: 0.99,
            random_seed: Some(42),
            refine: false,
            sprt: None,
        };

        let base = PnPMethod::EPnP(EPnPParams::default());

        let res = solve_pnp_ransac(&world, &points_image, &k, None, base, &params)?;
        assert!(res.inliers.len() >= 6); // Should find at least the 6 original inliers
        assert!(res.pose.reproj_rmse.is_some());

        // With extreme outliers, RMSE will be higher, but RANSAC should still work
        let rmse = res.pose.reproj_rmse.unwrap();
        assert!(rmse < 2000.0); // Allow reasonable tolerance for this challenging test data
        Ok(())
    }

    #[test]
    fn test_ransac_perfect_data() -> Result<(), PnPRansacError> {
        // Test with perfect data (no outliers)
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
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: true,
            sprt: None,
        };

        let base = PnPMethod::EPnP(EPnPParams::default());
        let res = solve_pnp_ransac(&points_world, &points_image, &k, None, base, &params)?;
        assert_eq!(res.inliers.len(), 6); // All points should be inliers
        assert!(res.pose.reproj_rmse.is_some());

        // The epnp test data is noise-free, so the refit fits it exactly.
        assert!(matches!(res.refinement, Refinement::Applied(_)));
        let rmse = res.pose.reproj_rmse.unwrap();
        assert!(rmse < 1e-2, "refit reprojects at {rmse} px");
        Ok(())
    }

    #[test]
    fn test_ransac_minimum_points() -> Result<(), PnPRansacError> {
        // Test with exactly 4 points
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
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: true,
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

        // Should fail with insufficient correspondences
        let result = solve_pnp_ransac(&points_world, &points_image, &k, None, base, &params);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            PnPRansacError::Base(PnPError::InsufficientCorrespondences { .. })
        ));
    }

    /// AP3P must actually run inside RANSAC.
    ///
    /// The minimal sample size used to be EPnP's unconditionally, but AP3P is an exact 3-point
    /// solver that rejects any other count. So every iteration handed it 5 points, it errored,
    /// the loop swallowed the error and continued, and `best_pose` stayed `None` — the caller got
    /// "RANSAC failed to produce a pose despite sufficient inliers", an error blaming the data for
    /// a kernel that never ran once. This test fails before the fix, both with `refine` off (the
    /// misleading error) and on (a refit over zero inliers).
    #[test]
    fn ap3p_registers_a_pose_inside_ransac() -> Result<(), PnPRansacError> {
        // A known-good rigid configuration: the module's own test scene, all six points inliers.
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
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: false,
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

        // The `refine: true` path is covered by `ap3p_ransac_refit_is_lm_refined` and
        // `ap3p_ransac_survives_a_failed_refit`, which assert the RETURNED POSE. Asserting the
        // inlier count here would prove nothing about it: `inliers` is `best_inliers`, computed
        // before the refit runs, so it is identical whatever the refit does.
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // Synthetic AP3P scenes: exact pinhole projections of a known pose, so the *returned pose*
    // can be asserted rather than just the inlier count (which is computed before the refit).
    // ---------------------------------------------------------------------------------------

    /// Row-major `R = Rz(az) · Ry(ay) · Rx(ax)`.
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

    /// The ground-truth pose shared by the synthetic scenes: a generic orientation, target
    /// roughly 1.5 m away.
    fn pose_gt() -> ([[f32; 3]; 3], [f32; 3]) {
        (rot_zyx(0.1, -0.15, 0.05), [0.02, -0.01, 1.5])
    }

    /// Noise-free pinhole projection under `(r, t)` with [`k_default`].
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

    /// Largest absolute element-wise deviation of an estimated pose from the ground truth.
    fn pose_deviation(pose: &PnPResult, r: &[[f32; 3]; 3], t: &[f32; 3]) -> (f32, f32) {
        let est = pose.rotation.to_cols_array(); // column-major: est[col * 3 + row]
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

    /// Six non-coplanar points spanning ~20 cm — a well-conditioned scene for both kernels.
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

    /// Six points on a plane — an AprilTag / chessboard target, the classic P3P use case and the
    /// case EPnP's PCA control points cannot handle (sigma3 = 0 collapses `cw[3]` onto the
    /// centroid).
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

    /// Every algebraic P3P root must be scored, not just the first cheirality-passing one.
    ///
    /// P3P returns up to four roots and cheirality on only three points does not disambiguate
    /// them: on this scene every triple leaves exactly two survivors, and the *first* one is the
    /// wrong pose for 7 of the 20 triples. Each iteration is therefore capped at one clean
    /// sample here (`max_iterations: 1`) so a single wasted sample is fatal — scoring only the
    /// first root collapses the consensus to the 3 sampled points on those triples.
    #[test]
    fn ap3p_ransac_scores_every_p3p_root() {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        for seed in 0..16u64 {
            let params = RansacParams {
                max_iterations: 1,
                reproj_threshold_px: 1.0,
                confidence: 0.99,
                random_seed: Some(seed),
                refine: false,
                sprt: None,
            };
            let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)
                .unwrap_or_else(|e| panic!("seed {seed}: {e}"));

            assert_eq!(
                res.inliers.len(),
                6,
                "seed {seed}: one outlier-free triple must yield the pose all 6 points agree \
                 with; a smaller consensus means the wrong P3P root was scored"
            );
            let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
            assert!(dr < 1e-3, "seed {seed}: rotation deviates by {dr}");
            assert!(dt < 1e-3, "seed {seed}: translation deviates by {dt}");
        }
    }

    /// The AP3P refit must be an LM-refined EPnP, not a bare one.
    ///
    /// This asserts on the *refined* pose, which the inlier list cannot cover: `inliers` is
    /// `best_inliers`, computed before the refit runs. Bare EPnP is also exact on this scene,
    /// so the refit's own parameters must show that LM ran.
    #[test]
    fn ap3p_ransac_refit_is_lm_refined() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        let params = RansacParams {
            max_iterations: 30,
            reproj_threshold_px: 1.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: true,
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

    /// A refit that fails must not sink an otherwise successful RANSAC run.
    ///
    /// Tested on [`keep_better_of`] directly rather than by arranging a numerically degenerate
    /// input. An earlier version of this test used a coplanar target and relied on the LM-refined
    /// EPnP refit erroring: it does on aarch64, but on x86_64 the same solve CONVERGES, so the test
    /// asserted the fallback on one architecture and the success path on another, and was red on
    /// x86_64. Whether an LU solve fails is not a property this crate controls; the fallback is.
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
        let incumbent = |support: usize| {
            let mut best = Incumbent::<PnPResult, InlierCount>::new(vec![true; support]);
            best.model = Some(minimal.clone());
            best.score = Score {
                objective: InlierCount(support),
                support,
            };
            best
        };

        // Refit failed: the minimal-sample pose comes back UNTOUCHED.
        let mut best = incumbent(6);
        let how = keep_better_of(
            Err(PnPError::SvdFailed("degenerate consensus set".to_string())),
            0,
            &mut best,
            PnPMethod::EPnPDefault,
        );
        let kept = best
            .model
            .expect("a failed refit must not discard the minimal-sample pose");
        assert!(matches!(how, Refinement::Failed));
        assert_eq!(kept.rotation, minimal.rotation);
        assert_eq!(kept.translation, minimal.translation);

        // Refit succeeded with equal support: ties go to the refit, but the
        // minimal pose's inlier mask stays (the phase-A stale mask).
        let refined = pose(Vec3AF32::new(9.0, 9.0, 9.0), 0.01);
        let mut best = incumbent(6);
        let how = keep_better_of(Ok(refined.clone()), 6, &mut best, PnPMethod::EPnPDefault);
        assert_eq!(
            best.model
                .expect("a successful refit must be used")
                .translation,
            refined.translation
        );
        assert!(matches!(how, Refinement::Applied(_)));
        assert_eq!(best.inliers, vec![true; 6]);

        // ...but a refit that LOSES support is discarded. This is the case that silently undid an
        // AP3P caller's choice of kernel: EPnP succeeds, scores worse, and won anyway.
        let mut best = incumbent(6);
        let how = keep_better_of(Ok(refined.clone()), 4, &mut best, PnPMethod::EPnPDefault);
        assert_eq!(
            best.model
                .expect("losing support must fall back, not fail")
                .translation,
            minimal.translation,
            "a refit with fewer inliers must not replace the minimal-sample pose"
        );
        assert!(matches!(how, Refinement::RejectedWorse));

        // Nothing to fall back to: still nothing, and the caller turns that into an error.
        let mut best = Incumbent::<PnPResult, InlierCount>::new(Vec::new());
        keep_better_of(
            Err(PnPError::SvdFailed("x".to_string())),
            0,
            &mut best,
            PnPMethod::EPnPDefault,
        );
        assert!(best.model.is_none());
    }

    /// An equal-support refit wins the tie: the returned pose is the EPnP refit
    /// over the consensus set, reported as applied, with the consensus indices.
    ///
    /// The points are exact, so the minimal-sample pose and the refit both
    /// explain every point at the default threshold and tie.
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
        let refit = solve_pnp(world, &image, &k, None, PnPMethod::EPnPDefault)?;
        assert_eq!(res.pose.rotation, refit.rotation);
        assert_eq!(res.pose.translation, refit.translation);
        Ok(())
    }

    /// On many exact points the EPnP refit fits them all and is applied (kornia-rs#1181: the
    /// refit used to be ~14 px off here and was rejected, keeping a 5-point pose 2.5 px off).
    #[test]
    fn an_epnp_refit_on_exact_points_is_applied() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        // A 3x3x3 lattice with 0.1 m spacing.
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

    /// The coplanar case must succeed end to end, whichever way the refit goes.
    ///
    /// Companion to `a_failed_refit_keeps_the_minimal_sample_pose`: that one pins the fallback,
    /// this one pins that a coplanar target is solvable at all. It deliberately asserts nothing
    /// about WHICH path ran, because that is exactly the ISA-dependent part.
    ///
    /// The pose tolerances are loose FOR THE SAME REASON, and the first version of this test got
    /// that wrong: on aarch64 the refit errors and the exact AP3P pose survives (dR ~ 5e-6), while
    /// on x86_64 it converges and returns an EPnP pose at dR = 0.0177 -- worse, but not wrong. A
    /// tight bound therefore encodes the host ISA all over again. Since kornia-rs#1181 the EPnP
    /// refit errors on this coplanar scene on both ISAs and the AP3P pose is kept; the bounds stay
    /// loose so the test does not pin that.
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
                reproj_threshold_px: 1.0,
                confidence: 0.99,
                random_seed: Some(42),
                refine: true,
                sprt: None,
            },
        )?;
        assert_eq!(res.inliers.len(), 6);
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.05, "rotation deviates by {dr}");
        assert!(dt < 0.05, "translation deviates by {dt}");
        Ok(())
    }

    /// AP3P consumes bearing vectors from `K` alone, so a distortion model cannot be honoured
    /// while generating hypotheses. The combination is rejected instead of silently scoring the
    /// consensus under an ideal pinhole and then refitting it under a distorted model.
    #[test]
    fn ap3p_and_sqpnp_ransac_reject_a_distortion_model() {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();
        let distortion = PolynomialDistortion {
            k1: -0.2,
            k2: 0.05,
            k3: 0.0,
            k4: 0.0,
            k5: 0.0,
            k6: 0.0,
            p1: 0.001,
            p2: -0.001,
        };

        for base in [
            PnPMethod::AP3PDefault,
            PnPMethod::AP3P(AP3PParams::default()),
            PnPMethod::SQPnPDefault,
            PnPMethod::SQPnP(SQPnPParams::default()),
        ] {
            let err = solve_pnp_ransac(
                &world,
                &image,
                &k,
                Some(&distortion),
                base,
                &RansacParams::default(),
            )
            .expect_err("AP3P or SQPnP + distortion must be rejected");
            assert!(
                matches!(err, PnPRansacError::DistortionUnsupportedByKernel),
                "unexpected error: {err}"
            );
        }

        // EPnP does consume the distortion model, so it must still be accepted.
        assert!(solve_pnp_ransac(
            &world,
            &image,
            &k,
            Some(&distortion),
            PnPMethod::EPnPDefault,
            &RansacParams::default(),
        )
        .is_ok());
    }

    /// AP3P needs only its 3-point minimal sample when no refit is requested, so 3
    /// correspondences must be accepted — the blanket 4-point floor is EPnP's.
    ///
    /// Only the pose's *consistency* is asserted: three points do not disambiguate the P3P
    /// roots (they all reproject exactly), so which one comes back is genuinely undetermined.
    #[test]
    fn ap3p_ransac_accepts_exactly_three_correspondences() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let all = scene_non_planar();
        let world = [all[0], all[1], all[2]];
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        let params = RansacParams {
            max_iterations: 5,
            reproj_threshold_px: 1.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: false,
            sprt: None,
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;
        assert_eq!(res.inliers.len(), 3);
        let rmse = res.pose.reproj_rmse.expect("RMSE is always filled in");
        assert!(rmse < 0.01, "3-point AP3P pose reprojects at {rmse} px");

        // `refine: true` still needs 4, because the refit is EPnP.
        let err = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::AP3PDefault,
            &RansacParams {
                refine: true,
                ..params
            },
        )
        .expect_err("the EPnP refit cannot run on 3 correspondences");
        assert!(
            matches!(
                err,
                PnPRansacError::Base(PnPError::InsufficientCorrespondences {
                    required: MIN_CORRESPONDENCES,
                    ..
                })
            ),
            "unexpected error: {err}"
        );

        // EPnP itself is unaffected: it still demands 4 regardless of `refine`.
        let err = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::EPnPDefault,
            &RansacParams {
                refine: false,
                ..params
            },
        )
        .expect_err("EPnP needs 4 correspondences");
        assert!(
            matches!(
                err,
                PnPRansacError::Base(PnPError::InsufficientCorrespondences {
                    required: MIN_CORRESPONDENCES,
                    ..
                })
            ),
            "unexpected error: {err}"
        );
        Ok(())
    }

    // ----------------------------------------------------------------------------
    // SPRT-related tests for the PnP RANSAC pipeline.
    // ----------------------------------------------------------------------------

    /// 50% inlier ratio: AP3P must still recover a pose within a few
    /// centimetres of the ground truth.
    #[test]
    fn test_pnp_50_percent_inliers_accuracy() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world_inliers = scene_non_planar();
        let image_inliers = project_exact(&world_inliers, &r_gt, &t_gt);

        // Build a 50/50 mix: 6 inliers + 6 outliers (uniform pixel grid).
        let mut world = world_inliers.to_vec();
        let mut image = image_inliers.clone();
        // Place outliers far from any inlier projection.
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
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(7),
            refine: true,
            sprt: None,
        };

        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;

        // We must recover at least the 6 ground-truth inliers.
        assert!(
            res.inliers.len() >= 6,
            "expected at least 6 inliers, got {}",
            res.inliers.len()
        );

        // Pose deviation must be reasonable.
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.1, "rotation deviates by {dr}");
        assert!(dt < 0.1, "translation deviates by {dt}");
        Ok(())
    }

    /// 100% outliers: RANSAC must still terminate cleanly without
    /// blowing up or panicking. The pose may be anything (no ground truth),
    /// but the call must succeed or return InsufficientInliers.
    #[test]
    fn test_pnp_100_percent_outliers() {
        // Six far-apart world points in a clean grid (z=1) and six image
        // points that are scrambled permutations of the world grid — so
        // *no* triple of (world, image) is consistent under any rigid
        // transformation. A wide reprojection threshold makes the test
        // harder, not easier: a single good triple becomes far more likely.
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
            reproj_threshold_px: 1.5, // tight threshold makes outliers obvious
            confidence: 0.99,
            random_seed: Some(0),
            refine: false,
            sprt: None,
        };

        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params);
        // 100% outliers → either InsufficientInliers or some pose with
        // <sample_size inliers. Either is acceptable; we just must not
        // panic and must not claim many inliers.
        if let Ok(r) = res {
            assert!(
                r.inliers.len() <= 3,
                "100% outliers must not yield a high-inlier count, got {}",
                r.inliers.len()
            );
        }
    }

    /// Tiny dataset (3 points, the bare AP3P minimum with no refit) must
    /// succeed when configured for AP3P-no-refit, and must fail when
    /// configured for EPnP or AP3P-with-refit.
    #[test]
    fn test_tiny_dataset_fallback() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let all = scene_non_planar();
        let world = [all[0], all[1], all[2]];
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        // AP3P, no refit → must work.
        let params_ap3p_no_refit = RansacParams {
            max_iterations: 10,
            reproj_threshold_px: 1.0,
            confidence: 0.99,
            random_seed: Some(1),
            refine: false,
            sprt: None,
        };
        let res = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::AP3PDefault,
            &params_ap3p_no_refit,
        )?;
        assert_eq!(res.inliers.len(), 3);

        // AP3P, refit=true → must error because the EPnP refit needs 4 points.
        let params_ap3p_refit = RansacParams {
            refine: true,
            ..params_ap3p_no_refit.clone()
        };
        let res = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::AP3PDefault,
            &params_ap3p_refit,
        );
        assert!(matches!(
            res.unwrap_err(),
            PnPRansacError::Base(PnPError::InsufficientCorrespondences { .. })
        ));
        Ok(())
    }

    /// An invalid SPRT config (epsilon=0, delta=1.0) must not crash the
    /// pipeline; it must silently fall back to non-SPRT evaluation.
    #[test]
    fn test_invalid_sprt_config_handling() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        let k = k_default();

        // Bad epsilon.
        let bad_eps = RansacParams {
            max_iterations: 30,
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: false,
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

        // Bad delta.
        let bad_delta = RansacParams {
            sprt: Some(SPRTConfig {
                epsilon: 0.5,
                delta: 1.0,
                t_M: 1.0,
                t_m: 0.1,
            }),
            ..bad_eps.clone()
        };
        let res_bad_delta =
            solve_pnp_ransac(&world, &image, &k, None, PnPMethod::EPnPDefault, &bad_delta)?;
        assert!(res_bad_delta.inliers.len() >= 6);

        // Reference run with no SPRT for comparison.
        let params_off = RansacParams {
            max_iterations: 30,
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: false,
            sprt: None,
        };
        let res_off = solve_pnp_ransac(
            &world,
            &image,
            &k,
            None,
            PnPMethod::EPnPDefault,
            &params_off,
        )?;
        assert!(res_off.inliers.len() >= 6);
        Ok(())
    }

    /// SPRT-on must not regress vs SPRT-off on noisy clean data, and must
    /// at minimum recover the ground-truth inliers when 30% of the points
    /// are pure pixel-grid outliers.
    #[test]
    fn test_sprt_does_not_regress() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world_inliers = scene_non_planar();
        let image_inliers = project_exact(&world_inliers, &r_gt, &t_gt);

        // 30% outliers, scene with noise on inliers but pinhole-exact projection
        // so the ground-truth pose is exact.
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

        // Baseline: no SPRT.
        let params_off = RansacParams {
            max_iterations: 200,
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: true,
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

        // SPRT on with the same seed.
        let params_on = RansacParams {
            max_iterations: 200,
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(42),
            refine: true,
            sprt: Some(SPRTConfig {
                epsilon: 0.5,
                delta: 0.01,
                t_M: 1.0,
                t_m: 0.1,
            }),
        };
        let res_on =
            solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params_on)?;

        // Both must recover the 6 inliers.
        assert!(
            res_off.inliers.len() >= 6,
            "SPRT-off only kept {} inliers",
            res_off.inliers.len()
        );
        assert!(
            res_on.inliers.len() >= 6,
            "SPRT-on only kept {} inliers",
            res_on.inliers.len()
        );
        // Both poses must be near ground truth.
        let (dr_off, dt_off) = pose_deviation(&res_off.pose, &r_gt, &t_gt);
        let (dr_on, dt_on) = pose_deviation(&res_on.pose, &r_gt, &t_gt);
        assert!(
            dr_off < 0.05 && dt_off < 0.05,
            "off-drift: ({dr_off}, {dt_off})"
        );
        assert!(dr_on < 0.05 && dt_on < 0.05, "on-drift: ({dr_on}, {dt_on})");
        Ok(())
    }

    /// A wildly optimistic SPRT prior (0.9 on a 25%-inlier scene) must not
    /// starve the run: the pre-acceptance epsilon cap keeps good hypotheses
    /// alive and the grace period stops early rejection before the first
    /// accepted model.
    #[test]
    fn test_sprt_wrong_prior_recovers_pose() -> Result<(), PnPRansacError> {
        let (r_gt, t_gt) = pose_gt();
        let world_inliers = scene_non_planar();
        let image_inliers = project_exact(&world_inliers, &r_gt, &t_gt);

        // 6 inliers + 18 outliers → 25% inlier ratio. Outliers are
        // pixel-grid points far from any true projection.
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
            reproj_threshold_px: 8.0,
            confidence: 0.99,
            random_seed: Some(3),
            refine: false,
            sprt: Some(SPRTConfig {
                epsilon: 0.9,
                delta: 0.01,
                t_M: 1.0,
                t_m: 1.0,
            }),
        };
        let res = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;

        assert!(
            res.inliers.len() >= 5,
            "wrong-prior SPRT starved the run: only {} inliers",
            res.inliers.len()
        );
        let (dr, dt) = pose_deviation(&res.pose, &r_gt, &t_gt);
        assert!(dr < 0.05 && dt < 0.05, "drift: ({dr}, {dt})");
        Ok(())
    }

    /// Full support stops sampling after the current draw: the bound
    /// `log(1-p)/log(1-w^k)` degenerates there, and no later pose can have
    /// more inliers.
    #[test]
    fn the_cap_stops_at_full_support() {
        let mut cap = PnpCap {
            required: 1000,
            max_iterations: 1000,
            confidence: 0.99,
            population: 200,
            sample_size: 5,
        };
        // 95% inliers keep the ordinary bound: ⌈ln(0.01) / ln(1 - 0.95⁵)⌉ = 4.
        cap.after_draw(1, true, 190);
        assert!(!cap.done(3) && cap.done(4));
        cap.after_draw(2, true, 200);
        assert!(!cap.done(1) && cap.done(2));
    }

    /// Full support is a count, not a ratio: above 2^24 points, one outlier
    /// short of full support rounds to `w = 1.0` in `f32`, and the cap must
    /// keep sampling there, as it did before the full-support stop existed.
    #[test]
    fn the_cap_stops_only_at_exact_full_support() {
        let population = (1 << 24) + 1;
        let support = population - 1;
        assert_eq!(support as f32 / population as f32, 1.0);
        let mut cap = PnpCap {
            required: 1000,
            max_iterations: 1000,
            confidence: 0.99,
            population,
            sample_size: 5,
        };
        cap.after_draw(1, true, support);
        assert!(!cap.done(999) && cap.done(1000));
        cap.after_draw(2, true, population);
        assert!(!cap.done(1) && cap.done(2));
    }

    #[test]
    fn an_invalid_confidence_is_rejected() {
        let (r_gt, t_gt) = pose_gt();
        let world = scene_non_planar();
        let image = project_exact(&world, &r_gt, &t_gt);
        for confidence in [0.0, 1.0, -0.1, 1.5, f32::NAN, f32::INFINITY] {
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

    /// Scores like [`ReprojectionScorer`], and checks every score it takes
    /// from a verifier's residuals against exhaustive scoring.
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

    /// A fixed number of draws.
    struct Draws(usize);

    impl Termination for Draws {
        fn done(&self, draws: usize) -> bool {
            draws >= self.0
        }

        fn on_new_best(&mut self, _support: usize, _draws: usize) {}
    }

    /// With SPRT on, a passing pose is scored from the verifier's residuals.
    /// Run through the real verifier and engine, each such score must equal
    /// exhaustive scoring, including points behind the camera and points at
    /// the threshold.
    #[test]
    fn scoring_from_sprt_residuals_matches_exhaustive_scoring() {
        let (r, t) = pose_gt();
        let mut world = scene_non_planar().to_vec();
        world.extend(scene_non_planar().map(|p| Vec3AF32::new(1.5 * p.x, 1.5 * p.y, p.z + 0.1)));
        let mut image = project_exact(&world, &r, &t);
        // An outlier, a point behind the camera, and points straddling 8 px.
        world.push(world[0]);
        image.push(Vec2F32::new(image[0].x + 40.0, image[0].y));
        world.push(Vec3AF32::new(0.0, 0.0, -3.0));
        image.push(Vec2F32::new(640.0, 480.0));
        for dx in [7.999, 8.0, 8.001] {
            world.push(world[1]);
            image.push(Vec2F32::new(image[1].x + dx, image[1].y));
        }
        let k = k_default();
        let (intr_x, intr_y) = intrinsics_as_vectors(&k);
        let base = PnPMethod::AP3PDefault;
        let mut problem = PnpProblem {
            world: &world,
            image: &image,
            k: &k,
            distortion: None,
            base: &base,
            is_ap3p: true,
            sample_size: AP3P_SAMPLE_SIZE,
            intr_x,
            intr_y,
            w_min: Vec::new(),
            i_min: Vec::new(),
            draws: 0,
            candidates: Vec::new(),
        };
        let n = world.len();
        let sprt = SPRTConfig {
            epsilon: 0.5,
            delta: 0.01,
            t_M: 1.0,
            t_m: 1.0,
        };
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: SprtVerifier::new(sprt, 64.0, n, AP3P_SAMPLE_SIZE, 0),
            scorer: CheckedReuse {
                scorer: ReprojectionScorer { threshold_px: 8.0 },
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
}
