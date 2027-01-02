//! # Two-View Initialization
//!
//! Recovers relative camera pose (R, t) and 3D structure from 2D correspondences.
//!
//! ## Pipeline
//!
//! ```text
//! Correspondences (pixel space)
//!     │
//!     │   ── rayon::join ──────────────────────────────────────────────
//!     ├─→ RANSAC + 7-point fundamental → F → enforce(σ,σ,0) → E (default)
//!     │   (NEON Sampson scoring in pixel space; LO-RANSAC)
//!     │   *or* 5-point Nistér → E (on-manifold by construction) if the
//!     │   builder is given an [`EssentialNister5ptSolver`] (translation-
//!     │   priority path)
//!     │
//!     └─→ RANSAC + 4-point → H → multiple (R,t,n) candidates
//!         (NEON H-reproj scoring; stagnation early-exit @ 200 iters)
//!     │   ────────────────────────────────────────────────────────────
//!     ▼
//! Model selection: H wins if H_inliers > 0.8 × epipolar_inliers (planar scene).
//! Otherwise the epipolar pose stands if it explains the epipolar inliers. If it
//! does not, or if H's best poses tie, the pose that explains more matches wins.
//! A camera that only turns gives an error of its own
//!     │
//!     ▼
//! Cheirality vote (4 candidates from E, ≥4 from H):
//!     ├─→ count_cheirality_fast — closed-form midpoint depths, no SVD
//!     └─→ winner-only triangulate_inliers — full 4×4 SVD per inlier
//!     │
//!     ▼
//! LM refinement (R, t) on Σ Sampson² over inliers, anneal-tight inlier set
//!     │
//!     ▼
//! (R, t_direction, 3D points)   ← translation scale is lost (quotient of SE(3))
//! ```
//!
//! The output translation is a **unit vector** (direction only). Scale is irrecoverable
//! from two views alone — this is the SE(3) → essential manifold quotient in action.
//!
//! ## Solver choice
//!
//! Three epipolar solvers ship with this crate; the builder picks one:
//! - [`Fundamental7ptSolver`] (default) — seven-point pixel-space hypotheses,
//!   scoring all real roots and refining with the eight-point solver. Returns
//!   [`TwoViewModel::Fundamental`]. A seven-match sample is all-inlier more
//!   often than an eight-match one, so it needs fewer draws: on the 4950 St
//!   Peter's Square pairs of the CVPR 2020 RANSAC tutorial (3 seeds) the
//!   estimator reaches pose mAA@10° 0.451 in 0.87 ms (median), against 0.425
//!   in 1.25 ms with the eight-point solver.
//! - [`Fundamental8ptSolver`] — the original eight-point sampling strategy.
//! - [`EssentialNister5ptSolver`] — stays on the E manifold by construction (no
//!   σ-projection round-trip), preserving translation-direction accuracy at the
//!   cost of a slower per-sample polynomial solve. Returns
//!   [`TwoViewModel::Essential`].
//!
//! ```ignore
//! use kornia_3d::pose::{TwoViewEstimator, EssentialNister5ptSolver};
//!
//! // Default — 7-point fundamental + LM refinement.
//! let est = TwoViewEstimator::default();
//!
//! // Translation-priority — opt into the 5-point essential solver.
//! let est = TwoViewEstimator::builder()
//!     .epipolar_solver(EssentialNister5ptSolver::default())
//!     .build();
//! ```
//!
//! The variant returned in [`TwoViewResult::model`] reflects which solver ran, not
//! a downstream contract — both paths produce the same `(R, t, inliers)` shape.
//! Pose-only consumers should not branch on the variant.
//!
//! ## Performance
//!
//! The pipeline composes four independent wins over a serial scalar baseline:
//! parallel F+H RANSAC (`rayon::join`), NEON 2-lane f64 inner scorers (Sampson +
//! H-reproj on SoA-laid x/y arrays), a stagnation early-exit on H-RANSAC (which
//! can't tighten its adaptive cap on non-planar scenes), and a cheap-then-full
//! cheirality vote that replaces 4 × N SVDs with 1 × M SVDs (M = winner inliers).

#![allow(clippy::needless_range_loop)]

use crate::pose::fundamental::FundamentalError;
use crate::pose::lm_pose::{fundamental_from_rt, refine_pose_lm, LmPoseConfig};
use crate::pose::triangulation::{triangulate_inliers, TriangulateParams, TriangulationConfig};
use crate::pose::{
    decompose_essential, decompose_homography, enforce_essential_constraints,
    essential_from_fundamental, HomographyError,
};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64, SO3F64};
use rand::{rngs::ChaCha12Rng, Rng, SeedableRng};

mod lo_lm;
mod local_optimization;
mod ransac;
#[cfg(test)]
mod tests;

use crate::ransac::residuals::{coeffs, sampson, transfer, Soa};
use crate::ransac::TerminationReason;
pub use ransac::{
    ransac_essential_5pt, ransac_essential_5pt_guided, ransac_essential_5pt_guided_with_rng,
    ransac_essential_5pt_normalized, ransac_essential_5pt_normalized_guided,
    ransac_essential_5pt_normalized_guided_with_rng, ransac_essential_5pt_normalized_with_rng,
    ransac_essential_5pt_with_rng, ransac_fundamental, ransac_fundamental_8point,
    ransac_fundamental_8point_guided, ransac_fundamental_8point_guided_with_rng,
    ransac_fundamental_8point_with_rng, ransac_fundamental_guided,
    ransac_fundamental_guided_with_rng, ransac_fundamental_with_rng, ransac_homography,
    ransac_homography_guided, ransac_homography_guided_with_rng, ransac_homography_with_rng,
};

/// Errors returned by two-view estimation utilities.
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum TwoViewError {
    /// Input correspondences are invalid or insufficient.
    #[error("Need at least {required} correspondences and equal lengths")]
    InvalidInput {
        /// Minimum required correspondences for the chosen model.
        required: usize,
    },
    /// RANSAC failed to find a valid model.
    #[error("RANSAC failed to find a valid model")]
    RansacFailure,
    /// The guided-sampling options are invalid (see
    /// [`crate::ransac::sampling`]).
    #[error(transparent)]
    Guidance(#[from] crate::ransac::GuidanceError),
    /// Requested RANSAC confidence is outside the open unit interval.
    #[error(
        "RANSAC confidence must be finite and strictly between zero and one, got {confidence}"
    )]
    InvalidConfidence {
        /// Invalid requested confidence.
        confidence: f64,
    },
    /// Requested RANSAC threshold is negative or non-finite.
    #[error("RANSAC threshold must be finite and non-negative, got {threshold}")]
    InvalidThreshold {
        /// Invalid requested threshold.
        threshold: f64,
    },
    /// Two candidate poses triangulate similar inlier counts (within
    /// `cheirality_ambiguity_max`), so the recovered pose is not uniquely
    /// determined — typical of a plane, whose homography has two valid poses,
    /// or of little parallax. Caller should request another frame pair rather
    /// than trust the winner. For a camera that only turns see
    /// [`Self::PureRotation`].
    #[error(
        "cheirality ambiguous: second-best candidate has {second} of {best} inliers (ratio {ratio:.2} > {max_ratio:.2})"
    )]
    AmbiguousCheirality {
        /// Best candidate's cheirality-inlier count.
        best: usize,
        /// Runner-up's cheirality-inlier count.
        second: usize,
        /// Observed second/best ratio.
        ratio: f64,
        /// Configured maximum allowed ratio.
        max_ratio: f64,
    },
    /// A camera that only turned explains the matches as well as the pose found,
    /// or as the epipolar model if no pose was found, so they do not determine a
    /// translation. Caller should wait for more motion between the views.
    ///
    /// [`TwoViewEstimator`] tests this with the rotation fitted to the
    /// homography's inliers. The test does not run if the homography is turned
    /// off (a non-finite `homography_inlier_ratio`) or its RANSAC finds no model:
    /// a camera that only turns then gives another error, or a pose whose
    /// translation means nothing.
    #[error("The camera only turned or moved too little to determine a translation")]
    PureRotation,
    /// SVD or other numerical decomposition failed (input may contain NaN/Inf).
    #[error("Numerical decomposition failed")]
    NumericalFailure,
    /// Fundamental estimation failed.
    #[error("Fundamental estimation error: {0}")]
    Fundamental(#[from] FundamentalError),
    /// Homography estimation failed.
    #[error("Homography estimation error: {0}")]
    Homography(#[from] HomographyError),
}

/// Parameters for RANSAC model estimation.
#[derive(Clone, Copy, Debug)]
pub struct RansacParams {
    /// Maximum number of RANSAC minimal-sample draws.
    pub max_iterations: usize,
    /// Inclusive inlier threshold (`error <= threshold`, unsquared) in the
    /// entry point's coordinate units: pixels for [`ransac_fundamental`],
    /// [`ransac_fundamental_8point`], [`ransac_essential_5pt`], and
    /// [`ransac_homography`]; normalized image units for
    /// [`ransac_essential_5pt_normalized`].
    pub threshold: f64,
    /// Minimum number of inliers required for acceptance. A best model with
    /// fewer does not tighten the adaptive stopping cap, so sampling goes on
    /// (up to `max_iterations`) while no model would be accepted.
    pub min_inliers: usize,
    /// Optional RNG seed for deterministic runs (`Some(0)` by default;
    /// `None` draws a random seed).
    pub random_seed: Option<u64>,
    /// Probability of sampling at least one all-inlier minimal set, finite
    /// and strictly in `(0, 1)`. Default `0.999999` ([`Self::DEFAULT`]);
    /// [`Self::DEFAULT_HOMOGRAPHY`] keeps `0.9999`.
    pub confidence: f64,
    /// If true (default), use the refinement schedule selected by `auto_refit`.
    /// In the default full schedule, each minimal model that beats all
    /// earlier minimal models is locally optimized, from draw
    /// `min(25, max_iterations)` on for fundamental and essential; for
    /// homography only one with more inliers than any model optimized before,
    /// from draw `min(50, max_iterations)` on. Each preset has its own local
    /// optimization
    /// (inner-RANSAC least squares for fundamental, inner-RANSAC linear fits
    /// refined by Levenberg–Marquardt in `(R, t)` for essential, annealed DLT
    /// refits for homography); fundamental estimation then runs DEGENSAC. A
    /// locally optimized model replaces the winner only if it strictly
    /// improves the `(inlier_count, -residual_sum)` objective. Last, the
    /// winner is polished once (Cauchy Levenberg–Marquardt for fundamental and
    /// essential, a DLT on the tight core for homography) and the polished
    /// model is returned unless it keeps fewer than `min_inliers`. The
    /// result's mask, count and residual sum are the returned model's. The
    /// adaptive stopping bound tightens with the support of the locally
    /// optimized models accepted during sampling, so a run with `refit` can
    /// stop earlier than one without and, on some seeds, return fewer
    /// inliers; the final polish runs after sampling and does not change when
    /// it stops. `false` returns the best minimal-sample model.
    pub refit: bool,
    /// With [`Self::refit`], choose refinement once from the requested draw
    /// cap. Defaults to false (the full schedule described above). Adaptive
    /// stopping does not change the choice. Crossing a cutoff can increase
    /// latency abruptly and change the returned model.
    ///
    /// Python exposes this option on the standalone estimation functions.
    /// Its higher-level `TwoViewEstimator` keeps the default schedule.
    ///
    /// At small caps, fit twice on at most 128 matches, first broadly and
    /// then tightly, without in-loop LO or DEGENSAC. At intermediate caps,
    /// optimize the winning seed once after sampling. Larger caps use full LO.
    ///
    /// | Model | Two fits through | Final-only LO through |
    /// |---|---:|---:|
    /// | Essential | 5 | 20 (one inner repetition and capped polish) |
    /// | Fundamental | 50 | 150 (all repetitions, no DEGENSAC) |
    /// | Homography | 100 | 1000 (annealed DLT capped at 128) |
    pub auto_refit: bool,
}

impl RansacParams {
    /// Pixel-space defaults: 1000 iterations, 0.5 px, 15 inliers, seed 0,
    /// confidence 0.999999, LO-RANSAC (`refit`). The threshold is the best
    /// LO-RANSAC threshold for [`ransac_fundamental`] on the St Peter's Square
    /// tuning pairs of the CVPR 2020 RANSAC tutorial (#1463), and
    /// [`TwoViewEstimator`] uses it in its epipolar arm.
    /// [`ransac_essential_5pt`] has its own threshold,
    /// [`Self::DEFAULT_ESSENTIAL`].
    ///
    /// The confidence is above the textbook `0.9999` because, with LO-RANSAC,
    /// the polished support tightens the adaptive bound after the first
    /// all-inlier samples, and fundamental and essential accuracy keeps
    /// improving with more of them. On the tuning pairs, `0.999999` with 1000
    /// iterations is as accurate as `0.9999` with 2000, and faster.
    ///
    /// Homographies have their own defaults:
    /// [`Self::DEFAULT_HOMOGRAPHY`] for [`ransac_homography`] and
    /// [`TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC`] for the estimator's
    /// homography arm.
    pub const DEFAULT: Self = Self {
        max_iterations: 1000,
        threshold: 0.5,
        min_inliers: 15,
        random_seed: Some(0),
        confidence: 0.999999,
        refit: true,
        auto_refit: false,
    };

    /// Defaults for [`ransac_homography`]: a 16 px threshold with 2000
    /// iterations and confidence `0.9999`. The final polish refits on the
    /// matches within half the threshold, so the loose threshold selects and
    /// the 8 px core fits: on the HPatchesSeq and HEB Yorkminster evaluation
    /// pairs (#1463) this is more accurate at equal time than the previous
    /// 4 px without the polish, while 16 px without it collapses: with
    /// `refit: false` pass a tighter threshold (Python `find_homography`
    /// uses 4 px when `refit=False` and no threshold is given). A higher
    /// confidence costs time and gains nothing there, unlike
    /// [`Self::DEFAULT`]'s fundamental and essential presets.
    pub const DEFAULT_HOMOGRAPHY: Self = Self {
        max_iterations: 2000,
        threshold: 16.0,
        confidence: 0.9999,
        ..Self::DEFAULT
    };

    /// Defaults for [`ransac_essential_5pt`]: [`Self::DEFAULT`] with a
    /// 0.75 px threshold, the best one for the essential preset's inner-RANSAC
    /// local optimization and final polish on the St Peter's Square tuning
    /// pairs (#1463).
    pub const DEFAULT_ESSENTIAL: Self = Self {
        threshold: 0.75,
        ..Self::DEFAULT
    };

    /// Normalized-coordinate defaults for [`ransac_essential_5pt_normalized`]:
    /// threshold `7.5e-4` in normalized image units (≈ 0.75 px at
    /// f = 1000 px, matching [`Self::DEFAULT_ESSENTIAL`]).
    pub const DEFAULT_NORMALIZED: Self = Self {
        threshold: 7.5e-4,
        ..Self::DEFAULT
    };
}

impl Default for RansacParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Result of a two-view RANSAC model fit.
///
/// Candidates are ranked lexicographically by higher [`Self::inlier_count`]
/// first, then lower [`Self::residual_sum`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RansacResult<M> {
    /// Estimated model.
    pub model: M,
    /// Per-point inlier mask of [`Self::model`].
    pub inliers: Vec<bool>,
    /// Total inlier count of [`Self::model`] (higher is better).
    pub inlier_count: usize,
    /// Sum of squared inlier residuals of [`Self::model`] in the entry point's
    /// squared coordinate units (lower is better; tie-breaker for equal
    /// [`Self::inlier_count`]).
    pub residual_sum: f64,
    /// Number of minimal-sample draws actually executed before stopping.
    pub num_iterations: usize,
    /// Why the sampling loop stopped.
    pub termination_reason: TerminationReason,
}

/// Two-view model selected during estimation.
#[derive(Clone, Copy, Debug)]
pub enum TwoViewModel {
    /// Fundamental matrix model (pixel space).
    Fundamental(Mat3F64),
    /// Essential matrix model (metric/camera space) — emitted when the
    /// builder is configured with [`EssentialNister5ptSolver`].
    Essential(Mat3F64),
    /// Homography model (pixel space).
    Homography(Mat3F64),
}

/// Output of an [`EpipolarSolver`] — the inputs the downstream cheirality and
/// refinement stages need from any epipolar arm of the F-vs-H race.
pub struct EpipolarFit {
    /// Essential matrix used to decompose into 4 candidate `(R, t)` poses.
    /// For 8pt this is the σ-equalized lift of the F in `model`; for 5pt this
    /// equals the E in `model`.
    pub e: Mat3F64,
    /// Variant tag identifying which solver produced the fit. Carried into
    /// [`TwoViewResult::model`] so callers can inspect what ran without
    /// branching on solver type.
    pub model: TwoViewModel,
    /// Per-input-correspondence inlier mask.
    pub inliers: Vec<bool>,
    /// Cached inlier popcount.
    pub inlier_count: usize,
    /// Residual threshold the solver classified inliers at, as a Sampson
    /// distance in pixels — fed to a downstream [`PoseRefiner`] for derived
    /// sub-thresholds (e.g. its annealing), and the distance up to which a pose
    /// explains a match when the two models' poses are compared.
    pub residual_threshold: f64,
}

/// Strategy for the epipolar arm of the F-vs-H race in [`TwoViewEstimator`].
///
/// Three implementations ship in this crate:
/// - [`Fundamental7ptSolver`] — seven-point F with eight-point refinement.
/// - [`Fundamental8ptSolver`] — pixel-space 8-point F + (σ, σ, 0) lift to E.
/// - [`EssentialNister5ptSolver`] — calibrated 5-point Nistér E (on-manifold).
///
/// Implement this trait to plug in a custom solver (e.g. USAC, MAGSAC).
pub trait EpipolarSolver: Send + Sync {
    /// Run the solver's RANSAC and return the essential matrix used for
    /// decomposition, plus the per-correspondence inlier mask.
    fn estimate(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
    ) -> Result<EpipolarFit, TwoViewError>;

    /// [`Self::estimate`] drawing every RANSAC sample from `rng` instead of
    /// the solver's own seed.
    ///
    /// The default ignores `rng` and calls [`Self::estimate`], so a custom
    /// solver keeps working, with its own seeding, until it overrides this.
    /// The built-in solvers override it with their `_with_rng` RANSAC. A
    /// caller holding a typed RNG passes `&mut rng`.
    fn estimate_with_rng(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        _rng: &mut dyn Rng,
    ) -> Result<EpipolarFit, TwoViewError> {
        self.estimate(x1, x2, k1, k2)
    }
}

/// The epipolar fit of a fundamental-matrix RANSAC result, lifted to the
/// essential manifold with the intrinsics.
fn fundamental_fit(
    res: RansacResult<Mat3F64>,
    k1: &Mat3F64,
    k2: &Mat3F64,
    residual_threshold: f64,
) -> Result<EpipolarFit, TwoViewError> {
    let f = res.model;
    let e_raw = essential_from_fundamental(&f, k1, k2);
    let e = enforce_essential_constraints(&e_raw).ok_or(TwoViewError::NumericalFailure)?;
    Ok(EpipolarFit {
        e,
        model: TwoViewModel::Fundamental(f),
        inliers: res.inliers,
        inlier_count: res.inlier_count,
        residual_threshold,
    })
}

/// Eight-point fundamental matrix solver. Pixel-space normalization and
/// σ-equalization on the F → E lift. Faster linear solve than the 5-point
/// path; cleaner rotation; translation absorbs some noise from the
/// `(σ, σ, 0)` clipping. Opt in via [`TwoViewEstimatorBuilder::epipolar_solver`];
/// the default is [`Fundamental7ptSolver`].
#[derive(Clone, Debug, Default)]
pub struct Fundamental8ptSolver {
    /// RANSAC parameters for the F-fit.
    pub ransac: RansacParams,
}

impl EpipolarSolver for Fundamental8ptSolver {
    fn estimate(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
    ) -> Result<EpipolarFit, TwoViewError> {
        let res = ransac_fundamental_8point(x1, x2, &self.ransac)?;
        fundamental_fit(res, k1, k2, self.ransac.threshold)
    }

    fn estimate_with_rng(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        mut rng: &mut dyn Rng,
    ) -> Result<EpipolarFit, TwoViewError> {
        let res = ransac_fundamental_8point_with_rng(x1, x2, &self.ransac, &mut rng)?;
        fundamental_fit(res, k1, k2, self.ransac.threshold)
    }
}

/// Seven-point fundamental matrix strategy with eight-point inlier refinement.
///
/// Default solver in [`TwoViewEstimator::builder`]. Hypotheses are fitted
/// in pixel space, screened with the oriented epipolar constraint as in
/// [`ransac_fundamental`], and the resulting fundamental matrix is lifted to
/// the essential manifold using the supplied intrinsics.
#[derive(Clone, Debug, Default)]
pub struct Fundamental7ptSolver {
    /// RANSAC parameters for the fundamental fit.
    pub ransac: RansacParams,
}

impl EpipolarSolver for Fundamental7ptSolver {
    fn estimate(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
    ) -> Result<EpipolarFit, TwoViewError> {
        let res = ransac_fundamental(x1, x2, &self.ransac)?;
        fundamental_fit(res, k1, k2, self.ransac.threshold)
    }

    fn estimate_with_rng(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        mut rng: &mut dyn Rng,
    ) -> Result<EpipolarFit, TwoViewError> {
        let res = ransac_fundamental_with_rng(x1, x2, &self.ransac, &mut rng)?;
        fundamental_fit(res, k1, k2, self.ransac.threshold)
    }
}

/// Nistér five-point essential solver. Calibrated rays; on-manifold by
/// construction (no σ-clipping round-trip); preserves translation-direction
/// accuracy at the cost of a 10-degree polynomial solve per RANSAC sample.
/// Opt in via [`TwoViewEstimatorBuilder::epipolar_solver`].
#[derive(Clone, Debug, Default)]
pub struct EssentialNister5ptSolver {
    /// RANSAC parameters for the E-fit.
    pub ransac: RansacParams,
}

impl EpipolarSolver for EssentialNister5ptSolver {
    fn estimate(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
    ) -> Result<EpipolarFit, TwoViewError> {
        let res = ransac_essential_5pt(x1, x2, k1, k2, &self.ransac)?;
        Ok(essential_fit(res, self.ransac.threshold))
    }

    fn estimate_with_rng(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        mut rng: &mut dyn Rng,
    ) -> Result<EpipolarFit, TwoViewError> {
        let res = ransac_essential_5pt_with_rng(x1, x2, k1, k2, &self.ransac, &mut rng)?;
        Ok(essential_fit(res, self.ransac.threshold))
    }
}

/// The epipolar fit of a five-point essential RANSAC result.
fn essential_fit(res: RansacResult<Mat3F64>, residual_threshold: f64) -> EpipolarFit {
    let e = res.model;
    // 5pt produces an E that already satisfies the manifold constraints
    // exactly (algebraic by construction). Skip enforce_essential_constraints
    // to avoid an SVD round-trip that can only add noise.
    EpipolarFit {
        e,
        model: TwoViewModel::Essential(e),
        inliers: res.inliers,
        inlier_count: res.inlier_count,
        residual_threshold,
    }
}

/// Inputs handed to a [`PoseRefiner`]. Bundled into a struct so the trait
/// signature stays stable as the pipeline evolves.
pub struct RefineContext<'a> {
    /// Full input correspondences in view 1 (pixel space).
    pub x1: &'a [Vec2F64],
    /// Full input correspondences in view 2 (pixel space).
    pub x2: &'a [Vec2F64],
    /// View-1 intrinsics.
    pub k1: &'a Mat3F64,
    /// View-2 intrinsics.
    pub k2: &'a Mat3F64,
    /// Per-input-correspondence inlier mask from the winning model's RANSAC.
    pub inliers: &'a [bool],
    /// Cached popcount of `inliers`.
    pub inlier_count: usize,
    /// Base inlier threshold the winning model used (for deriving annealed
    /// sub-thresholds).
    pub residual_threshold: f64,
    /// Tag identifying the winning model — refiners may want to behave
    /// differently for homography vs epipolar inlier sets.
    pub model: TwoViewModel,
}

/// Strategy for nonlinear `(R, t)` refinement after the cheirality vote.
///
/// Two implementations ship in this crate:
/// - [`LmRefiner`] — Levenberg-Marquardt on Σ Sampson² with optional
///   threshold-annealed polish (OpenCV USAC LO+ pattern).
/// - [`NoopRefiner`] — pass-through; useful for measuring raw F/E pipeline
///   accuracy or when the caller owns its own downstream refinement.
pub trait PoseRefiner: Send + Sync {
    /// Refine the pose. Implementations must never return a worse pose than
    /// they were given (LM has this property by construction; pass-through
    /// returns the input).
    fn refine(&self, r: Mat3F64, t: Vec3F64, ctx: &RefineContext<'_>) -> (Mat3F64, Vec3F64);
}

/// Levenberg-Marquardt refiner with optional threshold-annealed polish.
///
/// Pass 1 runs LM on the full RANSAC inlier set. Subsequent passes (one per
/// entry in `anneal_thresholds`) re-classify inliers at a tighter Sampson
/// threshold (`anneal_thresholds[i] * ctx.residual_threshold`) and re-run LM
/// on the cleaner subset. Annealing only fires for epipolar models —
/// homography inlier sets live in pixel-reproj space and use a different
/// threshold scale.
///
/// This is OpenCV USAC's LO+ inner loop and the largest accuracy lever between
/// kornia-rs and OpenCV USAC.
#[derive(Clone, Debug)]
pub struct LmRefiner {
    /// LM solver knobs (max iters, tolerances).
    pub config: LmPoseConfig,
    /// Multipliers applied to `ctx.residual_threshold` for the annealed
    /// polish passes. Empty disables annealing. Default `[0.5, 0.25]`.
    pub anneal_thresholds: Vec<f64>,
    /// Minimum inlier count required to admit an annealed pass — below this
    /// the residual set is too small to reliably constrain the 5-DOF problem.
    /// Default 30.
    pub anneal_min_inliers: usize,
}

impl Default for LmRefiner {
    fn default() -> Self {
        Self {
            config: LmPoseConfig::default(),
            anneal_thresholds: vec![0.5, 0.25],
            anneal_min_inliers: 30,
        }
    }
}

impl PoseRefiner for LmRefiner {
    fn refine(&self, r: Mat3F64, t: Vec3F64, ctx: &RefineContext<'_>) -> (Mat3F64, Vec3F64) {
        let n_inl = ctx.inlier_count;
        if n_inl < 6 {
            return (r, t);
        }
        let mut x1_inl: Vec<Vec2F64> = Vec::with_capacity(n_inl);
        let mut x2_inl: Vec<Vec2F64> = Vec::with_capacity(n_inl);
        // SoA companion for the NEON Sampson scorer used by the anneal passes.
        let mut x1i_x: Vec<f64> = Vec::with_capacity(n_inl);
        let mut x1i_y: Vec<f64> = Vec::with_capacity(n_inl);
        let mut x2i_x: Vec<f64> = Vec::with_capacity(n_inl);
        let mut x2i_y: Vec<f64> = Vec::with_capacity(n_inl);
        for (i, &is_inl) in ctx.inliers.iter().enumerate() {
            if is_inl {
                x1_inl.push(ctx.x1[i]);
                x2_inl.push(ctx.x2[i]);
                x1i_x.push(ctx.x1[i].x);
                x1i_y.push(ctx.x1[i].y);
                x2i_x.push(ctx.x2[i].x);
                x2i_y.push(ctx.x2[i].y);
            }
        }

        let (mut r_cur, mut t_cur) =
            refine_pose_lm(r, t, &x1_inl, &x2_inl, ctx.k1, ctx.k2, &self.config);

        let do_anneal = matches!(
            ctx.model,
            TwoViewModel::Fundamental(_) | TwoViewModel::Essential(_)
        ) && !self.anneal_thresholds.is_empty();
        if !do_anneal {
            return (r_cur, t_cur);
        }

        // Tighter passes start near-optimal — halve the iteration budget.
        let mut tight_cfg = self.config;
        tight_cfg.max_iters = (self.config.max_iters / 2).max(3);
        let k1_inv = ctx.k1.inverse();
        let k2_inv_t = ctx.k2.inverse().transpose();
        let mut tight_mask = vec![false; x1_inl.len()];
        let mut x1_tight: Vec<Vec2F64> = Vec::with_capacity(x1_inl.len());
        let mut x2_tight: Vec<Vec2F64> = Vec::with_capacity(x1_inl.len());
        for &mult in &self.anneal_thresholds {
            let tight_t = ctx.residual_threshold * mult;
            let tight_t_sq = tight_t * tight_t;
            let f_cur = fundamental_from_rt(&r_cur, &t_cur, &k1_inv, &k2_inv_t);
            let (n_tight, _) = sampson::score_inclusive(
                &coeffs(&f_cur),
                Soa::new(&x1i_x, &x1i_y, &x2i_x, &x2i_y),
                tight_t_sq,
                &mut tight_mask,
            );
            if n_tight < self.anneal_min_inliers {
                break;
            }
            x1_tight.clear();
            x2_tight.clear();
            for (k, &keep) in tight_mask.iter().enumerate() {
                if keep {
                    x1_tight.push(x1_inl[k]);
                    x2_tight.push(x2_inl[k]);
                }
            }
            let (r_new, t_new) = refine_pose_lm(
                r_cur, t_cur, &x1_tight, &x2_tight, ctx.k1, ctx.k2, &tight_cfg,
            );
            r_cur = r_new;
            t_cur = t_new;
        }
        (r_cur, t_cur)
    }
}

/// Identity refiner — returns the cheirality-vote pose unchanged.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopRefiner;

impl PoseRefiner for NoopRefiner {
    fn refine(&self, r: Mat3F64, t: Vec3F64, _ctx: &RefineContext<'_>) -> (Mat3F64, Vec3F64) {
        (r, t)
    }
}

/// Configured two-view pose estimator. Build via [`TwoViewEstimator::builder`]
/// or take defaults via `TwoViewEstimator::default()`.
///
/// ```ignore
/// use kornia_3d::pose::{TwoViewEstimator, EssentialNister5ptSolver, NoopRefiner};
///
/// let est = TwoViewEstimator::builder()
///     .epipolar_solver(EssentialNister5ptSolver::default())
///     .refiner(NoopRefiner)
///     .build();
/// let result = est.estimate(&pts1, &pts2, &k1, &k2)?;
/// # Ok::<_, kornia_3d::pose::TwoViewError>(())
/// ```
pub struct TwoViewEstimator {
    epipolar: Box<dyn EpipolarSolver>,
    homography_ransac: RansacParams,
    homography_inlier_ratio: f64,
    triangulation: TriangulationConfig,
    refiner: Box<dyn PoseRefiner>,
}

impl Default for TwoViewEstimator {
    fn default() -> Self {
        TwoViewEstimator::builder().build()
    }
}

impl TwoViewEstimator {
    /// RANSAC settings of the homography arm in [`Self::builder`]:
    /// [`RansacParams::DEFAULT`] with 2000 iterations, a 1 px threshold,
    /// `confidence: 0.99` and `refit: true`. Without the refit the four-point homography
    /// undercounts a noisy plane's inliers and loses the model selection to
    /// F; at the epipolar arm's 0.5 px it does too. A larger threshold, such
    /// as 4 px, makes it win on
    /// non-planar scenes instead (57 of 300 St Peter's Square tuning pairs,
    /// pose mAA@10° 0.30 against 0.54). The homography arm also applies a
    /// 200-draw stagnation early exit (not applied to standalone
    /// [`ransac_homography`]).
    pub const DEFAULT_HOMOGRAPHY_RANSAC: RansacParams = RansacParams {
        max_iterations: 2000,
        threshold: 1.0,
        confidence: 0.99,
        refit: true,
        ..RansacParams::DEFAULT
    };

    /// Default model-selection ratio in [`Self::builder`]: the homography wins
    /// the inlier vote when its count exceeds this fraction of the epipolar one.
    pub const DEFAULT_HOMOGRAPHY_INLIER_RATIO: f64 = 0.8;

    /// Start a builder with default settings: 7-point fundamental solver with
    /// [`RansacParams::DEFAULT`], homography arm with
    /// [`Self::DEFAULT_HOMOGRAPHY_RANSAC`], LM refinement with `[0.5, 0.25]`
    /// annealing, default triangulation parameters.
    pub fn builder() -> TwoViewEstimatorBuilder {
        TwoViewEstimatorBuilder::default()
    }
}

/// Builder for [`TwoViewEstimator`]. Defaults documented on
/// [`TwoViewEstimator::builder`].
pub struct TwoViewEstimatorBuilder {
    epipolar: Box<dyn EpipolarSolver>,
    homography_ransac: RansacParams,
    homography_inlier_ratio: f64,
    triangulation: TriangulationConfig,
    refiner: Box<dyn PoseRefiner>,
}

impl Default for TwoViewEstimatorBuilder {
    fn default() -> Self {
        Self {
            epipolar: Box::new(Fundamental7ptSolver::default()),
            homography_ransac: TwoViewEstimator::DEFAULT_HOMOGRAPHY_RANSAC,
            homography_inlier_ratio: TwoViewEstimator::DEFAULT_HOMOGRAPHY_INLIER_RATIO,
            triangulation: TriangulationConfig::default(),
            refiner: Box::new(LmRefiner::default()),
        }
    }
}

impl TwoViewEstimatorBuilder {
    /// Plug in the epipolar solver for the F-vs-H race's epipolar arm.
    pub fn epipolar_solver(mut self, solver: impl EpipolarSolver + 'static) -> Self {
        self.epipolar = Box::new(solver);
        self
    }

    /// Plug in the post-cheirality pose refiner.
    pub fn refiner(mut self, refiner: impl PoseRefiner + 'static) -> Self {
        self.refiner = Box::new(refiner);
        self
    }

    /// Skip the post-cheirality pose refinement. Equivalent to
    /// `.refiner(NoopRefiner)`.
    ///
    /// The RANSAC arms keep their LO-RANSAC, which for
    /// [`EssentialNister5ptSolver`] is a robust Levenberg–Marquardt during
    /// sampling. To run no nonlinear refinement at all, also pass solvers and
    /// homography parameters with `refit: false`.
    pub fn no_refinement(self) -> Self {
        self.refiner(NoopRefiner)
    }

    /// RANSAC parameters for the homography arm.
    pub fn homography_ransac(mut self, ransac: RansacParams) -> Self {
        self.homography_ransac = ransac;
        self
    }

    /// Inlier-ratio threshold for preferring H over the epipolar model without
    /// comparing their poses: `H_inliers > ratio * epipolar_inliers`. Below it
    /// the homography can still win if there is an epipolar pose, that pose
    /// explains less than 95 % of the epipolar inliers, and the homography's
    /// explains more matches. A non-finite ratio, such as `f64::INFINITY`, turns
    /// the homography off, and with it the test for a camera that only turns.
    pub fn homography_inlier_ratio(mut self, ratio: f64) -> Self {
        self.homography_inlier_ratio = ratio;
        self
    }

    /// Triangulation-backed candidate-pose validation settings.
    pub fn triangulation(mut self, config: TriangulationConfig) -> Self {
        self.triangulation = config;
        self
    }

    /// Finalize the builder.
    pub fn build(self) -> TwoViewEstimator {
        TwoViewEstimator {
            epipolar: self.epipolar,
            homography_ransac: self.homography_ransac,
            homography_inlier_ratio: self.homography_inlier_ratio,
            triangulation: self.triangulation,
            refiner: self.refiner,
        }
    }
}

/// Output of two-view pose estimation.
#[derive(Clone, Debug)]
pub struct TwoViewResult {
    /// Selected model.
    pub model: TwoViewModel,
    /// Rotation that maps camera-1 coordinates into camera 2:
    /// `X_cam2 = rotation · X_cam1 + translation`.
    pub rotation: Mat3F64,
    /// Unit-norm translation direction in camera-2 coordinates, in the same
    /// convention as [`Self::rotation`]. Monocular scale is unobservable.
    pub translation: Vec3F64,
    /// Inliers triangulated with [`Self::rotation`] and [`Self::translation`],
    /// in camera-1 coordinates. Only points in front of both cameras with
    /// enough parallax are kept. If the refined pose keeps fewer than
    /// [`TriangulationConfig::min_cheirality_count`] (at least one), the result
    /// holds the cheirality vote's pose and its points instead.
    pub points3d: Vec<Vec3F64>,
    /// Index into the input `x1`/`x2` arrays for each point in `points3d`.
    pub inlier_indices: Vec<usize>,
    /// Inlier mask from the selected model's RANSAC.
    pub inliers: Vec<bool>,
}

impl TwoViewResult {
    /// Median parallax angle in degrees between inlier bearing vectors.
    ///
    /// Unprojects each inlier point pair to bearings through `camera`, then
    /// computes the angle between them. Pairs `camera` cannot unproject are
    /// skipped. Returns the median of these angles, or 0.0 if there are no
    /// valid inliers.
    pub fn median_parallax_deg<C: crate::camera::CameraModel + ?Sized>(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        camera: &C,
    ) -> f64 {
        let mut angles: Vec<f64> = self
            .inlier_indices
            .iter()
            .filter(|&&i| i < x1.len() && i < x2.len())
            .filter_map(|&i| {
                let b1 = camera.unproject(&x1[i])?;
                let b2 = camera.unproject(&x2[i])?;
                Some(b1.dot(b2).clamp(-1.0, 1.0).acos().to_degrees())
            })
            .collect();
        if angles.is_empty() {
            return 0.0;
        }
        let mid = angles.len() / 2;
        angles.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        angles[mid]
    }
}

/// Fast cheirality counter — closed-form midpoint depths, no SVD, no allocs.
///
/// Replaces the 4×4 SVD inside `triangulate_inliers` for the 4-way (R, t)
/// candidate vote: three of four candidates are wrong (most points behind a
/// camera), and we only need SVD-quality 3D points for the *winner*.
///
/// `rays1`, `rays2_cam2` are pre-normalized direction vectors (call sites
/// hoist `K⁻¹·[x, 1]` and `.normalize()` once). Per-inlier work is then
/// just two dots and a 2×2 solve.
///
/// `min_parallax_sin2` is `sin²(min_parallax_deg)`; rays with `1 - b² <`
/// that threshold are dropped. This mirrors the parallax filter in
/// `triangulate_inliers` so the cheap counter and the full triangulator
/// rank candidates the same way — without it, a candidate with many
/// low-parallax points could win the cheap vote and lose the full pass.
fn count_cheirality_fast(
    rays1: &[Vec3F64],
    rays2_cam2: &[Vec3F64],
    inliers: &[bool],
    r: &Mat3F64,
    t: &Vec3F64,
    min_parallax_sin2: f64,
) -> usize {
    let r_t = r.transpose();
    let w = r_t * *t;
    let mut count = 0usize;
    for i in 0..rays1.len() {
        if !inliers[i] {
            continue;
        }
        let d1 = rays1[i];
        let d2 = r_t * rays2_cam2[i];
        let b = d1.dot(d2);
        let denom = 1.0 - b * b;
        if denom < min_parallax_sin2 {
            continue;
        }
        let d = d1.dot(w);
        let e = d2.dot(w);
        let s1 = (b * e - d) / denom;
        let s2 = (e - b * d) / denom;
        if s1 > 1e-8 && s2 > 1e-8 {
            count += 1;
        }
    }
    count
}
impl TwoViewEstimator {
    /// Estimate a two-view relative pose with model selection and
    /// triangulation. Full ORB-SLAM-style bootstrap: F + H RANSAC in parallel,
    /// model selection, 4-candidate cheirality vote, optional LM refinement.
    /// Returns `(R, t̂, inlier mask, 3D points)`. Translation is direction-only
    /// — monocular scale is unobservable.
    ///
    /// # Implementation outline
    ///
    /// 1. **Parallel epipolar + homography RANSAC** (`rayon::join`; one
    ///    after the other without the `rayon` feature). Both consume the same
    ///    correspondences; runtime = max(F, H) instead of sum. Each arm draws
    ///    from its own `RansacParams::random_seed`; see
    ///    [`Self::estimate_with_rng`] for a caller-supplied RNG. The epipolar
    ///    arm runs whichever solver was registered on the builder
    ///    ([`Fundamental7ptSolver`] by default,
    ///    [`Fundamental8ptSolver`] or [`EssentialNister5ptSolver`]).
    /// 2. **SIMD inner scorers**. Sampson and homography transfer error run
    ///    the crate's shared residual kernels (NEON on aarch64, AVX2+FMA on
    ///    x86_64) over SoA `x_x[]` / `x_y[]` arrays — Vec2F64s are flattened
    ///    once outside the RANSAC loops.
    /// 3. **Stagnation early-exit** on H. The standard adaptive cap
    ///    `log(1-p)/log(1-w^s)` shrinks fast when w is high but stays at the
    ///    ceiling on non-planar scenes (where H's job is just to lose the
    ///    selection vote). A 200-iter no-improvement break shortcuts the
    ///    wasted work; confidence dropped to 0.99 since H is a model-
    ///    selection oracle, not a final-product matrix.
    /// 4. **LO-RANSAC** in both arms (Lebeda et al. 2012): each new best
    ///    minimal model is locally optimized, for F from draw
    ///    `min(25, max_iterations)` on by inner-RANSAC least squares, for H
    ///    from draw `min(50, max_iterations)` on, when it gains support, by
    ///    annealed DLT refits. On the full F schedule, **DEGENSAC** (Chum 2004) recovers from
    ///    dominant-plane degeneracy via F = [e′]ₓ H when ≥75% of F's inliers
    ///    are explained by a single plane.
    /// 5. **Two-stage cheirality vote**. `count_cheirality_fast` runs a
    ///    closed-form midpoint-depth check across 4 candidates without an
    ///    SVD or any allocation. The winning candidate alone gets the full
    ///    `triangulate_inliers` pass (4×4 SVD per point). Cheap counts also
    ///    drive the ambiguity-ratio guard so the test stays in one unit.
    /// 6. **Pose refinement** through the registered [`PoseRefiner`]
    ///    ([`LmRefiner`] by default; [`NoopRefiner`] to skip). The inliers are
    ///    triangulated with the refined pose, so `points3d` belongs to the
    ///    returned pose; if the refined pose keeps fewer points than
    ///    `min_cheirality_count` (at least one), the vote's pose and its points
    ///    are returned instead.
    ///
    /// # Arguments
    ///
    /// * `x1` - Pixel coordinates in the first image.
    /// * `x2` - Corresponding pixel coordinates in the second image.
    /// * `k1` - Intrinsics of the first camera.
    /// * `k2` - Intrinsics of the second camera.
    ///
    /// # Returns
    ///
    /// A [`TwoViewResult`] with the selected model, the relative pose
    /// (`X_cam2 = R · X_cam1 + t`, `t` a unit vector), the triangulated inlier
    /// points with their input indices, and the selected model's inlier mask.
    ///
    /// # Errors
    ///
    /// Returns [`TwoViewError::InvalidInput`] or
    /// [`TwoViewError::InvalidConfidence`] from either RANSAC stage,
    /// [`TwoViewError::RansacFailure`] if the epipolar RANSAC finds no model or the
    /// selected model has no cheirality-passing pose,
    /// [`TwoViewError::PureRotation`] if a camera that only turns explains the
    /// matches as well (not tested without a homography),
    /// [`TwoViewError::NumericalFailure`] if projecting onto or decomposing the
    /// essential matrix fails, and [`TwoViewError::AmbiguousCheirality`] if the
    /// epipolar pose's runner-up passes more than `cheirality_ambiguity_max`
    /// times the winner's cheirality count; the caller should then try another
    /// frame pair. A homography RANSAC that finds no model is not an error (the
    /// homography cannot win). A homography that wins with an ambiguous pose
    /// returns the one that explains most matches if its lead over the runner-up
    /// is clear. If it is not, or the epipolar pose explains as many, it falls
    /// back to the epipolar pose when at least 5 epipolar inliers lie off its
    /// plane (transfer error above twice the homography threshold) and that pose
    /// is within 5° (rotation) and 20° (translation direction) of one of the
    /// homography's tied poses, or of the leading one if its lead is clear. It
    /// returns its own [`TwoViewError::AmbiguousCheirality`] if neither has a clear
    /// lead, or if the epipolar pose explains as many matches as the leading one
    /// and is not that close to it. Errors from a custom [`EpipolarSolver`] are
    /// returned unchanged.
    pub fn estimate(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
    ) -> Result<TwoViewResult, TwoViewError> {
        // F-RANSAC and H-RANSAC are independent — same correspondences,
        // different models. `rayon::join` runs them on two cores so wall time
        // = max(F, H) instead of sum. On non-planar scenes H dominates (it
        // can't shrink its adaptive cap because the inlier ratio stays low),
        // so this win is real.
        let (epi_res, h_res) = crate::parallel::join(
            || self.epipolar.estimate(x1, x2, k1, k2),
            || ransac::ransac_homography_for_model_selection(x1, x2, &self.homography_ransac),
        );
        self.select_model(x1, x2, k1, k2, epi_res, h_res)
    }

    /// [`Self::estimate`] drawing every RANSAC sample from `rng`.
    ///
    /// Two child generators are seeded from `rng` (`ChaCha12Rng::from_rng`,
    /// the epipolar arm's first, then the homography arm's), so both arms
    /// still run in parallel and the result is reproducible for a given RNG
    /// state. `ChaCha12Rng` names its algorithm, so the children do not change
    /// when a rand release picks another algorithm for `StdRng`, which rand
    /// documents as non-portable. The arms' `RansacParams::random_seed`
    /// values are ignored, and the result differs from [`Self::estimate`] with
    /// the same seed value.
    ///
    /// A custom [`EpipolarSolver`] that does not override
    /// [`EpipolarSolver::estimate_with_rng`] keeps its own seeding: with
    /// `random_seed: None` it draws from OS entropy and the run does not
    /// replay. For replay, override that method or give the solver a fixed
    /// seed.
    ///
    /// # Arguments
    ///
    /// * `x1` - Pixel coordinates in the first image.
    /// * `x2` - Corresponding pixel coordinates in the second image.
    /// * `k1` - Intrinsics of the first camera.
    /// * `k2` - Intrinsics of the second camera.
    /// * `rng` - Source of the two arms' seeds; advanced by two seed draws.
    ///
    /// # Returns
    ///
    /// The same as [`Self::estimate`].
    ///
    /// # Errors
    ///
    /// The same as [`Self::estimate`].
    pub fn estimate_with_rng<R: Rng>(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        rng: &mut R,
    ) -> Result<TwoViewResult, TwoViewError> {
        let mut epipolar_rng = ChaCha12Rng::from_rng(rng);
        let mut homography_rng = ChaCha12Rng::from_rng(rng);
        let (epi_res, h_res) = crate::parallel::join(
            || {
                self.epipolar
                    .estimate_with_rng(x1, x2, k1, k2, &mut epipolar_rng)
            },
            || {
                ransac::ransac_homography_for_model_selection_with_rng(
                    x1,
                    x2,
                    &self.homography_ransac,
                    &mut homography_rng,
                )
            },
        );
        self.select_model(x1, x2, k1, k2, epi_res, h_res)
    }

    /// Model selection, cheirality vote and refinement on the two arms'
    /// RANSAC results.
    fn select_model(
        &self,
        x1: &[Vec2F64],
        x2: &[Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        epi_res: Result<EpipolarFit, TwoViewError>,
        h_res: Result<RansacResult<Mat3F64>, TwoViewError>,
    ) -> Result<TwoViewResult, TwoViewError> {
        let epi = epi_res?;
        // A homography RANSAC that finds no model only means H cannot win.
        let res_h = match h_res {
            Ok(res) => Some(res),
            Err(TwoViewError::RansacFailure) => None,
            Err(err) => return Err(err),
        };

        let k1_inv = k1.inverse();
        let k2_inv = k2.inverse();
        let normalize_ray = |k_inv: &Mat3F64, p: &Vec2F64| -> Vec3F64 {
            let r = *k_inv * Vec3F64::new(p.x, p.y, 1.0);
            r.normalize()
        };
        let views = Views {
            x1,
            x2,
            k1,
            k2,
            k1_inv: &k1_inv,
            k2_inv: &k2_inv,
            rays1: x1.iter().map(|p| normalize_ray(&k1_inv, p)).collect(),
            rays2: x2.iter().map(|p| normalize_ray(&k2_inv, p)).collect(),
            min_parallax_sin2: self
                .triangulation
                .min_parallax_deg
                .to_radians()
                .sin()
                .powi(2),
        };

        let epipolar = Candidate {
            poses: decompose_essential(&epi.e)
                .ok_or(TwoViewError::NumericalFailure)?
                .to_vec(),
            inliers: epi.inliers,
            inlier_count: epi.inlier_count,
            residual_threshold: epi.residual_threshold,
            model: epi.model,
        };
        // A non-finite ratio turns the homography off.
        let Some(res_h) = res_h.filter(|_| self.homography_inlier_ratio.is_finite()) else {
            let vote = self.vote(&views, &epipolar)?;
            return self.pose_from(&views, &epipolar, vote);
        };
        let h_wins =
            res_h.inlier_count as f64 > self.homography_inlier_ratio * epipolar.inlier_count as f64;
        let homography = Candidate {
            poses: decompose_homography(&res_h.model, k1, k2),
            inliers: res_h.inliers,
            inlier_count: res_h.inlier_count,
            residual_threshold: self.homography_ransac.threshold,
            model: TwoViewModel::Homography(res_h.model),
        };
        let result = self.compare_poses(&views, &epipolar, &homography, &res_h.model, h_wins);

        // If the camera only turned, every translation explains the matches as
        // well as the one found, or as the epipolar model if there is no pose.
        let explained = |pose: &Pose| explained_matches(&views, pose, epipolar.residual_threshold);
        let axes = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)];
        let worst_translation = fit_turn(&views, &homography.inliers).and_then(|turn| {
            axes.map(|(x, y, z)| explained(&(turn, Vec3F64::new(x, y, z))))
                .into_iter()
                .min_by_key(|matches| count(matches))
        });
        let found = match &result {
            Ok(result) => explained(&(result.rotation, result.translation)),
            Err(_) => epipolar.inliers,
        };
        match worst_translation {
            Some(worst) if !shows_motion(&found, &worst) => Err(TwoViewError::PureRotation),
            _ => result,
        }
    }

    /// The pose that explains more matches, of the epipolar one and those the
    /// homography's cheirality vote cannot tell apart.
    ///
    /// There is nothing to compare if the homography won the inlier vote and has
    /// one pose, or if it lost and the epipolar model has no pose or one that
    /// explains its inliers.
    fn compare_poses(
        &self,
        views: &Views<'_>,
        epipolar: &Candidate,
        homography: &Candidate,
        h_matrix: &Mat3F64,
        h_wins: bool,
    ) -> Result<TwoViewResult, TwoViewError> {
        let mut h_vote = None;
        if h_wins {
            // A homography with no pose in front of both cameras fails too: on
            // a plane without parallax the epipolar pose is no better.
            let vote = self.vote(views, homography)?;
            if vote.ambiguity.is_none() {
                return self.pose_from(views, homography, vote);
            }
            h_vote = Some(vote);
        }

        // On a plane F fits the matches with any epipole, but the intrinsics
        // rule out most of them, so the pose taken from a wrong one explains
        // far fewer matches than F.
        let explained = |pose: &Pose| explained_matches(views, pose, epipolar.residual_threshold);
        let epi_result = self
            .vote(views, epipolar)
            .and_then(|vote| self.pose_from(views, epipolar, vote));
        let epi_pose = epi_result
            .as_ref()
            .ok()
            .map(|result| (result.rotation, result.translation));
        let epi_matches = epi_pose.as_ref().map_or_else(Vec::new, explained);
        let epi_support = count(&epi_matches);
        let kept = epi_matches.iter().zip(&epipolar.inliers);
        let kept = kept.filter(|&(&a, &b)| a && b).count();
        let settled = kept as f64 >= SETTLED_SUPPORT * epipolar.inlier_count as f64;
        if !h_wins && (settled || epi_result.is_err()) {
            return epi_result;
        }
        let Some(vote) = h_vote.or_else(|| self.vote(views, homography).ok()) else {
            return epi_result;
        };
        let mut tied: Vec<_> = vote
            .poses
            .iter()
            .map(|&pose| {
                let refined = self.refine(views, homography, pose);
                (explained(&refined), pose, refined)
            })
            .collect();
        tied.sort_by_key(|(matches, ..)| std::cmp::Reverse(count(matches)));
        let (matches, pose, refined) = &tied[0];
        let h_is_clear = tied
            .get(1)
            .is_none_or(|(second, ..)| explains_more(matches, second));

        // The epipolar pose can stand in for tied homography poses if it has
        // support off the plane and is close to one of them, or to the leading
        // one if its lead is clear.
        let close = |(rh, th): &Pose| epi_pose.is_some_and(|(r, t)| poses_agree(rh, th, &r, &t));
        let agrees = vote.poses.iter().any(close)
            && count_off_plane_inliers(
                views.x1,
                views.x2,
                &epipolar.inliers,
                h_matrix,
                homography.residual_threshold,
            ) >= MIN_FALLBACK_OFF_PLANE_INLIERS;
        let epi_leads = epi_support >= count(matches);
        if (epi_leads && ((agrees && close(refined)) || !h_wins)) || (!h_is_clear && agrees) {
            return epi_result;
        }
        match vote.ambiguity {
            // Two different poses with equal support are ambiguous as well.
            Some(err) if !h_is_clear || (epi_leads && !close(refined)) => Err(err),
            _ => Ok(self.finish(views, homography, *pose, *refined)),
        }
    }

    /// The pose `candidate`'s cheirality vote picked: triangulate its inliers and
    /// refine it.
    fn pose_from(
        &self,
        views: &Views<'_>,
        candidate: &Candidate,
        vote: Vote,
    ) -> Result<TwoViewResult, TwoViewError> {
        if let Some(err) = vote.ambiguity {
            return Err(err);
        }
        let refined = self.refine(views, candidate, vote.poses[0]);
        Ok(self.finish(views, candidate, vote.poses[0], refined))
    }

    /// Count the points each of `candidate`'s poses puts in front of both
    /// cameras.
    fn vote(&self, views: &Views<'_>, candidate: &Candidate) -> Result<Vote, TwoViewError> {
        let Candidate { poses, inliers, .. } = candidate;
        // The ambiguity ratio (best/second) requires both counts to be
        // measured by the same predicate, so winner and runner-up both go
        // through the closed-form check. Mixing cheap (winner) with SVD
        // (runner-up) counts would bias the ratio: cheap ≥ SVD systematically
        // on degenerate parallax.
        let mut best_count = 0usize;
        let mut second_count = 0usize;
        let mut best_idx = None;
        let mut counts = Vec::with_capacity(poses.len());
        for (idx, (r, t)) in poses.iter().enumerate() {
            let count = count_cheirality_fast(
                &views.rays1,
                &views.rays2,
                inliers,
                r,
                t,
                views.min_parallax_sin2,
            );
            counts.push(count);
            if count >= self.triangulation.min_cheirality_count && count > best_count {
                second_count = best_count;
                best_count = count;
                best_idx = Some(idx);
            } else if count > second_count {
                second_count = count;
            }
        }
        let Some(idx) = best_idx else {
            return Err(TwoViewError::RansacFailure);
        };

        // Ambiguity guard: if the runner-up triangulates nearly as many
        // points as the winner, the decomposition is not uniquely determined
        // and committing to the winner would be a coin flip. Skip the check
        // when disabled (max == 1.0) or when best_count is zero.
        let ambiguity_max = self.triangulation.cheirality_ambiguity_max;
        if ambiguity_max < 1.0 && best_count > 0 {
            let ratio = second_count as f64 / best_count as f64;
            if ratio > ambiguity_max {
                let tied = |count: usize| count as f64 / best_count as f64 > ambiguity_max;
                return Ok(Vote {
                    poses: poses
                        .iter()
                        .zip(counts)
                        .filter_map(|(&pose, count)| tied(count).then_some(pose))
                        .collect(),
                    ambiguity: Some(TwoViewError::AmbiguousCheirality {
                        best: best_count,
                        second: second_count,
                        ratio,
                        max_ratio: ambiguity_max,
                    }),
                });
            }
        }
        Ok(Vote {
            poses: vec![poses[idx]],
            ambiguity: None,
        })
    }

    /// Refine one of `candidate`'s poses on its inliers.
    fn refine(&self, views: &Views<'_>, candidate: &Candidate, (r, t): Pose) -> Pose {
        let ctx = RefineContext {
            x1: views.x1,
            x2: views.x2,
            k1: views.k1,
            k2: views.k2,
            inliers: &candidate.inliers,
            inlier_count: candidate.inlier_count,
            residual_threshold: candidate.residual_threshold,
            model: candidate.model,
        };
        self.refiner.refine(r, t, &ctx)
    }

    /// The result for one of `candidate`'s poses: `refined`, with the inliers
    /// triangulated with it.
    ///
    /// If `refined` puts fewer inliers in front of both cameras with enough
    /// parallax than the vote's `min_cheirality_count` (at least one), the
    /// result keeps `pose`, the cheirality vote's pose, and the points
    /// triangulated with it, if those are more. Either way the returned points
    /// belong to the returned pose.
    ///
    /// The choice between tied homography poses in `compare_poses` is made on
    /// their refined poses, before this fallback.
    fn finish(
        &self,
        views: &Views<'_>,
        candidate: &Candidate,
        pose: Pose,
        refined: Pose,
    ) -> TwoViewResult {
        let tri_params = TriangulateParams {
            k1_inv: views.k1_inv,
            k2_inv: views.k2_inv,
            config: &self.triangulation,
        };
        let triangulate = |(r, t): &Pose| {
            let (_count, points3d, inlier_indices) =
                triangulate_inliers(views.x1, views.x2, &candidate.inliers, r, t, &tri_params);
            (points3d, inlier_indices)
        };
        let (mut points3d, mut inlier_indices) = triangulate(&refined);
        let mut chosen = refined;
        // The vote accepts no pose with fewer points than this, so the result
        // keeps none either.
        let min_points = self.triangulation.min_cheirality_count.max(1);
        if points3d.len() < min_points {
            let (vote_points, vote_indices) = triangulate(&pose);
            if vote_points.len() > points3d.len() {
                (points3d, inlier_indices, chosen) = (vote_points, vote_indices, pose);
            }
        }
        TwoViewResult {
            model: candidate.model,
            rotation: chosen.0,
            translation: chosen.1,
            points3d,
            inlier_indices,
            inliers: candidate.inliers.clone(),
        }
    }
}

/// Fewest epipolar inliers off the winning homography's plane for an ambiguous
/// homography pose to fall back to the epipolar pose.
///
/// On a plane the fundamental matrix is `[e']ₓ H` for any epipole `e'`, so its
/// pose rests on the few correspondences the plane does not explain. Measured
/// on synthetic dominant-plane scenes (200 matches: 40 outliers, the rest on a
/// plane 5 m away except 0 to 32 moved 1–2.5 m off it; ±0.3 or ±0.7 px noise;
/// 0.05–0.8 m of sideways, forward or diagonal motion; 100 seeds each):
///
/// - 489 of the 1455 fallbacks returned a pose more than 2° (rotation) or 10°
///   (translation direction) off.
/// - With no point off the plane, chance outliers put at most 4 epipolar
///   inliers off it.
/// - Requiring 5 turns 471 of the 489 into errors and keeps 652 of the 966
///   correct fallbacks; scenes with 32 off-plane points keep all of theirs.
///
/// On the 4950 St Peter's Square pairs of the CVPR 2020 RANSAC tutorial
/// (3 seeds), 81 of 14850 runs become errors and pose mAA@10° goes from 0.4505
/// to 0.4492.
const MIN_FALLBACK_OFF_PLANE_INLIERS: usize = 5;

/// Largest rotation, in degrees, between the fallback's epipolar pose and the
/// closest of the homography's tied poses.
///
/// If the plane is real, the true pose is one of those, so an epipolar pose far
/// from all of them rests on wrong matches that happen to fit the fundamental
/// matrix.
///
/// Measured on 222 pairs of a flat recording (TUM
/// `fr3_nostructure_texture_far`, SIFT matches; wrong is more than 5° or 20°
/// off the ground truth), 60 right and 122 wrong poses without the limits:
///
/// - 5° and 20°: 59 right, 66 wrong.
/// - 2.5° and 10°: 43 right, 64 wrong.
/// - 10° and 40°: 60 right, 97 wrong.
///
/// The limits were chosen on this recording. They hold on a flat one that was
/// not used for the choice (`fr3_nostructure_texture_near_withloop`): fewer
/// wrong poses, and no right one lost.
const MAX_FALLBACK_ROTATION_DEG: f64 = 5.0;

/// Largest angle, in degrees, between the two poses' translation directions.
/// See [`MAX_FALLBACK_ROTATION_DEG`].
const MAX_FALLBACK_TRANSLATION_DEG: f64 = 20.0;

/// Whether two poses are within [`MAX_FALLBACK_ROTATION_DEG`] and
/// [`MAX_FALLBACK_TRANSLATION_DEG`] of each other. Opposite translations differ.
fn poses_agree(r1: &Mat3F64, t1: &Vec3F64, r2: &Mat3F64, t2: &Vec3F64) -> bool {
    let rotation = SO3F64::from_matrix(&(r1.transpose() * *r2)).angle();
    let cos_translation = t1.normalize().dot(t2.normalize());
    rotation <= MAX_FALLBACK_ROTATION_DEG.to_radians()
        && cos_translation >= MAX_FALLBACK_TRANSLATION_DEG.to_radians().cos()
}

/// Multiple of the homography threshold beyond which a correspondence's
/// transfer error puts it off the homography's plane. Twice the inlier
/// threshold, so plane points that only just miss it under noise do not
/// count as parallax.
const OFF_PLANE_THRESHOLD_FACTOR: f64 = 2.0;

/// Number of `epipolar_inliers` whose transfer error under `homography`
/// exceeds [`OFF_PLANE_THRESHOLD_FACTOR`] times `homography_threshold` (in
/// pixels): the epipolar support that the homography's plane does not explain.
fn count_off_plane_inliers(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    epipolar_inliers: &[bool],
    homography: &Mat3F64,
    homography_threshold: f64,
) -> usize {
    let h = coeffs(homography);
    let cutoff_sq = (OFF_PLANE_THRESHOLD_FACTOR * homography_threshold).powi(2);
    x1.iter()
        .zip(x2)
        .zip(epipolar_inliers)
        .filter(|&((&a, &b), &inlier)| inlier && transfer::transfer(&h, a, b) > cutoff_sq)
        .count()
}

/// Share of the epipolar model's inliers that its refined pose must explain to
/// stand without a look at the homography.
///
/// It only saves time. Without it, 112 of 15,870 results on real matches (four
/// TUM recordings and two photo collections) change: 11,365 instead of 11,366
/// poses are right, and 1,784 are wrong either way.
const SETTLED_SUPPORT: f64 = 0.95;

/// Which matches lie within a Sampson distance of `threshold` pixels of the
/// epipolar geometry of a calibrated pose.
fn explained_matches(views: &Views<'_>, (r, t): &Pose, threshold: f64) -> Vec<bool> {
    let f = coeffs(&fundamental_from_rt(
        r,
        t,
        views.k1_inv,
        &views.k2_inv.transpose(),
    ));
    let threshold_sq = threshold * threshold;
    let matches = views.x1.iter().zip(views.x2);
    matches
        .map(|(&a, &b)| sampson::sampson(&f, a, b) <= threshold_sq)
        .collect()
}

/// Number of matches in a mask.
fn count(mask: &[bool]) -> usize {
    mask.iter().filter(|&&m| m).count()
}

/// Whether one pose explains more matches than another beyond chance: a sign
/// test at three standard deviations on the matches only one of them explains.
///
/// The two valid poses of a plane's homography explain its matches equally well,
/// so a small lead means nothing. On 12,000 synthetic views of flat and general
/// scenes, the better supported one of two tied poses was the right one in:
///
/// - 448 of 450 cases with a lead above 3 standard deviations,
/// - 254 of 294 between 2 and 3,
/// - 1370 of 2148 below 2.
fn explains_more(first: &[bool], second: &[bool]) -> bool {
    const SIGMAS: f64 = 3.0;

    let only = |a: &[bool], b: &[bool]| a.iter().zip(b).filter(|&(&a, &b)| a && !b).count();
    let (first, second) = (only(first, second) as f64, only(second, first) as f64);
    first - second >= SIGMAS * (first + second).max(1.0).sqrt()
}

/// Whether the matches show that the camera moved, given those the pose found
/// explains and those a turn with the worst fitting translation explains.
///
/// A lead of 8 or fewer matches never passes [`explains_more`], so with few
/// matches it is also enough if the turn explains less than a third of them: if
/// the camera only turned, every translation has about the same support.
///
/// On 12,000 synthetic views this turns 549 of the 585 poses returned for a
/// camera that only turns into errors. On real matches (26 recordings and 3 photo
/// collections, 86,496 runs) it refuses 302 wrong and 29 right poses. Of these,
/// 237 and 25 come from the 17,322 runs on 11 recordings with pairs only 3 to 10
/// frames apart. There, the third lets 3 more right and 11 more wrong poses
/// through than the sign test alone; a half would be 10 and 56.
fn shows_motion(found: &[bool], turned: &[bool]) -> bool {
    explains_more(found, turned) || 3 * count(turned) < count(found)
}

/// The rotation that best turns the inliers' viewing rays of camera 1 onto those
/// of camera 2 (least squares), as if the camera had not moved.
fn fit_turn(views: &Views<'_>, inliers: &[bool]) -> Option<Mat3F64> {
    let mut sum = Mat3F64::from_cols_array(&[0.0; 9]);
    for ((a, b), &inlier) in views.rays1.iter().zip(&views.rays2).zip(inliers) {
        if inlier {
            sum += Mat3F64::from_cols(*b * a.x, *b * a.y, *b * a.z);
        }
    }
    sum.nearest_rotation()
}

/// Rotation and translation of camera 2: `X_cam2 = R · X_cam1 + t`.
type Pose = (Mat3F64, Vec3F64);

/// The outcome of a candidate's cheirality vote.
struct Vote {
    /// The winner, or on a tie the winner and every pose too close to it.
    poses: Vec<Pose>,
    /// On a tie, the [`TwoViewError::AmbiguousCheirality`] that reports it.
    ambiguity: Option<TwoViewError>,
}

/// The two views shared by every candidate model of one
/// [`TwoViewEstimator::estimate`] call.
struct Views<'a> {
    x1: &'a [Vec2F64],
    x2: &'a [Vec2F64],
    k1: &'a Mat3F64,
    k2: &'a Mat3F64,
    k1_inv: &'a Mat3F64,
    k2_inv: &'a Mat3F64,
    rays1: Vec<Vec3F64>,
    rays2: Vec<Vec3F64>,
    min_parallax_sin2: f64,
}

/// A selected model's candidate poses and inliers.
struct Candidate {
    poses: Vec<Pose>,
    inliers: Vec<bool>,
    inlier_count: usize,
    residual_threshold: f64,
    model: TwoViewModel,
}
