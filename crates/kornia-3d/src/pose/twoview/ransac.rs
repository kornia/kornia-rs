//! Robust two-view model estimation: the RANSAC entry points for the
//! fundamental, essential and homography models.
//!
//! Each entry point is a preset of the crate's staged RANSAC engine: a
//! [`Problem`] holding the prepared correspondences, an exact [`Scorer`] in
//! pixel units, the two-view adaptive cap and, with `refit`, LO-RANSAC
//! ([`LoOnNewBest`]) with the problem's local optimization. Candidates are
//! ranked by inlier count, then by the lower sum of inlier residuals, with an
//! inclusive `residual <= threshold²` test.

use super::exp::{self, Knob};
use super::lo_lm::{hq_welsch_on, lm, EssentialLm, FundamentalLm, HomographyLm, Pose};
use super::local_optimization::degensac_recover_fundamental;
use super::{RansacParams, RansacResult, TwoViewError};
use crate::pose::essential::decompose_essential;
use crate::pose::essential_5pt::{essential_5pt_into, MAX_ESSENTIAL_5PT_CANDIDATES};
use crate::pose::fundamental::{fundamental_8point, fundamental_8point_indices};
use crate::pose::fundamental_7pt::fundamental_7point_oriented_into;
use crate::pose::homography::homography_dlt_indices;
use crate::pose::homography_4pt2d;
use crate::pose::normalize::{
    hartley_of, hartley_transform, has_near_collinear_triplet, signed_triangle_areas,
};
use crate::ransac::engine::lo::{
    lo_start, AnnealedLsq, FinalHq, HqOpts, HqRefine, InnerRansac, LeastSquaresFit, LocalFit, Loss, ResidualScale,
    RobustLm, RobustRefine,
};
use crate::ransac::engine::profile::{ProfileDims, ProfileObjective, ProfileScorer};
use crate::ransac::engine::{
    self, AdaptiveCap, Components, CountThenResidual, Incumbent, LoOnNewBest, NoSchedule,
    NoVerifier, Objective, Problem, Schedule, Score, Scorer, StageContext, Termination, Ties,
    UniformDraw, Workspace,
};
use crate::ransac::is_valid_confidence;
use crate::ransac::residuals::{coeffs, sampson, split_xy, transfer, Coeffs, Soa};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use rand::Rng;

/// Draws without a new best after which the model-selection homography arm in
/// [`super::TwoViewEstimator`] stops. Standalone [`ransac_homography`] does
/// not apply this stagnation cutoff.
const HOMOGRAPHY_STAGNATION_LIMIT: usize = 200;

#[inline]
fn validate_params(params: &RansacParams) -> Result<(), TwoViewError> {
    if !is_valid_confidence(params.confidence) {
        return Err(TwoViewError::InvalidConfidence {
            confidence: params.confidence,
        });
    }
    if !params.threshold.is_finite() || params.threshold < 0.0 {
        return Err(TwoViewError::InvalidThreshold {
            threshold: params.threshold,
        });
    }
    Ok(())
}

/// Correspondences in both layouts: AoS for the solvers, SoA for the SIMD
/// scoring kernels.
pub(super) struct PointPairs<'a> {
    pub(super) x1: &'a [Vec2F64],
    pub(super) x2: &'a [Vec2F64],
    x1_x: Vec<f64>,
    x1_y: Vec<f64>,
    x2_x: Vec<f64>,
    x2_y: Vec<f64>,
}

impl<'a> PointPairs<'a> {
    /// Flatten `x1` and `x2`, which must have equal lengths, once per run.
    pub(super) fn new(x1: &'a [Vec2F64], x2: &'a [Vec2F64]) -> Self {
        debug_assert_eq!(x1.len(), x2.len());
        let (x1_x, x1_y) = split_xy(x1);
        let (x2_x, x2_y) = split_xy(x2);
        Self {
            x1,
            x2,
            x1_x,
            x1_y,
            x2_x,
            x2_y,
        }
    }

    /// Number of correspondences.
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.x1.len()
    }

    /// The coordinate slices, for the shared residual kernels.
    #[inline]
    pub(super) fn soa(&self) -> Soa<'_> {
        Soa::new(&self.x1_x, &self.x1_y, &self.x2_x, &self.x2_y)
    }

    /// Sampson inliers of `f` at `thresh_sq` (`d <= thresh_sq`): writes the
    /// inlier flag of every correspondence into `mask` and returns the count
    /// and residual sum.
    #[inline]
    pub(super) fn sampson(&self, f: &Mat3F64, thresh_sq: f64, mask: &mut [bool]) -> (usize, f64) {
        sampson::score_inclusive(&coeffs(f), self.soa(), thresh_sq, mask)
    }

    /// Transfer-error inliers of `h`, like [`Self::sampson`].
    #[inline]
    pub(super) fn transfer(&self, h: &Mat3F64, thresh_sq: f64, mask: &mut [bool]) -> (usize, f64) {
        transfer::score_inclusive(&coeffs(h), self.soa(), thresh_sq, mask)
    }
}

/// Run a two-view preset and apply the minimum-support gate.
fn run_two_view<P, Sc, Sch, R>(
    mut problem: P,
    scorer: Sc,
    schedule: Sch,
    termination: AdaptiveCap,
    min_support: usize,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError>
where
    P: Problem<Model = Mat3F64>,
    Sc: Scorer<P>,
    Sc::Objective: TwoViewObjective,
    Sch: Schedule<P, Sc, AdaptiveCap, R>,
    R: Rng,
{
    let n = problem.num_observations();
    let mut parts = Components {
        sampler: UniformDraw,
        verifier: NoVerifier,
        scorer,
        schedule,
        // Stopping on a model below `min_support` would only fail the run.
        termination: termination.with_min_support(min_support),
    };
    let mut best = Incumbent::new(vec![false; n]);
    let mut ws = Workspace::new(vec![false; n]);
    let (draws, termination_reason) =
        engine::run(&mut problem, &mut parts, &mut best, &mut ws, rng);
    match best.model {
        Some(model) if best.score.support >= min_support => Ok(RansacResult {
            model,
            inliers: best.inliers,
            inlier_count: best.score.support,
            residual_sum: best.score.objective.residual_sum(),
            num_iterations: draws,
            termination_reason,
        }),
        _ => Err(TwoViewError::RansacFailure),
    }
}

/// A two-view objective that reports its inliers' residual sum.
trait TwoViewObjective: Objective {
    fn residual_sum(&self) -> f64;
}

impl TwoViewObjective for CountThenResidual {
    #[inline]
    fn residual_sum(&self) -> f64 {
        self.residual
    }
}

impl TwoViewObjective for ProfileObjective {
    #[inline]
    fn residual_sum(&self) -> f64 {
        self.rss
    }
}

/// A two-view score from a kernel's `(count, residual sum)`.
#[inline]
fn count_then_residual((count, residual): (usize, f64)) -> Score<CountThenResidual> {
    Score {
        objective: CountThenResidual { count, residual },
        support: count,
    }
}

/// Inclusive Sampson score of a raw root against the incumbent `bound`, or
/// `None` when the root provably cannot beat it under
/// [`Ties::Strict`](crate::ransac::engine::Ties::Strict).
///
/// Minimal samples yield several roots and most cannot win. A division-free
/// pass bounds the root's support from above and drops roots that cannot
/// even tie the incumbent before any exact scoring or mask traffic;
/// survivors are scored exactly in fixed, SIMD-aligned chunks while the mask
/// is written, stopping only once the exact bound cannot beat the incumbent.
/// A returned score and mask equal [`PointPairs::sampson`]'s.
#[inline]
fn score_sampson_pruned(
    m: &Coeffs,
    soa: Soa<'_>,
    thresh_sq: f64,
    bound: Option<&Score<CountThenResidual>>,
    mask: &mut [bool],
) -> Option<Score<CountThenResidual>> {
    let best = bound.map_or(CountThenResidual::worst(), |b| b.objective);
    if best.count > 0 && sampson::support_upper_bound(m, soa, thresh_sq, best.count - 1).is_none() {
        return None;
    }
    sampson::score_inclusive_bounded(m, soa, thresh_sq, mask, best.count, best.residual)
        .map(count_then_residual)
}

/// Estimate a fundamental matrix with seven-point RANSAC hypotheses.
///
/// Every real solution of a minimal sample that satisfies the oriented
/// epipolar constraint on that sample is scored, as in DEGENSAC; the others
/// cannot come from points in front of both cameras. Optional local
/// refinement uses the eight-point solver on sets of at least eight inliers.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least seven points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `params` - Sampling budget, pixel threshold, minimum support, seed and refit flag.
///
/// # Returns
///
/// The best fundamental matrix, its inlier mask, count, Sampson `residual_sum`,
/// iteration count, and termination reason.
///
/// # Behaviour
///
/// - **Inliers:** Sampson distance `d ≤ threshold²` in squared pixels
///   (inclusive).
/// - **Ranking:** more inliers wins, then the lower sum of inlier distances.
/// - **Stopping:** after `max_iterations` draws, or once the adaptive bound
///   for sampling without replacement reaches `confidence` (default 0.9999).
///   A draw whose sample yields no consistent root still counts. Full support
///   stops after the current draw.
/// - **Minimum support:** the returned model must have `min_inliers`
///   inliers, otherwise the call fails. A best model with fewer does not
///   tighten the adaptive cap.
/// - **Refit (LO-RANSAC, default):** with `refit`, every minimal model that
///   beats all earlier minimal models and has more inliers than any model
///   optimized before is locally optimized, from draw
///   `min(50, max_iterations)` on (a model found earlier at that draw, or
///   when sampling stops): five least-squares fits on random samples of
///   24 of its inliers, each followed by four eight-point refits on at most
///   128 inliers annealed from 2× the threshold down to it. DEGENSAC runs
///   once after sampling.
///   A polished model replaces the winner only if it is strictly better, and
///   the returned mask, count and `residual_sum` are those of the returned
///   model.
///
/// # Errors
///
/// Returns [`TwoViewError::InvalidInput`] for unequal lengths or fewer than
/// seven matches, [`TwoViewError::InvalidConfidence`] if `params.confidence` is
/// not finite and strictly between zero and one,
/// [`TwoViewError::InvalidThreshold`] if `params.threshold` is negative or
/// non-finite, or [`TwoViewError::RansacFailure`] if no model meets the
/// requested minimum support.
///
/// # Example
///
/// ```
/// use kornia_3d::pose::{ransac_fundamental, RansacParams};
/// use kornia_algebra::Vec2F64;
/// let x1 = vec![Vec2F64::ZERO; 6];
/// assert!(ransac_fundamental(&x1, &x1, &RansacParams::default()).is_err());
/// ```
pub fn ransac_fundamental(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_fundamental_impl::<7, _>(x1, x2, params, &mut engine::run_rng(params.random_seed))
}

/// [`ransac_fundamental`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state (for example a replay RNG seeded
/// once per run). With `rng = StdRng::seed_from_u64(s)` the result is
/// identical to [`ransac_fundamental`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least seven points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `params` - Sampling budget, pixel threshold, minimum support and refit flag.
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`ransac_fundamental`].
///
/// # Errors
///
/// The same as [`ransac_fundamental`].
///
/// # Example
///
/// Any `rand::Rng` works, including a `&mut dyn Rng` passed as `&mut rng`:
///
/// ```
/// use kornia_3d::pose::{ransac_fundamental_with_rng, RansacParams};
/// use kornia_algebra::Vec2F64;
/// use rand::{rngs::StdRng, Rng, SeedableRng};
/// let mut seeded = StdRng::seed_from_u64(7);
/// let mut rng: &mut dyn Rng = &mut seeded;
/// let x1 = vec![Vec2F64::ZERO; 6];
/// assert!(ransac_fundamental_with_rng(&x1, &x1, &RansacParams::default(), &mut rng).is_err());
/// ```
pub fn ransac_fundamental_with_rng<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_fundamental_impl::<7, R>(x1, x2, params, rng)
}

/// Estimate a fundamental matrix with the original eight-point RANSAC solver.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least eight points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `params` - Sampling budget, pixel threshold, minimum support, seed and refit flag.
///
/// # Returns
///
/// The best fundamental matrix, its inlier mask, count, Sampson `residual_sum`,
/// iteration count, and termination reason.
///
/// # Behaviour
///
/// - **Inliers:** Sampson distance `d ≤ threshold²` in squared pixels
///   (inclusive).
/// - **Ranking:** more inliers wins, then the lower sum of inlier distances.
/// - **Stopping:** after `max_iterations` draws, or once the adaptive bound
///   for sampling without replacement reaches `confidence` (default 0.9999).
///   A draw whose sample is degenerate still counts. Full support
///   stops after the current draw.
/// - **Minimum support:** the returned model must have `min_inliers`
///   inliers, otherwise the call fails. A best model with fewer does not
///   tighten the adaptive cap.
/// - **Refit (LO-RANSAC, default):** with `refit`, every minimal model that
///   beats all earlier minimal models and has more inliers than any model
///   optimized before is locally optimized, from draw
///   `min(50, max_iterations)` on (a model found earlier at that draw, or
///   when sampling stops): five least-squares fits on random samples of
///   24 of its inliers, each followed by four eight-point refits on at most
///   128 inliers annealed from 2× the threshold down to it. DEGENSAC runs
///   once after sampling.
///   A polished model replaces the winner only if it is strictly better, and
///   the returned mask, count and `residual_sum` are those of the returned
///   model.
///
/// # Errors
///
/// Returns [`TwoViewError::InvalidInput`] for unequal lengths or fewer than
/// eight matches, [`TwoViewError::InvalidConfidence`] if `params.confidence` is
/// not finite and strictly between zero and one,
/// [`TwoViewError::InvalidThreshold`] if `params.threshold` is negative or
/// non-finite, or [`TwoViewError::RansacFailure`] if no model meets the
/// requested minimum support.
///
/// # Example
///
/// ```
/// use kornia_3d::pose::{ransac_fundamental_8point, RansacParams};
/// use kornia_algebra::Vec2F64;
/// let x1 = vec![Vec2F64::ZERO; 7];
/// assert!(ransac_fundamental_8point(&x1, &x1, &RansacParams::default()).is_err());
/// ```
pub fn ransac_fundamental_8point(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_fundamental_impl::<8, _>(x1, x2, params, &mut engine::run_rng(params.random_seed))
}

/// [`ransac_fundamental_8point`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state. With
/// `rng = StdRng::seed_from_u64(s)` the result is identical to
/// [`ransac_fundamental_8point`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least eight points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `params` - Sampling budget, pixel threshold, minimum support and refit flag.
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`ransac_fundamental_8point`].
///
/// # Errors
///
/// The same as [`ransac_fundamental_8point`].
pub fn ransac_fundamental_8point_with_rng<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_fundamental_impl::<8, R>(x1, x2, params, rng)
}

fn ransac_fundamental_impl<const SAMPLE_SIZE: usize, R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    validate_params(params)?;
    if x1.len() != x2.len() || x1.len() < SAMPLE_SIZE {
        return Err(TwoViewError::InvalidInput {
            required: SAMPLE_SIZE,
        });
    }
    let problem = FundamentalProblem::<SAMPLE_SIZE> {
        points: PointPairs::new(x1, x2),
        thresh_sq: params.threshold * params.threshold,
        roots: [Mat3F64::ZERO; 3],
        num_roots: 0,
    };
    // Confidence applies to minimal samples, rather than individual roots.
    let termination = AdaptiveCap::new(
        params.max_iterations,
        x1.len(),
        SAMPLE_SIZE,
        params.confidence,
    );
    if !params.refit {
        return run_two_view(
            problem,
            SampsonScorer,
            NoSchedule,
            termination,
            params.min_inliers,
            rng,
        );
    }
    let knob = exp::knob();
    if knob.active() {
        return fundamental_exp(problem, termination, params, &knob, rng);
    }
    let schedule = LoOnNewBest::new(
        InnerRansac::FUNDAMENTAL,
        DegensacRecovery {
            min_support: params.min_inliers,
        },
        lo_start(params.max_iterations),
    );
    run_two_view(
        problem,
        SampsonScorer,
        schedule,
        termination,
        params.min_inliers,
        rng,
    )
}

/// Seven- or eight-point fundamental matrix estimation in pixel space.
pub(super) struct FundamentalProblem<'a, const SAMPLE_SIZE: usize> {
    pub(super) points: PointPairs<'a>,
    pub(super) thresh_sq: f64,
    /// Roots of the last minimal sample: up to three for seven points.
    roots: [Mat3F64; 3],
    num_roots: usize,
}

impl<const SAMPLE_SIZE: usize> LocalFit for FundamentalProblem<'_, SAMPLE_SIZE> {
    #[inline]
    fn min_fit(&self) -> usize {
        8
    }

    fn scaled_residuals(&self, f: &Mat3F64, out: &mut [f64]) {
        scaled_sampson(f, &self.points, self.thresh_sq, out);
    }
}

impl<const SAMPLE_SIZE: usize> LeastSquaresFit for FundamentalProblem<'_, SAMPLE_SIZE> {
    fn fit(&self, idx: &[usize], out: &mut Vec<Mat3F64>) {
        out.extend(fundamental_8point_indices(self.points.x1, self.points.x2, idx).ok());
    }
}

/// Sampson distances of `f` divided by `thresh_sq`, non-finite as infinity.
fn scaled_sampson(f: &Mat3F64, points: &PointPairs<'_>, thresh_sq: f64, out: &mut [f64]) {
    let c = coeffs(f);
    let scale = ResidualScale::new(thresh_sq);
    for (o, (&p1, &p2)) in out.iter_mut().zip(points.x1.iter().zip(points.x2)) {
        *o = scale.apply(sampson::sampson(&c, p1, p2));
    }
}

impl<const SAMPLE_SIZE: usize> Problem for FundamentalProblem<'_, SAMPLE_SIZE> {
    type Model = Mat3F64;

    #[inline]
    fn num_observations(&self) -> usize {
        self.points.len()
    }

    #[inline]
    fn sample_size(&self) -> usize {
        SAMPLE_SIZE
    }

    #[inline]
    fn fit_minimal(&mut self, sample: &[usize]) {
        let mut s1 = [Vec2F64::ZERO; SAMPLE_SIZE];
        let mut s2 = [Vec2F64::ZERO; SAMPLE_SIZE];
        for (i, &idx) in sample.iter().enumerate() {
            s1[i] = self.points.x1[idx];
            s2[i] = self.points.x2[idx];
        }
        self.num_roots = if SAMPLE_SIZE == 7 {
            fundamental_7point_oriented_into(&s1, &s2, &mut self.roots).unwrap_or(0)
        } else {
            match fundamental_8point(&s1, &s2) {
                Ok(f) => {
                    self.roots[0] = f;
                    1
                }
                Err(_) => 0,
            }
        };
    }

    #[inline]
    fn candidates(&self) -> &[Mat3F64] {
        &self.roots[..self.num_roots]
    }
}

/// Inclusive Sampson scoring. Seven-point roots are scored with pruning
/// against the incumbent; the eight-point path keeps its full scorer.
struct SampsonScorer;

impl<const SAMPLE_SIZE: usize> Scorer<FundamentalProblem<'_, SAMPLE_SIZE>> for SampsonScorer {
    type Objective = CountThenResidual;

    #[inline]
    fn score_raw(
        &mut self,
        problem: &FundamentalProblem<'_, SAMPLE_SIZE>,
        f: &Mat3F64,
        bound: Option<&Score<CountThenResidual>>,
        ws: &mut Workspace,
    ) -> Option<Score<CountThenResidual>> {
        if SAMPLE_SIZE != 7 {
            return Some(self.score_full(problem, f, ws));
        }
        score_sampson_pruned(
            &coeffs(f),
            problem.points.soa(),
            problem.thresh_sq,
            bound,
            &mut ws.mask,
        )
    }

    #[inline]
    fn score_full(
        &mut self,
        problem: &FundamentalProblem<'_, SAMPLE_SIZE>,
        f: &Mat3F64,
        ws: &mut Workspace,
    ) -> Score<CountThenResidual> {
        count_then_residual(problem.points.sampson(f, problem.thresh_sq, &mut ws.mask))
    }
}

/// DEGENSAC once after LO-RANSAC, on a winner that passes the
/// minimum-support gate.
struct DegensacRecovery {
    min_support: usize,
}

impl<'a, const SAMPLE_SIZE: usize, Sc, T, R> Schedule<FundamentalProblem<'a, SAMPLE_SIZE>, Sc, T, R>
    for DegensacRecovery
where
    Sc: Scorer<FundamentalProblem<'a, SAMPLE_SIZE>>,
    T: Termination,
    R: Rng,
{
    fn after_sampling(
        &mut self,
        stage: &mut StageContext<'_, FundamentalProblem<'a, SAMPLE_SIZE>, Sc, T, R>,
    ) {
        if stage.best.model.is_none() || stage.best.score.support < self.min_support {
            return;
        }
        // If the winner sits on a dominant-plane local optimum (Chum'04),
        // recover the true F via [e']× H. No-op when the scene is non-planar;
        // the strict-improve gate guarantees we never regress.
        degensac_recover_fundamental(stage);
    }
}

/// Estimate an **essential matrix** with RANSAC using the Nistér 5-point
/// solver. Returns the result in **metric (camera) space** — i.e. the model
/// satisfies `x̂2ᵀ E x̂1 = 0` for normalized correspondences `x̂ = K⁻¹ x_h`.
///
/// Why prefer this over `ransac_fundamental` + `essential_from_fundamental`
/// when intrinsics are known:
/// - **Smaller sample size (5 vs 8)** → fewer iterations needed for the same
///   confidence. At 30% inlier rate, 5pt needs ~568 iters vs 8pt's ~4600 for
///   99% confidence (8× fewer draws).
/// - **No (σ, σ, 0) clipping**: 8pt → F → E projects onto the essential
///   manifold *after* decomposition, losing structure. 5pt stays on the
///   manifold throughout, giving 2-10× lower rotation error on small-motion
///   / narrow-baseline pairs (the SLAM bootstrap regime).
///
/// Each minimal sample produces up to 10 candidate Es; we score every
/// candidate via Sampson distance in **pixel** space (after mapping
/// `F = K2⁻ᵀ E K1⁻¹`) so the threshold semantics match `ransac_fundamental`.
///
/// `k1` / `k2` must be invertible upper-triangular intrinsics matrices.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least five points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `k1` - Intrinsics of the first camera.
/// * `k2` - Intrinsics of the second camera.
/// * `params` - Sampling budget, pixel threshold, minimum support, seed,
///   confidence and `refit` (LO-RANSAC).
///
/// # Returns
///
/// The best essential matrix, its inlier mask, count, pixel Sampson
/// `residual_sum`, iteration count, and termination reason.
///
/// # Behaviour
///
/// - **Inliers:** Sampson distance of `F = K2⁻ᵀ E K1⁻¹` in squared pixels,
///   `d ≤ threshold²` (inclusive).
/// - **Ranking:** more inliers wins, then the lower sum of inlier distances.
/// - **Stopping:** after `max_iterations` draws, or once the adaptive bound
///   for sampling without replacement reaches `confidence` (default 0.9999).
///   Full support stops after the current draw.
/// - **Minimum support:** the returned model must have `min_inliers` inliers.
///   A best model with fewer does not tighten the adaptive cap.
/// - **Refit (LO-RANSAC, default):** with `refit`, every minimal model that
///   beats all earlier minimal models and has more inliers than any model
///   refined before is refined, from draw
///   `min(50, max_iterations)` on (a model found earlier at that draw, or
///   when sampling stops), by robust Levenberg–Marquardt in `(R, t)` on the
///   Sampson error of all matches: Geman-McClure loss, width three times the
///   model's inlier noise scale, at most ten iterations. A refined model
///   replaces the winner only if it is strictly better.
///
/// # Errors
///
/// Returns [`TwoViewError::InvalidConfidence`] if `params.confidence` is not
/// finite and strictly between zero and one,
/// [`TwoViewError::InvalidThreshold`] if `params.threshold` is negative or
/// non-finite, [`TwoViewError::InvalidInput`] for unequal lengths, fewer than
/// five matches or a point mapped to infinity by an inverse intrinsics matrix,
/// or [`TwoViewError::RansacFailure`] if no model meets the requested minimum
/// support.
pub fn ransac_essential_5pt(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    k1: &Mat3F64,
    k2: &Mat3F64,
    params: &RansacParams,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_essential_5pt_with_rng(
        x1,
        x2,
        k1,
        k2,
        params,
        &mut engine::run_rng(params.random_seed),
    )
}

/// [`ransac_essential_5pt`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state. With
/// `rng = StdRng::seed_from_u64(s)` the result is identical to
/// [`ransac_essential_5pt`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least five points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `k1` - Intrinsics of the first camera.
/// * `k2` - Intrinsics of the second camera.
/// * `params` - Sampling budget, pixel threshold, minimum support and confidence.
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`ransac_essential_5pt`].
///
/// # Errors
///
/// The same as [`ransac_essential_5pt`].
pub fn ransac_essential_5pt_with_rng<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    k1: &Mat3F64,
    k2: &Mat3F64,
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    validate_params(params)?;
    if x1.len() != x2.len() || x1.len() < 5 {
        return Err(TwoViewError::InvalidInput { required: 5 });
    }
    let problem = EssentialProblem::new_pixel(x1, x2, k1, k2, params.threshold)?;
    let termination = AdaptiveCap::new(params.max_iterations, x1.len(), 5, params.confidence);
    run_essential(problem, termination, params, rng)
}

/// Estimate an **essential matrix** with RANSAC using the Nistér 5-point
/// solver on calibrated **normalized** correspondences (`x̂ = K⁻¹ · [u, v, 1]ᵀ`).
///
/// Unlike [`ransac_essential_5pt`], no camera intrinsics are applied: minimal
/// hypotheses are fitted and scored directly in normalized image coordinates,
/// with inclusive Sampson threshold `d ≤ params.threshold²` in squared
/// normalized units (see [`RansacParams::DEFAULT_NORMALIZED`]).
///
/// With `params.refit` (default) it runs LO-RANSAC as
/// [`ransac_essential_5pt`] does, in normalized units.
///
/// # Arguments
///
/// * `x1` - Calibrated normalized coordinates in the first camera (at least five).
/// * `x2` - Corresponding calibrated normalized coordinates in the second camera.
/// * `params` - Sampling budget, normalized Sampson threshold, minimum support,
///   seed and confidence.
///
/// # Returns
///
/// The best essential matrix, its inlier mask, count, normalized Sampson
/// residual sum, iteration count, and termination reason.
///
/// # Errors
///
/// Returns [`TwoViewError::InvalidConfidence`] for invalid confidence,
/// [`TwoViewError::InvalidThreshold`] for negative/non-finite threshold,
/// [`TwoViewError::InvalidInput`] for unequal lengths or fewer than five
/// matches, or [`TwoViewError::RansacFailure`] if no model meets `min_inliers`.
///
/// # Example
///
/// ```
/// use kornia_3d::pose::{ransac_essential_5pt_normalized, RansacParams};
/// use kornia_algebra::Vec2F64;
/// let x1 = vec![Vec2F64::ZERO; 4];
/// assert!(ransac_essential_5pt_normalized(&x1, &x1, &RansacParams::DEFAULT_NORMALIZED).is_err());
/// ```
pub fn ransac_essential_5pt_normalized(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_essential_5pt_normalized_with_rng(
        x1,
        x2,
        params,
        &mut engine::run_rng(params.random_seed),
    )
}

/// [`ransac_essential_5pt_normalized`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state. With
/// `rng = StdRng::seed_from_u64(s)` the result is identical to
/// [`ransac_essential_5pt_normalized`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `x1` - Calibrated normalized coordinates in the first camera (at least five).
/// * `x2` - Corresponding calibrated normalized coordinates in the second camera.
/// * `params` - Sampling budget, normalized Sampson threshold, minimum support
///   and confidence.
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`ransac_essential_5pt_normalized`].
///
/// # Errors
///
/// The same as [`ransac_essential_5pt_normalized`].
pub fn ransac_essential_5pt_normalized_with_rng<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    validate_params(params)?;
    if x1.len() != x2.len() || x1.len() < 5 {
        return Err(TwoViewError::InvalidInput { required: 5 });
    }
    let problem = EssentialProblem::new_normalized(x1, x2, params.threshold);
    let termination = AdaptiveCap::new(params.max_iterations, x1.len(), 5, params.confidence);
    run_essential(problem, termination, params, rng)
}

/// Run a five-point essential preset, with LO-RANSAC when `params.refit`.
fn run_essential<Sp: EssentialSpace, R: Rng>(
    problem: EssentialProblem<'_, Sp>,
    termination: AdaptiveCap,
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    if !params.refit {
        return run_two_view(
            problem,
            EssentialSampsonScorer,
            NoSchedule,
            termination,
            params.min_inliers,
            rng,
        );
    }
    let knob = exp::knob();
    if knob.active() {
        return essential_exp(problem, termination, params, &knob, rng);
    }
    let schedule = LoOnNewBest::new(
        RobustLm::ESSENTIAL,
        NoSchedule,
        lo_start(params.max_iterations),
    );
    run_two_view(
        problem,
        EssentialSampsonScorer,
        schedule,
        termination,
        params.min_inliers,
        rng,
    )
}

/// Coordinate-space adapter shared by pixel-space and normalized 5-point
/// essential RANSAC so minimal sampling, buffer reuse, and Sampson scoring live
/// in one implementation with zero per-candidate branching.
trait EssentialSpace {
    fn sample_points<'a>(&'a self, points: &'a PointPairs<'a>) -> (&'a [Vec2F64], &'a [Vec2F64]);
    fn to_scoring_matrix(&self, e: &Mat3F64) -> Mat3F64;
    /// `(A, B)` with scoring matrix `A E B`.
    fn lift(&self) -> (Mat3F64, Mat3F64);
}

/// Direct scoring in calibrated normalized image coordinates.
struct NormalizedSpace;

impl EssentialSpace for NormalizedSpace {
    #[inline]
    fn sample_points<'a>(&'a self, points: &'a PointPairs<'a>) -> (&'a [Vec2F64], &'a [Vec2F64]) {
        (points.x1, points.x2)
    }

    #[inline]
    fn to_scoring_matrix(&self, e: &Mat3F64) -> Mat3F64 {
        *e
    }

    fn lift(&self) -> (Mat3F64, Mat3F64) {
        (Mat3F64::IDENTITY, Mat3F64::IDENTITY)
    }
}

/// Pixel-space scoring: fits in calibrated `K⁻¹ x` space and lifts each
/// candidate via `F = K2⁻ᵀ E K1⁻¹`.
struct PixelSpace {
    x1n: Vec<Vec2F64>,
    x2n: Vec<Vec2F64>,
    k1_inv: Mat3F64,
    k2_inv_t: Mat3F64,
}

impl EssentialSpace for PixelSpace {
    #[inline]
    fn sample_points<'a>(&'a self, _points: &'a PointPairs<'a>) -> (&'a [Vec2F64], &'a [Vec2F64]) {
        (&self.x1n, &self.x2n)
    }

    #[inline]
    fn to_scoring_matrix(&self, e: &Mat3F64) -> Mat3F64 {
        self.k2_inv_t * *e * self.k1_inv
    }

    fn lift(&self) -> (Mat3F64, Mat3F64) {
        (self.k2_inv_t, self.k1_inv)
    }
}

/// Five-point essential matrix estimation shared by [`ransac_essential_5pt`]
/// and [`ransac_essential_5pt_normalized`].
struct EssentialProblem<'a, Sp> {
    points: PointPairs<'a>,
    space: Sp,
    thresh_sq: f64,
    /// Up to ten candidate Es of the last minimal sample (reused across draws).
    candidates: Vec<Mat3F64>,
}

impl<'a> EssentialProblem<'a, NormalizedSpace> {
    fn new_normalized(x1: &'a [Vec2F64], x2: &'a [Vec2F64], threshold: f64) -> Self {
        Self {
            points: PointPairs::new(x1, x2),
            space: NormalizedSpace,
            thresh_sq: threshold * threshold,
            candidates: Vec::with_capacity(MAX_ESSENTIAL_5PT_CANDIDATES),
        }
    }
}

impl<'a> EssentialProblem<'a, PixelSpace> {
    fn new_pixel(
        x1: &'a [Vec2F64],
        x2: &'a [Vec2F64],
        k1: &Mat3F64,
        k2: &Mat3F64,
        threshold: f64,
    ) -> Result<Self, TwoViewError> {
        // The solver lives in calibrated space while scoring stays in pixel
        // space: every candidate E is lifted via F = K2⁻ᵀ E K1⁻¹.
        let k1_inv = k1.inverse();
        let k2_inv = k2.inverse();
        let mut x1n = Vec::with_capacity(x1.len());
        let mut x2n = Vec::with_capacity(x1.len());
        for (p1, p2) in x1.iter().zip(x2) {
            let h1 = k1_inv * Vec3F64::new(p1.x, p1.y, 1.0);
            let h2 = k2_inv * Vec3F64::new(p2.x, p2.y, 1.0);
            if h1.z.abs() < 1e-12 || h2.z.abs() < 1e-12 {
                return Err(TwoViewError::InvalidInput { required: 5 });
            }
            x1n.push(Vec2F64::new(h1.x / h1.z, h1.y / h1.z));
            x2n.push(Vec2F64::new(h2.x / h2.z, h2.y / h2.z));
        }
        Ok(Self {
            points: PointPairs::new(x1, x2),
            space: PixelSpace {
                x1n,
                x2n,
                k1_inv,
                k2_inv_t: k2_inv.transpose(),
            },
            thresh_sq: threshold * threshold,
            candidates: Vec::with_capacity(MAX_ESSENTIAL_5PT_CANDIDATES),
        })
    }
}

impl<Sp: EssentialSpace> LocalFit for EssentialProblem<'_, Sp> {
    #[inline]
    fn min_fit(&self) -> usize {
        8
    }

    fn scaled_residuals(&self, e: &Mat3F64, out: &mut [f64]) {
        let f = self.space.to_scoring_matrix(e);
        scaled_sampson(&f, &self.points, self.thresh_sq, out);
    }
}

impl<Sp: EssentialSpace> RobustRefine for EssentialProblem<'_, Sp> {
    fn refine(
        &self,
        seed: &Mat3F64,
        idx: &[usize],
        loss: Loss,
        width_sq: f64,
        iterations: usize,
    ) -> Option<Mat3F64> {
        // The LM works in threshold units; at a zero (or underflowed)
        // threshold there are none, so the seed stays as it is.
        let inv_thr = 1.0 / self.thresh_sq.sqrt();
        if !inv_thr.is_finite() {
            return None;
        }
        let (a, b) = self.space.lift();
        let fit = EssentialLm {
            x1: self.points.x1,
            x2: self.points.x2,
            a,
            b,
            inv_thr,
        };
        // Any of the four decompositions gives the same epipolar residuals.
        let (r, t) = decompose_essential(seed)?[0];
        let t = t.normalize();
        if !(t.x.is_finite() && t.y.is_finite() && t.z.is_finite()) {
            return None;
        }
        Some(lm(&fit, &Pose { r, t }, idx, loss, width_sq, iterations).essential())
    }
}

impl<Sp: EssentialSpace> Problem for EssentialProblem<'_, Sp> {
    type Model = Mat3F64;

    #[inline]
    fn num_observations(&self) -> usize {
        self.points.len()
    }

    #[inline]
    fn sample_size(&self) -> usize {
        5
    }

    #[inline]
    fn fit_minimal(&mut self, sample: &[usize]) {
        let (x1n, x2n) = self.space.sample_points(&self.points);
        let mut s1 = [Vec2F64::ZERO; 5];
        let mut s2 = [Vec2F64::ZERO; 5];
        for (i, &idx) in sample.iter().enumerate() {
            s1[i] = x1n[idx];
            s2[i] = x2n[idx];
        }
        essential_5pt_into(&s1, &s2, &mut self.candidates);
    }

    #[inline]
    fn candidates(&self) -> &[Mat3F64] {
        &self.candidates
    }
}

/// Sampson scoring for 5-point essential candidates in either pixel or
/// normalized space.
struct EssentialSampsonScorer;

impl<Sp: EssentialSpace> Scorer<EssentialProblem<'_, Sp>> for EssentialSampsonScorer {
    type Objective = CountThenResidual;

    /// As in [`SampsonScorer`]: a five-point sample yields up to ten roots
    /// and most cannot win, so a division-free upper bound drops those that
    /// cannot even tie the incumbent, and survivors are scored exactly in
    /// chunks that stop once they cannot beat it. A returned score and mask
    /// equal [`Self::score_full`]'s.
    #[inline]
    fn score_raw(
        &mut self,
        problem: &EssentialProblem<'_, Sp>,
        e: &Mat3F64,
        bound: Option<&Score<CountThenResidual>>,
        ws: &mut Workspace,
    ) -> Option<Score<CountThenResidual>> {
        let m = coeffs(&problem.space.to_scoring_matrix(e));
        score_sampson_pruned(
            &m,
            problem.points.soa(),
            problem.thresh_sq,
            bound,
            &mut ws.mask,
        )
    }

    #[inline]
    fn score_full(
        &mut self,
        problem: &EssentialProblem<'_, Sp>,
        e: &Mat3F64,
        ws: &mut Workspace,
    ) -> Score<CountThenResidual> {
        let m = problem.space.to_scoring_matrix(e);
        count_then_residual(problem.points.sampson(&m, problem.thresh_sq, &mut ws.mask))
    }
}

/// Estimate a homography with RANSAC using the 4-point solver.
///
/// Pass [`RansacParams::DEFAULT_HOMOGRAPHY`] for the tuned defaults:
/// [`RansacParams::default`] has the epipolar presets' 0.5 px threshold.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least four points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `params` - Sampling budget, pixel threshold, minimum support, seed,
///   confidence and refit flag; [`RansacParams::DEFAULT_HOMOGRAPHY`] has the
///   tuned 4 px threshold.
///
/// # Returns
///
/// The best homography, its inlier mask, count, transfer-error `residual_sum`,
/// iteration count, and termination reason.
///
/// # Behaviour
///
/// - **Inliers:** squared transfer error `‖H x1 − x2‖² ≤ threshold²` in
///   pixels (inclusive).
/// - **Ranking:** more inliers wins, then the lower sum of inlier errors.
/// - **Stopping:** after `max_iterations` draws, at full support, or once the
///   exact without-replacement adaptive bound reaches `params.confidence`
///   (default `0.9999`). Samples with near-collinear triples or inconsistent
///   triangle orientations are rejected before fitting and still count as
///   draws. (Unlike the internal H arm of
///   [`super::TwoViewEstimator`], standalone `ransac_homography` does not
///   apply a 200-draw stagnation early exit.)
/// - **Minimum support:** the returned model must have `min_inliers`
///   inliers, otherwise the call fails. A best model with fewer does not
///   tighten the adaptive cap.
/// - **Refit (LO-RANSAC, default):** with `refit`, every minimal model that
///   beats all earlier minimal models and has more inliers than any model
///   optimized before is locally optimized, from draw
///   `min(50, max_iterations)` on (a model found earlier at that draw, or
///   when sampling stops): four DLT refits on its inliers at thresholds
///   annealed from 4× the threshold down to it, each on at most 512 of them.
///   A refit replaces the model only if it has more inliers, or as many with
///   a lower residual sum. `inliers`, `inlier_count` and `residual_sum`
///   always describe the returned `model`.
///
/// # Errors
///
/// Returns [`TwoViewError::InvalidConfidence`] if `params.confidence` is not
/// finite and strictly between zero and one, [`TwoViewError::InvalidThreshold`]
/// for negative or non-finite threshold, [`TwoViewError::InvalidInput`] for
/// unequal lengths or fewer than four matches, or [`TwoViewError::RansacFailure`]
/// if no model meets the requested minimum support.
pub fn ransac_homography(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_homography_impl(
        x1,
        x2,
        params,
        None,
        &mut engine::run_rng(params.random_seed),
    )
}

/// [`ransac_homography`] drawing its samples from `rng`.
///
/// `params.random_seed` is ignored: every random draw comes from `rng`, so a
/// run is reproducible for a given RNG state. With
/// `rng = StdRng::seed_from_u64(s)` the result is identical to
/// [`ransac_homography`] with `random_seed: Some(s)`.
///
/// # Arguments
///
/// * `x1` - Pixel coordinates in the first image (at least four points).
/// * `x2` - Corresponding pixel coordinates in the second image.
/// * `params` - Sampling budget, pixel threshold, minimum support, confidence
///   and refit flag.
/// * `rng` - Source of every random draw; advanced by the run.
///
/// # Returns
///
/// The same as [`ransac_homography`].
///
/// # Errors
///
/// The same as [`ransac_homography`].
pub fn ransac_homography_with_rng<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_homography_impl(x1, x2, params, None, rng)
}

/// Homography RANSAC configured for the F-vs-H model-selection arm of
/// [`super::TwoViewEstimator`], with a 200-draw stagnation early exit so
/// non-planar scenes do not burn the full iteration budget.
pub(super) fn ransac_homography_for_model_selection(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    let mut rng = engine::run_rng(params.random_seed);
    ransac_homography_for_model_selection_with_rng(x1, x2, params, &mut rng)
}

/// [`ransac_homography_for_model_selection`] drawing its samples from `rng`.
pub(super) fn ransac_homography_for_model_selection_with_rng<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    ransac_homography_impl(x1, x2, params, Some(HOMOGRAPHY_STAGNATION_LIMIT), rng)
}

fn ransac_homography_impl<R: Rng>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    params: &RansacParams,
    stagnation: Option<usize>,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    validate_params(params)?;
    if x1.len() != x2.len() || x1.len() < 4 {
        return Err(TwoViewError::InvalidInput { required: 4 });
    }
    let problem = HomographyProblem {
        points: PointPairs::new(x1, x2),
        thresh_sq: params.threshold * params.threshold,
        candidate: None,
    };
    let mut termination = AdaptiveCap::new(params.max_iterations, x1.len(), 4, params.confidence);
    if let Some(limit) = stagnation {
        termination = termination.with_stagnation(limit);
    }
    if !params.refit {
        return run_two_view(
            problem,
            TransferScorer,
            NoSchedule,
            termination,
            params.min_inliers,
            rng,
        );
    }
    let knob = exp::knob();
    if knob.active() {
        return homography_exp(problem, termination, params, &knob, rng);
    }
    let schedule = LoOnNewBest::new(
        AnnealedLsq::HOMOGRAPHY,
        NoSchedule,
        lo_start(params.max_iterations),
    );
    run_two_view(
        problem,
        TransferScorer,
        schedule,
        termination,
        params.min_inliers,
        rng,
    )
}

/// Four-point homography estimation in pixel space.
struct HomographyProblem<'a> {
    points: PointPairs<'a>,
    thresh_sq: f64,
    candidate: Option<Mat3F64>,
}

impl HomographyProblem<'_> {
    #[inline]
    fn minimal_sample(&self, sample: &[usize]) -> ([[f64; 2]; 4], [[f64; 2]; 4]) {
        let mut s1 = [[0.0; 2]; 4];
        let mut s2 = [[0.0; 2]; 4];
        for (i, &idx) in sample.iter().enumerate() {
            s1[i] = [self.points.x1[idx].x, self.points.x1[idx].y];
            s2[i] = [self.points.x2[idx].x, self.points.x2[idx].y];
        }
        (s1, s2)
    }
}

impl LocalFit for HomographyProblem<'_> {
    #[inline]
    fn min_fit(&self) -> usize {
        4
    }

    fn scaled_residuals(&self, h: &Mat3F64, out: &mut [f64]) {
        let c = coeffs(h);
        let scale = ResidualScale::new(self.thresh_sq);
        for (o, (&p1, &p2)) in out
            .iter_mut()
            .zip(self.points.x1.iter().zip(self.points.x2))
        {
            *o = scale.apply(transfer::transfer(&c, p1, p2));
        }
    }
}

impl LeastSquaresFit for HomographyProblem<'_> {
    fn fit(&self, idx: &[usize], out: &mut Vec<Mat3F64>) {
        out.extend(homography_dlt_indices(self.points.x1, self.points.x2, idx).ok());
    }
}

impl Problem for HomographyProblem<'_> {
    type Model = Mat3F64;

    #[inline]
    fn num_observations(&self) -> usize {
        self.points.len()
    }

    #[inline]
    fn sample_size(&self) -> usize {
        4
    }

    /// Reject near-collinear samples and samples that straddle the projective
    /// horizon before fitting a homography.
    #[inline]
    fn check_sample(&self, sample: &[usize]) -> bool {
        let (s1, s2) = self.minimal_sample(sample);
        homography_sample_is_consistent(&s1, &s2)
    }

    #[inline]
    fn fit_minimal(&mut self, sample: &[usize]) {
        let (s1, s2) = self.minimal_sample(sample);
        let mut h = [[0.0; 3]; 3];
        self.candidate = homography_4pt2d(&s1, &s2, &mut h).ok().map(|()| {
            Mat3F64::from_cols(
                Vec3F64::new(h[0][0], h[1][0], h[2][0]),
                Vec3F64::new(h[0][1], h[1][1], h[2][1]),
                Vec3F64::new(h[0][2], h[1][2], h[2][2]),
            )
        });
    }

    #[inline]
    fn candidates(&self) -> &[Mat3F64] {
        self.candidate.as_slice()
    }
}

/// Inclusive transfer-error scoring.
struct TransferScorer;

impl Scorer<HomographyProblem<'_>> for TransferScorer {
    type Objective = CountThenResidual;

    #[inline]
    fn score_full(
        &mut self,
        problem: &HomographyProblem<'_>,
        h: &Mat3F64,
        ws: &mut Workspace,
    ) -> Score<CountThenResidual> {
        count_then_residual(problem.points.transfer(h, problem.thresh_sq, &mut ws.mask))
    }
}

/// True if any 3 of the 4 points are (near-)collinear.
///
/// Uses a scale-aware threshold: points spread over a 100-px patch and a 10-px
/// patch should both survive unless they're genuinely collinear. The threshold
/// scales with the sample's bounding-box area to avoid false positives at small
/// scales and false negatives at large scales.
pub(super) fn sample_is_degenerate(pts: &[[f64; 2]; 4]) -> bool {
    has_near_collinear_triplet(pts, sample_area_tolerance(sample_span(pts).max(1.0)))
}

/// The VSAC/OpenCV homography same-side test via signed triangle areas.
/// See Márquez-Neila et al., "Speeding-up homography estimation in mobile
/// devices", JRTIP, doi:10.1007/s11554-012-0314-1.
/// As in OpenCV's legacy homography estimator, a common reversal also passes
/// so a reflected image can still be registered. The orientation change
/// of each triangle has the sign of `det(H) / (w0 * w1 * w2)`, where `w`
/// is the projective denominator. A mix of signs puts the sample on both
/// sides of the projective horizon.
#[inline]
fn homography_sample_is_consistent(first: &[[f64; 2]; 4], second: &[[f64; 2]; 4]) -> bool {
    let Some(first) = triangle_orientations(first) else {
        return false;
    };
    let Some(second) = triangle_orientations(second) else {
        return false;
    };
    first
        .into_iter()
        .zip(second)
        .all(|(a, b)| (a == b) == (first[0] == second[0]))
}

/// Return whether each signed triangle area is positive, or `None` if any
/// area is non-finite or its magnitude is below the near-collinearity tolerance.
fn triangle_orientations(pts: &[[f64; 2]; 4]) -> Option<[bool; 4]> {
    const MAX_UNSCALED_SPAN: f64 = 1e150;
    const LARGE_SAMPLE_SCALE: f64 = 1e-160;
    let span = sample_span(pts);
    let scaled;
    let (pts, span) = if span > MAX_UNSCALED_SPAN {
        // Scale the coordinates before subtracting or multiplying. The
        // original span already exceeds the one-pixel floor, so use the
        // scaled span without a floor to keep the same relative tolerance.
        scaled = pts.map(|[x, y]| [x * LARGE_SAMPLE_SCALE, y * LARGE_SAMPLE_SCALE]);
        (&scaled, sample_span(&scaled))
    } else {
        (pts, span.max(1.0))
    };
    let tolerance = sample_area_tolerance(span);
    let mut orientations = [false; 4];
    for (orientation, area) in orientations.iter_mut().zip(signed_triangle_areas(pts)) {
        if !area.is_finite() || area.abs() < tolerance {
            return None;
        }
        *orientation = area > 0.0;
    }
    Some(orientations)
}

/// Return the longer side of the points' bounding box.
fn sample_span(pts: &[[f64; 2]; 4]) -> f64 {
    let mut xmin = pts[0][0];
    let mut xmax = pts[0][0];
    let mut ymin = pts[0][1];
    let mut ymax = pts[0][1];
    for p in pts.iter().skip(1) {
        if p[0] < xmin {
            xmin = p[0];
        }
        if p[0] > xmax {
            xmax = p[0];
        }
        if p[1] < ymin {
            ymin = p[1];
        }
        if p[1] > ymax {
            ymax = p[1];
        }
    }
    (xmax - xmin).max(ymax - ymin)
}

/// Area tolerance equal to 1% of the squared span in the coordinates being
/// tested. Callers apply the one-pixel floor in the original coordinates.
fn sample_area_tolerance(span: f64) -> f64 {
    0.01 * span * span
}

// ---------------------------------------------------------------------------
// EXPERIMENT ONLY: profile-marginal scoring and Welsch half-quadratic LO.
// ---------------------------------------------------------------------------


/// MSAC cost `Σ min(r²/θ², 1)` (lower is better) and the inliers' residual
/// sum in squared pixels (EXPERIMENT; PoseLib's scoring).
#[derive(Debug, Clone, Copy, PartialEq)]
struct MsacObjective {
    cost: f64,
    residual: f64,
}

impl Objective for MsacObjective {
    #[inline]
    fn worst() -> Self {
        Self {
            cost: f64::INFINITY,
            residual: f64::INFINITY,
        }
    }

    #[inline]
    fn beats(&self, incumbent: &Self, ties: Ties) -> bool {
        match ties {
            Ties::Strict => self.cost < incumbent.cost,
            Ties::AcceptTies => self.cost <= incumbent.cost,
        }
    }
}

impl TwoViewObjective for MsacObjective {
    #[inline]
    fn residual_sum(&self) -> f64 {
        self.residual
    }
}

/// An MSAC score from a kernel's inclusive `(count, residual sum)` over `n`
/// observations at squared threshold `thresh_sq`.
#[inline]
fn msac_score(n: usize, thresh_sq: f64, (count, residual): (usize, f64)) -> Score<MsacObjective> {
    let inlier_part = if thresh_sq > 0.0 { residual / thresh_sq } else { 0.0 };
    Score {
        objective: MsacObjective {
            cost: inlier_part + (n - count) as f64,
            residual,
        },
        support: count,
    }
}

/// MSAC scoring of a Sampson problem: drop a candidate whose support upper
/// bound already leaves an MSAC cost of at least the incumbent's, then score
/// it with the SIMD inclusive kernel.
#[inline]
fn msac_sampson(
    m: &Mat3F64,
    points: &PointPairs<'_>,
    thresh_sq: f64,
    bound: Option<&Score<MsacObjective>>,
    mask: &mut [bool],
) -> Option<Score<MsacObjective>> {
    let n = points.len();
    let c = coeffs(m);
    if let Some(b) = bound {
        let gap = n as f64 - b.objective.cost;
        if gap.is_finite() && gap >= 0.0 {
            // cost >= n - support, so support <= floor(n - best) cannot win.
            let prune_at = gap.floor() as usize;
            if sampson::support_upper_bound(&c, points.soa(), thresh_sq, prune_at).is_none() {
                return None;
            }
        }
    }
    Some(msac_score(
        n,
        thresh_sq,
        sampson::score_inclusive(&c, points.soa(), thresh_sq, mask),
    ))
}

/// MSAC scorer for every two-view problem (EXPERIMENT).
struct MsacScorer;

impl<const SAMPLE_SIZE: usize> Scorer<FundamentalProblem<'_, SAMPLE_SIZE>> for MsacScorer {
    type Objective = MsacObjective;

    #[inline]
    fn score_raw(
        &mut self,
        problem: &FundamentalProblem<'_, SAMPLE_SIZE>,
        f: &Mat3F64,
        bound: Option<&Score<MsacObjective>>,
        ws: &mut Workspace,
    ) -> Option<Score<MsacObjective>> {
        msac_sampson(f, &problem.points, problem.thresh_sq, bound, &mut ws.mask)
    }

    #[inline]
    fn score_full(
        &mut self,
        problem: &FundamentalProblem<'_, SAMPLE_SIZE>,
        f: &Mat3F64,
        ws: &mut Workspace,
    ) -> Score<MsacObjective> {
        let n = problem.points.len();
        msac_score(n, problem.thresh_sq, problem.points.sampson(f, problem.thresh_sq, &mut ws.mask))
    }
}

impl<Sp: EssentialSpace> Scorer<EssentialProblem<'_, Sp>> for MsacScorer {
    type Objective = MsacObjective;

    #[inline]
    fn score_raw(
        &mut self,
        problem: &EssentialProblem<'_, Sp>,
        e: &Mat3F64,
        bound: Option<&Score<MsacObjective>>,
        ws: &mut Workspace,
    ) -> Option<Score<MsacObjective>> {
        let f = problem.space.to_scoring_matrix(e);
        msac_sampson(&f, &problem.points, problem.thresh_sq, bound, &mut ws.mask)
    }

    #[inline]
    fn score_full(
        &mut self,
        problem: &EssentialProblem<'_, Sp>,
        e: &Mat3F64,
        ws: &mut Workspace,
    ) -> Score<MsacObjective> {
        let f = problem.space.to_scoring_matrix(e);
        let n = problem.points.len();
        msac_score(n, problem.thresh_sq, problem.points.sampson(&f, problem.thresh_sq, &mut ws.mask))
    }
}

impl Scorer<HomographyProblem<'_>> for MsacScorer {
    type Objective = MsacObjective;

    #[inline]
    fn score_full(
        &mut self,
        problem: &HomographyProblem<'_>,
        h: &Mat3F64,
        ws: &mut Workspace,
    ) -> Score<MsacObjective> {
        let n = problem.points.len();
        msac_score(n, problem.thresh_sq, problem.points.transfer(h, problem.thresh_sq, &mut ws.mask))
    }
}

fn fundamental_exp<const SAMPLE_SIZE: usize, R: Rng>(
    problem: FundamentalProblem<'_, SAMPLE_SIZE>,
    termination: AdaptiveCap,
    params: &RansacParams,
    knob: &Knob,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    let n = problem.num_observations();
    let thresh_sq = problem.thresh_sq;
    if knob.msac {
        fundamental_lo(problem, MsacScorer, termination, params, knob, rng)
    } else if knob.profile {
        let sc = ProfileScorer::new::<FundamentalProblem<'_, SAMPLE_SIZE>>(n, thresh_sq, knob.k_score, knob.cap);
        fundamental_lo(problem, sc, termination, params, knob, rng)
    } else {
        fundamental_lo(problem, SampsonScorer, termination, params, knob, rng)
    }
}

fn fundamental_lo<'a, const SAMPLE_SIZE: usize, Sc, R>(
    problem: FundamentalProblem<'a, SAMPLE_SIZE>,
    scorer: Sc,
    termination: AdaptiveCap,
    params: &RansacParams,
    knob: &Knob,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError>
where
    Sc: Scorer<FundamentalProblem<'a, SAMPLE_SIZE>>,
    Sc::Objective: TwoViewObjective,
    R: Rng,
{
    let start = knob.lo_start(params.max_iterations);
    let gate = knob.support_gate();
    let post = FinalHq {
        lo: knob.final_lo(),
        inner: DegensacRecovery {
            min_support: params.min_inliers,
        },
    };
    if knob.hq {
        let schedule = LoOnNewBest::new(knob.hq_lo(), post, start).with_support_gate(gate);
        run_two_view(problem, scorer, schedule, termination, params.min_inliers, rng)
    } else {
        let schedule = LoOnNewBest::new(InnerRansac::FUNDAMENTAL, post, start).with_support_gate(gate);
        run_two_view(problem, scorer, schedule, termination, params.min_inliers, rng)
    }
}

fn essential_exp<Sp: EssentialSpace, R: Rng>(
    problem: EssentialProblem<'_, Sp>,
    termination: AdaptiveCap,
    params: &RansacParams,
    knob: &Knob,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    let n = problem.num_observations();
    let thresh_sq = problem.thresh_sq;
    if knob.msac {
        essential_lo(problem, MsacScorer, termination, params, knob, rng)
    } else if knob.profile {
        let sc = ProfileScorer::new::<EssentialProblem<'_, Sp>>(n, thresh_sq, knob.k_score, knob.cap);
        essential_lo(problem, sc, termination, params, knob, rng)
    } else {
        essential_lo(problem, EssentialSampsonScorer, termination, params, knob, rng)
    }
}

fn essential_lo<'a, Sp: EssentialSpace, Sc, R>(
    problem: EssentialProblem<'a, Sp>,
    scorer: Sc,
    termination: AdaptiveCap,
    params: &RansacParams,
    knob: &Knob,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError>
where
    Sc: Scorer<EssentialProblem<'a, Sp>>,
    Sc::Objective: TwoViewObjective,
    R: Rng,
{
    let start = knob.lo_start(params.max_iterations);
    let gate = knob.support_gate();
    let post = knob.final_polish(
        params.threshold,
        FinalHq {
            lo: knob.final_lo(),
            inner: NoSchedule,
        },
    );
    if knob.hq {
        let schedule = LoOnNewBest::new(knob.hq_lo(), post, start).with_support_gate(gate);
        run_two_view(problem, scorer, schedule, termination, params.min_inliers, rng)
    } else {
        let schedule = LoOnNewBest::new(RobustLm::ESSENTIAL, post, start).with_support_gate(gate);
        run_two_view(problem, scorer, schedule, termination, params.min_inliers, rng)
    }
}

fn homography_exp<R: Rng>(
    problem: HomographyProblem<'_>,
    termination: AdaptiveCap,
    params: &RansacParams,
    knob: &Knob,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError> {
    let n = problem.num_observations();
    let thresh_sq = problem.thresh_sq;
    if knob.msac {
        homography_lo(problem, MsacScorer, termination, params, knob, rng)
    } else if knob.profile {
        let sc = ProfileScorer::new::<HomographyProblem<'_>>(n, thresh_sq, knob.k_score, knob.cap);
        homography_lo(problem, sc, termination, params, knob, rng)
    } else {
        homography_lo(problem, TransferScorer, termination, params, knob, rng)
    }
}

fn homography_lo<'a, Sc, R>(
    problem: HomographyProblem<'a>,
    scorer: Sc,
    termination: AdaptiveCap,
    params: &RansacParams,
    knob: &Knob,
    rng: &mut R,
) -> Result<RansacResult<Mat3F64>, TwoViewError>
where
    Sc: Scorer<HomographyProblem<'a>>,
    Sc::Objective: TwoViewObjective,
    R: Rng,
{
    let start = knob.lo_start(params.max_iterations);
    let gate = knob.support_gate();
    let post = FinalHq {
        lo: knob.final_lo(),
        inner: NoSchedule,
    };
    if knob.hq {
        let schedule = LoOnNewBest::new(knob.hq_lo(), post, start).with_support_gate(gate);
        run_two_view(problem, scorer, schedule, termination, params.min_inliers, rng)
    } else {
        let schedule = LoOnNewBest::new(AnnealedLsq::HOMOGRAPHY, post, start).with_support_gate(gate);
        run_two_view(problem, scorer, schedule, termination, params.min_inliers, rng)
    }
}

impl<const SAMPLE_SIZE: usize> ProfileDims for FundamentalProblem<'_, SAMPLE_SIZE> {
    const CODIM: usize = 1;
    const MODEL_DOF: usize = 7;

    fn profile_residuals(&self, f: &Mat3F64, out: &mut [f64]) {
        scaled_sampson_soa(f, &self.points, self.thresh_sq, out);
    }
}

impl<Sp: EssentialSpace> ProfileDims for EssentialProblem<'_, Sp> {
    const CODIM: usize = 1;
    const MODEL_DOF: usize = 5;

    fn profile_residuals(&self, e: &Mat3F64, out: &mut [f64]) {
        let f = self.space.to_scoring_matrix(e);
        scaled_sampson_soa(&f, &self.points, self.thresh_sq, out);
    }
}

/// Scaled Sampson distances over the SoA coordinates in one branch-free loop
/// the compiler vectorizes (EXPERIMENT; the profile scorer's residual pass).
/// Same guard as [`sampson::sampson`]: `e²` when the denominator is at most
/// 1e-12; non-finite results become infinity.
fn scaled_sampson_soa(f: &Mat3F64, points: &PointPairs<'_>, thresh_sq: f64, out: &mut [f64]) {
    let inv = 1.0 / thresh_sq;
    if !inv.is_finite() {
        scaled_sampson(f, points, thresh_sq, out);
        return;
    }
    let [f00, f01, f02, f10, f11, f12, f20, f21, f22] = coeffs(f);
    let n = out.len().min(points.x1_x.len());
    let (ax, ay) = (&points.x1_x[..n], &points.x1_y[..n]);
    let (bx, by) = (&points.x2_x[..n], &points.x2_y[..n]);
    for i in 0..n {
        let (x, y, u, v) = (ax[i], ay[i], bx[i], by[i]);
        let fx = f00 * x + f01 * y + f02;
        let fy = f10 * x + f11 * y + f12;
        let fz = f20 * x + f21 * y + f22;
        let tx = f00 * u + f10 * v + f20;
        let ty = f01 * u + f11 * v + f21;
        let e = fx * u + fy * v + fz;
        let d = fx * fx + fy * fy + tx * tx + ty * ty;
        let e2 = e * e;
        let r = if d > 1e-12 { e2 / d } else { e2 } * inv;
        out[i] = if r.is_finite() { r } else { f64::INFINITY };
    }
}

impl ProfileDims for HomographyProblem<'_> {
    const CODIM: usize = 2;
    const MODEL_DOF: usize = 8;
}

/// Every observation, or an even stride of at most `cap` of them.
fn hq_subset(n: usize, cap: usize, idx: Option<&[usize]>) -> Vec<usize> {
    let all: Vec<usize> = match idx {
        Some(i) => i.to_vec(),
        None => (0..n).collect(),
    };
    let m = all.len();
    if cap == 0 || m <= cap {
        all
    } else {
        (0..cap).map(|k| all[k * m / cap]).collect()
    }
}

/// `1/θ`, or `None` at a zero or underflowed threshold.
fn inverse_threshold(thresh_sq: f64) -> Option<f64> {
    let inv = 1.0 / thresh_sq.sqrt();
    inv.is_finite().then_some(inv)
}

impl<const SAMPLE_SIZE: usize> HqRefine for FundamentalProblem<'_, SAMPLE_SIZE> {
    fn welsch_hq_opts(
        &self,
        seed: &Mat3F64,
        c2: f64,
        opts: HqOpts,
        idx: Option<&[usize]>,
    ) -> Option<Mat3F64> {
        let inv_thr = inverse_threshold(self.thresh_sq)?;
        let n = self.points.len();
        let t1 = hartley_transform(hartley_of(self.points.x1, 0..n));
        let t2 = hartley_transform(hartley_of(self.points.x2, 0..n));
        let fit = FundamentalLm {
            x1: self.points.x1,
            x2: self.points.x2,
            a: t2.transpose(),
            b: t1,
            inv_thr,
        };
        let s0 = fit.state_of(seed)?;
        let s = hq_welsch_on(&fit, &s0, &hq_subset(n, opts.cap, idx), c2, opts.iterations, opts.zero_clamp, opts.cost_tol);
        let f = fit.fundamental(&s);
        f.is_finite().then_some(f)
    }
}

impl<Sp: EssentialSpace> HqRefine for EssentialProblem<'_, Sp> {
    fn welsch_hq_opts(
        &self,
        seed: &Mat3F64,
        c2: f64,
        opts: HqOpts,
        idx: Option<&[usize]>,
    ) -> Option<Mat3F64> {
        let inv_thr = inverse_threshold(self.thresh_sq)?;
        let (a, b) = self.space.lift();
        let fit = EssentialLm {
            x1: self.points.x1,
            x2: self.points.x2,
            a,
            b,
            inv_thr,
        };
        let (r, t) = decompose_essential(seed)?[0];
        let t = t.normalize();
        if !(t.x.is_finite() && t.y.is_finite() && t.z.is_finite()) {
            return None;
        }
        let n = self.points.len();
        let s = hq_welsch_on(&fit, &Pose { r, t }, &hq_subset(n, opts.cap, idx), c2, opts.iterations, opts.zero_clamp, opts.cost_tol);
        Some(s.essential())
    }
}

impl HqRefine for HomographyProblem<'_> {
    fn welsch_hq_opts(
        &self,
        seed: &Mat3F64,
        c2: f64,
        opts: HqOpts,
        idx: Option<&[usize]>,
    ) -> Option<Mat3F64> {
        let inv_thr = inverse_threshold(self.thresh_sq)?;
        let n = self.points.len();
        let t1 = hartley_transform(hartley_of(self.points.x1, 0..n));
        let t2 = hartley_transform(hartley_of(self.points.x2, 0..n));
        let fit = HomographyLm {
            x1: self.points.x1,
            x2: self.points.x2,
            t1,
            t2_inv: t2.inverse(),
            inv_thr,
        };
        let s0 = fit.state_of(seed)?;
        let s = hq_welsch_on(&fit, &s0, &hq_subset(n, opts.cap, idx), c2, opts.iterations, opts.zero_clamp, opts.cost_tol);
        let h = fit.homography(&s);
        h.is_finite().then_some(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::homography_dlt;
    use crate::ransac::engine::{LocalOptimizer, Seed, Ties};
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn homography_sample_requires_consistent_orientation() -> Result<(), TwoViewError> {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let reflected = square.map(|[x, y]| [-x, y]);
        let crossed = [square[0], square[1], square[3], square[2]];
        let thin = [square[0], square[1], [1.0, 0.001], square[3]];
        let params = RansacParams {
            max_iterations: 1,
            min_inliers: 4,
            random_seed: Some(0),
            refit: false,
            ..Default::default()
        };
        let source = square.map(|[x, y]| Vec2F64::new(x, y));
        // OpenCV 5.0.0 findHomography with legacy RANSAC and a 1e-5 px
        // threshold returned 8/8 inliers for identity and reflection, and no
        // model for the crossed sample. Each match was repeated twice so
        // OpenCV runs RANSAC instead of its exactly-four-points shortcut.
        for (destination, accepted) in [(square, true), (reflected, true), (crossed, false)] {
            assert_eq!(
                homography_sample_is_consistent(&square, &destination),
                accepted
            );
            let destination = destination.map(|[x, y]| Vec2F64::new(x, y));
            let result = ransac_homography(&source, &destination, &params);
            if accepted {
                assert_eq!(result?.inlier_count, 4);
            } else {
                assert!(matches!(result, Err(TwoViewError::RansacFailure)));
            }
        }
        // Kornia's scale-aware area tolerance also rejects the thin sample.
        assert!(!homography_sample_is_consistent(&square, &thin));
        Ok(())
    }

    #[test]
    fn homography_sample_orientation_survives_extreme_scale() -> Result<(), TwoViewError> {
        let side = 2.0_f64.powi(600);
        let square = [[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]];
        let thin = [square[0], square[1], [side, side / 1024.0], square[3]];
        let crossed = [square[0], square[1], square[3], square[2]];
        assert!(!homography_sample_is_consistent(&square, &thin));
        assert!(!homography_sample_is_consistent(&square, &crossed));

        let points = square.map(|[x, y]| Vec2F64::new(x, y));
        let params = RansacParams {
            threshold: 1.0,
            max_iterations: 1,
            min_inliers: 4,
            random_seed: Some(0),
            refit: false,
            ..Default::default()
        };
        assert_eq!(
            ransac_homography(&points, &points, &params)?.inlier_count,
            4
        );
        Ok(())
    }

    /// Inclusive inlier threshold (px) of the refit fixtures.
    const THRESHOLD: f64 = 1.0;

    fn h_true() -> Mat3F64 {
        Mat3F64::from_cols(
            Vec3F64::new(1.0, 0.02, 0.0),
            Vec3F64::new(0.01, 1.0, 0.0),
            Vec3F64::new(5.0, -3.0, 1.0),
        )
    }

    /// `h` followed by a shift of `dx` pixels along x in the second image.
    fn shifted(h: Mat3F64, dx: f64) -> Mat3F64 {
        let shift = Mat3F64::from_cols(
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(dx, 0.0, 1.0),
        );
        shift * h
    }

    fn map(h: &Mat3F64, p: Vec2F64) -> Vec2F64 {
        let q = *h * Vec3F64::new(p.x, p.y, 1.0);
        Vec2F64::new(q.x / q.z, q.y / q.z)
    }

    /// A 5×4 lattice over [0, 400] × [0, 300], mapped exactly by `h_true`.
    fn lattice() -> (Vec<Vec2F64>, Vec<Vec2F64>) {
        let x1: Vec<Vec2F64> = (0..20)
            .map(|i| Vec2F64::new((i % 5) as f64 * 100.0, (i / 5) as f64 * 100.0))
            .collect();
        let x2 = x1.iter().map(|&p| map(&h_true(), p)).collect();
        (x1, x2)
    }

    /// Add a match whose second point is `h_true(at) + (dx, 0)`; returns its index.
    fn push(x1: &mut Vec<Vec2F64>, x2: &mut Vec<Vec2F64>, at: (f64, f64), dx: f64) -> usize {
        let p = Vec2F64::new(at.0, at.1);
        let q = map(&h_true(), p);
        x1.push(p);
        x2.push(Vec2F64::new(q.x + dx, q.y));
        x1.len() - 1
    }

    /// A model with the mask, support and residual sum the run would report.
    #[derive(Debug, PartialEq)]
    struct Fit {
        model: Mat3F64,
        inliers: Vec<bool>,
        support: usize,
        residual: f64,
    }

    fn problem<'a>(x1: &'a [Vec2F64], x2: &'a [Vec2F64]) -> HomographyProblem<'a> {
        HomographyProblem {
            points: PointPairs::new(x1, x2),
            thresh_sq: THRESHOLD * THRESHOLD,
            candidate: None,
        }
    }

    /// `h` scored on every match by the production scorer.
    fn score(x1: &[Vec2F64], x2: &[Vec2F64], h: Mat3F64) -> Fit {
        let mut ws = Workspace::new(vec![false; x1.len()]);
        let s = TransferScorer.score_full(&problem(x1, x2), &h, &mut ws);
        Fit {
            model: h,
            inliers: ws.mask,
            support: s.support,
            residual: s.objective.residual,
        }
    }

    /// Run the homography's local optimization from a seed `h0` that is
    /// also the incumbent (scored on all matches); returns the incumbent
    /// before and after.
    fn refit(x1: &[Vec2F64], x2: &[Vec2F64], h0: Mat3F64) -> (Fit, Fit) {
        let n = x1.len();
        let problem = problem(x1, x2);
        let mut scorer = TransferScorer;
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let s = scorer.score_full(&problem, &h0, &mut ws);
        let seed = Seed {
            model: h0,
            score: s,
            mask: ws.mask.clone(),
        };
        assert!(best.consider(&h0, s, &mut ws.mask, Ties::Strict));
        let before = score(x1, x2, h0);
        let mut termination = AdaptiveCap::new(1, n, 4, 0.99);
        let mut rng = StdRng::seed_from_u64(0);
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
        let mut lo = AnnealedLsq::HOMOGRAPHY;
        LocalOptimizer::optimize(&mut lo, &mut stage, &seed);
        let after = Fit {
            model: best.model.expect("the incumbent keeps a model"),
            inliers: best.inliers,
            support: best.score.support,
            residual: best.score.objective.residual,
        };
        (before, after)
    }

    /// The returned mask, support and residual sum are those of the returned model.
    fn assert_describes_its_model(x1: &[Vec2F64], x2: &[Vec2F64], fit: &Fit) {
        assert_eq!(fit, &score(x1, x2, fit.model));
    }

    #[test]
    fn homography_lo_swaps_one_inlier_at_equal_count() {
        let (mut x1, mut x2) = lattice();
        let a = push(&mut x1, &mut x2, (200.0, 150.0), 1.4);
        let b = push(&mut x1, &mut x2, (100.0, 250.0), -0.7);
        let h0 = shifted(h_true(), 0.6);
        let (before, after) = refit(&x1, &x2, h0);
        assert_eq!(before.support, 21);
        assert!(before.inliers[a] && !before.inliers[b]);

        assert_ne!(after.model, h0, "a DLT refit must be kept");
        assert!(!after.inliers[a] && after.inliers[b]);
        assert_eq!(after.support, 21);
        assert_describes_its_model(&x1, &x2, &after);
    }

    #[test]
    fn homography_lo_refit_that_loses_an_inlier_is_rejected() {
        let (mut x1, mut x2) = lattice();
        let a = push(&mut x1, &mut x2, (200.0, 150.0), 1.4);
        let h0 = shifted(h_true(), 0.6);
        let (before, after) = refit(&x1, &x2, h0);
        assert_eq!(before.support, 21);
        assert!(before.inliers[a]);
        // The refit lowers the residual over the old inliers but drops `a`.
        assert_eq!(after, before);
    }

    /// The seed misses twelve matches 1.5 px from it; the first refit, at
    /// 4× the threshold, takes them in, and the result keeps all 32.
    #[test]
    fn homography_lo_gains_the_inliers_the_seed_missed() {
        let (mut x1, mut x2) = lattice();
        for i in 0..12 {
            let at = (50.0 + (i % 4) as f64 * 100.0, 50.0 + (i / 4) as f64 * 100.0);
            push(&mut x1, &mut x2, at, -0.9);
        }
        let h0 = shifted(h_true(), 0.6);
        let (before, after) = refit(&x1, &x2, h0);
        assert_eq!(before.support, 20);

        assert_eq!(after.support, 32);
        assert_describes_its_model(&x1, &x2, &after);
    }

    #[test]
    fn homography_lo_on_full_support_keeps_the_full_mask() {
        let (x1, x2) = lattice();
        let h0 = shifted(h_true(), 0.2);
        let (before, after) = refit(&x1, &x2, h0);
        assert_eq!(before.support, 20);

        assert_ne!(after.model, h0, "a DLT refit must be kept");
        assert_eq!(after.inliers, vec![true; 20]);
        assert_eq!(after.support, 20);
        assert_describes_its_model(&x1, &x2, &after);
    }

    /// Local optimization whose DLT fails leaves the incumbent as it was. Every second
    /// point sits at (100, 100), which makes the DLT system singular; the rank-1
    /// `h0` maps every first point there, so all 20 matches are inliers.
    #[test]
    fn homography_lo_refit_that_fails_keeps_the_incumbent() {
        let (x1, _) = lattice();
        let x2 = vec![Vec2F64::new(100.0, 100.0); x1.len()];
        let h0 = Mat3F64::from_cols(
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(100.0, 100.0, 1.0),
        );
        assert!(homography_dlt(&x1, &x2).is_err());
        let (before, after) = refit(&x1, &x2, h0);
        assert_eq!(before.support, 20);

        assert_eq!(after.model, h0);
        assert_eq!(after.inliers, before.inliers);
        assert_eq!(after.support, before.support);
    }

    /// Scores every root in full: the reference for the pruning scorers.
    struct FullEssentialScorer;

    impl<Sp: EssentialSpace> Scorer<EssentialProblem<'_, Sp>> for FullEssentialScorer {
        type Objective = CountThenResidual;

        fn score_full(
            &mut self,
            problem: &EssentialProblem<'_, Sp>,
            e: &Mat3F64,
            ws: &mut Workspace,
        ) -> Score<CountThenResidual> {
            EssentialSampsonScorer.score_full(problem, e, ws)
        }
    }

    /// Pruning roots against the incumbent changes nothing the run returns:
    /// the same model, mask, score and draw count as scoring every root.
    #[test]
    fn essential_pruning_returns_what_full_scoring_returns() {
        use rand::RngExt;
        let k = Mat3F64::from_cols(
            Vec3F64::new(800.0, 0.0, 0.0),
            Vec3F64::new(0.0, 800.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let (s, c) = 0.1f64.sin_cos();
        let r = Mat3F64::from_cols(
            Vec3F64::new(c, 0.0, -s),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(s, 0.0, c),
        );
        let t = Vec3F64::new(1.0, 0.05, 0.1);
        for seed in 0..8u64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let (mut x1, mut x2) = (Vec::new(), Vec::new());
            for i in 0..150 {
                let p = Vec3F64::new(
                    rng.random_range(-2.0..2.0),
                    rng.random_range(-1.5..1.5),
                    rng.random_range(4.0..9.0),
                );
                let project = |q: Vec3F64| {
                    let h = k * q;
                    Vec2F64::new(h.x / h.z, h.y / h.z)
                };
                let n1 = Vec2F64::new(rng.random_range(-0.4..0.4), rng.random_range(-0.4..0.4));
                let n2 = Vec2F64::new(rng.random_range(-0.4..0.4), rng.random_range(-0.4..0.4));
                x1.push(project(p) + n1);
                x2.push(if i % 3 == 0 {
                    Vec2F64::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0))
                } else {
                    project(r * p + t) + n2
                });
            }
            for threshold in [0.5, 1.0, 2.0] {
                let run = |pruning: bool| {
                    let problem = EssentialProblem::new_pixel(&x1, &x2, &k, &k, threshold).unwrap();
                    let termination = AdaptiveCap::new(300, x1.len(), 5, 0.99999999);
                    let mut rng = engine::run_rng(Some(seed));
                    if pruning {
                        run_two_view(
                            problem,
                            EssentialSampsonScorer,
                            NoSchedule,
                            termination,
                            5,
                            &mut rng,
                        )
                    } else {
                        run_two_view(
                            problem,
                            FullEssentialScorer,
                            NoSchedule,
                            termination,
                            5,
                            &mut rng,
                        )
                    }
                };
                let (pruned, full) = (run(true).unwrap(), run(false).unwrap());
                assert_eq!(
                    pruned.model, full.model,
                    "seed {seed}, threshold {threshold}"
                );
                assert_eq!(pruned.inliers, full.inliers);
                assert_eq!(pruned.inlier_count, full.inlier_count);
                assert_eq!(pruned.residual_sum.to_bits(), full.residual_sum.to_bits());
                assert_eq!(pruned.num_iterations, full.num_iterations);
            }
        }
    }
}

/// EXPERIMENT: every scoring/LO combination recovers the model on synthetic
/// scenes with gross outliers.
#[cfg(test)]
mod exp_tests {
    use super::*;
    use crate::pose::lm_pose::{hat, so3_exp};

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64) / (1u64 << 31) as f64
    }

    fn knobs() -> Vec<Knob> {
        let base = Knob {
            profile: false,
            hq: false,
            k_lo: 1.597,
            k_score: 2.0,
            iters: 25,
            cap: 4.0,
            trigger_all: false,
            zc: false,
            hqcap: 0,
            hqtol: 0.0,
            start: None,
            gate: None,
            hqsub: 0.0,
            final_hq: false,
            polish: None,
            pscale: 1.0,
            piters: 100,
            pmode: crate::ransac::engine::lo::PolishMode::Always,
            msac: false,
        };
        vec![
            Knob { trigger_all: true, ..base },
            Knob { profile: true, hq: true, trigger_all: true, ..base },
            Knob { profile: true, hq: true, trigger_all: true, zc: true, ..base },
            Knob { profile: true, hq: true, trigger_all: true, zc: true, hqcap: 64, hqtol: 1e-4, ..base },
            Knob { profile: true, hq: true, trigger_all: true, zc: true, hqcap: 64, iters: 5, final_hq: true, ..base },
            Knob { profile: true, hq: true, trigger_all: true, zc: true, hqsub: 3.0, ..base },
            Knob { polish: Some(crate::ransac::engine::lo::Loss::Cauchy), ..base },
            Knob { msac: true, ..base },
            Knob { msac: true, trigger_all: true, ..base },
            Knob { msac: true, hq: true, trigger_all: true, zc: true, hqcap: 256, ..base },
            Knob { profile: true, ..base },
            Knob { hq: true, ..base },
            Knob { profile: true, hq: true, ..base },
            Knob { profile: true, hq: true, cap: f64::INFINITY, ..base },
        ]
    }

    fn params(threshold: f64) -> RansacParams {
        RansacParams {
            max_iterations: 2000,
            threshold,
            min_inliers: 8,
            random_seed: Some(3),
            refit: true,
            ..Default::default()
        }
    }

    /// 160 inliers with ±0.5 px noise and 140 outliers, f = 500.
    fn scene() -> (Vec<Vec2F64>, Vec<Vec2F64>, Mat3F64, Mat3F64) {
        let k = Mat3F64::from_cols(
            Vec3F64::new(500.0, 0.0, 0.0),
            Vec3F64::new(0.0, 500.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let r = so3_exp(Vec3F64::new(0.03, -0.1, 0.02));
        let t = Vec3F64::new(0.9, 0.1, 0.2).normalize();
        let mut s = 99u64;
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..300 {
            let p = Vec3F64::new(
                lcg(&mut s) * 4.0 - 2.0,
                lcg(&mut s) * 3.0 - 1.5,
                lcg(&mut s) * 4.0 + 4.0,
            );
            let q = r * p + t;
            let (a, b) = (k * p, k * q);
            let n = |s: &mut u64| lcg(s) - 0.5;
            x1.push(Vec2F64::new(a.x / a.z + n(&mut s), a.y / a.z + n(&mut s)));
            x2.push(if i < 160 {
                Vec2F64::new(b.x / b.z + n(&mut s), b.y / b.z + n(&mut s))
            } else {
                Vec2F64::new(lcg(&mut s) * 640.0, lcg(&mut s) * 480.0)
            });
        }
        (x1, x2, k, hat(t) * r)
    }

    fn unit_dist(a: &Mat3F64, b: &Mat3F64) -> f64 {
        let (a, b): ([f64; 9], [f64; 9]) = ((*a).into(), (*b).into());
        let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (mut p, mut m) = (0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            p += (x / na - y / nb).powi(2);
            m += (x / na + y / nb).powi(2);
        }
        p.min(m).sqrt()
    }

    fn check_mask(inliers: &[bool], n_in: usize) {
        let tp = inliers[..n_in].iter().filter(|&&b| b).count();
        let fp = inliers[n_in..].iter().filter(|&&b| b).count();
        assert!(tp * 10 >= n_in * 9, "tp {tp}/{n_in}");
        assert!(fp * 20 <= inliers.len() - n_in, "fp {fp}");
    }

    #[test]
    fn every_variant_recovers_f_e_and_h() {
        let (x1, x2, k, e_true) = scene();
        let k_inv = k.inverse();
        let f_true = k_inv.transpose() * e_true * k_inv;
        for knob in knobs() {
            let p = params(1.0);
            // Fundamental (seven-point).
            let problem = FundamentalProblem::<7> {
                points: PointPairs::new(&x1, &x2),
                thresh_sq: 1.0,
                roots: [Mat3F64::ZERO; 3],
                num_roots: 0,
            };
            let term = AdaptiveCap::new(p.max_iterations, x1.len(), 7, p.confidence);
            let mut rng = engine::run_rng(p.random_seed);
            let res = fundamental_exp(problem, term, &p, &knob, &mut rng).expect("F");
            check_mask(&res.inliers, 160);
            let d = unit_dist(&res.model, &f_true);
            assert!(d < 0.05, "{knob:?} F dist {d}");
            assert_eq!(res.inlier_count, res.inliers.iter().filter(|&&b| b).count());

            // Essential (pixel space).
            let problem = EssentialProblem::new_pixel(&x1, &x2, &k, &k, 1.0).expect("E problem");
            let term = AdaptiveCap::new(p.max_iterations, x1.len(), 5, p.confidence);
            let mut rng = engine::run_rng(p.random_seed);
            let res = essential_exp(problem, term, &p, &knob, &mut rng).expect("E");
            check_mask(&res.inliers, 160);
            let d = unit_dist(&res.model, &e_true);
            assert!(d < 0.02, "{knob:?} E dist {d}");
        }
    }

    #[test]
    fn profile_residuals_match_scaled_sampson() {
        let (x1, x2, k, e_true) = scene();
        let k_inv = k.inverse();
        let f = k_inv.transpose() * e_true * k_inv;
        let problem = FundamentalProblem::<7> {
            points: PointPairs::new(&x1, &x2),
            thresh_sq: 0.25,
            roots: [Mat3F64::ZERO; 3],
            num_roots: 0,
        };
        let (mut a, mut b) = (vec![0.0; x1.len()], vec![0.0; x1.len()]);
        problem.scaled_residuals(&f, &mut a);
        problem.profile_residuals(&f, &mut b);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-9 * (1.0 + x.abs()), "{x} {y}");
        }
    }

    #[test]
    fn every_variant_recovers_h() {
        let h = Mat3F64::from_cols(
            Vec3F64::new(1.1, 0.05, 1e-4),
            Vec3F64::new(-0.08, 0.95, -2e-4),
            Vec3F64::new(12.0, -7.0, 1.0),
        );
        let mut s = 5u64;
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..300 {
            let p = Vec2F64::new(lcg(&mut s) * 600.0, lcg(&mut s) * 450.0);
            let q = h * Vec3F64::new(p.x, p.y, 1.0);
            x1.push(p);
            x2.push(if i < 150 {
                Vec2F64::new(q.x / q.z + lcg(&mut s) - 0.5, q.y / q.z + lcg(&mut s) - 0.5)
            } else {
                Vec2F64::new(lcg(&mut s) * 640.0, lcg(&mut s) * 480.0)
            });
        }
        for knob in knobs() {
            let p = params(2.0);
            let problem = HomographyProblem {
                points: PointPairs::new(&x1, &x2),
                thresh_sq: 4.0,
                candidate: None,
            };
            let term = AdaptiveCap::new(p.max_iterations, x1.len(), 4, p.confidence);
            let mut rng = engine::run_rng(p.random_seed);
            let res = homography_exp(problem, term, &p, &knob, &mut rng).expect("H");
            check_mask(&res.inliers, 150);
            let d = unit_dist(&res.model, &h);
            assert!(d < 1e-2, "{knob:?} H dist {d}");
        }
    }
}
