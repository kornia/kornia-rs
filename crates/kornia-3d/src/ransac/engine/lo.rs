//! What local optimization runs in LO-RANSAC, and what a problem provides
//! for it.
//!
//! [`LoOnNewBest`](super::LoOnNewBest) decides when local optimization runs;
//! the [`LocalOptimizer`] implementations here decide what it does. Every
//! preset runs the same engine and differs only in which of them it uses,
//! chosen on the #1463 mAA-against-time frontier (CVPR 2020 RANSAC tutorial
//! data):
//!
//! | Problem | Local optimization | Final polish ([`FinalPolish`]) |
//! |---|---|---|
//! | Fundamental | [`InnerRansac`]: non-minimal samples of the inliers, each followed by annealed least squares | [`RobustPolish`]: Cauchy LM on the Sampson error within 4× the threshold |
//! | Essential | [`InnerRansac`]: the same, each fit a linear eight-point estimate projected to the essential manifold and refined by Levenberg–Marquardt in `(R, t)` | [`RobustPolish`]: Cauchy LM within the threshold |
//! | Homography | [`AnnealedLsq`]: one pass of DLT refits from 4× the threshold down to it, at most 512 inliers each | [`LeastSquaresPolish`]: one DLT within half the threshold |
//! | PnP | [`RobustLm`]: Levenberg–Marquardt with a Huber loss on the seed's inliers | Huber LM within 1.5× the threshold (in the PnP schedule) |
//!
//! Every derived model is scored at the run's threshold and offered to the
//! incumbent under [`Ties::Strict`]; a candidate that cannot tie its chain is
//! dropped by the scorer's pruning bound, since the chain never scores above
//! the incumbent. A chain started from a seed advances on its own running
//! best, so a seed weaker than the incumbent is still polished. The final
//! polish runs once after sampling and returns its model with that model's
//! own mask, whether or not it scores better (#1463: on the evaluation pairs
//! a polish installed only when it improves the score loses half its gain).

use super::{
    LocalOptimizer, Objective, Problem, Schedule, Score, Scorer, Seed, StageContext, Termination,
    Ties,
};
use crate::ransac::kernels::{CauchyKernel, HuberKernel, RobustKernel, RobustKernelKind};
use rand::Rng;

/// No local optimization runs before this many draws (Lebeda, Matas and
/// Chum, "Fixing the Locally Optimized RANSAC", BMVC 2012, §4.4). A seed
/// found earlier is polished at that draw, or when sampling stops. The
/// fundamental, essential and PnP presets start at [`EARLY_LO_START_DRAWS`].
pub(crate) const LO_START_DRAWS: usize = 50;

/// The first draw at which local optimization may run in a run of at most
/// `max_draws` draws.
#[inline]
pub(crate) fn lo_start(max_draws: usize) -> usize {
    LO_START_DRAWS.min(max_draws)
}

/// The fundamental, essential and PnP presets start local optimization at
/// this draw, half of [`LO_START_DRAWS`]; the fundamental and essential ones
/// also run it on every new raw best
/// ([`LoOnNewBest::on_every_raw_best`](super::LoOnNewBest::on_every_raw_best)).
///
/// At the same threshold and budget, on the St Peter's Square evaluation
/// pairs (#1463; the pairs this setting was chosen on, so these are point
/// estimates) pose mAA from 50 draws on is 0.016–0.028 higher for the
/// essential preset (0.75 px) and 0.009–0.030 higher for the fundamental one
/// (0.5 px), for 0.06–0.08 ms per call. Runs of at most 25 draws are
/// unchanged. The start draw carries most of the gain: 25 with the support
/// gate keeps 0.014–0.026 for essential and 0.005–0.030 for fundamental,
/// [`LO_START_DRAWS`] without the gate none, and a start of 10 costs more
/// than it returns.
///
/// The cost is larger on easy and on exact data. Local optimization now
/// runs first at draw 25, on an earlier seed, and again on each later new
/// best, where it ran once at draw 50 or when sampling stopped; and on
/// noise-free matches, where all-inlier models tie on support, every
/// residual tie-break is a new seed:
/// on the synthetic scenes of `benches/bench_fundamental.rs` (500 matches,
/// 1 px threshold, 200 seeds) a fundamental call takes 30 % and 55 % longer
/// at 50 % and 80 % inliers without noise and 4 %, 9 % and 28 % longer at
/// 20 %, 50 % and 80 % inliers with 0.5 px noise, an essential call 1–13 %
/// longer, with the same inlier counts.
///
/// PnP only moves its start draw (its score is the inlier count, so the
/// gate never binds): on EPOS and PoseBench accuracy moves by at most 0.006
/// either way, except AP3P on T-LESS at 50 draws (+0.012), for at most
/// 0.03 ms on EPOS and 6 % on PoseBench. The homography preset keeps
/// [`lo_start`] and the gate: with
/// this trigger HPatchesSeq has the same mAA for 6–14 % more time from 100
/// draws, and HEB gains at most 0.006 for 3–33 % more.
pub(crate) const EARLY_LO_START_DRAWS: usize = 25;

/// The first draw at which the fundamental, essential and PnP presets may
/// run local optimization in a run of at most `max_draws` draws.
#[inline]
pub(crate) fn early_lo_start(max_draws: usize) -> usize {
    lo_start(max_draws).min(EARLY_LO_START_DRAWS)
}

/// What every local optimizer needs from a problem.
pub(crate) trait LocalFit: Problem {
    /// Fewest observations a local fit takes.
    fn min_fit(&self) -> usize;

    /// Write every observation's squared residual divided by the squared
    /// inlier threshold into `out`, so an observation is an inlier at the
    /// run's threshold iff its value is at most one. Non-finite residuals
    /// are written as `f64::INFINITY`.
    fn scaled_residuals(&self, model: &Self::Model, out: &mut [f64]);

    /// Append the indices within the scaled squared bound, in observation order.
    /// Returns false without writing when the caller should use the scalar pass.
    fn try_collect_near(&self, _model: &Self::Model, _bound: f64, _out: &mut Vec<usize>) -> bool {
        false
    }
}

/// Divides squared residuals by the squared inlier threshold for
/// [`LocalFit::scaled_residuals`].
///
/// It multiplies by the reciprocal while that is finite. For a squared
/// threshold of zero, or one so small that its reciprocal overflows, it
/// divides instead, so an exact match (residual 0) scales to 0 and stays an
/// inlier, as the raw scorer's inclusive `residual <= threshold²` counts it;
/// `0 · ∞` would make it NaN.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidualScale {
    thresh_sq: f64,
    inv: f64,
}

impl ResidualScale {
    /// The scale of a run whose squared inlier threshold is `thresh_sq`.
    #[inline]
    pub(crate) fn new(thresh_sq: f64) -> Self {
        Self {
            thresh_sq,
            inv: 1.0 / thresh_sq,
        }
    }

    /// `residual_sq / thresh_sq`, with a non-finite result as infinity.
    #[inline]
    pub(crate) fn apply(self, residual_sq: f64) -> f64 {
        let d = if self.inv.is_finite() {
            residual_sq * self.inv
        } else if residual_sq == 0.0 {
            0.0
        } else {
            residual_sq / self.thresh_sq
        };
        if d.is_finite() {
            d
        } else {
            f64::INFINITY
        }
    }
}

/// A non-minimal least-squares fit, for [`AnnealedLsq`] and [`InnerRansac`].
pub(crate) trait LeastSquaresFit: LocalFit {
    /// Fit models to the observations `idx` and push them into `out`
    /// (cleared by the caller). A degenerate set pushes nothing.
    fn fit(&self, idx: &[usize], out: &mut Vec<Self::Model>);
}

/// A robust non-linear refinement, for [`RobustLm`].
pub(crate) trait RobustRefine: LocalFit {
    /// Refine `seed` over the observations `idx`: residuals in threshold
    /// units, `loss` of squared width `width_sq`, at most `iterations`
    /// iterations. `None` when the refinement fails.
    fn refine(
        &self,
        seed: &Self::Model,
        idx: &[usize],
        loss: Loss,
        width_sq: f64,
        iterations: usize,
    ) -> Option<Self::Model>;
}

/// M-estimator of a [`RobustLm`] step: a selector over the kernels of
/// [`crate::ransac::kernels`], whose `rho` and `weight` it forwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Loss {
    /// [`HuberKernel`]: quadratic up to `c`, linear beyond.
    Huber,
    /// [`CauchyKernel`]: `ρ(r²) = c² ln(1 + r²/c²)`.
    Cauchy,
}

impl Loss {
    /// Robust cost `ρ` of a residual with `r2 = r²` at squared width `c2`.
    #[inline]
    pub(crate) fn rho(self, r2: f64, c2: f64) -> f64 {
        match self {
            Loss::Huber => HuberKernel.rho(r2, c2),
            Loss::Cauchy => CauchyKernel.rho(r2, c2),
        }
    }

    /// Weight `dρ/d(r²)` of a residual with `r2 = r²` at squared width `c2`.
    #[inline]
    pub(crate) fn weight(self, r2: f64, c2: f64) -> f64 {
        match self {
            Loss::Huber => HuberKernel.weight(r2, c2),
            Loss::Cauchy => CauchyKernel.weight(r2, c2),
        }
    }

    /// The [`RobustKernelKind`] of this loss, for refiners configured by one.
    #[inline]
    pub(crate) fn kernel_kind(self) -> RobustKernelKind {
        match self {
            Loss::Huber => RobustKernelKind::Huber,
            Loss::Cauchy => RobustKernelKind::Cauchy,
        }
    }
}

/// Buffers shared by the local optimizers.
struct Scratch {
    residuals: Vec<f64>,
    idx: Vec<usize>,
    pool: Vec<usize>,
}

impl Scratch {
    const fn new() -> Self {
        Self {
            residuals: Vec::new(),
            idx: Vec::new(),
            pool: Vec::new(),
        }
    }

    /// Indices whose scaled residual under `model` is at most `mult²`, into
    /// `self.idx`; returns how many.
    fn inliers_at<P: LocalFit>(&mut self, problem: &P, model: &P::Model, mult: f64) -> usize {
        near(problem, model, mult, &mut self.residuals, &mut self.idx);
        self.idx.len()
    }
}

/// Keep up to `cap` indices at an even stride in input order. Zero keeps all.
/// Each source index is at least its destination, so this works in place.
fn thin(idx: &mut Vec<usize>, cap: usize) {
    let len = idx.len();
    if cap == 0 || len <= cap {
        return;
    }
    for k in 0..cap {
        idx[k] = idx[k * len / cap];
    }
    idx.truncate(cap);
}

/// The running best of one optimization chain.
struct Chain<M, O> {
    model: M,
    score: Score<O>,
}

/// Score `model`, offer it to the incumbent and advance `chain` on a strict
/// improvement. Returns whether the chain advanced.
fn offer<P, Sc, T, R>(
    stage: &mut StageContext<'_, P, Sc, T, R>,
    chain: &mut Chain<P::Model, Sc::Objective>,
    model: &P::Model,
) -> bool
where
    P: Problem,
    Sc: Scorer<P>,
    T: Termination,
{
    // The chain never scores above the incumbent, so a candidate that cannot
    // tie the chain cannot replace either; the scorer's bound drops it early.
    let Some(score) = stage
        .scorer
        .score_raw(stage.problem, model, Some(&chain.score), stage.ws)
    else {
        return false;
    };
    let beats_chain = score.objective.beats(&chain.score.objective, Ties::Strict);
    stage.offer_derived(model, score, Ties::Strict);
    if beats_chain {
        chain.model = model.clone();
        chain.score = score;
    }
    beats_chain
}

/// Iterated least squares with the threshold annealed from `start` times
/// the run's threshold down to it: OpenCV USAC's LO+ inner step (Lebeda,
/// Matas and Chum 2012). Each fit takes the chain's current inliers at that
/// step's threshold, at most `cap` of them (an even stride).
pub(crate) struct AnnealedLsq<M> {
    /// Fits, the last at the run's threshold.
    pub steps: usize,
    /// Threshold multiplier of the first fit.
    pub start: f64,
    /// At most this many inliers per fit; zero for all.
    pub cap: usize,
    scratch: Scratch,
    models: Vec<M>,
}

impl<M: Clone> AnnealedLsq<M> {
    /// Homography local optimization: four DLT refits from 4× the threshold,
    /// at most 512 inliers each.
    pub(crate) const HOMOGRAPHY: Self = Self::new(4, 4.0, 512);

    /// `steps` fits from `start` × the threshold down to it, at most `cap`
    /// inliers per fit.
    pub(crate) const fn new(steps: usize, start: f64, cap: usize) -> Self {
        Self {
            steps,
            start,
            cap,
            scratch: Scratch::new(),
            models: Vec::new(),
        }
    }

    /// The annealed fits from the chain's model.
    fn run<P, Sc, T, R>(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        chain: &mut Chain<M, Sc::Objective>,
    ) where
        P: LeastSquaresFit<Model = M>,
        Sc: Scorer<P>,
        T: Termination,
    {
        for step in 0..self.steps {
            let mult = if self.steps <= 1 {
                1.0
            } else {
                self.start - (self.start - 1.0) * step as f64 / (self.steps - 1) as f64
            };
            if self.scratch.inliers_at(stage.problem, &chain.model, mult) < stage.problem.min_fit()
            {
                break;
            }
            thin(&mut self.scratch.idx, self.cap);
            self.models.clear();
            stage.problem.fit(&self.scratch.idx, &mut self.models);
            for candidate in &self.models {
                offer(stage, chain, candidate);
            }
        }
    }
}

impl<P, Sc, T, R> LocalOptimizer<P, Sc, T, R> for AnnealedLsq<P::Model>
where
    P: LeastSquaresFit,
    Sc: Scorer<P>,
    T: Termination,
{
    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        seed: &Seed<P::Model, Sc::Objective>,
    ) {
        if seed.score.support < stage.problem.min_fit() {
            return;
        }
        let mut chain = Chain {
            model: seed.model.clone(),
            score: seed.score,
        };
        self.run(stage, &mut chain);
    }
}

/// LO' with an inner RANSAC (Chum, Matas and Kittler 2003; Lebeda, Matas and
/// Chum 2012): `reps` times, least squares on a random sample of
/// `sample_mult` × [`LocalFit::min_fit`] of the chain's inliers (at most half
/// of them), followed by [`AnnealedLsq`] from that fit; the chain takes the
/// best result.
pub(crate) struct InnerRansac<M> {
    /// Inner samples.
    pub reps: usize,
    /// Inner-sample size as a multiple of [`LocalFit::min_fit`].
    pub sample_mult: usize,
    anneal: AnnealedLsq<M>,
}

impl<M: Clone> InnerRansac<M> {
    /// Fundamental-matrix local optimization: five inner samples of
    /// 3 × 8 inliers, each followed by four least-squares fits annealed from
    /// 2× the threshold, on at most 128 inliers each (an even stride through
    /// them). The cap bounds the cost on scenes with many inliers; on the
    /// St Peter's Square tuning pairs it is 5–17 % faster per call at equal
    /// or better pose mAA.
    pub(crate) const FUNDAMENTAL: Self = Self {
        reps: 5,
        sample_mult: 3,
        anneal: AnnealedLsq::new(4, 2.0, 128),
    };

    /// Essential-matrix local optimization: three inner samples of 3 × 8
    /// inliers, each followed by two fits annealed from 2× the threshold, on
    /// at most 128 inliers each. Each fit is the problem's linear-plus-LM
    /// estimate. On the St Peter's Square pairs (#1463) three samples and two
    /// annealing fits lie on the accuracy–time frontier, above five and four.
    pub(crate) const ESSENTIAL: Self = Self {
        reps: 3,
        sample_mult: 3,
        anneal: AnnealedLsq::new(2, 2.0, 128),
    };
}

impl<P, Sc, T, R> LocalOptimizer<P, Sc, T, R> for InnerRansac<P::Model>
where
    P: LeastSquaresFit,
    Sc: Scorer<P>,
    T: Termination,
    R: Rng,
{
    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        seed: &Seed<P::Model, Sc::Objective>,
    ) {
        let min_fit = stage.problem.min_fit();
        if seed.score.support < min_fit {
            return;
        }
        let mut chain = Chain {
            model: seed.model.clone(),
            score: seed.score,
        };
        let mut count = self
            .anneal
            .scratch
            .inliers_at(stage.problem, &chain.model, 1.0);
        if (self.sample_mult * min_fit).min(count / 2) < min_fit {
            // Too few inliers for a non-minimal sample: anneal directly.
            self.anneal.run(stage, &mut chain);
            return;
        }
        // The chain's inliers, kept in `pool` until the chain advances
        // (`AnnealedLsq::run` uses only `idx` and `residuals`).
        std::mem::swap(&mut self.anneal.scratch.pool, &mut self.anneal.scratch.idx);
        for _ in 0..self.reps {
            let scratch = &mut self.anneal.scratch;
            let size = (self.sample_mult * min_fit).min(count / 2);
            if size < min_fit {
                break;
            }
            scratch.idx.resize(size, 0);
            crate::ransac::sample_distinct_indices(&mut *stage.rng, count, &mut scratch.idx);
            for slot in scratch.idx.iter_mut() {
                *slot = scratch.pool[*slot];
            }
            self.anneal.models.clear();
            stage.problem.fit(&scratch.idx, &mut self.anneal.models);
            let Some(first) = self.anneal.models.first().cloned() else {
                continue;
            };
            let score = stage.score_derived(&first);
            stage.offer_derived(&first, score, Ties::Strict);
            let mut inner = Chain {
                model: first,
                score,
            };
            self.anneal.run(stage, &mut inner);
            if inner
                .score
                .objective
                .beats(&chain.score.objective, Ties::Strict)
            {
                chain = inner;
                let scratch = &mut self.anneal.scratch;
                count = scratch.inliers_at(stage.problem, &chain.model, 1.0);
                std::mem::swap(&mut scratch.pool, &mut scratch.idx);
            }
        }
    }
}

/// Robust non-linear least squares from the seed ([`RobustRefine`]): one
/// refinement over all observations, or over those within `subset` times
/// the threshold of the seed, at most `cap` of them (an even stride).
pub(crate) struct RobustLm {
    /// The M-estimator.
    pub loss: Loss,
    /// Its width in thresholds.
    pub width: f64,
    /// Iteration cap.
    pub iterations: usize,
    /// Refine on the observations within this many thresholds of the seed;
    /// `None` for all.
    pub subset: Option<f64>,
    /// At most this many observations; zero for all.
    pub cap: usize,
    scratch: Scratch,
}

impl RobustLm {
    /// PnP local optimization: Huber loss at the threshold over at most 128
    /// observations within 1.5 thresholds of the seed, ten iterations.
    pub(crate) const PNP: Self = Self {
        loss: Loss::Huber,
        width: 1.0,
        iterations: 10,
        subset: Some(1.5),
        cap: 128,
        scratch: Scratch::new(),
    };
}

impl<P, Sc, T, R> LocalOptimizer<P, Sc, T, R> for RobustLm
where
    P: RobustRefine,
    Sc: Scorer<P>,
    T: Termination,
{
    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        seed: &Seed<P::Model, Sc::Objective>,
    ) {
        let problem = stage.problem;
        if seed.score.support < problem.min_fit() {
            return;
        }
        let mut chain = Chain {
            model: seed.model.clone(),
            score: seed.score,
        };
        let width_sq = self.width * self.width;
        match self.subset {
            Some(mult) => {
                self.scratch.inliers_at(problem, &seed.model, mult);
            }
            None => {
                self.scratch.idx.clear();
                self.scratch.idx.extend(0..problem.num_observations());
            }
        }
        if self.scratch.idx.len() < problem.min_fit() {
            return;
        }
        thin(&mut self.scratch.idx, self.cap);
        if let Some(refined) = problem.refine(
            &seed.model,
            &self.scratch.idx,
            self.loss,
            width_sq,
            self.iterations,
        ) {
            offer(stage, &mut chain, &refined);
        }
    }
}

/// One refit of a run's winner on the observations near it, for
/// [`FinalPolish`].
pub(crate) trait PolishStep<P: Problem> {
    /// The refit of `model`, or `None` when it cannot run (too few
    /// observations near the model, or a failed fit).
    fn polish(&mut self, problem: &P, model: &P::Model) -> Option<P::Model>;
}

/// Indices whose scaled residual under `model` is at most `mult²`, in `out`.
fn near<P: LocalFit>(
    problem: &P,
    model: &P::Model,
    mult: f64,
    res: &mut Vec<f64>,
    out: &mut Vec<usize>,
) {
    let bound = mult * mult;
    out.clear();
    if !problem.try_collect_near(model, bound, out) {
        res.resize(problem.num_observations(), 0.0);
        problem.scaled_residuals(model, res);
        out.extend((0..res.len()).filter(|&i| res[i] <= bound));
    }
}

/// Robust Levenberg–Marquardt ([`RobustRefine`]) on the observations within
/// `set` thresholds of the winner, with `loss` of width `width` thresholds,
/// at most `iterations` iterations.
pub(crate) struct RobustPolish {
    /// The M-estimator.
    pub loss: Loss,
    /// Loss width in thresholds.
    pub width: f64,
    /// Refit set radius in thresholds.
    pub set: f64,
    /// Iteration cap.
    pub iterations: usize,
    cap: usize,
    res: Vec<f64>,
    idx: Vec<usize>,
}

impl RobustPolish {
    /// Fundamental final polish: Cauchy loss of width one threshold on the
    /// observations within 4× the threshold, five iterations. On the
    /// St Peter's Square evaluation pairs (#1463) it raises pose mAA by
    /// 0.02–0.03 at every budget for about 0.05 ms per call; a set of 3–4×
    /// with a robust loss beats the inliers alone, and 5 iterations reach
    /// what 20 do.
    pub(crate) const FUNDAMENTAL: Self = Self::new(Loss::Cauchy, 1.0, 4.0, 5);

    /// Essential final polish: Cauchy loss of width one threshold on the
    /// inliers, two iterations, after [`InnerRansac::ESSENTIAL`] (#1463).
    pub(crate) const ESSENTIAL: Self = Self::new(Loss::Cauchy, 1.0, 1.0, 2);

    /// A polish with the given loss, width and set (in thresholds) and
    /// iteration cap.
    pub(crate) const fn new(loss: Loss, width: f64, set: f64, iterations: usize) -> Self {
        Self {
            loss,
            width,
            set,
            iterations,
            cap: 0,
            res: Vec::new(),
            idx: Vec::new(),
        }
    }

    /// Limit the final LM fit to evenly spaced observations. Zero keeps all.
    pub(crate) fn with_cap(mut self, cap: usize) -> Self {
        self.cap = cap;
        self
    }

    /// How many observations the last [`PolishStep::polish`] selected.
    pub(crate) fn selected(&self) -> usize {
        self.idx.len()
    }
}

impl<P: RobustRefine> PolishStep<P> for RobustPolish {
    fn polish(&mut self, problem: &P, model: &P::Model) -> Option<P::Model> {
        near(problem, model, self.set, &mut self.res, &mut self.idx);
        thin(&mut self.idx, self.cap);
        if self.idx.len() < problem.min_fit() {
            return None;
        }
        problem.refine(
            model,
            &self.idx,
            self.loss,
            self.width * self.width,
            self.iterations,
        )
    }
}

/// Least-squares polish, optionally starting with a wider fit and reselecting.
pub(crate) struct LeastSquaresPolish<M> {
    first: Option<f64>,
    cap: usize,
    /// Refit set radius in thresholds.
    pub set: f64,
    res: Vec<f64>,
    idx: Vec<usize>,
    models: Vec<M>,
}

impl<M> LeastSquaresPolish<M> {
    /// Homography final polish: one DLT on the observations within half the
    /// threshold. With the 16 px default threshold this selects with a loose
    /// threshold and fits on the tight core; on HPatchesSeq and HEB (#1463) it
    /// raises mAA at equal time where a 16 px threshold alone collapses.
    pub(crate) const HOMOGRAPHY: Self = Self::new(0.5);

    /// A single fit on the observations within `set` thresholds.
    pub(crate) const fn new(set: f64) -> Self {
        Self {
            set,
            first: None,
            cap: 0,
            res: Vec::new(),
            idx: Vec::new(),
            models: Vec::new(),
        }
    }

    /// Fit at the first radius, then reselect at `set` around that model.
    /// Both radii multiply the scoring threshold. Cap each fit separately.
    pub(crate) fn two_pass(first: f64, set: f64, cap: usize) -> Self {
        Self {
            first: Some(first),
            cap,
            ..Self::new(set)
        }
    }

    fn fit<P: LeastSquaresFit<Model = M>>(
        &mut self,
        problem: &P,
        model: &M,
        radius: f64,
    ) -> Option<M> {
        near(problem, model, radius, &mut self.res, &mut self.idx);
        thin(&mut self.idx, self.cap);
        if self.idx.len() < problem.min_fit() {
            return None;
        }
        self.models.clear();
        problem.fit(&self.idx, &mut self.models);
        self.models.pop()
    }
}

impl<P: LeastSquaresFit> PolishStep<P> for LeastSquaresPolish<P::Model> {
    fn polish(&mut self, problem: &P, model: &P::Model) -> Option<P::Model> {
        if let Some(radius) = self.first {
            let first = self.fit(problem, model, radius)?;
            self.fit(problem, &first, self.set).or(Some(first))
        } else {
            self.fit(problem, model, self.set)
        }
    }
}

/// A schedule that runs `inner`, then replaces the winner by `step`'s refit
/// of it, with the refit's own score and mask, if the refit keeps at least
/// `min_support` inliers.
pub(crate) struct FinalPolish<S, Q> {
    inner: S,
    step: Q,
    min_support: usize,
}

impl<S, Q> FinalPolish<S, Q> {
    /// Polish `inner`'s winner with `step`; a refit with fewer than
    /// `min_support` inliers is discarded.
    pub(crate) fn new(inner: S, step: Q, min_support: usize) -> Self {
        Self {
            inner,
            step,
            min_support,
        }
    }
}

impl<P, Sc, T, R, S, Q> Schedule<P, Sc, T, R> for FinalPolish<S, Q>
where
    P: LocalFit,
    Sc: Scorer<P>,
    T: Termination,
    S: Schedule<P, Sc, T, R>,
    Q: PolishStep<P>,
{
    const TRACKS_RAW_BEST: bool = <S as Schedule<P, Sc, T, R>>::TRACKS_RAW_BEST;

    #[inline]
    fn on_raw_best(&mut self, model: &P::Model, score: &Score<Sc::Objective>, mask: &[bool]) {
        self.inner.on_raw_best(model, score, mask);
    }

    #[inline]
    fn on_raw_accept(&mut self) {
        self.inner.on_raw_accept();
    }

    #[inline]
    fn after_draw(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.inner.after_draw(stage);
    }

    fn after_sampling(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.inner.after_sampling(stage);
    }

    fn final_fit(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.inner.final_fit(stage);
        let Some(model) = stage.best.model.clone() else {
            return;
        };
        if stage.best.score.support < self.min_support {
            return;
        }
        let Some(polished) = self.step.polish(stage.problem, &model) else {
            return;
        };
        stage.install_refit(&polished, self.min_support);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::engine::{CountThenResidual, Incumbent, NoSchedule, Workspace};
    use rand::{rngs::StdRng, SeedableRng};
    use std::cell::RefCell;

    #[test]
    fn residual_scale_keeps_exact_matches_at_tiny_thresholds() {
        // A normal threshold multiplies by the reciprocal.
        let s = ResidualScale::new(0.25);
        assert_eq!(s.apply(0.5), 2.0);
        assert_eq!(s.apply(f64::NAN), f64::INFINITY);
        // Threshold 0: only an exact match is an inlier.
        let s = ResidualScale::new(0.0);
        assert_eq!(s.apply(0.0), 0.0);
        assert_eq!(s.apply(1e-300), f64::INFINITY);
        // A threshold of 1e-155 squares to a subnormal whose reciprocal
        // overflows; exact matches and residuals below it still scale.
        let t = 1e-155_f64 * 1e-155;
        assert!(t > 0.0 && !(1.0 / t).is_finite());
        let s = ResidualScale::new(t);
        assert_eq!(s.apply(0.0), 0.0);
        assert!((s.apply(t / 2.0) - 0.5).abs() < 1e-3);
        assert_eq!(s.apply(1.0), f64::INFINITY);
    }

    /// Observations are values; a model is a location with inliers within
    /// one unit (the threshold) of it.
    struct Line {
        values: Vec<f64>,
        /// Every model scored, and every refinement's `(idx, width_sq)`.
        scored: RefCell<Vec<f64>>,
        refined: RefCell<Vec<(Vec<usize>, f64)>>,
    }

    impl Line {
        fn new(values: Vec<f64>) -> Self {
            Self {
                values,
                scored: RefCell::new(Vec::new()),
                refined: RefCell::new(Vec::new()),
            }
        }
    }

    impl Problem for Line {
        type Model = f64;
        fn num_observations(&self) -> usize {
            self.values.len()
        }
        fn sample_size(&self) -> usize {
            1
        }
        fn fit_minimal(&mut self, _sample: &[usize]) {}
        fn candidates(&self) -> &[f64] {
            &[]
        }
    }

    impl LocalFit for Line {
        fn min_fit(&self) -> usize {
            2
        }
        fn scaled_residuals(&self, model: &f64, out: &mut [f64]) {
            for (o, &x) in out.iter_mut().zip(&self.values) {
                *o = (x - model) * (x - model);
            }
        }
    }

    impl LeastSquaresFit for Line {
        fn fit(&self, idx: &[usize], out: &mut Vec<f64>) {
            if idx.len() >= 2 {
                out.push(idx.iter().map(|&i| self.values[i]).sum::<f64>() / idx.len() as f64);
            }
        }
    }

    impl RobustRefine for Line {
        fn refine(
            &self,
            seed: &f64,
            idx: &[usize],
            _: Loss,
            width_sq: f64,
            _: usize,
        ) -> Option<f64> {
            self.refined.borrow_mut().push((idx.to_vec(), width_sq));
            let mut out = Vec::new();
            self.fit(idx, &mut out);
            out.first().copied().or(Some(*seed))
        }
    }

    /// Inclusive `|x - m| <= 1` count, then residual sum; logs what it scores.
    struct Count;

    impl Scorer<Line> for Count {
        type Objective = CountThenResidual;
        fn score_full(
            &mut self,
            p: &Line,
            model: &f64,
            ws: &mut Workspace,
        ) -> Score<CountThenResidual> {
            p.scored.borrow_mut().push(*model);
            let (mut count, mut residual) = (0, 0.0);
            for (keep, &x) in ws.mask.iter_mut().zip(&p.values) {
                let r = (x - model) * (x - model);
                *keep = r <= 1.0;
                if *keep {
                    count += 1;
                    residual += r;
                }
            }
            Score {
                objective: CountThenResidual { count, residual },
                support: count,
            }
        }
    }

    struct Forever;

    impl Termination for Forever {
        fn done(&self, _: usize) -> bool {
            false
        }
        fn on_new_best(&mut self, _: usize, _: usize) {}
    }

    /// Run `lo` on `seed` with `incumbent` installed; returns the incumbent
    /// afterwards.
    fn polish<L>(
        lo: &mut L,
        line: &Line,
        incumbent: f64,
        seed: f64,
    ) -> Incumbent<f64, CountThenResidual>
    where
        L: LocalOptimizer<Line, Count, Forever, StdRng>,
    {
        let n = line.values.len();
        let mut scorer = Count;
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let s = scorer.score_full(line, &incumbent, &mut ws);
        assert!(best.consider(&incumbent, s, &mut ws.mask, Ties::Strict));
        let s = scorer.score_full(line, &seed, &mut ws);
        let seed = Seed {
            model: seed,
            score: s,
            mask: ws.mask.clone(),
        };
        line.scored.borrow_mut().clear();
        let mut rng = StdRng::seed_from_u64(0);
        let mut stage = StageContext {
            problem: line,
            scorer: &mut scorer,
            termination: &mut Forever,
            best: &mut best,
            ws: &mut ws,
            rng: &mut rng,
            draws: 1,
            improved: false,
        };
        lo.optimize(&mut stage, &seed);
        best
    }

    /// Cluster A around 0 (ten values within ±0.9), cluster B around 20.
    fn two_clusters() -> Vec<f64> {
        let mut v: Vec<f64> = (0..10).map(|i| -0.9 + 0.2 * i as f64).collect();
        v.extend((0..15).map(|i| 19.3 + 0.1 * i as f64));
        v
    }

    #[test]
    fn annealed_lsq_polishes_a_seed_weaker_than_the_incumbent() {
        let line = Line::new(two_clusters());
        // The incumbent explains cluster B; the seed only part of cluster A.
        let best = polish(&mut AnnealedLsq::new(4, 4.0, 0), &line, 20.0, 0.8);
        assert_eq!(best.model, Some(20.0), "the stronger incumbent stays");
        // The chain started from the seed: its first fit is cluster A's mean.
        let scored = line.scored.borrow();
        assert!(scored.iter().any(|m| m.abs() < 1e-9), "scored: {scored:?}");
        assert!(scored.iter().all(|m| *m < 5.0), "scored: {scored:?}");
    }

    #[test]
    fn annealed_lsq_returns_a_strictly_better_model_with_its_own_mask() {
        let line = Line::new(two_clusters());
        let best = polish(&mut AnnealedLsq::new(4, 4.0, 0), &line, 0.8, 0.8);
        let model = best.model.expect("model");
        assert!(model.abs() < 1e-9, "{model}");
        assert_eq!(best.score.support, 10);
        let mut ws = Workspace::new(vec![false; line.values.len()]);
        let s = Count.score_full(&line, &model, &mut ws);
        assert_eq!(
            (s.support, best.inliers.clone()),
            (best.score.support, ws.mask)
        );
    }

    #[test]
    fn inner_ransac_reaches_the_cluster_and_never_returns_worse() {
        let line = Line::new(two_clusters());
        let mut lo = InnerRansac {
            reps: 3,
            sample_mult: 2,
            anneal: AnnealedLsq::new(4, 2.0, 0),
        };
        let best = polish(&mut lo, &line, 0.8, 0.8);
        assert_eq!(best.score.support, 10);
        assert!(best.model.expect("model").abs() < 0.5);
    }

    #[test]
    fn robust_lm_limits_its_observations() {
        let line = Line::new(two_clusters());
        let mut lo = RobustLm {
            loss: Loss::Huber,
            width: 1.0,
            iterations: 10,
            subset: Some(1.5),
            cap: 4,
            scratch: Scratch::new(),
        };
        polish(&mut lo, &line, 0.8, 0.8);
        let refined = line.refined.borrow();
        assert_eq!(refined[0].1, 1.0);
        assert_eq!(refined[0].0.len(), 4, "capped");
        assert!(refined[0]
            .0
            .iter()
            .all(|&i| (line.values[i] - 0.8).abs() <= 1.5));
    }

    #[test]
    fn loss_forwards_to_its_kernel() {
        for &r2 in &[0.0, 0.3, 1.0, 2.5, 40.0, f64::INFINITY] {
            assert_eq!(Loss::Cauchy.rho(r2, 2.0), CauchyKernel.rho(r2, 2.0));
            assert_eq!(Loss::Cauchy.weight(r2, 2.0), CauchyKernel.weight(r2, 2.0));
            assert_eq!(Loss::Huber.rho(r2, 2.0), HuberKernel.rho(r2, 2.0));
            assert_eq!(Loss::Huber.weight(r2, 2.0), HuberKernel.weight(r2, 2.0));
        }
        assert_eq!(Loss::Huber.kernel_kind(), RobustKernelKind::Huber);
        assert_eq!(Loss::Cauchy.kernel_kind(), RobustKernelKind::Cauchy);
    }

    /// Run `fp`'s final fit with `incumbent` installed; returns the incumbent
    /// afterwards.
    fn final_fit_with<Q: PolishStep<Line>>(
        fp: &mut FinalPolish<NoSchedule, Q>,
        line: &Line,
        incumbent: f64,
    ) -> Incumbent<f64, CountThenResidual> {
        let n = line.values.len();
        let mut scorer = Count;
        let mut ws = Workspace::new(vec![false; n]);
        let mut best = Incumbent::new(vec![false; n]);
        let s = scorer.score_full(line, &incumbent, &mut ws);
        assert!(best.consider(&incumbent, s, &mut ws.mask, Ties::Strict));
        let mut rng = StdRng::seed_from_u64(0);
        let mut stage = StageContext {
            problem: line,
            scorer: &mut scorer,
            termination: &mut Forever,
            best: &mut best,
            ws: &mut ws,
            rng: &mut rng,
            draws: 1,
            improved: false,
        };
        Schedule::<Line, Count, Forever, StdRng>::final_fit(fp, &mut stage);
        best
    }

    /// Five values within one unit of 0 and one at 3: the winner 0 has
    /// support 5; the mean of all six, 0.35, keeps only the four zeros.
    fn weaker_mean() -> Vec<f64> {
        vec![0.0, 0.0, 0.0, 0.0, -0.9, 3.0]
    }

    #[test]
    fn final_polish_installs_a_weaker_refit_with_its_own_mask() {
        let line = Line::new(weaker_mean());
        let mut fp = FinalPolish::new(NoSchedule, LeastSquaresPolish::new(4.0), 2);
        let best = final_fit_with(&mut fp, &line, 0.0);
        let model = best.model.expect("model");
        assert!((model - 0.35).abs() < 1e-12, "{model}");
        assert_eq!(best.score.support, 4);
        assert_eq!(best.inliers, [true, true, true, true, false, false]);
    }

    #[test]
    fn final_polish_keeps_the_winner_when_the_refit_loses_min_support() {
        let line = Line::new(weaker_mean());
        let mut fp = FinalPolish::new(NoSchedule, LeastSquaresPolish::new(4.0), 5);
        let best = final_fit_with(&mut fp, &line, 0.0);
        assert_eq!(best.model, Some(0.0));
        assert_eq!(best.score.support, 5);
        assert_eq!(best.inliers, [true, true, true, true, true, false]);
    }

    #[test]
    fn final_polish_skips_a_winner_below_min_support() {
        let line = Line::new(weaker_mean());
        let mut fp = FinalPolish::new(NoSchedule, RobustPolish::new(Loss::Huber, 1.0, 4.0, 5), 6);
        let best = final_fit_with(&mut fp, &line, 0.0);
        assert_eq!(best.model, Some(0.0));
        assert!(line.refined.borrow().is_empty(), "the polish must not run");
    }

    #[test]
    fn robust_polish_refines_on_its_set_with_its_width() {
        let line = Line::new(weaker_mean());
        let mut fp = FinalPolish::new(NoSchedule, RobustPolish::new(Loss::Cauchy, 2.0, 1.0, 5), 2);
        final_fit_with(&mut fp, &line, 0.0);
        let refined = line.refined.borrow();
        assert_eq!(refined.len(), 1);
        assert_eq!(refined[0], (vec![0, 1, 2, 3, 4], 4.0), "set 1×, width² 4");
    }

    #[test]
    fn two_pass_rejects_a_final_fit_below_minimum_support() {
        // The broad mean is 0.66. Reselecting at one threshold keeps the
        // two 0.95s, so the second fit loses both negative inliers.
        let line = Line::new(vec![-0.95, -0.95, 0.95, 0.95, 1.99, 1.99]);
        let mut polish = LeastSquaresPolish::two_pass(2.0, 1.0, 128);
        assert_eq!(polish.polish(&line, &0.), Some(0.95));
        let mut fp = FinalPolish::new(NoSchedule, polish, 4);
        let best = final_fit_with(&mut fp, &line, 0.0);
        assert_eq!(best.model, Some(0.0));
        assert_eq!(best.score.support, 4);
        assert_eq!(best.inliers, [true, true, true, true, false, false]);
    }

    #[test]
    fn two_pass_keeps_first_fit_when_reselection_is_too_small() {
        // The broad fit succeeds. No observation is close to its mean.
        let line = Line::new(vec![0., 2.]);
        let mut polish = LeastSquaresPolish::two_pass(3., 0.1, 128);
        assert_eq!(polish.polish(&line, &0.), Some(1.));
    }

    #[test]
    fn thin_keeps_an_even_stride() {
        let mut idx = (0..10).collect();
        thin(&mut idx, 4);
        assert_eq!(idx, [0, 2, 5, 7]);
        thin(&mut idx, 0);
        assert_eq!(idx.len(), 4);
    }
}
