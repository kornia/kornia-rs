//! What local optimization runs in LO-RANSAC, and what a problem provides
//! for it.
//!
//! [`LoOnNewBest`](super::LoOnNewBest) decides when local optimization runs;
//! the [`LocalOptimizer`] implementations here decide what it does. Every
//! preset runs the same engine and differs only in which of them it uses,
//! chosen on the #1463 mAA-against-time frontier (CVPR 2020 RANSAC tutorial
//! data):
//!
//! | Problem | Local optimization |
//! |---|---|
//! | Fundamental | [`InnerRansac`]: non-minimal samples of the inliers, each followed by annealed least squares |
//! | Essential | [`RobustLm`]: Levenberg–Marquardt in `(R, t)`, Geman-McClure loss, width from the seed's inlier noise |
//! | Homography | [`AnnealedLsq`]: one pass of DLT refits from 4× the threshold down to it, at most 512 inliers each |
//! | PnP | [`RobustLm`]: Levenberg–Marquardt with a Huber loss on the seed's inliers |
//!
//! Every derived model is scored exhaustively at the run's threshold and
//! offered to the incumbent under [`Ties::Strict`]. A chain started from a
//! seed advances on its own running best, so a seed weaker than the
//! incumbent is still polished.

use super::{
    LocalOptimizer, Objective, Problem, Score, Scorer, Seed, StageContext, Termination, Ties,
};
use crate::ransac::kernels::{
    CauchyKernel, GemanMcClureKernel, HuberKernel, RobustKernel, RobustKernelKind,
};
use rand::Rng;

/// No local optimization runs before this many draws (Lebeda, Matas and
/// Chum, "Fixing the Locally Optimized RANSAC", BMVC 2012, §4.4). A seed
/// found earlier is polished at that draw, or when sampling stops.
pub(crate) const LO_START_DRAWS: usize = 50;

/// The first draw at which local optimization may run in a run of at most
/// `max_draws` draws.
#[inline]
pub(crate) fn lo_start(max_draws: usize) -> usize {
    LO_START_DRAWS.min(max_draws)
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
    /// [`GemanMcClureKernel`]: `ρ(r²) = r² / (1 + r²/c²)`.
    GemanMcClure,
    /// [`HuberKernel`]: quadratic up to `c`, linear beyond.
    Huber,
    /// [`CauchyKernel`]: `ρ(r²) = c² ln(1 + r²/c²)` (EXPERIMENT: PoseLib's
    /// default final-refinement loss).
    Cauchy,
}

impl Loss {
    /// Robust cost `ρ` of a residual with `r2 = r²` at squared width `c2`.
    #[inline]
    pub(crate) fn rho(self, r2: f64, c2: f64) -> f64 {
        match self {
            Loss::GemanMcClure => GemanMcClureKernel.rho(r2, c2),
            Loss::Huber => HuberKernel.rho(r2, c2),
            Loss::Cauchy => CauchyKernel.rho(r2, c2),
        }
    }

    /// Weight `dρ/d(r²)` of a residual with `r2 = r²` at squared width `c2`.
    #[inline]
    pub(crate) fn weight(self, r2: f64, c2: f64) -> f64 {
        match self {
            Loss::GemanMcClure => GemanMcClureKernel.weight(r2, c2),
            Loss::Huber => HuberKernel.weight(r2, c2),
            Loss::Cauchy => CauchyKernel.weight(r2, c2),
        }
    }

    /// The [`RobustKernelKind`] of this loss, for refiners configured by
    /// one; `None` when that enum has no such kernel.
    #[inline]
    pub(crate) fn kernel_kind(self) -> Option<RobustKernelKind> {
        match self {
            Loss::GemanMcClure => None,
            Loss::Huber => Some(RobustKernelKind::Huber),
            Loss::Cauchy => Some(RobustKernelKind::Cauchy),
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
        self.residuals.resize(problem.num_observations(), 0.0);
        problem.scaled_residuals(model, &mut self.residuals);
        let bound = mult * mult;
        self.idx.clear();
        for (i, &r) in self.residuals.iter().enumerate() {
            if r <= bound {
                self.idx.push(i);
            }
        }
        self.idx.len()
    }

    /// Keep at most `cap` entries of `self.idx`, an even stride through
    /// them; zero keeps all.
    fn thin(&mut self, cap: usize) {
        let len = self.idx.len();
        if cap == 0 || len <= cap {
            return;
        }
        for k in 0..cap {
            self.idx[k] = self.idx[k * len / cap];
        }
        self.idx.truncate(cap);
    }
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
    let score = stage.score_derived(model);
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
            self.scratch.thin(self.cap);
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

/// Loss width of a [`RobustLm`] step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Width {
    /// `k` times the run's threshold.
    Threshold(f64),
    /// `k` times the seed's noise scale, estimated from its inliers as
    /// `ŝ² = Σ r² / (|I| − min_fit)`. Adapted from Pritts and Köser, "Robust
    /// Local Optimization Done Right", arXiv:2610.05743, where a width tied
    /// to an inlier partition degrades less when the threshold is too large;
    /// they choose the partition by a profile-marginal score, while this
    /// uses the seed's inliers at the run's threshold.
    Anchored(f64),
}

/// Robust non-linear least squares from the seed ([`RobustRefine`]): one
/// refinement over all observations, or over those within `subset` times
/// the threshold of the seed, at most `cap` of them (an even stride).
pub(crate) struct RobustLm {
    /// The M-estimator.
    pub loss: Loss,
    /// Its width.
    pub width: Width,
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
    /// Essential-matrix local optimization: Geman-McClure loss of width three
    /// times the seed's noise scale over all observations, ten iterations.
    pub(crate) const ESSENTIAL: Self = Self {
        loss: Loss::GemanMcClure,
        width: Width::Anchored(3.0),
        iterations: 10,
        subset: None,
        cap: 0,
        scratch: Scratch::new(),
    };

    /// PnP local optimization: Huber loss at the threshold over at most 128
    /// observations within 1.5 thresholds of the seed, ten iterations.
    pub(crate) const PNP: Self = Self {
        loss: Loss::Huber,
        width: Width::Threshold(1.0),
        iterations: 10,
        subset: Some(1.5),
        cap: 128,
        scratch: Scratch::new(),
    };

    /// Squared loss width in threshold units for a chain at `model` whose
    /// seed's inliers are `seed_mask`.
    fn width_sq<P: LocalFit>(&mut self, problem: &P, model: &P::Model, seed_mask: &[bool]) -> f64 {
        match self.width {
            Width::Threshold(k) => k * k,
            Width::Anchored(k) => {
                let residuals = &mut self.scratch.residuals;
                residuals.resize(problem.num_observations(), 0.0);
                problem.scaled_residuals(model, residuals);
                let (mut rss, mut count) = (0.0, 0usize);
                for (&r, &inlier) in residuals.iter().zip(seed_mask) {
                    if inlier && r.is_finite() {
                        rss += r;
                        count += 1;
                    }
                }
                let dof = count.saturating_sub(problem.min_fit()).max(1);
                (k * k * rss / dof as f64).max(MIN_WIDTH_SQ)
            }
        }
    }
}

/// Smallest squared loss width, in squared thresholds.
const MIN_WIDTH_SQ: f64 = 1e-12;

/// When [`FinalPolish`] installs its refined model (EXPERIMENT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolishMode {
    /// Always, as PoseLib's `estimate_relative_pose` does.
    Always,
    /// Only if it keeps at least the incumbent's support.
    Support,
    /// Only if it beats the incumbent under the scorer.
    Strict,
}

/// EXPERIMENT: PoseLib-style final refinement of the incumbent once sampling
/// stops (after `inner`'s post-sampling hook): robust LM on the incumbent's
/// inliers, `loss` of squared width `width_sq` (threshold units),
/// `iterations` iterations (none when zero).
pub(crate) struct FinalPolish<S> {
    pub loss: Loss,
    pub width_sq: f64,
    pub iterations: usize,
    pub mode: PolishMode,
    pub inner: S,
}

impl<P, Sc, T, R, S> super::Schedule<P, Sc, T, R> for FinalPolish<S>
where
    P: RobustRefine,
    Sc: Scorer<P>,
    T: Termination,
    S: super::Schedule<P, Sc, T, R>,
{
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
        if self.iterations == 0 {
            return;
        }
        let Some(model) = stage.best.model.clone() else {
            return;
        };
        let idx: Vec<usize> = (0..stage.best.inliers.len())
            .filter(|&i| stage.best.inliers[i])
            .collect();
        if idx.len() < stage.problem.min_fit() {
            return;
        }
        let Some(refined) =
            stage
                .problem
                .refine(&model, &idx, self.loss, self.width_sq, self.iterations)
        else {
            return;
        };
        match self.mode {
            PolishMode::Always => {
                let score = stage.score_derived(&refined);
                stage.best.install(&refined, score, &mut stage.ws.mask);
            }
            PolishMode::Support => {
                stage.consider_polish(&refined);
            }
            PolishMode::Strict => {
                stage.consider_derived(&refined, Ties::Strict);
            }
        }
    }

    #[inline]
    fn final_fit(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.inner.final_fit(stage);
    }
}

/// EXPERIMENT: one full Welsch-HQ refinement of the incumbent once sampling
/// stops (after `inner`'s own post-sampling hook), the cascade's last stage.
pub(crate) struct FinalHq<S> {
    pub lo: WelschHq,
    pub inner: S,
}

impl<P, Sc, T, R, S> super::Schedule<P, Sc, T, R> for FinalHq<S>
where
    P: HqRefine,
    Sc: Scorer<P>,
    T: Termination,
    S: super::Schedule<P, Sc, T, R>,
{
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
        let Some(model) = stage.best.model.clone() else {
            return;
        };
        let seed = Seed {
            model,
            score: stage.best.score,
            mask: stage.best.inliers.clone(),
        };
        self.lo.optimize(stage, &seed);
    }

    #[inline]
    fn final_fit(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.inner.final_fit(stage);
    }
}

/// Joint half-quadratic Welsch refinement over all observations, EXPERIMENT
/// ([`WelschHq`]).
pub(crate) trait HqRefine: super::profile::ProfileDims {
    /// Refine `seed` under the Welsch loss of squared width `c2` (residuals
    /// in threshold units) with the options `opts`. `None` when the
    /// refinement fails.
    /// `idx` restricts the refinement to those observations (`opts.cap`
    /// then thins them); `None` uses all.
    fn welsch_hq_opts(
        &self,
        seed: &Self::Model,
        c2: f64,
        opts: HqOpts,
        idx: Option<&[usize]>,
    ) -> Option<Self::Model>;
}

/// EXPERIMENT options of a half-quadratic refinement.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HqOpts {
    /// Model-update cap.
    pub iterations: usize,
    /// Zero-clamp z-block.
    pub zero_clamp: bool,
    /// At most this many observations (an even stride through all of them);
    /// zero for all.
    pub cap: usize,
    /// Stop once an update lowers the Welsch cost by less than this
    /// fraction; zero never.
    pub cost_tol: f64,
}

/// Partition-anchored Welsch half-quadratic local optimization, EXPERIMENT.
///
/// Pritts and Köser, "Robust Local Optimization Done Right", arXiv:2610.05743
/// (Sec. 3, Eq. 13, 23–26; reference implementation
/// LocalOptimizationDoneRight.jl `HQ{WelschShape}`): the loss width is
/// `c = k_lo · ŝ` with `ŝ² = RSS_I / (|I| d_g − n_θ)` over the seed's inlier
/// set `I` (the profile-marginal partition when the run scores with
/// [`super::profile::ProfileScorer`]); the model and one weight per
/// observation are optimized jointly by Gauss–Newton for at most
/// `iterations` updates, and the iterate with the lowest Welsch cost is
/// offered.
pub(crate) struct WelschHq {
    /// Width over the seed's noise scale.
    pub k_lo: f64,
    /// Model-update cap.
    pub iterations: usize,
    /// Zero-clamp z-block: curvature 0 at weight 1 (accv2026 `welsch_zero_clamp.jl`).
    pub zero_clamp: bool,
    /// Observation cap and cost tolerance ([`HqOpts`]).
    pub cap: usize,
    pub cost_tol: f64,
    /// Refine only observations whose seed residual is within this many
    /// partition cutoffs (the largest selected residual); zero for all.
    pub sub: f64,
    residuals: Vec<f64>,
    idx: Vec<usize>,
}

impl WelschHq {
    /// EXPERIMENT: observation cap and cost tolerance.
    pub(crate) fn with_speed(mut self, cap: usize, cost_tol: f64) -> Self {
        self.cap = cap;
        self.cost_tol = cost_tol;
        self
    }

    /// EXPERIMENT: refine only within `sub` partition cutoffs of the seed.
    pub(crate) fn with_sub(mut self, sub: f64) -> Self {
        self.sub = sub;
        self
    }

    /// EXPERIMENT: zero-clamp z-block.
    pub(crate) fn with_zero_clamp(mut self, on: bool) -> Self {
        self.zero_clamp = on;
        self
    }

    /// `k_lo` times the seed's noise scale, at most `iterations` updates.
    pub(crate) fn new(k_lo: f64, iterations: usize) -> Self {
        Self {
            k_lo,
            iterations,
            zero_clamp: false,
            cap: 0,
            cost_tol: 0.0,
            sub: 0.0,
            residuals: Vec::new(),
            idx: Vec::new(),
        }
    }
}

impl<P, Sc, T, R> LocalOptimizer<P, Sc, T, R> for WelschHq
where
    P: HqRefine,
    Sc: Scorer<P>,
    T: Termination,
{
    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        seed: &Seed<P::Model, Sc::Objective>,
    ) {
        let problem = stage.problem;
        if self.iterations == 0 || seed.score.support < problem.min_fit() {
            return;
        }
        self.residuals.resize(problem.num_observations(), 0.0);
        problem.scaled_residuals(&seed.model, &mut self.residuals);
        let (mut rss, mut count, mut cutoff) = (0.0, 0usize, 0.0f64);
        for (&r, &inlier) in self.residuals.iter().zip(&seed.mask) {
            if inlier && r.is_finite() {
                rss += r;
                count += 1;
                cutoff = cutoff.max(r);
            }
        }
        let dof = (count * P::CODIM) as isize - P::MODEL_DOF as isize;
        if dof <= 0 {
            return;
        }
        let c2 = (self.k_lo * self.k_lo * rss / dof as f64).max(MIN_WIDTH_SQ);
        let mut chain = Chain {
            model: seed.model.clone(),
            score: seed.score,
        };
        let idx = if self.sub > 0.0 {
            let bound = self.sub * self.sub * cutoff;
            self.idx.clear();
            self.idx.extend(
                self.residuals
                    .iter()
                    .enumerate()
                    .filter(|&(_, &r)| r <= bound)
                    .map(|(i, _)| i),
            );
            Some(self.idx.as_slice())
        } else {
            None
        };
        if let Some(refined) = problem.welsch_hq_opts(
            &seed.model,
            c2,
            HqOpts {
                iterations: self.iterations,
                zero_clamp: self.zero_clamp,
                cap: self.cap,
                cost_tol: self.cost_tol,
            },
            idx,
        ) {
            offer(stage, &mut chain, &refined);
        }
    }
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
        let width_sq = self.width_sq(problem, &seed.model, &seed.mask);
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
        self.scratch.thin(self.cap);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::engine::{CountThenResidual, Incumbent, Workspace};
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
    fn robust_lm_anchors_its_width_and_limits_its_observations() {
        let line = Line::new(two_clusters());
        // The seed 0.8 has inliers -0.1, 0.1, ..., 1.7 → residuals ≤ 1.
        let mut lo = RobustLm {
            loss: Loss::GemanMcClure,
            width: Width::Anchored(3.0),
            iterations: 10,
            subset: None,
            cap: 0,
            scratch: Scratch::new(),
        };
        polish(&mut lo, &line, 0.8, 0.8);
        let seed_inliers: Vec<f64> = line
            .values
            .iter()
            .copied()
            .filter(|x| (x - 0.8).powi(2) <= 1.0)
            .collect();
        let rss: f64 = seed_inliers.iter().map(|x| (x - 0.8).powi(2)).sum();
        let want = 9.0 * rss / (seed_inliers.len() - 2) as f64;
        let refined = line.refined.borrow();
        assert_eq!(refined.len(), 1);
        assert_eq!(refined[0].0.len(), line.values.len(), "all observations");
        assert!(
            (refined[0].1 - want).abs() < 1e-12,
            "{} vs {want}",
            refined[0].1
        );
        drop(refined);

        let mut lo = RobustLm {
            width: Width::Threshold(1.0),
            subset: Some(1.5),
            cap: 4,
            ..lo
        };
        line.refined.borrow_mut().clear();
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
            assert_eq!(
                Loss::GemanMcClure.rho(r2, 2.0),
                GemanMcClureKernel.rho(r2, 2.0)
            );
            assert_eq!(
                Loss::GemanMcClure.weight(r2, 2.0),
                GemanMcClureKernel.weight(r2, 2.0)
            );
            assert_eq!(Loss::Huber.rho(r2, 2.0), HuberKernel.rho(r2, 2.0));
            assert_eq!(Loss::Huber.weight(r2, 2.0), HuberKernel.weight(r2, 2.0));
        }
        assert_eq!(Loss::Huber.kernel_kind(), Some(RobustKernelKind::Huber));
        assert_eq!(Loss::GemanMcClure.kernel_kind(), None);
    }

    #[test]
    fn thin_keeps_an_even_stride() {
        let mut s = Scratch::new();
        s.idx = (0..10).collect();
        s.thin(4);
        assert_eq!(s.idx, [0, 2, 5, 7]);
        s.thin(0);
        assert_eq!(s.idx.len(), 4);
    }
}
