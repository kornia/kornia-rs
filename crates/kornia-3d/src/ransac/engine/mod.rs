//! The staged RANSAC loop shared by every robust estimator in this crate.
//!
//! Every RANSAC variant fits one loop; they differ only in which component
//! sits at each stage and when it runs (USAC, OpenCV `cv::usac`, PoseLib):
//!
//! ```text
//! while !termination.done(draws):
//!     sampler.sample(rng); draws += 1        rejected samples count as draws
//!     problem.check_sample                   e.g. collinear homography samples
//!     problem.fit_minimal → candidates       F7 ≤ 3, E5 ≤ 10, P3P ≤ 4 roots
//!     for each candidate:
//!         problem.check_model                cheap model checks
//!         verifier.verify                    statistical (SPRT), raw candidates only
//!         scorer.score_raw(bound)            exact; may prune a candidate that cannot win
//!         [raw_best.consider(Strict)]        only for schedules that track raw bests
//!         incumbent.consider(Strict)         the guarded replacement
//!     schedule.after_draw; termination.after_draw          LO of a new best; generic LO
//! schedule.after_sampling                                  DEGENSAC
//! schedule.final_fit                                       non-minimal refits
//! ```
//!
//! Components are generic parameters, so each preset monomorphizes its own
//! loop with no per-candidate dispatch; a preset with optional SPRT builds one
//! loop per verifier through [`Components::with_verifier`]. Derived candidates
//! (local optimization, repairs, final fits) never pass the verifier;
//! schedules offer them through [`StageContext::consider_derived`], which
//! scores them exhaustively and replaces the incumbent through
//! [`Incumbent::consider`] under an explicit [`Ties`] rule. The one other
//! replacement path, [`Incumbent::consider_keeping_mask`], exists only for two
//! legacy final fits that keep their pre-refit mask.
//!
//! Every preset runs the same [`Stages`]: a [`LoTrigger`] decides when local
//! optimization runs and from which seed, a [`LocalOptimizer`] polishes the
//! seed, a [`Degeneracy`] step repairs the incumbent after sampling, and a
//! [`FinalFit`] refits it last. Each problem fills every slot; a step that is
//! not implemented or not validated for it is a no-op. [`OnNewRawBest`] keeps
//! the best raw score apart from the incumbent, which may be polished
//! ([`Schedule::TRACKS_RAW_BEST`]): a raw candidate is ranked and pruned
//! against the best raw score, and one that beats it seeds local
//! optimization. The polished models are compared with the polished
//! incumbent, and the adaptive cap tightens with the incumbent's support.

//! Phase A of #1171 gave each public entry point *legacy* components that
//! reproduce its previous loop exactly, including its RNG stream, tie rules
//! and draw accounting. Deliberate behaviour changes land one at a time.

mod score;
mod sprt;
mod termination;

pub(crate) use score::{
    CountThenResidual, Incumbent, InlierCount, MaxScore, Objective, Score, Ties,
};
pub(crate) use sprt::SprtVerifier;
pub(crate) use termination::{adaptive_max_iters, GenericCap, TwoViewCap};

use rand::{rngs::StdRng, Rng, SeedableRng};

/// A run's RNG: seeded when `seed` is given, otherwise from the thread RNG.
pub(crate) fn run_rng(seed: Option<u64>) -> StdRng {
    match seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_rng(&mut rand::rng()),
    }
}

/// Geometry of one robust estimation problem, prepared for a single run.
///
/// Implementations own the run's data in whatever layout their solvers and
/// scoring kernels want (SoA coordinates, normalized points, ...), so
/// preparation happens once, before the loop.
pub(crate) trait Problem {
    /// The estimated model.
    type Model: Clone;

    /// Number of observations.
    fn num_observations(&self) -> usize;

    /// Size of a minimal sample.
    fn sample_size(&self) -> usize;

    /// Reject a degenerate sample before fitting. The draw still counts.
    #[inline]
    fn check_sample(&self, _sample: &[usize]) -> bool {
        true
    }

    /// Fit the candidates of a minimal sample. A degenerate sample yields
    /// none.
    fn fit_minimal(&mut self, sample: &[usize]);

    /// The candidates of the last [`Self::fit_minimal`] call.
    ///
    /// The problem owns this buffer, so solvers that return a fixed-size
    /// array (seven-point F, four-point H) are read without copying.
    fn candidates(&self) -> &[Self::Model];

    /// Reject a raw candidate of `sample` with a cheap check before it is
    /// verified or scored.
    #[inline]
    fn check_model(&self, _sample: &[usize], _model: &Self::Model) -> bool {
        true
    }
}

/// Per-observation residuals, for verifiers that visit points one at a time.
pub(crate) trait PointResidual: Problem {
    /// Residual of observation `index` under `model`.
    fn residual(&self, model: &Self::Model, index: usize) -> f64;
}

/// Draws minimal samples.
pub(crate) trait MinimalSampler<R> {
    /// Fill `out` with `out.len()` distinct indices in `0..population`.
    fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]);
}

/// Uniform sampling without replacement from the run's RNG.
///
/// Returns the same indices, and leaves the RNG in the same state, as
/// `rand::seq::index::sample`.
pub(crate) struct UniformDraw;

impl<R: Rng> MinimalSampler<R> for UniformDraw {
    #[inline]
    fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]) {
        crate::ransac::sample_distinct_indices(rng, population, out);
    }
}

/// A public [`crate::ransac::Sampler`], which carries its own RNG.
pub(crate) struct OwnRngSampler<'a, S>(pub &'a mut S);

impl<S: crate::ransac::Sampler, R> MinimalSampler<R> for OwnRngSampler<'_, S> {
    #[inline]
    fn sample(&mut self, _rng: &mut R, population: usize, out: &mut [usize]) {
        self.0.sample(population, out);
    }
}

/// What a verifier knows about the run.
pub(crate) struct VerifyContext {
    /// Draws made so far, including the current one.
    pub draws: usize,
    /// Support of the incumbent, or of the best raw candidate when the
    /// schedule sets [`Schedule::TRACKS_RAW_BEST`].
    pub best_support: usize,
}

/// Statistical early rejection of raw minimal candidates.
///
/// Unlike a [`Scorer`], a verifier may reject a good model, so it never sees
/// derived candidates.
pub(crate) trait Verifier<P: Problem, R> {
    /// Whether [`Self::verify`] writes [`Workspace::residuals`]. [`run`] then
    /// gives the workspace one residual slot per observation.
    const USES_RESIDUALS: bool = false;

    /// Whether `model` passes. A verifier that writes every residual to
    /// [`Workspace::residuals`] sets [`Workspace::residuals_complete`].
    fn verify(
        &mut self,
        problem: &P,
        model: &P::Model,
        cx: &VerifyContext,
        ws: &mut Workspace,
        rng: &mut R,
    ) -> bool;
}

/// Accepts every candidate.
pub(crate) struct NoVerifier;

impl<P: Problem, R> Verifier<P, R> for NoVerifier {
    #[inline]
    fn verify(
        &mut self,
        _problem: &P,
        _model: &P::Model,
        _cx: &VerifyContext,
        _ws: &mut Workspace,
        _rng: &mut R,
    ) -> bool {
        true
    }
}

/// Exact scoring: owns the threshold semantics and the inlier mask.
pub(crate) trait Scorer<P: Problem> {
    /// The ranking objective.
    type Objective: Objective;

    /// Whether scoring writes [`Workspace::residuals`] itself. [`run`] then
    /// gives the workspace one residual slot per observation. A scorer that
    /// only reads residuals a verifier completed does not need this.
    const USES_RESIDUALS: bool = false;

    /// Score a raw minimal candidate into [`Workspace::mask`].
    ///
    /// `bound` is the incumbent's score once a model exists. The scorer may
    /// return `None` only when the candidate provably cannot beat it under
    /// [`Ties::Strict`]; the mask is then unspecified. The default scores
    /// exhaustively.
    #[inline]
    fn score_raw(
        &mut self,
        problem: &P,
        model: &P::Model,
        _bound: Option<&Score<Self::Objective>>,
        ws: &mut Workspace,
    ) -> Option<Score<Self::Objective>> {
        Some(self.score_full(problem, model, ws))
    }

    /// Score a candidate exhaustively into [`Workspace::mask`].
    fn score_full(
        &mut self,
        problem: &P,
        model: &P::Model,
        ws: &mut Workspace,
    ) -> Score<Self::Objective>;
}

/// When the sampling loop stops.
pub(crate) trait Termination {
    /// Whether to stop before making draw `draws + 1`.
    fn done(&self, draws: usize) -> bool;

    /// A candidate with `support` inliers became the incumbent during draw
    /// `draws`.
    fn on_new_best(&mut self, support: usize, draws: usize);

    /// Draw `draws` finished, including its [`Schedule::after_draw`] hook.
    ///
    /// `improved` is whether a raw candidate of the draw or a derived
    /// candidate of that hook replaced the incumbent, and `best_support` is
    /// the incumbent's support after both.
    ///
    /// Like [`Schedule::after_draw`], this is skipped for draws whose sample
    /// failed [`Problem::check_sample`], although those draws still count.
    /// A policy that must see every draw, such as a stagnation limit that
    /// counts rejected samples, reads `draws` in [`Self::done`] instead.
    #[inline]
    fn after_draw(&mut self, _draws: usize, _improved: bool, _best_support: usize) {}
}

/// When local optimization, degeneracy recovery and final fits run.
pub(crate) trait Schedule<P: Problem, Sc: Scorer<P>, T, R> {
    /// Whether [`run`] ranks raw candidates against the best raw score seen
    /// so far rather than against the incumbent.
    ///
    /// When set, the scorer's pruning bound, the verifier's
    /// [`VerifyContext::best_support`] and the [`Self::on_raw_best`] trigger
    /// all use the best raw score; a raw candidate that beats it is still
    /// offered to the incumbent. Without derived candidates during sampling
    /// the two coincide.
    const TRACKS_RAW_BEST: bool = false;

    /// A raw minimal candidate beat the best raw score so far. Called only
    /// when [`Self::TRACKS_RAW_BEST`] is set, before the candidate is offered
    /// to the incumbent.
    #[inline]
    fn on_raw_best(&mut self, _model: &P::Model, _score: &Score<Sc::Objective>) {}

    /// A raw minimal candidate became the incumbent.
    #[inline]
    fn on_raw_accept(&mut self) {}

    /// Called after every draw whose sample passed [`Problem::check_sample`].
    #[inline]
    fn after_draw(&mut self, _stage: &mut StageContext<'_, P, Sc, T, R>) {}

    /// Called once when sampling stops.
    #[inline]
    fn after_sampling(&mut self, _stage: &mut StageContext<'_, P, Sc, T, R>) {}

    /// Called last: non-minimal and non-linear refits.
    #[inline]
    fn final_fit(&mut self, _stage: &mut StageContext<'_, P, Sc, T, R>) {}
}

/// Plain RANSAC with no stage hooks, for tests. Presets use [`Stages`].
#[cfg(test)]
pub(crate) struct NoSchedule;

#[cfg(test)]
impl<P: Problem, Sc: Scorer<P>, T, R> Schedule<P, Sc, T, R> for NoSchedule {}

/// When local optimization runs and from which seed: the "when" of
/// LO-RANSAC, and the bound raw candidates are ranked against.
pub(crate) trait LoTrigger<M, O> {
    /// [`Schedule::TRACKS_RAW_BEST`] for a schedule with this trigger.
    const TRACKS_RAW_BEST: bool;

    /// A raw candidate beat the best raw score so far. Called only when
    /// [`Self::TRACKS_RAW_BEST`] is set.
    #[inline]
    fn on_raw_best(&mut self, _model: &M, _score: &Score<O>) {}

    /// A raw candidate became the incumbent.
    #[inline]
    fn on_raw_accept(&mut self) {}

    /// After a draw: the seed to polish, if local optimization is due.
    fn take_seed(&mut self, best: &Incumbent<M, O>) -> Option<(M, Score<O>)>;
}

/// Local optimization of every new best raw minimal model.
///
/// Raw and polished models are ranked apart ([`Schedule::TRACKS_RAW_BEST`]):
/// a raw candidate that beats the best raw score so far becomes the seed,
/// and the draw's last seed is polished once, after every candidate of the
/// draw is scored and before the termination policy sees the draw. The
/// polished models compete with the polished incumbent, so the adaptive cap
/// tightens with the polished support, while a later raw candidate only has
/// to beat the earlier raw ones to be polished in turn. Adapted from
/// PoseLib's trigger (`ransac_impl.h`, `score_models`), which keeps the best
/// minimal inlier count and the best minimal MSAC score apart and polishes a
/// model that beats either; here a single raw best, ranked by the run's
/// objective, plays that role. Under the so-far-the-best trigger of Chum,
/// Matas and Kittler (DAGM 2003), a raw model must instead beat the polished
/// one.
///
/// While nothing but raw candidates changes the incumbent during sampling,
/// as with [`NoLocalOptimizer`], the best raw score is the incumbent's, so
/// the run is the same as without raw-best tracking.
pub(crate) struct OnNewRawBest<M, O> {
    /// The current draw's best raw model, if it beat every earlier raw one.
    seed: Option<(M, Score<O>)>,
}

impl<M, O> Default for OnNewRawBest<M, O> {
    fn default() -> Self {
        Self { seed: None }
    }
}

impl<M: Clone, O: Objective> LoTrigger<M, O> for OnNewRawBest<M, O> {
    const TRACKS_RAW_BEST: bool = true;

    #[inline]
    fn on_raw_best(&mut self, model: &M, score: &Score<O>) {
        // However many roots of a draw beat the raw best, the last of them
        // is the draw's best.
        self.seed = Some((model.clone(), *score));
    }

    #[inline]
    fn take_seed(&mut self, _best: &Incumbent<M, O>) -> Option<(M, Score<O>)> {
        self.seed.take()
    }
}

/// Polishes a seed model: the local optimization step of LO-RANSAC.
///
/// An optimizer starts from the seed and offers the models it derives to the
/// incumbent through [`StageContext::offer_derived`] (or
/// [`StageContext::consider_derived`]). A polished model therefore replaces
/// the incumbent only if it beats the incumbent, and every replacement
/// reaches the termination policy.
pub(crate) trait LocalOptimizer<P: Problem, Sc: Scorer<P>, T, R> {
    /// Polish `seed`, which scored `seed_score`. The seed has already been
    /// offered to `stage.best`, which therefore holds a model at least as
    /// good.
    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        seed: &P::Model,
        seed_score: Score<Sc::Objective>,
    );
}

/// Local optimization that does nothing: for problems where it is not
/// implemented or not validated yet.
pub(crate) struct NoLocalOptimizer;

impl<P: Problem, Sc: Scorer<P>, T, R> LocalOptimizer<P, Sc, T, R> for NoLocalOptimizer {
    #[inline]
    fn optimize(
        &mut self,
        _stage: &mut StageContext<'_, P, Sc, T, R>,
        _seed: &P::Model,
        _seed_score: Score<Sc::Objective>,
    ) {
    }
}

/// Degeneracy recovery of the incumbent, once after sampling (DEGENSAC for
/// fundamental matrices).
pub(crate) trait Degeneracy<P: Problem, Sc: Scorer<P>, T, R> {
    /// Offer repaired models through [`StageContext::consider_derived`].
    fn recover(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>);
}

/// Degeneracy recovery that does nothing: for problems where it is not
/// implemented or not validated yet.
pub(crate) struct NoDegeneracy;

impl<P: Problem, Sc: Scorer<P>, T, R> Degeneracy<P, Sc, T, R> for NoDegeneracy {
    #[inline]
    fn recover(&mut self, _stage: &mut StageContext<'_, P, Sc, T, R>) {}
}

/// The final fit of the incumbent, last: non-minimal and non-linear refits.
pub(crate) trait FinalFit<P: Problem, Sc: Scorer<P>, T, R> {
    /// Refit `stage.best` and offer the result to it.
    fn fit(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>);
}

/// A final fit that does nothing: for problems where it is not implemented
/// or not validated yet.
pub(crate) struct NoFinalFit;

impl<P: Problem, Sc: Scorer<P>, T, R> FinalFit<P, Sc, T, R> for NoFinalFit {
    #[inline]
    fn fit(&mut self, _stage: &mut StageContext<'_, P, Sc, T, R>) {}
}

/// The stage structure every preset runs, the same for every problem.
///
/// ```text
/// on each raw candidate     trigger.on_raw_best / on_raw_accept
/// after each draw           if let Some(seed) = trigger.take_seed(): lo.optimize(seed)
/// once after sampling       degeneracy.recover
/// last                      final_fit.fit
/// ```
///
/// A preset fills every slot. A step that is not implemented or not
/// validated for its problem is a no-op ([`NoLocalOptimizer`],
/// [`NoDegeneracy`], [`NoFinalFit`]), called at the same place with the same
/// signature.
pub(crate) struct Stages<Tr, L, D, F> {
    /// When local optimization runs, and from which seed.
    pub trigger: Tr,
    /// What local optimization does.
    pub lo: L,
    /// Degeneracy recovery after sampling.
    pub degeneracy: D,
    /// The final fit.
    pub final_fit: F,
}

impl<P, Sc, T, R, Tr, L, D, F> Schedule<P, Sc, T, R> for Stages<Tr, L, D, F>
where
    P: Problem,
    Sc: Scorer<P>,
    Tr: LoTrigger<P::Model, Sc::Objective>,
    L: LocalOptimizer<P, Sc, T, R>,
    D: Degeneracy<P, Sc, T, R>,
    F: FinalFit<P, Sc, T, R>,
{
    const TRACKS_RAW_BEST: bool = Tr::TRACKS_RAW_BEST;

    #[inline]
    fn on_raw_best(&mut self, model: &P::Model, score: &Score<Sc::Objective>) {
        self.trigger.on_raw_best(model, score);
    }

    #[inline]
    fn on_raw_accept(&mut self) {
        self.trigger.on_raw_accept();
    }

    #[inline]
    fn after_draw(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        if let Some((seed, score)) = self.trigger.take_seed(stage.best) {
            self.lo.optimize(stage, &seed, score);
        }
    }

    #[inline]
    fn after_sampling(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.degeneracy.recover(stage);
    }

    #[inline]
    fn final_fit(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.final_fit.fit(stage);
    }
}

/// Scratch buffers reused for every candidate.
pub(crate) struct Workspace {
    /// The candidate's inlier mask, swapped with the incumbent's on
    /// replacement.
    pub mask: Vec<bool>,
    /// Per-observation residuals. [`run`] sizes them to one entry per
    /// observation when the verifier or the scorer uses them
    /// (`USES_RESIDUALS`); otherwise they stay empty.
    pub residuals: Vec<f64>,
    /// Whether the verifier wrote every entry of [`Self::residuals`] for the
    /// current candidate.
    pub residuals_complete: bool,
}

impl Workspace {
    /// Wrap a candidate mask buffer. [`run`] allocates the residuals if a
    /// component uses them.
    pub(crate) fn new(mask: Vec<bool>) -> Self {
        Self {
            mask,
            residuals: Vec::new(),
            residuals_complete: false,
        }
    }
}

/// The components of one run.
pub(crate) struct Components<S, V, Sc, Sch, T> {
    /// Draws minimal samples.
    pub sampler: S,
    /// Rejects raw candidates early.
    pub verifier: V,
    /// Scores candidates exactly.
    pub scorer: Sc,
    /// Places local optimization and final fits.
    pub schedule: Sch,
    /// Stops the loop.
    pub termination: T,
}

impl<S, Sc, Sch, T> Components<S, NoVerifier, Sc, Sch, T> {
    /// The same components verified by `verifier`.
    ///
    /// Each verifier type gets its own monomorphized loop, so a preset with
    /// optional SPRT resolves that choice once per run, not per candidate.
    pub(crate) fn with_verifier<V>(self, verifier: V) -> Components<S, V, Sc, Sch, T> {
        Components {
            sampler: self.sampler,
            verifier,
            scorer: self.scorer,
            schedule: self.schedule,
            termination: self.termination,
        }
    }
}

/// What a [`Schedule`] hook may touch.
///
/// The problem is read-only here; a schedule keeps its own scratch.
pub(crate) struct StageContext<'a, P: Problem, Sc: Scorer<P>, T, R> {
    /// The problem.
    pub problem: &'a P,
    /// The scorer.
    pub scorer: &'a mut Sc,
    /// The termination policy.
    pub termination: &'a mut T,
    /// The incumbent.
    pub best: &'a mut Incumbent<P::Model, Sc::Objective>,
    /// Shared scratch.
    pub ws: &'a mut Workspace,
    /// The run's RNG.
    pub rng: &'a mut R,
    /// Draws made so far.
    pub draws: usize,
    /// Whether a derived candidate replaced the incumbent during this hook.
    pub improved: bool,
}

impl<P: Problem, Sc: Scorer<P>, T: Termination, R> StageContext<'_, P, Sc, T, R> {
    /// Score a derived candidate exhaustively and offer it to the incumbent.
    ///
    /// Returns whether it replaced the incumbent.
    pub(crate) fn consider_derived(&mut self, model: &P::Model, ties: Ties) -> bool {
        let score = self.score_derived(model);
        self.offer_derived(model, score, ties)
    }

    /// Score a derived candidate exhaustively into the workspace mask,
    /// without offering it.
    pub(crate) fn score_derived(&mut self, model: &P::Model) -> Score<Sc::Objective> {
        self.scorer.score_full(self.problem, model, self.ws)
    }

    /// Offer the candidate [`Self::score_derived`] just scored to the
    /// incumbent; the workspace mask must still be its mask.
    ///
    /// Returns whether it replaced the incumbent.
    pub(crate) fn offer_derived(
        &mut self,
        model: &P::Model,
        score: Score<Sc::Objective>,
        ties: Ties,
    ) -> bool {
        let accepted = self.best.consider(model, score, &mut self.ws.mask, ties);
        if accepted {
            self.termination.on_new_best(score.support, self.draws);
            self.improved = true;
        }
        accepted
    }
}

/// Run the staged loop and return the number of draws made.
///
/// `best` is the initial (normally empty) incumbent and receives the result;
/// `ws` holds the scratch buffers the components expect.
pub(crate) fn run<P, S, V, Sc, Sch, T, R>(
    problem: &mut P,
    parts: &mut Components<S, V, Sc, Sch, T>,
    best: &mut Incumbent<P::Model, Sc::Objective>,
    ws: &mut Workspace,
    rng: &mut R,
) -> usize
where
    P: Problem,
    S: MinimalSampler<R>,
    V: Verifier<P, R>,
    Sc: Scorer<P>,
    Sch: Schedule<P, Sc, T, R>,
    T: Termination,
{
    let population = problem.num_observations();
    if V::USES_RESIDUALS || Sc::USES_RESIDUALS {
        ws.residuals.resize(population, 0.0);
    }
    let mut sample = vec![0usize; problem.sample_size()];
    let mut draws = 0usize;
    // The best raw score so far, kept apart from the incumbent's only when
    // the schedule asks for it (`TRACKS_RAW_BEST`).
    let mut raw_best = Score {
        objective: <Sc::Objective as Objective>::worst(),
        support: 0,
    };
    let mut any_raw = false;

    while !parts.termination.done(draws) {
        parts.sampler.sample(rng, population, &mut sample);
        draws += 1;
        if !problem.check_sample(&sample) {
            continue;
        }
        problem.fit_minimal(&sample);

        let mut improved = false;
        for model in problem.candidates() {
            if !problem.check_model(&sample, model) {
                continue;
            }
            ws.residuals_complete = false;
            let cx = VerifyContext {
                draws,
                best_support: if Sch::TRACKS_RAW_BEST {
                    raw_best.support
                } else {
                    best.score.support
                },
            };
            if !parts.verifier.verify(problem, model, &cx, ws, rng) {
                continue;
            }
            let bound = if Sch::TRACKS_RAW_BEST {
                any_raw.then_some(&raw_best)
            } else {
                best.bound()
            };
            let Some(score) = parts.scorer.score_raw(problem, model, bound, ws) else {
                continue;
            };
            if Sch::TRACKS_RAW_BEST {
                // The incumbent is at least as good as every raw best, so a
                // candidate that loses to the raw best cannot replace it.
                if !score.objective.beats(&raw_best.objective, Ties::Strict) {
                    continue;
                }
                raw_best = score;
                any_raw = true;
                parts.schedule.on_raw_best(model, &score);
            }
            if best.consider(model, score, &mut ws.mask, Ties::Strict) {
                improved = true;
                parts.termination.on_new_best(score.support, draws);
                parts.schedule.on_raw_accept();
            }
        }
        // The flag described the last raw candidate. Schedules only see
        // derived candidates, whose residuals no verifier wrote.
        ws.residuals_complete = false;

        // The schedule runs first, so termination sees what a per-draw local
        // optimization gained.
        let mut stage = StageContext {
            problem,
            scorer: &mut parts.scorer,
            termination: &mut parts.termination,
            best,
            ws,
            rng,
            draws,
            improved: false,
        };
        parts.schedule.after_draw(&mut stage);
        let improved = improved || stage.improved;
        parts
            .termination
            .after_draw(draws, improved, best.score.support);
    }

    let mut stage = StageContext {
        problem,
        scorer: &mut parts.scorer,
        termination: &mut parts.termination,
        best,
        ws,
        rng,
        draws,
        improved: false,
    };
    parts.schedule.after_sampling(&mut stage);
    parts.schedule.final_fit(&mut stage);
    draws
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    /// One-dimensional "line" problem: observations are values, a model is a
    /// value, and a minimal sample of one observation proposes it.
    struct Values {
        values: Vec<f64>,
        reject_samples: bool,
        fit_nothing: bool,
        fits: usize,
        /// A second candidate proposed by every draw, after the sampled one.
        extra: Option<f64>,
        candidates: Vec<f64>,
    }

    impl Values {
        fn new(values: Vec<f64>) -> Self {
            Self {
                values,
                reject_samples: false,
                fit_nothing: false,
                fits: 0,
                extra: None,
                candidates: Vec::new(),
            }
        }
    }

    impl Problem for Values {
        type Model = f64;

        fn num_observations(&self) -> usize {
            self.values.len()
        }

        fn sample_size(&self) -> usize {
            1
        }

        fn check_sample(&self, _sample: &[usize]) -> bool {
            !self.reject_samples
        }

        fn fit_minimal(&mut self, sample: &[usize]) {
            self.fits += 1;
            self.candidates.clear();
            if !self.fit_nothing {
                self.candidates.push(self.values[sample[0]]);
                self.candidates.extend(self.extra);
            }
        }

        fn candidates(&self) -> &[f64] {
            &self.candidates
        }
    }

    /// Strict `|x - m| < 0.5` inlier count. Raw candidates are pruned exactly:
    /// one that cannot beat the bound is not scored.
    struct Count;

    impl Scorer<Values> for Count {
        type Objective = InlierCount;

        fn score_raw(
            &mut self,
            problem: &Values,
            model: &f64,
            bound: Option<&Score<InlierCount>>,
            ws: &mut Workspace,
        ) -> Option<Score<InlierCount>> {
            let score = self.score_full(problem, model, ws);
            match bound {
                Some(bound) if !score.objective.beats(&bound.objective, Ties::Strict) => None,
                _ => Some(score),
            }
        }

        fn score_full(
            &mut self,
            problem: &Values,
            model: &f64,
            ws: &mut Workspace,
        ) -> Score<InlierCount> {
            let mut count = 0;
            for (keep, &x) in ws.mask.iter_mut().zip(&problem.values) {
                *keep = (x - model).abs() < 0.5;
                count += *keep as usize;
            }
            Score {
                objective: InlierCount(count),
                support: count,
            }
        }
    }

    /// Fixed draw budget that records what the engine told it.
    #[derive(Default)]
    struct Budget {
        max: usize,
        new_bests: Vec<(usize, usize)>,
        /// `(draws, improved, best_support)` of every `after_draw`.
        draws_seen: Vec<(usize, bool, usize)>,
    }

    impl Termination for Budget {
        fn done(&self, draws: usize) -> bool {
            draws >= self.max
        }

        fn on_new_best(&mut self, support: usize, draws: usize) {
            self.new_bests.push((support, draws));
        }

        fn after_draw(&mut self, draws: usize, improved: bool, best_support: usize) {
            self.draws_seen.push((draws, improved, best_support));
        }
    }

    /// Records hook order and offers one derived candidate per stage.
    #[derive(Default)]
    struct Recorder {
        log: Vec<&'static str>,
        derived: Option<f64>,
        accepted: Vec<bool>,
        /// Hooks that saw `ws.residuals_complete` set.
        complete_residuals_seen: usize,
    }

    impl Recorder {
        fn note_residuals<R>(&mut self, stage: &StageContext<'_, Values, Count, Budget, R>) {
            self.complete_residuals_seen += stage.ws.residuals_complete as usize;
        }
    }

    impl<R> Schedule<Values, Count, Budget, R> for Recorder {
        fn on_raw_accept(&mut self) {
            self.log.push("accept");
        }

        fn after_draw(&mut self, stage: &mut StageContext<'_, Values, Count, Budget, R>) {
            self.log.push("draw");
            self.note_residuals(stage);
        }

        fn after_sampling(&mut self, stage: &mut StageContext<'_, Values, Count, Budget, R>) {
            self.log.push("after_sampling");
            self.note_residuals(stage);
            if let Some(model) = self.derived {
                self.accepted
                    .push(stage.consider_derived(&model, Ties::Strict));
            }
        }

        fn final_fit(&mut self, stage: &mut StageContext<'_, Values, Count, Budget, R>) {
            self.log.push("final_fit");
            self.note_residuals(stage);
            if let Some(model) = self.derived {
                self.accepted
                    .push(stage.consider_derived(&model, Ties::AcceptTies));
            }
        }
    }

    struct RejectAll;

    /// Offers the same derived candidate after every draw.
    struct PolishEveryDraw(f64);

    impl<R> Schedule<Values, Count, Budget, R> for PolishEveryDraw {
        fn after_draw(&mut self, stage: &mut StageContext<'_, Values, Count, Budget, R>) {
            stage.consider_derived(&self.0, Ties::Strict);
        }
    }

    impl<P: Problem, R> Verifier<P, R> for RejectAll {
        fn verify(
            &mut self,
            _: &P,
            _: &P::Model,
            _: &VerifyContext,
            _: &mut Workspace,
            _: &mut R,
        ) -> bool {
            false
        }
    }

    /// Passes every candidate and records the support it was told about.
    struct RecordSupport<'a>(&'a mut Vec<usize>);

    impl<P: Problem, R> Verifier<P, R> for RecordSupport<'_> {
        fn verify(
            &mut self,
            _: &P,
            _: &P::Model,
            cx: &VerifyContext,
            _: &mut Workspace,
            _: &mut R,
        ) -> bool {
            self.0.push(cx.best_support);
            true
        }
    }

    /// Passes every candidate and claims to have written all residuals.
    struct PassComplete;

    impl<P: Problem, R> Verifier<P, R> for PassComplete {
        fn verify(
            &mut self,
            _: &P,
            _: &P::Model,
            _: &VerifyContext,
            ws: &mut Workspace,
            _: &mut R,
        ) -> bool {
            ws.residuals_complete = true;
            true
        }
    }

    /// Writes every residual by index, as SPRT does, and passes.
    struct WriteAllResiduals;

    impl<R> Verifier<Values, R> for WriteAllResiduals {
        const USES_RESIDUALS: bool = true;

        fn verify(
            &mut self,
            problem: &Values,
            model: &f64,
            _: &VerifyContext,
            ws: &mut Workspace,
            _: &mut R,
        ) -> bool {
            for (index, &x) in problem.values.iter().enumerate() {
                ws.residuals[index] = (x - model).abs();
            }
            ws.residuals_complete = true;
            true
        }
    }

    fn run_values<V: Verifier<Values, StdRng>>(
        problem: &mut Values,
        verifier: V,
        max: usize,
        derived: Option<f64>,
    ) -> (usize, Incumbent<f64, InlierCount>, Budget, Recorder) {
        let schedule = Recorder {
            derived,
            ..Default::default()
        };
        run_schedule(problem, verifier, schedule, max)
    }

    /// Run `max` draws with `verifier` and `schedule`.
    fn run_schedule<V, S>(
        problem: &mut Values,
        verifier: V,
        schedule: S,
        max: usize,
    ) -> (usize, Incumbent<f64, InlierCount>, Budget, S)
    where
        V: Verifier<Values, StdRng>,
        S: Schedule<Values, Count, Budget, StdRng>,
    {
        let n = problem.num_observations();
        let mut parts = Components {
            sampler: UniformDraw,
            verifier,
            scorer: Count,
            schedule,
            termination: Budget {
                max,
                ..Default::default()
            },
        };
        let mut best = Incumbent::new(vec![false; n]);
        let mut ws = Workspace::new(vec![false; n]);
        let draws = run(
            problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        (draws, best, parts.termination, parts.schedule)
    }

    #[test]
    fn rejected_samples_count_toward_the_hard_cap() {
        let mut problem = Values::new(vec![0.0, 0.1, 5.0]);
        problem.reject_samples = true;
        let (draws, best, budget, schedule) = run_values(&mut problem, NoVerifier, 37, None);
        assert_eq!(draws, 37);
        assert_eq!(problem.fits, 0);
        assert!(best.model.is_none());
        // Rejected samples skip the per-draw hooks.
        assert!(budget.draws_seen.is_empty());
        assert_eq!(schedule.log, ["after_sampling", "final_fit"]);
    }

    #[test]
    fn rootless_draws_count_toward_the_hard_cap() {
        let mut problem = Values::new(vec![0.0, 0.1, 5.0]);
        problem.fit_nothing = true;
        let (draws, best, budget, _) = run_values(&mut problem, NoVerifier, 23, None);
        assert_eq!(draws, 23);
        assert_eq!(problem.fits, 23);
        assert!(best.model.is_none());
        assert_eq!(budget.draws_seen.len(), 23);
        assert!(budget.draws_seen.iter().all(|&(_, improved, _)| !improved));
    }

    #[test]
    fn strict_raw_acceptance_and_hook_order() {
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let (draws, best, budget, schedule) = run_values(&mut problem, NoVerifier, 12, None);
        assert_eq!(draws, 12);
        // Any of the first three values explains all three: support 3.
        assert_eq!(best.score.support, 3);
        assert_eq!(best.inliers, [true, true, true, false]);
        // Only strict improvements are new bests, so supports increase.
        assert!(budget.new_bests.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(schedule.log.iter().filter(|&&e| e == "draw").count(), 12);
        assert_eq!(
            schedule.log.iter().filter(|&&e| e == "accept").count(),
            budget.new_bests.len()
        );
        assert_eq!(
            schedule.log[schedule.log.len() - 2..],
            ["after_sampling", "final_fit"]
        );
    }

    #[test]
    fn verifier_rejections_are_never_scored() {
        let mut problem = Values::new(vec![0.0, 0.1, 0.2]);
        let (draws, best, budget, _) = run_values(&mut problem, RejectAll, 9, None);
        assert_eq!(draws, 9);
        assert!(best.model.is_none());
        assert!(budget.new_bests.is_empty());
    }

    #[test]
    fn schedules_never_see_a_raw_candidates_residuals_flag() {
        // The verifier marks every raw candidate's residuals complete; a
        // schedule that scored a derived candidate with `score_raw` must not
        // inherit that flag.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let (_, best, _, schedule) = run_values(&mut problem, PassComplete, 6, Some(0.1));
        assert!(best.model.is_some());
        assert_eq!(schedule.log.iter().filter(|&&e| e == "draw").count(), 6);
        assert_eq!(schedule.complete_residuals_seen, 0);
    }

    #[test]
    fn derived_candidates_bypass_the_verifier_and_follow_their_tie_rule() {
        // Every raw candidate is rejected; the derived one at 0.1 explains
        // the first three values. `after_sampling` offers it under Strict
        // (it beats the empty incumbent), `final_fit` again under AcceptTies
        // (it ties itself, so it is accepted again).
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let (_, best, budget, schedule) = run_values(&mut problem, RejectAll, 5, Some(0.1));
        assert_eq!(schedule.accepted, [true, true]);
        assert_eq!(best.model, Some(0.1));
        assert_eq!(best.score.support, 3);
        assert_eq!(budget.new_bests, [(3, 5), (3, 5)]);
    }

    /// Run `verifier` with [`Count`] for three draws and return the
    /// workspace.
    fn workspace_after<V: Verifier<Values, StdRng>>(verifier: V) -> Workspace {
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let mut parts = Components {
            sampler: UniformDraw,
            verifier,
            scorer: Count,
            schedule: NoSchedule,
            termination: Budget {
                max: 3,
                ..Default::default()
            },
        };
        let mut best = Incumbent::new(vec![false; 4]);
        let mut ws = Workspace::new(vec![false; 4]);
        run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        ws
    }

    #[test]
    fn residuals_are_allocated_only_for_components_that_use_them() {
        assert!(workspace_after(NoVerifier).residuals.is_empty());
        assert_eq!(workspace_after(WriteAllResiduals).residuals.len(), 4);
    }

    #[test]
    fn termination_sees_what_a_per_draw_schedule_gained() {
        // Every raw candidate is rejected; the schedule's derived 0.1 explains
        // three values and replaces the empty incumbent on the first draw.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: RejectAll,
            scorer: Count,
            schedule: PolishEveryDraw(0.1),
            termination: Budget {
                max: 3,
                ..Default::default()
            },
        };
        let mut best = Incumbent::new(vec![false; 4]);
        let mut ws = Workspace::new(vec![false; 4]);
        run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        assert_eq!(
            parts.termination.draws_seen,
            [(1, true, 3), (2, false, 3), (3, false, 3)]
        );
    }

    /// Records the draws it ran at and offers `model` each time.
    #[derive(Default)]
    struct PolishTo {
        model: f64,
        calls: Vec<usize>,
        /// `(seed, seed support, incumbent support)` of every call.
        seeds: Vec<(f64, usize, usize)>,
    }

    impl<R> LocalOptimizer<Values, Count, Budget, R> for PolishTo {
        fn optimize(
            &mut self,
            stage: &mut StageContext<'_, Values, Count, Budget, R>,
            seed: &f64,
            seed_score: Score<InlierCount>,
        ) {
            assert!(stage.best.model.is_some(), "optimized an empty incumbent");
            self.calls.push(stage.draws);
            self.seeds
                .push((*seed, seed_score.support, stage.best.score.support));
            stage.consider_derived(&self.model, Ties::Strict);
        }
    }

    /// Counts its calls, as a degeneracy step or a final fit.
    #[derive(Default)]
    struct Calls(usize);

    impl<R> Degeneracy<Values, Count, Budget, R> for Calls {
        fn recover(&mut self, _stage: &mut StageContext<'_, Values, Count, Budget, R>) {
            self.0 += 1;
        }
    }

    impl<R> FinalFit<Values, Count, Budget, R> for Calls {
        fn fit(&mut self, _stage: &mut StageContext<'_, Values, Count, Budget, R>) {
            self.0 += 1;
        }
    }

    /// Run `max` draws of `problem` with `verifier` and LO by `lo` on every
    /// new raw best. Returns the incumbent, the termination record, the
    /// optimizer, and how often the degeneracy step and the final fit ran.
    fn run_lo_on<V: Verifier<Values, StdRng>>(
        problem: &mut Values,
        verifier: V,
        lo: PolishTo,
        max: usize,
    ) -> (
        Incumbent<f64, InlierCount>,
        Budget,
        PolishTo,
        (usize, usize),
    ) {
        let stages = Stages {
            trigger: OnNewRawBest::default(),
            lo,
            degeneracy: Calls::default(),
            final_fit: Calls::default(),
        };
        let (_, best, budget, stages) = run_schedule(problem, verifier, stages, max);
        let calls = (stages.degeneracy.0, stages.final_fit.0);
        (best, budget, stages.lo, calls)
    }

    /// [`run_lo_on`] for a problem over `values`.
    fn run_lo<V: Verifier<Values, StdRng>>(
        values: Vec<f64>,
        verifier: V,
        lo: PolishTo,
        max: usize,
    ) -> (
        Incumbent<f64, InlierCount>,
        Budget,
        PolishTo,
        (usize, usize),
    ) {
        run_lo_on(&mut Values::new(values), verifier, lo, max)
    }

    #[test]
    fn lo_polishes_a_new_best_before_termination_sees_the_draw() {
        // No two values are within 0.5 of each other, so every raw model has
        // support 1; the polished 0.3 explains 0.0 and 0.6.
        let (best, budget, lo, calls) = run_lo(
            vec![0.0, 0.6, 1.2, 5.0],
            NoVerifier,
            PolishTo {
                model: 0.3,
                ..Default::default()
            },
            12,
        );
        // The first draw's model becomes the incumbent and is polished; no
        // later raw model beats the polished one, so LO never runs again.
        assert_eq!(lo.calls, [1]);
        assert_eq!(best.model, Some(0.3));
        assert_eq!(best.inliers, [true, true, false, false]);
        assert_eq!(budget.new_bests, [(1, 1), (2, 1)]);
        // Termination saw the polished support on the draw that found it.
        assert_eq!(budget.draws_seen[0], (1, true, 2));
        assert!(budget.draws_seen[1..]
            .iter()
            .all(|&(_, improved, support)| !improved && support == 2));
        // The degeneracy step and the final fit each ran once.
        assert_eq!(calls, (1, 1));
    }

    #[test]
    fn lo_runs_once_on_every_draw_with_a_new_raw_best() {
        // The polished model explains nothing, so every new best is raw.
        let (_, budget, lo, _) = run_lo(
            vec![0.0, 0.1, 0.2, 5.0, 5.1, 9.0],
            NoVerifier,
            PolishTo {
                model: 100.0,
                ..Default::default()
            },
            30,
        );
        let mut raw_best_draws: Vec<usize> = budget.new_bests.iter().map(|&(_, d)| d).collect();
        raw_best_draws.dedup();
        assert!(raw_best_draws.len() > 1, "the run needs several raw bests");
        assert_eq!(lo.calls, raw_best_draws);
    }

    #[test]
    fn lo_polishes_a_raw_best_that_loses_to_the_polished_incumbent() {
        // Raw models explain one value, except 20.0 and 20.1, which explain
        // two; the polished 0.4 explains 0.0 and 0.8. Once a one-value model
        // is polished, a two-value raw model beats every earlier raw model
        // but only ties the polished incumbent: it is polished all the same,
        // and does not replace the incumbent. `Count` prunes against the
        // bound it is given, so this also needs the raw best as that bound.
        let mut supports = Vec::new();
        let (best, _, lo, _) = run_lo(
            vec![0.0, 0.8, 3.0, 5.0, 7.0, 9.0, 20.0, 20.1],
            RecordSupport(&mut supports),
            PolishTo {
                model: 0.4,
                ..Default::default()
            },
            40,
        );
        assert_eq!(lo.seeds.len(), 2, "seeds: {:?}", lo.seeds);
        assert_eq!(lo.seeds[0].1, 1);
        let (seed, seed_support, best_support) = lo.seeds[1];
        assert!(seed == 20.0 || seed == 20.1);
        assert_eq!((seed_support, best_support), (2, 2));
        assert_eq!(best.model, Some(0.4));
        // The verifier, too, is told the raw best's support: 1 on the second
        // draw, although the polished incumbent already explains 2.
        assert_eq!(supports[..2], [0, 1]);
    }

    #[test]
    fn lo_polishes_the_last_raw_best_of_a_draw() {
        // Each draw proposes its sampled value (support 1), then 20.3, which
        // explains 20.0 and 20.6. The first draw's raw best is thus 20.3, and
        // later draws never beat it.
        let mut problem = Values::new(vec![0.0, 3.0, 5.0, 7.0, 20.0, 20.6]);
        problem.extra = Some(20.3);
        let lo = PolishTo {
            model: 100.0,
            ..Default::default()
        };
        let (_, _, lo, _) = run_lo_on(&mut problem, NoVerifier, lo, 5);
        assert_eq!(lo.seeds, [(20.3, 2, 2)]);
    }

    #[test]
    fn lo_never_runs_without_a_raw_best() {
        // Every raw candidate is rejected, so none becomes the incumbent.
        let (best, _, lo, _) = run_lo(
            vec![0.0, 0.1, 0.2],
            RejectAll,
            PolishTo {
                model: 0.1,
                ..Default::default()
            },
            9,
        );
        assert!(lo.calls.is_empty());
        assert!(best.model.is_none());
    }
}
