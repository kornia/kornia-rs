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
//!     schedule.after_draw; termination.after_draw          LO of a new raw best
//! schedule.after_sampling                                  pending LO → DEGENSAC
//! schedule.final_fit                                       non-minimal refits
//! ```
//!
//! Components are generic parameters, so each preset monomorphizes its own
//! loop with no per-candidate dispatch; a preset with optional SPRT builds one
//! loop per verifier through [`Components::with_verifier`]. Derived candidates
//! (local optimization, repairs, final fits) never pass the verifier;
//! schedules offer them through [`StageContext::consider_derived`], which
//! scores them exhaustively and replaces the incumbent through
//! [`Incumbent::consider`] under an explicit [`Ties`] rule, or through
//! [`StageContext::consider_polish`], which installs a polished model only if
//! it preserves or increases inlier support, or, for a final refit of the
//! winner, through [`StageContext::install_refit`], which installs it whenever
//! it keeps a minimum support. Either way a returned model always comes with
//! its own mask and score.
//!
//! [`LoOnNewBest`] is the local-optimization stage of LO-RANSAC. It sets
//! [`Schedule::TRACKS_RAW_BEST`], so the loop keeps the best *raw* score apart
//! from the incumbent, which may be polished: a raw candidate is compared with
//! the best raw score (and pruned against it), and one that beats it is the
//! seed a [`LocalOptimizer`] polishes. Polished models are compared with the
//! polished incumbent, and the adaptive cap tightens with the incumbent's
//! support. Local optimization waits for a minimum number of draws; a seed
//! found earlier is polished at the first draw past it, or once sampling
//! stops.
//!
//! Every public RANSAC entry point in `kornia-3d` (the generic driver,
//! two-view F/E/H presets, and PnP presets) runs through this engine and
//! shares [`AdaptiveCap`] and [`TerminationReason`].

pub(crate) mod bansac;
pub(crate) mod draft;
pub(crate) mod lo;
pub(crate) mod plan;
pub(crate) mod prosac;
mod score;
mod sprt;
mod termination;

pub(crate) use score::{
    CountThenResidual, Incumbent, InlierCount, MaxScore, Objective, Score, Ties,
};
pub(crate) use sprt::SprtVerifier;
#[cfg(test)]
pub(crate) use termination::adaptive_max_iters;
pub(crate) use termination::AdaptiveCap;
pub use termination::TerminationReason;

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

/// Draws minimal samples, optionally learning from what each draw produced.
pub(crate) trait MinimalSampler<R> {
    /// Whether [`run`] reports draws back through [`Self::observe_candidate`]
    /// and [`Self::end_draw`]. When false the hooks compile away.
    const OBSERVES: bool = false;

    /// Fill `out` with `out.len()` distinct indices in `0..population`.
    fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]);

    /// Whether raw candidates must be scored without a pruning bound, so that
    /// every candidate's mask reaches [`Self::observe_candidate`]. Read once
    /// per run, and only when [`Self::OBSERVES`] is set.
    #[inline]
    fn needs_exhaustive_scores(&self) -> bool {
        false
    }

    /// A raw candidate of the current draw was scored in full: `mask` is its
    /// inlier mask and `support` its inlier count. `record` is whether it
    /// beats, under [`Ties::Strict`], the best raw score so far (or the
    /// incumbent, for schedules that do not track raw bests): the comparison
    /// [`run`] itself makes, against the stored worst objective before any
    /// model exists.
    #[inline]
    fn observe_candidate(&mut self, _mask: &[bool], _support: usize, _record: bool) {}

    /// The current draw, whose sample passed [`Problem::check_sample`], is
    /// complete, including its [`Schedule::after_draw`] hook. `best` is the
    /// incumbent's mask and support, or `None` while no model exists.
    #[inline]
    fn end_draw(&mut self, _best: Option<(&[bool], usize)>) {}

    /// Whether the sampler asks [`run`] to stop after the current draw. The
    /// termination policy wins: [`run`] honours the request only when the
    /// policy would not stop anyway and [`Termination::allows_sampler_stop`].
    #[inline]
    fn converged(&self) -> bool {
        false
    }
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

/// Uniform without-replacement sampler over all observations (`valid_indices`
/// is `None`), or over the subset of finite / validly-undistorted observations
/// when some observations cannot form valid minimal samples.
pub(crate) struct ValidIndexSampler {
    /// The sampleable observations, or `None` for all of them.
    pub valid_indices: Option<Vec<usize>>,
}

impl<R: Rng> MinimalSampler<R> for ValidIndexSampler {
    #[inline]
    fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]) {
        match &self.valid_indices {
            None => crate::ransac::sample_distinct_indices(rng, population, out),
            Some(indices) => {
                crate::ransac::sample_distinct_indices(rng, indices.len(), out);
                for slot in out.iter_mut() {
                    *slot = indices[*slot];
                }
            }
        }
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
    /// schedule tracks raw bests apart ([`Schedule::TRACKS_RAW_BEST`]).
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

    /// Score a raw minimal candidate (or a local-optimization candidate) into
    /// [`Workspace::mask`].
    ///
    /// `bound` is a score the candidate must beat: the incumbent's once a
    /// model exists, or a local-optimization chain's, which never exceeds the
    /// incumbent's. The scorer may return `None` only when the candidate
    /// provably cannot beat it under [`Ties::Strict`]; the mask is then
    /// unspecified. The default scores exhaustively.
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

    /// Why the loop stopped after `draws` draws.
    #[inline]
    fn reason(&self, _draws: usize) -> TerminationReason {
        TerminationReason::MaxIterations
    }

    /// Whether a sampler may stop the loop early
    /// ([`MinimalSampler::converged`]).
    #[inline]
    fn allows_sampler_stop(&self) -> bool {
        true
    }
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

    /// A raw minimal candidate beat the best raw score so far; `mask` is its
    /// inlier mask. Called only when [`Self::TRACKS_RAW_BEST`] is set, before
    /// the candidate is offered to the incumbent.
    #[inline]
    fn on_raw_best(&mut self, _model: &P::Model, _score: &Score<Sc::Objective>, _mask: &[bool]) {}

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

/// Plain RANSAC: no local optimization and no final fit.
pub(crate) struct NoSchedule;

impl<P: Problem, Sc: Scorer<P>, T, R> Schedule<P, Sc, T, R> for NoSchedule {}

/// A raw seed for local optimization: model, score and retained inlier mask.
pub(crate) struct Seed<M, O> {
    /// The raw minimal model.
    pub model: M,
    /// Its score at the run's threshold.
    pub score: Score<O>,
    /// Its inlier mask at the run's threshold. Empty when the local optimizer
    /// does not request it.
    pub mask: Vec<bool>,
}

/// Polishes a raw seed model: the local optimization step of LO-RANSAC.
///
/// An optimizer starts from the seed and offers the models it derives to the
/// incumbent through [`StageContext::offer_derived`] (or
/// [`StageContext::consider_derived`]). A polished model therefore replaces
/// the incumbent only if it beats the incumbent, and every replacement
/// reaches the termination policy.
pub(crate) trait LocalOptimizer<P: Problem, Sc: Scorer<P>, T, R> {
    /// Whether optimization needs the raw seed's inlier mask.
    ///
    /// Most optimizers rescore their seed to form their own subset, so copying
    /// the full mask on every raw best would be unnecessary memory traffic.
    const RETAINS_SEED_MASK: bool = false;

    /// Polish `seed`. The seed has already been offered to `stage.best`,
    /// which therefore holds a model at least as good.
    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, P, Sc, T, R>,
        seed: &Seed<P::Model, Sc::Objective>,
    );
}

/// Local optimization of every new best raw minimal model (LO-RANSAC).
///
/// Raw and polished models are ranked apart ([`Schedule::TRACKS_RAW_BEST`]):
/// a raw candidate that beats the best raw score so far becomes the seed,
/// and `lo` polishes the draw's last seed once, after every candidate of the
/// draw is scored and before the termination policy sees the draw. A seed is
/// polished only if its support exceeds that of every seed polished before
/// (Lebeda et al., "Fixing the Locally Optimized RANSAC", BMVC 2012, Alg. 1:
/// a new maximum of support): a raw best that only wins a residual tie-break
/// would rerun LO from the same inliers, which on an easy scene happens on
/// nearly every draw after `start`. The
/// polished models compete with the polished incumbent, so the adaptive cap
/// tightens with the polished support, while a later raw candidate only has
/// to beat the earlier raw ones to be polished in turn (adapted from
/// PoseLib's `ransac_impl.h`, which keeps the best minimal score apart).
///
/// No local optimization runs before draw `start`: a seed found earlier
/// waits, and is replaced by any later raw best with more support than the
/// last polished seed, until the first draw at or after `start`. A seed still waiting when sampling stops is polished then,
/// before `inner`'s own post-sampling hook.
///
/// `inner` keeps its own hooks and runs after the optimizer on each draw.
pub(crate) struct LoOnNewBest<L, M, O, S> {
    lo: L,
    inner: S,
    start: usize,
    /// The latest raw best not yet polished.
    seed: Option<Seed<M, O>>,
    /// Largest support of a seed polished so far.
    polished_support: usize,
    /// Spare mask buffer, so seeds do not allocate per raw best.
    spare: Vec<bool>,
}

impl<L, M, O, S> LoOnNewBest<L, M, O, S> {
    /// Run `lo` on each new raw best from draw `start` on, and `inner` as
    /// usual.
    pub(crate) fn new(lo: L, inner: S, start: usize) -> Self {
        Self {
            lo,
            inner,
            start,
            seed: None,
            polished_support: 0,
            spare: Vec::new(),
        }
    }

    /// The wrapped schedule.
    pub(crate) fn inner(&self) -> &S {
        &self.inner
    }

    fn polish<P, Sc, T, R>(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>)
    where
        P: Problem<Model = M>,
        Sc: Scorer<P, Objective = O>,
        L: LocalOptimizer<P, Sc, T, R>,
    {
        if let Some(seed) = self.seed.take() {
            self.polished_support = seed.score.support;
            self.lo.optimize(stage, &seed);
            self.spare = seed.mask;
        }
    }
}

impl<P, Sc, T, R, L, S> Schedule<P, Sc, T, R> for LoOnNewBest<L, P::Model, Sc::Objective, S>
where
    P: Problem,
    Sc: Scorer<P>,
    L: LocalOptimizer<P, Sc, T, R>,
    S: Schedule<P, Sc, T, R>,
{
    const TRACKS_RAW_BEST: bool = true;

    #[inline]
    fn on_raw_best(&mut self, model: &P::Model, score: &Score<Sc::Objective>, mask: &[bool]) {
        // A seed needs more support than the last polished one. A better raw
        // model without it leaves a waiting seed in place: under a consensus
        // whose score is not monotone in support, a later root of the same
        // draw can outscore the seed with fewer inliers.
        if score.support <= self.polished_support {
            self.inner.on_raw_best(model, score, mask);
            return;
        }
        let mut seed_mask = match self.seed.take() {
            Some(old) => old.mask,
            None => std::mem::take(&mut self.spare),
        };
        seed_mask.clear();
        if L::RETAINS_SEED_MASK {
            seed_mask.extend_from_slice(mask);
        }
        self.seed = Some(Seed {
            model: model.clone(),
            score: *score,
            mask: seed_mask,
        });
        self.inner.on_raw_best(model, score, mask);
    }

    #[inline]
    fn on_raw_accept(&mut self) {
        self.inner.on_raw_accept();
    }

    #[inline]
    fn after_draw(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        // Once per draw, however many of its roots beat the raw best: the
        // last of them is the draw's best.
        if stage.draws >= self.start {
            self.polish(stage);
        }
        self.inner.after_draw(stage);
    }

    #[inline]
    fn after_sampling(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.polish(stage);
        self.inner.after_sampling(stage);
    }

    #[inline]
    fn final_fit(&mut self, stage: &mut StageContext<'_, P, Sc, T, R>) {
        self.inner.final_fit(stage);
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

    /// Score a polished candidate exhaustively and install it (with its own
    /// mask and score) only if it preserves or increases inlier support
    /// relative to the current incumbent.
    pub(crate) fn consider_polish(&mut self, model: &P::Model) -> bool {
        let installed = self.install_refit(model, self.best.score.support);
        if installed {
            self.termination
                .on_new_best(self.best.score.support, self.draws);
        }
        installed
    }

    /// Install `model`, a final refit of the incumbent, with its own score
    /// and mask if it keeps at least `min_support` inliers, whether or not it
    /// scores better than the incumbent.
    ///
    /// Returns whether it was installed.
    pub(crate) fn install_refit(&mut self, model: &P::Model, min_support: usize) -> bool {
        let score = self.score_derived(model);
        if score.support < min_support {
            return false;
        }
        self.best.install(model, score, &mut self.ws.mask);
        self.improved = true;
        true
    }
}

/// Run the staged loop and return `(draws, termination_reason)`.
///
/// `termination_reason` is captured immediately when the sampling loop exits,
/// before post-sampling hooks (`after_sampling` / `final_fit`) can update the
/// incumbent or notify termination. `best` is the initial (normally empty)
/// incumbent and receives the result; `ws` holds the scratch buffers the
/// components expect.
pub(crate) fn run<P, S, V, Sc, Sch, T, R>(
    problem: &mut P,
    parts: &mut Components<S, V, Sc, Sch, T>,
    best: &mut Incumbent<P::Model, Sc::Objective>,
    ws: &mut Workspace,
    rng: &mut R,
) -> (usize, TerminationReason)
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
    // Without a pruning bound every raw candidate is scored in full, for a
    // sampler that learns from every draw or for the draft `exhaustive`
    // control. Scores and masks are exact either way, so results do not
    // change.
    let exhaustive =
        (S::OBSERVES && parts.sampler.needs_exhaustive_scores()) || draft::draft_flags().exhaustive;
    let mut stopped_by_sampler = false;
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
            let bound = if exhaustive {
                None
            } else if Sch::TRACKS_RAW_BEST {
                any_raw.then_some(&raw_best)
            } else {
                best.bound()
            };
            let Some(score) = parts.scorer.score_raw(problem, model, bound, ws) else {
                continue;
            };
            if S::OBSERVES {
                // The same strict comparison as below, before `consider`
                // swaps the mask away.
                let record = if Sch::TRACKS_RAW_BEST {
                    score.objective.beats(&raw_best.objective, Ties::Strict)
                } else {
                    score.objective.beats(&best.score.objective, Ties::Strict)
                };
                parts
                    .sampler
                    .observe_candidate(&ws.mask, score.support, record);
            }
            if Sch::TRACKS_RAW_BEST {
                // The incumbent is at least as good as every raw best, so a
                // candidate that loses to the raw best cannot replace it.
                if !score.objective.beats(&raw_best.objective, Ties::Strict) {
                    continue;
                }
                raw_best = score;
                any_raw = true;
                parts.schedule.on_raw_best(model, &score, &ws.mask);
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
        if S::OBSERVES {
            parts.sampler.end_draw(
                best.model
                    .is_some()
                    .then_some((best.inliers.as_slice(), best.score.support)),
            );
            if !parts.termination.done(draws)
                && parts.termination.allows_sampler_stop()
                && parts.sampler.converged()
            {
                stopped_by_sampler = true;
                break;
            }
        }
    }

    // Capture why the sampling loop stopped before post-sampling refinement
    // can touch `termination` via `consider_derived` / `consider_polish`.
    let reason = if stopped_by_sampler {
        TerminationReason::SamplerConverged
    } else {
        parts.termination.reason(draws)
    };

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
    (draws, reason)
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
        /// Offsets of the candidates of one draw from the drawn value; the
        /// default is the single offset 0.
        roots: Vec<f64>,
        candidates: Vec<f64>,
    }

    impl Values {
        fn new(values: Vec<f64>) -> Self {
            Self {
                values,
                reject_samples: false,
                fit_nothing: false,
                fits: 0,
                roots: vec![0.0],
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
                let value = self.values[sample[0]];
                self.candidates
                    .extend(self.roots.iter().map(|offset| value + offset));
            }
        }

        fn candidates(&self) -> &[f64] {
            &self.candidates
        }
    }

    /// Strict `|x - m| < 0.5` inlier count.
    struct Count;

    impl Scorer<Values> for Count {
        type Objective = InlierCount;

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
        /// Refuse a sampler's request to stop.
        veto_sampler_stop: bool,
    }

    impl Termination for Budget {
        fn done(&self, draws: usize) -> bool {
            draws >= self.max
        }

        fn allows_sampler_stop(&self) -> bool {
            !self.veto_sampler_stop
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
        fn note_residuals<T, R>(&mut self, stage: &StageContext<'_, Values, Count, T, R>) {
            self.complete_residuals_seen += stage.ws.residuals_complete as usize;
        }
    }

    impl<T: Termination, R> Schedule<Values, Count, T, R> for Recorder {
        fn on_raw_accept(&mut self) {
            self.log.push("accept");
        }

        fn after_draw(&mut self, stage: &mut StageContext<'_, Values, Count, T, R>) {
            self.log.push("draw");
            self.note_residuals(stage);
        }

        fn after_sampling(&mut self, stage: &mut StageContext<'_, Values, Count, T, R>) {
            self.log.push("after_sampling");
            self.note_residuals(stage);
            if let Some(model) = self.derived {
                self.accepted
                    .push(stage.consider_derived(&model, Ties::Strict));
            }
        }

        fn final_fit(&mut self, stage: &mut StageContext<'_, Values, Count, T, R>) {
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
        let (draws, _) = run(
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

    #[test]
    fn stagnation_reason_is_preserved_after_post_sampling_refit() {
        // Sampling rejects all raw candidates and stagnates after 5 draws;
        // `final_fit` then improves the incumbent via `consider_derived`.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: RejectAll,
            scorer: Count,
            schedule: Recorder {
                derived: Some(0.1),
                ..Default::default()
            },
            termination: AdaptiveCap::new(100, 4, 1, 0.99).with_stagnation(5),
        };
        let mut best = Incumbent::new(vec![false; 4]);
        let mut ws = Workspace::new(vec![false; 4]);
        let (draws, reason) = run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        assert_eq!(draws, 5);
        assert_eq!(best.score.support, 3);
        assert_eq!(reason, TerminationReason::Stagnation);
    }

    #[test]
    fn max_iterations_reason_is_preserved_when_final_fit_reaches_full_support() {
        // Sampling rejects all raw candidates and exhausts `max_draws = 4`;
        // `final_fit` then finds a model matching all 3 observations.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2]);
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: RejectAll,
            scorer: Count,
            schedule: Recorder {
                derived: Some(0.1),
                ..Default::default()
            },
            termination: AdaptiveCap::new(4, 3, 1, 0.99),
        };
        let mut best = Incumbent::new(vec![false; 3]);
        let mut ws = Workspace::new(vec![false; 3]);
        let (draws, reason) = run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        assert_eq!(draws, 4);
        assert_eq!(best.score.support, 3);
        assert_eq!(reason, TerminationReason::MaxIterations);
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
            seed: &Seed<f64, InlierCount>,
        ) {
            assert!(stage.best.model.is_some(), "optimized an empty incumbent");
            assert!(seed.mask.is_empty());
            self.calls.push(stage.draws);
            self.seeds
                .push((seed.model, seed.score.support, stage.best.score.support));
            stage.consider_derived(&self.model, Ties::Strict);
        }
    }

    struct RetainMask;

    impl<R> LocalOptimizer<Values, Count, Budget, R> for RetainMask {
        const RETAINS_SEED_MASK: bool = true;

        fn optimize(
            &mut self,
            _stage: &mut StageContext<'_, Values, Count, Budget, R>,
            seed: &Seed<f64, InlierCount>,
        ) {
            assert!(!seed.mask.is_empty());
        }
    }

    /// Run `max` draws with `verifier`, LO by `lo` from draw `start`, and
    /// [`Recorder`] inside.
    fn run_lo<V: Verifier<Values, StdRng>>(
        values: Vec<f64>,
        verifier: V,
        lo: PolishTo,
        max: usize,
        start: usize,
    ) -> (Incumbent<f64, InlierCount>, Budget, PolishTo, Recorder) {
        let schedule = LoOnNewBest::new(lo, Recorder::default(), start);
        let (_, best, budget, schedule) =
            run_schedule(&mut Values::new(values), verifier, schedule, max);
        let LoOnNewBest { lo, inner, .. } = schedule;
        (best, budget, lo, inner)
    }

    #[test]
    fn lo_polishes_a_new_best_before_termination_sees_the_draw() {
        // No two values are within 0.5 of each other, so every raw model has
        // support 1; the polished 0.3 explains 0.0 and 0.6.
        let (best, budget, lo, inner) = run_lo(
            vec![0.0, 0.6, 1.2, 5.0],
            NoVerifier,
            PolishTo {
                model: 0.3,
                ..Default::default()
            },
            12,
            1,
        );
        // The first draw's model becomes the incumbent and is polished; no
        // later raw model beats the earlier raw one, so LO never runs again.
        assert_eq!(lo.calls, [1]);
        assert_eq!(best.model, Some(0.3));
        assert_eq!(best.inliers, [true, true, false, false]);
        assert_eq!(budget.new_bests, [(1, 1), (2, 1)]);
        // Termination saw the polished support on the draw that found it.
        assert_eq!(budget.draws_seen[0], (1, true, 2));
        assert!(budget.draws_seen[1..]
            .iter()
            .all(|&(_, improved, support)| !improved && support == 2));
        // The inner schedule kept all of its hooks.
        assert_eq!(inner.log.iter().filter(|&&e| e == "accept").count(), 1);
        assert_eq!(inner.log.iter().filter(|&&e| e == "draw").count(), 12);
        assert_eq!(
            inner.log[inner.log.len() - 2..],
            ["after_sampling", "final_fit"]
        );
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
            1,
        );
        let mut raw_best_draws: Vec<usize> = budget.new_bests.iter().map(|&(_, d)| d).collect();
        raw_best_draws.dedup();
        assert!(raw_best_draws.len() > 1, "the run needs several raw bests");
        assert_eq!(lo.calls, raw_best_draws);
    }

    /// [`Count`] with the summed absolute residual of the inliers as the
    /// tie-break.
    struct CountThenSum;

    impl Scorer<Values> for CountThenSum {
        type Objective = CountThenResidual;

        fn score_full(
            &mut self,
            problem: &Values,
            model: &f64,
            ws: &mut Workspace,
        ) -> Score<CountThenResidual> {
            let (mut count, mut residual) = (0, 0.0);
            for (keep, &x) in ws.mask.iter_mut().zip(&problem.values) {
                *keep = (x - model).abs() < 0.5;
                count += *keep as usize;
                residual += if *keep { (x - model).abs() } else { 0.0 };
            }
            Score {
                objective: CountThenResidual { count, residual },
                support: count,
            }
        }
    }

    /// Records the draw of every polish and offers nothing.
    #[derive(Default)]
    struct LogDraws(Vec<usize>);

    impl<R> LocalOptimizer<Values, CountThenSum, Budget, R> for LogDraws {
        fn optimize(
            &mut self,
            stage: &mut StageContext<'_, Values, CountThenSum, Budget, R>,
            _seed: &Seed<f64, CountThenResidual>,
        ) {
            self.0.push(stage.draws);
        }
    }

    #[test]
    fn lo_skips_a_raw_best_that_only_wins_the_residual_tie_break() {
        // 0.0, 0.1 and 0.2 each explain all three of the first values; 0.1
        // has the smallest residual sum, so it can be a raw best after
        // another of them without more support. 5.0 alone has support 1.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: NoVerifier,
            scorer: CountThenSum,
            schedule: LoOnNewBest::new(LogDraws::default(), NoSchedule, 1),
            termination: Budget {
                max: 40,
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
        assert_eq!(best.model, Some(0.1));
        let supports: Vec<usize> = parts.termination.new_bests.iter().map(|b| b.0).collect();
        let first_full =
            parts.termination.new_bests[supports.iter().position(|&s| s == 3).unwrap()].1;
        assert!(
            parts
                .termination
                .new_bests
                .iter()
                .filter(|b| b.0 == 3)
                .count()
                > 1,
            "the run needs a tie-break raw best: {:?}",
            parts.termination.new_bests
        );
        // One polish per support increase: never again after the first
        // three-inlier model.
        let LoOnNewBest { lo, .. } = parts.schedule;
        assert_eq!(lo.0.last(), Some(&first_full), "{:?}", lo.0);
        assert!(lo.0.len() <= 2, "{:?}", lo.0);
    }

    /// A consensus whose score is not monotone in support (the generic
    /// driver accepts any) can rank a raw model with fewer inliers above one
    /// with more, within one draw's roots. The later raw best must not take
    /// the waiting seed's place when its support does not exceed that of
    /// the last polished seed.
    #[test]
    fn a_waiting_seed_keeps_its_place_against_a_raw_best_with_too_little_support() {
        let mut schedule = LoOnNewBest::new(RetainMask, NoSchedule, 1);
        schedule.polished_support = 10;
        let mut raw_best = |model: f64, support: usize| {
            let score = Score {
                objective: InlierCount(support),
                support,
            };
            let mask: Vec<bool> = (0..20).map(|i| i < support).collect();
            <LoOnNewBest<RetainMask, f64, InlierCount, NoSchedule> as Schedule<
                Values,
                Count,
                Budget,
                StdRng,
            >>::on_raw_best(&mut schedule, &model, &score, &mask);
        };
        raw_best(1.0, 12);
        raw_best(2.0, 8);
        let seed = schedule.seed.as_ref().expect("the support-12 seed waits");
        assert_eq!((seed.model, seed.score.support), (1.0, 12));
        assert_eq!(seed.mask.iter().filter(|&&m| m).count(), 12);
    }

    #[test]
    fn lo_polishes_a_raw_best_that_loses_to_the_polished_incumbent() {
        // Raw models explain one value, except 20.0 and 20.1, which explain
        // two; the polished 0.4 explains 0.0 and 0.8. Once a one-value model
        // is polished, a two-value raw model beats every earlier raw model
        // but only ties the polished incumbent: it is polished all the same,
        // and does not replace the incumbent.
        let (best, _, lo, _) = run_lo(
            vec![0.0, 0.8, 3.0, 5.0, 7.0, 9.0, 20.0, 20.1],
            NoVerifier,
            PolishTo {
                model: 0.4,
                ..Default::default()
            },
            40,
            1,
        );
        assert_eq!(lo.seeds.len(), 2, "seeds: {:?}", lo.seeds);
        assert_eq!(lo.seeds[0].1, 1);
        let (seed, seed_support, best_support) = lo.seeds[1];
        assert!(seed == 20.0 || seed == 20.1);
        assert_eq!((seed_support, best_support), (2, 2));
        assert_eq!(best.model, Some(0.4));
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
            1,
        );
        assert!(lo.calls.is_empty());
        assert!(best.model.is_none());
    }

    #[test]
    fn lo_waits_for_the_start_draw_and_takes_the_latest_raw_best() {
        // Raw models explain at most two values; the polished 0.45 explains
        // 0.0, 0.6 and 0.9. Raw bests come early; nothing is polished before
        // draw 6, which polishes the latest of them, and termination sees
        // the polished support there.
        let values = vec![0.0, 0.6, 0.9, 5.0, 5.1, 9.0];
        let (_, plain_budget, _, _) = run_lo(
            values.clone(),
            NoVerifier,
            PolishTo {
                model: 100.0,
                ..Default::default()
            },
            30,
            1,
        );
        let last_early = plain_budget
            .new_bests
            .iter()
            .rfind(|&&(_, d)| d < 6)
            .copied()
            .expect("a raw best before draw 6");
        let (best, budget, lo, _) = run_lo(
            values,
            NoVerifier,
            PolishTo {
                model: 0.45,
                ..Default::default()
            },
            30,
            6,
        );
        assert_eq!(lo.calls[0], 6, "calls: {:?}", lo.calls);
        assert_eq!(lo.seeds[0].1, last_early.0);
        assert_eq!(best.model, Some(0.45));
        assert_eq!(best.score.support, 3);
        assert!(budget.draws_seen.iter().all(|&(d, _, s)| d >= 6 || s <= 2));
        let at_start = budget.draws_seen.iter().find(|&&(d, _, _)| d == 6).copied();
        assert_eq!(at_start, Some((6, true, 3)));
    }

    #[test]
    fn lo_polishes_a_waiting_seed_when_sampling_stops_before_the_start_draw() {
        let (best, budget, lo, inner) = run_lo(
            vec![0.0, 0.6, 1.2, 5.0],
            NoVerifier,
            PolishTo {
                model: 0.3,
                ..Default::default()
            },
            12,
            50,
        );
        // Polished once, after the last draw and before `inner`'s
        // post-sampling hook.
        assert_eq!(lo.calls, [12]);
        assert_eq!(best.model, Some(0.3));
        assert!(budget
            .draws_seen
            .iter()
            .all(|&(_, _, support)| support == 1));
        assert_eq!(
            inner.log[inner.log.len() - 2..],
            ["after_sampling", "final_fit"]
        );
    }

    /// Records the incumbent support every verification sees.
    #[derive(Default)]
    struct SeesSupport(Vec<usize>);

    impl<R> Verifier<Values, R> for SeesSupport {
        fn verify(
            &mut self,
            _: &Values,
            _: &f64,
            cx: &VerifyContext,
            _: &mut Workspace,
            _: &mut R,
        ) -> bool {
            self.0.push(cx.best_support);
            true
        }
    }

    #[test]
    fn the_verifier_sees_the_raw_best_support_not_the_polished_one() {
        let mut problem = Values::new(vec![0.0, 0.6, 1.2, 5.0]);
        let schedule = LoOnNewBest::new(
            PolishTo {
                model: 0.3,
                ..Default::default()
            },
            NoSchedule,
            1,
        );
        let n = problem.num_observations();
        let mut parts = Components {
            sampler: UniformDraw,
            verifier: SeesSupport::default(),
            scorer: Count,
            schedule,
            termination: Budget {
                max: 8,
                ..Default::default()
            },
        };
        let mut best = Incumbent::new(vec![false; n]);
        let mut ws = Workspace::new(vec![false; n]);
        run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        // The polished incumbent explains two values; raw models only one.
        assert_eq!(best.score.support, 2);
        assert_eq!(parts.verifier.0[0], 0);
        assert!(
            parts.verifier.0[1..].iter().all(|&s| s == 1),
            "{:?}",
            parts.verifier.0
        );
    }

    /// Uniform draws that record every hook the loop calls.
    #[derive(Default)]
    struct Spy {
        /// `(support, record)` of every observed candidate.
        observed: Vec<(usize, bool)>,
        /// Whether each observed mask counted `support` inliers.
        mask_matches: Vec<bool>,
        /// The incumbent support passed to every `end_draw`.
        ends: Vec<Option<usize>>,
        /// Ask to stop once this many draws have ended.
        converge_after: Option<usize>,
        exhaustive: bool,
    }

    impl<R: Rng> MinimalSampler<R> for Spy {
        const OBSERVES: bool = true;

        fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]) {
            UniformDraw.sample(rng, population, out);
        }

        fn needs_exhaustive_scores(&self) -> bool {
            self.exhaustive
        }

        fn observe_candidate(&mut self, mask: &[bool], support: usize, record: bool) {
            self.observed.push((support, record));
            self.mask_matches
                .push(mask.iter().filter(|&&inlier| inlier).count() == support);
        }

        fn end_draw(&mut self, best: Option<(&[bool], usize)>) {
            self.ends.push(best.map(|(_, support)| support));
        }

        fn converged(&self) -> bool {
            self.converge_after
                .is_some_and(|after| self.ends.len() >= after)
        }
    }

    /// [`Count`], except that it prunes every candidate once a bound exists.
    struct PruneAlways;

    impl Scorer<Values> for PruneAlways {
        type Objective = InlierCount;

        fn score_raw(
            &mut self,
            problem: &Values,
            model: &f64,
            bound: Option<&Score<InlierCount>>,
            ws: &mut Workspace,
        ) -> Option<Score<InlierCount>> {
            if bound.is_some() {
                return None;
            }
            Some(self.score_full(problem, model, ws))
        }

        fn score_full(
            &mut self,
            problem: &Values,
            model: &f64,
            ws: &mut Workspace,
        ) -> Score<InlierCount> {
            Count.score_full(problem, model, ws)
        }
    }

    /// Run `spy` for at most `max` draws and return
    /// `(draws, reason, spy)`.
    fn run_spy<Sc, Sch>(
        problem: &mut Values,
        scorer: Sc,
        schedule: Sch,
        spy: Spy,
        termination: Budget,
    ) -> (usize, TerminationReason, Spy)
    where
        Sc: Scorer<Values>,
        Sch: Schedule<Values, Sc, Budget, StdRng>,
    {
        let n = problem.num_observations();
        let mut parts = Components {
            sampler: spy,
            verifier: NoVerifier,
            scorer,
            schedule,
            termination,
        };
        let mut best = Incumbent::new(vec![false; n]);
        let mut ws = Workspace::new(vec![false; n]);
        let (draws, reason) = run(
            problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        (draws, reason, parts.sampler)
    }

    fn budget(max: usize) -> Budget {
        Budget {
            max,
            ..Default::default()
        }
    }

    #[test]
    fn rejected_samples_are_not_observed() {
        let mut problem = Values::new(vec![0.0, 0.1, 5.0]);
        problem.reject_samples = true;
        let (draws, _, spy) = run_spy(&mut problem, Count, NoSchedule, Spy::default(), budget(10));
        assert_eq!(draws, 10);
        assert!(spy.observed.is_empty());
        assert!(spy.ends.is_empty());
    }

    #[test]
    fn every_scored_root_is_observed_once_per_draw() {
        // Root 0 (the drawn value) explains 3 values or just 5.0; root 1
        // (value + 5) explains 1 or none, so supports fall within a draw.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        problem.roots = vec![0.0, 5.0];
        let (draws, _, spy) = run_spy(&mut problem, Count, NoSchedule, Spy::default(), budget(12));
        assert_eq!(spy.observed.len(), 2 * draws);
        assert!(spy.observed.chunks(2).all(|pair| pair[0].0 > pair[1].0));
        assert_eq!(spy.ends.len(), draws);
    }

    #[test]
    fn record_flag_matches_the_strict_raw_best_comparison() {
        // Duplicate roots: the second root of a draw always ties the first.
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0, 9.0]);
        problem.roots = vec![0.0, 0.0];
        let schedule = LoOnNewBest::new(
            PolishTo {
                model: 100.0,
                ..Default::default()
            },
            NoSchedule,
            1,
        );
        let (_, _, spy) = run_spy(&mut problem, Count, schedule, Spy::default(), budget(30));
        let mut raw_best = 0;
        for &(support, record) in &spy.observed {
            assert_eq!(record, support > raw_best, "{:?}", spy.observed);
            raw_best = raw_best.max(support);
        }
        assert!(spy.observed.iter().any(|&(_, record)| record));
        assert!(spy.observed.chunks(2).all(|pair| !pair[1].1));
    }

    #[test]
    fn zero_support_candidate_is_not_a_record_without_an_incumbent() {
        let mut problem = Values::new(vec![0.0, 0.1, 0.2]);
        problem.roots = vec![100.0];
        let (draws, _, spy) = run_spy(&mut problem, Count, NoSchedule, Spy::default(), budget(3));
        assert_eq!(spy.observed, vec![(0, false); draws]);
        assert_eq!(spy.ends, vec![None; draws]);
    }

    #[test]
    fn observed_mask_is_the_candidates_before_the_incumbent_swap() {
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0, 5.1]);
        problem.roots = vec![0.0, 5.0];
        let (_, _, spy) = run_spy(&mut problem, Count, NoSchedule, Spy::default(), budget(20));
        assert!(!spy.mask_matches.is_empty());
        assert!(spy.mask_matches.iter().all(|&matches| matches));
    }

    #[test]
    fn pruning_off_scores_every_candidate() {
        let values = vec![0.0, 0.1, 0.2, 5.0];
        let mut problem = Values::new(values.clone());
        problem.roots = vec![0.0, 5.0];
        let exhaustive = Spy {
            exhaustive: true,
            ..Default::default()
        };
        let (draws, _, spy) = run_spy(&mut problem, PruneAlways, NoSchedule, exhaustive, budget(8));
        assert_eq!(spy.observed.len(), 2 * draws);

        // With pruning on, only the first candidate is scored: every root 0
        // explains at least one value, so it becomes the incumbent at once.
        let mut problem = Values::new(values);
        problem.roots = vec![0.0, 5.0];
        let (_, _, spy) = run_spy(
            &mut problem,
            PruneAlways,
            NoSchedule,
            Spy::default(),
            budget(8),
        );
        assert_eq!(spy.observed.len(), 1);
    }

    #[test]
    fn sampler_stop_reports_sampler_converged() {
        let spy = Spy {
            converge_after: Some(3),
            ..Default::default()
        };
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let (draws, reason, _) = run_spy(&mut problem, Count, NoSchedule, spy, budget(50));
        assert_eq!(draws, 3);
        assert_eq!(reason, TerminationReason::SamplerConverged);
    }

    #[test]
    fn termination_can_veto_a_sampler_stop() {
        let spy = Spy {
            converge_after: Some(3),
            ..Default::default()
        };
        let termination = Budget {
            veto_sampler_stop: true,
            ..budget(50)
        };
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let (draws, reason, _) = run_spy(&mut problem, Count, NoSchedule, spy, termination);
        assert_eq!(draws, 50);
        assert_eq!(reason, TerminationReason::MaxIterations);
    }

    #[test]
    fn cap_wins_a_tie_with_the_sampler_stop() {
        let spy = Spy {
            converge_after: Some(5),
            ..Default::default()
        };
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let (draws, reason, _) = run_spy(&mut problem, Count, NoSchedule, spy, budget(5));
        assert_eq!(draws, 5);
        assert_eq!(reason, TerminationReason::MaxIterations);
    }

    #[test]
    fn fixed_draws_cap_vetoes_a_sampler_stop() {
        let mut problem = Values::new(vec![0.0, 0.1, 0.2, 5.0]);
        let mut parts = Components {
            sampler: Spy {
                converge_after: Some(3),
                ..Default::default()
            },
            verifier: NoVerifier,
            scorer: Count,
            schedule: NoSchedule,
            termination: AdaptiveCap::new(300, 4, 1, 0.99).with_fixed_draws(true),
        };
        let mut best = Incumbent::new(vec![false; 4]);
        let mut ws = Workspace::new(vec![false; 4]);
        let (draws, reason) = run(
            &mut problem,
            &mut parts,
            &mut best,
            &mut ws,
            &mut StdRng::seed_from_u64(3),
        );
        assert_eq!(draws, 300);
        assert_eq!(reason, TerminationReason::MaxIterations);
    }
}
