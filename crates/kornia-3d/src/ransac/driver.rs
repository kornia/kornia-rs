//! Generic RANSAC driver for custom [`Estimator`] + [`Consensus`] + [`Sampler`] compositions.
//!
//! [`run`] and [`run_with_rng`] drive any custom [`Estimator`] on the crate's
//! shared serial engine (`super::engine`): optional SPRT verification,
//! LO-RANSAC with the estimator's [`Estimator::refit`] (on every new best
//! minimal model with more inliers than any model refit before, and every
//! `lo_every` accepted hypotheses), a final
//! non-minimal refit that wins ties, and the estimator's
//! [`Estimator::polish`].
//!
//! Pre-allocates every per-iteration scratch buffer (residuals, inlier masks,
//! sample-index slots, model out-vec) so the hot loop performs zero
//! allocations. Adaptive stopping uses the exact without-replacement
//! probability of drawing an all-inlier minimal sample.

use super::engine::lo::lo_start;
use super::engine::{
    self, AdaptiveCap, Components, Incumbent, LoOnNewBest, LocalOptimizer, MaxScore, NoVerifier,
    OwnRngSampler, PointResidual, Problem, Schedule, Score, Scorer, Seed, SprtVerifier,
    StageContext, Termination, TerminationReason, Ties, Workspace,
};
use crate::ransac::{Consensus, Estimator, RansacConfig, RansacResult, Sampler};
use rand::Rng;

/// Run RANSAC on a custom [`Estimator`], [`Consensus`], and [`Sampler`].
///
/// `samples` is the full input correspondence set. The driver draws
/// `E::SAMPLE_SIZE` indices each iteration via `sampler`, calls
/// `estimator.fit` to obtain candidate models, scores each candidate's
/// per-sample residuals through `consensus`, and tracks the best.
///
/// # Arguments
///
/// * `estimator` - Fits candidate models and scores per-sample residuals.
/// * `consensus` - Turns residuals into a score plus inlier mask.
/// * `sampler` - Draws minimal samples from `samples`.
/// * `samples` - The full input correspondence set.
/// * `cfg` - RANSAC hyperparameters, including the optional SPRT config.
///
/// # Returns
///
/// A [`RansacResult`] with the returned model (the best one, refit and then
/// polished as described on [`run_with_rng`]), its inlier mask, score, draw
/// count, and [`TerminationReason`].
///
/// # Errors
///
/// This function is infallible; when `samples.len() < E::SAMPLE_SIZE` or
/// `cfg.max_iterations == 0`, it returns `model: None` with
/// [`TerminationReason::InsufficientSamples`].
pub fn run<E, C, S>(
    estimator: &E,
    consensus: &C,
    sampler: &mut S,
    samples: &[E::Sample],
    cfg: &RansacConfig,
) -> RansacResult<E::Model>
where
    E: Estimator,
    E::Sample: Copy,
    E::Model: Clone,
    C: Consensus,
    S: Sampler,
{
    run_with_rng(
        estimator,
        consensus,
        sampler,
        samples,
        cfg,
        &mut rand::rng(),
    )
}

/// Run RANSAC with an explicit RNG for the SPRT evaluation order.
///
/// Identical to [`run`] except that SPRT's per-hypothesis point order is
/// drawn from `rng` instead of the thread-local generator, which makes
/// SPRT-enabled runs reproducible under a seeded RNG. When SPRT is
/// disabled `rng` is never touched.
///
/// # Arguments
///
/// * `estimator` - Fits candidate models and scores per-sample residuals.
/// * `consensus` - Turns residuals into a score plus inlier mask.
/// * `sampler` - Draws minimal samples from `samples`.
/// * `samples` - The full input correspondence set.
/// * `cfg` - RANSAC hyperparameters, including the optional SPRT config.
/// * `rng` - Random source used for the SPRT point-evaluation order.
///
/// # Returns
///
/// A [`RansacResult`] with the best model, its inlier mask, score, draw count,
/// and [`TerminationReason`].
///
/// # Behaviour
///
/// - **Inliers and score:** whatever `consensus` computes from the
///   estimator's residuals; [`super::ThresholdConsensus`] counts inclusive
///   `residual <= threshold` inliers in the estimator's units. A candidate
///   replaces the best one only with a strictly higher score.
/// - **Stopping:** after `cfg.max_iterations` draws, or — when
///   `cfg.confidence` is valid (`(0, 1)`) — at full support or once the exact
///   adaptive bound for sampling without replacement at `cfg.confidence` is
///   met. A draw that yields no model still counts. `num_iterations` is the
///   number of draws.
/// - **SPRT:** with a valid `cfg.sprt`, each minimal-sample candidate is
///   first tested against `consensus.threshold().unwrap_or(cfg.inlier_threshold)`
///   with an inclusive `<=`; an invalid config falls back to plain scoring.
/// - **LO-RANSAC** (with `cfg.local_optimization`, the default): each
///   minimal-sample candidate that scores strictly higher than every earlier
///   minimal-sample candidate, and has more inliers than any candidate refit
///   before, is refit on its own inliers ([`Estimator::refit`]) from draw
///   `min(50, cfg.max_iterations)` on (a candidate found earlier at that
///   draw, or when sampling stops), and each refit replaces the best model if
///   it scores strictly higher. Without it the run is plain RANSAC.
///   Independently, with `cfg.lo_every > 0`, after every `lo_every` accepted
///   minimal-sample candidates (checked once all roots of a draw are
///   scored), the estimator refits the best model's inliers the same way.
/// - **Final refit:** the best model's inliers are refit once more (when there
///   are more than `E::SAMPLE_SIZE`); a refit that scores at least as high
///   replaces it.
/// - **Polish:** [`Estimator::polish`] then refines the best model on its own
///   inliers, and a polished model replaces it only if it preserves or
///   increases inlier support (`support >= pre_polish_support`).
/// - **No inliers:** a model without inliers is never accepted, from
///   sampling, local optimization or the final refit, whatever score
///   `consensus` gives it. If no hypothesis has an inlier, the result has
///   `model: None`, an empty mask and score `f64::NEG_INFINITY`, and neither
///   the final refit nor the polish runs.
///
/// The returned mask and score are always those of the returned model.
pub fn run_with_rng<E, C, S, R>(
    estimator: &E,
    consensus: &C,
    sampler: &mut S,
    samples: &[E::Sample],
    cfg: &RansacConfig,
    rng: &mut R,
) -> RansacResult<E::Model>
where
    E: Estimator,
    E::Sample: Copy,
    E::Model: Clone,
    C: Consensus,
    S: Sampler,
    R: Rng,
{
    let n = samples.len();
    if n < E::SAMPLE_SIZE || cfg.max_iterations == 0 {
        return RansacResult {
            model: None,
            inliers: Vec::new(),
            num_iterations: 0,
            score: f64::NEG_INFINITY,
            termination_reason: TerminationReason::InsufficientSamples,
        };
    }

    let mut problem = EstimatorProblem {
        estimator,
        samples,
        sample_buf: Vec::with_capacity(E::SAMPLE_SIZE),
        candidates: Vec::with_capacity(MAX_MINIMAL_MODELS),
    };
    let termination = AdaptiveCap::new(cfg.max_iterations, n, E::SAMPLE_SIZE, cfg.confidence);
    let schedule = GenericSchedule {
        lo_every: cfg.lo_every,
        accepted_since_lo: 0,
        inlier_samples: Vec::with_capacity(n),
        models: Vec::with_capacity(MAX_MINIMAL_MODELS),
    };
    // Prefer the consensus strategy's own threshold so SPRT and scoring
    // cannot disagree when a caller sets only `ThresholdConsensus`.
    let sprt_threshold = consensus.threshold().unwrap_or(cfg.inlier_threshold);
    let sprt = cfg
        .sprt
        .filter(|s| s.is_valid())
        .map(|s| SprtVerifier::new(s, sprt_threshold, n, E::SAMPLE_SIZE, 1));
    let scorer = ConsensusScorer { consensus };
    let mut best = Incumbent::new(Vec::with_capacity(n));
    let mut ws = Workspace::new(Vec::with_capacity(n));
    let (draws, termination_reason) = if cfg.local_optimization {
        // LO-RANSAC: the estimator's refit polishes every new best minimal
        // model that gains support; `lo_every` adds periodic LO on top.
        let schedule = LoOnNewBest::new(
            EstimatorRefitLo {
                inlier_samples: Vec::with_capacity(n),
                models: Vec::with_capacity(MAX_MINIMAL_MODELS),
            },
            schedule,
            lo_start(cfg.max_iterations),
        );
        let parts = Components {
            sampler: OwnRngSampler(sampler),
            verifier: NoVerifier,
            scorer,
            schedule,
            termination,
        };
        run_engine(&mut problem, parts, sprt, &mut best, &mut ws, rng)
    } else {
        let parts = Components {
            sampler: OwnRngSampler(sampler),
            verifier: NoVerifier,
            scorer,
            schedule,
            termination,
        };
        run_engine(&mut problem, parts, sprt, &mut best, &mut ws, rng)
    };

    RansacResult {
        model: best.model,
        inliers: best.inliers,
        num_iterations: draws,
        score: best.score.objective.0,
        termination_reason,
    }
}

/// [`engine::run`] with `parts`, verified by `sprt` when there is one.
fn run_engine<P, S, Sc, Sch, R>(
    problem: &mut P,
    mut parts: Components<S, NoVerifier, Sc, Sch, AdaptiveCap>,
    sprt: Option<SprtVerifier>,
    best: &mut Incumbent<P::Model, Sc::Objective>,
    ws: &mut Workspace,
    rng: &mut R,
) -> (usize, TerminationReason)
where
    P: Problem,
    S: engine::MinimalSampler<R>,
    NoVerifier: engine::Verifier<P, R>,
    SprtVerifier: engine::Verifier<P, R>,
    Sc: Scorer<P>,
    Sch: Schedule<P, Sc, AdaptiveCap, R>,
{
    match sprt {
        Some(verifier) => {
            let mut parts = parts.with_verifier(verifier);
            engine::run(problem, &mut parts, best, ws, rng)
        }
        None => engine::run(problem, &mut parts, best, ws, rng),
    }
}

/// Capacity reserved for the candidates of one minimal sample.
const MAX_MINIMAL_MODELS: usize = 10;

/// An [`Estimator`] over a sample slice, as an engine [`Problem`].
struct EstimatorProblem<'a, E: Estimator> {
    estimator: &'a E,
    samples: &'a [E::Sample],
    sample_buf: Vec<E::Sample>,
    candidates: Vec<E::Model>,
}

impl<E: Estimator> EstimatorProblem<'_, E>
where
    E::Sample: Copy,
{
    /// Gather the samples flagged in `inliers` into `buf`.
    fn collect_inliers(&self, inliers: &[bool], buf: &mut Vec<E::Sample>) {
        buf.clear();
        for (sample, &is_inlier) in self.samples.iter().zip(inliers) {
            if is_inlier {
                buf.push(*sample);
            }
        }
    }

    /// Refit on the samples flagged in `inliers`, gathered into `buf`, if
    /// there are more of them than a minimal sample. Returns whether the
    /// refit ran; `buf` holds the inliers either way.
    fn fit_nonminimal(
        &self,
        inliers: &[bool],
        buf: &mut Vec<E::Sample>,
        out: &mut Vec<E::Model>,
    ) -> bool {
        self.collect_inliers(inliers, buf);
        if buf.len() <= E::SAMPLE_SIZE {
            return false;
        }
        out.clear();
        self.estimator.refit(buf, out);
        !out.is_empty()
    }
}

impl<E: Estimator> Problem for EstimatorProblem<'_, E>
where
    E::Sample: Copy,
    E::Model: Clone,
{
    type Model = E::Model;

    #[inline]
    fn num_observations(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    fn sample_size(&self) -> usize {
        E::SAMPLE_SIZE
    }

    #[inline]
    fn fit_minimal(&mut self, sample: &[usize]) {
        self.sample_buf.clear();
        for &index in sample {
            self.sample_buf.push(self.samples[index]);
        }
        self.candidates.clear();
        self.estimator.fit(&self.sample_buf, &mut self.candidates);
    }

    #[inline]
    fn candidates(&self) -> &[E::Model] {
        &self.candidates
    }
}

impl<E: Estimator> PointResidual for EstimatorProblem<'_, E>
where
    E::Sample: Copy,
    E::Model: Clone,
{
    #[inline]
    fn residual(&self, model: &E::Model, index: usize) -> f64 {
        self.estimator.residual(model, &self.samples[index])
    }
}

/// Scores with a [`Consensus`].
struct ConsensusScorer<'c, C> {
    consensus: &'c C,
}

impl<E, C> Scorer<EstimatorProblem<'_, E>> for ConsensusScorer<'_, C>
where
    E: Estimator,
    E::Sample: Copy,
    E::Model: Clone,
    C: Consensus,
{
    type Objective = MaxScore;

    const USES_RESIDUALS: bool = true;

    #[inline]
    fn score_raw(
        &mut self,
        problem: &EstimatorProblem<'_, E>,
        model: &E::Model,
        _bound: Option<&Score<MaxScore>>,
        ws: &mut Workspace,
    ) -> Option<Score<MaxScore>> {
        if ws.residuals_complete {
            // SPRT passed and visited every point.
            return Some(self.consensus_score(ws));
        }
        Some(self.score_full(problem, model, ws))
    }

    #[inline]
    fn score_full(
        &mut self,
        problem: &EstimatorProblem<'_, E>,
        model: &E::Model,
        ws: &mut Workspace,
    ) -> Score<MaxScore> {
        problem
            .estimator
            .residual_batch(model, problem.samples, &mut ws.residuals);
        self.consensus_score(ws)
    }
}

impl<C: Consensus> ConsensusScorer<'_, C> {
    /// Score the residuals in the workspace with the consensus.
    #[inline]
    fn consensus_score(&self, ws: &mut Workspace) -> Score<MaxScore> {
        let outcome = self.consensus.consensus(&ws.residuals, &mut ws.mask);
        // A hypothesis without inliers is not a model, whatever score the
        // consensus gives it. A NaN objective never beats the incumbent under
        // either tie rule, so it cannot enter through sampling, local
        // optimization or the final refit.
        let objective = if outcome.inlier_count == 0 {
            MaxScore(f64::NAN)
        } else {
            MaxScore(outcome.score)
        };
        Score {
            objective,
            support: outcome.inlier_count,
        }
    }
}

/// LO-RANSAC for a custom estimator: [`Estimator::refit`] on the seed's
/// inliers, every result offered to the incumbent.
struct EstimatorRefitLo<S, M> {
    inlier_samples: Vec<S>,
    models: Vec<M>,
}

impl<'a, E, Sc, T, R> LocalOptimizer<EstimatorProblem<'a, E>, Sc, T, R>
    for EstimatorRefitLo<E::Sample, E::Model>
where
    E: Estimator,
    E::Sample: Copy,
    E::Model: Clone,
    Sc: Scorer<EstimatorProblem<'a, E>>,
    T: Termination,
{
    const RETAINS_SEED_MASK: bool = true;

    fn optimize(
        &mut self,
        stage: &mut StageContext<'_, EstimatorProblem<'a, E>, Sc, T, R>,
        seed: &Seed<E::Model, Sc::Objective>,
    ) {
        if stage
            .problem
            .fit_nonminimal(&seed.mask, &mut self.inlier_samples, &mut self.models)
        {
            for model in &self.models {
                stage.consider_derived(model, Ties::Strict);
            }
        }
    }
}

/// The generic driver's schedule: LO-RANSAC every `lo_every` accepted raw
/// candidates, then an inclusive non-minimal refit and optional polish.
struct GenericSchedule<S, M> {
    lo_every: u32,
    accepted_since_lo: u32,
    /// Refit scratch: the incumbent's inlier samples and the refit models.
    inlier_samples: Vec<S>,
    models: Vec<M>,
}

impl<S: Copy, M> GenericSchedule<S, M> {
    fn local_optimization<'a, E, Sc, T, R>(
        &mut self,
        stage: &mut StageContext<'_, EstimatorProblem<'a, E>, Sc, T, R>,
    ) where
        E: Estimator<Sample = S, Model = M>,
        M: Clone,
        Sc: Scorer<EstimatorProblem<'a, E>>,
        T: Termination,
    {
        self.accepted_since_lo = 0;
        if stage.problem.fit_nonminimal(
            &stage.best.inliers,
            &mut self.inlier_samples,
            &mut self.models,
        ) {
            for model in &self.models {
                stage.consider_derived(model, Ties::Strict);
            }
        }
    }
}

impl<'a, E, Sc, T, R> Schedule<EstimatorProblem<'a, E>, Sc, T, R>
    for GenericSchedule<E::Sample, E::Model>
where
    E: Estimator,
    E::Sample: Copy,
    E::Model: Clone,
    Sc: Scorer<EstimatorProblem<'a, E>>,
    T: Termination,
{
    #[inline]
    fn on_raw_accept(&mut self) {
        self.accepted_since_lo += 1;
    }

    #[inline]
    fn after_draw(&mut self, stage: &mut StageContext<'_, EstimatorProblem<'a, E>, Sc, T, R>) {
        if self.lo_every > 0 && self.accepted_since_lo >= self.lo_every {
            self.local_optimization(stage);
        }
    }

    fn final_fit(&mut self, stage: &mut StageContext<'_, EstimatorProblem<'a, E>, Sc, T, R>) {
        if stage.best.model.is_none() {
            return;
        }
        let mut replaced = false;
        if stage.problem.fit_nonminimal(
            &stage.best.inliers,
            &mut self.inlier_samples,
            &mut self.models,
        ) {
            for model in &self.models {
                replaced |= stage.consider_derived(model, Ties::AcceptTies);
            }
        }
        if replaced {
            stage
                .problem
                .collect_inliers(&stage.best.inliers, &mut self.inlier_samples);
        }
        let Some(model) = stage.best.model.as_ref() else {
            return;
        };
        if let Some(polished) = stage.problem.estimator.polish(model, &self.inlier_samples) {
            stage.consider_polish(&polished);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::{SPRTConfig, ThresholdConsensus, UniformSampler};
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    use std::cell::Cell;

    /// Minimal 2D line estimator (`y = m * x + b`, stored as `[m, b]`) with
    /// ordinary least-squares non-minimal refit, used to exercise the custom
    /// [`Estimator`] driver without duplicating geometry presets.
    #[derive(Default)]
    struct LineEstimator {
        refits: Cell<usize>,
    }

    impl Estimator for LineEstimator {
        type Model = [f64; 2];
        type Sample = [f64; 2];
        const SAMPLE_SIZE: usize = 2;

        fn fit(&self, samples: &[[f64; 2]], out: &mut Vec<[f64; 2]>) {
            let dx = samples[1][0] - samples[0][0];
            if dx.abs() < 1e-12 {
                return;
            }
            let m = (samples[1][1] - samples[0][1]) / dx;
            let b = samples[0][1] - m * samples[0][0];
            out.push([m, b]);
        }

        fn residual(&self, model: &[f64; 2], sample: &[f64; 2]) -> f64 {
            let dy = sample[1] - (model[0] * sample[0] + model[1]);
            dy * dy
        }

        fn refit(&self, inliers: &[[f64; 2]], out: &mut Vec<[f64; 2]>) {
            self.refits.set(self.refits.get() + 1);
            let n = inliers.len() as f64;
            if n < 2.0 {
                return;
            }
            let mx = inliers.iter().map(|p| p[0]).sum::<f64>() / n;
            let my = inliers.iter().map(|p| p[1]).sum::<f64>() / n;
            let num: f64 = inliers.iter().map(|p| (p[0] - mx) * (p[1] - my)).sum();
            let den: f64 = inliers.iter().map(|p| (p[0] - mx) * (p[0] - mx)).sum();
            if den.abs() < 1e-12 {
                return;
            }
            let m = num / den;
            let b = my - m * mx;
            out.push([m, b]);
        }
    }

    fn line_samples(n_inliers: usize, n_outliers: usize, noise: f64, seed: u64) -> Vec<[f64; 2]> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut out = Vec::with_capacity(n_inliers + n_outliers);
        for _ in 0..n_inliers {
            let x = rng.random_range(-10.0..10.0);
            let jitter = if noise > 0.0 {
                rng.random_range(-noise..noise)
            } else {
                0.0
            };
            let y = 2.0 * x - 1.5 + jitter;
            out.push([x, y]);
        }
        for _ in 0..n_outliers {
            out.push([rng.random_range(-10.0..10.0), rng.random_range(-50.0..50.0)]);
        }
        out
    }

    #[test]
    fn under_min_samples_returns_empty() {
        let est = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 1.0 };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
        let result = run(
            &est,
            &consensus,
            &mut sampler,
            &[[0.0, 0.0]],
            &RansacConfig::default(),
        );
        assert!(result.model.is_none());
        assert_eq!(result.num_iterations, 0);
        assert!(result.inliers.is_empty());
        assert_eq!(
            result.termination_reason,
            TerminationReason::InsufficientSamples
        );
    }

    #[test]
    fn recovers_inliers_under_outliers_and_stops_adaptively() {
        let samples = line_samples(60, 40, 0.1, 12345);
        let est = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 0.25 };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0xC0FFEE));
        let cfg = RansacConfig {
            max_iterations: 1000,
            confidence: 0.999,
            inlier_threshold: 0.25,
            ..Default::default()
        };
        let result = run(&est, &consensus, &mut sampler, &samples, &cfg);
        assert!(result.model.is_some());
        assert!(result.inlier_count() >= 55);
        assert!(result.num_iterations < cfg.max_iterations);
        assert_eq!(
            result.termination_reason,
            TerminationReason::ConfidenceReached
        );
    }

    #[test]
    fn lo_ransac_runs_and_keeps_mask_consistent() {
        let samples = line_samples(70, 50, 0.3, 0xBEEF);
        let est = LineEstimator::default();
        let threshold = 0.5;
        let consensus = ThresholdConsensus { threshold };
        let cfg = RansacConfig {
            max_iterations: 300,
            confidence: 0.999,
            inlier_threshold: threshold,
            lo_every: 1,
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(7));
        let result = run(&est, &consensus, &mut sampler, &samples, &cfg);
        assert!(est.refits.get() >= 2, "expected LO refit plus final refit");
        let model = result.model.expect("model");
        let expected: Vec<bool> = samples
            .iter()
            .map(|s| est.residual(&model, s) <= threshold)
            .collect();
        assert_eq!(result.inliers, expected);
        assert_eq!(result.score, result.inlier_count() as f64);
    }

    /// `lo_every: 0` still runs LO-RANSAC: the estimator's refit polishes
    /// the new best minimal models, besides the final refit.
    #[test]
    fn lo_ransac_refits_new_best_minimal_models_without_lo_every() {
        let samples = line_samples(40, 80, 0.3, 0xBEEF);
        let est = LineEstimator::default();
        let threshold = 0.5;
        let consensus = ThresholdConsensus { threshold };
        let cfg = RansacConfig {
            max_iterations: 500,
            confidence: 0.999,
            inlier_threshold: threshold,
            lo_every: 0,
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(7));
        let result = run(&est, &consensus, &mut sampler, &samples, &cfg);
        assert!(result.model.is_some());
        assert!(
            result.num_iterations > lo_start(cfg.max_iterations),
            "the run must pass the LO gate"
        );
        assert!(
            est.refits.get() >= 2,
            "expected LO refits besides the final refit: {}",
            est.refits.get()
        );
    }

    /// `local_optimization: false` is plain RANSAC: with `lo_every: 0` the
    /// estimator's refit runs once, in the final refit.
    #[test]
    fn plain_ransac_refits_only_at_the_end() {
        let samples = line_samples(40, 80, 0.3, 0xBEEF);
        let est = LineEstimator::default();
        let threshold = 0.5;
        let consensus = ThresholdConsensus { threshold };
        let cfg = RansacConfig {
            max_iterations: 500,
            confidence: 0.999,
            inlier_threshold: threshold,
            local_optimization: false,
            lo_every: 0,
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(7));
        let result = run(&est, &consensus, &mut sampler, &samples, &cfg);
        assert!(result.model.is_some());
        assert!(
            result.num_iterations > lo_start(cfg.max_iterations),
            "the run must pass the LO gate"
        );
        assert_eq!(est.refits.get(), 1, "only the final refit may run");
    }

    /// LO-RANSAC (`lo_every = 5`) must not regress relative to plain RANSAC
    /// under the same sampler seed on noisy outlier-laden data.
    #[test]
    fn lo_ransac_does_not_regress_plain_ransac() {
        let samples = line_samples(60, 40, 0.3, 0xBEEF);
        let est_plain = LineEstimator::default();
        let est_lo = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 0.5 };
        let cfg_plain = RansacConfig {
            max_iterations: 500,
            confidence: 0.999,
            inlier_threshold: 0.5,
            lo_every: 0,
            ..Default::default()
        };
        let cfg_lo = RansacConfig {
            lo_every: 5,
            ..cfg_plain.clone()
        };

        let mut s_plain = UniformSampler::new(StdRng::seed_from_u64(7));
        let plain = run(&est_plain, &consensus, &mut s_plain, &samples, &cfg_plain);
        let mut s_lo = UniformSampler::new(StdRng::seed_from_u64(7));
        let lo = run(&est_lo, &consensus, &mut s_lo, &samples, &cfg_lo);

        assert!(lo.model.is_some());
        assert!(
            lo.score >= plain.score,
            "LO regressed: plain.score={} lo.score={}",
            plain.score,
            lo.score
        );
    }

    /// SPRT must accept good hypotheses and update best-model tracking on
    /// outlier-laden data.
    #[test]
    fn test_sprt_updates_best_model() {
        let samples = line_samples(60, 40, 0.2, 0xCAFE);
        let est = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 0.5 };
        let cfg = RansacConfig {
            max_iterations: 500,
            confidence: 0.99,
            inlier_threshold: 0.5,
            sprt: Some(SPRTConfig {
                epsilon: 0.6,
                delta: 0.01,
                t_M: 1.0,
                t_m: 0.1,
            }),
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0xBABE));
        let mut rng = StdRng::seed_from_u64(0xCAFE);
        let result = run_with_rng(&est, &consensus, &mut sampler, &samples, &cfg, &mut rng);

        assert!(result.model.is_some());
        assert!(
            result.inlier_count() >= 42,
            "SPRT only kept {} of 60 inliers",
            result.inlier_count()
        );
    }

    /// With a correct prior (0.4 on a 40%-inlier scene) SPRT must not regress
    /// against exhaustive scoring under the same sampler seed: good hypotheses
    /// pass, only clearly bad ones are dropped.
    #[test]
    fn test_sprt_correct_prior_does_not_regress() {
        let samples = line_samples(40, 60, 0.2, 0xABCD);
        let est = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 0.5 };
        let cfg_off = RansacConfig {
            max_iterations: 4000,
            confidence: 0.999,
            inlier_threshold: 0.5,
            ..Default::default()
        };
        let cfg_on = RansacConfig {
            sprt: Some(SPRTConfig {
                epsilon: 0.4,
                delta: 0.01,
                t_M: 1.0,
                t_m: 1.0,
            }),
            ..cfg_off.clone()
        };

        let mut s_off = UniformSampler::new(StdRng::seed_from_u64(77));
        let off = run(&est, &consensus, &mut s_off, &samples, &cfg_off);
        let mut s_on = UniformSampler::new(StdRng::seed_from_u64(77));
        let mut rng = StdRng::seed_from_u64(78);
        let on = run_with_rng(&est, &consensus, &mut s_on, &samples, &cfg_on, &mut rng);

        assert!(off.model.is_some() && on.model.is_some());
        assert!(
            on.score >= 0.85 * off.score,
            "SPRT regressed: off.score={} on.score={}",
            off.score,
            on.score
        );
    }

    /// A grossly optimistic SPRT prior (0.9 on a 40%-inlier scene) must not
    /// starve the run before the first accepted model.
    #[test]
    fn test_sprt_wrong_prior_recovers_model() {
        let samples = line_samples(40, 60, 0.2, 0x5EED);
        let est = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 0.5 };
        let cfg = RansacConfig {
            max_iterations: 4000,
            confidence: 0.999,
            inlier_threshold: 0.5,
            sprt: Some(SPRTConfig {
                epsilon: 0.9,
                delta: 0.01,
                t_M: 1.0,
                t_m: 1.0,
            }),
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0xF00D));
        let mut rng = StdRng::seed_from_u64(0xBEEF);
        let result = run_with_rng(&est, &consensus, &mut sampler, &samples, &cfg, &mut rng);

        assert!(result.model.is_some(), "wrong-prior SPRT starved the run");
        assert!(
            result.inlier_count() >= 32,
            "wrong-prior SPRT only kept {} of 40 true inliers",
            result.inlier_count()
        );
    }

    /// Regression: SPRT used to verify against `cfg.inlier_threshold` even
    /// when `ThresholdConsensus` carried a different threshold.
    #[test]
    fn sprt_uses_consensus_threshold_when_available() {
        let samples = line_samples(60, 40, 0.5, 0x5EED);
        let est = LineEstimator::default();
        // Residuals for true inliers are up to 0.25, far above cfg.inlier_threshold
        // (1e-9), so verifying against cfg.inlier_threshold would reject every good
        // hypothesis. Using consensus.threshold() = 1.0 recovers the line.
        let consensus = ThresholdConsensus { threshold: 1.0 };
        let cfg = RansacConfig {
            max_iterations: 500,
            confidence: 0.999,
            inlier_threshold: 1e-9,
            sprt: Some(SPRTConfig::new(0.5, 0.01)),
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(42));
        let mut rng = StdRng::seed_from_u64(99);
        let result = run_with_rng(&est, &consensus, &mut sampler, &samples, &cfg, &mut rng);
        assert!(result.model.is_some());
        assert!(result.inlier_count() >= 55);
    }

    #[test]
    fn sprt_is_deterministic_with_seeded_rng() {
        let samples = line_samples(60, 40, 0.2, 0xDEAD);
        let est = LineEstimator::default();
        let consensus = ThresholdConsensus { threshold: 0.5 };
        let cfg = RansacConfig {
            max_iterations: 200,
            confidence: 0.99,
            inlier_threshold: 0.5,
            sprt: Some(SPRTConfig::new(0.5, 0.01)),
            ..Default::default()
        };
        let mut s1 = UniformSampler::new(StdRng::seed_from_u64(42));
        let mut r1_rng = StdRng::seed_from_u64(4242);
        let r1 = run_with_rng(&est, &consensus, &mut s1, &samples, &cfg, &mut r1_rng);

        let mut s2 = UniformSampler::new(StdRng::seed_from_u64(42));
        let mut r2_rng = StdRng::seed_from_u64(4242);
        let r2 = run_with_rng(&est, &consensus, &mut s2, &samples, &cfg, &mut r2_rng);

        assert!(r1.model.is_some());
        assert_eq!(r1.num_iterations, r2.num_iterations);
        assert_eq!(r1.score, r2.score);
        assert_eq!(r1.inliers, r2.inliers);
        assert_eq!(r1.termination_reason, r2.termination_reason);
    }

    #[test]
    fn sprt_prior_below_chance_keeps_exact_model() {
        let samples = line_samples(32, 0, 0.0, 7);
        let est = LineEstimator::default();
        for epsilon in [0.01, 0.04, 0.05] {
            let cfg = RansacConfig {
                max_iterations: 40,
                inlier_threshold: 0.5,
                sprt: Some(SPRTConfig::new(epsilon, 0.01)),
                ..Default::default()
            };
            let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
            let result = run_with_rng(
                &est,
                &ThresholdConsensus { threshold: 0.5 },
                &mut sampler,
                &samples,
                &cfg,
                &mut StdRng::seed_from_u64(1),
            );
            assert!(result.model.is_some(), "epsilon = {epsilon}");
            assert_eq!(result.inlier_count(), 32, "epsilon = {epsilon}");
            assert_eq!(result.termination_reason, TerminationReason::FullSupport);
        }
    }

    #[test]
    fn rootless_solver_terminates_at_the_hard_cap() {
        struct NoRoots;

        impl Estimator for NoRoots {
            type Model = f64;
            type Sample = f64;
            const SAMPLE_SIZE: usize = 2;

            fn fit(&self, _samples: &[f64], _out: &mut Vec<f64>) {}

            fn residual(&self, _model: &f64, _sample: &f64) -> f64 {
                0.0
            }
        }

        let samples = vec![0.0; 20];
        let consensus = ThresholdConsensus { threshold: 1.0 };
        let cfg = RansacConfig {
            max_iterations: 137,
            lo_every: 1,
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(5));
        let result = run(&NoRoots, &consensus, &mut sampler, &samples, &cfg);
        assert!(result.model.is_none());
        assert_eq!(result.num_iterations, 137);
        assert!(result.inliers.is_empty());
        assert_eq!(result.score, f64::NEG_INFINITY);
        assert_eq!(result.termination_reason, TerminationReason::MaxIterations);
    }

    /// Every hypothesis fits but none has an inlier: the result has no model,
    /// and the polish, which would have moved the model, never runs.
    #[test]
    fn hypotheses_without_inliers_return_no_model() {
        struct NoInliers {
            polish_calls: std::cell::Cell<usize>,
        }

        impl Estimator for NoInliers {
            type Model = f64;
            type Sample = f64;
            const SAMPLE_SIZE: usize = 2;

            fn fit(&self, _samples: &[f64], out: &mut Vec<f64>) {
                out.push(0.0);
            }

            fn residual(&self, _model: &f64, _sample: &f64) -> f64 {
                10.0
            }

            fn polish(&self, _model: &f64, _inliers: &[f64]) -> Option<f64> {
                self.polish_calls.set(self.polish_calls.get() + 1);
                Some(42.0)
            }
        }

        let est = NoInliers {
            polish_calls: Default::default(),
        };
        let samples = vec![0.0; 20];
        let consensus = ThresholdConsensus { threshold: 1.0 };
        let cfg = RansacConfig {
            max_iterations: 50,
            ..Default::default()
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(5));
        let result = run(&est, &consensus, &mut sampler, &samples, &cfg);
        assert!(result.model.is_none());
        assert!(result.inliers.is_empty());
        assert_eq!(result.score, f64::NEG_INFINITY);
        assert_eq!(result.num_iterations, 50);
        assert_eq!(est.polish_calls.get(), 0);
    }

    /// A consensus whose score is not monotonic in the inlier count: inliers
    /// within 0.25 (squared residual), score `-Σ residuals` over all samples.
    struct NegativeResidualSum;

    impl Consensus for NegativeResidualSum {
        fn consensus(
            &self,
            residuals: &[f64],
            inliers_out: &mut Vec<bool>,
        ) -> crate::ransac::ConsensusOutcome {
            inliers_out.clear();
            inliers_out.extend(residuals.iter().map(|&r| r <= 0.25));
            crate::ransac::ConsensusOutcome {
                score: -residuals.iter().sum::<f64>(),
                inlier_count: inliers_out.iter().filter(|&&b| b).count(),
            }
        }
    }

    /// One-dimensional model. Each sample proposes itself and, with
    /// `propose_one`, also the model `1.0`; the refit returns `refit_to`. The
    /// polish records the inliers it was handed and changes nothing.
    struct ProposesOne {
        propose_one: bool,
        refit_to: Option<f64>,
        polished_on: std::cell::RefCell<Option<Vec<f64>>>,
    }

    impl Estimator for ProposesOne {
        type Model = f64;
        type Sample = f64;
        const SAMPLE_SIZE: usize = 1;

        fn fit(&self, samples: &[f64], out: &mut Vec<f64>) {
            out.push(samples[0]);
            if self.propose_one {
                out.push(1.0);
            }
        }

        fn residual(&self, model: &f64, sample: &f64) -> f64 {
            (sample - model) * (sample - model)
        }

        fn refit(&self, _inliers: &[f64], out: &mut Vec<f64>) {
            out.extend(self.refit_to);
        }

        fn polish(&self, _model: &f64, inliers: &[f64]) -> Option<f64> {
            self.polished_on.replace(Some(inliers.to_vec()));
            None
        }
    }

    /// On `[0, 0, 0, 2, 2]` the model `1.0` has no inliers but scores −5 under
    /// [`NegativeResidualSum`], above the −8 of `0.0` and its three inliers.
    /// It must not replace `0.0`, neither as a sampled candidate nor as the
    /// final refit, and the polish must see `0.0`'s inliers.
    #[test]
    fn a_model_without_inliers_never_replaces_one_with_inliers() {
        let samples = [0.0, 0.0, 0.0, 2.0, 2.0];
        let cfg = RansacConfig {
            max_iterations: 50,
            confidence: 0.0,
            ..Default::default()
        };
        for (propose_one, refit_to) in [(true, None), (false, Some(1.0))] {
            let est = ProposesOne {
                propose_one,
                refit_to,
                polished_on: Default::default(),
            };
            let mut sampler = UniformSampler::new(StdRng::seed_from_u64(1));
            let result = run(&est, &NegativeResidualSum, &mut sampler, &samples, &cfg);
            assert_eq!(result.model, Some(0.0), "propose_one {propose_one}");
            assert_eq!(result.inliers, [true, true, true, false, false]);
            assert_eq!(est.polished_on.take(), Some(vec![0.0, 0.0, 0.0]));
        }
    }

    /// One-dimensional model through one sample, whose polish shifts the
    /// model by `shift` and records the inliers it was handed. Its refit
    /// returns `refit_to`, if set.
    struct ShiftPolish {
        shift: f64,
        refit_to: Option<f64>,
        polished_on: std::cell::RefCell<Vec<f64>>,
    }

    impl Estimator for ShiftPolish {
        type Model = f64;
        type Sample = f64;
        const SAMPLE_SIZE: usize = 1;

        fn fit(&self, samples: &[f64], out: &mut Vec<f64>) {
            out.push(samples[0]);
        }

        fn residual(&self, model: &f64, sample: &f64) -> f64 {
            (sample - model) * (sample - model)
        }

        fn refit(&self, _inliers: &[f64], out: &mut Vec<f64>) {
            out.extend(self.refit_to);
        }

        fn polish(&self, model: &f64, inliers: &[f64]) -> Option<f64> {
            self.polished_on.replace(inliers.to_vec());
            Some(model + self.shift)
        }
    }

    fn run_shift_polish(
        samples: &[f64],
        shift: f64,
        refit_to: Option<f64>,
    ) -> (RansacResult<f64>, Vec<f64>) {
        let est = ShiftPolish {
            shift,
            refit_to,
            polished_on: Default::default(),
        };
        let cfg = RansacConfig {
            max_iterations: 100,
            confidence: 0.999,
            inlier_threshold: 1.0,
            local_optimization: true,
            lo_every: 0,
            sprt: None,
        };
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
        let result = run(
            &est,
            &ThresholdConsensus { threshold: 1.0 },
            &mut sampler,
            samples,
            &cfg,
        );
        (result, est.polished_on.into_inner())
    }

    #[test]
    fn final_fit_keeps_a_polish_that_gains_inliers() {
        let (result, polished_on) = run_shift_polish(&[0.0, 0.0, 0.0, 1.5, 1.5], 0.75, None);
        assert_eq!(polished_on, [0.0, 0.0, 0.0]);
        assert_eq!(result.model, Some(0.75));
        assert_eq!(result.inliers, [true; 5]);
        assert_eq!(result.score, 5.0);
    }

    #[test]
    fn final_fit_rejects_a_polish_that_loses_inliers() {
        let (result, polished_on) = run_shift_polish(&[0.0, 0.0, 0.0, 1.5, 1.5], 2.0, None);
        assert_eq!(polished_on, [0.0, 0.0, 0.0]);
        assert_eq!(result.model, Some(0.0));
        assert_eq!(result.inliers, [true, true, true, false, false]);
        assert_eq!(result.score, 3.0);
    }

    #[test]
    fn final_fit_polishes_the_refit_on_its_own_inliers() {
        let (result, polished_on) = run_shift_polish(&[0.0, 0.0, 0.0, 1.5, 1.5], 0.0, Some(0.75));
        assert_eq!(polished_on, [0.0, 0.0, 0.0, 1.5, 1.5]);
        assert_eq!(result.model, Some(0.75));
        assert_eq!(result.inliers, [true; 5]);
    }

    #[test]
    fn final_fit_keeps_a_polish_at_equal_support() {
        let (result, _) = run_shift_polish(&[0.0, 0.0, 0.0, 5.0], 0.5, None);
        assert_eq!(result.model, Some(0.5));
        assert_eq!(result.inliers, [true, true, true, false]);
        assert_eq!(result.score, 3.0);
    }

    #[test]
    fn final_fit_polishes_a_minimal_inlier_set() {
        let (result, polished_on) = run_shift_polish(&[0.0, 5.0, 10.0], 0.5, None);
        assert_eq!(polished_on.len(), 1);
        assert_eq!(result.model, Some(polished_on[0] + 0.5));
        assert_eq!(result.score, 1.0);
    }
}
