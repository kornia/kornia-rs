//! The candidate verifier a preset runs, chosen through the draft knob.

use super::draft::{draft_flags, record_sprt_stats, VerifierKind};
use super::sprt_adaptive::{AdaptiveSprtVerifier, AsprtParams};
use super::sprt_cm08::{ChumMatasVerifier, Cm08Params};
use super::sprt_walk::{SprtCosts, SprtStats};
use super::{
    run, Components, Incumbent, MinimalSampler, NoVerifier, PointResidual, Schedule, Scorer,
    SprtVerifier, Termination, TerminationReason, Verifier, Workspace,
};
use crate::ransac::sprt::SPRTConfig;
use rand::Rng;

/// Prior inlier ratio of the `verifier=wald` arm (the Python default).
const WALD_EPSILON: f64 = 0.5;
/// Bad-model inlier ratio of the `verifier=wald` arm (the Python default).
const WALD_DELTA: f64 = 0.01;

#[cfg(test)]
thread_local! {
    static CM08_OVERRIDE: std::cell::Cell<Option<Cm08Params>> = const { std::cell::Cell::new(None) };
}

/// Replace every preset's Chum-Matas design on this thread (`None` restores
/// the presets' own).
#[cfg(test)]
pub(crate) fn set_cm08_for_test(params: Option<Cm08Params>) {
    CM08_OVERRIDE.with(|o| o.set(params));
}

/// The verifier of one run. Each variant runs its own monomorphized loop
/// ([`Self::run`]).
pub(crate) enum VerifierChoice {
    /// No verifier.
    None,
    /// Wald's SPRT.
    Wald(SprtVerifier),
    /// Chum-Matas 2008 SPRT.
    ChumMatas(ChumMatasVerifier),
    /// VSAC adaptive SPRT with a constant `t_M`.
    Adaptive(AdaptiveSprtVerifier<false>),
    /// VSAC adaptive SPRT with a measured `t_M`.
    AdaptiveTimed(AdaptiveSprtVerifier<true>),
}

impl VerifierChoice {
    /// The verifier `KORNIA_RANSAC_DRAFT` selects, for `population` points,
    /// minimal samples of `sample_size` and the inclusive inlier test
    /// `residual <= threshold`. `costs` and `cm08` are the preset's SPRT cost
    /// model and initial Chum-Matas design; the order is reshuffled on draws
    /// with `draws % 16 == reshuffle_phase`.
    pub(crate) fn from_draft(
        costs: SprtCosts,
        cm08: Cm08Params,
        threshold: f64,
        population: usize,
        sample_size: usize,
        reshuffle_phase: usize,
    ) -> Self {
        #[cfg(test)]
        let cm08 = CM08_OVERRIDE.with(|o| o.get()).unwrap_or(cm08);
        match draft_flags().verifier {
            VerifierKind::None => Self::None,
            VerifierKind::Wald => Self::Wald(SprtVerifier::new(
                SPRTConfig::new(WALD_EPSILON, WALD_DELTA),
                threshold,
                population,
                sample_size,
                reshuffle_phase,
            )),
            VerifierKind::ChumMatas => Self::ChumMatas(ChumMatasVerifier::new(
                cm08,
                costs,
                threshold,
                population,
                reshuffle_phase,
            )),
            VerifierKind::Adaptive => Self::Adaptive(AdaptiveSprtVerifier::new(
                AsprtParams::VSAC,
                costs,
                threshold,
                population,
                reshuffle_phase,
            )),
            VerifierKind::AdaptiveTimed => Self::AdaptiveTimed(AdaptiveSprtVerifier::new(
                AsprtParams::VSAC,
                costs,
                threshold,
                population,
                reshuffle_phase,
            )),
        }
    }

    /// Run the engine on `parts` verified by this verifier, then record its
    /// statistics, with the run's draw count, for
    /// [`super::draft::take_last_sprt_stats`] (`None` without a verifier or
    /// with Wald's).
    ///
    /// Returns the draws, the termination reason and the schedule.
    pub(crate) fn run<P, S, Sc, Sch, T, R>(
        self,
        problem: &mut P,
        parts: Components<S, NoVerifier, Sc, Sch, T>,
        best: &mut Incumbent<P::Model, Sc::Objective>,
        ws: &mut Workspace,
        rng: &mut R,
    ) -> (usize, TerminationReason, Sch)
    where
        P: PointResidual,
        S: MinimalSampler<R>,
        Sc: Scorer<P>,
        Sch: Schedule<P, Sc, T, R>,
        T: Termination,
        R: Rng,
    {
        let (draws, reason, schedule, stats) = match self {
            Self::None => run_parts(problem, parts, best, ws, rng, |_| None),
            Self::Wald(v) => run_parts(problem, parts.with_verifier(v), best, ws, rng, |_| None),
            Self::ChumMatas(v) => run_parts(problem, parts.with_verifier(v), best, ws, rng, |v| {
                Some(v.stats())
            }),
            Self::Adaptive(v) => run_parts(problem, parts.with_verifier(v), best, ws, rng, |v| {
                Some(v.stats())
            }),
            Self::AdaptiveTimed(v) => {
                run_parts(problem, parts.with_verifier(v), best, ws, rng, |v| {
                    Some(v.stats())
                })
            }
        };
        record_sprt_stats(stats.map(|s| SprtStats {
            draws: draws as u64,
            ..s
        }));
        (draws, reason, schedule)
    }
}

/// [`run`] on `parts`, returning the draws, the reason, the schedule and the
/// verifier's statistics read by `stats`.
fn run_parts<P, S, V, Sc, Sch, T, R>(
    problem: &mut P,
    mut parts: Components<S, V, Sc, Sch, T>,
    best: &mut Incumbent<P::Model, Sc::Objective>,
    ws: &mut Workspace,
    rng: &mut R,
    stats: impl FnOnce(&V) -> Option<SprtStats>,
) -> (usize, TerminationReason, Sch, Option<SprtStats>)
where
    P: PointResidual,
    S: MinimalSampler<R>,
    V: Verifier<P, R>,
    Sc: Scorer<P>,
    Sch: Schedule<P, Sc, T, R>,
    T: Termination,
{
    let (draws, reason) = run(problem, &mut parts, best, ws, rng);
    let stats = stats(&parts.verifier);
    (draws, reason, parts.schedule, stats)
}

/// `ln(1 - confidence)`, the log miss probability of the SPRT-corrected stop,
/// when the draft knob asks for that stop and selects a verifier that keeps
/// an SPRT history (Chum-Matas or adaptive); `None` otherwise.
pub(crate) fn draft_sprt_correction(confidence: f64) -> Option<f64> {
    let flags = draft_flags();
    let keeps_history = matches!(
        flags.verifier,
        VerifierKind::ChumMatas | VerifierKind::Adaptive | VerifierKind::AdaptiveTimed
    );
    (flags.corrected_termination && keeps_history).then(|| (1.0 - confidence).ln())
}
