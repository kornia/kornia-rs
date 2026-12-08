//! When the sampling loop stops.
//!
//! All RANSAC entry points in this crate share [`AdaptiveCap`], which uses the
//! exact adaptive bound for distinct sampling without replacement
//! ([`adaptive_max_iters`]) in `f64`, with an optional stagnation limit (used
//! only by [`crate::pose::TwoViewEstimator`]'s model-selection homography arm).

use super::draft::draft_flags;
use super::sprt_design::{CorrectedStop, SprtHistory};
use super::Termination;
use crate::ransac::is_valid_confidence;

/// Why a RANSAC sampling loop stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminationReason {
    /// Fewer observations than a minimal sample, or a zero draw budget.
    InsufficientSamples,
    /// An accepted model during sampling matched every observation (100% inlier support).
    FullSupport,
    /// The adaptive without-replacement confidence bound, tightened by accepted
    /// models during sampling, was met before `max_iterations`.
    ConfidenceReached,
    /// Stopped after the configured number of consecutive draws without a new best.
    Stagnation,
    /// Reached the configured maximum number of draws.
    MaxIterations,
}

/// Natural log of the probability that a minimal sample of `sample_size`
/// points drawn without replacement from `population` is all-inlier, given
/// `support` inliers (the hypergeometric `C(support, m) / C(population, m)`).
///
/// Returns `None` when that probability is not strictly between 0 and 1
/// (`support < sample_size`, `sample_size > population`, or `support ==
/// population`), where [`adaptive_max_iters`] leaves its cap unchanged.
#[inline]
pub(crate) fn log_all_inlier_prob(
    support: usize,
    population: usize,
    sample_size: usize,
) -> Option<f64> {
    if support < sample_size || sample_size > population {
        return None;
    }
    let mut log_all_inlier = 0.0;
    for j in 0..sample_size {
        log_all_inlier += ((support - j) as f64).ln() - ((population - j) as f64).ln();
    }
    (log_all_inlier.is_finite() && log_all_inlier < 0.0).then_some(log_all_inlier)
}

/// Recompute the adaptive iteration cap for distinct sampling without
/// replacement. Returns the minimum of `current` and the analytic estimate.
/// Never increases the cap and never returns zero.
#[inline]
pub(crate) fn adaptive_max_iters(
    inlier_count: usize,
    population: usize,
    sample_size: usize,
    confidence: f64,
    current: usize,
) -> usize {
    if inlier_count < sample_size || sample_size > population || !is_valid_confidence(confidence) {
        return current;
    }
    if inlier_count == population {
        return 1;
    }
    let Some(log_all_inlier) = log_all_inlier_prob(inlier_count, population, sample_size) else {
        return current;
    };
    let log_fail_per_draw = (-log_all_inlier.exp()).ln_1p();
    if !log_fail_per_draw.is_finite() || log_fail_per_draw >= 0.0 {
        return current;
    }
    let raw = (-confidence).ln_1p() / log_fail_per_draw;
    if !raw.is_finite() || raw <= 0.0 {
        return current;
    }
    let ceiled = raw.ceil() as usize;
    ceiled.min(current).max(1)
}

/// Unified adaptive stopping policy shared by the generic driver, two-view
/// presets, and PnP preset.
///
/// Every new best tightens `cap` downward using the exact hypergeometric
/// (without-replacement) probability of drawing an all-inlier minimal sample
/// at `confidence`. Full support stops immediately after the current draw (when
/// `confidence` is valid). An optional `stagnation` limit additionally stops
/// after `limit` consecutive draws without a new best. With a minimum
/// support ([`Self::with_min_support`]), a new best below it does not tighten
/// the cap: stopping on a model the caller would reject only fails the run.
#[derive(Debug, Clone)]
pub(crate) struct AdaptiveCap {
    max_draws: usize,
    cap: usize,
    population: usize,
    /// Points an SPRT walk visits: `population`, or every observation when
    /// sampling is filtered ([`Self::on_new_best_filtered`]). The walk's
    /// inlier ratio, which sets the tests' false-rejection probability, is
    /// over these.
    walk_population: usize,
    sample_size: usize,
    confidence: f64,
    stagnation: Option<usize>,
    min_support: usize,
    last_improvement: usize,
    full_support: bool,
    confidence_tightened: bool,
    /// `ln` of the allowed miss probability when the SPRT correction is on.
    sprt_log_eta0: Option<f64>,
    /// Support of the last new best (valid support when filtered).
    last_support: usize,
    /// Draw at which the corrected rule is met; 0 while unused.
    sprt_stop: usize,
    /// History version and support `sprt_stop` was last computed for.
    seen: Option<(u64, usize)>,
    /// Closed tests' terms of the corrected rule, kept across observations.
    corrected: CorrectedStop,
}

impl AdaptiveCap {
    /// A cap of `max_draws` draws, tightened at `confidence`.
    pub(crate) fn new(
        max_draws: usize,
        population: usize,
        sample_size: usize,
        confidence: f64,
    ) -> Self {
        // `fixed_draws` runs the whole budget: an invalid confidence never
        // tightens the cap, stops at full support or applies the correction.
        let confidence = if draft_flags().fixed_draws {
            f64::NAN
        } else {
            confidence
        };
        Self {
            max_draws,
            cap: max_draws,
            population,
            walk_population: population,
            sample_size,
            confidence,
            stagnation: None,
            min_support: 0,
            last_improvement: 0,
            full_support: false,
            confidence_tightened: false,
            sprt_log_eta0: None,
            last_support: 0,
            sprt_stop: 0,
            seen: None,
            corrected: CorrectedStop::default(),
        }
    }

    /// Keep drawing until the SPRT-corrected rule is met as well, with
    /// `eta0_log` the log of the allowed miss probability. Only a cap already
    /// tightened by confidence is corrected.
    pub(crate) fn with_sprt_correction(mut self, eta0_log: f64) -> Self {
        self.sprt_log_eta0 = Some(eta0_log);
        self
    }

    /// The draw at which the SPRT-corrected rule is met; 0 while unused.
    #[cfg(test)]
    pub(crate) fn sprt_stop(&self) -> usize {
        self.sprt_stop
    }

    /// Also stop after `limit` consecutive draws without a new best.
    ///
    /// A no-op under the `fixed_draws` draft flag, which runs the whole budget.
    pub(crate) fn with_stagnation(mut self, limit: usize) -> Self {
        if !draft_flags().fixed_draws {
            self.stagnation = Some(limit);
        }
        self
    }

    /// Tighten the cap only for a new best with at least `min_support`
    /// inliers, the support the caller requires of the returned model.
    pub(crate) fn with_min_support(mut self, min_support: usize) -> Self {
        self.min_support = min_support;
        self
    }

    /// Update the cap when sampling draws uniformly without replacement from a
    /// valid subset of size `self.population` out of `total_population`
    /// observations.
    ///
    /// `valid_support` (inliers inside the sampling subset) drives the
    /// without-replacement confidence bound so un-sampleable observations do
    /// not make stopping optimistic, while `total_support == total_population`
    /// triggers [`TerminationReason::FullSupport`].
    #[inline]
    pub(crate) fn on_new_best_filtered(
        &mut self,
        total_support: usize,
        valid_support: usize,
        total_population: usize,
        draws: usize,
    ) {
        self.last_improvement = draws;
        self.last_support = valid_support;
        self.walk_population = total_population;
        if !is_valid_confidence(self.confidence) {
            return;
        }
        if total_support == total_population && self.population >= self.sample_size {
            self.full_support = true;
            self.cap = self.cap.min(draws.max(1));
            return;
        }
        if total_support < self.min_support {
            return;
        }
        let tightened = adaptive_max_iters(
            valid_support,
            self.population,
            self.sample_size,
            self.confidence,
            self.cap,
        );
        if tightened < self.cap {
            self.cap = tightened;
            self.confidence_tightened = true;
        }
    }
}

#[cfg(test)]
impl AdaptiveCap {
    /// [`Termination::observe_sprt`] as first implemented: the corrected stop
    /// is recomputed, every test's exponent solved, whenever the history or
    /// the support changes, from the first observed draw on. The reference of
    /// the deferred, incremental form.
    fn observe_sprt_reference(&mut self, history: &SprtHistory, _draws: usize) {
        use super::sprt_design::corrected_stop_reference;
        let Some(log_eta0) = self.sprt_log_eta0 else {
            return;
        };
        if !self.confidence_tightened || self.last_support < self.min_support {
            self.sprt_stop = 0;
            self.seen = None;
            return;
        }
        let key = (history.version(), self.last_support);
        if self.seen == Some(key) {
            return;
        }
        self.seen = Some(key);
        self.sprt_stop =
            match log_all_inlier_prob(self.last_support, self.population, self.sample_size) {
                Some(log_p_good) => {
                    let epsilon = self.last_support as f64 / self.walk_population as f64;
                    corrected_stop_reference(history, log_p_good, epsilon, log_eta0).unwrap_or(0)
                }
                None => 0,
            };
    }
}

impl Termination for AdaptiveCap {
    #[inline]
    fn done(&self, draws: usize) -> bool {
        let limit = if self.full_support {
            self.cap
        } else {
            self.cap.max(self.sprt_stop).min(self.max_draws)
        };
        draws >= limit
            || self
                .stagnation
                .is_some_and(|limit| draws.saturating_sub(self.last_improvement) >= limit)
    }

    #[inline]
    fn on_new_best(&mut self, support: usize, draws: usize) {
        self.last_improvement = draws;
        self.last_support = support;
        if !is_valid_confidence(self.confidence) {
            return;
        }
        if support == self.population && self.population >= self.sample_size {
            self.full_support = true;
            // Finish this draw's remaining candidates, then stop.
            self.cap = self.cap.min(draws.max(1));
            return;
        }
        if support < self.min_support {
            return;
        }
        let tightened = adaptive_max_iters(
            support,
            self.population,
            self.sample_size,
            self.confidence,
            self.cap,
        );
        if tightened < self.cap {
            self.cap = tightened;
            self.confidence_tightened = true;
        }
    }

    fn observe_sprt(&mut self, history: &SprtHistory, draws: usize) {
        let Some(log_eta0) = self.sprt_log_eta0 else {
            return;
        };
        if !self.confidence_tightened || self.last_support < self.min_support {
            self.sprt_stop = 0;
            self.seen = None;
            return;
        }
        // `done` stops at `max(cap, sprt_stop)`, so the corrected stop only
        // matters from draw `cap` on (it can only extend the standard rule,
        // TPAMI08 p. 1477). The run observes every draw right before `done`,
        // so solving it from draw `cap - 1` on is in time.
        if draws.saturating_add(1) < self.cap {
            return;
        }
        let key = (history.version(), self.last_support);
        if self.seen == Some(key) {
            return;
        }
        self.seen = Some(key);
        // Samples come from the `population` sampleable observations, while
        // a walk visits all `walk_population` and counts the others as
        // outliers.
        self.sprt_stop =
            match log_all_inlier_prob(self.last_support, self.population, self.sample_size) {
                Some(log_p_good) => {
                    let epsilon = self.last_support as f64 / self.walk_population as f64;
                    self.corrected
                        .stop(history, log_p_good, epsilon, log_eta0)
                        .unwrap_or(0)
                }
                None => 0,
            };
    }

    #[inline]
    fn reason(&self, draws: usize) -> TerminationReason {
        if self.max_draws == 0 || self.population < self.sample_size {
            return TerminationReason::InsufficientSamples;
        }
        if self.full_support {
            return TerminationReason::FullSupport;
        }
        if self
            .stagnation
            .is_some_and(|limit| draws.saturating_sub(self.last_improvement) >= limit)
            && draws < self.cap
        {
            return TerminationReason::Stagnation;
        }
        if self.confidence_tightened && draws >= self.cap && draws < self.max_draws {
            return TerminationReason::ConfidenceReached;
        }
        TerminationReason::MaxIterations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_cap_uses_without_replacement_probability() {
        // q = C(8, 8) / C(10, 8) = 1/45, so 0.999999 confidence needs
        // ceil(log(1-p) / log(1-q)) = 615 draws. The w^k approximation
        // incorrectly gives only 76 draws here.
        let eight = adaptive_max_iters(8, 10, 8, 0.999_999, 10_000);
        assert_eq!(eight, 615);

        // Smaller minimal samples have a higher all-inlier probability for
        // the same inlier population, hence require no more draws.
        let seven = adaptive_max_iters(8, 10, 7, 0.999_999, 10_000);
        assert!(seven < eight, "seven-point cap {seven} must beat {eight}");
    }

    #[test]
    fn test_adaptive_cap_preserves_edge_cases_and_existing_cap() {
        assert_eq!(adaptive_max_iters(7, 10, 8, 0.999, 500), 500);
        assert_eq!(adaptive_max_iters(10, 10, 8, 0.999, 500), 1);
        assert_eq!(adaptive_max_iters(8, 10, 8, 1.0, 500), 500);
        assert_eq!(adaptive_max_iters(8, 10, 8, 0.999_999, 100), 100);
        // NaN disables adaptive stopping, as `RansacConfig::confidence`
        // documents, including at full support.
        assert_eq!(adaptive_max_iters(8, 10, 8, f64::NAN, 500), 500);
        assert_eq!(adaptive_max_iters(10, 10, 8, f64::NAN, 500), 500);
    }

    #[test]
    fn adaptive_cap_ignores_zero_support_and_invalid_confidence() {
        let mut cap = AdaptiveCap::new(1000, 10, 8, 0.999);
        cap.on_new_best(0, 5);
        assert!(!cap.done(999));
        assert_eq!(cap.reason(1000), TerminationReason::MaxIterations);

        let mut disabled = AdaptiveCap::new(50, 10, 4, 1.0);
        disabled.on_new_best(10, 1);
        assert!(!disabled.done(49));
        assert!(disabled.done(50));
        assert_eq!(disabled.reason(50), TerminationReason::MaxIterations);
    }

    #[test]
    fn adaptive_cap_reports_full_support_and_confidence_reached() {
        let mut cap = AdaptiveCap::new(1000, 50, 4, 0.99);
        cap.on_new_best(50, 3);
        assert!(cap.done(3));
        assert_eq!(cap.reason(3), TerminationReason::FullSupport);

        let mut cap2 = AdaptiveCap::new(1000, 10, 8, 0.999_999);
        cap2.on_new_best(8, 1);
        assert!(!cap2.done(614) && cap2.done(615));
        assert_eq!(cap2.reason(615), TerminationReason::ConfidenceReached);
        cap2.on_new_best(9, 3);
        assert!(!cap2.done(61) && cap2.done(62));
        assert_eq!(cap2.reason(62), TerminationReason::ConfidenceReached);
    }

    #[test]
    fn adaptive_cap_keeps_drawing_below_the_minimum_support() {
        let mut cap = AdaptiveCap::new(1000, 10, 8, 0.999_999).with_min_support(9);
        // Support 8 would cap the run at 615 draws; below the minimum it
        // leaves the cap alone.
        cap.on_new_best(8, 1);
        assert!(!cap.done(999) && cap.done(1000));
        // At the minimum the cap tightens as without one.
        cap.on_new_best(9, 3);
        assert!(!cap.done(61) && cap.done(62));
        assert_eq!(cap.reason(62), TerminationReason::ConfidenceReached);
    }

    #[test]
    fn adaptive_cap_stagnation_counts_draws_since_the_last_best() {
        let mut cap = AdaptiveCap::new(10_000, 1000, 4, 0.99).with_stagnation(200);
        assert!(!cap.done(199));
        assert!(cap.done(200));
        assert_eq!(cap.reason(200), TerminationReason::Stagnation);
        cap.on_new_best(10, 150);
        assert!(!cap.done(349));
        assert!(cap.done(350));
        assert_eq!(cap.reason(350), TerminationReason::Stagnation);
    }

    #[test]
    fn adaptive_cap_filtered_uses_valid_support_and_distinguishes_full_support() {
        // 10 total points, 6 sampleable (4 un-sampleable), sample_size = 4.
        let mut cap = AdaptiveCap::new(1000, 6, 4, 0.999);
        // 7 total inliers, but only 3 of them are sampleable (< sample_size = 4):
        // must NOT tighten the cap.
        cap.on_new_best_filtered(7, 3, 10, 1);
        assert!(!cap.done(999));
        assert_eq!(cap.reason(1000), TerminationReason::MaxIterations);

        // All 6 sampleable points are inliers, but 2 un-sampleable points are not
        // (total_support = 8 < 10): stops via ConfidenceReached, not FullSupport.
        cap.on_new_best_filtered(8, 6, 10, 2);
        assert!(cap.done(2));
        assert_eq!(cap.reason(2), TerminationReason::ConfidenceReached);

        // When all 10 observations are inliers, reports FullSupport.
        let mut cap_full = AdaptiveCap::new(1000, 6, 4, 0.999);
        cap_full.on_new_best_filtered(10, 6, 10, 2);
        assert!(cap_full.done(2));
        assert_eq!(cap_full.reason(2), TerminationReason::FullSupport);
    }

    /// The deferred, incremental corrected stop makes the original's `done`
    /// decision at every draw, over 200 seeded runs of random SPRT histories
    /// (`A = inf` tests and same-draw pushes included), support sequences
    /// (filtered, below the minimum, full) and rejected samples. The run
    /// observes every draw; the original was observed on fitted draws only.
    #[test]
    fn deferred_corrected_stop_decides_as_the_original() {
        use crate::ransac::engine::sprt_design::{optimal_threshold, SprtTest};
        use rand::{rngs::StdRng, RngExt, SeedableRng};
        let mut extended = 0;
        for case in 0..200u64 {
            let mut rng = StdRng::seed_from_u64(case);
            let population = rng.random_range(20..2000usize);
            let sample_size = [1, 3, 4, 5, 7, 8][rng.random_range(0..6usize)];
            let confidence = [0.9, 0.99, 0.999, 0.9999][rng.random_range(0..4usize)];
            let max_draws = rng.random_range(50..5000usize);
            let min_support = if rng.random_bool(0.3) {
                rng.random_range(0..population / 2)
            } else {
                0
            };
            let total = if rng.random_bool(0.3) {
                population + rng.random_range(1..population)
            } else {
                population
            };
            let fit_rate = rng.random_range(0.2..1.0);
            let mut new = AdaptiveCap::new(max_draws, population, sample_size, confidence)
                .with_min_support(min_support)
                .with_sprt_correction((1.0 - confidence).ln());
            let mut old = new.clone();
            let mut history = SprtHistory::new();
            let mut support = 0usize;
            let mut draws = 0usize;
            loop {
                let done = new.done(draws);
                assert_eq!(done, old.done(draws), "case {case}, draw {draws}");
                if done {
                    break;
                }
                draws += 1;
                if rng.random_bool(fit_rate) {
                    if history.tests().is_empty() || rng.random_bool(0.02) {
                        for _ in 0..rng.random_range(1..=2usize) {
                            let epsilon = rng.random_range(0.01..0.95);
                            let delta = if rng.random_bool(0.15) {
                                epsilon
                            } else {
                                rng.random_range(0.001..epsilon)
                            };
                            let t_m = rng.random_range(10.0..2000.0);
                            let m_s = rng.random_range(0.5..4.0);
                            history.push(SprtTest {
                                epsilon,
                                delta,
                                a: optimal_threshold(t_m, m_s, epsilon, delta),
                                start_draw: draws,
                            });
                        }
                    }
                    if support < population && rng.random_bool(0.04) {
                        let step = rng.random_range(1..=population / 4 + 1);
                        support = (support + step).min(population);
                        if total == population {
                            new.on_new_best(support, draws);
                            old.on_new_best(support, draws);
                        } else {
                            let outside = rng.random_range(0..=total - population);
                            for cap in [&mut new, &mut old] {
                                cap.on_new_best_filtered(support + outside, support, total, draws);
                            }
                        }
                    }
                    old.observe_sprt_reference(&history, draws);
                }
                new.observe_sprt(&history, draws);
                if draws + 1 >= new.cap {
                    assert_eq!(new.sprt_stop, old.sprt_stop, "case {case}, draw {draws}");
                }
            }
            assert_eq!(new.reason(draws), old.reason(draws), "case {case}");
            extended += (draws > old.cap) as usize;
        }
        // The correction decided the stop in most runs (191 of 200).
        assert!(extended >= 150, "{extended} runs past the standard cap");
    }
}
