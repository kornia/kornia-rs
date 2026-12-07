//! When the sampling loop stops.
//!
//! All RANSAC entry points in this crate share [`AdaptiveCap`], which uses the
//! exact adaptive bound for distinct sampling without replacement
//! ([`adaptive_max_iters`]) in `f64`, with an optional stagnation limit (used
//! only by [`crate::pose::TwoViewEstimator`]'s model-selection homography arm).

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
    /// The sampler's own stopping rule fired (BANSAC with a
    /// `stop_threshold`, see [`crate::ransac::BansacParams`]): a heuristic,
    /// independent of the adaptive bound's confidence.
    SamplerConverged,
}

/// Recompute the adaptive iteration cap for distinct sampling without
/// replacement. Returns the minimum of `current` and the analytic estimate.
/// Never increases the cap and never returns zero.
///
/// `uniform_share` scales the per-draw probability of an all-inlier sample:
/// 1.0 for uniform sampling, λ when only a fraction λ of the draws is
/// uniform and the rest is guided (the bound then holds for the uniform
/// share alone). Full support still returns 1: every sample is all-inlier.
#[inline]
pub(crate) fn adaptive_max_iters(
    inlier_count: usize,
    population: usize,
    sample_size: usize,
    confidence: f64,
    current: usize,
    uniform_share: f64,
) -> usize {
    if inlier_count < sample_size || sample_size > population || !is_valid_confidence(confidence) {
        return current;
    }
    if inlier_count == population {
        return 1;
    }
    let mut log_all_inlier = 0.0;
    for j in 0..sample_size {
        log_all_inlier += ((inlier_count - j) as f64).ln() - ((population - j) as f64).ln();
    }
    if !log_all_inlier.is_finite() || log_all_inlier >= 0.0 {
        return current;
    }
    let log_fail_per_draw = (-(uniform_share * log_all_inlier.exp())).ln_1p();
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
///
/// With a uniform fraction λ ([`Self::with_uniform_fraction`]) the bound
/// counts only the uniform share of a guided sampler's draws. The draft
/// `fixed_draws` flag makes the cap run its whole budget.
#[derive(Debug, Clone)]
pub(crate) struct AdaptiveCap {
    max_draws: usize,
    cap: usize,
    population: usize,
    sample_size: usize,
    confidence: f64,
    stagnation: Option<usize>,
    min_support: usize,
    last_improvement: usize,
    full_support: bool,
    confidence_tightened: bool,
    /// Multiplier of the all-inlier probability per draw (see
    /// [`adaptive_max_iters`]).
    uniform_share: f64,
    /// Run every draw of the budget (draft `fixed_draws`).
    fixed: bool,
}

impl AdaptiveCap {
    /// A cap of `max_draws` draws, tightened at `confidence`.
    pub(crate) fn new(
        max_draws: usize,
        population: usize,
        sample_size: usize,
        confidence: f64,
    ) -> Self {
        Self {
            max_draws,
            cap: max_draws,
            population,
            sample_size,
            confidence,
            stagnation: None,
            min_support: 0,
            last_improvement: 0,
            full_support: false,
            confidence_tightened: false,
            uniform_share: 1.0,
            fixed: super::draft::draft_flags().fixed_draws,
        }
    }

    /// Count only the uniform share `lambda` of the draws in the bound, for a
    /// guided sampler that draws uniformly with probability `lambda`. A
    /// non-positive `lambda` keeps the plain bound.
    pub(crate) fn with_uniform_fraction(mut self, lambda: f64) -> Self {
        if lambda > 0.0 {
            self.uniform_share = lambda;
        }
        self
    }

    /// Run exactly `max_draws` draws: no confidence, full-support,
    /// stagnation or sampler stop. Production caps take this from the draft
    /// `fixed_draws` flag; tests set it here.
    #[cfg(test)]
    pub(crate) fn with_fixed_draws(mut self, fixed: bool) -> Self {
        self.fixed = fixed;
        self
    }

    /// Whether the budget or the population leaves nothing to sample.
    #[inline]
    fn insufficient(&self) -> bool {
        self.max_draws == 0 || self.population < self.sample_size
    }

    /// Also stop after `limit` consecutive draws without a new best.
    pub(crate) fn with_stagnation(mut self, limit: usize) -> Self {
        self.stagnation = Some(limit);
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
        if self.fixed || !is_valid_confidence(self.confidence) {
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
            self.uniform_share,
        );
        if tightened < self.cap {
            self.cap = tightened;
            self.confidence_tightened = true;
        }
    }
}

impl Termination for AdaptiveCap {
    #[inline]
    fn done(&self, draws: usize) -> bool {
        if self.fixed {
            return draws >= self.max_draws;
        }
        draws >= self.cap
            || self
                .stagnation
                .is_some_and(|limit| draws.saturating_sub(self.last_improvement) >= limit)
    }

    #[inline]
    fn on_new_best(&mut self, support: usize, draws: usize) {
        self.last_improvement = draws;
        if self.fixed || !is_valid_confidence(self.confidence) {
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
            self.uniform_share,
        );
        if tightened < self.cap {
            self.cap = tightened;
            self.confidence_tightened = true;
        }
    }

    #[inline]
    fn reason(&self, draws: usize) -> TerminationReason {
        if self.insufficient() {
            return TerminationReason::InsufficientSamples;
        }
        if self.fixed {
            return TerminationReason::MaxIterations;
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

    #[inline]
    fn allows_sampler_stop(&self) -> bool {
        !self.fixed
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
        let eight = adaptive_max_iters(8, 10, 8, 0.999_999, 10_000, 1.0);
        assert_eq!(eight, 615);

        // Smaller minimal samples have a higher all-inlier probability for
        // the same inlier population, hence require no more draws.
        let seven = adaptive_max_iters(8, 10, 7, 0.999_999, 10_000, 1.0);
        assert!(seven < eight, "seven-point cap {seven} must beat {eight}");
    }

    #[test]
    fn test_adaptive_cap_preserves_edge_cases_and_existing_cap() {
        assert_eq!(adaptive_max_iters(7, 10, 8, 0.999, 500, 1.0), 500);
        assert_eq!(adaptive_max_iters(10, 10, 8, 0.999, 500, 1.0), 1);
        assert_eq!(adaptive_max_iters(8, 10, 8, 1.0, 500, 1.0), 500);
        assert_eq!(adaptive_max_iters(8, 10, 8, 0.999_999, 100, 1.0), 100);
        // NaN disables adaptive stopping, as `RansacConfig::confidence`
        // documents, including at full support.
        assert_eq!(adaptive_max_iters(8, 10, 8, f64::NAN, 500, 1.0), 500);
        assert_eq!(adaptive_max_iters(10, 10, 8, f64::NAN, 500, 1.0), 500);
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

    #[test]
    fn uniform_share_scales_the_all_inlier_probability() {
        assert_eq!(
            adaptive_max_iters(60, 100, 7, 0.999_999, usize::MAX, 1.0),
            566
        );
        assert_eq!(
            adaptive_max_iters(60, 100, 7, 0.999_999, usize::MAX, 0.25),
            2284
        );
        let mut cap = AdaptiveCap::new(10_000, 100, 7, 0.999_999).with_uniform_fraction(0.25);
        cap.on_new_best(60, 1);
        assert!(!cap.done(2283) && cap.done(2284));
        let mut zero = AdaptiveCap::new(10_000, 100, 7, 0.999_999).with_uniform_fraction(0.0);
        zero.on_new_best(60, 1);
        assert!(!zero.done(565) && zero.done(566));
        // Full support stops at once whatever the share: every sample is
        // all-inlier.
        assert_eq!(adaptive_max_iters(10, 10, 8, 0.999, 500, 0.25), 1);
    }

    #[test]
    fn fixed_draws_ignores_every_early_stop() {
        let fixed = || AdaptiveCap::new(300, 50, 4, 0.99).with_fixed_draws(true);
        let mut full = fixed();
        full.on_new_best(50, 3);
        let mut confident = fixed();
        confident.on_new_best(45, 3);
        let stagnating = fixed().with_stagnation(5);
        for cap in [full, confident, stagnating] {
            assert!(!cap.done(299) && cap.done(300));
            assert_eq!(cap.reason(300), TerminationReason::MaxIterations);
            assert!(!cap.allows_sampler_stop());
        }
        assert_eq!(
            AdaptiveCap::new(0, 50, 4, 0.99)
                .with_fixed_draws(true)
                .reason(0),
            TerminationReason::InsufficientSamples
        );
    }
}
