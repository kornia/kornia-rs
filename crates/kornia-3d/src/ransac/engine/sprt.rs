//! Wald's SPRT as a [`Verifier`] for raw minimal candidates.

use super::{PointResidual, Verifier, VerifyContext, Workspace};
use crate::ransac::sprt::{SPRTConfig, DEFAULT_BETA, DEFAULT_CHANCE_PROB};
use rand::{seq::SliceRandom, Rng, RngExt};

/// Draws between reshuffles of the base evaluation order.
const RESHUFFLE_PERIOD: usize = 16;

/// Sequential probability ratio test over residuals computed on demand.
///
/// Points are visited in a random order: one base permutation, reshuffled
/// every [`RESHUFFLE_PERIOD`] draws and rotated by a random offset for every
/// candidate. That is O(1) per candidate instead of an O(n) shuffle (at
/// n = 600 the shuffle alone costs ~2 µs, more than the point evaluations it
/// saves on a typical rejected hypothesis), and rotation keeps the per-visit
/// marginal distribution the drift analysis relies on: each point occupies
/// each visit slot with probability 1/n.
///
/// The reshuffle runs once per *candidate* on qualifying draws, so a draw
/// with several roots reshuffles several times. Both legacy SPRT loops did
/// this, and their seeded outputs depend on it; changing it to once per draw
/// changes the RNG stream.
///
/// A passing candidate has had every residual written to
/// [`Workspace::residuals`], so exact scoring can reuse them.
///
/// The decision threshold is fixed for the run, and the LLR steps change
/// only with the incumbent's support, so both are computed once and cached.
///
/// Before a reliable incumbent exists, a candidate is not rejected within
/// its first `grace` points, but the evidence from them counts: from the
/// end of the grace period on, the candidate is rejected as soon as its LLR
/// is above the threshold, wherever the walk first crossed it. A prior above
/// the true inlier ratio therefore rejects good models (at the default
/// prior, capped at 0.3, once that ratio is below about 15 %); a lower prior
/// avoids it.
pub(crate) struct SprtVerifier<const INCLUSIVE: bool> {
    config: SPRTConfig,
    threshold: f64,
    sample_size: usize,
    order: Vec<usize>,
    reshuffle_phase: usize,
    /// Wald's decision threshold `A`, fixed for the run.
    decision_threshold: f64,
    /// The support the cached steps were computed for: the incumbent's once
    /// it is reliable, 0 while the prior is used.
    steps_support: Option<usize>,
    inlier_step: f64,
    outlier_step: f64,
    /// The LLR above which the cached steps reject: `decision_threshold`,
    /// or `+∞` when they cannot tell a good model from a bad one.
    reject_above: f64,
}

impl<const INCLUSIVE: bool> SprtVerifier<INCLUSIVE> {
    /// Verify candidates against `config` with an inclusive (`<=`) or strict
    /// (`<`) residual test matching the active scorer.
    ///
    /// The point order is reshuffled on draws where
    /// `draws % RESHUFFLE_PERIOD == reshuffle_phase`: the generic driver
    /// counted draws from zero (`reshuffle_phase = 1`), the PnP loop from one
    /// (`reshuffle_phase = 0`).
    ///
    /// `config` must be valid ([`SPRTConfig::is_valid`]); callers fall back
    /// to unverified scoring otherwise. `population` is the problem's number
    /// of observations.
    pub(crate) fn new(
        config: SPRTConfig,
        threshold: f64,
        population: usize,
        sample_size: usize,
        reshuffle_phase: usize,
    ) -> Self {
        Self {
            config,
            threshold,
            sample_size,
            order: (0..population).collect(),
            reshuffle_phase,
            decision_threshold: config.calculate_threshold(DEFAULT_BETA),
            steps_support: None,
            inlier_step: 0.0,
            outlier_step: 0.0,
            reject_above: f64::INFINITY,
        }
    }

    /// The LLR steps for an incumbent with `best_support` inliers and the
    /// LLR above which they reject, cached until the support they depend on
    /// changes.
    ///
    /// They need the inlier ratio `eps`. Once a model with at least a
    /// minimal sample's support exists, use its *observed* ratio, never
    /// clamped up to the prior: a prior above the true ratio makes even a
    /// good hypothesis look bad. Before that, cap the caller's prior at 0.3:
    /// an optimistic prior gives good hypotheses a positive LLR drift, so
    /// SPRT would reject the very models it should find.
    ///
    /// The test needs `eps` above the chance that a bad model matches a
    /// point ([`DEFAULT_CHANCE_PROB`]). At or below it, an inlier would count
    /// as evidence *against* the model, so a perfect model would be the first
    /// rejected; such steps never reject, and every candidate is scored.
    #[inline]
    fn llr_steps(&mut self, best_support: usize, reliable: bool) -> (f64, f64, f64) {
        let support = if reliable { best_support } else { 0 };
        if self.steps_support != Some(support) {
            let n = self.order.len();
            let eps = if reliable {
                (best_support as f64 / n as f64).clamp(0.05, 0.95)
            } else {
                self.config.epsilon.min(0.3)
            };
            let eps = eps.clamp(1e-10, 1.0 - 1e-10);
            let delta = DEFAULT_CHANCE_PROB.clamp(1e-10, 1.0 - 1e-10);
            if eps > delta {
                self.inlier_step = (delta / eps).ln();
                self.outlier_step = ((1.0 - delta) / (1.0 - eps)).ln();
                self.reject_above = self.decision_threshold;
            } else {
                self.inlier_step = 0.0;
                self.outlier_step = 0.0;
                self.reject_above = f64::INFINITY;
            }
            self.steps_support = Some(support);
        }
        (self.inlier_step, self.outlier_step, self.reject_above)
    }
}

impl<P: PointResidual, R: Rng, const INCLUSIVE: bool> Verifier<P, R> for SprtVerifier<INCLUSIVE> {
    const USES_RESIDUALS: bool = true;

    fn verify(
        &mut self,
        problem: &P,
        model: &P::Model,
        cx: &VerifyContext,
        ws: &mut Workspace,
        rng: &mut R,
    ) -> bool {
        let n = self.order.len();
        debug_assert_eq!(
            n,
            problem.num_observations(),
            "SPRT was built for another population"
        );
        let reliable = cx.best_support >= self.sample_size;
        let (inlier_step, outlier_step, reject_above) = self.llr_steps(cx.best_support, reliable);
        // Before a reliable incumbent exists the prior is unverified: every
        // hypothesis gets a minimum look at the data before rejection, so a
        // few early outliers cannot reject a good model. The look does not
        // help against a prior far above the true inlier ratio.
        let grace = if reliable {
            0
        } else {
            (n / 4).max(self.sample_size * 4)
        };

        if cx.draws % RESHUFFLE_PERIOD == self.reshuffle_phase {
            self.order.shuffle(rng);
        }
        let start = rng.random_range(0..n);

        // Bounding the residuals by the problem's size lets one index check
        // cover both the residual and the observation lookup. `run` gives
        // this verifier one slot per observation, so the slice is in bounds.
        let residuals = &mut ws.residuals[..problem.num_observations()];
        let mut llr = 0.0;
        for k in 0..n {
            let index = self.order[(start + k) % n];
            // Lazy residuals: a rejected hypothesis never touches the rest.
            let residual = problem.residual(model, index);
            residuals[index] = residual;
            let is_inlier = if INCLUSIVE {
                residual.is_finite() && residual <= self.threshold
            } else {
                residual < self.threshold
            };
            llr += if is_inlier { inlier_step } else { outlier_step };
            // The LLR keeps accumulating through the grace period; the
            // decision applies from its last point on. (`SPRTState` stops
            // at the first crossing, which would let a candidate that
            // crossed early pass.)
            if llr > reject_above && k + 1 >= grace {
                return false;
            }
        }
        ws.residuals_complete = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::engine::Problem;
    use rand::{rngs::StdRng, SeedableRng};

    /// Fixed residuals per observation; the model is ignored.
    struct Fixed(Vec<f64>);

    impl Problem for Fixed {
        type Model = ();

        fn num_observations(&self) -> usize {
            self.0.len()
        }

        fn sample_size(&self) -> usize {
            4
        }

        fn fit_minimal(&mut self, _sample: &[usize]) {}

        fn candidates(&self) -> &[()] {
            &[]
        }
    }

    impl PointResidual for Fixed {
        fn residual(&self, _model: &(), index: usize) -> f64 {
            self.0[index]
        }
    }

    /// Verifies one candidate before any incumbent exists (threshold 1, a
    /// minimal sample of 4), visiting the points in the order `seed` draws.
    fn verify_first(residuals: &[f64], epsilon: f64, delta: f64, seed: u64) -> bool {
        let n = residuals.len();
        let problem = Fixed(residuals.to_vec());
        let mut verifier =
            SprtVerifier::<false>::new(SPRTConfig::new(epsilon, delta), 1.0, n, 4, 1);
        let mut ws = Workspace::new(Vec::new());
        ws.residuals = vec![0.0; n];
        let cx = VerifyContext {
            draws: 1,
            best_support: 0,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        verifier.verify(&problem, &(), &cx, &mut ws, &mut rng)
    }

    /// 32 points give a 16-point grace period. A candidate with no inlier
    /// crosses every boundary below within it (the default δ = 0.01 at the
    /// 15th point); the walk used to stop there, so the candidate passed.
    #[test]
    fn crossing_during_grace_still_rejects() {
        let outliers = [10.0; 32];
        for delta in [0.01, 0.1, 0.5, 0.9] {
            for seed in 0..8 {
                assert!(
                    !verify_first(&outliers, 0.5, delta, seed),
                    "δ = {delta}, seed {seed}"
                );
            }
        }
    }

    /// A larger δ lowers the decision boundary, so it rejects at least what a
    /// smaller one rejects (same visiting order).
    #[test]
    fn rejection_is_monotone_in_delta() {
        let mut residuals = [10.0; 32];
        residuals[..4].fill(0.0);
        let mut rejected_strict = 0;
        for seed in 0..64 {
            let strict = !verify_first(&residuals, 0.5, 0.1, seed);
            let loose = !verify_first(&residuals, 0.5, 0.9, seed);
            assert!(
                !strict || loose,
                "seed {seed}: δ = 0.1 rejects, δ = 0.9 admits"
            );
            rejected_strict += strict as usize;
        }
        assert!(rejected_strict > 0);
    }

    /// With a prior at or below the chance that a bad model matches a point,
    /// inliers would count against a model; such a prior never rejects, and
    /// every residual is written for exact scoring.
    #[test]
    fn prior_at_or_below_chance_never_rejects() {
        for epsilon in [0.01, 0.04, DEFAULT_CHANCE_PROB] {
            for r in [[0.0; 32], [10.0; 32]] {
                assert!(verify_first(&r, epsilon, 0.01, 0), "ε = {epsilon}");
            }
        }
        // Just above the chance rate, inliers count for the model again.
        assert!(verify_first(&[0.0; 32], 0.06, 0.01, 0));
        assert!(!verify_first(&[10.0; 32], 0.06, 0.9, 0));
    }
}
