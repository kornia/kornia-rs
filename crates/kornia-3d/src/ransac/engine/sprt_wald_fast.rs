//! Wald's SPRT with `main`'s decision rule ([`super::SprtVerifier`]) on the
//! chunked SIMD walk.

use super::sprt_walk::{ChunkWalk, ChunkWalker, SprtStats, WalkOutcome};
use super::{Verifier, VerifyContext, Workspace};
use crate::ransac::sprt::{SPRTConfig, DEFAULT_BETA, DEFAULT_CHANCE_PROB};
use rand::Rng;

/// [`super::SprtVerifier`]'s decision rule on the chunked walk of the other
/// SPRT verifiers ([`ChunkWalker`]).
///
/// The rule is `main`'s: a fixed threshold `ln A = ln((1 - beta) / alpha)`,
/// `delta` = [`DEFAULT_CHANCE_PROB`], `epsilon` the prior (capped at 0.3)
/// until the best support reaches a minimal sample, then that support's
/// inlier ratio, no rejection when `epsilon <= delta`, and before a reliable
/// incumbent a grace of `max(n / 4, 4 m)` points in which the ratio
/// accumulates but does not reject.
///
/// It differs from `main`'s verifier in how it walks, not in what it
/// decides per point:
/// - the walk counts chunks of [`super::sprt_walk::CHUNK`] points with the
///   preset scorer's SIMD inlier test, and decides at chunk ends, so a
///   rejection can come up to a chunk later, and a grace that is not a chunk
///   end lasts until the next one;
/// - like the other chunk-walk verifiers, it also rejects a candidate that
///   can no longer reach the best support (the exact bound), which `main`'s
///   verifier does not;
/// - it writes no residuals: an accepted candidate is scored again by the
///   preset scorer;
/// - while its steps cannot reject (`epsilon <= delta`) it passes every
///   candidate without a walk, which would only apply the exact bound that
///   the scorer's pruning applies anyway;
/// - its visit order has its own generator, so it never draws from the run's.
///
/// The run stops as without a verifier (no SPRT-corrected stop).
pub(crate) struct WaldFastVerifier<L> {
    config: SPRTConfig,
    sample_size: usize,
    walker: ChunkWalker<L>,
    /// Wald's decision threshold `ln A`, fixed for the run.
    decision_threshold: f64,
    /// The support the cached steps were computed for: the incumbent's once
    /// it is reliable, 0 while the prior is used.
    steps_support: Option<usize>,
    inlier_step: f64,
    outlier_step: f64,
    /// The LLR above which the cached steps reject: `decision_threshold`,
    /// or `+inf` when they cannot tell a good model from a bad one.
    reject_above: f64,
    stats: SprtStats,
}

impl<L> WaldFastVerifier<L> {
    /// Verify candidates against `config` (valid, [`SPRTConfig::is_valid`])
    /// for `population` points and minimal samples of `sample_size`, with
    /// the inlier test of the problem it verifies
    /// ([`ChunkWalk::chunk_inliers`]).
    pub(crate) fn new(config: SPRTConfig, population: usize, sample_size: usize) -> Self {
        Self {
            config,
            sample_size,
            walker: ChunkWalker::new(population),
            decision_threshold: config.calculate_threshold(DEFAULT_BETA),
            steps_support: None,
            inlier_step: 0.0,
            outlier_step: 0.0,
            reject_above: f64::INFINITY,
            stats: SprtStats {
                warmup_done: true,
                ..SprtStats::default()
            },
        }
    }

    /// Counters and the current steps' design: `epsilon` and `delta` of the
    /// steps, `a = exp(ln A)` (`+inf` when they never reject) and `active`
    /// whether they can reject. No test is designed (`tests_designed` = 0).
    pub(crate) fn stats(&self) -> SprtStats {
        self.stats
    }

    /// [`super::SprtVerifier`]'s LLR steps, verbatim: for an incumbent with
    /// `best_support` inliers, the steps and the LLR above which they reject,
    /// cached until the support they depend on changes.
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
            let n = self.walker.len();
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
            self.stats.epsilon = eps;
            self.stats.delta = delta;
            self.stats.a = self.reject_above.exp();
            self.stats.active = self.reject_above.is_finite();
        }
        (self.inlier_step, self.outlier_step, self.reject_above)
    }

    /// The walk's steps and grace for an incumbent with `best_support`
    /// inliers: before a reliable incumbent exists the prior is unverified,
    /// so every hypothesis gets a minimum look at the data,
    /// `max(n / 4, 4 m)` points, before rejection.
    fn test_for(&mut self, best_support: usize) -> ((f64, f64, f64), usize) {
        let reliable = best_support >= self.sample_size;
        let steps = self.llr_steps(best_support, reliable);
        let grace = if reliable {
            0
        } else {
            (self.walker.len() / 4).max(self.sample_size * 4)
        };
        (steps, grace)
    }
}

impl<P: ChunkWalk, R: Rng> Verifier<P, R> for WaldFastVerifier<P::Layout> {
    fn verify(
        &mut self,
        problem: &P,
        model: &P::Model,
        cx: &VerifyContext,
        _ws: &mut Workspace,
        _rng: &mut R,
    ) -> bool {
        debug_assert_eq!(
            self.walker.len(),
            problem.num_observations(),
            "SPRT was built for another population"
        );
        self.stats.models_verified += 1;
        self.stats.draws = cx.draws as u64;
        let (steps, grace) = self.test_for(cx.best_support);
        // Steps that cannot reject only pay for the visit order.
        if !steps.2.is_finite() {
            return true;
        }
        let outcome = self.walker.walk(
            problem,
            model,
            Some(steps),
            grace,
            cx.best_support,
            &mut self.stats.points_evaluated,
        );
        match outcome {
            WalkOutcome::Accepted { .. } => true,
            WalkOutcome::RejectedBound => {
                self.stats.bound_rejections += 1;
                false
            }
            WalkOutcome::RejectedSprt { .. } => {
                self.stats.sprt_rejections += 1;
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::sprt_walk::test_problem::Flags;
    use super::super::sprt_walk::{chunk_walk, CHUNK};
    use super::super::SprtVerifier;
    use super::*;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    /// The prior and `alpha` of the `verifier=wald` and `verifier=wald-fast`
    /// arms.
    fn config() -> SPRTConfig {
        SPRTConfig::new(0.5, 0.01)
    }

    /// Minimal sample size of the tests.
    const M: usize = 4;

    /// `Some((tested, inliers))` where the per-point Wald rule with `steps`
    /// and `grace` rejects `visits` (inlier flags in visit order), evaluated
    /// after every point, or at chunk ends only (the positions `chunk_walk`
    /// checks), or `None` when it accepts. The ratio accumulates point by
    /// point, as `main`'s verifier sums it.
    fn per_point_wald(
        visits: &[bool],
        (inlier_step, outlier_step, reject_above): (f64, f64, f64),
        grace: usize,
        chunk_ends_only: bool,
    ) -> Option<(usize, usize)> {
        let n = visits.len();
        let mut llr = 0.0;
        let mut inliers = 0;
        for (k, &inlier) in visits.iter().enumerate() {
            llr += if inlier { inlier_step } else { outlier_step };
            inliers += inlier as usize;
            let tested = k + 1;
            let checked = !chunk_ends_only || tested % CHUNK == 0 || tested == n;
            if checked && llr > reject_above && tested >= grace {
                return Some((tested, inliers));
            }
        }
        None
    }

    /// The verifier's steps reproduce `main`'s verifier, decision by
    /// decision: `main`'s `llr_steps` is private to the frozen `sprt.rs`, so
    /// both verifiers judge the same visit sequences. `main`'s order is the
    /// input order (no reshuffle on draw 2) from the start its generator
    /// draws, which a twin generator predicts; the residuals it wrote show
    /// how far it walked. The sequences put `j` inliers first, then
    /// outliers, for every `j`, and the incumbents cover the capped prior
    /// (no and an unreliable incumbent), `epsilon <= delta` (never rejects),
    /// an ordinary ratio and both clamps.
    #[test]
    fn wald_fast_llr_steps_match_main() {
        const N: usize = 200;
        for best_support in [0, M - 1, M, 30, 120, 199] {
            let mut fast = WaldFastVerifier::<Vec<bool>>::new(config(), N, M);
            let (steps, grace) = fast.test_for(best_support);
            let reliable = best_support >= M;
            assert_eq!(grace, if reliable { 0 } else { N / 4 });
            let stats = fast.stats();
            assert_eq!(stats.delta, DEFAULT_CHANCE_PROB);
            assert_eq!(stats.active, stats.epsilon > stats.delta);
            assert_eq!(stats.tests_designed, 0);
            let mut rejections = 0;
            for j in 0..=N {
                let seed = (best_support * (N + 1) + j) as u64;
                let start = StdRng::seed_from_u64(seed).random_range(0..N);
                let mut flags = vec![false; N];
                for k in 0..j {
                    flags[(start + k) % N] = true;
                }
                let problem = Flags::new(flags);
                let mut main = SprtVerifier::new(config(), 1.0, N, M, 1);
                let mut ws = Workspace::new(Vec::new());
                ws.residuals = vec![f64::NAN; N];
                let cx = VerifyContext {
                    draws: 2,
                    fitted_draws: 2,
                    best_support,
                    incumbent_support: best_support,
                    fit_seconds: 0.0,
                };
                let mut rng = StdRng::seed_from_u64(seed);
                let accepted = Verifier::<Flags, StdRng>::verify(
                    &mut main,
                    &problem,
                    &(),
                    &cx,
                    &mut ws,
                    &mut rng,
                );
                let walked = ws.residuals.iter().filter(|r| !r.is_nan()).count();
                let visits: Vec<bool> = (0..N).map(|k| k < j).collect();
                let expected = per_point_wald(&visits, steps, grace, false);
                let case = format!("best support {best_support}, {j} inliers first");
                assert_eq!(accepted, expected.is_none(), "{case}");
                assert_eq!(walked, expected.map_or(N, |(tested, _)| tested), "{case}");
                rejections += expected.is_some() as usize;
            }
            assert_eq!(rejections > 0, stats.active, "best support {best_support}");
        }
    }

    /// A verifier whose current test cannot reject passes a candidate without
    /// walking it: wald-fast with `epsilon <= delta` (8 of 200 inliers
    /// clamps to `epsilon = delta`) and a Chum-Matas test with `A = inf`
    /// count no point and build no layout, although the exact bound would
    /// have rejected the all-outlier candidate. Once wald-fast's steps can
    /// reject, the same candidate is walked and rejected.
    #[test]
    fn non_rejecting_verifiers_walk_nothing() {
        use super::super::sprt_cm08::{ChumMatasVerifier, Cm08Params};
        use super::super::sprt_walk::SprtCosts;
        const N: usize = 200;
        /// `v`'s verdict on `problem` with an incumbent of `best_support`.
        fn verify<V: Verifier<Flags, StdRng>>(
            v: &mut V,
            problem: &Flags,
            best_support: usize,
        ) -> bool {
            let cx = VerifyContext {
                draws: 1,
                fitted_draws: 1,
                best_support,
                incumbent_support: best_support,
                fit_seconds: 0.0,
            };
            let mut ws = Workspace::new(Vec::new());
            v.verify(problem, &(), &cx, &mut ws, &mut StdRng::seed_from_u64(0))
        }

        let outliers = Flags::first(N, 0);
        let mut fast = WaldFastVerifier::<Vec<bool>>::new(config(), N, M);
        assert!(verify(&mut fast, &outliers, 8));
        let stats = fast.stats();
        assert!(!stats.active);
        assert_eq!((stats.points_evaluated, stats.bound_rejections), (0, 0));
        assert_eq!(outliers.layouts.get(), 0);
        assert!(!verify(&mut fast, &outliers, 60));
        assert!(fast.stats().points_evaluated > 0);
        assert_eq!(outliers.layouts.get(), 1);

        let never = Cm08Params {
            epsilon0: 0.05,
            delta0: 0.05,
            redesign_tolerance: 0.05,
        };
        let costs = SprtCosts {
            t_m: 200.0,
            m_s: 2.38,
            walk_ratio: 1.0,
        };
        let outliers = Flags::first(N, 0);
        let mut cm08 = ChumMatasVerifier::<Vec<bool>>::new(never, costs, N);
        // 10 of 200 is not above the design epsilon: no redesign.
        assert!(verify(&mut cm08, &outliers, 10));
        let stats = cm08.stats();
        assert!(!stats.active && stats.a.is_infinite());
        assert_eq!((stats.points_evaluated, stats.bound_rejections), (0, 0));
        assert_eq!(outliers.layouts.get(), 0);
    }

    /// `chunk_walk` with the verifier's steps and grace on a fixed order and
    /// start decides as the per-point Wald rule evaluated at chunk ends, and
    /// rejects by the SPRT only where the rule evaluated after every point
    /// rejects too, at or before that chunk end. Random inlier patterns at
    /// several inlier ratios, with a reliable incumbent, before one (a grace
    /// of n / 4 points: 50 of 200, which lasts until the chunk end at 64,
    /// and 64 of 256, a chunk end), and with `epsilon <= delta` (never an
    /// SPRT rejection); with and without the exact bound.
    #[test]
    fn wald_fast_matches_wald_decisions_on_fixed_order() {
        let mut rng = StdRng::seed_from_u64(17);
        let mut sprt_rejections = 0;
        for n in [200, 256] {
            let perm: Vec<usize> = (0..n).collect();
            for best_support in [0, 8, 60, 120] {
                let mut fast = WaldFastVerifier::<Vec<bool>>::new(config(), n, M);
                let (steps, grace) = fast.test_for(best_support);
                let never = !fast.stats().active;
                // 8 / n clamps to epsilon = delta.
                assert_eq!(never, best_support == 8, "{n} points");
                assert_eq!(grace, if best_support == 0 { n / 4 } else { 0 });
                for ratio in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.9] {
                    for _ in 0..20 {
                        let problem = Flags::new((0..n).map(|_| rng.random_bool(ratio)).collect());
                        let layout = problem.walk_layout(&perm);
                        let start = rng.random_range(0..n);
                        let visits: Vec<bool> = (0..n).map(|k| layout[(start + k) % n]).collect();
                        for bound in [0, best_support] {
                            let mut points = 0;
                            let outcome = chunk_walk(
                                &problem,
                                &layout,
                                &(),
                                start,
                                Some(steps),
                                grace,
                                bound,
                                &mut points,
                            );
                            let case = format!(
                                "{n} points, best support {best_support}, ratio {ratio}, \
                                 start {start}, bound {bound}"
                            );
                            // The exact bound at chunk ends, checked first.
                            let mut inliers = 0;
                            let bound_at = (1..=n).find(|&tested| {
                                inliers += visits[tested - 1] as usize;
                                (tested % CHUNK == 0 || tested == n)
                                    && bound > 0
                                    && inliers + (n - tested) < bound
                            });
                            let at_chunk_ends = per_point_wald(&visits, steps, grace, true);
                            let expected = match (bound_at, at_chunk_ends) {
                                (Some(b), Some((tested, _))) if b <= tested => {
                                    WalkOutcome::RejectedBound
                                }
                                (_, Some((tested, inliers))) => {
                                    WalkOutcome::RejectedSprt { tested, inliers }
                                }
                                (Some(_), None) => WalkOutcome::RejectedBound,
                                (None, None) => WalkOutcome::Accepted {
                                    inliers: visits.iter().filter(|&&v| v).count(),
                                },
                            };
                            assert_eq!(outcome, expected, "{case}");
                            if let WalkOutcome::RejectedSprt { tested, .. } = outcome {
                                assert!(!never, "{case}");
                                let per_point = per_point_wald(&visits, steps, grace, false);
                                assert!(per_point.is_some_and(|(at, _)| at <= tested), "{case}");
                                assert!(tested >= grace, "{case}");
                                sprt_rejections += 1;
                            }
                        }
                    }
                }
                // All outliers: per point, rejected at the end of the grace
                // (or after the points `ln A` takes); in chunks, at the first
                // chunk end at or past both.
                let outliers = Flags::new(vec![false; n]);
                let layout = outliers.walk_layout(&perm);
                let mut points = 0;
                let outcome = chunk_walk(
                    &outliers,
                    &layout,
                    &(),
                    0,
                    Some(steps),
                    grace,
                    0,
                    &mut points,
                );
                let visits = vec![false; n];
                match per_point_wald(&visits, steps, grace, false) {
                    None => assert!(never && outcome == WalkOutcome::Accepted { inliers: 0 }),
                    Some((at, _)) => {
                        let chunk_end = at.div_ceil(CHUNK) * CHUNK;
                        let expected = WalkOutcome::RejectedSprt {
                            tested: chunk_end,
                            inliers: 0,
                        };
                        assert_eq!((outcome, points), (expected, chunk_end as u64), "{n}");
                        if best_support == 0 {
                            assert_eq!((at, chunk_end), (n / 4, 64), "{n}");
                        }
                    }
                }
            }
        }
        assert!(sprt_rejections > 0);
    }
}
