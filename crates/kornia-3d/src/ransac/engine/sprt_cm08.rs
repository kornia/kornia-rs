//! Chum and Matas, "Optimal Randomized RANSAC" (TPAMI 2008), Algorithm 4.

use super::sprt_design::{optimal_threshold, SprtHistory, SprtTest};
use super::sprt_walk::{ChunkWalk, ChunkWalker, SprtCosts, SprtStats, WalkOutcome};
use super::{Verifier, VerifyContext, Workspace};
use rand::Rng;

/// Largest design inlier ratio: `1 - epsilon` must stay positive.
const MAX_EPSILON: f64 = 0.999;
/// Smallest design `delta`: `ln(delta / epsilon)` must stay finite.
const MIN_DELTA: f64 = 1e-6;

/// Initial design and redesign tolerance of the Chum-Matas verifier.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cm08Params {
    /// Initial inlier ratio of a good model.
    pub epsilon0: f64,
    /// Initial inlier ratio of a bad model.
    pub delta0: f64,
    /// Relative change of the `delta` estimate that triggers a redesign.
    pub redesign_tolerance: f64,
}

impl Cm08Params {
    /// Epipolar geometry (F, E): the paper's pair.
    pub const EPIPOLAR: Self = Self {
        epsilon0: 0.2,
        delta0: 0.05,
        redesign_tolerance: 0.05,
    };
    /// Homography and PnP: the paper's conservative pair.
    pub const PLANAR: Self = Self {
        epsilon0: 0.1,
        delta0: 0.01,
        redesign_tolerance: 0.05,
    };
}

/// The Chum-Matas SPRT verifier with the optimal threshold, `epsilon`
/// updated from the best raw support and `delta` from the models it rejects.
///
/// It walks a candidate in chunks over the problem's walk layout `L`
/// ([`ChunkWalker`]), with the preset scorer's inlier test; an accepted
/// candidate is scored again by the preset scorer. While the current test
/// cannot reject (`A` infinite, `epsilon <= delta`), it passes every
/// candidate without a walk: the walk would only apply the exact bound,
/// which the scorer's pruning applies anyway.
pub(crate) struct ChumMatasVerifier<L> {
    params: Cm08Params,
    costs: SprtCosts,
    walker: ChunkWalker<L>,
    history: SprtHistory,
    /// Support the current `epsilon` was designed from (0 for the initial test).
    designed_support: usize,
    /// Sum of `inliers / tested` over SPRT-rejected models.
    fraction_sum: f64,
    rejected: u64,
    /// The current test's walk steps, `None` when it cannot reject.
    steps: Option<(f64, f64, f64)>,
    stats: SprtStats,
}

impl<L> ChumMatasVerifier<L> {
    /// A verifier for `population` points, with the inlier test of the
    /// problem it verifies ([`ChunkWalk::chunk_inliers`]).
    pub(crate) fn new(params: Cm08Params, costs: SprtCosts, population: usize) -> Self {
        Self {
            params,
            costs,
            walker: ChunkWalker::new(population),
            history: SprtHistory::new(),
            designed_support: 0,
            fraction_sum: 0.0,
            rejected: 0,
            steps: None,
            stats: SprtStats {
                m_s: costs.m_s,
                t_m: costs.t_m,
                warmup_done: true,
                ..SprtStats::default()
            },
        }
    }

    /// Counters and the current design.
    pub(crate) fn stats(&self) -> SprtStats {
        self.stats
    }

    /// The running `delta` estimate, or the prior before any rejection,
    /// floored at [`MIN_DELTA`] so it compares equal to the designed `delta`.
    fn delta_hat(&self) -> f64 {
        if self.rejected == 0 {
            self.params.delta0
        } else {
            (self.fraction_sum / self.rejected as f64).max(MIN_DELTA)
        }
    }

    /// Design and record a test active from `draw`.
    fn design(&mut self, epsilon: f64, delta: f64, draw: usize) {
        let epsilon = epsilon.min(MAX_EPSILON);
        let delta = delta.max(MIN_DELTA);
        let a = optimal_threshold(self.costs.t_m, self.costs.m_s, epsilon, delta);
        self.history.push(SprtTest {
            epsilon,
            delta,
            a,
            start_draw: draw,
        });
        self.stats.tests_designed += 1;
        self.stats.epsilon = epsilon;
        self.stats.delta = delta;
        self.stats.a = a;
        self.stats.active = a.is_finite();
        self.steps = a.is_finite().then(|| {
            (
                (delta / epsilon).ln(),
                ((1.0 - delta) / (1.0 - epsilon)).ln(),
                a.ln(),
            )
        });
    }
}

impl<P: ChunkWalk, R: Rng> Verifier<P, R> for ChumMatasVerifier<P::Layout> {
    fn sprt_history(&self) -> Option<&SprtHistory> {
        Some(&self.history)
    }

    fn verify(
        &mut self,
        problem: &P,
        model: &P::Model,
        cx: &VerifyContext,
        _ws: &mut Workspace,
        _rng: &mut R,
    ) -> bool {
        let n = self.walker.len();
        debug_assert_eq!(
            n,
            problem.num_observations(),
            "SPRT was built for another population"
        );
        self.stats.models_verified += 1;
        self.stats.draws = cx.draws as u64;
        if self.history.tests().is_empty() {
            self.design(self.params.epsilon0, self.params.delta0, 0);
        }
        // Integer comparison: a new raw best only redesigns when its ratio
        // exceeds the design epsilon.
        if n > 0 && cx.best_support > self.designed_support {
            let ratio = cx.best_support as f64 / n as f64;
            if ratio > self.stats.epsilon {
                self.designed_support = cx.best_support;
                self.design(ratio, self.delta_hat(), cx.draws);
            }
        }

        // A test that cannot reject only pays for the visit order.
        if self.steps.is_none() {
            return true;
        }
        let test = self.stats;
        let outcome = self.walker.walk(
            problem,
            model,
            self.steps,
            0,
            cx.best_support,
            &mut self.stats.points_evaluated,
        );
        match outcome {
            WalkOutcome::Accepted { .. } => true,
            WalkOutcome::RejectedBound => {
                self.stats.bound_rejections += 1;
                false
            }
            WalkOutcome::RejectedSprt { tested, inliers } => {
                self.stats.sprt_rejections += 1;
                self.fraction_sum += inliers as f64 / tested as f64;
                self.rejected += 1;
                let delta_hat = self.delta_hat();
                if (delta_hat - test.delta).abs() > self.params.redesign_tolerance * test.delta {
                    self.design(test.epsilon, delta_hat, cx.draws);
                }
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::sprt_design::{false_rejection, rejection_exponent};
    use super::super::sprt_walk::test_problem::Flags;
    use super::super::sprt_walk::CHUNK;
    use super::*;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    const COSTS: SprtCosts = SprtCosts {
        t_m: 200.0,
        m_s: 2.38,
        walk_ratio: 1.0,
    };

    fn verifier(params: Cm08Params, n: usize) -> ChumMatasVerifier<Vec<bool>> {
        ChumMatasVerifier::new(params, COSTS, n)
    }

    fn workspace() -> Workspace {
        Workspace::new(Vec::new())
    }

    fn cx(draws: usize, best_support: usize) -> VerifyContext {
        VerifyContext {
            draws,
            fitted_draws: draws,
            best_support,
            incumbent_support: best_support,
            fit_seconds: 0.0,
        }
    }

    fn verify(
        v: &mut ChumMatasVerifier<Vec<bool>>,
        problem: &Flags,
        cx: &VerifyContext,
        ws: &mut Workspace,
        rng: &mut StdRng,
    ) -> bool {
        Verifier::<Flags, StdRng>::verify(v, problem, &(), cx, ws, rng)
    }

    fn history(v: &ChumMatasVerifier<Vec<bool>>) -> &[SprtTest] {
        Verifier::<Flags, StdRng>::sprt_history(v)
            .map(SprtHistory::tests)
            .unwrap_or(&[])
    }

    #[test]
    fn first_test_is_the_paper_design() {
        let problem = Flags::first(1000, 1000);
        let mut v = verifier(Cm08Params::EPIPOLAR, 1000);
        let mut ws = workspace();
        let mut rng = StdRng::seed_from_u64(0);
        assert!(verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng));
        let tests = history(&v);
        assert_eq!(tests.len(), 1);
        assert_eq!((tests[0].epsilon, tests[0].delta), (0.2, 0.05));
        assert!((tests[0].a - 11.321).abs() < 1e-3, "A = {}", tests[0].a);
        assert_eq!(tests[0].start_draw, 0);
    }

    #[test]
    fn new_raw_best_redesigns_with_its_inlier_ratio() {
        let problem = Flags::first(1000, 1000);
        let mut v = verifier(Cm08Params::EPIPOLAR, 1000);
        let mut ws = workspace();
        let mut rng = StdRng::seed_from_u64(0);
        assert!(verify(&mut v, &problem, &cx(7, 300), &mut ws, &mut rng));
        let last = *history(&v).last().unwrap();
        assert_eq!(history(&v).len(), 2);
        assert_eq!((last.epsilon, last.delta, last.start_draw), (0.3, 0.05, 7));
        assert!((last.a - 20.89).abs() < 0.05, "A = {}", last.a);
        assert!(verify(&mut v, &problem, &cx(8, 300), &mut ws, &mut rng));
        assert_eq!(history(&v).len(), 2);
    }

    #[test]
    fn delta_estimate_redesigns_beyond_five_percent() {
        let n = 500;
        let problem = Flags::first(n, 10);
        let mut v = verifier(Cm08Params::EPIPOLAR, n);
        let mut ws = workspace();
        let mut rng = StdRng::seed_from_u64(3);
        for draw in 1..=200 {
            assert!(!verify(&mut v, &problem, &cx(draw, 0), &mut ws, &mut rng));
        }
        let tests = history(&v);
        let delta_hat = v.delta_hat();
        assert!(delta_hat > 0.0 && delta_hat < 0.04, "δ̂ = {delta_hat}");
        assert!(tests
            .windows(2)
            .any(|w| w[1].epsilon == w[0].epsilon && w[1].delta != 0.05));
        assert_eq!(v.stats().sprt_rejections, 200);
    }

    #[test]
    fn all_outlier_rejections_do_not_grow_the_history() {
        let n = 200;
        let problem = Flags::first(n, 0);
        let mut v = verifier(Cm08Params::EPIPOLAR, n);
        let mut ws = workspace();
        let mut rng = StdRng::seed_from_u64(5);
        for draw in 1..=200 {
            assert!(!verify(&mut v, &problem, &cx(draw, 0), &mut ws, &mut rng));
        }
        assert!(history(&v).len() <= 3, "{} tests", history(&v).len());
    }

    #[test]
    fn bound_rejections_do_not_feed_delta() {
        let n = 200;
        // Each verifier walks from its own random start: eight orders.
        for seed in 0..8 {
            let problem = Flags::new((0..n).map(|i| i >= 3).collect());
            let mut v = verifier(Cm08Params::EPIPOLAR, n);
            for _ in 0..seed {
                v.walker.walk(&problem, &(), None, 0, 0, &mut 0);
            }
            let mut ws = workspace();
            let mut rng = StdRng::seed_from_u64(seed);
            assert!(!verify(&mut v, &problem, &cx(1, n - 2), &mut ws, &mut rng));
            let stats = v.stats();
            assert_eq!(stats.bound_rejections, 1, "seed {seed}");
            assert_eq!(stats.sprt_rejections, 0, "seed {seed}");
            assert_eq!(v.delta_hat(), 0.05);
        }
    }

    #[test]
    fn epsilon_at_or_below_delta_never_rejects() {
        let params = Cm08Params {
            epsilon0: 0.05,
            delta0: 0.05,
            redesign_tolerance: 0.05,
        };
        let problem = Flags::first(100, 0);
        let mut v = verifier(params, 100);
        let mut ws = workspace();
        let mut rng = StdRng::seed_from_u64(0);
        assert!(verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng));
        assert!(history(&v)[0].a.is_infinite());
    }

    /// Trials per design of [`empirical_false_rejection_matches_theorem_3`].
    const TRIALS: usize = 16_000;
    /// Points per good model there.
    const POINTS: usize = 500;
    /// Inlier ratio of the good models there.
    const GOOD_RATIO: f64 = 0.3;

    /// Fraction of [`TRIALS`] good models (Bernoulli([`GOOD_RATIO`]) inliers
    /// over [`POINTS`] points) rejected by a fresh verifier designed for
    /// `epsilon0` (`delta` 0.05).
    fn false_rejection_rate(epsilon0: f64, seed: u64) -> f64 {
        let params = Cm08Params {
            epsilon0,
            delta0: 0.05,
            redesign_tolerance: 0.05,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let mut ws = workspace();
        let mut rejected = 0;
        for _ in 0..TRIALS {
            let problem = Flags::new((0..POINTS).map(|_| rng.random_bool(GOOD_RATIO)).collect());
            let mut v = verifier(params, POINTS);
            rejected += !verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng) as usize;
        }
        rejected as f64 / TRIALS as f64
    }

    /// The exact probability that the chunked walk, which checks the SPRT
    /// with `(epsilon, delta)` and threshold `a` after every [`CHUNK`]
    /// positions and at the last one, rejects a model whose `n` points are
    /// inliers independently with probability `inlier_ratio` (no bound): a
    /// dynamic program over the inlier count of the walks not rejected yet.
    fn chunked_false_rejection(
        inlier_ratio: f64,
        (epsilon, delta): (f64, f64),
        a: f64,
        n: usize,
    ) -> f64 {
        let ln_in = (delta / epsilon).ln();
        let ln_out = ((1.0 - delta) / (1.0 - epsilon)).ln();
        // `alive[k]`: probability of `k` inliers so far and no rejection.
        let mut alive = vec![0.0; n + 1];
        alive[0] = 1.0;
        let mut rejected = 0.0;
        for tested in 1..=n {
            for k in (1..=tested).rev() {
                alive[k] = alive[k] * (1.0 - inlier_ratio) + alive[k - 1] * inlier_ratio;
            }
            alive[0] *= 1.0 - inlier_ratio;
            if tested % CHUNK == 0 || tested == n {
                for (k, p) in alive.iter_mut().enumerate().take(tested + 1) {
                    if k as f64 * ln_in + (tested - k) as f64 * ln_out > a.ln() {
                        rejected += *p;
                        *p = 0.0;
                    }
                }
            }
        }
        rejected
    }

    /// Good models (inlier ratio 0.3) are falsely rejected at the rate of the
    /// chunked walk, which decides at chunk ends only, and so below Theorem
    /// 3's `alpha` for the per-point walk.
    ///
    /// - The ε = 0.2 design (A = 11.321): `alpha` = 0.0086; the per-point
    ///   walk rejects 0.0065 (the overshoot past `ln A`), the chunked walk
    ///   0.0034 (exact, by [`chunked_false_rejection`]).
    /// - The ε = 0.3 design (A = 20.89): `alpha` = 1/A = 0.0479; per point
    ///   0.0458, chunked 0.0086.
    ///
    /// The measured rate must lie within 3.5 standard errors of
    /// [`TRIALS`] trials of the exact chunked rate. That band excludes the
    /// per-point walk's rates, and a threshold off by a factor of 2: 2A
    /// gives 0.0002 and 0.0051, A/2 gives 0.0043 (inside the ε = 0.2 band,
    /// which `rate <= alpha` does not tighten) and 0.0292.
    #[test]
    fn empirical_false_rejection_matches_theorem_3() {
        for (epsilon0, seed, exact_rate) in [(0.2, 11, 0.00344), (0.3, 12, 0.00857)] {
            let a = optimal_threshold(COSTS.t_m, COSTS.m_s, epsilon0, 0.05);
            let exact = chunked_false_rejection(GOOD_RATIO, (epsilon0, 0.05), a, POINTS);
            assert!((exact - exact_rate).abs() < 1e-5, "ε = {epsilon0}: {exact}");
            let alpha = false_rejection(a, rejection_exponent(GOOD_RATIO, epsilon0, 0.05));
            let rate = false_rejection_rate(epsilon0, seed);
            let band = 3.5 * (exact * (1.0 - exact) / TRIALS as f64).sqrt();
            assert!(
                (rate - exact).abs() <= band,
                "ε = {epsilon0}: {rate}, exact {exact} ± {band}"
            );
            assert!(rate <= alpha, "ε = {epsilon0}: {rate} > α = {alpha}");
        }
    }

    /// An accepted candidate was walked over every point, and the walk wrote
    /// no residuals: the preset scorer scores it again.
    #[test]
    fn accepted_walk_visits_every_point() {
        let problem = Flags::first(50, 50);
        let mut v = verifier(Cm08Params::EPIPOLAR, 50);
        let mut ws = workspace();
        let mut rng = StdRng::seed_from_u64(0);
        assert!(verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng));
        assert!(!ws.residuals_complete);
        assert!(ws.residuals.is_empty());
        assert_eq!(v.stats().points_evaluated, 50);
        const { assert!(!<ChumMatasVerifier<Vec<bool>> as Verifier<Flags, StdRng>>::USES_RESIDUALS) };
    }
}
