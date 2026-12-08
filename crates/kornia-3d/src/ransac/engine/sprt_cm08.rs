//! Chum and Matas, "Optimal Randomized RANSAC" (TPAMI 2008), Algorithm 4.

use super::sprt_design::{optimal_threshold, SprtHistory, SprtTest};
use super::sprt_walk::{walk, SprtCosts, SprtStats, VisitOrder, WalkOutcome};
use super::{PointResidual, Verifier, VerifyContext, Workspace};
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
pub(crate) struct ChumMatasVerifier {
    params: Cm08Params,
    costs: SprtCosts,
    threshold: f64,
    order: VisitOrder,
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

impl ChumMatasVerifier {
    /// A verifier for `population` points and the inclusive inlier test
    /// `residual <= threshold`. The order is reshuffled on draws with
    /// `draws % 16 == reshuffle_phase`.
    pub(crate) fn new(
        params: Cm08Params,
        costs: SprtCosts,
        threshold: f64,
        population: usize,
        reshuffle_phase: usize,
    ) -> Self {
        Self {
            params,
            costs,
            threshold,
            order: VisitOrder::new(population, reshuffle_phase),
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

impl<P: PointResidual, R: Rng> Verifier<P, R> for ChumMatasVerifier {
    const USES_RESIDUALS: bool = true;

    fn sprt_history(&self) -> Option<&SprtHistory> {
        Some(&self.history)
    }

    fn verify(
        &mut self,
        problem: &P,
        model: &P::Model,
        cx: &VerifyContext,
        ws: &mut Workspace,
        _rng: &mut R,
    ) -> bool {
        let n = self.order.len();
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

        let start = self.order.start(cx.draws);
        let test = self.stats;
        let outcome = walk(
            problem,
            model,
            &self.order,
            start,
            self.threshold,
            self.steps,
            cx.best_support,
            ws,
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
    use super::*;
    use crate::ransac::engine::Problem;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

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

    const COSTS: SprtCosts = SprtCosts {
        t_m: 200.0,
        m_s: 2.38,
        walk_ratio: 1.0,
    };

    fn verifier(params: Cm08Params, n: usize) -> ChumMatasVerifier {
        ChumMatasVerifier::new(params, COSTS, 1.0, n, 1)
    }

    fn workspace(n: usize) -> Workspace {
        let mut ws = Workspace::new(Vec::new());
        ws.residuals = vec![0.0; n];
        ws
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
        v: &mut ChumMatasVerifier,
        problem: &Fixed,
        cx: &VerifyContext,
        ws: &mut Workspace,
        rng: &mut StdRng,
    ) -> bool {
        Verifier::<Fixed, StdRng>::verify(v, problem, &(), cx, ws, rng)
    }

    fn history(v: &ChumMatasVerifier) -> &[SprtTest] {
        Verifier::<Fixed, StdRng>::sprt_history(v)
            .map(SprtHistory::tests)
            .unwrap_or(&[])
    }

    #[test]
    fn first_test_is_the_paper_design() {
        let problem = Fixed(vec![0.0; 1000]);
        let mut v = verifier(Cm08Params::EPIPOLAR, 1000);
        let mut ws = workspace(1000);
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
        let problem = Fixed(vec![0.0; 1000]);
        let mut v = verifier(Cm08Params::EPIPOLAR, 1000);
        let mut ws = workspace(1000);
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
        let mut residuals = vec![10.0; n];
        residuals[..10].fill(0.0);
        let problem = Fixed(residuals);
        let mut v = verifier(Cm08Params::EPIPOLAR, n);
        let mut ws = workspace(n);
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
        let problem = Fixed(vec![10.0; n]);
        let mut v = verifier(Cm08Params::EPIPOLAR, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(5);
        for draw in 1..=200 {
            assert!(!verify(&mut v, &problem, &cx(draw, 0), &mut ws, &mut rng));
        }
        assert!(history(&v).len() <= 3, "{} tests", history(&v).len());
    }

    #[test]
    fn bound_rejections_do_not_feed_delta() {
        let n = 200;
        for seed in 0..8 {
            let mut residuals = vec![0.0; n];
            residuals[..3].fill(10.0);
            let problem = Fixed(residuals);
            let mut v = verifier(Cm08Params::EPIPOLAR, n);
            let mut ws = workspace(n);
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
        let problem = Fixed(vec![10.0; 100]);
        let mut v = verifier(params, 100);
        let mut ws = workspace(100);
        let mut rng = StdRng::seed_from_u64(0);
        assert!(verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng));
        assert!(history(&v)[0].a.is_infinite());
    }

    /// Fraction of good models (Bernoulli(0.3) inliers over 500 points)
    /// rejected by a fresh verifier designed for `epsilon0`.
    fn false_rejection_rate(epsilon0: f64, seed: u64) -> f64 {
        const TRIALS: usize = 4000;
        let n = 500;
        let params = Cm08Params {
            epsilon0,
            delta0: 0.05,
            redesign_tolerance: 0.05,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let mut ws = workspace(n);
        let mut rejected = 0;
        for _ in 0..TRIALS {
            let residuals = (0..n)
                .map(|_| if rng.random_bool(0.3) { 0.0 } else { 10.0 })
                .collect();
            let problem = Fixed(residuals);
            let mut v = verifier(params, n);
            rejected += !verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng) as usize;
        }
        rejected as f64 / TRIALS as f64
    }

    #[test]
    fn empirical_false_rejection_matches_theorem_3() {
        let rate = false_rejection_rate(0.2, 11);
        assert!((0.002..=0.0126).contains(&rate), "ε = 0.2: {rate}");
        let rate = false_rejection_rate(0.3, 12);
        assert!((0.035..=0.058).contains(&rate), "ε = 0.3: {rate}");
    }

    #[test]
    fn walk_writes_all_residuals_on_acceptance() {
        let residuals: Vec<f64> = (0..50).map(|i| i as f64 * 0.01).collect();
        let problem = Fixed(residuals.clone());
        let mut v = verifier(Cm08Params::EPIPOLAR, 50);
        let mut ws = workspace(50);
        ws.residuals.fill(-1.0);
        let mut rng = StdRng::seed_from_u64(0);
        assert!(verify(&mut v, &problem, &cx(1, 0), &mut ws, &mut rng));
        assert!(ws.residuals_complete);
        assert_eq!(ws.residuals, residuals);
        assert_eq!(v.stats().points_evaluated, 50);
    }
}
