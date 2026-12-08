//! The adaptive SPRT of VSAC (Ivashechkin et al., 2021), Sec. 4.

use super::sprt_design::{bernoulli_kl, optimal_threshold, SprtHistory, SprtTest};
use super::sprt_walk::{walk, SprtCosts, SprtStats, VisitOrder, WalkOutcome};
use super::{PointResidual, Verifier, VerifyContext, Workspace};
use rand::Rng;
use std::time::Instant;

/// Largest design inlier ratio: `1 - epsilon` must stay positive.
const MAX_EPSILON: f64 = 0.999;
/// Ratios above this are clamped to [`MAX_EPSILON`] (VSAC `createTest`).
const CLAMP_EPSILON: f64 = 0.999_999;
/// Largest design `delta` (VSAC `createTest`).
const MAX_DELTA: f64 = 0.3;
/// Gap kept below `epsilon` when `delta` is lowered to it.
const DELTA_GAP: f64 = 0.001;
/// Smallest design `delta`: `ln(delta / epsilon)` must stay finite.
const MIN_DELTA: f64 = 1e-6;
/// The gate switches SPRT off unless `1 / A` is at most this.
const MAX_INVERSE_THRESHOLD: f64 = 0.5;

/// Warm-up and quantile constants of the adaptive SPRT.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AsprtParams {
    /// Models walked in full before the first design.
    pub warmup_models: usize,
    /// Draws the warm-up lasts at least.
    pub warmup_draws: usize,
    /// Normal quantile of the cut that drops outlying warm-up supports.
    pub trim_z: f64,
    /// Normal quantile of the random-support bound `I_delta` (paper eq. 2).
    pub floor_z: f64,
}

impl AsprtParams {
    /// VSAC: `MAX_MODELS_ADAPT = MAX_ITERS_ADAPT = 21`.
    pub const VSAC: Self = Self {
        warmup_models: 21,
        warmup_draws: 21,
        trim_z: 2.32,
        floor_z: 3.719,
    };
}

/// Estimate the mean support `lambda` of a random model from the warm-up
/// `supports` (VSAC `getLambda`, with the median parity fixed): the mean of
/// the supports strictly below `med + trim_z sqrt(med (1 - med / N))`, clamped
/// to at least 1, or 1 when none is below. Sorts `supports`.
///
/// The verifier calls [`estimate_with`] with its own `trim_z`; this is the
/// VSAC-constant entry point the tests pin.
#[cfg(test)]
pub(crate) fn estimate_random_support(supports: &mut [usize], population: usize) -> f64 {
    estimate_with(supports, population, AsprtParams::VSAC.trim_z)
}

fn estimate_with(supports: &mut [usize], population: usize, trim_z: f64) -> f64 {
    let count = supports.len();
    if count == 0 {
        return 1.0;
    }
    supports.sort_unstable();
    let median = if count % 2 == 1 {
        supports[count / 2] as f64
    } else {
        0.5 * (supports[count / 2 - 1] + supports[count / 2]) as f64
    };
    let n = population.max(1) as f64;
    let cut = median + trim_z * (median * (1.0 - median / n)).max(0.0).sqrt();
    let (sum, kept) = supports
        .iter()
        .filter(|&&s| (s as f64) < cut)
        .fold((0.0, 0usize), |(sum, kept), &s| (sum + s as f64, kept + 1));
    if kept == 0 {
        1.0
    } else {
        (sum / kept as f64).max(1.0)
    }
}

/// `I_delta = floor(lambda + z sqrt(lambda (1 - delta))) + 1`: the support a
/// random model exceeds with probability below the quantile `z`.
fn random_support_bound(lambda: f64, delta: f64, floor_z: f64) -> f64 {
    (lambda + floor_z * (lambda * (1.0 - delta)).max(0.0).sqrt()).floor() + 1.0
}

/// VSAC's adaptive SPRT: `delta` is the mean support of the warm-up models,
/// `epsilon` follows the incumbent (LO included), and a gate switches the
/// test off when it cannot pay for itself. `TIMED` measures `t_M` during the
/// warm-up instead of taking it from [`SprtCosts`].
pub(crate) struct AdaptiveSprtVerifier<const TIMED: bool = false> {
    params: AsprtParams,
    costs: SprtCosts,
    threshold: f64,
    order: VisitOrder,
    history: SprtHistory,
    /// Inlier counts of the warm-up models.
    supports: Vec<usize>,
    /// Incumbent support the current `epsilon` was designed from.
    designed_support: usize,
    /// Sum of `fit_seconds` over the distinct warm-up draws.
    fit_seconds: f64,
    fit_draws: usize,
    last_fit_draw: usize,
    /// Seconds spent in warm-up walks, and the points they visited.
    walk_seconds: f64,
    walk_points: u64,
    /// The current test's walk steps, `None` while it is inactive.
    steps: Option<(f64, f64, f64)>,
    stats: SprtStats,
}

impl<const TIMED: bool> AdaptiveSprtVerifier<TIMED> {
    /// A verifier for `population` points and the inclusive inlier test
    /// `residual <= threshold`. The order is reshuffled on draws with
    /// `draws % 16 == reshuffle_phase`.
    pub(crate) fn new(
        params: AsprtParams,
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
            supports: Vec::with_capacity(params.warmup_models),
            designed_support: 0,
            fit_seconds: 0.0,
            fit_draws: 0,
            last_fit_draw: 0,
            walk_seconds: 0.0,
            walk_points: 0,
            steps: None,
            stats: SprtStats {
                m_s: costs.m_s,
                t_m: costs.t_m,
                ..SprtStats::default()
            },
        }
    }

    /// Counters and the current design.
    pub(crate) fn stats(&self) -> SprtStats {
        self.stats
    }

    /// The measured `t_M` in point verifications, if the warm-up gives one.
    fn measured_t_m(&self) -> Option<f64> {
        if self.fit_draws == 0 || self.walk_points == 0 {
            return None;
        }
        let per_point = self.walk_seconds / self.walk_points as f64;
        let t_m = (self.fit_seconds / self.fit_draws as f64) / per_point;
        (t_m.is_finite() && t_m > 0.0).then_some(t_m)
    }

    /// Design and record a test active from `draw`, with the VSAC clamps and
    /// the gate.
    fn design(&mut self, epsilon: f64, delta: f64, draw: usize) {
        let mut epsilon = epsilon;
        let mut delta = delta;
        if epsilon > CLAMP_EPSILON {
            epsilon = MAX_EPSILON;
        }
        if epsilon < delta {
            delta = epsilon - DELTA_GAP;
        }
        if delta > MAX_DELTA {
            delta = MAX_DELTA;
        }
        let delta = delta.max(MIN_DELTA);
        let n = self.order.len() as f64;
        let a = optimal_threshold(self.stats.t_m, self.stats.m_s, epsilon, delta);
        let kl = bernoulli_kl(epsilon, delta);
        let active = a.is_finite()
            && kl > 0.0
            && 1.0 / a <= MAX_INVERSE_THRESHOLD
            && self.costs.walk_ratio * (a.ln() / kl) / (1.0 - 1.0 / a) < n;
        let a = if active { a } else { f64::INFINITY };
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
        self.stats.active = active;
        self.steps = active.then(|| {
            (
                (delta / epsilon).ln(),
                ((1.0 - delta) / (1.0 - epsilon)).ln(),
                a.ln(),
            )
        });
    }

    /// End the warm-up: estimate `lambda`, fix `delta` and design the first
    /// test.
    fn finish_warmup(&mut self, cx: &VerifyContext) {
        let n = self.order.len();
        let models = self.supports.len();
        let lambda = estimate_with(&mut self.supports, n, self.params.trim_z);
        let n_f = n.max(1) as f64;
        let delta = lambda / n_f;
        let bound = random_support_bound(lambda, delta, self.params.floor_z);
        let epsilon = bound.max(cx.incumbent_support as f64) / n_f;
        // Verified models per fitted sample; the current draw has not
        // completed. Draws `check_sample` rejected never reach a fit.
        let completed = cx.fitted_draws.saturating_sub(1);
        if completed > 0 {
            self.stats.m_s = models as f64 / completed as f64;
        } else {
            self.stats.m_s = self.costs.m_s;
        }
        if let Some(t_m) = TIMED.then(|| self.measured_t_m()).flatten() {
            self.stats.t_m = t_m;
        }
        self.stats.lambda_hat = lambda;
        self.stats.warmup_done = true;
        self.designed_support = cx.incumbent_support;
        self.design(epsilon, delta, cx.draws);
    }
}

impl<P: PointResidual, R: Rng, const TIMED: bool> Verifier<P, R> for AdaptiveSprtVerifier<TIMED> {
    const USES_RESIDUALS: bool = true;
    const TIMES_FIT: bool = TIMED;

    /// Only the warm-up reads the fit time.
    #[inline]
    fn wants_fit_time(&self) -> bool {
        TIMED && !self.stats.warmup_done
    }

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
            // Warm-up draws count as a test that rejects nothing.
            self.history.push(SprtTest {
                epsilon: 0.0,
                delta: 0.0,
                a: f64::INFINITY,
                start_draw: 0,
            });
        }
        if !self.stats.warmup_done
            && self.supports.len() >= self.params.warmup_models
            && cx.draws > self.params.warmup_draws
        {
            self.finish_warmup(cx);
        }

        if !self.stats.warmup_done {
            let start = self.order.start(cx.draws);
            if TIMED && cx.draws >= 2 && cx.draws != self.last_fit_draw {
                self.last_fit_draw = cx.draws;
                self.fit_seconds += cx.fit_seconds;
                self.fit_draws += 1;
            }
            let before = self.stats.points_evaluated;
            let clock = TIMED.then(Instant::now);
            let outcome = walk(
                problem,
                model,
                &self.order,
                start,
                self.threshold,
                None,
                0,
                ws,
                &mut self.stats.points_evaluated,
            );
            if let Some(clock) = clock {
                self.walk_seconds += clock.elapsed().as_secs_f64();
                self.walk_points += self.stats.points_evaluated - before;
            }
            if let WalkOutcome::Accepted { inliers } = outcome {
                self.supports.push(inliers);
            }
            return true;
        }

        // Integer comparison: a better incumbent only redesigns when its
        // ratio exceeds the design epsilon. `delta` stays frozen.
        if n > 0 && cx.incumbent_support > self.designed_support {
            let ratio = cx.incumbent_support as f64 / n as f64;
            if ratio > self.stats.epsilon {
                self.designed_support = cx.incumbent_support;
                self.design(ratio, self.stats.delta, cx.draws);
            }
        }
        if !self.stats.active {
            return true;
        }
        // Only an active test pays for the visit order.
        let start = self.order.start(cx.draws);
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
            WalkOutcome::RejectedSprt { .. } => {
                self.stats.sprt_rejections += 1;
                false
            }
        }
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

    const COSTS: SprtCosts = SprtCosts {
        t_m: 200.0,
        m_s: 2.38,
        walk_ratio: 1.05,
    };

    /// `n` points of which the first `inliers` are inliers at threshold 1.
    fn fixed(n: usize, inliers: usize) -> Fixed {
        let mut residuals = vec![10.0; n];
        residuals[..inliers].fill(0.0);
        Fixed(residuals)
    }

    fn workspace(n: usize) -> Workspace {
        let mut ws = Workspace::new(Vec::new());
        ws.residuals = vec![0.0; n];
        ws
    }

    fn cx(draws: usize, best_support: usize, incumbent_support: usize) -> VerifyContext {
        VerifyContext {
            draws,
            fitted_draws: draws,
            best_support,
            incumbent_support,
            fit_seconds: 0.0,
        }
    }

    fn verify<const T: bool>(
        v: &mut AdaptiveSprtVerifier<T>,
        problem: &Fixed,
        cx: &VerifyContext,
        ws: &mut Workspace,
        rng: &mut StdRng,
    ) -> bool {
        Verifier::<Fixed, StdRng>::verify(v, problem, &(), cx, ws, rng)
    }

    fn history<const T: bool>(v: &AdaptiveSprtVerifier<T>) -> &[SprtTest] {
        Verifier::<Fixed, StdRng>::sprt_history(v)
            .map(SprtHistory::tests)
            .unwrap_or(&[])
    }

    fn new_verifier(costs: SprtCosts, n: usize) -> AdaptiveSprtVerifier {
        AdaptiveSprtVerifier::new(AsprtParams::VSAC, costs, 1.0, n, 1)
    }

    /// Run the 21 warm-up draws with one candidate each.
    fn warm_up<const T: bool>(
        v: &mut AdaptiveSprtVerifier<T>,
        problem: &Fixed,
        ws: &mut Workspace,
        rng: &mut StdRng,
    ) {
        for draw in 1..=21 {
            assert!(verify(v, problem, &cx(draw, 0, 0), ws, rng));
        }
    }

    #[test]
    fn random_support_estimator_matches_vsac_with_the_median_fixed() {
        let mut supports = [
            10, 12, 9, 11, 10, 13, 8, 10, 11, 9, 12, 10, 11, 10, 9, 300, 10, 12, 11, 10, 9,
        ];
        let lambda = estimate_random_support(&mut supports, 1000);
        assert!((lambda - 10.35).abs() < 1e-9, "λ̂ = {lambda}");
        let delta = lambda / 1000.0;
        assert_eq!(random_support_bound(lambda, delta, 3.719), 23.0);
        assert_eq!(estimate_random_support(&mut [0; 21], 1000), 1.0);
        assert_eq!(estimate_random_support(&mut [5, 7], 1000), 6.0);
        // Median 7 cuts at 13.1 and drops both 14s; VSAC's median 9 would not.
        assert_eq!(
            estimate_random_support(&mut [1, 1, 5, 9, 14, 14], 1000),
            4.0
        );
    }

    #[test]
    fn warmup_accepts_everything_and_then_designs_from_it() {
        let n = 1000;
        let problem = fixed(n, 10);
        let mut v = new_verifier(COSTS, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(0);
        warm_up(&mut v, &problem, &mut ws, &mut rng);
        assert_eq!(history(&v).len(), 1);
        assert_eq!(history(&v)[0].a, f64::INFINITY);
        assert!(!v.stats().warmup_done);
        // λ̂ = 10, I_δ = floor(10 + 3.719 sqrt(10 · 0.99)) + 1 = 22.
        let all = fixed(n, n);
        assert!(verify(&mut v, &all, &cx(22, 0, 15), &mut ws, &mut rng));
        let tests = history(&v);
        assert_eq!(tests.len(), 2);
        assert_eq!(tests[1].delta, 0.01);
        assert_eq!(tests[1].epsilon, 0.022);
        assert_eq!(tests[1].start_draw, 22);
        let stats = v.stats();
        assert_eq!(stats.m_s, 1.0);
        assert!(stats.warmup_done);
        assert_eq!(stats.lambda_hat, 10.0);
    }

    #[test]
    fn m_s_counts_fitted_draws_only() {
        let n = 1000;
        let problem = fixed(n, 10);
        let mut v = new_verifier(COSTS, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(0);
        // Only every 4th draw passes `check_sample`: one candidate per fitted
        // draw, so m_S is 1 even though models / draws is 1/4.
        let at = |fitted: usize| VerifyContext {
            fitted_draws: fitted,
            ..cx(4 * fitted, 0, 0)
        };
        for fitted in 1..=21 {
            assert!(verify(&mut v, &problem, &at(fitted), &mut ws, &mut rng));
        }
        let all = fixed(n, n);
        assert!(verify(&mut v, &all, &at(22), &mut ws, &mut rng));
        assert!(v.stats().warmup_done);
        assert_eq!(v.stats().m_s, 1.0);
    }

    #[test]
    fn delta_is_frozen_after_warmup() {
        let n = 1000;
        let mut v = new_verifier(COSTS, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(1);
        warm_up(&mut v, &fixed(n, 10), &mut ws, &mut rng);
        let outliers = fixed(n, 0);
        for k in 0..200 {
            let draw = 22 + k;
            let candidate = cx(draw, 0, 30 + k);
            assert!(!verify(&mut v, &outliers, &candidate, &mut ws, &mut rng));
        }
        let tests = history(&v);
        assert!(tests.len() > 2, "{} tests", tests.len());
        assert!(tests[1..].iter().all(|t| t.delta == tests[1].delta));
        assert_eq!(v.stats().sprt_rejections, 200);
    }

    #[test]
    fn epsilon_follows_the_incumbent_including_lo() {
        let n = 1000;
        let problem = fixed(n, 10);
        let mut v = new_verifier(COSTS, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(2);
        warm_up(&mut v, &problem, &mut ws, &mut rng);
        let all = fixed(n, n);
        assert!(verify(&mut v, &all, &cx(22, 300, 400), &mut ws, &mut rng));
        assert_eq!(history(&v)[1].epsilon, 0.4);
    }

    #[test]
    fn gate_switches_sprt_off_near_chance() {
        let n = 1000;
        let problem = fixed(n, 30);
        let mut rng = StdRng::seed_from_u64(3);
        let costs = SprtCosts {
            t_m: 200.0,
            m_s: 2.38,
            walk_ratio: 1.05,
        };
        let mut v = new_verifier(costs, n);
        let mut ws = workspace(n);
        warm_up(&mut v, &problem, &mut ws, &mut rng);
        let all = fixed(n, n);
        assert!(verify(&mut v, &all, &cx(22, 0, 0), &mut ws, &mut rng));
        let stats = v.stats();
        assert_eq!((stats.delta, stats.epsilon), (0.03, 0.051));
        assert!((stats.a - 3.237).abs() < 1e-3, "A = {}", stats.a);
        assert!(stats.active);

        let costs = SprtCosts {
            walk_ratio: 4.0,
            ..costs
        };
        let mut v = new_verifier(costs, n);
        warm_up(&mut v, &problem, &mut ws, &mut rng);
        let outliers = fixed(n, 0);
        assert!(verify(&mut v, &outliers, &cx(22, 0, 0), &mut ws, &mut rng));
        let before = v.stats().points_evaluated;
        assert!(!v.stats().active);
        assert!(history(&v)[1].a.is_infinite());
        // StdRng is not Clone: a fresh generator stands in for the snapshot.
        let mut rng = StdRng::seed_from_u64(99);
        let mut untouched = StdRng::seed_from_u64(99);
        for draw in 23..55 {
            assert!(verify(
                &mut v,
                &outliers,
                &cx(draw, 0, 0),
                &mut ws,
                &mut rng
            ));
        }
        assert_eq!(v.stats().points_evaluated, before);
        assert_eq!(rng.next_u64(), untouched.next_u64());
    }

    #[test]
    fn tiny_population_never_panics_or_rejects() {
        let n = 8;
        let problem = fixed(n, n);
        let mut v = new_verifier(COSTS, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(4);
        for draw in 1..=40 {
            assert!(verify(&mut v, &problem, &cx(draw, n, n), &mut ws, &mut rng));
        }
        let s = v.stats();
        let fields = [s.epsilon, s.delta, s.lambda_hat, s.m_s, s.t_m, s.a];
        assert!(fields.iter().all(|f| !f.is_nan()), "{s:?}");
        assert!(history(&v)
            .iter()
            .all(|t| !t.epsilon.is_nan() && !t.delta.is_nan() && !t.a.is_nan()));
    }

    #[test]
    fn budget_below_warmup_stays_in_warmup() {
        let n = 200;
        let problem = fixed(n, 5);
        let mut v = new_verifier(COSTS, n);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(5);
        for draw in 1..=10 {
            assert!(verify(&mut v, &problem, &cx(draw, 0, 0), &mut ws, &mut rng));
        }
        let stats = v.stats();
        assert!(!stats.warmup_done);
        assert_eq!(stats.models_verified, 10);
        assert_eq!(stats.points_evaluated, 10 * n as u64);
        assert_eq!(history(&v).len(), 1);
    }

    #[test]
    fn timed_variant_measures_t_m() {
        let n = 1000;
        let problem = fixed(n, 10);
        let mut v = AdaptiveSprtVerifier::<true>::new(AsprtParams::VSAC, COSTS, 1.0, n, 1);
        let mut ws = workspace(n);
        let mut rng = StdRng::seed_from_u64(6);
        let timed = |draws| VerifyContext {
            fit_seconds: 1e-5,
            ..cx(draws, 0, 0)
        };
        for draw in 1..=21 {
            assert!(verify(&mut v, &problem, &timed(draw), &mut ws, &mut rng));
        }
        let all = fixed(n, n);
        assert!(verify(&mut v, &all, &timed(22), &mut ws, &mut rng));
        let t_m = v.stats().t_m;
        assert!(v.stats().warmup_done);
        assert_eq!(v.fit_draws, 20);
        assert_eq!(v.walk_points, 21 * n as u64);
        let per_point = v.walk_seconds / v.walk_points as f64;
        let expected = (v.fit_seconds / 20.0) / per_point;
        assert!(t_m > 0.0 && t_m.is_finite(), "t_M = {t_m}");
        assert_eq!(t_m, expected);
        assert_ne!(t_m, COSTS.t_m);
    }
}
