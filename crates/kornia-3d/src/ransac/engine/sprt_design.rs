//! Test-design math for the sequential probability ratio test (SPRT) verifiers.
//!
//! Implements Chum and Matas, "Optimal Randomized RANSAC" (TPAMI 2008): the
//! optimal threshold `A*`, the false-rejection probability of Theorem 3, and
//! the confidence stop of eq. 16 with the corrected denominator
//! `ln(1 - P_g (1 - alpha_l))` (the printed `ln(1 - P_g / A_l)` overestimates
//! the number of draws by about `A`). All logarithms are natural.

/// Largest rejection exponent searched by [`rejection_exponent`].
const MAX_EXPONENT: f64 = 1e3;
/// Bisection tolerance of [`rejection_exponent`].
const EXPONENT_TOL: f64 = 1e-12;
/// Fixed-point tolerance of [`optimal_threshold`].
const THRESHOLD_TOL: f64 = 1e-9;
/// Fixed-point iteration limit of [`optimal_threshold`].
const THRESHOLD_MAX_ITERS: usize = 50;

/// Kullback-Leibler divergence `C(epsilon, delta)` between Bernoulli(`delta`)
/// and Bernoulli(`epsilon`): the expected log-likelihood-ratio gain per point
/// when testing a bad model.
pub(crate) fn bernoulli_kl(epsilon: f64, delta: f64) -> f64 {
    // The limit of `delta ln(delta / epsilon)` at `delta = 0` is 0 (not NaN).
    let outlier_term = if delta == 0.0 {
        0.0
    } else {
        delta * (delta / epsilon).ln()
    };
    (1.0 - delta) * ((1.0 - delta) / (1.0 - epsilon)).ln() + outlier_term
}

/// Optimal SPRT threshold `A*` for a model-fit cost `t_m` (in units of one
/// point verification) and `m_s` candidate models per sample, by the fixed
/// point `A_{n+1} = t_m C / m_s + 1 + ln A_n`.
///
/// Returns `+inf` when `epsilon <= delta`: such a test cannot reject.
pub(crate) fn optimal_threshold(t_m: f64, m_s: f64, epsilon: f64, delta: f64) -> f64 {
    if epsilon <= delta {
        return f64::INFINITY;
    }
    let a0 = t_m * bernoulli_kl(epsilon, delta) / m_s + 1.0;
    let mut a = a0;
    for _ in 0..THRESHOLD_MAX_ITERS {
        let next = a0 + a.ln();
        let done = (next - a).abs() < THRESHOLD_TOL;
        a = next;
        if done {
            break;
        }
    }
    a
}

/// The exponent `h` of Theorem 3: the non-zero root of
/// `eps (d_i/e_i)^h + (1-eps) ((1-d_i)/(1-e_i))^h = 1`, so a good model is
/// falsely rejected by a test with threshold `A` with probability `A^-h`.
/// `epsilon` is the true inlier ratio; `design_epsilon` and `design_delta`
/// are the test's parameters.
///
/// Returns `None` when good models drift towards rejection (no positive root,
/// the rejection probability is 1). When the root exceeds 1e3 the exponent
/// saturates at `Some(1e3)`.
pub(crate) fn rejection_exponent(
    epsilon: f64,
    design_epsilon: f64,
    design_delta: f64,
) -> Option<f64> {
    let ln_in = (design_delta / design_epsilon).ln();
    let ln_out = ((1.0 - design_delta) / (1.0 - design_epsilon)).ln();
    if epsilon * ln_in + (1.0 - epsilon) * ln_out >= 0.0 {
        return None;
    }
    // f(0) = 0 and f is convex and initially decreasing: negative up to the
    // non-zero root, positive after it.
    let f = |h: f64| (epsilon * (h * ln_in).exp() + (1.0 - epsilon) * (h * ln_out).exp()) - 1.0;
    let mut lo = 0.0;
    let mut hi = 1.0;
    while f(hi) <= 0.0 {
        if hi >= MAX_EXPONENT {
            return Some(MAX_EXPONENT);
        }
        lo = hi;
        hi = (hi * 2.0).min(MAX_EXPONENT);
    }
    while hi - lo > EXPONENT_TOL {
        let mid = 0.5 * (lo + hi);
        if f(mid) <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Probability `alpha = A^-h` that a good model is rejected by a test with
/// threshold `a`: 0 for `a = +inf` (it never rejects), else 1 when `h` is `None`.
pub(crate) fn false_rejection(a: f64, h: Option<f64>) -> f64 {
    match h {
        _ if a.is_infinite() => 0.0,
        None => 1.0,
        Some(h) => a.powf(-h),
    }
}

/// One designed SPRT, active from draw `start_draw`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SprtTest {
    /// Design inlier ratio of a good model.
    pub epsilon: f64,
    /// Design inlier ratio of a bad model.
    pub delta: f64,
    /// Rejection threshold `A`.
    pub a: f64,
    /// Draw at which this test became active.
    pub start_draw: usize,
}

/// The sequence of SPRTs used so far in a run, with a version that changes on
/// every push so a consumer can tell when to recompute.
#[derive(Clone, Debug)]
pub struct SprtHistory {
    tests: Vec<SprtTest>,
    version: u64,
}

impl SprtHistory {
    /// An empty history with room for 64 tests.
    pub fn new() -> Self {
        Self {
            tests: Vec::with_capacity(64),
            version: 0,
        }
    }

    /// Append a test and bump the version.
    pub fn push(&mut self, t: SprtTest) {
        self.tests.push(t);
        self.version += 1;
    }

    /// The tests, oldest first.
    pub fn tests(&self) -> &[SprtTest] {
        &self.tests
    }

    /// Number of pushes so far.
    pub fn version(&self) -> u64 {
        self.version
    }
}

impl Default for SprtHistory {
    fn default() -> Self {
        Self::new()
    }
}

/// `ln(1 - P_g (1 - alpha))` of test `t`: the log probability that one draw
/// under `t` misses a good model, with `alpha` at the true inlier ratio
/// `epsilon`.
#[inline]
fn log_miss(t: &SprtTest, p_good: f64, epsilon: f64) -> f64 {
    // A test with `A = inf` never rejects (`alpha = 0`) whatever its `h`, so
    // the exponent is not solved for it.
    let alpha = if t.a.is_infinite() {
        0.0
    } else {
        false_rejection(t.a, rejection_exponent(epsilon, t.epsilon, t.delta))
    };
    (-p_good * (1.0 - alpha)).ln_1p()
}

/// The stop of eq. 16 for the last test `last`, given the closed tests' sum
/// `log_eta_prev` and the last test's [`log_miss`] (computed only when the
/// closed tests do not already reach the confidence).
#[inline]
fn stop_after(
    last: &SprtTest,
    log_eta_prev: f64,
    last_log_miss: impl FnOnce() -> f64,
    log_eta0: f64,
) -> usize {
    if log_eta_prev <= log_eta0 {
        return last.start_draw;
    }
    let denom = last_log_miss();
    if denom == 0.0 {
        return usize::MAX;
    }
    if denom == f64::NEG_INFINITY {
        return last.start_draw.saturating_add(1);
    }
    let k = ((log_eta0 - log_eta_prev) / denom).ceil();
    if k.is_nan() {
        // Fail closed: a NaN input must not look like an immediate stop.
        return usize::MAX;
    }
    let k = k.max(1.0);
    last.start_draw.saturating_add(k as usize)
}

/// Draw index at which the run reaches confidence `exp(log_eta0)` of having
/// missed no good model, given the SPRT `history` (eq. 16, corrected).
///
/// `log_p_good` is the log probability that a minimal sample is all-inlier at
/// the current support, `epsilon` the current inlier ratio (it sets each
/// test's false-rejection probability), and `log_eta0` the log of the allowed
/// miss probability.
///
/// Returns `None` for an empty history, `Some(usize::MAX)` when the last test
/// never lets a good model through (`alpha = 1`, or `P_g = 0`), and the last
/// test's start draw when the earlier tests already reach the confidence.
///
/// The run uses the incremental [`CorrectedStop`]; this is its one-shot form.
#[cfg(test)]
pub(crate) fn corrected_stop(
    history: &SprtHistory,
    log_p_good: f64,
    epsilon: f64,
    log_eta0: f64,
) -> Option<usize> {
    CorrectedStop::default().stop(history, log_p_good, epsilon, log_eta0)
}

/// [`corrected_stop`], kept up to date incrementally: while `epsilon` and
/// `log_p_good` stay the same, a call after new tests were pushed adds only
/// the newly closed tests' terms, and a test's term is solved once. The sums
/// run in test order from 0.0, as a recomputation would, so the stop is the
/// same, bit for bit.
#[derive(Clone, Debug, Default)]
pub(crate) struct CorrectedStop {
    /// The `(epsilon, log_p_good)` bits the cached terms were computed at.
    at: Option<(u64, u64)>,
    /// Number of closed tests summed into `log_eta_prev`.
    closed: usize,
    /// `sum k_i ln(1 - P_g (1 - alpha_i))` over the first `closed` tests.
    log_eta_prev: f64,
    /// [`log_miss`] of test `closed`, once solved.
    next_log_miss: Option<f64>,
}

impl CorrectedStop {
    /// [`corrected_stop`] of `history`, which must only have grown since the
    /// last call (tests are only ever pushed).
    pub(crate) fn stop(
        &mut self,
        history: &SprtHistory,
        log_p_good: f64,
        epsilon: f64,
        log_eta0: f64,
    ) -> Option<usize> {
        let tests = history.tests();
        let last = tests.last()?;
        let at = (epsilon.to_bits(), log_p_good.to_bits());
        if self.at != Some(at) || self.closed >= tests.len() {
            *self = Self {
                at: Some(at),
                ..Self::default()
            };
        }
        let p_good = log_p_good.exp();
        while self.closed + 1 < tests.len() {
            let i = self.closed;
            let term = self
                .next_log_miss
                .take()
                .unwrap_or_else(|| log_miss(&tests[i], p_good, epsilon));
            let k = tests[i + 1].start_draw.saturating_sub(tests[i].start_draw) as f64;
            self.log_eta_prev += k * term;
            self.closed += 1;
        }
        let next_log_miss = &mut self.next_log_miss;
        Some(stop_after(
            last,
            self.log_eta_prev,
            || *next_log_miss.get_or_insert_with(|| log_miss(last, p_good, epsilon)),
            log_eta0,
        ))
    }
}

/// [`corrected_stop`] as first implemented: every call solves every test's
/// exponent, `A = inf` tests included. The reference of the incremental
/// [`CorrectedStop`].
#[cfg(test)]
pub(crate) fn corrected_stop_reference(
    history: &SprtHistory,
    log_p_good: f64,
    epsilon: f64,
    log_eta0: f64,
) -> Option<usize> {
    let tests = history.tests();
    let (last, closed) = tests.split_last()?;
    let p_good = log_p_good.exp();
    let log_miss = |t: &SprtTest| {
        let alpha = false_rejection(t.a, rejection_exponent(epsilon, t.epsilon, t.delta));
        (-p_good * (1.0 - alpha)).ln_1p()
    };
    let mut log_eta_prev = 0.0;
    for (i, t) in closed.iter().enumerate() {
        let k = tests[i + 1].start_draw.saturating_sub(t.start_draw) as f64;
        log_eta_prev += k * log_miss(t);
    }
    if log_eta_prev <= log_eta0 {
        return Some(last.start_draw);
    }
    let denom = log_miss(last);
    if denom == 0.0 {
        return Some(usize::MAX);
    }
    if denom == f64::NEG_INFINITY {
        return Some(last.start_draw.saturating_add(1));
    }
    let k = ((log_eta0 - log_eta_prev) / denom).ceil();
    if k.is_nan() {
        // Fail closed: a NaN input must not look like an immediate stop.
        return Some(usize::MAX);
    }
    let k = k.max(1.0);
    Some(last.start_draw.saturating_add(k as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_threshold_matches_tpami08() {
        // F defaults: eps0 0.2, delta0 0.05, t_M 200, m_S 2.38 → C 0.09394, A* 11.321, 25.83 checks.
        assert!((bernoulli_kl(0.2, 0.05) - 0.09394).abs() < 1e-5);
        let a = optimal_threshold(200.0, 2.38, 0.2, 0.05);
        assert!((a - 11.321).abs() < 1e-3);
        assert!((a.ln() / bernoulli_kl(0.2, 0.05) - 25.83).abs() < 0.01);
        // H defaults: eps0 0.1, delta0 0.01, t_M 200, m_S 1 → A* 18.166, 40.65 checks.
        assert!((optimal_threshold(200.0, 1.0, 0.1, 0.01) - 18.166).abs() < 1e-3);
        assert_eq!(optimal_threshold(200.0, 1.0, 0.05, 0.05), f64::INFINITY);
        // delta = 0: C = ln(1/0.8); fixed point computed independently (python).
        let a0 = optimal_threshold(200.0, 2.38, 0.2, 0.0);
        assert!(a0.is_finite() && a0 > 1.0);
        assert!((a0 - 22.881905).abs() < 1e-6);
    }

    #[test]
    fn rejection_exponent_matches_theorem_3() {
        let a = optimal_threshold(200.0, 2.38, 0.2, 0.05);
        assert!((rejection_exponent(0.2, 0.2, 0.05).unwrap() - 1.0).abs() < 1e-9);
        let h3 = rejection_exponent(0.3, 0.2, 0.05).unwrap();
        assert!((h3 - 1.9588).abs() < 1e-3);
        assert!((false_rejection(a, Some(h3)) - 8.62e-3).abs() < 1e-4);
        assert!((rejection_exponent(0.5, 0.2, 0.05).unwrap() - 4.0224).abs() < 1e-3);
        assert!((rejection_exponent(0.15, 0.2, 0.05).unwrap() - 0.4762).abs() < 1e-3);
        assert_eq!(rejection_exponent(0.1, 0.2, 0.05), None); // positive drift
        assert_eq!(false_rejection(a, None), 1.0);
        assert_eq!(false_rejection(f64::INFINITY, Some(1.0)), 0.0);
        assert_eq!(false_rejection(f64::INFINITY, None), 0.0);
    }

    #[test]
    fn corrected_stop_uses_the_corrected_denominator() {
        // One test, eps 0.5, m 7 (P_g = 0.5^7), A 30, eta0 0.05: corrected k 395.18
        // (standard 381.95; the printed eq. 16 would give 11502).
        let mut h = SprtHistory::new();
        h.push(SprtTest {
            epsilon: 0.5,
            delta: 0.05,
            a: 30.0,
            start_draw: 0,
        });
        let stop = corrected_stop(&h, 7.0 * 0.5f64.ln(), 0.5, 0.05f64.ln()).unwrap();
        assert_eq!(stop, 396);
        // Two tests: test 0 (0.2, 0.05, A*) for 100 draws, then test 1 (0.5, 0.05, A*) from draw 100,
        // at true eps 0.5: ln eta_prev = -0.78427, k_1 = 288.19 → stop 389.
        let mut h = SprtHistory::new();
        h.push(SprtTest {
            epsilon: 0.2,
            delta: 0.05,
            a: optimal_threshold(200.0, 2.38, 0.2, 0.05),
            start_draw: 0,
        });
        h.push(SprtTest {
            epsilon: 0.5,
            delta: 0.05,
            a: optimal_threshold(200.0, 2.38, 0.5, 0.05),
            start_draw: 100,
        });
        assert_eq!(
            corrected_stop(&h, 7.0 * 0.5f64.ln(), 0.5, 0.05f64.ln()),
            Some(389)
        );
    }

    #[test]
    fn corrected_stop_is_finite_at_the_extremes() {
        let mut h = SprtHistory::new();
        h.push(SprtTest {
            epsilon: 0.2,
            delta: 0.05,
            a: 11.3,
            start_draw: 0,
        });
        // P_g = 1 (all inliers): the first draw suffices.
        assert_eq!(corrected_stop(&h, 0.0, 1.0, 0.05f64.ln()), Some(1));
        // True eps below the design with positive drift: alpha = 1 → factor ln(1) = 0 → never stops on confidence.
        assert_eq!(
            corrected_stop(&h, 7.0 * 0.1f64.ln(), 0.1, 0.05f64.ln()),
            Some(usize::MAX)
        );
        assert_eq!(corrected_stop(&SprtHistory::new(), -1.0, 0.5, -3.0), None);
        // NaN fails closed.
        assert_eq!(
            corrected_stop(&h, 7.0 * 0.5f64.ln(), 0.5, f64::NAN),
            Some(usize::MAX)
        );
        // A = inf never rejects: standard RANSAC stop (382 at eps 0.5, m 7, eta0 0.05).
        let mut inf = SprtHistory::new();
        inf.push(SprtTest {
            epsilon: 0.05,
            delta: 0.05,
            a: f64::INFINITY,
            start_draw: 0,
        });
        assert_eq!(
            corrected_stop(&inf, 7.0 * 0.5f64.ln(), 0.5, 0.05f64.ln()),
            Some(382)
        );
    }
}
