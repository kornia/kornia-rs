//! The SPRT walk shared by the Chum-Matas and adaptive SPRT verifiers.

use super::{PointResidual, Workspace};
use rand::{rngs::StdRng, seq::SliceRandom, RngExt, SeedableRng};

/// Draws between reshuffles of the base evaluation order.
const RESHUFFLE_PERIOD: usize = 16;
/// Seed of the visit order's own generator ("PRT_WALK"), mixed with the
/// population.
const VISIT_SEED: u64 = 0x5052_545F_5741_4C4B;

/// Per-problem cost model of the SPRT design (see the module's callers).
///
/// `t_m` is the minimal-fit time per sample in units of one point of the
/// walk, `m_s` the mean number of verified models per fitted sample (a draw
/// `check_sample` rejects is not fitted), and `walk_ratio` the
/// walk's time per point over the batch scorer's.
///
/// The constants are calibrated on this machine (x86-64, AVX2), median of 3
/// runs of `sprt_cost_calibration`, on 2026-12-08. The walk's per-point cost
/// includes the scalar residual's CPU-feature dispatch, which the batch SIMD
/// scorer amortizes, so `walk_ratio` is well above VSAC's 1.05. `t_m` and
/// `walk_ratio` come from synthetic data (N = 1000, 40 % inliers); the F7 and
/// AP3P `m_s` come from the real-data smoke stage (St Peter's and EPOS tune
/// splits, 2026-12-08), where the synthetic scenes were off.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SprtCosts {
    /// Fit time per sample, in point verifications.
    pub t_m: f64,
    /// Candidate models per sample.
    pub m_s: f64,
    /// Walk time per point over batch-scorer time per point.
    pub walk_ratio: f64,
}

impl SprtCosts {
    /// Seven-point fundamental matrix: fit 377.8 ns, walk 3.817 ns/point,
    /// batch 1.093 ns/point; `m_s` 1.29 is the real-data median, smoke stage
    /// 2026-12-08 (synthetic scenes gave 0.229 candidates per sample).
    pub const F7: Self = Self::new(99.0, 1.29, 3.49);
    /// Eight-point fundamental matrix: fit 857.3 ns, walk 3.512 ns/point,
    /// batch 0.933 ns/point, 1.000 candidates per sample.
    pub const F8: Self = Self::new(244.1, 1.0, 3.76);
    /// Five-point essential matrix: fit 3874.9 ns, walk 3.560 ns/point,
    /// batch 0.962 ns/point, 4.284 candidates per sample.
    pub const E5: Self = Self::new(1088.5, 4.28, 3.70);
    /// Four-point homography: fit 54.4 ns, walk 2.820 ns/point, batch
    /// 0.953 ns/point, 1.000 candidates per sample.
    pub const H4: Self = Self::new(19.3, 1.0, 2.96);
    /// Minimal P3P (up to four poses): fit 227.0 ns, walk 4.182 ns/point,
    /// batch 0.414 ns/point; `m_s` 1.95 is the real-data median, smoke stage
    /// 2026-12-08 (synthetic scenes gave 1.287 candidates per sample).
    pub const AP3P: Self = Self::new(54.3, 1.95, 10.10);
    /// EPnP: fit 5134.4 ns, walk 4.067 ns/point, batch 0.418 ns/point, 0.706
    /// candidates per sample.
    pub const EPNP: Self = Self::new(1262.5, 0.71, 9.73);

    const fn new(t_m: f64, m_s: f64, walk_ratio: f64) -> Self {
        Self {
            t_m,
            m_s,
            walk_ratio,
        }
    }
}

/// Counters and current design of an SPRT verifier.
#[derive(Clone, Copy, Debug, Default)]
pub struct SprtStats {
    /// Candidates passed to `verify`.
    pub models_verified: u64,
    /// Candidates rejected by the likelihood-ratio test.
    pub sprt_rejections: u64,
    /// Candidates rejected by the exact support bound.
    pub bound_rejections: u64,
    /// Residual evaluations made by all walks.
    pub points_evaluated: u64,
    /// Tests designed so far.
    pub tests_designed: u32,
    /// Current test's design inlier ratio of a good model.
    pub epsilon: f64,
    /// Current test's design inlier ratio of a bad model.
    pub delta: f64,
    /// Current test's threshold.
    pub a: f64,
    /// Whether the current test walks (A-SPRT gate).
    pub active: bool,
    /// Whether the A-SPRT warm-up is over.
    pub warmup_done: bool,
    /// A-SPRT estimate of the random-model support.
    pub lambda_hat: f64,
    /// Candidates per sample in use.
    pub m_s: f64,
    /// Fit cost in point verifications in use.
    pub t_m: f64,
    /// Last draw count seen.
    pub draws: u64,
}

/// The order in which a verifier visits the observations.
///
/// One base permutation, reshuffled at most once per draw, on draws with
/// `draws % 16 == phase`, and rotated by a random offset per candidate: O(1)
/// per candidate, and each point occupies each visit slot with probability
/// 1/n.
///
/// The order draws from its own generator, seeded from the population, never
/// from the run's: an SPRT run then draws the same minimal samples as the run
/// without a verifier until a verification decision changes its course.
pub(crate) struct VisitOrder {
    order: Vec<usize>,
    reshuffle_phase: usize,
    rng: StdRng,
    /// Draw of the last reshuffle.
    shuffled_at: Option<usize>,
}

impl VisitOrder {
    /// The identity order over `population` points.
    pub(crate) fn new(population: usize, reshuffle_phase: usize) -> Self {
        Self {
            order: (0..population).collect(),
            reshuffle_phase,
            rng: StdRng::seed_from_u64(VISIT_SEED ^ population as u64),
            shuffled_at: None,
        }
    }

    /// Reshuffle if `draws` calls for it and the order was not reshuffled on
    /// this draw yet, and return the random start offset of this candidate's
    /// walk.
    pub(crate) fn start(&mut self, draws: usize) -> usize {
        let n = self.order.len();
        if n == 0 {
            return 0;
        }
        if draws % RESHUFFLE_PERIOD == self.reshuffle_phase && self.shuffled_at != Some(draws) {
            self.order.shuffle(&mut self.rng);
            self.shuffled_at = Some(draws);
        }
        self.rng.random_range(0..n)
    }

    /// Number of points.
    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }
}

/// How a walk ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalkOutcome {
    /// Every point was visited.
    Accepted {
        /// Inliers among all points.
        inliers: usize,
    },
    /// The likelihood ratio crossed `ln A`.
    RejectedSprt {
        /// Points visited.
        tested: usize,
        /// Inliers among them.
        inliers: usize,
    },
    /// The candidate cannot reach the best support any more.
    RejectedBound,
}

/// Walk the points from `start`, writing every visited residual to
/// `ws.residuals`.
///
/// `steps` is `(ln(delta/epsilon), ln((1-delta)/(1-epsilon)), ln A)`; `None`
/// runs no SPRT. A finite `residual <= threshold` is an inlier. Unless
/// `best_support` is 0, a candidate whose inliers plus unvisited points fall
/// below it is rejected by the exact bound. A full walk sets
/// `ws.residuals_complete`. `points` accumulates the residual evaluations.
///
/// On x86_64 CPUs with AVX2 and FMA the loop runs in one function compiled
/// with those features, so the residual inlines into it: the Sampson terms'
/// fused multiply-adds and PnP's `f32::mul_add` become single instructions
/// instead of a call per point. The residuals are the same bits on either
/// path (`mul_add` rounds once on both, and Rust never fuses `a * b + c`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn walk<P: PointResidual>(
    problem: &P,
    model: &P::Model,
    order: &VisitOrder,
    start: usize,
    threshold: f64,
    steps: Option<(f64, f64, f64)>,
    best_support: usize,
    ws: &mut Workspace,
    points: &mut u64,
) -> WalkOutcome {
    #[cfg(target_arch = "x86_64")]
    if crate::ransac::residuals::x86_simd() {
        // SAFETY: `x86_simd` checked at runtime that this CPU has AVX2 and
        // FMA, the features `walk_avx2_fma` is compiled with.
        return unsafe {
            walk_avx2_fma(
                problem,
                model,
                order,
                start,
                threshold,
                steps,
                best_support,
                ws,
                points,
            )
        };
    }
    walk_loop(
        problem,
        model,
        order,
        start,
        threshold,
        steps,
        best_support,
        ws,
        points,
    )
}

/// [`walk_loop`] compiled with AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn walk_avx2_fma<P: PointResidual>(
    problem: &P,
    model: &P::Model,
    order: &VisitOrder,
    start: usize,
    threshold: f64,
    steps: Option<(f64, f64, f64)>,
    best_support: usize,
    ws: &mut Workspace,
    points: &mut u64,
) -> WalkOutcome {
    walk_loop(
        problem,
        model,
        order,
        start,
        threshold,
        steps,
        best_support,
        ws,
        points,
    )
}

/// The walk itself (see [`walk`]), inlined into each instance.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn walk_loop<P: PointResidual>(
    problem: &P,
    model: &P::Model,
    order: &VisitOrder,
    start: usize,
    threshold: f64,
    steps: Option<(f64, f64, f64)>,
    best_support: usize,
    ws: &mut Workspace,
    points: &mut u64,
) -> WalkOutcome {
    let n = order.len();
    let residual_of = problem.residual_fn(model);
    let residuals = &mut ws.residuals[..n];
    let (inlier_step, outlier_step, ln_a) = steps.unwrap_or((0.0, 0.0, f64::INFINITY));
    let split = start.min(n);
    let visits = order.order[split..].iter().chain(&order.order[..split]);
    let mut llr = 0.0;
    let mut inliers = 0usize;
    for (k, &index) in visits.enumerate() {
        let residual = residual_of(index);
        *points += 1;
        residuals[index] = residual;
        if residual.is_finite() && residual <= threshold {
            inliers += 1;
            llr += inlier_step;
        } else {
            if best_support > 0 && inliers + (n - k - 1) < best_support {
                return WalkOutcome::RejectedBound;
            }
            llr += outlier_step;
            if llr > ln_a {
                return WalkOutcome::RejectedSprt {
                    tested: k + 1,
                    inliers,
                };
            }
        }
    }
    ws.residuals_complete = true;
    WalkOutcome::Accepted { inliers }
}

/// The residuals a full walk of `model` writes, from start 0, through the
/// dispatched [`walk`] and through the portable loop.
#[cfg(test)]
pub(crate) fn full_walk_residuals<P: PointResidual>(
    problem: &P,
    model: &P::Model,
) -> (Vec<f64>, Vec<f64>) {
    let n = problem.num_observations();
    let order = VisitOrder::new(n, 0);
    let mut ws = Workspace::new(vec![false; n]);
    let mut points = 0u64;
    let mut run = |dispatched: bool| {
        ws.residuals = vec![f64::NAN; n];
        ws.residuals_complete = false;
        let walk_fn = if dispatched {
            walk::<P>
        } else {
            walk_loop::<P>
        };
        let outcome = walk_fn(
            problem,
            model,
            &order,
            0,
            0.0,
            None,
            0,
            &mut ws,
            &mut points,
        );
        assert!(matches!(outcome, WalkOutcome::Accepted { .. }));
        assert!(ws.residuals_complete);
        std::mem::take(&mut ws.residuals)
    };
    let dispatched = run(true);
    let portable = run(false);
    (dispatched, portable)
}

/// Time the pieces of the SPRT cost model on `problem` and print
/// `problem fit_ns_per_sample walk_ns_per_point batch_ns_per_point m_s
/// sample_ns_per_draw check_sample_pass_rate`.
///
/// Fits 5000 random samples that pass `check_sample` (fit time includes
/// `check_model`), then walks and batch-scores up to 2000 of their candidates
/// in full (`steps = None`, `best_support = 0`). `sample_ns_per_draw` times
/// drawing a minimal sample plus `check_sample` over 20000 draws, rejected
/// draws included.
#[cfg(test)]
pub(crate) fn print_cost_calibration<P, Sc>(
    name: &str,
    problem: &mut P,
    scorer: &mut Sc,
    thresh_sq: f64,
) where
    P: PointResidual,
    Sc: super::Scorer<P>,
{
    use rand::{rngs::StdRng, SeedableRng};
    use std::hint::black_box;
    use std::time::Instant;

    const SAMPLES: usize = 5000;
    const CANDIDATES: usize = 2000;
    const DRAWS: usize = 20000;
    let n = problem.num_observations();
    let mut rng = StdRng::seed_from_u64(11);
    let mut samples: Vec<Vec<usize>> = Vec::with_capacity(SAMPLES);
    while samples.len() < SAMPLES {
        let mut sample = vec![0; problem.sample_size()];
        crate::ransac::sample_distinct_indices(&mut rng, n, &mut sample);
        if problem.check_sample(&sample) {
            samples.push(sample);
        }
    }

    let mut draw_rng = StdRng::seed_from_u64(12);
    let mut sample = vec![0; problem.sample_size()];
    let mut draw_all = |problem: &P, draws: usize| -> usize {
        let mut passed = 0;
        for _ in 0..draws {
            crate::ransac::sample_distinct_indices(&mut draw_rng, n, &mut sample);
            passed += problem.check_sample(black_box(&sample)) as usize;
        }
        passed
    };
    black_box(draw_all(problem, DRAWS / 10));
    let start = Instant::now();
    let passed = black_box(draw_all(problem, DRAWS));
    let sample_ns = start.elapsed().as_nanos() as f64 / DRAWS as f64;
    let pass_rate = passed as f64 / DRAWS as f64;
    let fit_all = |problem: &mut P, samples: &[Vec<usize>]| -> usize {
        let mut kept = 0;
        for sample in samples {
            problem.fit_minimal(sample);
            kept += problem
                .candidates()
                .iter()
                .filter(|model| problem.check_model(sample, model))
                .count();
        }
        kept
    };
    black_box(fit_all(problem, &samples[..500]));
    let start = Instant::now();
    let kept = black_box(fit_all(problem, &samples));
    let fit_ns = start.elapsed().as_nanos() as f64 / SAMPLES as f64;
    let m_s = kept as f64 / SAMPLES as f64;

    let mut models = Vec::with_capacity(CANDIDATES);
    'collect: for sample in &samples {
        problem.fit_minimal(sample);
        for model in problem.candidates() {
            if problem.check_model(sample, model) {
                models.push(model.clone());
                if models.len() == CANDIDATES {
                    break 'collect;
                }
            }
        }
    }
    let order = VisitOrder::new(n, 0);
    let mut ws = Workspace::new(vec![false; n]);
    ws.residuals = vec![0.0; n];
    let mut points = 0u64;
    let mut walk_all = |problem: &P, ws: &mut Workspace, models: &[P::Model]| {
        let mut inliers = 0usize;
        for model in models {
            if let WalkOutcome::Accepted { inliers: i } = walk(
                problem,
                model,
                &order,
                0,
                thresh_sq,
                None,
                0,
                ws,
                &mut points,
            ) {
                inliers += i;
            }
        }
        inliers
    };
    black_box(walk_all(problem, &mut ws, &models[..200]));
    let start = Instant::now();
    black_box(walk_all(problem, &mut ws, &models));
    let walk_ns = start.elapsed().as_nanos() as f64 / (models.len() * n) as f64;

    let mut batch_all = |problem: &P, ws: &mut Workspace, models: &[P::Model]| {
        let mut support = 0usize;
        for model in models {
            support += scorer.score_full(problem, model, ws).support;
        }
        support
    };
    black_box(batch_all(problem, &mut ws, &models[..200]));
    let start = Instant::now();
    black_box(batch_all(problem, &mut ws, &models));
    let batch_ns = start.elapsed().as_nanos() as f64 / (models.len() * n) as f64;
    println!(
        "{name} {fit_ns:.1} {walk_ns:.3} {batch_ns:.3} {m_s:.3} {sample_ns:.1} {pass_rate:.3}"
    );
}
