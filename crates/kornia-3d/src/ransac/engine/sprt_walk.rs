//! The SPRT walk shared by the Chum-Matas and adaptive SPRT verifiers.

use super::{PointResidual, Workspace};
use rand::{seq::SliceRandom, Rng, RngExt};

/// Draws between reshuffles of the base evaluation order.
const RESHUFFLE_PERIOD: usize = 16;

/// Per-problem cost model of the SPRT design (see the module's callers).
///
/// `t_m` is the minimal-fit time per sample in units of one point of the
/// walk, `m_s` the mean number of candidates per sample, and `walk_ratio` the
/// walk's time per point over the batch scorer's. The calibrated constants
/// are x86 (AVX2) numbers.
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
    /// Seven-point fundamental matrix.
    pub const F7: Self = Self::new(200.0, 2.38, 1.05);
    /// Eight-point fundamental matrix.
    pub const F8: Self = Self::new(200.0, 1.0, 1.05);
    /// Five-point essential matrix.
    pub const E5: Self = Self::new(1000.0, 4.0, 1.05);
    /// Four-point homography.
    pub const H4: Self = Self::new(200.0, 1.0, 1.05);
    /// Minimal P3P (up to four poses).
    pub const AP3P: Self = Self::new(800.0, 1.38, 1.05);
    /// EPnP.
    pub const EPNP: Self = Self::new(800.0, 1.0, 1.05);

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
/// One base permutation, reshuffled when `draws % 16 == phase` and rotated by
/// a random offset per candidate: O(1) per candidate, and each point occupies
/// each visit slot with probability 1/n.
pub(crate) struct VisitOrder {
    order: Vec<usize>,
    reshuffle_phase: usize,
}

impl VisitOrder {
    /// The identity order over `population` points.
    pub(crate) fn new(population: usize, reshuffle_phase: usize) -> Self {
        Self {
            order: (0..population).collect(),
            reshuffle_phase,
        }
    }

    /// Reshuffle if `draws` calls for it and return the random start offset
    /// of this candidate's walk.
    pub(crate) fn start<R: Rng>(&mut self, draws: usize, rng: &mut R) -> usize {
        let n = self.order.len();
        if n == 0 {
            return 0;
        }
        if draws % RESHUFFLE_PERIOD == self.reshuffle_phase {
            self.order.shuffle(rng);
        }
        rng.random_range(0..n)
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
#[allow(clippy::too_many_arguments)]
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
