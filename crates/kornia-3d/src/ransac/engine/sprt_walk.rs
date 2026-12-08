//! The chunked SPRT walk shared by the Chum-Matas, adaptive and fast Wald
//! SPRT verifiers.

use super::Problem;
use crate::ransac::residuals::WalkIsa;
use rand::{rngs::StdRng, seq::SliceRandom, RngExt, SeedableRng};

/// Points per step of [`chunk_walk_with`]: the SPRT and the exact bound are
/// checked after each chunk.
pub(crate) const CHUNK: usize = 16;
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
/// runs of `sprt_cost_calibration`, on 2026-12-08, with the walk's AVX2+FMA
/// instance (the residual inlined, no call per point) over 16-point chunks. `t_m` is
/// `(fit_ns + sample_ns / f) / walk_ns`: the fit of one fitted sample
/// (`check_model` included) plus the draws it takes to get one, each drawing
/// a minimal sample and running `check_sample`, where `f` is the real-data
/// fraction of draws that pass `check_sample`. The chunked SIMD walk costs
/// about as much per point as the batch scorer (`walk_ratio` 0.84-1.16; VSAC
/// uses 1.05). `t_m` and `walk_ratio` come from synthetic data (N = 1000,
/// 40 % inliers); the F7 and AP3P `m_s` come from the real-data smoke stage
/// (St Peter's and EPOS tune splits, 2026-12-08), where the synthetic scenes
/// were off.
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
    /// Seven-point fundamental matrix: fit 344.2 ns, sample 18.0 ns per draw
    /// (f = 1), walk 0.569 ns/point, batch 0.656 ns/point; `m_s` 1.29 is the
    /// real-data median, smoke stage 2026-12-08 (synthetic scenes gave 0.229
    /// candidates per sample); 2026-12-08, chunked walk.
    pub const F7: Self = Self::new(636.6, 1.29, 0.87);
    /// Eight-point fundamental matrix: fit 787.3 ns, sample 21.2 ns per draw
    /// (f = 1), walk 0.588 ns/point, batch 0.661 ns/point, 1.000 candidates
    /// per sample; 2026-12-08, chunked walk.
    pub const F8: Self = Self::new(1375.0, 1.0, 0.89);
    /// Five-point essential matrix: fit 3591.7 ns, sample 11.7 ns per draw
    /// (f = 1), walk 0.565 ns/point, batch 0.670 ns/point, 4.284 candidates
    /// per sample; 2026-12-08, chunked walk.
    pub const E5: Self = Self::new(6377.7, 4.28, 0.84);
    /// Four-point homography: fit 51.4 ns, sample 30.8 ns per draw, walk
    /// 0.591 ns/point, batch 0.699 ns/point, 1.000 candidates per fitted
    /// sample. `f` = 0.23 of the draws pass `check_sample` on real data: the
    /// smoke stage's per-draw `m_s` median (0.233, EVD and HPatchesSeq,
    /// 2026-12-08) over its per-fitted-draw `m_s` (1.000); the synthetic
    /// scene passes 0.213; 2026-12-08, chunked walk.
    pub const H4: Self = Self::new(313.6, 1.0, 0.85);
    /// Minimal P3P (up to four poses): fit 216.5 ns, sample 6.5 ns per draw
    /// (f = 1), walk 0.452 ns/point, batch 0.407 ns/point; `m_s` 1.95 is the
    /// real-data median, smoke stage 2026-12-08 (synthetic scenes gave 1.287
    /// candidates per sample); 2026-12-08, chunked walk.
    pub const AP3P: Self = Self::new(493.4, 1.95, 1.11);
    /// EPnP: fit 5040.4 ns, sample 10.1 ns per draw (f = 1), walk
    /// 0.480 ns/point, batch 0.413 ns/point, 0.706 candidates per sample;
    /// 2026-12-08, chunked walk.
    pub const EPNP: Self = Self::new(10521.9, 0.71, 1.16);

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
    /// Points counted: the positions every chunked walk visited, plus, for
    /// A-SPRT, the population once per full score of its warm-up.
    pub points_evaluated: u64,
    /// Tests designed so far.
    pub tests_designed: u32,
    /// Current test's design inlier ratio of a good model.
    pub epsilon: f64,
    /// Current test's design inlier ratio of a bad model.
    pub delta: f64,
    /// Current test's threshold.
    pub a: f64,
    /// Whether the current test can reject: `A` is finite (`epsilon >
    /// delta`), and for A-SPRT its gate is on. A verifier walks a candidate
    /// only while it is set.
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
/// One permutation for the whole run, rotated by a random offset per
/// candidate, as in VSAC and OpenCV: O(1) per candidate, and each point
/// occupies each visit slot with probability 1/n. The permutation never
/// changes, so a layout built from [`Self::permutation`] stays valid for the
/// whole run.
///
/// The order draws from its own generator, seeded from the population, never
/// from the run's: an SPRT run then draws the same minimal samples as the run
/// without a verifier until a verification decision changes its course.
pub(crate) struct VisitOrder {
    order: Vec<usize>,
    rng: StdRng,
}

impl VisitOrder {
    /// A shuffled order over `population` points. The permutation is
    /// shuffled here, from the order's own seeded generator, so no walk
    /// follows the input order (sorted by confidence or score, which breaks
    /// SPRT's random-order assumption).
    pub(crate) fn new(population: usize) -> Self {
        let mut order: Vec<usize> = (0..population).collect();
        let mut rng = StdRng::seed_from_u64(VISIT_SEED ^ population as u64);
        order.shuffle(&mut rng);
        Self { order, rng }
    }

    /// A random start offset for a [`chunk_walk_with`], from the order's own
    /// generator.
    pub(crate) fn chunk_start(&mut self) -> usize {
        let n = self.order.len();
        if n == 0 {
            0
        } else {
            self.rng.random_range(0..n)
        }
    }

    /// The visit permutation: walk position `p` visits observation
    /// `permutation()[p]`.
    pub(crate) fn permutation(&self) -> &[usize] {
        &self.order
    }

    /// Number of points.
    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }
}

/// A problem whose inlier test runs on contiguous chunks of a permuted copy
/// of its observations: the chunked SPRT walk ([`chunk_walk_with`]) of the
/// verifiers, at the cost of the preset scorer's SIMD kernel.
pub(crate) trait ChunkWalk: Problem {
    /// The problem's correspondences, permuted for walking; built once per run.
    type Layout;
    /// A candidate prepared once for its walk (e.g. Sampson coefficients).
    type Prepared;

    /// The observations in the order `perm`, a permutation of
    /// `0..num_observations()`: layout position `p` holds observation
    /// `perm[p]`.
    fn walk_layout(&self, perm: &[usize]) -> Self::Layout;

    /// `model`, prepared for [`Self::chunk_inliers`].
    fn prepare(&self, model: &Self::Model) -> Self::Prepared;

    /// Inclusive inliers among layout positions `start..end` (`end - start <=
    /// CHUNK`), counted by the `isa` kernels without branches or a mask.
    ///
    /// Under the instance [`WalkIsa::detect`] returns, each decision is
    /// exactly the preset scorer's for that observation: summed over every
    /// position, the count is `score_full`'s support. Implementations are
    /// `#[inline(always)]`, so the kernels inline into the walk instance
    /// compiled for `isa`.
    fn chunk_inliers(
        &self,
        layout: &Self::Layout,
        prepared: &Self::Prepared,
        isa: WalkIsa,
        start: usize,
        end: usize,
    ) -> usize;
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

/// [`chunk_walk_with`] with a step table built for this one walk: `steps` is
/// `(ln(delta/epsilon), ln((1-delta)/(1-epsilon)), ln A)`, `None` runs no
/// SPRT.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_walk<P: ChunkWalk>(
    problem: &P,
    layout: &P::Layout,
    prepared: &P::Prepared,
    start: usize,
    steps: Option<(f64, f64, f64)>,
    grace: usize,
    best_support: usize,
    points: &mut u64,
) -> WalkOutcome {
    let table = StepTable::new(steps);
    chunk_walk_with(
        problem,
        layout,
        prepared,
        start,
        &table,
        grace,
        best_support,
        points,
    )
}

/// The ratio's growth per chunk for the steps `(ln(delta/epsilon),
/// ln((1-delta)/(1-epsilon)), ln A)`, `(0, 0, +inf)` without an SPRT.
struct StepTable {
    /// The steps, as given.
    steps: (f64, f64, f64),
    /// The growth of a full chunk with `k` inliers, at index `k`.
    full: [f64; CHUNK + 1],
}

impl StepTable {
    /// The table of `steps` (`None`: no SPRT).
    fn new(steps: Option<(f64, f64, f64)>) -> Self {
        let steps = steps.unwrap_or((0.0, 0.0, f64::INFINITY));
        let mut table = Self {
            steps,
            full: [0.0; CHUNK + 1],
        };
        for k in 0..=CHUNK {
            table.full[k] = table.chunk_step(CHUNK, k);
        }
        table
    }

    /// Whether this is the table of `steps`, bit for bit.
    fn is_for(&self, steps: Option<(f64, f64, f64)>) -> bool {
        let bits = |(a, b, c): (f64, f64, f64)| (a.to_bits(), b.to_bits(), c.to_bits());
        bits(self.steps) == bits(steps.unwrap_or((0.0, 0.0, f64::INFINITY)))
    }

    /// The growth of a chunk of `len` positions with `k` inliers.
    #[inline(always)]
    fn chunk_step(&self, len: usize, k: usize) -> f64 {
        let (inlier_step, outlier_step, _) = self.steps;
        k as f64 * inlier_step + (len - k) as f64 * outlier_step
    }
}

/// Walk the layout positions in chunks of [`CHUNK`] from `start`, wrapping
/// around, until the SPRT or the exact bound rejects the candidate or every
/// position is visited.
///
/// `table` holds the steps `(ln(delta/epsilon), ln((1-delta)/(1-epsilon)),
/// ln A)` ([`StepTable`]; `(0, 0, +inf)` runs no SPRT). After each chunk of
/// `len` positions with `k` inliers the log-likelihood ratio grows by `k
/// ln(delta/epsilon) + (len - k) ln((1-delta)/(1-epsilon))`. The SPRT rejects only once `grace` positions
/// are visited; the ratio accumulates from the first position on. Unless
/// `best_support` is 0, a candidate whose inliers plus unvisited positions
/// fall below it is rejected by the exact bound, grace or not; that is
/// checked first, so a chunk that triggers both counts as a bound rejection,
/// as in the per-point walk. A chunk that straddles the end of the layout is
/// counted in two calls and checked once. `points` accumulates the positions
/// counted.
///
/// All tests run only at chunk ends. The bound, which never grows during a
/// walk, then rejects at most `CHUNK - 1` points later than a per-point
/// check. The SPRT rejects only where a per-point check would have rejected
/// already (with `delta < epsilon` the ratio peaks right after an outlier),
/// at most `CHUNK - 1` points later, and misses a crossing that the rest of
/// its chunk takes back below `ln A`: it is conservative, never rejecting a
/// model earlier. For the same reason a `grace` that is not a chunk end
/// lasts until the next chunk end (the last position, at the latest).
///
/// The CPU is checked once per walk: the whole walk runs in one function
/// compiled with the features of the kernels it counts with (AVX2 and FMA,
/// NEON, or none), into which those kernels inline. The walk keeps no
/// residuals: an accepted candidate is scored again by the preset scorer.
///
/// [`ChunkWalker::walk`] keeps its table while the steps do not change.
#[allow(clippy::too_many_arguments)]
#[inline]
fn chunk_walk_with<P: ChunkWalk>(
    problem: &P,
    layout: &P::Layout,
    prepared: &P::Prepared,
    start: usize,
    table: &StepTable,
    grace: usize,
    best_support: usize,
    points: &mut u64,
) -> WalkOutcome {
    let state = WalkState {
        llr: 0.0,
        inliers: 0,
        tested: 0,
        n: problem.num_observations(),
        grace,
        best_support,
        ln_a: table.steps.2,
    };
    match WalkIsa::detect() {
        #[cfg(target_arch = "x86_64")]
        WalkIsa::Avx2Fma(token) => {
            // SAFETY: the token proves this CPU has AVX2 and FMA, the
            // features `chunk_walk_avx2_fma` is compiled with.
            unsafe { chunk_walk_avx2_fma(token, problem, layout, prepared, start, table, state) }
                .finish(points)
        }
        #[cfg(target_arch = "aarch64")]
        WalkIsa::Neon => {
            // SAFETY: NEON is baseline on aarch64, the feature
            // `chunk_walk_neon` is compiled with.
            unsafe { chunk_walk_neon(problem, layout, prepared, start, table, state) }
                .finish(points)
        }
        WalkIsa::Scalar => chunk_walk_loop(
            WalkIsa::Scalar,
            problem,
            layout,
            prepared,
            start,
            table,
            state,
        )
        .finish(points),
    }
}

/// [`chunk_walk_loop`] with the NEON kernels.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn chunk_walk_neon<P: ChunkWalk>(
    problem: &P,
    layout: &P::Layout,
    prepared: &P::Prepared,
    start: usize,
    table: &StepTable,
    state: WalkState,
) -> Walked {
    chunk_walk_loop(
        WalkIsa::Neon,
        problem,
        layout,
        prepared,
        start,
        table,
        state,
    )
}

/// [`chunk_walk_loop`] with the AVX2+FMA kernels, compiled with those
/// features; `token` proves them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn chunk_walk_avx2_fma<P: ChunkWalk>(
    token: crate::ransac::residuals::Avx2Fma,
    problem: &P,
    layout: &P::Layout,
    prepared: &P::Prepared,
    start: usize,
    table: &StepTable,
    state: WalkState,
) -> Walked {
    chunk_walk_loop(
        WalkIsa::Avx2Fma(token),
        problem,
        layout,
        prepared,
        start,
        table,
        state,
    )
}

/// A walk's running state and its limits.
struct WalkState {
    /// Log-likelihood ratio so far.
    llr: f64,
    /// Inliers among the positions visited.
    inliers: usize,
    /// Positions visited.
    tested: usize,
    /// Number of positions.
    n: usize,
    /// Positions visited before the SPRT may reject.
    grace: usize,
    /// Support the candidate must reach (0: no bound).
    best_support: usize,
    /// The SPRT rejects above this ratio.
    ln_a: f64,
}

impl WalkState {
    /// Add a chunk of `len` positions with `k` inliers that grows the ratio
    /// by `step`, and return the outcome if the bound or the SPRT rejects.
    #[inline(always)]
    fn after_chunk(&mut self, len: usize, k: usize, step: f64) -> Option<WalkOutcome> {
        self.tested += len;
        self.inliers += k;
        if self.best_support > 0 && self.inliers + (self.n - self.tested) < self.best_support {
            return Some(WalkOutcome::RejectedBound);
        }
        self.llr += step;
        (self.llr > self.ln_a && self.tested >= self.grace).then_some(WalkOutcome::RejectedSprt {
            tested: self.tested,
            inliers: self.inliers,
        })
    }
}

/// How a walk ended and how many positions it counted.
struct Walked {
    outcome: WalkOutcome,
    tested: usize,
}

impl Walked {
    /// Add the positions counted to `points` and return the outcome.
    #[inline(always)]
    fn finish(self, points: &mut u64) -> WalkOutcome {
        *points += self.tested as u64;
        self.outcome
    }
}

/// The walk itself (see [`chunk_walk_with`]), inlined into each instance, where
/// `isa` is a constant. Chunks that fit before the end of the layout run in
/// a tight loop; the chunk across the end and a short last chunk take the
/// general path.
#[inline(always)]
fn chunk_walk_loop<P: ChunkWalk>(
    isa: WalkIsa,
    problem: &P,
    layout: &P::Layout,
    prepared: &P::Prepared,
    start: usize,
    table: &StepTable,
    mut state: WalkState,
) -> Walked {
    let n = state.n;
    let full_step = &table.full;
    let mut position = if n == 0 { 0 } else { start % n };
    let outcome = 'walk: loop {
        while position + CHUNK <= n && state.tested + CHUNK <= n {
            let k = problem.chunk_inliers(layout, prepared, isa, position, position + CHUNK);
            debug_assert!(k <= CHUNK);
            position += CHUNK;
            let step = full_step[k.min(CHUNK)];
            if let Some(outcome) = state.after_chunk(CHUNK, k, step) {
                break 'walk outcome;
            }
        }
        if state.tested == n {
            break WalkOutcome::Accepted {
                inliers: state.inliers,
            };
        }
        if position == n {
            position = 0;
        }
        let len = CHUNK.min(n - state.tested);
        // The chunk's part before the end of the layout, then its wrapped part.
        let first = len.min(n - position);
        let mut k = problem.chunk_inliers(layout, prepared, isa, position, position + first);
        if first < len {
            k += problem.chunk_inliers(layout, prepared, isa, 0, len - first);
            position = len - first;
        } else {
            position += len;
        }
        let step = table.chunk_step(len, k);
        if let Some(outcome) = state.after_chunk(len, k, step) {
            break outcome;
        }
    };
    Walked {
        outcome,
        tested: state.tested,
    }
}

/// A verifier's chunked walk: its visit order and the problem's layout in
/// that order, built on the first walk (verifiers are built before they see
/// the problem), and the step table of the last walk's steps, rebuilt only
/// when they change. Nothing is allocated after the first walk.
pub(crate) struct ChunkWalker<L> {
    order: VisitOrder,
    layout: Option<L>,
    table: StepTable,
}

impl<L> ChunkWalker<L> {
    /// A walker over `population` observations, in an order shuffled once
    /// here from its own seeded generator.
    pub(crate) fn new(population: usize) -> Self {
        Self {
            order: VisitOrder::new(population),
            layout: None,
            table: StepTable::new(None),
        }
    }

    /// Number of observations.
    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }

    /// [`chunk_walk_with`] of `model` from a random start; builds the layout of
    /// `problem` on the first call, and the step table when `steps` differ
    /// from the last walk's.
    pub(crate) fn walk<P: ChunkWalk<Layout = L>>(
        &mut self,
        problem: &P,
        model: &P::Model,
        steps: Option<(f64, f64, f64)>,
        grace: usize,
        best_support: usize,
        points: &mut u64,
    ) -> WalkOutcome {
        debug_assert_eq!(
            self.order.len(),
            problem.num_observations(),
            "the walker was built for another population"
        );
        let order = &mut self.order;
        let layout = self
            .layout
            .get_or_insert_with(|| problem.walk_layout(order.permutation()));
        if !self.table.is_for(steps) {
            self.table = StepTable::new(steps);
        }
        let start = order.chunk_start();
        let prepared = problem.prepare(model);
        chunk_walk_with(
            problem,
            layout,
            &prepared,
            start,
            &self.table,
            grace,
            best_support,
            points,
        )
    }

    /// Whether the layout was built, i.e. whether any candidate was walked.
    #[cfg(test)]
    pub(crate) fn walked(&self) -> bool {
        self.layout.is_some()
    }
}

/// Time the pieces of the SPRT cost model on `problem` and print
/// `problem fit_ns_per_sample walk_ns_per_point batch_ns_per_point m_s
/// sample_ns_per_draw check_sample_pass_rate`.
///
/// Fits 5000 random samples that pass `check_sample` (fit time includes
/// `check_model`), then walks and batch-scores up to 2000 of their candidates
/// in full. The walk is the verifiers' [`ChunkWalker::walk`] with no SPRT and
/// no bound, from a random start, `prepare` included; batch scoring is
/// `score_full`. `walk_ns_per_point / batch_ns_per_point` is
/// [`SprtCosts::walk_ratio`]. `sample_ns_per_draw` times drawing a minimal
/// sample plus `check_sample` over 20000 draws, rejected draws included.
#[cfg(test)]
pub(crate) fn print_cost_calibration<P, Sc>(name: &str, problem: &mut P, scorer: &mut Sc)
where
    P: ChunkWalk,
    Sc: super::Scorer<P>,
{
    use super::Workspace;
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
    let mut walker = ChunkWalker::new(n);
    let mut points = 0u64;
    let mut walk_all = |problem: &P, models: &[P::Model]| {
        let mut inliers = 0usize;
        for model in models {
            if let WalkOutcome::Accepted { inliers: i } =
                walker.walk(problem, model, None, 0, 0, &mut points)
            {
                inliers += i;
            }
        }
        inliers
    };
    // The warm-up also builds the walker's layout, once per run.
    black_box(walk_all(problem, &models[..200]));
    let start = Instant::now();
    black_box(walk_all(problem, &models));
    let walk_ns = start.elapsed().as_nanos() as f64 / (models.len() * n) as f64;

    let mut ws = Workspace::new(vec![false; n]);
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

#[cfg(test)]
mod visit_order_tests {
    use super::VisitOrder;

    #[test]
    fn visit_order_never_starts_from_input_order() {
        const N: usize = 200;
        let mut order = VisitOrder::new(N);
        for _ in 0..5 {
            let start = order.chunk_start();
            let seq: Vec<usize> = order.order[start..]
                .iter()
                .chain(&order.order[..start])
                .copied()
                .collect();
            let all_steps_one = seq.windows(2).all(|w| (w[1] + N - w[0]) % N == 1);
            assert!(!all_steps_one, "walk from {start} follows the input order");
        }
    }
}

/// A test problem for the chunked walk and its verifiers.
#[cfg(test)]
pub(crate) mod test_problem {
    use super::super::PointResidual;
    use super::*;
    use std::cell::{Cell, RefCell};

    /// Observation `i` is an inlier of every model when `flags[i]`. Records
    /// the range of every `chunk_inliers` call and counts the layouts built.
    /// Its [`PointResidual::residual`] is 0 for an inlier and `+inf` for an
    /// outlier, for verifiers that compare residuals with a threshold.
    pub(crate) struct Flags {
        pub flags: Vec<bool>,
        pub calls: RefCell<Vec<(usize, usize)>>,
        pub layouts: Cell<usize>,
    }

    impl Flags {
        pub(crate) fn new(flags: Vec<bool>) -> Self {
            Self {
                flags,
                calls: RefCell::new(Vec::new()),
                layouts: Cell::new(0),
            }
        }

        /// `n` observations of which the first `inliers` are inliers.
        pub(crate) fn first(n: usize, inliers: usize) -> Self {
            Self::new((0..n).map(|i| i < inliers).collect())
        }
    }

    impl Problem for Flags {
        type Model = ();

        fn num_observations(&self) -> usize {
            self.flags.len()
        }

        fn sample_size(&self) -> usize {
            1
        }

        fn fit_minimal(&mut self, _sample: &[usize]) {}

        fn candidates(&self) -> &[()] {
            &[]
        }
    }

    impl PointResidual for Flags {
        fn residual(&self, _model: &(), index: usize) -> f64 {
            if self.flags[index] {
                0.0
            } else {
                f64::INFINITY
            }
        }
    }

    impl ChunkWalk for Flags {
        type Layout = Vec<bool>;
        type Prepared = ();

        fn walk_layout(&self, perm: &[usize]) -> Vec<bool> {
            self.layouts.set(self.layouts.get() + 1);
            perm.iter().map(|&i| self.flags[i]).collect()
        }

        fn prepare(&self, _model: &()) {}

        fn chunk_inliers(
            &self,
            layout: &Vec<bool>,
            _prepared: &(),
            _isa: WalkIsa,
            start: usize,
            end: usize,
        ) -> usize {
            assert!(start < end && end - start <= CHUNK && end <= layout.len());
            self.calls.borrow_mut().push((start, end));
            layout[start..end].iter().filter(|&&inlier| inlier).count()
        }
    }
}

#[cfg(test)]
mod chunk_walk_tests {
    use super::test_problem::Flags;
    use super::*;

    /// Steps of the test with `epsilon` 0.5, `delta` 0.05 and `A` 10: a
    /// per-point walk rejects after four straight outliers.
    fn steps() -> Option<(f64, f64, f64)> {
        Some(((0.05f64 / 0.5).ln(), (0.95f64 / 0.5).ln(), 10f64.ln()))
    }

    /// `chunk_walk` over the observations in input order, and the points it
    /// scored.
    fn walk_from(
        problem: &Flags,
        start: usize,
        steps: Option<(f64, f64, f64)>,
        best_support: usize,
    ) -> (WalkOutcome, u64) {
        let perm: Vec<usize> = (0..problem.flags.len()).collect();
        let layout = problem.walk_layout(&perm);
        let mut points = 0;
        let outcome = chunk_walk(
            problem,
            &layout,
            &(),
            start,
            steps,
            0,
            best_support,
            &mut points,
        );
        (outcome, points)
    }

    #[test]
    fn chunk_walk_rejects_all_outliers_and_accepts_all_inliers() {
        const N: usize = 100;
        let outliers = Flags::new(vec![false; N]);
        // Checked at the first chunk end, not after the fourth point.
        let (outcome, points) = walk_from(&outliers, 30, steps(), 0);
        let rejected = WalkOutcome::RejectedSprt {
            tested: CHUNK,
            inliers: 0,
        };
        assert_eq!((outcome, points), (rejected, CHUNK as u64));
        assert_eq!(*outliers.calls.borrow(), [(30, 30 + CHUNK)]);
        // A chunk across the end of the layout: two calls, one check.
        outliers.calls.borrow_mut().clear();
        assert_eq!(walk_from(&outliers, 95, steps(), 0).0, rejected);
        assert_eq!(*outliers.calls.borrow(), [(95, N), (0, CHUNK - 5)]);
        // Without an SPRT, nothing rejects them.
        let (outcome, points) = walk_from(&outliers, 95, None, 0);
        assert_eq!(outcome, WalkOutcome::Accepted { inliers: 0 });
        assert_eq!(points, N as u64);

        // All inliers: every position once per walk, from a random start;
        // the walker builds its layout on the first walk only.
        let inliers = Flags::new(vec![true; N]);
        let mut walker = ChunkWalker::new(N);
        for _ in 0..3 {
            inliers.calls.borrow_mut().clear();
            let mut points = 0;
            let outcome = walker.walk(&inliers, &(), steps(), 0, 0, &mut points);
            assert_eq!(outcome, WalkOutcome::Accepted { inliers: N });
            assert_eq!(points, N as u64);
            let mut visits = [0usize; N];
            for &(start, end) in inliers.calls.borrow().iter() {
                visits[start..end].iter_mut().for_each(|v| *v += 1);
            }
            assert!(visits.iter().all(|&v| v == 1), "{visits:?}");
        }
        assert_eq!(inliers.layouts.get(), 1);
    }

    #[test]
    fn chunk_walk_exact_bound_rejects() {
        const N: usize = 64;
        const SUPPORT: usize = 40;
        // 40 inliers, then 24 outliers.
        let problem = Flags::new((0..N).map(|i| i < SUPPORT).collect());
        for start in 0..N {
            // A tie with the best support is never rejected.
            let (outcome, points) = walk_from(&problem, start, None, SUPPORT);
            assert_eq!(outcome, WalkOutcome::Accepted { inliers: SUPPORT });
            assert_eq!(points, N as u64);
            // One more inlier is out of reach: rejected at the first chunk
            // end at or after the point where a per-point check rejects.
            let mut seen = 0;
            let per_point = (1..=N)
                .find(|&k| {
                    seen += problem.flags[(start + k - 1) % N] as usize;
                    seen + (N - k) < SUPPORT + 1
                })
                .unwrap_or(N);
            let (outcome, points) = walk_from(&problem, start, None, SUPPORT + 1);
            assert_eq!(outcome, WalkOutcome::RejectedBound, "start {start}");
            let points = points as usize;
            assert!(
                per_point <= points && points < per_point + CHUNK,
                "start {start}: per point {per_point}, chunked {points}"
            );
        }
        // From the first outlier: no inlier in 40..56 (48 still possible),
        // 8 in 56..64 and 0..8 (40 possible), where a per-point check
        // rejects at the 24th point.
        assert_eq!(
            walk_from(&problem, SUPPORT, None, SUPPORT + 1),
            (WalkOutcome::RejectedBound, 32)
        );
    }
}
