//! Generic RANSAC infrastructure shared by all robust geometry estimators.
//!
//! For built-in geometry problems use the canonical presets directly:
//! - Fundamental, essential and homography: [`crate::pose::ransac_fundamental`],
//!   [`crate::pose::ransac_fundamental_8point`], [`crate::pose::ransac_essential_5pt`],
//!   [`crate::pose::ransac_essential_5pt_normalized`], [`crate::pose::ransac_homography`],
//!   and [`crate::pose::TwoViewEstimator`].
//! - Perspective-n-Point: [`crate::pnp::solve_pnp_ransac`] and
//!   [`crate::pnp::solve_pnp_ransac_normalized`].
//!
//! For custom geometric models (such as multi-camera rig PnP in
//! [`crate::pnp::rig`] or generalized P3P), compose three orthogonal traits:
//!
//! - [`Estimator`] knows how to fit a model from a minimal sample and compute
//!   the per-sample residual under that model.
//! - [`Consensus`] turns a vector of residuals into a scalar score plus an
//!   inlier mask ([`ThresholdConsensus`] for hard-threshold RANSAC).
//! - [`Sampler`] draws minimal subsets ([`UniformSampler`] is the default).
//!
//! [`run`](crate::ransac::run) / [`run_with_rng`](crate::ransac::run_with_rng)
//! consume one of each and emit a [`RansacResult`](crate::ransac::RansacResult).
//!
//! # One loop
//! Every robust estimator in this crate runs on the same crate-private staged
//! serial loop: [`run`](crate::ransac::run) here, the two-view entry points in
//! [`crate::pose`], and [`crate::pnp::solve_pnp_ransac`].

mod config;
mod driver;
pub(crate) mod engine;
pub mod kernels;
pub(crate) mod residuals;
mod result;
pub mod samples;
pub mod sprt;
#[cfg(test)]
pub(crate) mod test_rng;

pub use config::{is_valid_confidence, RansacConfig};
pub use driver::{run, run_with_rng};
pub use engine::TerminationReason;
pub use kernels::{
    CauchyKernel, HuberKernel, IdentityKernel, RobustKernel, RobustKernelKind, TukeyKernel,
};
pub use result::RansacResult;
pub use samples::{Match2d2d, Match2d3d};
pub use sprt::{SPRTConfig, SPRTState};

/// Draft-only access to the statistics of the SPRT verifiers that the
/// `KORNIA_RANSAC_DRAFT` knob selects.
#[doc(hidden)]
pub mod draft {
    pub use super::engine::draft::take_last_sprt_stats;
    pub use super::engine::{SprtStats, SprtTest};
}

use rand::{Rng, RngExt};

/// A minimal-sample model fitter and residual evaluator for custom RANSAC compositions.
pub trait Estimator {
    /// The fitted geometric model.
    type Model;

    /// One observation consumed by the estimator.
    type Sample;

    /// Number of samples a minimal solver needs (e.g. 3 for P3P, 4 for H, 5 for E, 7 for F).
    const SAMPLE_SIZE: usize;

    /// Fit candidate models from `SAMPLE_SIZE` samples.
    ///
    /// Pushes 0 or more candidate models into `out`. The driver clears `out`
    /// before each call and scores every candidate it returns. A degenerate
    /// sample should leave `out` empty.
    fn fit(&self, samples: &[Self::Sample], out: &mut Vec<Self::Model>);

    /// Per-sample residual under `model`. Lower is better. The numeric scale
    /// is estimator-defined.
    fn residual(&self, model: &Self::Model, sample: &Self::Sample) -> f64;

    /// Non-minimal refit on a (typically larger) inlier subset.
    ///
    /// Used by the LO-RANSAC step and final refit: after a hypothesis lands,
    /// the driver collects its inlier set and calls `refit` to produce a
    /// refined model from the full inlier population. The default
    /// implementation does nothing unless overridden.
    fn refit(&self, inliers: &[Self::Sample], out: &mut Vec<Self::Model>) {
        let _ = (inliers, out);
    }

    /// Locally refine `model` on its own inliers.
    ///
    /// [`run`] and [`run_with_rng`] call this once at the end, after
    /// [`Self::refit`], with the incumbent model and its inlier samples (there
    /// may be no more than `SAMPLE_SIZE`). The driver scores a returned model
    /// on all samples and installs it — with its own inlier mask and score —
    /// only if it does not lose inlier support (`support >= pre_polish_support`),
    /// matching the PnP preset contract. Return `None` when no polish applies
    /// or refinement fails.
    fn polish(&self, model: &Self::Model, inliers: &[Self::Sample]) -> Option<Self::Model> {
        let _ = (model, inliers);
        None
    }

    /// Compute residuals for an entire sample slice in one call.
    ///
    /// Default impl loops [`Self::residual`]. Estimators with per-hypothesis
    /// precomputation can override to hoist that work out of the inner loop.
    /// Only the first `min(out.len(), samples.len())` residuals are written.
    fn residual_batch(&self, model: &Self::Model, samples: &[Self::Sample], out: &mut [f64]) {
        for (o, s) in out.iter_mut().zip(samples) {
            *o = self.residual(model, s);
        }
    }
}

/// Reduces a vector of residuals to a scalar score plus an inlier mask.
///
/// Higher `score` = better hypothesis. The driver picks the maximum.
pub trait Consensus {
    /// Compute consensus for a single hypothesis.
    ///
    /// `inliers_out` is a caller-owned scratch buffer the driver re-uses
    /// across hypotheses; impls must clear and refill it without keeping
    /// references after the call.
    fn consensus(&self, residuals: &[f64], inliers_out: &mut Vec<bool>) -> ConsensusOutcome;

    /// Return the hard threshold when this consensus is plain RANSAC.
    ///
    /// [`ThresholdConsensus`] exposes its threshold so SPRT verification uses
    /// the exact same cutoff as consensus scoring.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::ransac::{Consensus, ThresholdConsensus};
    /// assert_eq!(ThresholdConsensus { threshold: 1.0 }.threshold(), Some(1.0));
    /// ```
    fn threshold(&self) -> Option<f64> {
        None
    }
}

/// Outcome of one consensus evaluation.
#[derive(Debug, Clone, Copy)]
pub struct ConsensusOutcome {
    /// Hypothesis quality. Higher is better.
    pub score: f64,
    /// Number of samples flagged as inliers.
    pub inlier_count: usize,
}

/// Strategy for drawing minimal samples from `[0, n)`.
///
/// Note: the driver's adaptive stopping bound assumes uniform sampling without
/// replacement over `[0, n)`. Custom samplers that bias draws toward a subset
/// or quality-ordered prefix should disable adaptive stopping (for example, by
/// setting `RansacConfig::confidence` to `1.0`) if early stopping under the
/// uniform bound would be optimistic.
pub trait Sampler {
    /// Fill `out` with `out.len()` distinct indices in `[0, n)`.
    ///
    /// The driver allocates `out` once and reuses it every iteration, so
    /// impls should write in place without growing the slice.
    fn sample(&mut self, n: usize, out: &mut [usize]);
}

/// Hard-threshold consensus — classic RANSAC.
///
/// Inlier iff the residual is finite and `residual <= threshold` (inclusive,
/// like every RANSAC preset in this crate, and the same test SPRT applies);
/// score = inlier count. The threshold is in the same units the
/// [`Estimator::residual`] returns.
#[derive(Debug, Clone, Copy)]
pub struct ThresholdConsensus {
    /// Inlier acceptance threshold (residual units defined by the estimator).
    pub threshold: f64,
}

impl Consensus for ThresholdConsensus {
    fn consensus(&self, residuals: &[f64], inliers_out: &mut Vec<bool>) -> ConsensusOutcome {
        inliers_out.clear();
        inliers_out.reserve(residuals.len());
        let mut count = 0usize;
        for &r in residuals {
            let is_in = r.is_finite() && r <= self.threshold;
            inliers_out.push(is_in);
            count += is_in as usize;
        }
        ConsensusOutcome {
            score: count as f64,
            inlier_count: count,
        }
    }

    #[inline]
    fn threshold(&self) -> Option<f64> {
        Some(self.threshold)
    }
}

/// Uniform-without-replacement sampler.
///
/// Draws the same indices as `rand::seq::index::sample`, matching the pattern
/// used elsewhere in this crate (see `pose::twoview`), without allocating per
/// sample. Carries its own RNG so the driver stays deterministic when seeded.
pub struct UniformSampler<R: Rng> {
    rng: R,
}

impl<R: Rng> UniformSampler<R> {
    /// Wrap an RNG.
    pub fn new(rng: R) -> Self {
        Self { rng }
    }
}

impl<R: Rng> Sampler for UniformSampler<R> {
    fn sample(&mut self, n: usize, out: &mut [usize]) {
        let k = out.len();
        debug_assert!(k <= n, "sample size {k} exceeds population {n}");
        sample_distinct_indices(&mut self.rng, n, out);
    }
}

/// Fill `out` with `out.len()` distinct uniform indices from `0..n`.
///
/// Minimal RANSAC samples are small, where `rand::seq::index::sample` uses
/// Floyd's combination algorithm. This is that algorithm on the caller's
/// buffer: it draws the same random values in the same order and returns
/// the same indices, without allocating an index vector per draw. Other
/// sizes delegate to `rand`.
#[inline]
pub(crate) fn sample_distinct_indices<R: Rng + ?Sized>(rng: &mut R, n: usize, out: &mut [usize]) {
    let k = out.len();
    if k >= FLOYD_MAX_AMOUNT || n > u32::MAX as usize || k > n {
        let drawn = rand::seq::index::sample(rng, n, k);
        for (slot, idx) in out.iter_mut().zip(drawn.iter()) {
            *slot = idx;
        }
        return;
    }
    let (length, amount) = (n as u32, k as u32);
    for (filled, j) in (length - amount..length).enumerate() {
        let t = rng.random_range(..=j) as usize;
        if let Some(pos) = out[..filled].iter().position(|&x| x == t) {
            out[pos] = j as usize;
        }
        out[filled] = t;
    }
}

/// `rand::seq::index::sample` always uses Floyd's algorithm below this size.
const FLOYD_MAX_AMOUNT: usize = 12;

#[cfg(test)]
mod tests {
    use super::*;

    /// The allocation-free sampler must reproduce `rand::seq::index::sample`
    /// exactly, including the RNG state it leaves behind, so seeded RANSAC
    /// results do not change.
    #[test]
    fn distinct_index_sampler_matches_rand() {
        use rand::{rngs::StdRng, SeedableRng};
        for (n, k) in [
            (7, 7),
            (8, 7),
            (10, 8),
            (300, 7),
            (5000, 8),
            (40, 11),
            (40, 12),
            (9, 0),
        ] {
            let seed = n as u64 * 31 + k as u64;
            let mut ours_rng = StdRng::seed_from_u64(seed);
            let mut rand_rng = StdRng::seed_from_u64(seed);
            for _ in 0..200 {
                let mut ours = vec![usize::MAX; k];
                sample_distinct_indices(&mut ours_rng, n, &mut ours);
                let expected = rand::seq::index::sample(&mut rand_rng, n, k).into_vec();
                assert_eq!(ours, expected, "n={n} k={k}");
            }
            assert_eq!(ours_rng.random::<u64>(), rand_rng.random::<u64>());
        }
    }

    #[test]
    fn residual_batch_short_out_stays_in_bounds() {
        struct AbsEstimator;
        impl Estimator for AbsEstimator {
            type Model = f64;
            type Sample = f64;
            const SAMPLE_SIZE: usize = 1;

            fn fit(&self, samples: &[f64], out: &mut Vec<f64>) {
                out.push(samples[0]);
            }

            fn residual(&self, model: &f64, sample: &f64) -> f64 {
                (sample - model).abs()
            }
        }

        let samples = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = [f64::NAN; 3];
        AbsEstimator.residual_batch(&1.0, &samples, &mut out);
        assert_eq!(out, [0.0, 1.0, 2.0]);

        let mut empty: [f64; 0] = [];
        AbsEstimator.residual_batch(&1.0, &samples, &mut empty);
    }

    #[test]
    fn threshold_consensus_counts_the_threshold_as_inlier() {
        let mut mask = Vec::new();
        let out = ThresholdConsensus { threshold: 1.0 }
            .consensus(&[0.5, 1.0, 1.0 + 2.0 * f64::EPSILON], &mut mask);
        assert_eq!(mask, [true, true, false]);
        assert_eq!(out.inlier_count, 2);
        assert_eq!(out.score, 2.0);
    }

    #[test]
    fn threshold_consensus_never_counts_a_non_finite_residual() {
        let residuals = [f64::NEG_INFINITY, f64::INFINITY, f64::NAN, 0.0];
        for threshold in [1.0, f64::INFINITY] {
            let mut mask = Vec::new();
            let out = ThresholdConsensus { threshold }.consensus(&residuals, &mut mask);
            assert_eq!(mask, [false, false, false, true], "threshold {threshold}");
            assert_eq!(out.inlier_count, 1);
        }
    }
}
