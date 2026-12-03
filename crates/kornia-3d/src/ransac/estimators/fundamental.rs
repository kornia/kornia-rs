//! Fundamental-matrix estimator.
//!
//! Seven-point minimal hypotheses and eight-point inlier refinement share
//! the same SIMD Sampson scoring. The eight-point estimator is also available
//! for callers that need the previous sampling behavior.

use kornia_algebra::{Mat3F64, Vec2F64};

use crate::pose::fundamental_7point_oriented_into;
use crate::pose::fundamental_8point;
use crate::ransac::residuals::{coeffs, sampson, Points};
use crate::ransac::{Estimator, Match2d2d, ThresholdInlierResult};

/// Seven-point fundamental matrix estimator from 2D-2D pixel correspondences.
///
/// Minimal fitting returns up to three real solutions; inlier sets of eight
/// or more matches are refined with the normalized eight-point solver.
///
/// **Oriented epipolar constraint.** As in DEGENSAC, a minimal solution is
/// discarded when it orients its own seven correspondences inconsistently
/// (Chum, Werner and Matas, ICPR 2004): no camera pair seeing those points in
/// front of both cameras can produce it, so it is never scored.
///
/// **Coordinate convention.** Samples are in raw pixel coordinates; Hartley
/// normalization is applied internally, mirroring the existing solver.
///
/// **Residual.** Sampson distance — the standard first-order epipolar
/// approximation. Squared pixel units, so the matching RANSAC threshold
/// is also squared (e.g. `1.0` ≈ 1 px).
#[derive(Debug, Clone, Copy, Default)]
pub struct FundamentalEstimator;

impl Estimator for FundamentalEstimator {
    type Model = Mat3F64;
    type Sample = Match2d2d;
    const SAMPLE_SIZE: usize = 7;

    fn fit(&self, samples: &[Self::Sample], out: &mut Vec<Self::Model>) {
        if samples.len() == Self::SAMPLE_SIZE {
            let x1 = std::array::from_fn::<_, 7, _>(|i| samples[i].x1);
            let x2 = std::array::from_fn::<_, 7, _>(|i| samples[i].x2);
            let mut models = [Mat3F64::ZERO; 3];
            if let Ok(count) = fundamental_7point_oriented_into(&x1, &x2, &mut models) {
                out.extend_from_slice(&models[..count]);
            }
        } else {
            Fundamental8PointEstimator.fit(samples, out);
        }
    }

    fn refit(&self, inliers: &[Self::Sample], out: &mut Vec<Self::Model>) {
        self.fit(inliers, out);
    }

    #[inline]
    fn residual(&self, model: &Self::Model, sample: &Self::Sample) -> f64 {
        sampson::sampson(&coeffs(model), sample.x1, sample.x2)
    }

    fn residual_batch(&self, model: &Self::Model, samples: &[Self::Sample], out: &mut [f64]) {
        Fundamental8PointEstimator.residual_batch(model, samples, out);
    }

    /// Scores in two passes. A division-free pass bounds the support from
    /// above and rejects, every 32 matches, a root whose bound can no longer
    /// exceed the incumbent; most seven-point roots end there without
    /// residual or mask writes. A surviving root is scored exactly in fixed
    /// SIMD-friendly chunks, with the same pruning on its exact count.
    fn threshold_inliers(
        &self,
        model: &Self::Model,
        samples: &[Self::Sample],
        threshold: f64,
        best_inlier_count: usize,
        residuals: &mut [f64],
        inliers_out: &mut Vec<bool>,
    ) -> Option<ThresholdInlierResult> {
        let n = samples.len().min(residuals.len());
        if n != samples.len() {
            return None;
        }

        let f = coeffs(model);
        // Most roots lose. A division-free pass bounds their support from
        // above and rejects them without residual or mask writes; only a
        // candidate that might still beat the incumbent pays for the exact
        // pass below, so the outcome matches exact scoring alone.
        if sampson::support_upper_bound(&f, Points::Aos(samples), threshold, best_inlier_count)
            .is_none()
        {
            return Some(ThresholdInlierResult::Pruned);
        }
        let Some(count) =
            sampson::count_below(&f, samples, residuals, threshold, best_inlier_count)
        else {
            return Some(ThresholdInlierResult::Pruned);
        };

        // Only a candidate that can become the winner needs its full mask.
        inliers_out.resize(n, false);
        for (mask, &residual) in inliers_out.iter_mut().zip(residuals.iter()) {
            *mask = residual < threshold;
        }
        Some(ThresholdInlierResult::Complete(count))
    }
}

/// Eight-point fundamental matrix estimator retaining the original RANSAC path.
///
/// Uses normalized eight-point fitting for both minimal samples and inlier
/// refinement, with the same squared-pixel Sampson residuals as
/// [`FundamentalEstimator`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Fundamental8PointEstimator;

impl Estimator for Fundamental8PointEstimator {
    type Model = Mat3F64;
    type Sample = Match2d2d;
    const SAMPLE_SIZE: usize = 8;

    fn fit(&self, samples: &[Self::Sample], out: &mut Vec<Self::Model>) {
        // Translate AoS samples into the parallel-slice form fundamental_8point
        // expects. SAMPLE_SIZE=8 means we never spill past the stack array;
        // larger inputs (LO-RANSAC refits) fall back to a Vec but only when
        // the driver explicitly passes >8 — they're rare and amortized.
        const STACK_N: usize = 32;
        let n = samples.len();
        if n < Self::SAMPLE_SIZE {
            return;
        }
        if n <= STACK_N {
            let mut x1 = [Vec2F64::ZERO; STACK_N];
            let mut x2 = [Vec2F64::ZERO; STACK_N];
            for (i, s) in samples.iter().enumerate() {
                x1[i] = s.x1;
                x2[i] = s.x2;
            }
            if let Ok(f) = fundamental_8point(&x1[..n], &x2[..n]) {
                out.push(f);
            }
        } else {
            let x1: Vec<Vec2F64> = samples.iter().map(|s| s.x1).collect();
            let x2: Vec<Vec2F64> = samples.iter().map(|s| s.x2).collect();
            if let Ok(f) = fundamental_8point(&x1, &x2) {
                out.push(f);
            }
        }
    }

    #[inline]
    fn residual(&self, model: &Self::Model, sample: &Self::Sample) -> f64 {
        sampson::sampson(&coeffs(model), sample.x1, sample.x2)
    }

    /// LO-friendly refit. `fundamental_8point` is a least-squares solver
    /// that takes any N ≥ 8, so we forward straight to `fit` — the existing
    /// implementation already routes through Householder for n ≤ 64 and
    /// MtM/LDLᵀ otherwise.
    fn refit(&self, inliers: &[Self::Sample], out: &mut Vec<Self::Model>) {
        self.fit(inliers, out);
    }

    /// Sampson residuals through the shared SIMD kernel (NEON on aarch64,
    /// AVX2+FMA on x86_64 when available, scalar otherwise). Only the first
    /// `min(samples.len(), out.len())` entries are written.
    fn residual_batch(&self, model: &Self::Model, samples: &[Self::Sample], out: &mut [f64]) {
        sampson::residuals(&coeffs(model), samples, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Vec3F64;

    /// SPRT scores one point at a time through `residual`; the batch scorer
    /// uses `residual_batch`. Both must agree bit for bit for every estimator
    /// sharing the Sampson kernel, including at the degenerate-denominator
    /// guard.
    #[test]
    fn pointwise_and_batch_residuals_agree() {
        let pair = synthetic_pair();
        let mut models = Vec::new();
        FundamentalEstimator.fit(&pair.matches, &mut models);
        let f = models[0];
        let mut matches = pair.matches.clone();
        for (i, m) in matches.iter_mut().enumerate() {
            m.x2.x += (i % 7) as f64 * 0.37;
        }
        let mut batch = vec![0.0; matches.len()];
        FundamentalEstimator.residual_batch(&f, &matches, &mut batch);
        for (m, b) in matches.iter().zip(&batch) {
            for p in [
                FundamentalEstimator.residual(&f, m),
                Fundamental8PointEstimator.residual(&f, m),
                crate::ransac::estimators::EssentialEstimator.residual(&f, m),
            ] {
                assert_eq!(p.to_bits(), b.to_bits(), "{p} vs {b}");
            }
        }

        // An F of small norm whose denominator for this match is within
        // rounding of the 1e-12 guard: the pointwise residual was 1.4e5 and
        // a batch of two copies gave 1.4e-7, an outlier and an inlier at t = 1.
        let f = Mat3F64::from_cols(
            Vec3F64::new(4.765462489025842e-10, 0.0, 0.0),
            Vec3F64::new(0.0, 4.009195049961068e-10, 0.0),
            Vec3F64::new(0.0, 0.0, 0.0),
        );
        let m = Match2d2d::new(
            Vec2F64::new(-786.5259562683295, 350.32242457423763),
            Vec2F64::new(1529.9160033274306, 1384.789673713251),
        );
        let p = FundamentalEstimator.residual(&f, &m);
        for n in 1..=5 {
            let mut batch = vec![0.0; n];
            FundamentalEstimator.residual_batch(&f, &vec![m; n], &mut batch);
            assert!(
                batch.iter().all(|b| b.to_bits() == p.to_bits()),
                "n = {n}: {batch:?} vs {p}"
            );
        }
    }

    /// Smoke test: feed 8 noise-free correspondences from a synthetic geometry,
    /// verify the trait produces an F whose Sampson residuals are ~0 on the
    /// fitting set. Mirrors the existing `fundamental_8point` test but routes
    /// through the trait surface so a future signature change breaks loudly.
    #[test]
    fn fits_and_scores_clean_correspondences() {
        let k_inv_t_e_k_inv = synthetic_pair();
        let mut models = Vec::new();
        let est = FundamentalEstimator;
        est.fit(&k_inv_t_e_k_inv.matches, &mut models);
        assert_eq!(models.len(), 1, "expected exactly one F from 8-pt");
        let f = models[0];
        for m in &k_inv_t_e_k_inv.matches {
            let d = est.residual(&f, m);
            assert!(d < 1e-8, "Sampson residual too large: {d}");
        }
    }

    /// `residual_batch` (whichever kernel the dispatcher picks) must match
    /// the scalar `residual` path element-wise on identical input.
    /// Catches lane-ordering bugs in the AoS→SoA loads (NEON `vld4q_f64`,
    /// AVX2 4×4 transpose) and bad branchless masking on the denom guard.
    #[test]
    fn batch_dispatcher_matches_scalar_residual() {
        let pair = synthetic_pair();
        let est = FundamentalEstimator;
        let mut models = Vec::new();
        est.fit(&pair.matches, &mut models);
        let f = models[0];

        // Build a longer sample slice (odd N → exercises the scalar tail).
        let mut samples = pair.matches.clone();
        samples.extend(pair.matches.iter().take(3).copied());
        assert_eq!(samples.len() % 2, 1, "odd N to hit the scalar tail");

        let mut batched = vec![0.0f64; samples.len()];
        est.residual_batch(&f, &samples, &mut batched);

        for (i, s) in samples.iter().enumerate() {
            let scalar = est.residual(&f, s);
            // 1e-12 absolute is the NEON↔scalar floor for FMA reordering.
            assert!(
                (batched[i] - scalar).abs() < 1e-12 * scalar.max(1.0).abs(),
                "lane {i}: batched={} scalar={} (Δ={})",
                batched[i],
                scalar,
                batched[i] - scalar
            );
        }
    }

    /// The fused path retains the strict threshold predicate used by
    /// `ThresholdConsensus`, including degenerate and non-finite residuals.
    #[test]
    fn fused_threshold_scoring_keeps_strict_and_nonfinite_semantics() {
        let est = FundamentalEstimator;
        let samples = vec![Match2d2d::new(Vec2F64::new(1.0, 2.0), Vec2F64::new(3.0, 4.0)); 129];
        let mut residuals = vec![0.0; samples.len()];
        let mut mask = Vec::new();

        // The zero matrix gives a degenerate denominator and residual 0.
        // Equality at zero is excluded because the predicate is strict.
        let result =
            est.threshold_inliers(&Mat3F64::ZERO, &samples, 0.0, 0, &mut residuals, &mut mask);
        assert_eq!(result, Some(ThresholdInlierResult::Pruned));
        assert!(mask.iter().take(128).all(|&is_inlier| !is_inlier));

        let result =
            est.threshold_inliers(&Mat3F64::ZERO, &samples, 1.0, 0, &mut residuals, &mut mask);
        assert_eq!(result, Some(ThresholdInlierResult::Complete(samples.len())));
        assert!(mask.iter().all(|&is_inlier| is_inlier));

        let nan_model = Mat3F64::from_cols(
            Vec3F64::new(f64::NAN, 0.0, 0.0),
            Vec3F64::ZERO,
            Vec3F64::ZERO,
        );
        mask.fill(true);
        let result = est.threshold_inliers(
            &nan_model,
            &samples,
            f64::INFINITY,
            0,
            &mut residuals,
            &mut mask,
        );
        assert_eq!(result, Some(ThresholdInlierResult::Pruned));
        assert!(mask.iter().all(|&is_inlier| is_inlier));
    }

    /// The fused counter must agree exactly with the residual dispatcher over
    /// SIMD boundaries, tails, and strict threshold edge cases.
    #[test]
    fn fused_threshold_scoring_matches_batch_masks_and_counts() {
        let pair = synthetic_pair();
        let est = FundamentalEstimator;
        let mut models = Vec::new();
        est.fit(&pair.matches, &mut models);
        let f = models[0];

        for &n in &[1usize, 2, 3, 4, 5, 127, 128, 129] {
            let samples: Vec<_> = pair.matches.iter().copied().cycle().take(n).collect();
            let mut expected_residuals = vec![0.0; n];
            est.residual_batch(&f, &samples, &mut expected_residuals);
            let max_residual = expected_residuals
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);

            for threshold in [max_residual, f64::INFINITY] {
                let expected_mask: Vec<_> = expected_residuals
                    .iter()
                    .map(|&residual| residual < threshold)
                    .collect();
                let expected_count = expected_mask.iter().filter(|&&inlier| inlier).count();

                let mut residuals = vec![f64::NAN; n];
                let mut mask = vec![false; n];
                let expected_result = if expected_count == 0 {
                    ThresholdInlierResult::Pruned
                } else {
                    ThresholdInlierResult::Complete(expected_count)
                };
                assert_eq!(
                    est.threshold_inliers(&f, &samples, threshold, 0, &mut residuals, &mut mask),
                    Some(expected_result),
                    "threshold={threshold:?}, n={n}"
                );
                if expected_count > 0 {
                    assert_eq!(residuals, expected_residuals, "residuals at n={n}");
                    assert_eq!(mask, expected_mask, "mask at n={n}");
                }
            }

            let mut residuals = vec![f64::NAN; n];
            let mut mask = vec![true; n];
            assert_eq!(
                est.threshold_inliers(&f, &samples, f64::NAN, 0, &mut residuals, &mut mask),
                Some(ThresholdInlierResult::Pruned),
                "NaN threshold must reject every lane at n={n}"
            );
        }
    }

    /// The division-free support bound must never undercount the exact
    /// strict count, including at thresholds equal to a residual, across
    /// SIMD tails and with degenerate or non-finite correspondences, and it
    /// may only prune a candidate whose exact count cannot win.
    #[test]
    fn support_upper_bound_never_undercounts_exact_count() {
        let mut state = 0x0b0e_5eed_u64;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
        };
        for trial in 0..60 {
            let n = 1 + trial * 7 % 97;
            let model = Mat3F64::from_cols(
                Vec3F64::new(uniform() - 0.5, uniform() - 0.5, uniform() - 0.5),
                Vec3F64::new(uniform() - 0.5, uniform() - 0.5, uniform() - 0.5),
                Vec3F64::new(uniform() - 0.5, uniform() - 0.5, uniform() - 0.5),
            ) * 1e-3;
            let mut samples: Vec<_> = (0..n)
                .map(|_| {
                    Match2d2d::new(
                        Vec2F64::new(640.0 * uniform(), 480.0 * uniform()),
                        Vec2F64::new(640.0 * uniform(), 480.0 * uniform()),
                    )
                })
                .collect();
            if trial % 5 == 0 {
                samples[n / 2].x1.x = f64::NAN;
            }
            let models = if trial % 7 == 0 {
                vec![model, Mat3F64::ZERO]
            } else {
                vec![model]
            };
            for f in models {
                let mut residuals = vec![0.0; n];
                FundamentalEstimator.residual_batch(&f, &samples, &mut residuals);
                let mut thresholds: Vec<f64> = residuals
                    .iter()
                    .copied()
                    .filter(|r| r.is_finite())
                    .collect();
                thresholds.extend([0.0, 1e-6, 1.0, 1e6]);
                for threshold in thresholds {
                    let exact = residuals.iter().filter(|&&r| r < threshold).count();
                    let bound = |prune_at| {
                        sampson::support_upper_bound(
                            &coeffs(&f),
                            Points::Aos(&samples),
                            threshold,
                            prune_at,
                        )
                    };
                    assert!(bound(0).unwrap_or(0) >= exact, "n={n} t={threshold}");
                    for prune_at in [exact.saturating_sub(1), exact, exact + 1] {
                        if bound(prune_at).is_none() {
                            assert!(exact <= prune_at, "pruned a winner: n={n} t={threshold}");
                        }
                    }
                }
            }
        }
    }

    /// Below-minimal input must yield zero candidate models without panicking.
    #[test]
    fn under_min_samples_yields_no_model() {
        let est = FundamentalEstimator;
        let mut models = Vec::new();
        est.fit(&[], &mut models);
        assert!(models.is_empty());
        let one = Match2d2d::new(Vec2F64::new(0.0, 0.0), Vec2F64::new(0.0, 0.0));
        est.fit(&[one; 6], &mut models);
        assert!(models.is_empty());
    }

    #[test]
    fn seven_point_candidates_and_eight_point_refit() {
        let pair = synthetic_pair();
        let est = FundamentalEstimator;
        let mut models = Vec::new();
        est.fit(&pair.matches[..7], &mut models);
        assert!((1..=3).contains(&models.len()));
        for f in &models {
            assert!(pair.matches[..7].iter().all(|m| est.residual(f, m) < 1e-8));
        }
        assert!(models
            .iter()
            .any(|f| est.residual(f, &pair.matches[7]) < 1e-8));

        models.clear();
        est.refit(&pair.matches, &mut models);
        let mut baseline = Vec::new();
        Fundamental8PointEstimator.refit(&pair.matches, &mut baseline);
        assert_eq!(
            models, baseline,
            "non-minimal refit must retain the eight-point path"
        );
        models.clear();
        est.refit(&pair.matches[..7], &mut models);
        assert!(!models.is_empty(), "seven-inlier refit must remain valid");
    }

    #[test]
    fn seven_point_ransac_scores_every_root() {
        use crate::ransac::{run, run_parallel, RansacConfig, Sampler, ThresholdConsensus};
        struct FixedSample;
        impl Sampler for FixedSample {
            fn sample(&mut self, _n: usize, out: &mut [usize]) {
                assert_eq!(out.len(), 7);
                for (i, index) in out.iter_mut().enumerate() {
                    *index = i;
                }
            }
        }
        /// Seven-point estimator that returns the root fitting `holdout`
        /// last, so the driver must score every root to find the winner
        /// whatever order the solver produces.
        struct TrueRootLast {
            holdout: Match2d2d,
        }
        impl Estimator for TrueRootLast {
            type Model = Mat3F64;
            type Sample = Match2d2d;
            const SAMPLE_SIZE: usize = FundamentalEstimator::SAMPLE_SIZE;

            fn fit(&self, samples: &[Self::Sample], out: &mut Vec<Self::Model>) {
                FundamentalEstimator.fit(samples, out);
                out.sort_by_key(|f| FundamentalEstimator.residual(f, &self.holdout) < 1e-8);
            }

            fn residual(&self, model: &Self::Model, sample: &Self::Sample) -> f64 {
                FundamentalEstimator.residual(model, sample)
            }

            fn residual_batch(
                &self,
                model: &Self::Model,
                samples: &[Self::Sample],
                out: &mut [f64],
            ) {
                FundamentalEstimator.residual_batch(model, samples, out);
            }

            fn refit(&self, inliers: &[Self::Sample], out: &mut Vec<Self::Model>) {
                FundamentalEstimator.refit(inliers, out);
            }

            fn threshold_inliers(
                &self,
                model: &Self::Model,
                samples: &[Self::Sample],
                threshold: f64,
                best_inlier_count: usize,
                residuals: &mut [f64],
                inliers_out: &mut Vec<bool>,
            ) -> Option<ThresholdInlierResult> {
                FundamentalEstimator.threshold_inliers(
                    model,
                    samples,
                    threshold,
                    best_inlier_count,
                    residuals,
                    inliers_out,
                )
            }
        }
        let pair = synthetic_pair();
        let estimator = TrueRootLast {
            holdout: pair.matches[7],
        };
        let mut hypotheses = Vec::new();
        estimator.fit(&pair.matches[..7], &mut hypotheses);
        assert!(hypotheses.len() > 1);
        assert!(
            estimator.residual(&hypotheses[0], &pair.matches[7]) > 1e-8,
            "fixture must require scoring a later root to fit the holdout"
        );
        let cfg = RansacConfig {
            max_iters: 1,
            lo_every: 1,
            ..Default::default()
        };
        let consensus = ThresholdConsensus { threshold: 1e-8 };
        for result in [
            run(
                &estimator,
                &consensus,
                &mut FixedSample,
                &pair.matches,
                &cfg,
            ),
            run_parallel(
                &estimator,
                &consensus,
                &mut FixedSample,
                &pair.matches,
                &cfg,
            ),
        ] {
            assert!(result.model.is_some());
            assert_eq!(result.inlier_count(), pair.matches.len());
            assert_eq!(
                result.num_iters, 1,
                "iterations count samples, rather than roots"
            );
        }
    }

    struct Pair {
        matches: Vec<Match2d2d>,
    }

    fn synthetic_pair() -> Pair {
        let k_fx = 500.0;
        let k_fy = 500.0;
        let k_cx = 320.0;
        let k_cy = 240.0;
        let angle = 0.1_f64;
        let r = [
            [angle.cos(), 0.0, -angle.sin()],
            [0.0, 1.0, 0.0],
            [angle.sin(), 0.0, angle.cos()],
        ];
        let t = [1.0_f64, 0.0, 0.2];

        let pts = [
            Vec3F64::new(-0.5, -0.3, 4.0),
            Vec3F64::new(0.4, -0.2, 3.5),
            Vec3F64::new(-0.3, 0.5, 5.0),
            Vec3F64::new(0.6, 0.4, 4.5),
            Vec3F64::new(-0.1, -0.6, 3.0),
            Vec3F64::new(0.2, 0.3, 6.0),
            Vec3F64::new(-0.4, 0.1, 3.8),
            Vec3F64::new(0.5, -0.5, 4.2),
        ];

        let mut matches = Vec::with_capacity(pts.len());
        for p in &pts {
            let u1 = k_fx * p.x / p.z + k_cx;
            let v1 = k_fy * p.y / p.z + k_cy;
            let pc2 = [
                r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z + t[0],
                r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z + t[1],
                r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z + t[2],
            ];
            let u2 = k_fx * pc2[0] / pc2[2] + k_cx;
            let v2 = k_fy * pc2[1] / pc2[2] + k_cy;
            matches.push(Match2d2d::new(Vec2F64::new(u1, v1), Vec2F64::new(u2, v2)));
        }
        Pair { matches }
    }
}
