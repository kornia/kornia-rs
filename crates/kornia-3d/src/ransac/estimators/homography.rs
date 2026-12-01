//! Homography estimator (4-point minimal solver).
//!
//! Wraps [`crate::pose::homography::homography_4pt2d`], the 8×8 LU-based
//! minimal solver kept hot for inside-RANSAC use. Non-minimal refits (LO
//! step, final inlier-set polish) should call
//! `crate::pose::homography::homography_dlt` directly.

use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};

use crate::pose::{homography_4pt2d, homography_dlt};
use crate::ransac::residuals::{coeffs, transfer};
use crate::ransac::{Estimator, Match2d2d};

/// Estimator for a planar homography from 2D-2D pixel correspondences.
///
/// **Coordinate convention.** Pixel coordinates. The minimal solver does
/// not Hartley-normalize internally — the 4-point system is small enough
/// that LU on the raw 8×8 stays well-conditioned for typical image scales.
///
/// **Residual.** One-sided forward transfer error squared, i.e.
/// `‖x2 - π(H · [x1, 1])‖²` in pixel units. Symmetric transfer error is
/// available as a future variant; the asymmetric form is the OpenCV
/// `findHomography` default and matches what most downstream code expects.
#[derive(Debug, Clone, Copy, Default)]
pub struct HomographyEstimator;

impl Estimator for HomographyEstimator {
    type Model = Mat3F64;
    type Sample = Match2d2d;
    const SAMPLE_SIZE: usize = 4;

    fn fit(&self, samples: &[Self::Sample], out: &mut Vec<Self::Model>) {
        if samples.len() < Self::SAMPLE_SIZE {
            return;
        }
        let x1 = [
            [samples[0].x1.x, samples[0].x1.y],
            [samples[1].x1.x, samples[1].x1.y],
            [samples[2].x1.x, samples[2].x1.y],
            [samples[3].x1.x, samples[3].x1.y],
        ];
        let x2 = [
            [samples[0].x2.x, samples[0].x2.y],
            [samples[1].x2.x, samples[1].x2.y],
            [samples[2].x2.x, samples[2].x2.y],
            [samples[3].x2.x, samples[3].x2.y],
        ];
        let mut h = [[0.0f64; 3]; 3];
        if homography_4pt2d(&x1, &x2, &mut h).is_ok() {
            out.push(Mat3F64::from_cols(
                Vec3F64::new(h[0][0], h[1][0], h[2][0]),
                Vec3F64::new(h[0][1], h[1][1], h[2][1]),
                Vec3F64::new(h[0][2], h[1][2], h[2][2]),
            ));
        }
    }

    /// Forward transfer error through the shared scalar formula; `+∞` when
    /// `H·x1` is at or near the line at infinity (`|w| ≤ 1e-12`, or NaN).
    #[inline]
    fn residual(&self, model: &Self::Model, sample: &Self::Sample) -> f64 {
        transfer::transfer(&coeffs(model), sample.x1, sample.x2)
    }

    /// LO-friendly refit on a (typically larger) inlier set.
    ///
    /// The minimal `homography_4pt2d` solver doesn't accept N > 4 (its
    /// 8×8 LU is fixed-size by design), so for over-determined input we
    /// switch to `homography_dlt`'s SVD-of-AᵀA path. The minimal case
    /// still flows through `fit` for consistency with the rest of the
    /// trait surface.
    fn refit(&self, inliers: &[Self::Sample], out: &mut Vec<Self::Model>) {
        let n = inliers.len();
        if n < Self::SAMPLE_SIZE {
            return;
        }
        if n == Self::SAMPLE_SIZE {
            self.fit(inliers, out);
            return;
        }
        let x1: Vec<Vec2F64> = inliers.iter().map(|s| s.x1).collect();
        let x2: Vec<Vec2F64> = inliers.iter().map(|s| s.x2).collect();
        if let Ok(h) = homography_dlt(&x1, &x2) {
            out.push(h);
        }
    }

    /// Transfer errors through the shared SIMD kernel (NEON on aarch64,
    /// AVX2+FMA on x86_64 when available, scalar otherwise). Only the first
    /// `min(samples.len(), out.len())` entries are written.
    fn residual_batch(&self, model: &Self::Model, samples: &[Self::Sample], out: &mut [f64]) {
        transfer::residuals(&coeffs(model), samples, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Vec2F64;

    /// SPRT scores one point at a time through `residual`; the batch scorer
    /// uses `residual_batch`. Both must be the same function, including at
    /// and beyond the degenerate-`w` guard (`w = x` below).
    #[test]
    fn pointwise_and_batch_residuals_agree() {
        let h = Mat3F64::from_cols(
            Vec3F64::new(1.0, 0.0, 1.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 0.0),
        );
        let mut matches: Vec<Match2d2d> = (0..64)
            .map(|i| {
                let x = 1.0 + i as f64 * 7.3;
                Match2d2d::new(Vec2F64::new(x, 3.0 * x), Vec2F64::new(1.1, 2.9))
            })
            .collect();
        for (k, x) in [0.0, 1e-12, -1e-12, 1e-13, f64::NAN]
            .into_iter()
            .enumerate()
        {
            matches[5 * k].x1.x = x;
        }
        let est = HomographyEstimator;
        let mut batch = vec![0.0; matches.len()];
        est.residual_batch(&h, &matches, &mut batch);
        for (i, (m, b)) in matches.iter().zip(&batch).enumerate() {
            let p = est.residual(&h, m);
            let agree =
                p.to_bits() == b.to_bits() || (p - b).abs() <= 1e-9 * (1.0 + p.abs().max(b.abs()));
            assert!(agree, "match {i}: pointwise {p} vs batch {b}");
        }
        for k in 0..5 {
            assert_eq!(
                batch[5 * k],
                f64::INFINITY,
                "degenerate w at match {}",
                5 * k
            );
        }
    }

    /// Build 4 correspondences from a known H, fit through the trait, verify
    /// transfer error is ~0 on the fitting set.
    #[test]
    fn fits_and_scores_clean_correspondences() {
        let h_true = Mat3F64::from_cols(
            Vec3F64::new(1.2, 0.05, 0.0),
            Vec3F64::new(0.03, 0.95, 0.0),
            Vec3F64::new(7.0, -3.0, 1.0),
        );
        let pts = [
            Vec2F64::new(10.0, 20.0),
            Vec2F64::new(100.0, 30.0),
            Vec2F64::new(80.0, 200.0),
            Vec2F64::new(20.0, 180.0),
        ];
        let matches: Vec<Match2d2d> = pts
            .iter()
            .map(|p| {
                let mapped = h_true * Vec3F64::new(p.x, p.y, 1.0);
                let mp = Vec2F64::new(mapped.x / mapped.z, mapped.y / mapped.z);
                Match2d2d::new(*p, mp)
            })
            .collect();

        let est = HomographyEstimator;
        let mut models = Vec::new();
        est.fit(&matches, &mut models);
        assert_eq!(models.len(), 1);

        let h = models[0];
        for m in &matches {
            let r = est.residual(&h, m);
            assert!(r < 1e-10, "transfer error too large: {r}");
        }
    }

    /// SIMD `residual_batch` must match scalar `residual` element-wise.
    /// Catches lane-ordering / mask bugs on either NEON or AVX2 paths.
    #[test]
    fn batch_dispatcher_matches_scalar_residual() {
        let h_true = Mat3F64::from_cols(
            Vec3F64::new(1.2, 0.05, 0.0),
            Vec3F64::new(0.03, 0.95, 0.0),
            Vec3F64::new(7.0, -3.0, 1.0),
        );
        // Mix of regular + adversarial cases (point that maps near the
        // vanishing line → tiny `mz`, exercises the infinity branch).
        let pts = [
            Vec2F64::new(10.0, 20.0),
            Vec2F64::new(100.0, 30.0),
            Vec2F64::new(80.0, 200.0),
            Vec2F64::new(20.0, 180.0),
            Vec2F64::new(-50.0, 40.0),
            Vec2F64::new(300.0, -200.0),
            Vec2F64::new(0.0, 0.0),
        ];
        let matches: Vec<Match2d2d> = pts
            .iter()
            .map(|p| Match2d2d::new(*p, Vec2F64::new(0.0, 0.0)))
            .collect();
        assert_eq!(matches.len() % 2, 1, "odd N to exercise scalar tail");

        let est = HomographyEstimator;
        let mut batched = vec![0.0f64; matches.len()];
        est.residual_batch(&h_true, &matches, &mut batched);
        for (i, m) in matches.iter().enumerate() {
            let scalar = est.residual(&h_true, m);
            if scalar.is_finite() {
                assert!(
                    (batched[i] - scalar).abs() < 1e-12 * scalar.max(1.0).abs(),
                    "lane {i}: batched={} scalar={}",
                    batched[i],
                    scalar
                );
            } else {
                assert!(
                    !batched[i].is_finite(),
                    "lane {i}: scalar=∞ but batched={}",
                    batched[i]
                );
            }
        }
    }

    /// Below-minimal sample → no model.
    #[test]
    fn under_min_samples_yields_no_model() {
        let est = HomographyEstimator;
        let mut models = Vec::new();
        est.fit(&[], &mut models);
        assert!(models.is_empty());
    }
}
