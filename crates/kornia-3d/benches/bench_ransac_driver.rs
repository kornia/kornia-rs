//! Generic RANSAC driver benchmarks: `ransac::run_with_rng` on a bench-local
//! 2D line estimator, by default (the `plain` case: LO-RANSAC on new best
//! minimal models, no periodic LO), with periodic LO every accepted
//! hypothesis, and with SPRT verification, so changes to the shared engine's generic path stay
//! measured now that no built-in estimator uses it.
use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::ransac::{
    run_with_rng, Estimator, RansacConfig, SPRTConfig, ThresholdConsensus, UniformSampler,
};
use rand::{rngs::StdRng, RngExt, SeedableRng};

/// `y = m·x + b` from two samples; least-squares refit on the inliers.
struct LineEstimator;

impl Estimator for LineEstimator {
    type Model = [f64; 2];
    type Sample = [f64; 2];
    const SAMPLE_SIZE: usize = 2;

    fn fit(&self, samples: &[[f64; 2]], out: &mut Vec<[f64; 2]>) {
        let dx = samples[1][0] - samples[0][0];
        if dx.abs() < 1e-12 {
            return;
        }
        let m = (samples[1][1] - samples[0][1]) / dx;
        out.push([m, samples[0][1] - m * samples[0][0]]);
    }

    fn residual(&self, model: &[f64; 2], sample: &[f64; 2]) -> f64 {
        let dy = sample[1] - (model[0] * sample[0] + model[1]);
        dy * dy
    }

    fn refit(&self, inliers: &[[f64; 2]], out: &mut Vec<[f64; 2]>) {
        let n = inliers.len() as f64;
        let mx = inliers.iter().map(|p| p[0]).sum::<f64>() / n;
        let my = inliers.iter().map(|p| p[1]).sum::<f64>() / n;
        let num: f64 = inliers.iter().map(|p| (p[0] - mx) * (p[1] - my)).sum();
        let den: f64 = inliers.iter().map(|p| (p[0] - mx) * (p[0] - mx)).sum();
        if den.abs() > 1e-12 {
            let m = num / den;
            out.push([m, my - m * mx]);
        }
    }
}

/// 500 samples, 30 % on `y = 2x - 1.5` with ±0.2 noise, the rest uniform.
fn samples() -> Vec<[f64; 2]> {
    let mut rng = StdRng::seed_from_u64(7);
    (0..500)
        .map(|i| {
            let x = rng.random_range(-10.0..10.0);
            if i < 150 {
                [x, 2.0 * x - 1.5 + rng.random_range(-0.2..0.2)]
            } else {
                [x, rng.random_range(-30.0..30.0)]
            }
        })
        .collect()
}

fn bench_ransac_driver(c: &mut Criterion) {
    let data = samples();
    let consensus = ThresholdConsensus { threshold: 0.25 };
    let base = RansacConfig {
        max_iterations: 1000,
        inlier_threshold: 0.25,
        ..RansacConfig::default()
    };
    let configs = [
        ("plain", base.clone()),
        (
            "lo_every_1",
            RansacConfig {
                lo_every: 1,
                ..base.clone()
            },
        ),
        (
            "sprt",
            RansacConfig {
                sprt: Some(SPRTConfig::new(0.3, 0.01)),
                ..base.clone()
            },
        ),
    ];
    let mut group = c.benchmark_group("ransac_driver_line");
    for (name, cfg) in &configs {
        group.bench_function(*name, |bench| {
            bench.iter(|| {
                let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
                let mut rng = StdRng::seed_from_u64(1);
                std::hint::black_box(run_with_rng(
                    &LineEstimator,
                    &consensus,
                    &mut sampler,
                    std::hint::black_box(&data),
                    cfg,
                    &mut rng,
                ))
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_ransac_driver);
criterion_main!(benches);
