//! Focused seven-point versus eight-point solver and RANSAC benchmarks.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::{
    pose::{
        fundamental_7point, fundamental_8point, ransac_essential_5pt, ransac_fundamental,
        ransac_fundamental_8point, ransac_homography, RansacParams,
    },
    ransac::{
        estimators::{Fundamental8PointEstimator, FundamentalEstimator, HomographyEstimator},
        run, run_with_rng, Estimator, Match2d2d, RansacConfig, SPRTConfig, ThresholdConsensus,
        UniformSampler,
    },
};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use rand::{rngs::StdRng, RngExt, SeedableRng};

mod common;

/// Noise-free two-view scene; matches past `n·inlier_ratio` are outliers.
fn scene(n: usize, inlier_ratio: f64) -> (Vec<Vec2F64>, Vec<Vec2F64>, Vec<Match2d2d>) {
    let common::TwoViewScene { x1, x2, .. } = common::two_view_scene(n, inlier_ratio, 0.0);
    let matches = x1
        .iter()
        .zip(&x2)
        .map(|(&a, &b)| Match2d2d::new(a, b))
        .collect();
    (x1, x2, matches)
}

fn run_estimator<E: Estimator<Model = kornia_algebra::Mat3F64, Sample = Match2d2d>>(
    estimator: &E,
    samples: &[Match2d2d],
    cfg: &RansacConfig,
    expected_inliers: Option<usize>,
) {
    let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
    let result = run(
        estimator,
        &ThresholdConsensus { threshold: 1.0 },
        &mut sampler,
        samples,
        cfg,
    );
    if let Some(n) = expected_inliers {
        assert_eq!(result.num_iters, cfg.max_iters);
        assert!(result.inliers[..n].iter().all(|&is_inlier| is_inlier));
    }
    std::hint::black_box(result);
}

// Exact probability for the uniform sampler's distinct indices. These oracle
// budgets compare equal sampling success, rather than equal failed-run cost.
fn confidence_budget(n: usize, inliers: usize, sample_size: usize) -> RansacConfig {
    let p = (0..sample_size)
        .map(|j| (inliers - j) as f64 / (n - j) as f64)
        .product::<f64>();
    RansacConfig {
        max_iters: ((1.0_f64 - 0.999_999).ln() / (-p).ln_1p()).ceil() as u32,
        // Keep adaptive stopping above the oracle cap. Each solver consumes
        // exactly its 99.9999% budget, checked after every invocation.
        confidence: 1.0,
        ..Default::default()
    }
}

fn bench_fundamental(c: &mut Criterion) {
    let (a, b, _) = scene(8, 1.0);
    assert!(!fundamental_7point(&a[..7], &b[..7]).unwrap().is_empty());
    assert!(fundamental_8point(&a, &b).is_ok());
    let mut group = c.benchmark_group("fundamental_minimal");
    group.bench_function("7point", |bench| {
        bench.iter(|| {
            std::hint::black_box(
                fundamental_7point(std::hint::black_box(&a[..7]), std::hint::black_box(&b[..7]))
                    .unwrap(),
            );
        })
    });
    group.bench_function("8point", |bench| {
        bench.iter(|| {
            std::hint::black_box(
                fundamental_8point(std::hint::black_box(&a), std::hint::black_box(&b)).unwrap(),
            );
        })
    });
    group.finish();

    // This group measures fixed-budget work; it does not compare reliability.
    let mut group = c.benchmark_group("fundamental_ransac_fixed_budget");
    let cfg = RansacConfig {
        max_iters: 1000,
        confidence: 0.999_999,
        ..Default::default()
    };
    for ratio in [0.2, 0.5, 0.8] {
        let (_, _, matches) = scene(500, ratio);
        group.bench_with_input(
            BenchmarkId::new("7point", ratio),
            &matches,
            |bench, samples| {
                bench.iter(|| {
                    run_estimator(
                        &FundamentalEstimator,
                        std::hint::black_box(samples),
                        &cfg,
                        None,
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("8point", ratio),
            &matches,
            |bench, samples| {
                bench.iter(|| {
                    run_estimator(
                        &Fundamental8PointEstimator,
                        std::hint::black_box(samples),
                        &cfg,
                        None,
                    )
                });
            },
        );
    }
    group.finish();

    // Public two-view path has independent scoring and count/score tie-breaking.
    let mut group = c.benchmark_group("fundamental_twoview_fixed_budget");
    for ratio in [0.2, 0.5, 0.8] {
        let (a, b, _) = scene(500, ratio);
        let params = RansacParams {
            max_iterations: 1000,
            threshold: 1.0,
            confidence: Some(0.999_999),
            ..Default::default()
        };
        // LO+ on every new best raw model, and DEGENSAC after sampling.
        let refit_params = RansacParams {
            refit: true,
            ..params
        };
        group.bench_function(BenchmarkId::new("7point", ratio), |bench| {
            bench.iter(|| {
                std::hint::black_box(
                    ransac_fundamental(std::hint::black_box(&a), std::hint::black_box(&b), &params)
                        .unwrap(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("8point", ratio), |bench| {
            bench.iter(|| {
                std::hint::black_box(
                    ransac_fundamental_8point(
                        std::hint::black_box(&a),
                        std::hint::black_box(&b),
                        &params,
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("7point_refit", ratio), |bench| {
            bench.iter(|| {
                std::hint::black_box(
                    ransac_fundamental(
                        std::hint::black_box(&a),
                        std::hint::black_box(&b),
                        &refit_params,
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("8point_refit", ratio), |bench| {
            bench.iter(|| {
                std::hint::black_box(
                    ransac_fundamental_8point(
                        std::hint::black_box(&a),
                        std::hint::black_box(&b),
                        &refit_params,
                    )
                    .unwrap(),
                )
            });
        });
    }
    group.finish();

    let mut group = c.benchmark_group("fundamental_ransac_equal_confidence");
    group.sample_size(10);
    for ratio in [0.2, 0.5, 0.8] {
        let (_, _, matches) = scene(500, ratio);
        let inliers = (500.0 * ratio) as usize;
        let cfg7 = confidence_budget(500, inliers, 7);
        let cfg8 = confidence_budget(500, inliers, 8);
        group.bench_with_input(
            BenchmarkId::new("7point", ratio),
            &matches,
            |bench, samples| {
                bench.iter(|| {
                    run_estimator(
                        &FundamentalEstimator,
                        std::hint::black_box(samples),
                        &cfg7,
                        Some(inliers),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("8point", ratio),
            &matches,
            |bench, samples| {
                bench.iter(|| {
                    run_estimator(
                        &Fundamental8PointEstimator,
                        std::hint::black_box(samples),
                        &cfg8,
                        Some(inliers),
                    )
                });
            },
        );
    }
    group.finish();
}

/// A plane seen by two cameras: `inlier_ratio` of the matches follow one
/// homography to within 0.3 px, the rest are uniform outliers.
fn planar_scene(n: usize, inlier_ratio: f64) -> (Vec<Vec2F64>, Vec<Vec2F64>, Vec<Match2d2d>) {
    let mut rng = StdRng::seed_from_u64(7);
    let h = Mat3F64::from_cols(
        Vec3F64::new(1.02, -0.02, 1e-5),
        Vec3F64::new(0.03, 0.98, -2e-5),
        Vec3F64::new(5.0, -3.0, 1.0),
    );
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for i in 0..n {
        let x = Vec2F64::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0));
        let p = h * Vec3F64::new(x.x, x.y, 1.0);
        a.push(x);
        b.push(if (i as f64) < n as f64 * inlier_ratio {
            Vec2F64::new(
                p.x / p.z + rng.random_range(-0.3..0.3),
                p.y / p.z + rng.random_range(-0.3..0.3),
            )
        } else {
            Vec2F64::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0))
        });
    }
    let matches = a
        .iter()
        .zip(&b)
        .map(|(&x1, &x2)| Match2d2d::new(x1, x2))
        .collect();
    (a, b, matches)
}

/// Engine paths the groups above do not reach: generic F7 with LO and with
/// SPRT, generic H, and the dedicated E5 and H presets. The F7 cases run their
/// full 1000 draws; H and E5 stop adaptively, with the same seeds on every
/// revision.
fn bench_engine_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_engine_paths");
    let (a, b, matches) = scene(500, 0.5);
    let cfg = |lo_every, sprt| RansacConfig {
        max_iters: 1000,
        confidence: 0.999_999,
        inlier_threshold: 1.0,
        lo_every,
        sprt,
        ..Default::default()
    };
    let f7 = |cfg: &RansacConfig, samples: &[Match2d2d]| {
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
        let mut sprt_rng = StdRng::seed_from_u64(1);
        std::hint::black_box(run_with_rng(
            &FundamentalEstimator,
            &ThresholdConsensus {
                threshold: cfg.inlier_threshold,
            },
            &mut sampler,
            samples,
            cfg,
            &mut sprt_rng,
        ));
    };
    let lo = cfg(1, None);
    group.bench_function("generic_f7_lo_every_1", |bench| {
        bench.iter(|| f7(&lo, std::hint::black_box(&matches)))
    });
    let sprt = cfg(0, Some(SPRTConfig::new(0.5, 0.01)));
    group.bench_function("generic_f7_sprt", |bench| {
        bench.iter(|| f7(&sprt, std::hint::black_box(&matches)))
    });

    let (pa, pb, planar) = planar_scene(500, 0.5);
    let h_cfg = RansacConfig {
        inlier_threshold: 4.0,
        ..cfg(0, None)
    };
    group.bench_function("generic_h", |bench| {
        bench.iter(|| {
            let mut sampler = UniformSampler::new(StdRng::seed_from_u64(0));
            std::hint::black_box(run(
                &HomographyEstimator,
                &ThresholdConsensus { threshold: 4.0 },
                &mut sampler,
                std::hint::black_box(&planar),
                &h_cfg,
            ))
        })
    });
    let params = RansacParams {
        max_iterations: 1000,
        threshold: 1.0,
        confidence: Some(0.999_999),
        random_seed: Some(0),
        ..Default::default()
    };
    let k = Mat3F64::from_cols(
        Vec3F64::new(800.0, 0.0, 0.0),
        Vec3F64::new(0.0, 800.0, 0.0),
        Vec3F64::new(320.0, 240.0, 1.0),
    );
    group.bench_function("dedicated_e5", |bench| {
        bench.iter(|| {
            std::hint::black_box(ransac_essential_5pt(
                std::hint::black_box(&a),
                std::hint::black_box(&b),
                &k,
                &k,
                &params,
            ))
        })
    });
    let h_params = RansacParams {
        threshold: 2.0,
        ..params
    };
    group.bench_function("dedicated_h", |bench| {
        bench.iter(|| {
            std::hint::black_box(ransac_homography(
                std::hint::black_box(&pa),
                std::hint::black_box(&pb),
                &h_params,
            ))
        })
    });
    group.finish();
}

criterion_group!(benches, bench_fundamental, bench_engine_paths);
criterion_main!(benches);
