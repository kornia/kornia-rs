//! Focused seven-point versus eight-point solver and two-view RANSAC benchmarks.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pose::{
    fundamental_7point, fundamental_8point, ransac_essential_5pt, ransac_essential_5pt_normalized,
    ransac_fundamental, ransac_fundamental_8point, ransac_homography, RansacParams,
};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use rand::{rngs::StdRng, RngExt, SeedableRng};

mod common;

/// Noise-free two-view scene; matches past `n·inlier_ratio` are outliers.
fn scene(n: usize, inlier_ratio: f64) -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    let common::TwoViewScene { x1, x2, .. } = common::two_view_scene(n, inlier_ratio, 0.0);
    (x1, x2)
}

fn bench_fundamental(c: &mut Criterion) {
    let (a, b) = scene(8, 1.0);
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

    let mut group = c.benchmark_group("fundamental_twoview_fixed_budget");
    for ratio in [0.2, 0.5, 0.8] {
        let (a, b) = scene(500, ratio);
        // Plain RANSAC, and with `refit` (LO-RANSAC; on releases before it,
        // LO+ and DEGENSAC after sampling).
        for (label, refit) in [("", false), ("_lo", true)] {
            let params = RansacParams {
                max_iterations: 1000,
                threshold: 1.0,
                confidence: 0.999_999,
                refit,
                ..Default::default()
            };
            group.bench_function(BenchmarkId::new(format!("7point{label}"), ratio), |bench| {
                bench.iter(|| {
                    std::hint::black_box(
                        ransac_fundamental(
                            std::hint::black_box(&a),
                            std::hint::black_box(&b),
                            &params,
                        )
                        .unwrap(),
                    )
                });
            });
            group.bench_function(BenchmarkId::new(format!("8point{label}"), ratio), |bench| {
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
        }
    }
    group.finish();
}

/// A plane seen by two cameras: `inlier_ratio` of the matches follow one
/// homography to within 0.3 px, the rest are uniform outliers.
fn planar_scene(n: usize, inlier_ratio: f64) -> (Vec<Vec2F64>, Vec<Vec2F64>) {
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
    (a, b)
}

/// Essential (pixel and normalized) and homography two-view RANSAC presets.
fn bench_engine_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_engine_paths");
    let (a, b) = scene(500, 0.5);
    let (pa, pb) = planar_scene(500, 0.5);
    let params = RansacParams {
        max_iterations: 1000,
        threshold: 1.0,
        confidence: 0.999_999,
        random_seed: Some(0),
        refit: false,
        ..Default::default()
    };
    // With `refit`: LO-RANSAC (essential matrices ignored `refit` before it;
    // homographies refit once with the DLT after sampling).
    let lo_params = RansacParams {
        refit: true,
        ..params
    };
    let k = Mat3F64::from_cols(
        Vec3F64::new(800.0, 0.0, 0.0),
        Vec3F64::new(0.0, 800.0, 0.0),
        Vec3F64::new(320.0, 240.0, 1.0),
    );
    let k_inv = k.inverse();
    let norm_a: Vec<Vec2F64> = a
        .iter()
        .map(|p| {
            let q = k_inv * Vec3F64::new(p.x, p.y, 1.0);
            Vec2F64::new(q.x / q.z, q.y / q.z)
        })
        .collect();
    let norm_b: Vec<Vec2F64> = b
        .iter()
        .map(|p| {
            let q = k_inv * Vec3F64::new(p.x, p.y, 1.0);
            Vec2F64::new(q.x / q.z, q.y / q.z)
        })
        .collect();
    for (name, p) in [("dedicated_e5", &params), ("dedicated_e5_lo", &lo_params)] {
        group.bench_function(name, |bench| {
            bench.iter(|| {
                std::hint::black_box(ransac_essential_5pt(
                    std::hint::black_box(&a),
                    std::hint::black_box(&b),
                    &k,
                    &k,
                    p,
                ))
            })
        });
    }
    let e_norm_params = RansacParams {
        max_iterations: 1000,
        threshold: 1e-3,
        confidence: 0.999_999,
        random_seed: Some(0),
        refit: false,
        ..RansacParams::DEFAULT_NORMALIZED
    };
    group.bench_function("dedicated_e5_normalized", |bench| {
        bench.iter(|| {
            std::hint::black_box(ransac_essential_5pt_normalized(
                std::hint::black_box(&norm_a),
                std::hint::black_box(&norm_b),
                &e_norm_params,
            ))
        })
    });
    let h_params = RansacParams {
        threshold: 2.0,
        ..params
    };
    let h_lo_params = RansacParams {
        threshold: 2.0,
        ..lo_params
    };
    for (name, p) in [("dedicated_h", &h_params), ("dedicated_h_lo", &h_lo_params)] {
        group.bench_function(name, |bench| {
            bench.iter(|| {
                std::hint::black_box(ransac_homography(
                    std::hint::black_box(&pa),
                    std::hint::black_box(&pb),
                    p,
                ))
            })
        });
    }
    group.finish();
}

/// F (seven-point) and H RANSAC with a new seed on every call, so each call
/// scores new candidates, as RANSAC does on new data. The benches above repeat
/// one seeded call: the branch predictor then learns the outcomes of the
/// scorers' data-dependent branches across calls, which hides their cost.
fn bench_new_seed_per_call(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_new_seed_per_call");
    let (a, b) = scene(500, 0.5);
    let f_params = RansacParams {
        max_iterations: 1000,
        threshold: 1.0,
        confidence: 0.999_999,
        refit: false,
        ..Default::default()
    };
    let mut seed = 0;
    group.bench_function("fundamental_7pt", |bench| {
        bench.iter(|| {
            seed += 1;
            let params = RansacParams {
                random_seed: Some(seed),
                ..f_params
            };
            std::hint::black_box(ransac_fundamental(
                std::hint::black_box(&a),
                std::hint::black_box(&b),
                &params,
            ))
        })
    });
    for ratio in [0.25, 0.5] {
        let (pa, pb) = planar_scene(500, ratio);
        let h_params = RansacParams {
            threshold: 2.0,
            ..f_params
        };
        let mut seed = 0;
        group.bench_function(BenchmarkId::new("homography", ratio), |bench| {
            bench.iter(|| {
                seed += 1;
                let params = RansacParams {
                    random_seed: Some(seed),
                    ..h_params
                };
                std::hint::black_box(ransac_homography(
                    std::hint::black_box(&pa),
                    std::hint::black_box(&pb),
                    &params,
                ))
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_fundamental,
    bench_engine_paths,
    bench_new_seed_per_call
);
criterion_main!(benches);
