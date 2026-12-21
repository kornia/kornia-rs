use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pose::{
    decompose_essential, enforce_essential_constraints, essential_from_fundamental,
    fundamental_8point, ransac_fundamental, ransac_fundamental_guided, ransac_homography,
    sampson_distance, RansacParams,
};
use kornia_3d::ransac::{Guidance, Sampling, Scores};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use std::hint::black_box;

mod common;
use common::{two_view_scene, TwoViewScene};

/// Uniform pixel noise on view-2 inliers in the realistic RANSAC scene.
const NOISE_PX: f64 = 0.3;
/// Fraction of true matches in the realistic RANSAC scene.
const INLIER_RATIO: f64 = 0.7;
/// Setup guard: largest Sampson error (px²) of the true F on clean matches.
const CLEAN_SAMPSON_TOL: f64 = 1e-9;
/// Uniform pixel noise (±) on the inliers of the noisy homography scene.
const H_NOISE_PX: f64 = 0.5;
/// Inlier threshold (px) of the refit-on homography benchmark.
const H_REFIT_THRESHOLD_PX: f64 = 1.5;
/// Minimum support of the refit-on homography benchmark; the returned model
/// must reach it.
const H_REFIT_MIN_INLIERS: usize = 15;
/// Setup guard: RANSAC must keep at least this percentage of the true matches
/// and accept at most `100 - RANSAC_MIN_PERCENT` percent of the outliers.
const RANSAC_MIN_PERCENT: usize = 90;

/// Noise-free, outlier-free matches: the solvers' clean input.
fn clean_scene(n: usize) -> TwoViewScene {
    two_view_scene(n, 1.0, 0.0)
}

/// Generate synthetic point correspondences satisfying a homography.
fn generate_homography_data(n: usize) -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    let h_true = Mat3F64::from_cols(
        Vec3F64::new(1.2, 0.0, 0.001),
        Vec3F64::new(0.1, 0.9, 0.002),
        Vec3F64::new(5.0, -3.0, 1.0),
    );
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let side = (n as f64).sqrt().ceil() as usize;
    for i in 0..n {
        let xi = (i % side) as f64 * 2.0 - (side as f64);
        let yi = (i / side) as f64 * 1.5 - (side as f64 / 2.0);
        let p = Vec3F64::new(xi, yi, 1.0);
        let hp = h_true * p;
        x1.push(Vec2F64::new(xi, yi));
        x2.push(Vec2F64::new(hp.x / hp.z, hp.y / hp.z));
    }
    (x1, x2)
}

/// `generate_homography_data`'s grid with `inlier_ratio` of the matches kept
/// (±`H_NOISE_PX` uniform noise on `x2`) and the rest replaced by uniform
/// outliers over the inliers' bounding box. A fixed-seed LCG keeps the scene
/// identical across runs without a dev-dependency.
fn noisy_homography_data(n: usize, inlier_ratio: f64, seed: u64) -> (Vec<Vec2F64>, Vec<Vec2F64>) {
    let (x1, mut x2) = generate_homography_data(n);
    let mut state = seed;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut lo, mut hi) = (
        Vec2F64::new(f64::MAX, f64::MAX),
        Vec2F64::new(f64::MIN, f64::MIN),
    );
    for p in &x2 {
        lo = Vec2F64::new(lo.x.min(p.x), lo.y.min(p.y));
        hi = Vec2F64::new(hi.x.max(p.x), hi.y.max(p.y));
    }
    let n_inliers = (n as f64 * inlier_ratio).round() as usize;
    for (i, p) in x2.iter_mut().enumerate() {
        *p = if i < n_inliers {
            Vec2F64::new(
                p.x + (uniform() * 2.0 - 1.0) * H_NOISE_PX,
                p.y + (uniform() * 2.0 - 1.0) * H_NOISE_PX,
            )
        } else {
            Vec2F64::new(
                lo.x + uniform() * (hi.x - lo.x),
                lo.y + uniform() * (hi.y - lo.y),
            )
        };
    }
    (x1, x2)
}

/// Times `fundamental_8point` on clean matches (exact projections, no outliers).
fn bench_fundamental_8point(c: &mut Criterion) {
    let mut group = c.benchmark_group("fundamental_8point");
    for &n in &[8, 50, 200] {
        let TwoViewScene { x1, x2, .. } = clean_scene(n);
        assert!(fundamental_8point(&x1, &x2).is_ok());
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let _ = std::hint::black_box(fundamental_8point(&x1, &x2));
            });
        });
    }
    group.finish();
}

/// Times one `sampson_distance` evaluation of the true F on a clean match.
fn bench_sampson_distance(c: &mut Criterion) {
    let TwoViewScene { x1, x2, f, .. } = clean_scene(50);
    assert!(x1
        .iter()
        .zip(&x2)
        .all(|(a, b)| sampson_distance(&f, a, b) < CLEAN_SAMPSON_TOL));
    c.bench_function("sampson_distance", |b| {
        b.iter(|| {
            std::hint::black_box(sampson_distance(&f, &x1[0], &x2[0]));
        });
    });
}

fn bench_decompose_essential(c: &mut Criterion) {
    let e = Mat3F64::from_cols(
        Vec3F64::new(0.0, -1.0, 0.0),
        Vec3F64::new(1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 0.0, 0.0),
    );
    let e = enforce_essential_constraints(&e).unwrap();
    c.bench_function("decompose_essential", |b| {
        b.iter(|| {
            std::hint::black_box(decompose_essential(&e));
        });
    });
}

/// Times E from F, the essential constraints and the decomposition, with F
/// estimated from 50 clean matches.
fn bench_essential_pipeline(c: &mut Criterion) {
    let TwoViewScene { x1, x2, k, .. } = clean_scene(50);
    let f = fundamental_8point(&x1, &x2).unwrap();
    c.bench_function("essential_pipeline", |b| {
        b.iter(|| {
            let e = essential_from_fundamental(&f, &k, &k);
            let e = enforce_essential_constraints(&e).unwrap();
            std::hint::black_box(decompose_essential(&e));
        });
    });
}

/// Times `ransac_fundamental` on realistic matches: 0.3 px noise and 30%
/// outliers.
fn bench_ransac_fundamental(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_fundamental");
    for &n in &[50, 200, 500] {
        let TwoViewScene {
            x1,
            x2,
            num_inliers,
            ..
        } = two_view_scene(n, INLIER_RATIO, NOISE_PX);
        let params = RansacParams {
            max_iterations: 500,
            threshold: 1.0,
            min_inliers: 10,
            random_seed: Some(42),
            refit: false,
            auto_refit: false,
            confidence: 0.9999,
        };
        // Setup guard, in exact integer arithmetic so the bound itself passes.
        let found = ransac_fundamental(&x1, &x2, &params).unwrap();
        let (true_m, outliers) = found.inliers.split_at(num_inliers);
        let kept = true_m.iter().filter(|&&b| b).count();
        let false_pos = outliers.iter().filter(|&&b| b).count();
        assert!(kept * 100 >= RANSAC_MIN_PERCENT * num_inliers);
        assert!(false_pos * 100 <= (100 - RANSAC_MIN_PERCENT) * outliers.len());
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let _ = std::hint::black_box(ransac_fundamental(&x1, &x2, &params));
            });
        });
    }
    group.finish();
}

fn bench_ransac_homography(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_homography");
    for &n in &[25, 100, 500] {
        let (x1, x2) = generate_homography_data(n);
        let params = RansacParams {
            max_iterations: 500,
            threshold: 1e-6,
            min_inliers: 10,
            random_seed: Some(42),
            refit: false,
            ..Default::default()
        };
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                let _ = std::hint::black_box(ransac_homography(&x1, &x2, &params));
            });
        });
    }
    group.finish();
}

/// Times `ransac_homography` with `refit` (LO-RANSAC: annealed DLT refits of
/// new best minimal models) on noisy matches with outliers, so the refits
/// are scored against a mixed consensus.
fn bench_ransac_homography_refit(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_homography_refit");
    let n = 500;
    for &(label, ratio) in &[("inliers_50", 0.5), ("inliers_25", 0.25)] {
        let (x1, x2) = noisy_homography_data(n, ratio, 0x4844_5246);
        let params = RansacParams {
            max_iterations: 2000,
            threshold: H_REFIT_THRESHOLD_PX,
            min_inliers: H_REFIT_MIN_INLIERS,
            random_seed: Some(42),
            refit: true,
            auto_refit: false,
            confidence: 0.9999,
        };
        let res = ransac_homography(&x1, &x2, &params).expect("setup: RANSAC must find H");
        assert!(
            res.inlier_count >= H_REFIT_MIN_INLIERS,
            "setup: the final fit must be reached"
        );
        group.bench_with_input(BenchmarkId::new(label, n), &n, |b, _| {
            b.iter(|| {
                let _ = std::hint::black_box(ransac_homography(&x1, &x2, &params));
            });
        });
    }
    group.finish();
}

/// Time the public fit, including its workspace and sampler setup. The scored
/// case also ranks the matches. Scene generation and pre-sorting are untimed.
fn bench_guided_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_guided");
    let TwoViewScene {
        x1,
        x2,
        num_inliers,
        ..
    } = two_view_scene(500, INLIER_RATIO, NOISE_PX);
    let quality: Vec<_> = (0..x1.len())
        .map(|i| ((i * 137) % 500) as f64 + if i < num_inliers { 100.0 } else { 0.0 })
        .collect();
    let params = RansacParams {
        max_iterations: 100,
        threshold: 1.0,
        random_seed: Some(42),
        ..RansacParams::DEFAULT
    };
    let mut order: Vec<_> = (0..quality.len()).collect();
    order.sort_by(|&i, &j| quality[j].total_cmp(&quality[i]));
    let sorted_x1: Vec<_> = order.iter().map(|&i| x1[i]).collect();
    let sorted_x2: Vec<_> = order.iter().map(|&i| x2[i]).collect();
    let prosac = Sampling::Prosac(Default::default());
    for (name, a, b, sampling, scores) in [
        ("uniform", &x1, &x2, Sampling::Uniform, None),
        (
            "prosac_scored",
            &x1,
            &x2,
            prosac,
            Some(Scores::HigherIsBetter(&quality)),
        ),
        ("prosac_presorted", &sorted_x1, &sorted_x2, prosac, None),
    ] {
        let guidance = Guidance { sampling, scores };
        let fit = || {
            ransac_fundamental_guided(
                black_box(a.as_slice()),
                black_box(b.as_slice()),
                black_box(&params),
                black_box(&guidance),
            )
        };
        assert!(fit().unwrap().inlier_count * 100 >= RANSAC_MIN_PERCENT * num_inliers);
        group.bench_function(name, |bencher| bencher.iter(fit));
    }
    group.finish();
}

/// Exercise both short fits and final-only LO on identical correspondences.
fn bench_auto_refit(c: &mut Criterion) {
    let mut group = c.benchmark_group("ransac_fundamental_budget");
    let TwoViewScene { x1, x2, .. } = two_view_scene(500, INLIER_RATIO, NOISE_PX);
    for max_iterations in [25, 100] {
        for (name, auto_refit) in [("full", false), ("auto", true)] {
            let params = RansacParams {
                max_iterations,
                auto_refit,
                threshold: 1.0,
                random_seed: Some(42),
                ..RansacParams::DEFAULT
            };
            assert!(ransac_fundamental(&x1, &x2, &params).is_ok());
            group.bench_function(BenchmarkId::new(name, max_iterations), |b| {
                b.iter(|| ransac_fundamental(&x1, &x2, &params))
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_fundamental_8point,
    bench_sampson_distance,
    bench_decompose_essential,
    bench_essential_pipeline,
    bench_ransac_fundamental,
    bench_auto_refit,
    bench_guided_sampling,
    bench_ransac_homography,
    bench_ransac_homography_refit,
);
criterion_main!(benches);
