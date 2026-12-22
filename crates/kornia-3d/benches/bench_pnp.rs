//! Default-call PnP RANSAC benchmarks: `solve_pnp_ransac` with the default
//! `RansacParams` (seed 0), EPnP, AP3P and P3P, across inlier ratios and a planar
//! target, so changes to the PnP defaults or refinement can be A/B'd with
//! `cargo bench -p kornia-3d --bench bench_pnp -- --save-baseline <name>`.
//! The budget group compares Auto with full refinement on a larger scene.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pnp::{
    ap3p::solve_ap3p_multi, epnp::solve_epnp, p3p::solve_p3p_multi, solve_pnp_ransac,
    up2p::solve_up2p_multi, EPnPParams, PnPMethod, RansacParams, UP2PParams,
};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use rand::{rngs::StdRng, RngExt, SeedableRng};

const N_POINTS: usize = 200;

/// `n` world points in `[-1, 1]³` (`z = 0` when `planar`) seen by
/// `K` (f = 800 px, c = (640, 480)) from 4 units away, rotated 12° about y.
/// The first `inlier_ratio · n` observations carry uniform ±1 px noise;
/// the rest are uniform over the 1280 × 960 image.
fn scene(
    n: usize,
    inlier_ratio: f32,
    planar: bool,
    seed: u64,
) -> (Vec<Vec3AF32>, Vec<Vec2F32>, Mat3AF32) {
    let mut rng = StdRng::seed_from_u64(seed);
    let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
    let (s, c) = 12.0f32.to_radians().sin_cos();
    let r = Mat3AF32::from_cols(
        Vec3AF32::new(c, 0.0, -s),
        Vec3AF32::new(0.0, 1.0, 0.0),
        Vec3AF32::new(s, 0.0, c),
    );
    let t = Vec3AF32::new(0.2, -0.1, 4.0);
    let n_inliers = (n as f32 * inlier_ratio).round() as usize;
    let mut world = Vec::with_capacity(n);
    let mut image = Vec::with_capacity(n);
    for i in 0..n {
        let z = if planar {
            0.0
        } else {
            rng.random_range(-1.0..1.0)
        };
        let p = Vec3AF32::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0), z);
        world.push(p);
        if i < n_inliers {
            let pc = r * p + t;
            image.push(Vec2F32::new(
                800.0 * pc.x / pc.z + 640.0 + rng.random_range(-1.0..1.0),
                800.0 * pc.y / pc.z + 480.0 + rng.random_range(-1.0..1.0),
            ));
        } else {
            image.push(Vec2F32::new(
                rng.random_range(0.0..1280.0),
                rng.random_range(0.0..960.0),
            ));
        }
    }
    (world, image, k)
}

/// Time the default `solve_pnp_ransac` call for each method and scene.
fn bench_pnp_ransac(c: &mut Criterion) {
    let mut group = c.benchmark_group("pnp_ransac_default");
    group.sample_size(20);
    let params = RansacParams {
        random_seed: Some(0),
        ..RansacParams::default()
    };
    for (name, ratio, planar) in [
        ("inliers15", 0.15, false),
        ("inliers50", 0.5, false),
        ("inliers90", 0.9, false),
        ("planar50", 0.5, true),
    ] {
        let (world, image, k) = scene(N_POINTS, ratio, planar, 7);
        for (method_name, method) in [
            ("epnp", PnPMethod::EPnPDefault),
            ("ap3p", PnPMethod::AP3PDefault),
            ("p3p", PnPMethod::P3P),
        ] {
            group.bench_function(BenchmarkId::new(method_name, name), |bench| {
                bench.iter(|| {
                    // A low-ratio draw may fail; the call's cost is what is measured.
                    std::hint::black_box(solve_pnp_ransac(
                        std::hint::black_box(&world),
                        std::hint::black_box(&image),
                        &k,
                        None,
                        method.clone(),
                        &params,
                    ))
                })
            });
        }
    }
    group.finish();
}

fn bench_epnp(c: &mut Criterion) {
    let mut group = c.benchmark_group("epnp_solve");
    let (world, image, k) = scene(N_POINTS, 1.0, false, 7);
    let params = EPnPParams::default();
    for n in [4, 20, N_POINTS] {
        let fit = solve_epnp(&world[..n], &image[..n], &k, None, &params);
        assert!(
            fit.is_ok_and(|pose| pose.reproj_rmse.is_some_and(f32::is_finite)),
            "EPnP benchmark fixture with {n} points must produce finite reprojection RMSE",
        );
        group.bench_function(BenchmarkId::from_parameter(n), |bench| {
            bench.iter(|| {
                std::hint::black_box(solve_epnp(
                    std::hint::black_box(&world[..n]),
                    std::hint::black_box(&image[..n]),
                    &k,
                    None,
                    &params,
                ))
            });
        });
    }
    group.finish();
}

/// Time the three-point solvers over the same 1000 random triples of the
/// all-inlier scene, all roots per call (each call allocates its output `Vec`).
fn bench_three_point(c: &mut Criterion) {
    let (world, image, k) = scene(N_POINTS, 1.0, false, 7);
    let mut rng = StdRng::seed_from_u64(11);
    let triples: Vec<([Vec3AF32; 3], [Vec2F32; 3])> = (0..1000)
        .map(|_| {
            let idx: [usize; 3] = std::array::from_fn(|_| rng.random_range(0..N_POINTS));
            (idx.map(|i| world[i]), idx.map(|i| image[i]))
        })
        .collect();
    let mut group = c.benchmark_group("pnp_three_point_x1000");
    group.bench_function("ap3p", |bench| {
        bench.iter(|| {
            for (w, i) in &triples {
                let _ = std::hint::black_box(solve_ap3p_multi(std::hint::black_box(w), i, &k));
            }
        })
    });
    group.bench_function("p3p", |bench| {
        bench.iter(|| {
            for (w, i) in &triples {
                let _ = std::hint::black_box(solve_p3p_multi(std::hint::black_box(w), i, &k));
            }
        })
    });
    group.finish();
}

/// Time the upright two-point solver over 1000 random pairs of distinct points from the scene of
/// [`bench_three_point`], all roots per call.
fn bench_two_point(c: &mut Criterion) {
    let (world, image, k) = scene(N_POINTS, 1.0, false, 7);
    let mut rng = StdRng::seed_from_u64(11);
    let pairs: Vec<([Vec3AF32; 2], [Vec2F32; 2])> = (0..1000)
        .map(|_| {
            let first = rng.random_range(0..N_POINTS);
            let idx = [first, (first + rng.random_range(1..N_POINTS)) % N_POINTS];
            (idx.map(|i| world[i]), idx.map(|i| image[i]))
        })
        .collect();
    // The scene is rotated about y, which is the vertical in both frames.
    let down = Vec3AF32::new(0.0, 1.0, 0.0);
    let params = UP2PParams {
        gravity_world: down,
        gravity_camera: down,
    };
    let mut group = c.benchmark_group("pnp_two_point_x1000");
    group.bench_function("up2p", |bench| {
        bench.iter(|| {
            for (w, i) in &pairs {
                let _ =
                    std::hint::black_box(solve_up2p_multi(std::hint::black_box(w), i, &k, &params));
            }
        })
    });
    group.finish();
}

/// Time each AP3P point cap and the full preset on the same scene.
fn bench_auto_refit(c: &mut Criterion) {
    let (world, image, k) = scene(1_600, 0.5, false, 7);
    let mut group = c.benchmark_group("pnp_ransac_budget");
    for max_iterations in [25, 100, 250] {
        for (name, auto_refit) in [("full", false), ("auto", true)] {
            let params = RansacParams {
                max_iterations,
                auto_refit,
                ..RansacParams::DEFAULT
            };
            let solve =
                || solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params);
            // Keep enough support to exercise even the largest short cap.
            assert!(solve().is_ok_and(|result| result.inliers.len() > 512));
            group.bench_function(BenchmarkId::new(name, max_iterations), |b| b.iter(solve));
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_pnp_ransac,
    bench_auto_refit,
    bench_epnp,
    bench_three_point,
    bench_two_point
);
criterion_main!(benches);
