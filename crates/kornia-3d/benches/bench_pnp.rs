//! Default-call PnP RANSAC benchmarks: `solve_pnp_ransac` with the default
//! `RansacParams` (seed 0), EPnP and AP3P, across inlier ratios and a planar
//! target, so changes to the PnP defaults or refinement can be A/B'd with
//! `cargo bench -p kornia-3d --bench bench_pnp -- --save-baseline <name>`.
//! It only uses API that predates the PnP default changes, so the same file
//! also builds on older revisions for a before/after.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pnp::{
    epnp::solve_epnp, refine_pose_lm, solve_pnp_ransac, EPnPParams, LMRefineParams, PnPMethod,
    RansacParams,
};
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use rand::{rngs::StdRng, RngExt, SeedableRng};

const N_POINTS: usize = 200;

/// `N_POINTS` world points in `[-1, 1]³` (`z = 0` when `planar`) seen by
/// `K` (f = 800 px, c = (640, 480)) from 4 units away, rotated 12° about y.
/// The first `inlier_ratio · N_POINTS` observations carry uniform ±1 px noise;
/// the rest are uniform over the 1280 × 960 image.
fn scene(inlier_ratio: f32, planar: bool, seed: u64) -> (Vec<Vec3AF32>, Vec<Vec2F32>, Mat3AF32) {
    let mut rng = StdRng::seed_from_u64(seed);
    let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
    let (s, c) = 12.0f32.to_radians().sin_cos();
    let r = Mat3AF32::from_cols(
        Vec3AF32::new(c, 0.0, -s),
        Vec3AF32::new(0.0, 1.0, 0.0),
        Vec3AF32::new(s, 0.0, c),
    );
    let t = Vec3AF32::new(0.2, -0.1, 4.0);
    let n_inliers = (N_POINTS as f32 * inlier_ratio).round() as usize;
    let mut world = Vec::with_capacity(N_POINTS);
    let mut image = Vec::with_capacity(N_POINTS);
    for i in 0..N_POINTS {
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
        let (world, image, k) = scene(ratio, planar, 7);
        for (method_name, method) in [
            ("epnp", PnPMethod::EPnPDefault),
            ("ap3p", PnPMethod::AP3PDefault),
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
    let (world, image, k) = scene(1.0, false, 7);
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

/// `refine_pose_lm` (no distortion) from a start 2° and 5 cm off the truth,
/// on all-inlier observations (L2) and with 25% outliers (Huber).
fn bench_refine_pose_lm(c: &mut Criterion) {
    let mut group = c.benchmark_group("refine_pose_lm");
    let (s, co) = 14.0f32.to_radians().sin_cos();
    let start_r = Mat3AF32::from_cols(
        Vec3AF32::new(co, 0.0, -s),
        Vec3AF32::new(0.0, 1.0, 0.0),
        Vec3AF32::new(s, 0.0, co),
    );
    let start_t = Vec3AF32::new(0.25, -0.1, 4.0);
    for (name, ratio, params) in [
        ("l2_inliers100", 1.0, LMRefineParams::default()),
        (
            "huber_inliers75",
            0.75,
            LMRefineParams {
                robust: RobustKernelKind::Huber,
                robust_scale_sq: 4.0,
                ..LMRefineParams::default()
            },
        ),
    ] {
        let (world, image, k) = scene(ratio, false, 7);
        for n in [20, N_POINTS] {
            assert!(
                refine_pose_lm(
                    &world[..n],
                    &image[..n],
                    &k,
                    &start_r,
                    &start_t,
                    None,
                    &params
                )
                .is_ok(),
                "refine benchmark fixture {name}/{n} must refine",
            );
            group.bench_function(BenchmarkId::new(name, n), |bench| {
                bench.iter(|| {
                    std::hint::black_box(refine_pose_lm(
                        std::hint::black_box(&world[..n]),
                        std::hint::black_box(&image[..n]),
                        &k,
                        &start_r,
                        &start_t,
                        None,
                        &params,
                    ))
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_pnp_ransac, bench_epnp, bench_refine_pose_lm);
criterion_main!(benches);
