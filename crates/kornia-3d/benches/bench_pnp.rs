//! Default-call PnP RANSAC benchmarks: `solve_pnp_ransac` with the default
//! `RansacParams` (seed 0), EPnP, AP3P and P3P, across inlier ratios and a planar
//! target, so changes to the PnP defaults or refinement can be A/B'd with
//! `cargo bench -p kornia-3d --bench bench_pnp -- --save-baseline <name>`.
//! The budget group compares Auto with full refinement on a larger scene. The
//! rig groups time generalized P3P against the lifted AP3P on a three-camera rig, and the
//! generalized DLT on it, the rolling-shutter group the cost of de-rotation and of fitting
//! velocity after it.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::camera::Ray;
use kornia_3d::pnp::rig::{
    ap3p_lifted, generalized_dlt, gp3p, ransac_gp3p, ransac_lifted_ap3p, RayMatch,
};
use kornia_3d::pnp::{
    ap3p::solve_ap3p_multi, epnp::solve_epnp, p3p::solve_p3p_multi, refine_pose_lm,
    refine_pose_lm_analytic, solve_pnp_ransac, solve_pnp_ransac_normalized, up2p::solve_up2p_multi,
    EPnPParams, LMRefineParams, PnPMethod, RansacParams, UP2PParams,
};
use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_3d::rolling_shutter::{derotate_normalized, refine_pose_velocity, Readout};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32, Vec3F64, SO3F32, SO3F64};
use kornia_imgproc::calibration::{
    distortion::{distort_point_polynomial, PolynomialDistortion},
    CameraIntrinsic,
};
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

/// Time `refine_pose_lm` from a start 1° and about 1% of the depth off: plain, and as the final
/// polish of a RANSAC over distorted pixels calls it (Huber at the default threshold, at most 20
/// iterations).
fn bench_refine_pose_lm(c: &mut Criterion) {
    let mut group = c.benchmark_group("refine_pose_lm");
    let rotation = SO3F32::exp(Vec3AF32::new(0.0, 13.0f32.to_radians(), 0.0)).matrix();
    let translation = Vec3AF32::new(0.22, -0.12, 4.03);
    let plain = LMRefineParams::default();
    let mut polish = LMRefineParams::default().with_max_iterations(20);
    polish.robust = RobustKernelKind::Huber;
    polish.robust_scale_sq = (RansacParams::default().threshold as f32).powi(2);
    let intrinsic = CameraIntrinsic {
        fx: 800.0,
        fy: 800.0,
        cx: 640.0,
        cy: 480.0,
    };
    let lens = PolynomialDistortion {
        k1: -0.2,
        k2: 0.05,
        p1: 1e-3,
        p2: -5e-4,
        ..Default::default()
    };
    for (name, n, params, distortion) in [
        ("plain", 20, &plain, None),
        ("plain", 200, &plain, None),
        ("plain", 1000, &plain, None),
        ("polish_distorted", 200, &polish, Some(&lens)),
    ] {
        let (world, mut image, k) = scene(n, 1.0, false, 7);
        if let Some(lens) = distortion {
            for p in &mut image {
                let (u, v) = distort_point_polynomial(p.x.into(), p.y.into(), &intrinsic, lens);
                *p = Vec2F32::new(u as f32, v as f32);
            }
        }
        let refine = || {
            refine_pose_lm(
                &world,
                &image,
                &k,
                &rotation,
                &translation,
                distortion,
                params,
            )
        };
        let rmse = refine().ok().and_then(|pose| pose.reproj_rmse);
        assert!(
            rmse.is_some_and(|rmse| rmse < 1.0),
            "{name}, {n} points: RMSE {rmse:?} px"
        );
        group.bench_function(BenchmarkId::new(name, n), |bench| bench.iter(refine));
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

/// `N_POINTS` matches of a three-camera rig (forward; 70° right, 11 cm away; 110° left, 9 cm
/// away), camera by camera, f = 500 px: points 2 to 10 m away with uniform ±1 px noise. With
/// `outliers`, every match `i` with `i % 5 < 2` looks in a random direction instead.
fn rig_scene(outliers: bool) -> Vec<RayMatch> {
    let mut rng = StdRng::seed_from_u64(7);
    let turn = |v: Vec3F64| SO3F64::exp(v).matrix();
    let truth = Pose3d::new(
        turn(Vec3F64::new(0.05, -0.3, 0.1)),
        Vec3F64::new(0.4, -0.2, 1.3),
    );
    let cameras = [(0.0f64, 0.0), (70.0, 0.11), (-110.0, -0.09)].map(|(yaw, x)| {
        let rotation = turn(Vec3F64::new(0.0, yaw.to_radians(), 0.0));
        Pose3d::new(rotation, Vec3F64::new(x, 0.0, 0.0))
    });
    (0..N_POINTS)
        .map(|i| {
            let camera = &cameras[i * cameras.len() / N_POINTS];
            let [x, y, depth, nx, ny, ox, oy] =
                std::array::from_fn(|_| rng.random_range(-1.0..1.0));
            let p_camera = Vec3F64::new(0.8 * x, 0.6 * y, 1.0) * (6.0 + 4.0 * depth);
            let seen = if outliers && i % 5 < 2 {
                Vec3F64::new(0.8 * ox, 0.6 * oy, 1.0)
            } else {
                p_camera / p_camera.z + Vec3F64::new(nx, ny, 0.0) / 500.0
            };
            RayMatch {
                ray: Ray {
                    origin: camera.translation,
                    direction: camera.rotation * seen.normalize(),
                },
                axis: camera.rotation * Vec3F64::new(0.0, 0.0, 1.0),
                point_world: truth
                    .inverse()
                    .transform_point(&camera.transform_point(&p_camera)),
                pixel_scale: 500.0,
            }
        })
        .collect()
}

/// Time gP3P on 1000 random triples of the rig scene (across cameras and within the first
/// camera) and the lifted AP3P on the same one-camera triples, then both RANSAC drivers on the
/// scene with 40 % outliers (4 px threshold, at most 1000 draws; the lifted one draws from the
/// first camera's matches).
fn bench_rig(c: &mut Criterion) {
    let matches = rig_scene(false);
    let first_camera = matches
        .iter()
        .take_while(|m| m.ray.origin == matches[0].ray.origin)
        .count();
    let mut rng = StdRng::seed_from_u64(11);
    let mut triples = |n: usize| -> Vec<[RayMatch; 3]> {
        (0..1000)
            .map(|_| {
                let picked = rand::seq::index::sample(&mut rng, n, 3);
                std::array::from_fn(|k| matches[picked.index(k)])
            })
            .collect()
    };
    let (any, one) = (triples(N_POINTS), triples(first_camera));
    // Input for bench_poselib_gp3p.py: one line per cross-camera triple with its origins,
    // directions and world points, then each gp3p pose as rotation rows and translation.
    if let Ok(path) = std::env::var("KORNIA_GP3P_TRIPLES") {
        let line = |t: &[RayMatch; 3]| {
            let rays = t
                .iter()
                .flat_map(|m| [m.ray.origin, m.ray.direction, m.point_world]);
            let mut values: Vec<f64> = rays.flat_map(|v| v.to_array()).collect();
            for pose in gp3p(t) {
                values.extend(pose.rotation.transpose().to_cols_array());
                values.extend(pose.translation.to_array());
            }
            values
                .iter()
                .map(f64::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        };
        let lines: Vec<String> = any.iter().map(line).collect();
        std::fs::write(path, lines.join("\n") + "\n").expect("write KORNIA_GP3P_TRIPLES");
    }
    let mut group = c.benchmark_group("rig_three_point_x1000");
    for (name, triples, solve) in [
        (
            "gp3p_any_camera",
            &any,
            gp3p as fn(&[RayMatch; 3]) -> Vec<Pose3d>,
        ),
        ("gp3p_one_camera", &one, gp3p),
        ("ap3p_lifted_one_camera", &one, ap3p_lifted),
    ] {
        group.bench_function(name, |bench| {
            bench.iter(|| {
                triples
                    .iter()
                    .map(|t| solve(std::hint::black_box(t)).len())
                    .sum::<usize>()
            })
        });
    }
    group.finish();
    let matches = rig_scene(true);
    assert!(ransac_gp3p(&matches, 4.0, 1000, 0).unwrap().is_some());
    let mut group = c.benchmark_group("rig_ransac_200_40pct_outliers");
    group.bench_function("gp3p", |b| b.iter(|| ransac_gp3p(&matches, 4.0, 1000, 0)));
    group.bench_function("lifted_ap3p", |b| {
        b.iter(|| ransac_lifted_ap3p(&matches, first_camera, 4.0, 1000, 0))
    });
    group.finish();
}

/// Time the generalized DLT on the first 6, 20 and 200 matches of the outlier-free rig scene,
/// taken from the three cameras in turn.
fn bench_rig_dlt(c: &mut Criterion) {
    let matches = rig_scene(false);
    let starts: Vec<usize> = (0..matches.len())
        .filter(|&i| i == 0 || matches[i].ray.origin != matches[i - 1].ray.origin)
        .collect();
    assert_eq!(starts.len(), 3);
    let ends: Vec<usize> = starts[1..].iter().copied().chain([matches.len()]).collect();
    // Round robin over the cameras: match k of each camera, camera by camera.
    let interleaved: Vec<RayMatch> = (0..matches.len())
        .filter_map(|k| {
            let camera = k % 3;
            let i = starts[camera] + k / 3;
            (i < ends[camera]).then(|| matches[i])
        })
        .collect();
    assert_eq!(interleaved.len(), matches.len());
    let mut group = c.benchmark_group("rig_generalized_dlt");
    for n in [6, 20, N_POINTS] {
        let rays = &interleaved[..n];
        assert!(
            generalized_dlt(rays).is_some(),
            "the generalized DLT benchmark fixture with {n} rays must give a pose"
        );
        group.bench_function(BenchmarkId::from_parameter(n), |bench| {
            bench.iter(|| std::hint::black_box(generalized_dlt(std::hint::black_box(rays))))
        });
    }
    group.finish();
}

/// Time a frame of a rolling-shutter camera that turns at 1 rad/s: the default RANSAC on the
/// points as seen, the de-rotation of the points, and both steps together.
fn bench_rolling_shutter(c: &mut Criterion) {
    let (world, image, _) = scene(N_POINTS, 0.9, false, 7);
    let rotation_at = |t: f64| SO3F64::exp(Vec3F64::new(0.0, t, 0.0));
    // 960 rows in 30 ms, stamped at the middle row, which is the time of the scene's pose.
    let readout = Readout::new(0.03 / 960.0).with_stamp_row(480.0);
    let times: Vec<f64> = image
        .iter()
        .map(|p| readout.time_at(0.0, p.y.into()))
        .collect();
    let still: Vec<Vec2F32> = image
        .iter()
        .map(|p| Vec2F32::new((p.x - 640.0) / 800.0, (p.y - 480.0) / 800.0))
        .collect();
    let seen: Vec<Vec2F32> = still
        .iter()
        .zip(&times)
        .map(|(p, &t)| {
            let b = rotation_at(t).inverse() * Vec3F64::new(p.x.into(), p.y.into(), 1.0);
            Vec2F32::new((b.x / b.z) as f32, (b.y / b.z) as f32)
        })
        .collect();
    let params = RansacParams {
        threshold: 4.0 / 800.0,
        ..RansacParams::DEFAULT_NORMALIZED
    };
    let ransac =
        |points: &[Vec2F32]| solve_pnp_ransac_normalized(&world, points, PnPMethod::P3P, &params);
    let mut derotated = vec![Vec2F32::ZERO; seen.len()];
    let derotate = |seen: &[Vec2F32], out: &mut [Vec2F32]| {
        derotate_normalized(seen, &times, 0.0, rotation_at, out)
    };
    assert!(derotate(&seen, &mut derotated).is_ok());
    assert!(ransac(&derotated).is_ok_and(|fit| fit.inliers.len() >= 180));

    let mut group = c.benchmark_group("pnp_rolling_shutter");
    group.bench_function("global_shutter_p3p", |b| {
        b.iter(|| ransac(std::hint::black_box(&seen)))
    });
    group.bench_function("derotate_200", |b| {
        b.iter(|| derotate(std::hint::black_box(&seen), &mut derotated))
    });
    group.bench_function("derotate_then_p3p", |b| {
        b.iter(|| {
            derotate(std::hint::black_box(&seen), &mut derotated)?;
            ransac(&derotated).map_err(Box::<dyn std::error::Error>::from)
        })
    });

    // Add 1 m/s along camera x. This leaves the row times unchanged.
    let (sin, cos) = 12.0f32.to_radians().sin_cos();
    for ((p, time), x) in derotated.iter_mut().zip(&times).zip(&world) {
        let depth = 4.0 + cos * x.z - sin * x.x;
        p.x -= *time as f32 / depth;
    }
    let seed = ransac(&derotated).unwrap().pose;
    let (r, t) = (&seed.rotation, &seed.translation);
    let noise = 0.5 / 800.0;
    // The analytic solver supports Huber. A second baseline uses the same
    // Cauchy refinement as the moving camera, with all times at the reference.
    let params = LMRefineParams {
        robust: RobustKernelKind::Huber,
        robust_scale_sq: (noise * noise) as f32,
        cost_tolerance: 1e-5,
        ..Default::default()
    };
    let analytic =
        || refine_pose_lm_analytic(&world, &derotated, &Mat3AF32::IDENTITY, r, t, &params, true);
    let refine = |ts: &[f64]| refine_pose_velocity(&world, &derotated, ts, 0.0, r, t, noise);
    let reference = [0.0; N_POINTS];
    assert!(analytic().is_ok());
    assert_eq!(refine(&reference).unwrap().velocity, Vec3F64::ZERO);
    assert!((refine(&times).unwrap().velocity.x - 1.0).abs() < 0.5);
    group.bench_function("refine_pose_lm_analytic_200", |b| b.iter(analytic));
    group.bench_function("cauchy_pose_only_200", |b| b.iter(|| refine(&reference)));
    group.bench_function("refine_pose_velocity_200", |b| b.iter(|| refine(&times)));
    group.finish();
}

criterion_group!(
    benches,
    bench_pnp_ransac,
    bench_auto_refit,
    bench_epnp,
    bench_refine_pose_lm,
    bench_three_point,
    bench_two_point,
    bench_rig,
    bench_rig_dlt,
    bench_rolling_shutter
);
criterion_main!(benches);
