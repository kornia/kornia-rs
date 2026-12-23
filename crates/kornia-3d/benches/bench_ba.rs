use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::{
    ba::{BaObservation, BaParams},
    ba_schur::{bundle_adjust_schur, BA_ASM_NANOS, BA_FACT_NANOS, BA_LIN_NANOS, BA_TRIAL_NANOS},
    camera::PinholeCamera,
    pose::Pose3d,
};
use kornia_algebra::{Mat3F64, Vec3F64};
use std::{hint::black_box, sync::atomic::Ordering};

/// Linearise, assemble, factor and trial time so far. The counters are process-wide and never reset.
fn phase_nanos() -> [u64; 4] {
    [
        BA_LIN_NANOS.load(Ordering::Relaxed),
        BA_ASM_NANOS.load(Ordering::Relaxed),
        BA_FACT_NANOS.load(Ordering::Relaxed),
        BA_TRIAL_NANOS.load(Ordering::Relaxed),
    ]
}

/// Times the dense and the sparse reduced system on one synthetic scene without random numbers.
/// Poses map world to camera (x right, y down, z forward); lengths are in metres.
fn bench(c: &mut Criterion) {
    const POSES: usize = 200;
    const POINTS: usize = 10_000;
    let camera = PinholeCamera {
        fx: 500.0,
        fy: 500.0,
        cx: 320.0,
        cy: 240.0,
        ..PinholeCamera::IDENTITY
    };
    // A straight track, 2 cm per view, keeps every point in front of all cameras.
    let truth_poses: Vec<_> = (0..POSES)
        .map(|i| {
            Pose3d::new(
                Mat3F64::IDENTITY,
                Vec3F64::new(-(i as f64) * 0.02, 0.0, 0.0),
            )
        })
        .collect();
    let truth_points: Vec<_> = (0..POINTS)
        .map(|i| {
            let t = i as f64;
            Vec3F64::new(
                (t * 1.7).sin() * 2.0 + 2.0,
                (t * 0.9).cos(),
                5.0 + (t * 0.4).sin(),
            )
        })
        .collect();
    // Three nearby views per point keep the camera graph connected. No RNG is involved.
    let mut observations = Vec::with_capacity(POINTS * 3);
    for (point_idx, point) in truth_points.iter().enumerate() {
        let first_pose = point_idx % (POSES - 2);
        for (pose_idx, pose) in truth_poses.iter().enumerate().skip(first_pose).take(3) {
            let camera_point = pose.transform_point(point);
            let t = observations.len() as f64;
            let noise_px = [0.3 * (t * 2.3).sin(), 0.3 * (t * 3.1).cos()];
            observations.push(BaObservation {
                pose_idx,
                point_idx,
                pixel: [
                    (camera.fx * camera_point.x / camera_point.z + camera.cx + noise_px[0]) as f32,
                    (camera.fy * camera_point.y / camera_point.z + camera.cy + noise_px[1]) as f32,
                ],
                fixed_pose: pose_idx == 0,
                ..BaObservation::default()
            });
        }
    }
    let poses: Vec<_> = truth_poses
        .iter()
        .enumerate()
        .map(|(i, pose)| {
            if i == 0 {
                *pose
            } else {
                Pose3d::new(
                    pose.rotation,
                    pose.translation + Vec3F64::new(0.01 * (i as f64).sin(), 0.005, 0.0),
                )
            }
        })
        .collect();
    let points: Vec<_> = truth_points
        .iter()
        .enumerate()
        .map(|(i, point)| *point + Vec3F64::new(0.01 * (i as f64).cos(), -0.01, 0.02))
        .collect();

    // Without its `rayon` feature the solver runs on one thread.
    let threads = if cfg!(feature = "rayon") {
        rayon::current_num_threads()
    } else {
        1
    };
    let mut group = c.benchmark_group("schur_ba_200_poses_10000_points_30000_obs");
    group.sample_size(10);
    for (name, sparse_reduced_system) in [("dense", false), ("sparse", true)] {
        let params = |max_iterations| BaParams {
            max_iterations,
            cost_tolerance: 0.0,
            gradient_tolerance: 0.0,
            sparse_reduced_system,
            ..BaParams::default()
        };
        // An iteration whose factorisation fails skips the rest without an error, as the fourth one
        // does here. Make sure that the third one still lowers the cost.
        let [cost_2, cost_3] = [2, 3].map(|max_iterations| {
            let params = params(max_iterations);
            bundle_adjust_schur(&poses, &points, &observations, &camera, &params)
                .unwrap()
                .final_cost
        });
        assert!(cost_3 < cost_2);

        let params = params(3);
        let mut phase_totals = [0_u64; 4];
        let mut calls = 0_u64;
        group.bench_function(name, |b| {
            b.iter(|| {
                let before = phase_nanos();
                black_box(
                    bundle_adjust_schur(
                        black_box(&poses),
                        black_box(&points),
                        black_box(&observations),
                        black_box(&camera),
                        black_box(&params),
                    )
                    .unwrap(),
                );
                let after = phase_nanos();
                for i in 0..4 {
                    phase_totals[i] += after[i] - before[i];
                }
                calls += 1;
            });
        });
        if calls > 0 {
            let [linearise, assemble, factor, trial] =
                phase_totals.map(|nanos| nanos as f64 / calls as f64 / 1e6);
            eprintln!(
                "{name}, {threads} threads, mean ms per solve over {calls} calls with warm-up: \
                 linearise={linearise:.3}, assemble={assemble:.3}, \
                 factor and back-substitution={factor:.3}, trial={trial:.3}",
            );
        }
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
