use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::{
    ba::{BaObservation, BaParams},
    ba_schur::{bundle_adjust_schur, BA_ASM_NANOS, BA_FACT_NANOS, BA_LIN_NANOS, BA_TRIAL_NANOS},
    camera::PinholeCamera,
    pose::Pose3d,
};
use kornia_algebra::{Mat3F64, Vec3F64};
use std::{hint::black_box, sync::atomic::Ordering};

fn phase_nanos() -> [u64; 4] {
    [
        BA_LIN_NANOS.load(Ordering::Relaxed),
        BA_ASM_NANOS.load(Ordering::Relaxed),
        BA_FACT_NANOS.load(Ordering::Relaxed),
        BA_TRIAL_NANOS.load(Ordering::Relaxed),
    ]
}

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
            observations.push(BaObservation {
                pose_idx,
                point_idx,
                pixel: [
                    (camera.fx * camera_point.x / camera_point.z + camera.cx) as f32,
                    (camera.fy * camera_point.y / camera_point.z + camera.cy) as f32,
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
    let params = BaParams {
        max_iterations: 3,
        cost_tolerance: 0.0,
        gradient_tolerance: 0.0,
        ..BaParams::default()
    };

    let mut phase_totals = [0_u128; 4];
    let mut calls = 0_u64;
    c.bench_function("schur_ba_200_poses_10000_points_30000_obs", |b| {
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
                phase_totals[i] += u128::from(after[i].saturating_sub(before[i]));
            }
            calls += 1;
        });
    });
    if calls > 0 {
        eprintln!(
            "Schur BA mean phase per solve over {calls} calls (ms): linearise={:.3}, assemble={:.3}, factor={:.3}, trial={:.3}",
            phase_totals[0] as f64 / calls as f64 / 1e6,
            phase_totals[1] as f64 / calls as f64 / 1e6,
            phase_totals[2] as f64 / calls as f64 / 1e6,
            phase_totals[3] as f64 / calls as f64 / 1e6,
        );
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
