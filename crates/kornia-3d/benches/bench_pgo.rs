use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Vec3F64, SE3F64, SO3F64};
use std::f64::consts::FRAC_PI_2;
use std::hint::black_box;

/// A world→camera pose with yaw about z at `center`.
fn pose_at(yaw: f64, center: Vec3F64) -> Pose3d {
    let rotation = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)).matrix();
    Pose3d::new(rotation, -(rotation * center))
}

/// `T_b · T_a⁻¹` from the truth poses.
fn measurement(poses: &[Pose3d], a: usize, b: usize) -> SE3F64 {
    poses[b].to_se3().expect("bench pose is finite")
        * poses[a].to_se3().expect("bench pose is finite").inverse()
}

/// A helix with loop closures every 25 poses back 50, and drifted initial poses.
fn graph(n: usize) -> (Vec<Pose3d>, Vec<PgoEdge>) {
    let truth: Vec<Pose3d> = (0..n)
        .map(|index| {
            let angle = index as f64 * 0.1;
            let center = Vec3F64::new(2.0 * angle.cos(), 2.0 * angle.sin(), 0.05 * index as f64);
            pose_at(angle + FRAC_PI_2, center)
        })
        .collect();
    let initial: Vec<Pose3d> = truth
        .iter()
        .enumerate()
        .map(|(index, pose)| {
            let drift = index as f64;
            let center =
                pose.camera_centre() + Vec3F64::new(0.01 * drift, 0.005 * drift, 0.002 * drift);
            let rotation =
                pose.rotation * SO3F64::exp(Vec3F64::new(0.002, -0.001, 0.003) * drift).matrix();
            Pose3d::new(rotation, -(rotation * center))
        })
        .collect();

    let mut edges: Vec<PgoEdge> = (0..n.saturating_sub(1))
        .map(|index| PgoEdge {
            pose_a: index,
            pose_b: index + 1,
            t_ab_meas: measurement(&truth, index, index + 1),
            weight: 1.0,
        })
        .collect();
    for index in (50..n).step_by(25) {
        edges.push(PgoEdge {
            pose_a: index,
            pose_b: index - 50,
            t_ab_meas: measurement(&truth, index, index - 50),
            weight: 0.5,
        });
    }
    (initial, edges)
}

/// Run the helix graph at 100/300/1000 poses.
fn bench(c: &mut Criterion) {
    let params = PgoParams::default();
    for n in [100, 300, 1000] {
        let (poses, edges) = graph(n);
        let warm = pose_graph_optimize(&poses, &edges, &[0], &params).expect("pgo");
        println!(
            "pgo helix n={n}: {} iterations, converged={}, final_cost={:.3e}",
            warm.iterations, warm.converged, warm.final_cost
        );
        c.bench_with_input(BenchmarkId::new("pgo_helix", n), &n, |bencher, _| {
            bencher.iter(|| {
                black_box(
                    pose_graph_optimize(
                        black_box(&poses),
                        black_box(&edges),
                        black_box(&[0]),
                        black_box(&params),
                    )
                    .expect("pgo"),
                )
            })
        });
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
