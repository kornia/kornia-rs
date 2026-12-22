//! `pose_graph_optimize` on a drifted helix with loop edges.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Vec3F64, SE3F64, SO3F64};
use std::f64::consts::FRAC_PI_2;
use std::hint::black_box;

fn pose_at(rotation: SO3F64, center: Vec3F64) -> SE3F64 {
    SE3F64::new(rotation, -(rotation * center))
}

/// Drifted poses of an `n`-pose helix, with exact odometry edges and, every 25
/// poses, an edge 50 poses back.
fn graph(n: usize) -> (Vec<Pose3d>, Vec<PgoEdge>) {
    let mut truth = Vec::with_capacity(n);
    let mut initial = Vec::with_capacity(n);
    for index in 0..n {
        let (angle, drift) = (index as f64 * 0.1, index as f64);
        let rotation = SO3F64::exp(Vec3F64::new(0.0, 0.0, angle + FRAC_PI_2));
        let center = Vec3F64::new(2.0 * angle.cos(), 2.0 * angle.sin(), 0.05 * drift);
        truth.push(pose_at(rotation, center));
        initial.push(Pose3d::from(pose_at(
            rotation * SO3F64::exp(Vec3F64::new(0.002, -0.001, 0.003) * drift),
            center + Vec3F64::new(0.01, 0.005, 0.002) * drift,
        )));
    }
    let edge = |pose_a: usize, pose_b: usize, weight| PgoEdge {
        pose_a,
        pose_b,
        t_ab_meas: truth[pose_b] * truth[pose_a].inverse(),
        weight,
    };
    let odometry = (1..n).map(|b| edge(b - 1, b, 1.0));
    let loops = (50..n).step_by(25).map(|a| edge(a, a - 50, 0.5));
    let edges = odometry.chain(loops).collect();
    (initial, edges)
}

fn bench_pgo(c: &mut Criterion) {
    let mut group = c.benchmark_group("pgo_helix");
    let params = PgoParams::default();
    for n in [100, 300, 1000] {
        let (poses, edges) = graph(n);
        let solved = pose_graph_optimize(&poses, &edges, &[0], &params);
        assert!(solved.is_ok_and(|result| result.converged));
        group.bench_function(BenchmarkId::from_parameter(n), |bencher| {
            bencher.iter(|| pose_graph_optimize(black_box(&poses), &edges, &[0], &params))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_pgo);
criterion_main!(benches);
