//! `pose_graph_optimize` on a drifting helix: odometry edges plus a loop closure
//! every 25 poses back to the pose 100 steps earlier. Prints LM trials per call.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::pgo::{pose_graph_optimize, PgoEdge, PgoParams};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Vec3F64, SE3F64, SO3F64};
use std::hint::black_box;

const LOOP_STRIDE: usize = 25;
const LOOP_SPAN: usize = 100;

fn se3(pose: &Pose3d) -> SE3F64 {
    SE3F64::new(SO3F64::from_matrix(&pose.rotation), pose.translation)
}

/// Ground-truth helix, exact edges, and initial poses from odometry with a
/// small per-step drift.
fn graph(n: usize) -> (Vec<Pose3d>, Vec<PgoEdge>) {
    let truth: Vec<Pose3d> = (0..n)
        .map(|i| {
            let a = i as f64 * 0.05;
            let r_cw = SO3F64::exp(Vec3F64::new(0.0, 0.0, a)).matrix().transpose();
            let centre = Vec3F64::new(20.0 * a.cos(), 20.0 * a.sin(), 0.02 * i as f64);
            Pose3d::new(r_cw, -(r_cw * centre))
        })
        .collect();
    let edge = |a: usize, b: usize| PgoEdge::new(a, b, se3(&truth[b]) * se3(&truth[a]).inverse());
    let mut edges: Vec<PgoEdge> = (0..n - 1).map(|i| edge(i, i + 1)).collect();
    edges.extend(
        (LOOP_SPAN..n)
            .step_by(LOOP_STRIDE)
            .map(|i| edge(i - LOOP_SPAN, i)),
    );

    let mut init = vec![truth[0]];
    for i in 0..n - 1 {
        let k = i as f64;
        let drift = SE3F64::exp(
            Vec3F64::new(0.002 * (0.7 * k).sin(), 0.002, -0.001),
            Vec3F64::new(0.0005, -0.0003, 0.001 * (0.3 * k).cos()),
        );
        let t = drift * edges[i].t_ab_meas * se3(&init[i]);
        init.push(Pose3d::new(t.r.matrix(), t.t));
    }
    (init, edges)
}

fn bench_pgo(c: &mut Criterion) {
    let mut group = c.benchmark_group("pose_graph_optimize");
    group.sample_size(10);
    let params = PgoParams::default();
    for n in [100, 300, 1000] {
        let (poses, edges) = graph(n);
        if let Ok(r) = pose_graph_optimize(&poses, &edges, &[0], &params) {
            println!(
                "n={n} edges={} trials={} converged={} cost {:.3e} -> {:.3e}",
                edges.len(),
                r.iterations,
                r.converged,
                r.initial_cost,
                r.final_cost
            );
        }
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| pose_graph_optimize(black_box(&poses), &edges, &[0], &params).ok())
        });
    }
    group.finish();
}

criterion_group!(benches, bench_pgo);
criterion_main!(benches);
