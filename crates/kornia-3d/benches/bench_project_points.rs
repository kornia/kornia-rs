use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kornia_3d::camera::{project_points, FisheyeCamera, PinholeCamera};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use std::hint::black_box;

fn make_points(n: usize) -> Vec<Vec3F64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            let x = ((t * 0.618_033_988_75).fract() - 0.5) * 4.0;
            let y = ((t * 0.381_966_011_25).fract() - 0.5) * 4.0;
            let z = 1.0 + (t * 0.271_828_182_84).fract() * 9.0;
            Vec3F64::new(x, y, z)
        })
        .collect()
}

fn bench_project_points(c: &mut Criterion) {
    let pinhole = PinholeCamera {
        fx: 458.654,
        fy: 457.296,
        cx: 367.215,
        cy: 248.375,
        k1: -0.28340811,
        k2: 0.07395907,
        p1: 0.00019359,
        p2: 1.76187114e-05,
    };
    let fisheye = FisheyeCamera {
        fx: 461.64,
        fy: 459.72,
        cx: 732.95,
        cy: 720.54,
        k1: 0.0344,
        k2: -0.0216,
        k3: 0.0031,
        k4: -0.0005,
    };
    let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0.1, -0.2, 0.5));

    let mut group = c.benchmark_group("camera/project_points");
    for n in [1_000usize, 100_000usize] {
        let points = make_points(n);
        let mut dst: Vec<Option<Vec2F64>> = vec![None; n];
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("pinhole", n), &n, |b, _| {
            b.iter(|| {
                project_points(
                    black_box(&pinhole),
                    black_box(&pose),
                    black_box(&points),
                    black_box(&mut dst),
                )
                .unwrap();
            });
        });

        group.bench_with_input(BenchmarkId::new("fisheye", n), &n, |b, _| {
            b.iter(|| {
                project_points(
                    black_box(&fisheye),
                    black_box(&pose),
                    black_box(&points),
                    black_box(&mut dst),
                )
                .unwrap();
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_project_points);
criterion_main!(benches);
