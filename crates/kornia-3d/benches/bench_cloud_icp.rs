//! Three perpendicular patches. Run with RAYON_NUM_THREADS=1.
use criterion::{criterion_group, criterion_main, Criterion};
use kornia_3d::pointcloud::PointCloud;
use kornia_3d::registration::{icp_point_to_plane, icp_vanilla, ICPConvergenceCriteria};
use std::hint::black_box;

fn bench(c: &mut Criterion) {
    let rot = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let opts = ICPConvergenceCriteria {
        max_iterations: 30,
        tolerance: 1e-9,
    };
    for n in [16, 64] {
        let coord = |i| 0.25 + (i as f64 + 0.5) / n as f64;
        let mut points = Vec::new();
        for axis in 0..3 {
            for i in 0..n * n {
                let mut p = [0., coord(i / n), coord(i % n)];
                p.rotate_right(axis);
                points.push(p);
            }
        }
        let mut target = PointCloud::new(points, None, None);
        let moved = target
            .points()
            .iter()
            .map(|[x, y, z]| [x + 0.035, y - 0.021, z + 0.031]);
        let source = PointCloud::new(moved.collect(), None, None);
        let mut group = c.benchmark_group(format!("cloud/{}", source.len()));
        group.bench_function("normals", |b| {
            b.iter(|| {
                black_box(&mut target)
                    .estimate_normals(12)
                    .expect("valid patches")
            })
        });
        target.estimate_normals(12).expect("valid patches");
        let point = || {
            let (source, target) = black_box((&source, &target));
            icp_vanilla(source, target, rot, [0.; 3], opts.clone()).expect("fit")
        };
        let plane = || {
            let (source, target) = black_box((&source, &target));
            icp_point_to_plane(source, target, rot, [0.; 3], 1., opts.clone()).expect("fit")
        };
        group.bench_function("point", |b| b.iter(point));
        group.bench_function("plane", |b| b.iter(plane));
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
