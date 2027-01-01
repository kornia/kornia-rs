//! Batch camera calls: a loop over `project` / `unproject` against
//! `project_batch_par` / `unproject_batch_par`, for the pinhole and fisheye
//! models, at several batch sizes and rayon pool sizes (1, 2, 4 and all
//! cores), to find the batch size where the parallel call starts to pay.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_3d::camera::{CameraModel, FisheyeCamera, PinholeCamera};
use kornia_algebra::{Vec2F64, Vec3F64};
use std::hint::black_box;

const SIZES: [usize; 5] = [100, 1_000, 10_000, 100_000, 1_000_000];

fn points(n: usize) -> Vec<Vec3F64> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| Vec3F64::new(rnd() - 0.5, rnd() - 0.5, 1.0 + rnd() * 4.0))
        .collect()
}

fn pool_sizes() -> Vec<usize> {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut sizes: Vec<usize> = [1, 2, 4].into_iter().filter(|&t| t < all).collect();
    sizes.push(all);
    sizes
}

fn bench_model<C: CameraModel + Sync>(c: &mut Criterion, name: &str, camera: &C) {
    let all_points = points(*SIZES.last().unwrap_or(&0));
    let all_pixels: Vec<Vec2F64> = all_points
        .iter()
        .map(|p| camera.project(p).unwrap_or_default())
        .collect();
    let pools: Vec<_> = pool_sizes()
        .into_iter()
        .filter_map(|t| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .ok()?;
            Some((t, pool))
        })
        .collect();

    for n in SIZES {
        let (pts, pix) = (&all_points[..n], &all_pixels[..n]);
        let mut out_pix = vec![None; n];
        let mut out_ray = vec![None; n];

        let mut group = c.benchmark_group(format!("{name}/project"));
        group.sample_size(if n >= 100_000 { 20 } else { 50 });
        group.bench_with_input(BenchmarkId::new("loop", n), &n, |b, _| {
            b.iter(|| {
                for (o, p) in out_pix.iter_mut().zip(pts) {
                    *o = camera.project(black_box(p));
                }
                black_box(&out_pix);
            })
        });
        for (t, pool) in &pools {
            group.bench_with_input(BenchmarkId::new(format!("par_{t}t"), n), &n, |b, _| {
                pool.install(|| {
                    b.iter(|| {
                        camera
                            .project_batch_par(black_box(pts), &mut out_pix)
                            .unwrap();
                        black_box(&out_pix);
                    })
                })
            });
        }
        group.bench_with_input(BenchmarkId::new("par_global", n), &n, |b, _| {
            b.iter(|| {
                camera
                    .project_batch_par(black_box(pts), &mut out_pix)
                    .unwrap();
                black_box(&out_pix);
            })
        });
        group.finish();

        let mut group = c.benchmark_group(format!("{name}/unproject"));
        group.sample_size(if n >= 100_000 { 10 } else { 50 });
        group.bench_with_input(BenchmarkId::new("loop", n), &n, |b, _| {
            b.iter(|| {
                for (o, p) in out_ray.iter_mut().zip(pix) {
                    *o = camera.unproject(black_box(p));
                }
                black_box(&out_ray);
            })
        });
        for (t, pool) in &pools {
            group.bench_with_input(BenchmarkId::new(format!("par_{t}t"), n), &n, |b, _| {
                pool.install(|| {
                    b.iter(|| {
                        camera
                            .unproject_batch_par(black_box(pix), &mut out_ray)
                            .unwrap();
                        black_box(&out_ray);
                    })
                })
            });
        }
        group.bench_with_input(BenchmarkId::new("par_global", n), &n, |b, _| {
            b.iter(|| {
                camera
                    .unproject_batch_par(black_box(pix), &mut out_ray)
                    .unwrap();
                black_box(&out_ray);
            })
        });
        group.finish();
    }
}

fn bench_camera(c: &mut Criterion) {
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
    bench_model(c, "pinhole", &pinhole);
    bench_model(c, "fisheye", &fisheye);
}

criterion_group!(benches, bench_camera);
criterion_main!(benches);
