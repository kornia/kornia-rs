use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use faer::mat;
use kornia_algebra::{linalg::svd, Mat3F32, Mat3F64, Vec3AF32, Vec3F32, Vec3F64, SO3F32, SO3F64};
use std::hint::black_box;

fn bench_svd3(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd3");
    let a1 = Mat3F32::from_cols(
        Vec3F32::new(1.0, 0.0, 0.0),
        Vec3F32::new(0.0, 2.0, 0.0),
        Vec3F32::new(0.0, 0.0, 3.0),
    );

    let a2 = mat![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];

    group.bench_function(BenchmarkId::new("svd3", ""), |b| {
        b.iter(|| {
            svd::svd3_f32(&a1);
            std::hint::black_box(());
        })
    });

    group.bench_function(BenchmarkId::new("svd3_faer", ""), |b| {
        b.iter(|| {
            let _ = std::hint::black_box(a2.svd());
        })
    });
}

fn bench_svd3_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd3_f64");
    let a1 = Mat3F64::from_cols(
        Vec3F64::new(1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 2.0, 0.0),
        Vec3F64::new(0.0, 0.0, 3.0),
    );

    let a2 = mat![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];

    group.bench_function(BenchmarkId::new("svd3", ""), |b| {
        b.iter(|| {
            svd::svd3_f64(&a1);
            std::hint::black_box(());
        })
    });

    group.bench_function(BenchmarkId::new("svd3_faer", ""), |b| {
        b.iter(|| {
            let _ = std::hint::black_box(a2.svd());
        })
    });
}

fn bench_nearest_rotation(c: &mut Criterion) {
    let mut group = c.benchmark_group("nearest_rotation");
    // A rotation with a little noise, as `Pose3d::orthonormalized` gets.
    let m = Mat3F64::from_cols(
        Vec3F64::new(0.36, 0.48, -0.8),
        Vec3F64::new(-0.8, 0.61, 0.0),
        Vec3F64::new(0.48, 0.64, 0.6),
    );

    group.bench_function(BenchmarkId::new("nearest_rotation", ""), |b| {
        b.iter(|| std::hint::black_box(std::hint::black_box(m).nearest_rotation()))
    });

    group.bench_function(BenchmarkId::new("svd3_f64", ""), |b| {
        b.iter(|| std::hint::black_box(svd::svd3_f64(std::hint::black_box(&m))))
    });
}

fn bench_so3_jacobian_inverse(c: &mut Criterion) {
    let mut group = c.benchmark_group("so3_jacobian_inverse");
    // `small` takes the Taylor branch in f32 and f64; `near_pi` is where |J⁻¹| is largest.
    let tangents = [
        ("small", Vec3F64::new(1e-3, -2e-3, 4e-3)),
        ("mid", Vec3F64::new(0.3, -0.5, 0.8)),
        ("near_pi", Vec3F64::new(1.1, -1.9, 2.2)),
    ];
    for (name, v) in tangents {
        let v32 = Vec3AF32::new(v.x as f32, v.y as f32, v.z as f32);
        group.bench_function(BenchmarkId::new("closed_form_f64", name), |b| {
            b.iter(|| SO3F64::right_jacobian_inverse(black_box(v)))
        });
        group.bench_function(BenchmarkId::new("inverse_of_forward_f64", name), |b| {
            b.iter(|| SO3F64::right_jacobian(black_box(v)).inverse())
        });
        group.bench_function(BenchmarkId::new("closed_form_f32", name), |b| {
            b.iter(|| SO3F32::right_jacobian_inverse(black_box(v32)))
        });
        group.bench_function(BenchmarkId::new("inverse_of_forward_f32", name), |b| {
            b.iter(|| SO3F32::right_jacobian(black_box(v32)).inverse())
        });
    }
}

criterion_group!(
    benches,
    bench_svd3,
    bench_svd3_f64,
    bench_nearest_rotation,
    bench_so3_jacobian_inverse
);
criterion_main!(benches);
