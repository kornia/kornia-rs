use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use faer::mat;
use kornia_algebra::{linalg::svd, Mat3F32, Mat3F64, Vec3F32, Vec3F64, SO3F64};

/// Dense input: the diagonal matrices below need no Jacobi rotation. The cost
/// depends on how many sweeps each input takes, so use a fixed seeded batch of
/// random matrices (entries in [-1, 1]) instead of one matrix.
fn dense_batch() -> Vec<[f64; 9]> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..1024)
        .map(|_| core::array::from_fn(|_| next()))
        .collect()
}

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

    let dense: Vec<Mat3F32> = dense_batch()
        .iter()
        .map(|m| Mat3F32::from_cols_array(&m.map(|x| x as f32)))
        .collect();

    group.bench_function(BenchmarkId::new("svd3_dense", "1024"), |b| {
        b.iter(|| {
            for m in &dense {
                std::hint::black_box(svd::svd3_f32(std::hint::black_box(m)));
            }
        })
    });

    let dense_faer: Vec<faer::Mat<f32>> = dense
        .iter()
        .map(|m| {
            let m = m.to_cols_array();
            faer::Mat::from_fn(3, 3, |i, j| m[3 * j + i])
        })
        .collect();

    group.bench_function(BenchmarkId::new("svd3_faer_dense", "1024"), |b| {
        b.iter(|| {
            for m in &dense_faer {
                let _ = std::hint::black_box(std::hint::black_box(m).svd());
            }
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

    let dense: Vec<Mat3F64> = dense_batch().iter().map(Mat3F64::from_cols_array).collect();
    let dense_faer: Vec<faer::Mat<f64>> = dense
        .iter()
        .map(|m| faer::Mat::from_fn(3, 3, |i, j| m.col(j)[i]))
        .collect();

    group.bench_function(BenchmarkId::new("svd3_dense", "1024"), |b| {
        b.iter(|| {
            for m in &dense {
                std::hint::black_box(svd::svd3_f64(std::hint::black_box(m)));
            }
        })
    });

    group.bench_function(BenchmarkId::new("svd3_faer_dense", "1024"), |b| {
        b.iter(|| {
            for m in &dense_faer {
                let _ = std::hint::black_box(std::hint::black_box(m).svd());
            }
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

fn bench_checked_rotation(c: &mut Criterion) {
    let mut group = c.benchmark_group("checked_rotation");
    // An exact rotation takes the no-SVD path; a slightly scaled one is projected first.
    let exact = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
    let drifted = exact * 1.0002;

    group.bench_function(BenchmarkId::new("from_matrix", ""), |b| {
        b.iter(|| std::hint::black_box(SO3F64::from_matrix(std::hint::black_box(&exact))))
    });
    group.bench_function(BenchmarkId::new("is_rotation", ""), |b| {
        b.iter(|| std::hint::black_box(std::hint::black_box(exact).is_rotation(1e-12)))
    });
    group.bench_function(BenchmarkId::new("try_from_matrix_exact", ""), |b| {
        b.iter(|| {
            std::hint::black_box(SO3F64::try_from_matrix(std::hint::black_box(&exact), 1e-12))
        })
    });
    group.bench_function(BenchmarkId::new("try_from_matrix_drifted", ""), |b| {
        b.iter(|| {
            std::hint::black_box(SO3F64::try_from_matrix(
                std::hint::black_box(&drifted),
                1e-3,
            ))
        })
    });
}

criterion_group!(
    benches,
    bench_svd3,
    bench_svd3_f64,
    bench_nearest_rotation,
    bench_checked_rotation
);
criterion_main!(benches);
