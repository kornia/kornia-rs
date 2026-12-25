use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kornia_algebra::{linalg::svd, Mat3F32, Mat3F64, Vec3F32, Vec3F64, SO3F64};
use std::hint::black_box;

const DENSE_BATCH_LEN: usize = 1024;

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
    (0..DENSE_BATCH_LEN)
        .map(|_| core::array::from_fn(|_| next()))
        .collect()
}

// Validate the actual factors outside Criterion's timed loops. Kornia can
// return off-diagonal entries in S, while Faer returns a diagonal factor.
macro_rules! verify_svd_pair {
    ($name:ident, $scalar:ty, $mat:ty, $svd:path, $k_tol:expr, $f_tol:expr) => {
        /// Checks that both decompositions reconstruct the same fixture and returns their maximum errors.
        fn $name(k: &$mat, f: &faer::Mat<$scalar>) -> [$scalar; 3] {
            let k_svd = $svd(k);
            let k_reconstructed = (*k_svd.u() * *k_svd.s() * k_svd.v().transpose()).to_cols_array();
            let k_input = k.to_cols_array();
            let k_s = k_svd.s().to_cols_array();
            let f_svd = f
                .svd()
                .expect("Faer must converge on the benchmark fixtures");
            let (u, s, v) = (f_svd.U(), f_svd.S().column_vector(), f_svd.V());

            let mut max = [0.0 as $scalar; 3];
            for col in 0..3 {
                for row in 0..3 {
                    let index = 3 * col + row;
                    assert_eq!(k_input[index], f[(row, col)]);
                    let k_error = (k_reconstructed[index] - k_input[index]).abs();
                    let f_reconstructed: $scalar =
                        (0..3).map(|i| u[(row, i)] * s[i] * v[(col, i)]).sum();
                    let f_error = (f_reconstructed - f[(row, col)]).abs();
                    assert!(k_error <= $k_tol, "Kornia reconstruction error {k_error:e}");
                    assert!(f_error <= $f_tol, "Faer reconstruction error {f_error:e}");
                    max[0] = max[0].max(k_error);
                    max[1] = max[1].max(f_error);
                    if row != col {
                        max[2] = max[2].max(k_s[index].abs());
                    }
                }
            }
            max
        }
    };
}

verify_svd_pair!(verify_f32, f32, Mat3F32, svd::svd3_f32, 5e-5, 1e-5);
verify_svd_pair!(verify_f64, f64, Mat3F64, svd::svd3_f64, 1e-10, 1e-12);

/// Times full f32 decompositions on a diagonal fixture and a shared dense batch.
fn bench_svd3(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd3");
    let diagonal: [f32; 3] = [1.0, 2.0, 3.0];
    let a1 = Mat3F32::from_diagonal(Vec3F32::from_array(diagonal));
    let a2 = faer::Mat::from_fn(
        3,
        3,
        |row, col| if row == col { diagonal[row] } else { 0.0 },
    );

    let inputs: Vec<[f32; 9]> = dense_batch()
        .into_iter()
        .map(|m| m.map(|x| x as f32))
        .collect();
    let dense: Vec<_> = inputs.iter().map(Mat3F32::from_cols_array).collect();
    let dense_faer: Vec<_> = inputs
        .iter()
        .map(|m| faer::Mat::from_fn(3, 3, |row, col| m[3 * col + row]))
        .collect();

    faer::set_global_parallelism(faer::Par::Seq);
    let diagonal_quality = verify_f32(&a1, &a2);
    let mut dense_quality = [0.0_f32; 3];
    for (k, f) in dense.iter().zip(&dense_faer) {
        for (maximum, error) in dense_quality.iter_mut().zip(verify_f32(k, f)) {
            *maximum = maximum.max(error);
        }
    }
    eprintln!(
        "f32 max absolute [Kornia residual, Faer residual, Kornia off-diagonal S], Faer {:?}: diagonal {diagonal_quality:?}, dense {dense_quality:?}",
        faer::get_global_parallelism(),
    );

    group.bench_function(BenchmarkId::new("svd3", ""), |b| {
        b.iter(|| black_box(svd::svd3_f32(black_box(&a1))))
    });

    group.bench_function(BenchmarkId::new("svd3_faer", ""), |b| {
        b.iter(|| {
            let _ = black_box(black_box(&a2).svd());
        })
    });

    group.throughput(Throughput::Elements(DENSE_BATCH_LEN as u64));
    group.bench_function(BenchmarkId::new("svd3_dense", DENSE_BATCH_LEN), |b| {
        b.iter(|| {
            for m in &dense {
                black_box(svd::svd3_f32(black_box(m)));
            }
        })
    });

    group.bench_function(BenchmarkId::new("svd3_faer_dense", DENSE_BATCH_LEN), |b| {
        b.iter(|| {
            for m in &dense_faer {
                let _ = black_box(black_box(m).svd());
            }
        })
    });
}

/// Times full f64 decompositions on a diagonal fixture and a shared dense batch.
fn bench_svd3_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd3_f64");
    let diagonal: [f64; 3] = [1.0, 2.0, 3.0];
    let a1 = Mat3F64::from_diagonal(Vec3F64::from_array(diagonal));
    let a2 = faer::Mat::from_fn(
        3,
        3,
        |row, col| if row == col { diagonal[row] } else { 0.0 },
    );

    let inputs = dense_batch();
    let dense: Vec<_> = inputs.iter().map(Mat3F64::from_cols_array).collect();
    let dense_faer: Vec<_> = inputs
        .iter()
        .map(|m| faer::Mat::from_fn(3, 3, |row, col| m[3 * col + row]))
        .collect();

    faer::set_global_parallelism(faer::Par::Seq);
    let diagonal_quality = verify_f64(&a1, &a2);
    let mut dense_quality = [0.0_f64; 3];
    for (k, f) in dense.iter().zip(&dense_faer) {
        for (maximum, error) in dense_quality.iter_mut().zip(verify_f64(k, f)) {
            *maximum = maximum.max(error);
        }
    }
    eprintln!(
        "f64 max absolute [Kornia residual, Faer residual, Kornia off-diagonal S], Faer {:?}: diagonal {diagonal_quality:?}, dense {dense_quality:?}",
        faer::get_global_parallelism(),
    );

    group.bench_function(BenchmarkId::new("svd3", ""), |b| {
        b.iter(|| black_box(svd::svd3_f64(black_box(&a1))))
    });

    group.bench_function(BenchmarkId::new("svd3_faer", ""), |b| {
        b.iter(|| {
            let _ = black_box(black_box(&a2).svd());
        })
    });

    group.throughput(Throughput::Elements(DENSE_BATCH_LEN as u64));
    group.bench_function(BenchmarkId::new("svd3_dense", DENSE_BATCH_LEN), |b| {
        b.iter(|| {
            for m in &dense {
                black_box(svd::svd3_f64(black_box(m)));
            }
        })
    });

    group.bench_function(BenchmarkId::new("svd3_faer_dense", DENSE_BATCH_LEN), |b| {
        b.iter(|| {
            for m in &dense_faer {
                let _ = black_box(black_box(m).svd());
            }
        })
    });
}

/// Measures rotation projection and raw SVD separately on a slightly non-orthogonal matrix.
fn bench_nearest_rotation(c: &mut Criterion) {
    let mut group = c.benchmark_group("nearest_rotation");
    // Use the same slightly non-orthogonal matrix for projection and raw decomposition.
    let m = Mat3F64::from_cols(
        Vec3F64::new(0.36, 0.48, -0.8),
        Vec3F64::new(-0.8, 0.61, 0.0),
        Vec3F64::new(0.48, 0.64, 0.6),
    );

    group.bench_function(BenchmarkId::new("nearest_rotation", ""), |b| {
        b.iter(|| black_box(black_box(m).nearest_rotation()))
    });
    // The f32 version: the f64 path on the exact copy, rounded back.
    let m32 = m.as_mat3af32();
    group.bench_function(BenchmarkId::new("nearest_rotation_f32", ""), |b| {
        b.iter(|| black_box(black_box(m32).nearest_rotation()))
    });
    // `umeyama`'s current f32 step: nalgebra's f32 SVD and the reflection fix.
    let m32_na = nalgebra::Matrix3::<f32>::from_column_slice(&m32.to_cols_array());
    group.bench_function(BenchmarkId::new("nalgebra_svd_f32", ""), |b| {
        b.iter(|| {
            let svd = nalgebra::SVD::new(black_box(m32_na), true, true);
            let (Some(mut u), Some(v_t)) = (svd.u, svd.v_t) else {
                return None;
            };
            if u.determinant() * v_t.determinant() < 0.0 {
                u.column_mut(2).scale_mut(-1.0);
            }
            Some(black_box(u * v_t))
        })
    });

    group.finish();

    // Raw decomposition is a separate workload from nearest-rotation projection.
    c.bench_function("svd3_f64_on_noisy_rotation", |b| {
        b.iter(|| black_box(svd::svd3_f64(black_box(&m))))
    });
}

/// Measures rotation validation and conversion paths on exact and drifted inputs.
fn bench_checked_rotation(c: &mut Criterion) {
    let mut group = c.benchmark_group("checked_rotation");
    // An exact rotation takes the no-SVD path; a slightly scaled one is projected first.
    let exact = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
    let drifted = exact * 1.0002;

    group.bench_function(BenchmarkId::new("from_matrix_exact", ""), |b| {
        b.iter(|| black_box(SO3F64::from_matrix(black_box(&exact))))
    });
    group.bench_function(BenchmarkId::new("is_rotation", ""), |b| {
        b.iter(|| black_box(black_box(exact).is_rotation(1e-12)))
    });
    group.bench_function(BenchmarkId::new("try_from_matrix_exact", ""), |b| {
        b.iter(|| black_box(SO3F64::try_from_matrix(black_box(&exact), 1e-12)))
    });
    group.bench_function(BenchmarkId::new("try_from_matrix_drifted", ""), |b| {
        b.iter(|| black_box(SO3F64::try_from_matrix(black_box(&drifted), 1e-3)))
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
