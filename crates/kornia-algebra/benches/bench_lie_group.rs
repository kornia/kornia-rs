use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_algebra::{Vec3AF32, Vec3F64, SE3F32, SE3F64, SO3F32, SO3F64};
use nalgebra::{convert, Isometry3, Quaternion, RealField, Translation3, UnitQuaternion, Vector3};
use std::hint::black_box;

// Isometry3 provides composition and inverse. The two maps below add the
// translation coupling V(omega) and V(omega)^-1 to its quaternion maps.
/// Exponentiates a twist, applying the SO(3) left Jacobian to its translation.
fn isometry_exp<T: RealField + Copy, const PRESERVE_TINY_ROTATION: bool>(
    upsilon: Vector3<T>,
    omega: Vector3<T>,
) -> Isometry3<T> {
    let theta2 = omega.norm_squared();
    let (b, c) = if theta2 < convert(1e-2) {
        (
            convert::<_, T>(0.5) - theta2 * convert(1.0 / 24.0)
                + theta2 * theta2 * convert(1.0 / 720.0),
            convert::<_, T>(1.0 / 6.0) - theta2 * convert(1.0 / 120.0)
                + theta2 * theta2 * convert(1.0 / 5040.0),
        )
    } else {
        let theta = theta2.sqrt();
        let (sin, cos) = theta.sin_cos();
        ((T::one() - cos) / theta2, (theta - sin) / (theta2 * theta))
    };
    let cross = omega.cross(&upsilon);
    let translation = upsilon + cross * b + omega.cross(&cross) * c;
    let rotation = if PRESERVE_TINY_ROTATION {
        UnitQuaternion::from_scaled_axis_eps(omega, T::zero())
    } else {
        UnitQuaternion::from_scaled_axis(omega)
    };
    Isometry3::from_parts(Translation3::from(translation), rotation)
}

/// Returns the translation and rotation coordinates of the pose's principal twist.
fn isometry_log<T: RealField + Copy>(pose: &Isometry3<T>) -> (Vector3<T>, Vector3<T>) {
    let omega = pose.rotation.scaled_axis();
    let theta2 = omega.norm_squared();
    let c = if theta2 < convert(1e-2) {
        convert::<_, T>(1.0 / 12.0)
            + theta2 * convert(1.0 / 720.0)
            + theta2 * theta2 * convert(1.0 / 30240.0)
    } else {
        let half = theta2.sqrt() * convert(0.5);
        (T::one() - half / half.tan()) / theta2
    };
    let translation = pose.translation.vector;
    let cross = omega.cross(&translation);
    (
        translation - cross * convert::<_, T>(0.5) + omega.cross(&cross) * c,
        omega,
    )
}

/// Builds a unit quaternion from the already-normalized [x, y, z, w] fixture.
fn rotation_from_xyzw<T: RealField + Copy>([x, y, z, w]: [T; 4]) -> UnitQuaternion<T> {
    UnitQuaternion::new_unchecked(Quaternion::new(w, x, y, z))
}

/// Returns quaternion components followed by translation for equivalence checks.
fn pose_array<T: RealField + Copy>(pose: Isometry3<T>) -> [T; 7] {
    let [x, y, z, w] = pose.rotation.coords.into();
    let [tx, ty, tz] = pose.translation.vector.into();
    [x, y, z, w, tx, ty, tz]
}

// The two precisions use distinct Kornia types and the same workload.
macro_rules! lie_benchmarks {
    ($name:ident, $scalar:ty, $vec:ty, $so:ty, $se:ty, $epsilon:expr) => {
        /// Checks matching fixtures and times the SO(3) and SE(3) operations at one precision.
        fn $name(c: &mut Criterion) {
            let omega: [$scalar; 3] = [0.3, -0.4, 0.5];
            let upsilon = [0.8, 0.2, -0.3];
            let qa = [0.5, 0.5, 0.5, 0.5];
            let qb = [0.0, 0.0, -0.6, 0.8];
            let translation_a = [0.3, -0.5, 0.2];
            let translation_b = [-0.7, 0.2, 0.4];

            let kw = <$vec>::from_array(omega);
            let ku = <$vec>::from_array(upsilon);
            let nw = Vector3::from(omega);
            let nu = Vector3::from(upsilon);

            let kr_a = <$so>::from_array(qa);
            let kr_b = <$so>::from_array(qb);
            let nr_a = rotation_from_xyzw(qa);
            let nr_b = rotation_from_xyzw(qb);
            let kp_a = <$se>::new(kr_a, <$vec>::from_array(translation_a));
            let kp_b = <$se>::new(kr_b, <$vec>::from_array(translation_b));
            let np_a =
                Isometry3::from_parts(Translation3::from(Vector3::from(translation_a)), nr_a);
            let np_b =
                Isometry3::from_parts(Translation3::from(Vector3::from(translation_b)), nr_b);

            // These inputs keep the quaternion representatives on the same branch.
            // Check all pairs before Criterion enters a timed loop.
            /// Requires each component to match within the tolerance for this precision.
            fn assert_close<const N: usize>(lhs: [$scalar; N], rhs: [$scalar; N]) {
                for (a, b) in lhs.into_iter().zip(rhs) {
                    assert!((a - b).abs() <= $epsilon, "{a} differs from {b}");
                }
            }

            assert_close(
                <$so>::exp(kw).to_array(),
                UnitQuaternion::from_scaled_axis(nw).coords.into(),
            );
            assert_close(kr_a.log().to_array(), nr_a.scaled_axis().into());
            assert_close((kr_a * kr_b).to_array(), (nr_a * nr_b).coords.into());
            assert_close(kr_a.inverse().to_array(), nr_a.inverse().coords.into());
            assert_close(
                <$se>::exp(ku, kw).to_array(),
                pose_array(isometry_exp::<_, false>(nu, nw)),
            );
            let (ku_log, kw_log) = kp_a.log();
            let (nu_log, nw_log) = isometry_log(&np_a);
            assert_close(ku_log.to_array(), nu_log.into());
            assert_close(kw_log.to_array(), nw_log.into());
            assert_close((kp_a * kp_b).to_array(), pose_array(np_a * np_b));
            assert_close(kp_a.inverse().to_array(), pose_array(np_a.inverse()));

            // This norm (~7e-11) is below both SO(3) exp cutoffs.
            const SMALL_SCALE: $scalar = 1e-10;
            let small_omega = omega.map(|x| x * SMALL_SCALE);
            let small_kw = <$vec>::from_array(small_omega);
            let small_nw = Vector3::from(small_omega);
            let [x, y, z] = small_omega.map(|v| 0.5 * v);
            // The scalar component rounds to 1 at both precisions.
            let small_q = [x, y, z, 1.0];
            let small_kr = <$so>::from_array(small_q);
            let small_nr = rotation_from_xyzw(small_q);
            let small_kp = <$se>::new(small_kr, <$vec>::from_array(translation_a));
            let small_np =
                Isometry3::from_parts(Translation3::from(Vector3::from(translation_a)), small_nr);

            // Compare rotation components at the original scale so an erroneous
            // identity quaternion or zero tangent would fail the check.
            let check_small_rotation = |[x, y, z, w]: [$scalar; 4]| {
                assert_close(
                    [x / SMALL_SCALE, y / SMALL_SCALE, z / SMALL_SCALE],
                    omega.map(|v| 0.5 * v),
                );
                assert_eq!(w, 1.0);
            };
            let check_small_tangent = |tangent: [$scalar; 3]| {
                assert_close(tangent.map(|v| v / SMALL_SCALE), omega);
            };
            check_small_rotation(<$so>::exp(small_kw).to_array());
            // The default nalgebra f32 epsilon would snap this angle to identity.
            check_small_rotation(
                UnitQuaternion::from_scaled_axis_eps(small_nw, 0.0)
                    .coords
                    .into(),
            );
            check_small_tangent(small_kr.log().to_array());
            check_small_tangent(small_nr.scaled_axis().into());

            let small_k_exp = <$se>::exp(ku, small_kw).to_array();
            let small_n_exp = pose_array(isometry_exp::<_, true>(nu, small_nw));
            let [kx, ky, kz, scalar_k, tx, ty, tz] = small_k_exp;
            let [nx, ny, nz, scalar_n, sx, sy, sz] = small_n_exp;
            check_small_rotation([kx, ky, kz, scalar_k]);
            check_small_rotation([nx, ny, nz, scalar_n]);
            assert_close([tx, ty, tz], [sx, sy, sz]);
            let (small_ku_log, small_kw_log) = small_kp.log();
            let (small_nu_log, small_nw_log) = isometry_log(&small_np);
            assert_close(small_ku_log.to_array(), small_nu_log.into());
            check_small_tangent(small_kw_log.to_array());
            check_small_tangent(small_nw_log.into());

            let mut so3 = c.benchmark_group(concat!("so3/", stringify!($scalar)));
            so3.bench_function(BenchmarkId::new("exp", "kornia"), |b| {
                b.iter(|| black_box(<$so>::exp(black_box(kw))))
            });
            so3.bench_function(BenchmarkId::new("exp", "nalgebra"), |b| {
                b.iter(|| black_box(UnitQuaternion::from_scaled_axis(black_box(nw))))
            });
            so3.bench_function(BenchmarkId::new("log", "kornia"), |b| {
                b.iter(|| black_box(black_box(&kr_a).log()))
            });
            so3.bench_function(BenchmarkId::new("log", "nalgebra"), |b| {
                b.iter(|| black_box(black_box(&nr_a).scaled_axis()))
            });
            so3.bench_function(BenchmarkId::new("compose", "kornia"), |b| {
                b.iter(|| black_box(black_box(kr_a) * black_box(kr_b)))
            });
            so3.bench_function(BenchmarkId::new("compose", "nalgebra"), |b| {
                b.iter(|| black_box(black_box(nr_a) * black_box(nr_b)))
            });
            so3.bench_function(BenchmarkId::new("inverse", "kornia"), |b| {
                b.iter(|| black_box(black_box(&kr_a).inverse()))
            });
            so3.bench_function(BenchmarkId::new("inverse", "nalgebra"), |b| {
                b.iter(|| black_box(black_box(&nr_a).inverse()))
            });
            so3.bench_function(BenchmarkId::new("exp_small", "kornia"), |b| {
                b.iter(|| black_box(<$so>::exp(black_box(small_kw))))
            });
            so3.bench_function(BenchmarkId::new("exp_small", "nalgebra"), |b| {
                b.iter(|| {
                    black_box(UnitQuaternion::from_scaled_axis_eps(
                        black_box(small_nw),
                        0.0,
                    ))
                })
            });
            so3.bench_function(BenchmarkId::new("log_small", "kornia"), |b| {
                b.iter(|| black_box(black_box(&small_kr).log()))
            });
            so3.bench_function(BenchmarkId::new("log_small", "nalgebra"), |b| {
                b.iter(|| black_box(black_box(&small_nr).scaled_axis()))
            });
            so3.finish();

            let mut se3 = c.benchmark_group(concat!("se3/", stringify!($scalar)));
            se3.bench_function(BenchmarkId::new("exp", "kornia"), |b| {
                b.iter(|| black_box(<$se>::exp(black_box(ku), black_box(kw))))
            });
            se3.bench_function(BenchmarkId::new("exp", "nalgebra_reference"), |b| {
                b.iter(|| black_box(isometry_exp::<_, false>(black_box(nu), black_box(nw))))
            });
            se3.bench_function(BenchmarkId::new("log", "kornia"), |b| {
                b.iter(|| black_box(black_box(&kp_a).log()))
            });
            se3.bench_function(BenchmarkId::new("log", "nalgebra_reference"), |b| {
                b.iter(|| black_box(isometry_log(black_box(&np_a))))
            });
            se3.bench_function(BenchmarkId::new("compose", "kornia"), |b| {
                b.iter(|| black_box(black_box(kp_a) * black_box(kp_b)))
            });
            se3.bench_function(BenchmarkId::new("compose", "nalgebra"), |b| {
                b.iter(|| black_box(black_box(np_a) * black_box(np_b)))
            });
            se3.bench_function(BenchmarkId::new("inverse", "kornia"), |b| {
                b.iter(|| black_box(black_box(&kp_a).inverse()))
            });
            se3.bench_function(BenchmarkId::new("inverse", "nalgebra"), |b| {
                b.iter(|| black_box(black_box(&np_a).inverse()))
            });
            se3.bench_function(BenchmarkId::new("exp_small", "kornia"), |b| {
                b.iter(|| black_box(<$se>::exp(black_box(ku), black_box(small_kw))))
            });
            se3.bench_function(BenchmarkId::new("exp_small", "nalgebra_reference"), |b| {
                b.iter(|| black_box(isometry_exp::<_, true>(black_box(nu), black_box(small_nw))))
            });
            se3.bench_function(BenchmarkId::new("log_small", "kornia"), |b| {
                b.iter(|| black_box(black_box(&small_kp).log()))
            });
            se3.bench_function(BenchmarkId::new("log_small", "nalgebra_reference"), |b| {
                b.iter(|| black_box(isometry_log(black_box(&small_np))))
            });
            se3.finish();
        }
    };
}

lie_benchmarks!(bench_f32, f32, Vec3AF32, SO3F32, SE3F32, 2e-6);
lie_benchmarks!(bench_f64, f64, Vec3F64, SO3F64, SE3F64, 1e-12);
criterion_group!(benches, bench_f32, bench_f64);
criterion_main!(benches);
