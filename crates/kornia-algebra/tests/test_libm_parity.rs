//! Parity tests comparing `kornia-algebra` Lie group `exp`/`log` round-trips
//! against explicit `libm` scalar math (`libm::*`).
//!
//! ## Why `libm` is called directly here
//!
//! In `crates/kornia-algebra/Cargo.toml`, `[dev-dependencies]` (`criterion`,
//! `faer`) pull in `num-traits/std` and `std` during `cargo test` even when
//! `--no-default-features` is passed (`cargo tree --offline -p kornia-algebra
//! --no-default-features -i num-traits -e features`). Because Cargo unifies
//! dependency features across `[dependencies]` and `[dev-dependencies]` for test
//! targets, `num_traits::Float` inside `cargo test` dispatches to `std` rather
//! than `libm`.
//!
//! In an actual `#![no_std]` downstream build without dev-dependencies,
//! `num-traits` resolves to its `libm` backend (`libm::{sinf, cosf, sqrtf,
//! atan2f, acosf, fabsf}` for `f32` and `libm::{sin, cos, sqrt, atan2, acos,
//! fabs}` for `f64`). Computing the same Lie group `exp`/`log` formulas via
//! `libm` directly guarantees the `libm` scalar kernels are executed and checks
//! parity with `kornia-algebra`'s `std`-backed path across small-angle,
//! general, and near-pi regimes.

use core::f32::consts::PI as PI_F32;
use core::f64::consts::PI as PI_F64;
use kornia_algebra::{
    Mat3AF32, Mat3F64, QuatF32, QuatF64, Vec2F32, Vec3AF32, Vec3F64, SE3F32, SE3F64, SO2F32,
    SO3F32, SO3F64,
};

const F32_PARITY_TOL: f32 = 1.0e-6;
const F32_ROUNDTRIP_TOL: f32 = 5.0e-6;
const F64_PARITY_TOL: f64 = 1.0e-12;
const F64_ROUNDTRIP_TOL: f64 = 1.0e-12;

const SMALL_ANGLE_F32: f32 = 1.0e-8;
const SMALL_ANGLE_F64: f64 = 1.0e-10;
const JACOBIAN_TAYLOR_THRESHOLD_F32: f32 = 1.0e-2;
const SERIES_THETA2_F64: f64 = 1.0e-4;

fn assert_vec3af32_close(actual: Vec3AF32, expected: Vec3AF32, tol: f32, ctx: &str) {
    let err = (actual - expected).length();
    assert!(
        err <= tol,
        "{ctx}: expected {expected:?}, got {actual:?}, ||diff||={err} > {tol}"
    );
}

fn assert_vec3f64_close(actual: Vec3F64, expected: Vec3F64, tol: f64, ctx: &str) {
    let err = (actual - expected).length();
    assert!(
        err <= tol,
        "{ctx}: expected {expected:?}, got {actual:?}, ||diff||={err} > {tol}"
    );
}

fn libm_so2_f32_exp(theta: f32) -> SO2F32 {
    SO2F32::new(Vec2F32::new(libm::cosf(theta), libm::sinf(theta)))
}

fn libm_so2_f32_log(so2: SO2F32) -> f32 {
    libm::atan2f(so2.z.y, so2.z.x)
}

fn libm_so3_f32_exp(v: Vec3AF32) -> SO3F32 {
    let theta_sq = v.dot(v);
    let theta = libm::sqrtf(theta_sq);
    let theta_half = 0.5 * theta;

    let (w, b) = if theta < SMALL_ANGLE_F32 {
        (1.0 - theta_sq / 8.0, 0.5 - theta_sq / 48.0)
    } else {
        (libm::cosf(theta_half), libm::sinf(theta_half) / theta)
    };

    let xyz = b * v;
    SO3F32::new(QuatF32::from_xyzw(xyz.x, xyz.y, xyz.z, w))
}

fn libm_so3_f32_log(so3: SO3F32) -> Vec3AF32 {
    let mut w = so3.q.w;
    let mut vec = Vec3AF32::new(so3.q.x, so3.q.y, so3.q.z);
    if w < 0.0 {
        w = -w;
        vec = -vec;
    }

    let theta_sq = vec.dot(vec);
    let theta = libm::sqrtf(theta_sq);
    if theta > SMALL_ANGLE_F32 {
        let half_theta = libm::atan2f(theta, w);
        vec * (2.0 * half_theta / theta)
    } else {
        vec * (2.0 / w)
    }
}

fn libm_so3_f32_jacobian_coeffs(theta2: f32) -> (f32, f32) {
    if theta2 < JACOBIAN_TAYLOR_THRESHOLD_F32 {
        let theta4 = theta2 * theta2;
        (
            0.5 - theta2 / 24.0 + theta4 / 720.0,
            (1.0 / 6.0) - theta2 / 120.0 + theta4 / 5040.0,
        )
    } else {
        let theta = libm::sqrtf(theta2);
        (
            (1.0 - libm::cosf(theta)) / theta2,
            (theta - libm::sinf(theta)) / (theta2 * theta),
        )
    }
}

fn libm_so3_f32_left_jacobian(v: Vec3AF32) -> Mat3AF32 {
    let skew = SO3F32::hat(v);
    let (a, b) = libm_so3_f32_jacobian_coeffs(v.dot(v));
    Mat3AF32::IDENTITY + a * skew + b * (skew * skew)
}

fn libm_se3_f32_exp(upsilon: Vec3AF32, omega: Vec3AF32) -> SE3F32 {
    SE3F32::new(
        libm_so3_f32_exp(omega),
        libm_so3_f32_left_jacobian(omega) * upsilon,
    )
}

fn libm_se3_f32_log(se3: SE3F32) -> (Vec3AF32, Vec3AF32) {
    let omega = libm_so3_f32_log(se3.r);
    let theta2 = omega.dot(omega);
    let c = if theta2 < JACOBIAN_TAYLOR_THRESHOLD_F32 {
        let (u, v) = libm_so3_f32_jacobian_coeffs(theta2);
        (0.5 * u - v) / (1.0 - theta2 * v)
    } else {
        let half = 0.5 * libm::sqrtf(theta2);
        (1.0 - half * libm::cosf(half) / libm::sinf(half)) / theta2
    };
    let omega_hat = SO3F32::hat(omega);
    let mat_v_inv = Mat3AF32::IDENTITY - 0.5 * omega_hat + c * (omega_hat * omega_hat);
    (mat_v_inv * se3.t, omega)
}

fn libm_so3_f64_exp(v: Vec3F64) -> SO3F64 {
    let theta_sq = v.dot(v);
    let theta = libm::sqrt(theta_sq);
    let theta_half = 0.5 * theta;

    let (w, b) = if theta < SMALL_ANGLE_F64 {
        (1.0 - theta_sq / 8.0, 0.5 - theta_sq / 48.0)
    } else {
        (libm::cos(theta_half), libm::sin(theta_half) / theta)
    };

    let xyz = b * v;
    SO3F64::new(QuatF64::from_xyzw(xyz.x, xyz.y, xyz.z, w))
}

fn libm_so3_f64_log(so3: SO3F64) -> Vec3F64 {
    let mut w = so3.q.w;
    let mut vec = Vec3F64::new(so3.q.x, so3.q.y, so3.q.z);
    if w < 0.0 {
        w = -w;
        vec = -vec;
    }

    let theta_sq = vec.dot(vec);
    let theta = libm::sqrt(theta_sq);
    if theta > SMALL_ANGLE_F64 {
        let half_theta = libm::atan2(theta, w);
        vec * (2.0 * half_theta / theta)
    } else {
        vec * (2.0 / w)
    }
}

fn libm_so3_f64_left_jacobian(v: Vec3F64) -> Mat3F64 {
    let skew = SO3F64::hat(v);
    let theta2 = v.dot(v);
    let (a, b) = if theta2 < SERIES_THETA2_F64 {
        let theta4 = theta2 * theta2;
        (
            0.5 - theta2 / 24.0 + theta4 / 720.0,
            1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0,
        )
    } else {
        let theta = libm::sqrt(theta2);
        (
            (1.0 - libm::cos(theta)) / theta2,
            (theta - libm::sin(theta)) / (theta2 * theta),
        )
    };
    Mat3F64::IDENTITY + a * skew + b * (skew * skew)
}

fn libm_se3_f64_exp(upsilon: Vec3F64, omega: Vec3F64) -> SE3F64 {
    SE3F64::new(
        libm_so3_f64_exp(omega),
        libm_so3_f64_left_jacobian(omega) * upsilon,
    )
}

fn libm_se3_f64_log(se3: SE3F64) -> (Vec3F64, Vec3F64) {
    const C_SERIES: [f64; 2] = [1.0 / 12.0, 1.0 / 720.0];

    let omega = libm_so3_f64_log(se3.r);
    let theta2 = omega.dot(omega);
    let c = if theta2 < SERIES_THETA2_F64 {
        C_SERIES[0] + theta2 * C_SERIES[1]
    } else {
        let half = 0.5 * libm::sqrt(theta2);
        (1.0 - half * libm::cos(half) / libm::sin(half)) / theta2
    };
    let w = SO3F64::hat(omega);
    let v_inv = Mat3F64::IDENTITY - 0.5 * w + c * (w * w);
    (v_inv * se3.t, omega)
}

#[test]
fn test_so2_f32_libm_std_roundtrip_parity() {
    let angles = [
        0.0_f32,
        1.0e-9,
        -1.0e-7,
        1.0e-4,
        0.37,
        -1.2345,
        PI_F32 * 0.5,
        PI_F32 - 1.0e-3,
        -(PI_F32 - 1.0e-3),
        PI_F32 - 1.0e-5,
    ];

    for &theta in &angles {
        let g_std = SO2F32::exp(theta);
        let g_libm = libm_so2_f32_exp(theta);

        assert!(
            libm::fabsf(g_libm.z.x - g_std.z.x) <= F32_PARITY_TOL
                && libm::fabsf(g_libm.z.y - g_std.z.y) <= F32_PARITY_TOL,
            "SO2F32 exp parity mismatch at theta={theta}: std={g_std:?}, libm={g_libm:?}"
        );

        let rt_std = g_std.log();
        let rt_libm = libm_so2_f32_log(g_libm);
        let rt_cross = g_libm.log();

        assert!(
            libm::fabsf(rt_libm - rt_std) <= F32_PARITY_TOL,
            "SO2F32 exp->log parity mismatch at theta={theta}: std={rt_std}, libm={rt_libm}"
        );
        assert!(
            libm::fabsf(rt_cross - rt_std) <= F32_PARITY_TOL,
            "SO2F32 cross exp->log parity mismatch at theta={theta}: std={rt_std}, cross={rt_cross}"
        );
        assert!(
            libm::fabsf(rt_libm - theta) <= F32_ROUNDTRIP_TOL,
            "SO2F32 libm roundtrip error at theta={theta}: got {rt_libm}"
        );
        assert!(
            libm::fabsf(rt_std - theta) <= F32_ROUNDTRIP_TOL,
            "SO2F32 std roundtrip error at theta={theta}: got {rt_std}"
        );
    }
}

#[test]
fn test_so3_f32_libm_std_roundtrip_parity() {
    let unit_axis = Vec3AF32::new(1.0, -2.0, 3.0).normalize();
    let cases = [
        // Zero and small-angle Taylor branch (theta < 1e-8)
        Vec3AF32::ZERO,
        Vec3AF32::new(3.0e-9, -4.0e-9, 1.0e-9),
        // Transition / moderate small angle
        Vec3AF32::new(1.0e-5, -2.0e-5, 3.0e-5),
        // General angles
        Vec3AF32::new(0.25, -0.6, 0.9),
        Vec3AF32::new(-1.1, 0.8, -0.4),
        // Near-pi boundary
        unit_axis * (PI_F32 - 1.0e-3),
        -unit_axis * (PI_F32 - 1.0e-4),
    ];

    for &omega in &cases {
        let g_std = SO3F32::exp(omega);
        let g_libm = libm_so3_f32_exp(omega);

        let q_diff = (g_libm.q.0 - g_std.q.0).length();
        assert!(
            q_diff <= F32_PARITY_TOL,
            "SO3F32 exp parity mismatch at omega={omega:?}: q_diff={q_diff}"
        );

        let rt_std = g_std.log();
        let rt_libm = libm_so3_f32_log(g_libm);
        let rt_cross = g_libm.log();

        assert_vec3af32_close(rt_libm, rt_std, F32_PARITY_TOL, "SO3F32 libm vs std");
        assert_vec3af32_close(rt_cross, rt_std, F32_PARITY_TOL, "SO3F32 cross vs std");
        assert_vec3af32_close(rt_libm, omega, F32_ROUNDTRIP_TOL, "SO3F32 libm roundtrip");
        assert_vec3af32_close(rt_std, omega, F32_ROUNDTRIP_TOL, "SO3F32 std roundtrip");

        // Exercise libm::acosf against std's angle() outside the near-zero region
        // where acos(w) loses precision near w = 1.
        if omega.length() > 1.0e-2 {
            let angle_acos_libm = 2.0 * libm::acosf(libm::fabsf(g_libm.q.w).min(1.0));
            let angle_std = g_std.angle();
            assert!(
                libm::fabsf(angle_acos_libm - angle_std) <= 1.0e-3,
                "SO3F32 acosf vs angle() mismatch at omega={omega:?}: acos={angle_acos_libm}, std={angle_std}"
            );
        }
    }
}

#[test]
fn test_so3_f64_libm_std_roundtrip_parity() {
    let unit_axis = Vec3F64::new(1.0, -2.0, 3.0).normalize();
    let cases = [
        // Zero and small-angle Taylor branch (theta < 1e-10)
        Vec3F64::ZERO,
        Vec3F64::new(2.0e-11, -3.0e-11, 1.0e-11),
        // Transition / moderate small angle
        Vec3F64::new(1.0e-6, -2.0e-6, 3.0e-6),
        // General angles
        Vec3F64::new(0.25, -0.6, 0.9),
        Vec3F64::new(-1.1, 0.8, -0.4),
        // Near-pi boundary
        unit_axis * (PI_F64 - 1.0e-5),
        -unit_axis * (PI_F64 - 1.0e-7),
    ];

    for &omega in &cases {
        let g_std = SO3F64::exp(omega);
        let g_libm = libm_so3_f64_exp(omega);

        let q_diff = (g_libm.q.0 - g_std.q.0).length();
        assert!(
            q_diff <= F64_PARITY_TOL,
            "SO3F64 exp parity mismatch at omega={omega:?}: q_diff={q_diff}"
        );

        let rt_std = g_std.log();
        let rt_libm = libm_so3_f64_log(g_libm);
        let rt_cross = g_libm.log();

        assert_vec3f64_close(rt_libm, rt_std, F64_PARITY_TOL, "SO3F64 libm vs std");
        assert_vec3f64_close(rt_cross, rt_std, F64_PARITY_TOL, "SO3F64 cross vs std");
        assert_vec3f64_close(rt_libm, omega, F64_ROUNDTRIP_TOL, "SO3F64 libm roundtrip");
        assert_vec3f64_close(rt_std, omega, F64_ROUNDTRIP_TOL, "SO3F64 std roundtrip");

        if omega.length() > 1.0e-3 {
            let angle_acos_libm = 2.0 * libm::acos(libm::fabs(g_libm.q.w).min(1.0));
            let angle_std = g_std.angle();
            assert!(
                libm::fabs(angle_acos_libm - angle_std) <= 1.0e-7,
                "SO3F64 acos vs angle() mismatch at omega={omega:?}: acos={angle_acos_libm}, std={angle_std}"
            );
        }
    }
}

#[test]
fn test_se3_f32_libm_std_roundtrip_parity() {
    let unit_axis = Vec3AF32::new(-0.5, 1.2, 0.8).normalize();
    let cases = [
        // Pure translation (omega = 0)
        (Vec3AF32::new(1.5, -2.0, 0.75), Vec3AF32::ZERO),
        // Small-angle Taylor branch (theta < 1e-8 and theta^2 < 1e-2)
        (
            Vec3AF32::new(0.4, -1.1, 2.3),
            Vec3AF32::new(3.0e-9, -2.0e-9, 1.0e-9),
        ),
        (
            Vec3AF32::new(-0.8, 0.3, 1.7),
            Vec3AF32::new(0.01, -0.02, 0.015),
        ),
        // General SE(3) twist
        (Vec3AF32::new(1.0, -0.5, 2.0), Vec3AF32::new(0.3, -0.7, 0.5)),
        // Near-pi rotation with non-zero translation
        (Vec3AF32::new(0.7, -1.3, 0.9), unit_axis * (PI_F32 - 1.0e-3)),
    ];

    for &(upsilon, omega) in &cases {
        let g_std = SE3F32::exp(upsilon, omega);
        let g_libm = libm_se3_f32_exp(upsilon, omega);

        let q_diff = (g_libm.r.q.0 - g_std.r.q.0).length();
        assert!(
            q_diff <= F32_PARITY_TOL,
            "SE3F32 exp rotation parity mismatch at omega={omega:?}: q_diff={q_diff}"
        );
        assert_vec3af32_close(g_libm.t, g_std.t, F32_PARITY_TOL, "SE3F32 exp t parity");

        let (u_std, w_std) = g_std.log();
        let (u_libm, w_libm) = libm_se3_f32_log(g_libm);
        let (u_cross, w_cross) = g_libm.log();

        assert_vec3af32_close(u_libm, u_std, F32_PARITY_TOL, "SE3F32 u libm vs std");
        assert_vec3af32_close(w_libm, w_std, F32_PARITY_TOL, "SE3F32 w libm vs std");
        assert_vec3af32_close(u_cross, u_std, F32_PARITY_TOL, "SE3F32 u cross vs std");
        assert_vec3af32_close(w_cross, w_std, F32_PARITY_TOL, "SE3F32 w cross vs std");

        assert_vec3af32_close(u_libm, upsilon, F32_ROUNDTRIP_TOL, "SE3F32 u libm rt");
        assert_vec3af32_close(w_libm, omega, F32_ROUNDTRIP_TOL, "SE3F32 w libm rt");
        assert_vec3af32_close(u_std, upsilon, F32_ROUNDTRIP_TOL, "SE3F32 u std rt");
        assert_vec3af32_close(w_std, omega, F32_ROUNDTRIP_TOL, "SE3F32 w std rt");
    }
}

#[test]
fn test_se3_f64_libm_std_roundtrip_parity() {
    let unit_axis = Vec3F64::new(-0.5, 1.2, 0.8).normalize();
    let cases = [
        // Pure translation (omega = 0)
        (Vec3F64::new(1.5, -2.0, 0.75), Vec3F64::ZERO),
        // Small-angle Taylor branch (theta < 1e-10 and theta^2 < 1e-4)
        (
            Vec3F64::new(0.4, -1.1, 2.3),
            Vec3F64::new(2.0e-11, -3.0e-11, 1.0e-11),
        ),
        (
            Vec3F64::new(-0.8, 0.3, 1.7),
            Vec3F64::new(1.0e-3, -2.0e-3, 1.5e-3),
        ),
        // General SE(3) twist
        (Vec3F64::new(1.0, -0.5, 2.0), Vec3F64::new(0.3, -0.7, 0.5)),
        // Near-pi rotation with non-zero translation
        (Vec3F64::new(0.7, -1.3, 0.9), unit_axis * (PI_F64 - 1.0e-5)),
    ];

    for &(upsilon, omega) in &cases {
        let g_std = SE3F64::exp(upsilon, omega);
        let g_libm = libm_se3_f64_exp(upsilon, omega);

        let q_diff = (g_libm.r.q.0 - g_std.r.q.0).length();
        assert!(
            q_diff <= F64_PARITY_TOL,
            "SE3F64 exp rotation parity mismatch at omega={omega:?}: q_diff={q_diff}"
        );
        assert_vec3f64_close(g_libm.t, g_std.t, F64_PARITY_TOL, "SE3F64 exp t parity");

        let (u_std, w_std) = g_std.log();
        let (u_libm, w_libm) = libm_se3_f64_log(g_libm);
        let (u_cross, w_cross) = g_libm.log();

        assert_vec3f64_close(u_libm, u_std, F64_PARITY_TOL, "SE3F64 u libm vs std");
        assert_vec3f64_close(w_libm, w_std, F64_PARITY_TOL, "SE3F64 w libm vs std");
        assert_vec3f64_close(u_cross, u_std, F64_PARITY_TOL, "SE3F64 u cross vs std");
        assert_vec3f64_close(w_cross, w_std, F64_PARITY_TOL, "SE3F64 w cross vs std");

        assert_vec3f64_close(u_libm, upsilon, F64_ROUNDTRIP_TOL, "SE3F64 u libm rt");
        assert_vec3f64_close(w_libm, omega, F64_ROUNDTRIP_TOL, "SE3F64 w libm rt");
        assert_vec3f64_close(u_std, upsilon, F64_ROUNDTRIP_TOL, "SE3F64 u std rt");
        assert_vec3f64_close(w_std, omega, F64_ROUNDTRIP_TOL, "SE3F64 w std rt");
    }
}
