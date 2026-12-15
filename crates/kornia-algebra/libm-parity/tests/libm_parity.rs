//! Integration tests exercising `kornia-algebra` Lie group `exp`/`log` under
//! `no_std` + `libm` (`default-features = false`).
//!
//! ## Why this lives in a separate crate
//!
//! `crates/kornia-algebra/Cargo.toml` lists dev-dependencies (`criterion`,
//! `faer`) that enable `num-traits/std` during `cargo test -p kornia-algebra`
//! even with `--no-default-features`. Because Cargo unifies features across
//! `[dependencies]` and `[dev-dependencies]`, tests inside `kornia-algebra`
//! always execute the `std` float backend. This crate depends solely on
//! `kornia-algebra` with `default-features = false`, so `num-traits` resolves
//! exclusively to its `libm` backend (`cargo tree -p kornia-algebra-libm-parity
//! -e features -i num-traits`).
//!
//! ## How golden reference values were generated
//!
//! Each golden table below was precomputed by running `kornia-algebra` with
//! its default `std` feature enabled (`kornia-algebra` `default-features = true`,
//! where `num-traits/std` is active) and printing the exact `f32`/`f64` outputs
//! of `exp` and `exp(...).log()` via `{:?}` for each input case.

use core::f32::consts::PI as PI_F32;
use kornia_algebra::{
    QuatF32, QuatF64, Vec2F32, Vec3AF32, Vec3F64, SE3F32, SE3F64, SO2F32, SO3F32, SO3F64,
};

const F32_PARITY_TOL: f32 = 1.0e-6;
const F32_ROUNDTRIP_TOL: f32 = 5.0e-6;
const F64_PARITY_TOL: f64 = 1.0e-12;
const F64_ROUNDTRIP_TOL: f64 = 1.0e-12;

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

fn assert_quatf32_close(actual: QuatF32, expected: QuatF32, tol: f32, ctx: &str) {
    let err = (actual.0 - expected.0).length();
    assert!(
        err <= tol,
        "{ctx}: expected {expected:?}, got {actual:?}, ||diff||={err} > {tol}"
    );
}

fn assert_quatf64_close(actual: QuatF64, expected: QuatF64, tol: f64, ctx: &str) {
    let err = (actual.0 - expected.0).length();
    assert!(
        err <= tol,
        "{ctx}: expected {expected:?}, got {actual:?}, ||diff||={err} > {tol}"
    );
}

#[test]
fn test_lie_analytic_identities() {
    assert_eq!(SO2F32::exp(0.0), SO2F32::IDENTITY);
    assert_eq!(SO2F32::IDENTITY.log(), 0.0);

    assert_eq!(SO3F32::exp(Vec3AF32::ZERO), SO3F32::IDENTITY);
    assert_eq!(SO3F32::IDENTITY.log(), Vec3AF32::ZERO);

    assert_eq!(SO3F64::exp(Vec3F64::ZERO), SO3F64::IDENTITY);
    assert_eq!(SO3F64::IDENTITY.log(), Vec3F64::ZERO);

    assert_eq!(
        SE3F32::exp(Vec3AF32::ZERO, Vec3AF32::ZERO),
        SE3F32::IDENTITY
    );
    assert_eq!(SE3F32::IDENTITY.log(), (Vec3AF32::ZERO, Vec3AF32::ZERO));

    assert_eq!(SE3F64::exp(Vec3F64::ZERO, Vec3F64::ZERO), SE3F64::IDENTITY);
    assert_eq!(SE3F64::IDENTITY.log(), (Vec3F64::ZERO, Vec3F64::ZERO));
}

#[test]
fn test_so2_f32_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (theta, [z.x, z.y], exp(theta).log()).
    const CASES: &[(f32, [f32; 2], f32)] = &[
        (0.0_f32, [1.0_f32, 0.0_f32], 0.0_f32),
        (1e-9_f32, [1.0_f32, 1e-9_f32], 1e-9_f32),
        (-1e-7_f32, [1.0_f32, -1e-7_f32], -1e-7_f32),
        (0.0001_f32, [1.0_f32, 0.0001_f32], 0.0001_f32),
        (0.37_f32, [0.93232733_f32, 0.36161545_f32], 0.37000003_f32),
        (-1.2345_f32, [0.3299931_f32, -0.9439833_f32], -1.2345_f32),
        (PI_F32 * 0.5, [-4.371139e-8_f32, 1.0_f32], 1.5707964_f32),
        (
            PI_F32 - 1.0e-3,
            [-0.9999995_f32, 0.00099984_f32],
            3.1405928_f32,
        ),
        (
            -(PI_F32 - 1.0e-3),
            [-0.9999995_f32, -0.00099984_f32],
            -3.1405928_f32,
        ),
        (PI_F32 - 1.0e-5, [-1.0_f32, 9.926158e-6_f32], 3.1415827_f32),
    ];

    for &(theta, expected_z, expected_log) in CASES {
        let g = SO2F32::exp(theta);
        let z_err = (g.z - Vec2F32::from_array(expected_z)).length();
        assert!(
            z_err <= F32_PARITY_TOL,
            "SO2F32 exp parity mismatch at theta={theta}: err={z_err} > {F32_PARITY_TOL}"
        );

        let rt = g.log();
        let log_err = (rt - expected_log).abs();
        assert!(
            log_err <= F32_PARITY_TOL,
            "SO2F32 log parity mismatch at theta={theta}: err={log_err} > {F32_PARITY_TOL}"
        );

        let rt_err = (rt - theta).abs();
        assert!(
            rt_err <= F32_ROUNDTRIP_TOL,
            "SO2F32 exp->log roundtrip mismatch at theta={theta}: got {rt}, err={rt_err}"
        );
    }
}

#[test]
fn test_so3_f32_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (omega, exp.q, exp(omega).log()).
    // Covers zero, small-angle Taylor branch (theta < 1e-8), moderate, general, and near-pi.
    const CASES: &[([f32; 3], [f32; 4], [f32; 3])] = &[
        (
            [0.0_f32, 0.0_f32, 0.0_f32],
            [0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32],
            [0.0_f32, 0.0_f32, 0.0_f32],
        ),
        (
            [3e-9_f32, -4e-9_f32, 1e-9_f32],
            [1.5e-9_f32, -2e-9_f32, 5e-10_f32, 1.0_f32],
            [3e-9_f32, -4e-9_f32, 1e-9_f32],
        ),
        (
            [1e-5_f32, -2e-5_f32, 3e-5_f32],
            [5e-6_f32, -1e-5_f32, 1.5e-5_f32, 1.0_f32],
            [1e-5_f32, -2e-5_f32, 3e-5_f32],
        ),
        (
            [0.25_f32, -0.6_f32, 0.9_f32],
            [
                0.118678905_f32,
                -0.28482938_f32,
                0.42724404_f32,
                0.849853_f32,
            ],
            [0.24999999_f32, -0.59999996_f32, 0.8999999_f32],
        ),
        (
            [-1.1_f32, 0.8_f32, -0.4_f32],
            [
                -0.50508106_f32,
                0.36733168_f32,
                -0.18366584_f32,
                0.75909644_f32,
            ],
            [-1.0999999_f32, 0.79999995_f32, -0.39999998_f32],
        ),
        (
            [0.8973123_f32, -1.3459684_f32, 2.6919367_f32],
            [
                0.28571427_f32,
                -0.42857137_f32,
                0.85714275_f32,
                0.00049992005_f32,
            ],
            [0.89731234_f32, -1.3459684_f32, 2.6919367_f32],
        ),
        (
            [-0.8975694_f32, 1.3463541_f32, -2.6927083_f32],
            [
                -0.2857143_f32,
                0.42857146_f32,
                -0.8571429_f32,
                4.9904982e-5_f32,
            ],
            [-0.8975693_f32, 1.346354_f32, -2.692708_f32],
        ),
    ];

    for &(omega_arr, expected_q, expected_log) in CASES {
        let omega = Vec3AF32::from_array(omega_arr);
        let g = SO3F32::exp(omega);
        assert_quatf32_close(
            g.q,
            QuatF32::from_array(expected_q),
            F32_PARITY_TOL,
            "SO3F32 exp parity",
        );

        let rt = g.log();
        assert_vec3af32_close(
            rt,
            Vec3AF32::from_array(expected_log),
            F32_PARITY_TOL,
            "SO3F32 log parity",
        );
        assert_vec3af32_close(rt, omega, F32_ROUNDTRIP_TOL, "SO3F32 roundtrip");
    }
}

#[test]
fn test_so3_f64_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (omega, exp.q, exp(omega).log()).
    // Covers zero, small-angle Taylor branch (theta < 1e-10), moderate, general, and near-pi.
    const CASES: &[([f64; 3], [f64; 4], [f64; 3])] = &[
        (
            [0.0_f64, 0.0_f64, 0.0_f64],
            [0.0_f64, 0.0_f64, 0.0_f64, 1.0_f64],
            [0.0_f64, 0.0_f64, 0.0_f64],
        ),
        (
            [2e-11_f64, -3e-11_f64, 1e-11_f64],
            [1e-11_f64, -1.5e-11_f64, 5e-12_f64, 1.0_f64],
            [2e-11_f64, -3e-11_f64, 1e-11_f64],
        ),
        (
            [1e-6_f64, -2e-6_f64, 3e-6_f64],
            [
                4.999999999997083e-7_f64,
                -9.999999999994166e-7_f64,
                1.4999999999991248e-6_f64,
                0.99999999999825_f64,
            ],
            [1e-6_f64, -2e-6_f64, 2.9999999999999997e-6_f64],
        ),
        (
            [0.25_f64, -0.6_f64, 0.9_f64],
            [
                0.11867890361600796_f64,
                -0.28482936867841907_f64,
                0.42724405301762863_f64,
                0.8498529683044151_f64,
            ],
            [
                0.24999999999999997_f64,
                -0.5999999999999999_f64,
                0.8999999999999999_f64,
            ],
        ),
        (
            [-1.1_f64, 0.8_f64, -0.4_f64],
            [
                -0.5050810699986883_f64,
                0.3673316872717733_f64,
                -0.18366584363588664_f64,
                0.7590964379685695_f64,
            ],
            [
                -1.1000000000000003_f64,
                0.8000000000000002_f64,
                -0.4000000000000001_f64,
            ],
        ),
        (
            [
                0.897595043882798_f64,
                -1.3463925658241969_f64,
                2.6927851316483937_f64,
            ],
            [
                0.28571428571071433_f64,
                -0.42857142856607144_f64,
                0.8571428571321429_f64,
                5.0000000002952e-6_f64,
            ],
            [
                0.8975950438827981_f64,
                -1.3463925658241969_f64,
                2.6927851316483937_f64,
            ],
        ),
        (
            [
                -0.8975978724542266_f64,
                1.3463968086813398_f64,
                -2.6927936173626796_f64,
            ],
            [
                -0.28571428571428537_f64,
                0.428571428571428_f64,
                -0.857142857142856_f64,
                4.999999997940337e-8_f64,
            ],
            [
                -0.8975978724542267_f64,
                1.3463968086813398_f64,
                -2.6927936173626796_f64,
            ],
        ),
    ];

    for &(omega_arr, expected_q, expected_log) in CASES {
        let omega = Vec3F64::from_array(omega_arr);
        let g = SO3F64::exp(omega);
        assert_quatf64_close(
            g.q,
            QuatF64::from_array(expected_q),
            F64_PARITY_TOL,
            "SO3F64 exp parity",
        );

        let rt = g.log();
        assert_vec3f64_close(
            rt,
            Vec3F64::from_array(expected_log),
            F64_PARITY_TOL,
            "SO3F64 log parity",
        );
        assert_vec3f64_close(rt, omega, F64_ROUNDTRIP_TOL, "SO3F64 roundtrip");
    }
}

struct Se3F32Case {
    upsilon: [f32; 3],
    omega: [f32; 3],
    exp_q: [f32; 4],
    exp_t: [f32; 3],
    log_u: [f32; 3],
    log_w: [f32; 3],
}

struct Se3F64Case {
    upsilon: [f64; 3],
    omega: [f64; 3],
    exp_q: [f64; 4],
    exp_t: [f64; 3],
    log_u: [f64; 3],
    log_w: [f64; 3],
}

#[test]
fn test_se3_f32_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (upsilon, omega, exp.r.q, exp.t, log.u, log.w).
    // Covers pure translation, small-angle Taylor branches, general twist, and near-pi.
    const CASES: &[Se3F32Case] = &[
        Se3F32Case {
            upsilon: [1.5_f32, -2.0_f32, 0.75_f32],
            omega: [0.0_f32, 0.0_f32, 0.0_f32],
            exp_q: [0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32],
            exp_t: [1.5_f32, -2.0_f32, 0.75_f32],
            log_u: [1.5_f32, -2.0_f32, 0.75_f32],
            log_w: [0.0_f32, 0.0_f32, 0.0_f32],
        },
        Se3F32Case {
            upsilon: [0.4_f32, -1.1_f32, 2.3_f32],
            omega: [3e-9_f32, -2e-9_f32, 1e-9_f32],
            exp_q: [1.5e-9_f32, -1e-9_f32, 5e-10_f32, 1.0_f32],
            exp_t: [0.4_f32, -1.1_f32, 2.3_f32],
            log_u: [0.4_f32, -1.1_f32, 2.3_f32],
            log_w: [3e-9_f32, -2e-9_f32, 1e-9_f32],
        },
        Se3F32Case {
            upsilon: [-0.8_f32, 0.3_f32, 1.7_f32],
            omega: [0.01_f32, -0.02_f32, 0.015_f32],
            exp_q: [
                0.004999849_f32,
                -0.009999698_f32,
                0.007499773_f32,
                0.9999094_f32,
            ],
            exp_t: [-0.819133_f32, 0.28542632_f32, 1.6933239_f32],
            log_u: [-0.79999995_f32, 0.30000004_f32, 1.7_f32],
            log_w: [0.010000001_f32, -0.020000001_f32, 0.015000001_f32],
        },
        Se3F32Case {
            upsilon: [1.0_f32, -0.5_f32, 2.0_f32],
            omega: [0.3_f32, -0.7_f32, 0.5_f32],
            exp_q: [
                0.14486606_f32,
                -0.3380208_f32,
                0.24144343_f32,
                0.89803165_f32,
            ],
            exp_t: [0.4101252_f32, -0.66495097_f32, 2.1229935_f32],
            log_u: [1.0_f32, -0.50000006_f32, 1.9999999_f32],
            log_w: [0.3_f32, -0.7_f32, 0.5_f32],
        },
        Se3F32Case {
            upsilon: [0.7_f32, -1.3_f32, 0.9_f32],
            omega: [-0.7247522_f32, 0.9663363_f32, 2.8990088_f32],
            exp_q: [
                -0.23076919_f32,
                0.3076923_f32,
                0.92307675_f32,
                0.00049992005_f32,
            ],
            exp_t: [0.87864995_f32, 0.62614816_f32, 0.3026131_f32],
            log_u: [0.6999998_f32, -1.3_f32, 0.9_f32],
            log_w: [-0.7247522_f32, 0.9663363_f32, 2.8990088_f32],
        },
    ];

    for case in CASES {
        let upsilon = Vec3AF32::from_array(case.upsilon);
        let omega = Vec3AF32::from_array(case.omega);
        let g = SE3F32::exp(upsilon, omega);

        assert_quatf32_close(
            g.r.q,
            QuatF32::from_array(case.exp_q),
            F32_PARITY_TOL,
            "SE3F32 exp r parity",
        );
        assert_vec3af32_close(
            g.t,
            Vec3AF32::from_array(case.exp_t),
            F32_PARITY_TOL,
            "SE3F32 exp t parity",
        );

        let (u_rt, w_rt) = g.log();
        assert_vec3af32_close(
            u_rt,
            Vec3AF32::from_array(case.log_u),
            F32_PARITY_TOL,
            "SE3F32 log u parity",
        );
        assert_vec3af32_close(
            w_rt,
            Vec3AF32::from_array(case.log_w),
            F32_PARITY_TOL,
            "SE3F32 log w parity",
        );

        assert_vec3af32_close(u_rt, upsilon, F32_ROUNDTRIP_TOL, "SE3F32 u roundtrip");
        assert_vec3af32_close(w_rt, omega, F32_ROUNDTRIP_TOL, "SE3F32 w roundtrip");
    }
}

#[test]
fn test_se3_f64_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (upsilon, omega, exp.r.q, exp.t, log.u, log.w).
    // Covers pure translation, small-angle Taylor branches, general twist, and near-pi.
    const CASES: &[Se3F64Case] = &[
        Se3F64Case {
            upsilon: [1.5_f64, -2.0_f64, 0.75_f64],
            omega: [0.0_f64, 0.0_f64, 0.0_f64],
            exp_q: [0.0_f64, 0.0_f64, 0.0_f64, 1.0_f64],
            exp_t: [1.5_f64, -2.0_f64, 0.75_f64],
            log_u: [1.5_f64, -2.0_f64, 0.75_f64],
            log_w: [0.0_f64, 0.0_f64, 0.0_f64],
        },
        Se3F64Case {
            upsilon: [0.4_f64, -1.1_f64, 2.3_f64],
            omega: [2e-11_f64, -3e-11_f64, 1e-11_f64],
            exp_q: [1e-11_f64, -1.5e-11_f64, 5e-12_f64, 1.0_f64],
            exp_t: [
                0.399999999971_f64,
                -1.1000000000210002_f64,
                2.299999999995_f64,
            ],
            log_u: [0.4_f64, -1.1_f64, 2.3_f64],
            log_w: [2e-11_f64, -3e-11_f64, 1e-11_f64],
        },
        Se3F64Case {
            upsilon: [-0.8_f64, 0.3_f64, 1.7_f64],
            omega: [0.001_f64, -0.002_f64, 0.0015_f64],
            exp_q: [
                0.000499999848958347_f64,
                -0.000999999697916694_f64,
                0.0007499997734375205_f64,
                0.9999990937501368_f64,
            ],
            exp_t: [
                -0.8019238405040661_f64,
                0.29854925504297847_f64,
                1.699348233726682_f64,
            ],
            log_u: [-0.8_f64, 0.29999999999999993_f64, 1.7000000000000002_f64],
            log_w: [
                0.0009999999999999998_f64,
                -0.0019999999999999996_f64,
                0.0015_f64,
            ],
        },
        Se3F64Case {
            upsilon: [1.0_f64, -0.5_f64, 2.0_f64],
            omega: [0.3_f64, -0.7_f64, 0.5_f64],
            exp_q: [
                0.14486605517938708_f64,
                -0.3380207954185699_f64,
                0.2414434252989785_f64,
                0.8980316477169703_f64,
            ],
            exp_t: [
                0.4101251498097943_f64,
                -0.6649509328515697_f64,
                2.122993604121926_f64,
            ],
            log_u: [
                0.9999999999999998_f64,
                -0.5000000000000002_f64,
                1.9999999999999998_f64,
            ],
            log_w: [
                0.29999999999999993_f64,
                -0.6999999999999998_f64,
                0.49999999999999994_f64,
            ],
        },
        Se3F64Case {
            upsilon: [0.7_f64, -1.3_f64, 0.9_f64],
            omega: [
                -0.7249806123668754_f64,
                0.9666408164891671_f64,
                2.8999224494675016_f64,
            ],
            exp_q: [
                -0.23076923076634615_f64,
                0.3076923076884615_f64,
                0.9230769230653846_f64,
                4.999999999851111e-6_f64,
            ],
            exp_t: [
                0.8781136743217333_f64,
                0.6264129092996464_f64,
                0.30239078214721793_f64,
            ],
            log_u: [
                0.6999999999999995_f64,
                -1.2999999999999998_f64,
                0.8999999999999999_f64,
            ],
            log_w: [
                -0.7249806123668754_f64,
                0.9666408164891672_f64,
                2.8999224494675016_f64,
            ],
        },
    ];

    for case in CASES {
        let upsilon = Vec3F64::from_array(case.upsilon);
        let omega = Vec3F64::from_array(case.omega);
        let g = SE3F64::exp(upsilon, omega);

        assert_quatf64_close(
            g.r.q,
            QuatF64::from_array(case.exp_q),
            F64_PARITY_TOL,
            "SE3F64 exp r parity",
        );
        assert_vec3f64_close(
            g.t,
            Vec3F64::from_array(case.exp_t),
            F64_PARITY_TOL,
            "SE3F64 exp t parity",
        );

        let (u_rt, w_rt) = g.log();
        assert_vec3f64_close(
            u_rt,
            Vec3F64::from_array(case.log_u),
            F64_PARITY_TOL,
            "SE3F64 log u parity",
        );
        assert_vec3f64_close(
            w_rt,
            Vec3F64::from_array(case.log_w),
            F64_PARITY_TOL,
            "SE3F64 log w parity",
        );

        assert_vec3f64_close(u_rt, upsilon, F64_ROUNDTRIP_TOL, "SE3F64 u roundtrip");
        assert_vec3f64_close(w_rt, omega, F64_ROUNDTRIP_TOL, "SE3F64 w roundtrip");
    }
}
