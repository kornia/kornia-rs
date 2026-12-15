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
//! -e features`).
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

trait CloseCheck {
    type Tol;
    fn assert_close(self, expected: Self, tol: Self::Tol, ctx: &str);
}

macro_rules! impl_close_check {
    ($ty:ty, $tol:ty, $to_arr:expr) => {
        impl CloseCheck for $ty {
            type Tol = $tol;

            fn assert_close(self, expected: Self, tol: Self::Tol, ctx: &str) {
                let a = $to_arr(self);
                let b = $to_arr(expected);
                let mut sq = 0.0 as $tol;
                for (x, y) in a.iter().zip(b.iter()) {
                    let d = *x - *y;
                    sq += d * d;
                }
                let err = sq.sqrt();
                assert!(
                    err <= tol,
                    "{ctx}: expected {expected:?}, got {self:?}, ||diff||={err} > {tol}"
                );
            }
        }
    };
}

impl_close_check!(f32, f32, |v: f32| [v]);
impl_close_check!(Vec2F32, f32, Vec2F32::to_array);
impl_close_check!(Vec3AF32, f32, Vec3AF32::to_array);
impl_close_check!(QuatF32, f32, |q: QuatF32| q.to_array());
impl_close_check!(Vec3F64, f64, Vec3F64::to_array);
impl_close_check!(QuatF64, f64, |q: QuatF64| q.to_array());

fn assert_close<T: CloseCheck>(actual: T, expected: T, tol: T::Tol, ctx: &str) {
    actual.assert_close(expected, tol, ctx);
}

#[test]
fn test_lie_analytic_identities() {
    assert_eq!(SO2F32::exp(0.0), SO2F32::IDENTITY);
    assert_eq!(SO2F32::IDENTITY.log(), 0.0);

    assert_eq!(SO3F32::exp(Vec3AF32::ZERO), SO3F32::IDENTITY);
    assert_eq!(SO3F32::IDENTITY.log(), Vec3AF32::ZERO);
    assert_eq!(
        SO3F32::from_array([0.0, 0.0, 0.0, -1.0]).log(),
        Vec3AF32::ZERO
    );

    assert_eq!(SO3F64::exp(Vec3F64::ZERO), SO3F64::IDENTITY);
    assert_eq!(SO3F64::IDENTITY.log(), Vec3F64::ZERO);
    assert_eq!(
        SO3F64::from_array([0.0, 0.0, 0.0, -1.0]).log(),
        Vec3F64::ZERO
    );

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
    #[rustfmt::skip]
    const CASES: &[(f32, [f32; 2], f32)] = &[
        (0.0,               [1.0, 0.0],              0.0),
        (1e-9,              [1.0, 1e-9],             1e-9),
        (-1e-7,             [1.0, -1e-7],            -1e-7),
        (0.0001,            [1.0, 0.0001],           0.0001),
        (0.37,              [0.93232733, 0.36161545], 0.37000003),
        (-1.2345,           [0.3299931, -0.9439833], -1.2345),
        (PI_F32 * 0.5,      [-4.371139e-8, 1.0],     1.5707964),
        (PI_F32 - 1.0e-3,   [-0.9999995, 0.00099984], 3.1405928),
        (-(PI_F32 - 1.0e-3),[-0.9999995, -0.00099984], -3.1405928),
        (PI_F32 - 1.0e-5,   [-1.0, 9.926158e-6],     3.1415827),
    ];

    for &(theta, expected_z, expected_log) in CASES {
        let g = SO2F32::exp(theta);
        assert_close(
            g.z,
            Vec2F32::from_array(expected_z),
            F32_PARITY_TOL,
            "SO2F32 exp parity",
        );

        let rt = g.log();
        assert_close(rt, expected_log, F32_PARITY_TOL, "SO2F32 log parity");
        assert_close(rt, theta, F32_ROUNDTRIP_TOL, "SO2F32 roundtrip");
    }
}

#[test]
fn test_so3_f32_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (omega, exp.q, exp(omega).log()).
    // Covers zero, small-angle Taylor branch (theta < 1e-8), moderate, general, and near-pi.
    #[rustfmt::skip]
    const CASES: &[([f32; 3], [f32; 4], [f32; 3])] = &[
        ([0.0, 0.0, 0.0],              [0.0, 0.0, 0.0, 1.0],                           [0.0, 0.0, 0.0]),
        ([3e-9, -4e-9, 1e-9],          [1.5e-9, -2e-9, 5e-10, 1.0],                    [3e-9, -4e-9, 1e-9]),
        ([1e-5, -2e-5, 3e-5],          [5e-6, -1e-5, 1.5e-5, 1.0],                     [1e-5, -2e-5, 3e-5]),
        ([0.25, -0.6, 0.9],            [0.118678905, -0.28482938, 0.42724404, 0.849853], [0.24999999, -0.59999996, 0.8999999]),
        ([-1.1, 0.8, -0.4],            [-0.50508106, 0.36733168, -0.18366584, 0.75909644], [-1.0999999, 0.79999995, -0.39999998]),
        ([0.8973123, -1.3459684, 2.6919367], [0.28571427, -0.42857137, 0.85714275, 0.00049992005], [0.89731234, -1.3459684, 2.6919367]),
        ([-0.8975694, 1.3463541, -2.6927083], [-0.2857143, 0.42857146, -0.8571429, 4.9904982e-5], [-0.8975693, 1.346354, -2.692708]),
    ];

    for &(omega_arr, expected_q, expected_log) in CASES {
        let omega = Vec3AF32::from_array(omega_arr);
        let g = SO3F32::exp(omega);
        assert_close(
            g.q,
            QuatF32::from_array(expected_q),
            F32_PARITY_TOL,
            "SO3F32 exp parity",
        );

        let rt = g.log();
        let want_log = Vec3AF32::from_array(expected_log);
        assert_close(rt, want_log, F32_PARITY_TOL, "SO3F32 log parity");
        assert_close(rt, omega, F32_ROUNDTRIP_TOL, "SO3F32 roundtrip");

        // Antipodal quaternion (-q, with w < 0.0) represents the same rotation.
        let antipodal = SO3F32::from_array(g.to_array().map(|x| -x));
        let rt_neg = antipodal.log();
        assert_close(
            rt_neg,
            want_log,
            F32_PARITY_TOL,
            "SO3F32 antipodal log parity",
        );
        assert_close(
            rt_neg,
            omega,
            F32_ROUNDTRIP_TOL,
            "SO3F32 antipodal roundtrip",
        );
    }
}

#[test]
fn test_so3_f64_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (omega, exp.q, exp(omega).log()).
    // Covers zero, small-angle Taylor branch (theta < 1e-10), moderate, general, and near-pi.
    #[rustfmt::skip]
    const CASES: &[([f64; 3], [f64; 4], [f64; 3])] = &[
        ([0.0, 0.0, 0.0],              [0.0, 0.0, 0.0, 1.0],                           [0.0, 0.0, 0.0]),
        ([2e-11, -3e-11, 1e-11],       [1e-11, -1.5e-11, 5e-12, 1.0],                  [2e-11, -3e-11, 1e-11]),
        ([1e-6, -2e-6, 3e-6],          [4.999999999997083e-7, -9.999999999994166e-7, 1.4999999999991248e-6, 0.99999999999825], [1e-6, -2e-6, 2.9999999999999997e-6]),
        ([0.25, -0.6, 0.9],            [0.11867890361600796, -0.28482936867841907, 0.42724405301762863, 0.8498529683044151], [0.24999999999999997, -0.5999999999999999, 0.8999999999999999]),
        ([-1.1, 0.8, -0.4],            [-0.5050810699986883, 0.3673316872717733, -0.18366584363588664, 0.7590964379685695], [-1.1000000000000003, 0.8000000000000002, -0.4000000000000001]),
        ([0.897595043882798, -1.3463925658241969, 2.6927851316483937], [0.28571428571071433, -0.42857142856607144, 0.8571428571321429, 5.0000000002952e-6], [0.8975950438827981, -1.3463925658241969, 2.6927851316483937]),
        ([-0.8975978724542266, 1.3463968086813398, -2.6927936173626796], [-0.28571428571428537, 0.428571428571428, -0.857142857142856, 4.999999997940337e-8], [-0.8975978724542267, 1.3463968086813398, -2.6927936173626796]),
    ];

    for &(omega_arr, expected_q, expected_log) in CASES {
        let omega = Vec3F64::from_array(omega_arr);
        let g = SO3F64::exp(omega);
        assert_close(
            g.q,
            QuatF64::from_array(expected_q),
            F64_PARITY_TOL,
            "SO3F64 exp parity",
        );

        let rt = g.log();
        let want_log = Vec3F64::from_array(expected_log);
        assert_close(rt, want_log, F64_PARITY_TOL, "SO3F64 log parity");
        assert_close(rt, omega, F64_ROUNDTRIP_TOL, "SO3F64 roundtrip");

        // Antipodal quaternion (-q, with w < 0.0) represents the same rotation.
        let antipodal = SO3F64::from_array(g.to_array().map(|x| -x));
        let rt_neg = antipodal.log();
        assert_close(
            rt_neg,
            want_log,
            F64_PARITY_TOL,
            "SO3F64 antipodal log parity",
        );
        assert_close(
            rt_neg,
            omega,
            F64_ROUNDTRIP_TOL,
            "SO3F64 antipodal roundtrip",
        );
    }
}

struct Se3Case<T> {
    upsilon: [T; 3],
    omega: [T; 3],
    exp_q: [T; 4],
    exp_t: [T; 3],
    log_u: [T; 3],
    log_w: [T; 3],
}

#[test]
fn test_se3_f32_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (upsilon, omega, exp.r.q, exp.t, log.u, log.w).
    // Covers pure translation, small-angle Taylor branches, general twist, and near-pi.
    #[rustfmt::skip]
    const CASES: &[Se3Case<f32>] = &[
        Se3Case {
            upsilon: [1.5, -2.0, 0.75], omega: [0.0, 0.0, 0.0],
            exp_q: [0.0, 0.0, 0.0, 1.0], exp_t: [1.5, -2.0, 0.75],
            log_u: [1.5, -2.0, 0.75], log_w: [0.0, 0.0, 0.0],
        },
        Se3Case {
            upsilon: [0.4, -1.1, 2.3], omega: [3e-9, -2e-9, 1e-9],
            exp_q: [1.5e-9, -1e-9, 5e-10, 1.0], exp_t: [0.4, -1.1, 2.3],
            log_u: [0.4, -1.1, 2.3], log_w: [3e-9, -2e-9, 1e-9],
        },
        Se3Case {
            upsilon: [-0.8, 0.3, 1.7], omega: [0.01, -0.02, 0.015],
            exp_q: [0.004999849, -0.009999698, 0.007499773, 0.9999094], exp_t: [-0.819133, 0.28542632, 1.6933239],
            log_u: [-0.79999995, 0.30000004, 1.7], log_w: [0.010000001, -0.020000001, 0.015000001],
        },
        Se3Case {
            upsilon: [1.0, -0.5, 2.0], omega: [0.3, -0.7, 0.5],
            exp_q: [0.14486606, -0.3380208, 0.24144343, 0.89803165], exp_t: [0.4101252, -0.66495097, 2.1229935],
            log_u: [1.0, -0.50000006, 1.9999999], log_w: [0.3, -0.7, 0.5],
        },
        Se3Case {
            upsilon: [0.7, -1.3, 0.9], omega: [-0.7247522, 0.9663363, 2.8990088],
            exp_q: [-0.23076919, 0.3076923, 0.92307675, 0.00049992005], exp_t: [0.87864995, 0.62614816, 0.3026131],
            log_u: [0.6999998, -1.3, 0.9], log_w: [-0.7247522, 0.9663363, 2.8990088],
        },
    ];

    for case in CASES {
        let upsilon = Vec3AF32::from_array(case.upsilon);
        let omega = Vec3AF32::from_array(case.omega);
        let g = SE3F32::exp(upsilon, omega);

        assert_close(
            g.r.q,
            QuatF32::from_array(case.exp_q),
            F32_PARITY_TOL,
            "SE3F32 exp r parity",
        );
        assert_close(
            g.t,
            Vec3AF32::from_array(case.exp_t),
            F32_PARITY_TOL,
            "SE3F32 exp t parity",
        );

        let (u_rt, w_rt) = g.log();
        assert_close(
            u_rt,
            Vec3AF32::from_array(case.log_u),
            F32_PARITY_TOL,
            "SE3F32 log u parity",
        );
        assert_close(
            w_rt,
            Vec3AF32::from_array(case.log_w),
            F32_PARITY_TOL,
            "SE3F32 log w parity",
        );
        assert_close(u_rt, upsilon, F32_ROUNDTRIP_TOL, "SE3F32 u roundtrip");
        assert_close(w_rt, omega, F32_ROUNDTRIP_TOL, "SE3F32 w roundtrip");
    }
}

#[test]
fn test_se3_f64_libm_golden_and_roundtrip() {
    // Generated with kornia-algebra (`std` enabled): (upsilon, omega, exp.r.q, exp.t, log.u, log.w).
    // Covers pure translation, small-angle Taylor branches, general twist, and near-pi.
    #[rustfmt::skip]
    const CASES: &[Se3Case<f64>] = &[
        Se3Case {
            upsilon: [1.5, -2.0, 0.75], omega: [0.0, 0.0, 0.0],
            exp_q: [0.0, 0.0, 0.0, 1.0], exp_t: [1.5, -2.0, 0.75],
            log_u: [1.5, -2.0, 0.75], log_w: [0.0, 0.0, 0.0],
        },
        Se3Case {
            upsilon: [0.4, -1.1, 2.3], omega: [2e-11, -3e-11, 1e-11],
            exp_q: [1e-11, -1.5e-11, 5e-12, 1.0], exp_t: [0.399999999971, -1.1000000000210002, 2.299999999995],
            log_u: [0.4, -1.1, 2.3], log_w: [2e-11, -3e-11, 1e-11],
        },
        Se3Case {
            upsilon: [-0.8, 0.3, 1.7], omega: [0.001, -0.002, 0.0015],
            exp_q: [0.000499999848958347, -0.000999999697916694, 0.0007499997734375205, 0.9999990937501368],
            exp_t: [-0.8019238405040661, 0.29854925504297847, 1.699348233726682],
            log_u: [-0.8, 0.29999999999999993, 1.7000000000000002],
            log_w: [0.0009999999999999998, -0.0019999999999999996, 0.0015],
        },
        Se3Case {
            upsilon: [1.0, -0.5, 2.0], omega: [0.3, -0.7, 0.5],
            exp_q: [0.14486605517938708, -0.3380207954185699, 0.2414434252989785, 0.8980316477169703],
            exp_t: [0.4101251498097943, -0.6649509328515697, 2.122993604121926],
            log_u: [0.9999999999999998, -0.5000000000000002, 1.9999999999999998],
            log_w: [0.29999999999999993, -0.6999999999999998, 0.49999999999999994],
        },
        Se3Case {
            upsilon: [0.7, -1.3, 0.9], omega: [-0.7249806123668754, 0.9666408164891671, 2.8999224494675016],
            exp_q: [-0.23076923076634615, 0.3076923076884615, 0.9230769230653846, 4.999999999851111e-6],
            exp_t: [0.8781136743217333, 0.6264129092996464, 0.30239078214721793],
            log_u: [0.6999999999999995, -1.2999999999999998, 0.8999999999999999],
            log_w: [-0.7249806123668754, 0.9666408164891672, 2.8999224494675016],
        },
    ];

    for case in CASES {
        let upsilon = Vec3F64::from_array(case.upsilon);
        let omega = Vec3F64::from_array(case.omega);
        let g = SE3F64::exp(upsilon, omega);

        assert_close(
            g.r.q,
            QuatF64::from_array(case.exp_q),
            F64_PARITY_TOL,
            "SE3F64 exp r parity",
        );
        assert_close(
            g.t,
            Vec3F64::from_array(case.exp_t),
            F64_PARITY_TOL,
            "SE3F64 exp t parity",
        );

        let (u_rt, w_rt) = g.log();
        assert_close(
            u_rt,
            Vec3F64::from_array(case.log_u),
            F64_PARITY_TOL,
            "SE3F64 log u parity",
        );
        assert_close(
            w_rt,
            Vec3F64::from_array(case.log_w),
            F64_PARITY_TOL,
            "SE3F64 log w parity",
        );
        assert_close(u_rt, upsilon, F64_ROUNDTRIP_TOL, "SE3F64 u roundtrip");
        assert_close(w_rt, omega, F64_ROUNDTRIP_TOL, "SE3F64 w roundtrip");
    }
}
