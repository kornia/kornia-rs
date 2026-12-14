//! Closed-form inverse left and right Jacobians of SO(3).

use kornia_algebra::{Mat3AF32, Mat3F64, Vec3AF32, Vec3F64, SO3F32, SO3F64};
use std::f64::consts::PI;

/// Off-axis directions, so that every entry of `v×` and `v×²` is non-zero.
const DIRECTIONS: [[f64; 3]; 3] = [[0.3, -0.5, 0.8], [-0.7, 0.2, 0.1], [0.0, 0.6, -0.8]];

/// Angles on both sides of the f64 (θ = 1e-2) and f32 (θ = 0.1) Taylor cutoffs, up to π.
const ANGLES: [f64; 16] = [
    0.0,
    1e-12,
    1e-9,
    1e-6,
    9.9e-3,
    1e-2,
    1.01e-2,
    0.0999,
    0.1,
    0.1001,
    0.5,
    1.0,
    2.0,
    3.0,
    PI - 1e-6,
    PI,
];

fn tangents() -> impl Iterator<Item = Vec3F64> {
    DIRECTIONS.into_iter().flat_map(|[x, y, z]| {
        let norm = (x * x + y * y + z * z).sqrt();
        ANGLES
            .into_iter()
            .map(move |a| Vec3F64::new(x * a / norm, y * a / norm, z * a / norm))
    })
}

fn max_abs_diff(a: Mat3F64, b: Mat3F64) -> f64 {
    let (a, b) = (a.to_cols_array(), b.to_cols_array());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn max_abs_diff_f32(a: Mat3AF32, b: Mat3F64) -> f64 {
    let (a, b) = (a.to_cols_array(), b.to_cols_array());
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - y).abs())
        .fold(0.0, f64::max)
}

fn from_rows(r: [[f64; 3]; 3]) -> Mat3F64 {
    Mat3F64::from_cols_array(&[
        r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2],
    ])
}

#[test]
fn inverse_jacobians_invert_forward_jacobians_f64() {
    for v in tangents() {
        let pairs = [
            (SO3F64::right_jacobian_inverse(v), SO3F64::right_jacobian(v)),
            (SO3F64::left_jacobian_inverse(v), SO3F64::left_jacobian(v)),
        ];
        for (inv, fwd) in pairs {
            for product in [inv * fwd, fwd * inv] {
                let err = max_abs_diff(product, Mat3F64::IDENTITY);
                assert!(err < 1e-12, "v = {v:?}: |J⁻¹·J − I| = {err:e}");
            }
        }
    }
}

#[test]
fn inverse_jacobians_match_reference_values() {
    // Inverse of the forward right Jacobian, computed in 60-digit decimal
    // arithmetic with sine and cosine from their Taylor series.
    let cases = [
        (
            Vec3F64::new(0.3, -0.5, 0.8),
            [
                [0.9245929686192389, -0.4127090502327126, -0.2296655196276599],
                [
                    0.38729094976728745,
                    0.9381492888674656,
                    -0.18389080062056679,
                ],
                [0.2703344803723401, 0.11610919937943319, 0.9711928194725182],
            ],
        ),
        // |v| = 3.108, close to π.
        (
            Vec3F64::new(1.1, -1.9, 2.2),
            [
                [0.1480566441559871, -1.310717350735383, -0.706011488622188],
                [0.889282649264617, 0.39002872155546997, -0.9714347014707662],
                [1.193988511377812, 0.1285652985292339, 0.5140394112227051],
            ],
        ),
    ];
    for (v, rows) in cases {
        let want = from_rows(rows);
        let right = max_abs_diff(SO3F64::right_jacobian_inverse(v), want);
        let left = max_abs_diff(SO3F64::left_jacobian_inverse(v), want.transpose());
        assert!(right < 1e-14, "v = {v:?}: right error {right:e}");
        assert!(left < 1e-14, "v = {v:?}: left error {left:e}");
    }
}

#[test]
fn left_inverse_is_right_inverse_of_negated_tangent() {
    for v in tangents() {
        assert_eq!(
            SO3F64::left_jacobian_inverse(v),
            SO3F64::right_jacobian_inverse(-v)
        );
        let v32 = Vec3AF32::new(v.x as f32, v.y as f32, v.z as f32);
        assert_eq!(
            SO3F32::left_jacobian_inverse(v32),
            SO3F32::right_jacobian_inverse(-v32)
        );
    }
}

#[test]
fn inverse_jacobians_map_perturbations_to_tangent_increments() {
    // Central differences of log(exp(v)·exp(ε)) and log(exp(ε)·exp(v)) in ε.
    const H: f64 = 1e-6;
    for v in tangents().filter(|v| v.length() <= 3.0) {
        let x = SO3F64::exp(v);
        for k in 0..3 {
            let mut e = [0.0; 3];
            e[k] = H;
            let eps = Vec3F64::new(e[0], e[1], e[2]);
            let right = (x * SO3F64::exp(eps)).log() - (x * SO3F64::exp(-eps)).log();
            let left = (SO3F64::exp(eps) * x).log() - (SO3F64::exp(-eps) * x).log();
            let want_right = SO3F64::right_jacobian_inverse(v).col(k);
            let want_left = SO3F64::left_jacobian_inverse(v).col(k);
            let err_right = (right / (2.0 * H) - Vec3F64::from(want_right)).length();
            let err_left = (left / (2.0 * H) - Vec3F64::from(want_left)).length();
            assert!(err_right < 1e-8, "v = {v:?}, column {k}: {err_right:e}");
            assert!(err_left < 1e-8, "v = {v:?}, column {k}: {err_left:e}");
        }
    }
}

#[test]
fn inverse_jacobians_f32_match_f64() {
    for v in tangents() {
        let v32 = Vec3AF32::new(v.x as f32, v.y as f32, v.z as f32);
        // The f64 reference sees the same rounded input as the f32 path.
        let v64 = Vec3F64::new(f64::from(v32.x), f64::from(v32.y), f64::from(v32.z));
        let pairs = [
            (
                SO3F32::right_jacobian_inverse(v32),
                SO3F64::right_jacobian_inverse(v64),
            ),
            (
                SO3F32::left_jacobian_inverse(v32),
                SO3F64::left_jacobian_inverse(v64),
            ),
        ];
        for (got, want) in pairs {
            let err = max_abs_diff_f32(got, want);
            assert!(err < 1e-5, "v = {v:?}: f32 error {err:e}");
        }
        let product = SO3F32::right_jacobian_inverse(v32) * SO3F32::right_jacobian(v32);
        let err = max_abs_diff_f32(product, Mat3F64::IDENTITY);
        assert!(err < 1e-5, "v = {v:?}: |J⁻¹·J − I| = {err:e} in f32");
    }
}
