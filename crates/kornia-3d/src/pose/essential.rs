//! # Essential Matrix
//!
//! The essential matrix E encodes epipolar geometry in **normalized (metric) space**:
//! `x̂2ᵀ E x̂1 = 0`, where x̂ = K⁻¹x are normalized image coordinates.
//!
//! - 5 DOF: 3 (rotation) + 2 (translation direction — scale is lost).
//! - Singular values: always **(σ, σ, 0)**. The two equal non-zero values come from the
//!   skew-symmetric factor `[t]×`, which treats both in-plane directions identically.
//!   The zero is because `t × t = 0`.
//! - `E = [t]× R`, where `[t]×` is the skew-symmetric matrix of t and R ∈ SO(3).
//!
//! ## The essential manifold
//!
//! The set of valid essential matrices `{[t]× R : R ∈ SO(3), ‖t‖ = 1}` is a
//! **5-dimensional smooth manifold** embedded in the 9-dimensional space of 3×3 matrices.
//!
//! It is NOT a group:
//! - No identity: t = 0 gives the zero matrix, which isn't on the manifold.
//! - No closed binary operation: the product of two essential matrices isn't essential.
//! - No Lie algebra (not a Lie group), though it has tangent spaces (it's a smooth manifold).
//!
//! It IS a **quotient of SE(3)**: the map `(R, t) → [t]× R` is surjective and many-to-one.
//! It collapses all translations along the same direction into one point, losing:
//! - **Scale**: (R, 2t) and (R, t) map to the same E (up to scale).
//! - **Sign**: (R, t) and (R, -t) give the same E up to sign.
//!
//! This is the same pattern as the SU(2) → SO(3) double cover — a quotient that loses
//! information recoverable only by additional constraints (triangulation for scale,
//! cheirality for sign).
//!
//! ## The fundamental group and why quotients exist
//!
//! The **fundamental group** π₁(X) of a space X captures its "loops that can't be
//! shrunk to a point." It explains why double covers and quotients arise:
//!
//! - **π₁(SO(3)) = Z₂**: there is exactly one non-trivial loop — a 360° rotation.
//!   You can't continuously deform it to the identity, but doing it twice (720°)
//!   IS contractible. This Z₂ is why the double cover SU(2) → SO(3) exists and
//!   why `q` and `-q` represent the same rotation.
//! - **π₁(SU(2)) = π₁(S³) = 0**: simply connected, every loop contracts. SU(2) is
//!   the **universal cover** of SO(3) — the "maximally unwound" version.
//! - **π₁(SO(2)) = Z**: the circle has infinitely many non-contractible loops
//!   (wind around once, twice, ...). Its universal cover is R (the real line), and
//!   `SO(2) ≅ R/2πZ` — another quotient.
//!
//! The essential manifold's quotient structure is analogous: SE(3) is "bigger" and
//! the essential manifold is what you get after collapsing the fibers of translation
//! scale and sign. The `enforce_essential_constraints` function projects back onto
//! the manifold, just as quaternion normalization projects back onto S³ ≅ SU(2).
//!
//! ## Decomposition
//!
//! SVD of E gives U, S, V. The 90° rotation embedded in `[t]×` is captured by the W
//! matrix. Decomposition yields 4 candidates: `R = U W Vᵀ` or `R = U Wᵀ Vᵀ`, each
//! with `t = ±u3` (third column of U). The correct candidate is selected by cheirality
//! check (triangulate, pick the one where points are in front of both cameras).
//!
//! ## Pitfalls
//!
//! - **Not `svd3_f64` or nalgebra's 3×3 SVD:** essential matrices always have (σ, σ, 0),
//!   and their projections need the small singular value accurately. `svd3_f64` uses an
//!   absolute Jacobi tolerance (wrong on small-scale input, #1283) and is wrong on nearly
//!   rank-1 input; nalgebra's 3×3 SVD works on `MᵀM` and loses half the digits of the small
//!   singular value (#1262). The internal `svd3_robust` (faer before #1661) uses one-sided
//!   Jacobi rotations on `M` itself with relative tolerances, and allocates nothing.
//! - **`enforce_essential_constraints`** projects onto the manifold by replacing singular
//!   values with (1, 1, 0), keeping U and V.

use kornia_algebra::{Mat3F64, Vec3F64};

/// Build an essential matrix from a fundamental matrix and camera intrinsics.
///
/// `E = K2ᵀ F K1`
pub fn essential_from_fundamental(f: &Mat3F64, k1: &Mat3F64, k2: &Mat3F64) -> Mat3F64 {
    k2.transpose() * *f * *k1
}

/// One-sided Jacobi rotations per sweep stop once every column pair is this
/// close to orthogonal (relative to the columns' norms).
const JACOBI_ORTHOGONALITY_TOL: f64 = 1e-15;
/// Jacobi sweeps at most; 3×3 inputs settle in a handful.
const JACOBI_MAX_SWEEPS: usize = 30;

/// SVD of a 3×3 matrix by one-sided (Hestenes) Jacobi rotations, returning
/// `(U, singular_values, V)` with `m = U diag(s) Vᵀ`, `s` in descending order
/// and `U`, `V` orthogonal.
///
/// Column pairs of `m` are rotated until mutually orthogonal; their norms are
/// the singular values. Repeated singular values (every essential matrix has
/// two) do not slow or destabilize the rotations, and the stopping test is
/// relative to the column norms, so the result does not depend on the scale
/// of `m`. It stays here rather than using `svd3_f64` (absolute tolerance,
/// #1283) or nalgebra (`MᵀM`, #1262); see the module's pitfalls. It
/// allocates nothing (the faer version it replaces allocated on every call).
/// The left vectors of zero singular values are completed orthonormally
/// (cross product).
///
/// An input whose largest entry lies outside `[1e-50, 1e50]` is scaled by it
/// first, so the result does not depend on the scale of `m` (from near the
/// smallest normal `f64` to near `f64::MAX`).
///
/// Returns `None` if `m` has a non-finite entry or is zero.
pub(crate) fn svd3_robust(m: &Mat3F64) -> Option<(Mat3F64, Vec3F64, Mat3F64)> {
    let mut a = m.to_cols_array();
    if !a.iter().all(|x| x.is_finite()) {
        return None;
    }
    // The column products overflow above about 1e77 and underflow below about
    // 1e-77; outside a safe range work on `m / max|mᵢⱼ|` and scale the
    // singular values back at the end. Ordinary inputs skip the division.
    let max = a.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
    if max == 0.0 {
        return None;
    }
    let scale = if (SVD_SAFE_MIN..=SVD_SAFE_MAX).contains(&max) {
        1.0
    } else {
        a.iter_mut().for_each(|x| *x /= max);
        max
    };
    let mut v = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
            for r in 0..3 {
                let (ap, aq) = (a[p * 3 + r], a[q * 3 + r]);
                alpha += ap * ap;
                beta += aq * aq;
                gamma += ap * aq;
            }
            if gamma == 0.0 || gamma.abs() <= JACOBI_ORTHOGONALITY_TOL * (alpha * beta).sqrt() {
                continue;
            }
            rotated = true;
            let zeta = (beta - alpha) / (2.0 * gamma);
            let t = if zeta == 0.0 {
                1.0
            } else {
                zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = c * t;
            for r in 0..3 {
                let (ap, aq) = (a[p * 3 + r], a[q * 3 + r]);
                a[p * 3 + r] = c * ap - sn * aq;
                a[q * 3 + r] = sn * ap + c * aq;
                let (vp, vq) = (v[p * 3 + r], v[q * 3 + r]);
                v[p * 3 + r] = c * vp - sn * vq;
                v[q * 3 + r] = sn * vp + c * vq;
            }
        }
        if !rotated {
            break;
        }
    }
    let col = |x: &[f64; 9], k: usize| Vec3F64::new(x[k * 3], x[k * 3 + 1], x[k * 3 + 2]);
    let norms = [
        col(&a, 0).length(),
        col(&a, 1).length(),
        col(&a, 2).length(),
    ];
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));
    let s = Vec3F64::new(norms[order[0]], norms[order[1]], norms[order[2]]);
    if s.x.is_nan() || s.x <= 0.0 {
        return None;
    }
    let u0 = col(&a, order[0]) * (1.0 / s.x);
    let u1 = if s.y > SINGULAR_RELATIVE_TOL * s.x {
        col(&a, order[1]) * (1.0 / s.y)
    } else {
        // Any unit vector orthogonal to u0.
        let e = if u0.x.abs() < 0.9 {
            Vec3F64::new(1.0, 0.0, 0.0)
        } else {
            Vec3F64::new(0.0, 1.0, 0.0)
        };
        e - u0 * u0.dot(e)
    };
    let u1 = (u1 - u0 * u0.dot(u1)).normalize();
    let u2 = if s.z > THIRD_SINGULAR_RELATIVE_TOL * s.x {
        let w = col(&a, order[2]) * (1.0 / s.z);
        (w - u0 * u0.dot(w) - u1 * u1.dot(w)).normalize()
    } else {
        u0.cross(u1)
    };
    let u = Mat3F64::from_cols(u0, u1, u2);
    let vm = Mat3F64::from_cols(col(&v, order[0]), col(&v, order[1]), col(&v, order[2]));
    let finite = u
        .to_cols_array()
        .iter()
        .chain(vm.to_cols_array().iter())
        .all(|x| x.is_finite());
    finite.then_some((u, s * scale, vm))
}

/// Largest entry magnitudes [`svd3_robust`] factors without rescaling; the
/// Jacobi column products stay in range well inside them.
const SVD_SAFE_MIN: f64 = 1e-50;
const SVD_SAFE_MAX: f64 = 1e50;
/// Below this fraction of the largest singular value the second left vector
/// is completed rather than read from the rotated column.
const SINGULAR_RELATIVE_TOL: f64 = 1e-15;
/// Below this fraction the third left vector is the cross product of the
/// first two (a rank-two input, such as an essential matrix).
const THIRD_SINGULAR_RELATIVE_TOL: f64 = 1e-12;

/// Enforce the (1,1,0) singular value constraint on an essential matrix.
///
/// Returns `None` if the SVD of `e` fails (input contains NaN or Inf).
pub fn enforce_essential_constraints(e: &Mat3F64) -> Option<Mat3F64> {
    let (u, _s, v) = svd3_robust(e)?;
    let s_mat = Mat3F64::from_cols(
        Vec3F64::new(1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(0.0, 0.0, 0.0),
    );
    Some(u * s_mat * v.transpose())
}

/// Decompose an essential matrix into four possible (R, t) solutions.
///
/// Returns the array of candidate poses, or `None` if the SVD fails.
pub fn decompose_essential(e: &Mat3F64) -> Option<[(Mat3F64, Vec3F64); 4]> {
    let (mut u, _s, mut v) = svd3_robust(e)?;

    if u.determinant() < 0.0 {
        u.z_axis = -u.z_axis;
    }
    if v.determinant() < 0.0 {
        v.z_axis = -v.z_axis;
    }

    let w = Mat3F64::from_cols(
        Vec3F64::new(0.0, 1.0, 0.0),
        Vec3F64::new(-1.0, 0.0, 0.0),
        Vec3F64::new(0.0, 0.0, 1.0),
    );
    let vt = v.transpose();

    let r1 = u * w * vt;
    let r2 = u * w.transpose() * vt;

    let t = u.z_axis();
    let t_neg = -t;

    Some([(r1, t), (r1, t_neg), (r2, t), (r2, t_neg)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::frobenius_norm33;
    use kornia_algebra::Vec2F64;

    fn skew(t: Vec3F64) -> Mat3F64 {
        Mat3F64::from_cols(
            Vec3F64::new(0.0, t.z, -t.y),
            Vec3F64::new(-t.z, 0.0, t.x),
            Vec3F64::new(t.y, -t.x, 0.0),
        )
    }

    fn max_abs_diff(a: &Mat3F64, b: &Mat3F64) -> f64 {
        let (a, b): ([f64; 9], [f64; 9]) = ((*a).into(), (*b).into());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Asserts the structure of a decomposition of `e`, in any order: two
    /// distinct proper rotations, each paired with `t` and `-t`; every
    /// candidate gives back `[t]ₓ R = ±E` for `E` scaled to `‖E‖_F = √2`; and
    /// `(r_true, t_true)` is one of them, sign included. A wrong sign or
    /// component of `t` fails the last two checks.
    fn assert_decomposition(
        candidates: &[(Mat3F64, Vec3F64); 4],
        e: &Mat3F64,
        r_true: &Mat3F64,
        t_true: Vec3F64,
        tol: f64,
    ) {
        for (r, tc) in candidates {
            let partners = candidates
                .iter()
                .filter(|(r2, t2)| max_abs_diff(r, r2) < tol && (*t2 + *tc).length() < tol)
                .count();
            assert_eq!(partners, 1, "({r:?}, {tc:?}) has no single (R, -t) partner");
        }
        let (ra, _) = candidates[0];
        let same_rotation = candidates
            .iter()
            .filter(|(r, _)| max_abs_diff(r, &ra) < tol)
            .count();
        assert_eq!(same_rotation, 2, "two distinct rotations: {candidates:?}");

        let e_unit = (2f64.sqrt() / frobenius_norm33(&e.to_cols_array_2d())) * *e;
        for (r, tc) in candidates {
            assert!(
                (r.determinant() - 1.0).abs() < tol,
                "det {}",
                r.determinant()
            );
            assert!(max_abs_diff(&(r.transpose() * *r), &Mat3F64::IDENTITY) < tol);
            let te = skew(*tc) * *r;
            let d = max_abs_diff(&te, &e_unit).min(max_abs_diff(&te, &(-1.0 * e_unit)));
            assert!(d < tol, "[t]x R of ({r:?}, {tc:?}) is {d:.3e} off ±E");
        }
        assert!(
            candidates
                .iter()
                .any(|(r, tc)| max_abs_diff(r, r_true) < tol && (*tc - t_true).length() < tol),
            "no candidate is (R, t) = ({r_true:?}, {t_true:?}): {candidates:?}"
        );
    }

    #[test]
    fn test_decompose_essential_identity_rotation() -> Result<(), &'static str> {
        let r = Mat3F64::IDENTITY;
        // Every component of t non-zero, so a sign error in any of them shows.
        let t = Vec3F64::new(1.0, 0.3, 0.5).normalize();
        let e = skew(t) * r;

        let candidates = decompose_essential(&e).ok_or("SVD failed")?;
        assert_decomposition(&candidates, &e, &r, t, 1e-12);
        Ok(())
    }

    /// End-to-end test: known (R, t, K) → generate correspondences → F → E → decompose → verify R, t.
    #[test]
    fn test_fundamental_to_essential_to_pose_round_trip() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::pose::fundamental::{fundamental_8point, sampson_distance};

        // Known camera intrinsics
        let k = Mat3F64::from_cols(
            Vec3F64::new(500.0, 0.0, 0.0),
            Vec3F64::new(0.0, 500.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let k_inv = k.inverse();

        // Known rotation (small rotation around Y axis) and translation
        let angle = 0.1_f64; // ~5.7 degrees
        let r_true = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t_true = Vec3F64::new(1.0, -0.15, 0.2);
        let t_true_norm = t_true.length();
        let t_true_unit = Vec3F64::new(
            t_true.x / t_true_norm,
            t_true.y / t_true_norm,
            t_true.z / t_true_norm,
        );

        // E = [t]_x * R
        let e_true = skew(t_true_unit) * r_true;

        // F = K^{-T} * E * K^{-1}
        let f_true = k.inverse().transpose() * e_true * k_inv;

        // Generate 3D points in front of both cameras
        let points_3d = vec![
            Vec3F64::new(-0.5, -0.3, 4.0),
            Vec3F64::new(0.4, -0.2, 3.5),
            Vec3F64::new(-0.3, 0.5, 5.0),
            Vec3F64::new(0.6, 0.4, 4.5),
            Vec3F64::new(-0.1, -0.6, 3.0),
            Vec3F64::new(0.2, 0.3, 6.0),
            Vec3F64::new(-0.4, 0.1, 3.8),
            Vec3F64::new(0.5, -0.5, 4.2),
            Vec3F64::new(0.0, 0.0, 5.5),
            Vec3F64::new(-0.2, 0.4, 4.8),
        ];

        // Project into camera 1 (P1 = K[I|0]) and camera 2 (P2 = K[R|t])
        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        for p in &points_3d {
            // Camera 1: project [I|0]
            let p1 = k * *p;
            x1.push(Vec2F64::new(p1.x / p1.z, p1.y / p1.z));

            // Camera 2: project [R|t]
            let p2_cam = r_true * *p + t_true;
            let p2 = k * p2_cam;
            x2.push(Vec2F64::new(p2.x / p2.z, p2.y / p2.z));
        }

        // Verify the generated data satisfies x2^T F x1 = 0
        for i in 0..x1.len() {
            let d = sampson_distance(&f_true, &x1[i], &x2[i]);
            assert!(d < 1e-6, "ground truth Sampson distance {i}: {d}");
        }

        // Estimate F from correspondences
        let f_est = fundamental_8point(&x1, &x2)?;

        // Verify epipolar constraint with estimated F
        for i in 0..x1.len() {
            let d = sampson_distance(&f_est, &x1[i], &x2[i]);
            assert!(d < 1e-4, "estimated Sampson distance {i}: {d}");
        }

        // F → E → decompose
        let e = essential_from_fundamental(&f_est, &k, &k);
        let e = enforce_essential_constraints(&e)
            .ok_or("SVD failed in enforce_essential_constraints")?;
        let candidates = decompose_essential(&e).ok_or("SVD failed in decompose_essential")?;

        // Exact data: the candidates hold (R_true, t_true) to round-off.
        assert_decomposition(&candidates, &e, &r_true, t_true_unit, 1e-9);
        Ok(())
    }

    #[test]
    fn test_enforce_essential_constraints_rank2() -> Result<(), &'static str> {
        let e = Mat3F64::from_cols(
            Vec3F64::new(0.1, 0.2, -0.3),
            Vec3F64::new(0.4, -0.1, 0.2),
            Vec3F64::new(-0.2, 0.5, 0.3),
        );
        let e_fixed = enforce_essential_constraints(&e).ok_or("SVD failed in enforce")?;
        let (_u, s, _v) = svd3_robust(&e_fixed).ok_or("SVD failed in svd3_robust")?;
        assert!(s.z.abs() < 1e-6);
        assert!((s.x - s.y).abs() < 1e-6);
        Ok(())
    }

    /// The Jacobi SVD reconstructs its input, has orthogonal factors and the
    /// singular values of nalgebra's SVD, including the repeated singular
    /// values of essential matrices and rank-one inputs.
    #[test]
    fn svd3_robust_matches_nalgebra() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for case in 0..400 {
            let mut m = Mat3F64::from_cols_array(&[
                rnd(),
                rnd(),
                rnd(),
                rnd(),
                rnd(),
                rnd(),
                rnd(),
                rnd(),
                rnd(),
            ]);
            match case % 4 {
                1 | 2 => {
                    let r = crate::pose::lm_pose::so3_exp(Vec3F64::new(rnd(), rnd(), rnd()));
                    let t = Vec3F64::new(rnd(), rnd(), rnd()).normalize();
                    let e = crate::pose::lm_pose::hat(t) * r;
                    // Exact essential, or perturbed by 1e-3.
                    m = if case % 4 == 1 { e } else { e + m * 1e-3 };
                }
                3 => {
                    let a = Vec3F64::new(rnd(), rnd(), rnd());
                    let b = Vec3F64::new(rnd(), rnd(), rnd());
                    m = Mat3F64::from_cols(a * b.x, a * b.y, a * b.z);
                }
                _ => {}
            }
            let (u, s, v) = svd3_robust(&m).expect("finite non-zero input");
            let arr = m.to_cols_array();
            let reference = nalgebra::Matrix3::from_column_slice(&arr)
                .svd(false, false)
                .singular_values;
            let mut sref = [reference[0], reference[1], reference[2]];
            sref.sort_by(|a, b| b.total_cmp(a));
            let scale = s.x;
            let rec = u * Mat3F64::from_diagonal(s) * v.transpose();
            let max_abs = |a: Mat3F64| {
                a.to_cols_array()
                    .iter()
                    .fold(0.0f64, |acc, x| acc.max(x.abs()))
            };
            assert!(
                max_abs(rec - m) <= 1e-12 * scale,
                "case {case}: reconstruction"
            );
            for (a, b) in [s.x, s.y, s.z].iter().zip(sref) {
                assert!(
                    (a - b).abs() <= 1e-12 * scale,
                    "case {case}: {s:?} vs {sref:?}"
                );
            }
            assert!(
                max_abs(u.transpose() * u - Mat3F64::IDENTITY) < 1e-12,
                "case {case}: U"
            );
            assert!(
                max_abs(v.transpose() * v - Mat3F64::IDENTITY) < 1e-12,
                "case {case}: V"
            );
            assert!(s.x >= s.y && s.y >= s.z, "case {case}: order");
        }
        assert!(svd3_robust(&Mat3F64::ZERO).is_none());
    }

    /// Scaling the input scales the singular values and nothing else, from
    /// near the smallest normal `f64` to near the largest (unscaled column
    /// products overflow above about 1e77 and underflow below 1e-154).
    #[test]
    fn svd3_robust_does_not_depend_on_scale() {
        let r = crate::pose::lm_pose::so3_exp(Vec3F64::new(0.3, -0.2, 0.5));
        let e = crate::pose::lm_pose::hat(Vec3F64::new(0.6, 0.0, 0.8)) * r;
        let general = Mat3F64::from_cols_array(&[0.4, -0.3, 0.2, 0.1, 0.5, -0.6, -0.2, 0.7, 0.3]);
        let max_abs = |a: Mat3F64| {
            a.to_cols_array()
                .iter()
                .fold(0.0f64, |acc, x| acc.max(x.abs()))
        };
        for m in [e, general] {
            let (_, s1, _) = svd3_robust(&m).expect("unit scale");
            for k in [1e-300, 1e-200, 1e-100, 1e80, 1e100, 1e200, 1e300] {
                let mk = m * k;
                let (u, s, v) = svd3_robust(&mk).unwrap_or_else(|| panic!("scale {k:e}"));
                let rec = u * Mat3F64::from_diagonal(s) * v.transpose();
                assert!(
                    max_abs(rec - mk) <= 1e-12 * s.x,
                    "scale {k:e}: reconstruction"
                );
                for (a, b) in [s.x / k, s.y / k, s.z / k].iter().zip([s1.x, s1.y, s1.z]) {
                    assert!(
                        (a - b).abs() <= 1e-12 * s1.x,
                        "scale {k:e}: {s:?} vs {s1:?}"
                    );
                }
            }
        }
    }
}
