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
//! - **Repeated singular values break Jacobi SVD**: essential matrices always have
//!   (σ, σ, 0). The internal `svd3_robust` uses faer instead of `svd3_f64` for this reason.
//! - **`enforce_essential_constraints`** projects onto the manifold by replacing singular
//!   values with (1, 1, 0), keeping U and V.

use kornia_algebra::{Mat3F64, Vec3F64};

/// Build an essential matrix from a fundamental matrix and camera intrinsics.
///
/// `E = K2ᵀ F K1`
pub fn essential_from_fundamental(f: &Mat3F64, k1: &Mat3F64, k2: &Mat3F64) -> Mat3F64 {
    k2.transpose() * *f * *k1
}

/// Perform SVD of a 3x3 matrix using faer, returning (U, singular_values, V).
/// TODO: temporary workaround until svd3_f64 is fixed to handle repeated
/// singular values: https://github.com/kornia/kornia-rs/issues/696
pub(crate) fn svd3_robust(m: &Mat3F64) -> Option<(Mat3F64, Vec3F64, Mat3F64)> {
    let arr: [f64; 9] = (*m).into();
    let a = faer::Mat::<f64>::from_fn(3, 3, |i, j| arr[j * 3 + i]);
    let svd = a.svd().ok()?;

    let u_f = svd.U();
    let v_f = svd.V();
    let s_f = svd.S();

    let u = Mat3F64::from_cols(
        Vec3F64::new(u_f[(0, 0)], u_f[(1, 0)], u_f[(2, 0)]),
        Vec3F64::new(u_f[(0, 1)], u_f[(1, 1)], u_f[(2, 1)]),
        Vec3F64::new(u_f[(0, 2)], u_f[(1, 2)], u_f[(2, 2)]),
    );
    let s = Vec3F64::new(s_f[0], s_f[1], s_f[2]);
    let v = Mat3F64::from_cols(
        Vec3F64::new(v_f[(0, 0)], v_f[(1, 0)], v_f[(2, 0)]),
        Vec3F64::new(v_f[(0, 1)], v_f[(1, 1)], v_f[(2, 1)]),
        Vec3F64::new(v_f[(0, 2)], v_f[(1, 2)], v_f[(2, 2)]),
    );
    Some((u, s, v))
}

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
}
