//! # Nistér 5-point essential-matrix solver
//!
//! Recovers up to 10 candidate essential matrices from 5 normalized (metric)
//! point correspondences. The classic 8-point algorithm recovers a fundamental
//! matrix in pixel space and projects onto the essential manifold *after*
//! decomposition; that final projection loses structure because the (σ, σ, 0)
//! singular profile is enforced by clipping rather than by construction. The
//! 5-point method stays on the essential manifold throughout, so it gives
//! markedly better rotation recovery on small-motion or narrow-baseline pairs.
//!
//! ## Algorithm (Nistér 2004, Stewenius-style formulation)
//!
//! 1. **Null-space**: each correspondence `x̂2ᵀ E x̂1 = 0` is a linear
//!    constraint in the 9 entries of E. Five correspondences give a 5×9
//!    matrix whose null-space is 4-dimensional, taken from a Householder QR
//!    of its transpose with column pivoting. Write
//!    `E(x, y, z, w) = x·X + y·Y + z·Z + w·W` for four basis vec9s `X,Y,Z,W`,
//!    turned so that `w ≠ 0` for a sideways motion with any roll about the
//!    optical axis.
//! 2. **Essential constraints**: any valid E must satisfy
//!    (a) `det(E) = 0` — one cubic in `(x, y, z, w)`.
//!    (b) `2 E Eᵀ E − tr(E Eᵀ) E = 0` — nine cubics (matrix equation).
//!    Setting `w = 1` without loss of generality leaves 10 cubics in
//!    `(x, y, z)`. Each cubic has 20 monomials of degree ≤ 3, yielding a
//!    10×20 coefficient matrix.
//! 3. **Elimination**: Gauss-Jordan reduces the matrix so that the final
//!    rows' leading monomials are all in z only. Rearranging produces a
//!    10×10 polynomial matrix in z whose determinant is a degree-10
//!    univariate polynomial.
//! 4. **Action matrix**: build the 10×10 matrix `M_z` of multiplication-by-z
//!    in the quotient-algebra basis `{1, x, y, z, x², xy, xz, y², yz, z²}`.
//!    Every solution of the system appears as a **right eigenvector** of
//!    `M_z` with eigenvalue = the solution's `z*` coordinate.
//! 5. **Real roots**: Householder reduction to upper Hessenberg form, then the
//!    characteristic polynomial of that form by the Hessenberg determinant
//!    recursion (not Faddeev–Leverrier, whose cancellation fails when the
//!    null-basis orientation spreads the coefficients over 10³²), with `z`
//!    rescaled by a root bound; its real roots by Sturm bracketing and
//!    safeguarded Newton. If that cannot run, the Francis double-shift QR
//!    iteration of EISPACK `hqr` on the Hessenberg form supplies the real
//!    eigenvalues instead. Each real root is a candidate `z*`.
//! 6. **Back-substitute**: for each real `z*`, recover `(x, y)` from the
//!    eigenvector of `M_z − z*·I`: its four trivial rows fix
//!    `(z, xz, yz, z²)`, leaving a 6×5 least-squares solve (the full 9×9
//!    solve as fallback).
//! 7. **Assemble**: `E = x·X + y·Y + z·Z + W` for each real solution.
//!
//! ## Monomial ordering
//!
//! The 20 monomials of degree ≤ 3 in three variables are indexed below.
//! This order is used consistently across the polynomial products and the
//! 10×20 constraint-matrix rows.
//!
//! | idx | monomial |
//! |-----|----------|
//! | 0   | 1        |
//! | 1   | x        |
//! | 2   | y        |
//! | 3   | z        |
//! | 4   | x²       |
//! | 5   | xy       |
//! | 6   | xz       |
//! | 7   | y²       |
//! | 8   | yz       |
//! | 9   | z²       |
//! | 10  | x³       |
//! | 11  | x²y      |
//! | 12  | x²z      |
//! | 13  | xy²      |
//! | 14  | xyz      |
//! | 15  | xz²      |
//! | 16  | y³       |
//! | 17  | y²z      |
//! | 18  | yz²      |
//! | 19  | z³       |
//!
//! ## When to prefer 5-point
//!
//! - **Few inliers**. A five-match sample is more likely to contain only
//!   inliers than a seven- or eight-match sample. See
//!   [`crate::pose::ransac_essential_5pt`] for the draw-count comparison.
//! - **Low parallax / small motion**: the 8-point F → E projection can leave
//!   significant rotation error when the baseline is short; 5-point's exact
//!   manifold parameterization shaves the rotation error by 2-10× on SLAM
//!   bootstrap pairs.
//! - **Always prefer over 7-point** when you have calibrated intrinsics: K is
//!   already known, so there's no reason to pay the extra F-space DOF.

#![allow(clippy::needless_range_loop)]

use super::fundamental::{apply_reflector_col, householder_step};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};

// ──────────────────────────────────────────────────────────────────────────
// Row kernels for the Gauss-Jordan elimination of the 10×20 constraint
// matrix, which runs once per RANSAC draw: NEON on aarch64, AVX2 on x86_64
// when the CPU reports it (the fused subtract also needs FMA), and a scalar
// loop otherwise.
// ──────────────────────────────────────────────────────────────────────────

/// `out[k] = s * src[k]` for k in 0..20 (NEON-vectorized).
#[inline(always)]
fn row20_scale(src: &[f64; 20], s: f64) -> [f64; 20] {
    let mut out = [0.0f64; 20];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `k` is an even number below 20, so
    // each two-lane access ends inside the 20 entries of `src` and `out`.
    unsafe {
        use std::arch::aarch64::*;
        let op = out.as_mut_ptr();
        let sp = src.as_ptr();
        let ss = vdupq_n_f64(s);
        let mut k = 0usize;
        while k < 20 {
            let a = vld1q_f64(sp.add(k));
            vst1q_f64(op.add(k), vmulq_f64(a, ss));
            k += 2;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if kornia_imgproc::simd::cpu_features().has_avx2 {
            // SAFETY: this CPU has AVX2, the only feature the kernel is compiled for.
            unsafe { row20_scale_avx2(&mut out, src, s) };
            return out;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for k in 0..20 {
            out[k] = src[k] * s;
        }
    }
    out
}

/// `dst[k] -= factor * src[k]` for k in 0..20 via `vfmaq_f64` (fused
/// multiply-subtract). Single-rounded on A78AE, 1/cycle throughput.
#[inline(always)]
fn row20_fma_sub(dst: &mut [f64; 20], src: &[f64; 20], factor: f64) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `k` is an even number below 20, so
    // each two-lane access ends inside the 20 entries of `src` and `dst`.
    unsafe {
        use std::arch::aarch64::*;
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let neg_f = vdupq_n_f64(-factor);
        let mut k = 0usize;
        while k < 20 {
            let d = vld1q_f64(dp.add(k));
            let s = vld1q_f64(sp.add(k));
            // d + (-factor) * s = d - factor * s
            vst1q_f64(dp.add(k), vfmaq_f64(d, s, neg_f));
            k += 2;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::ransac::residuals::x86_simd() {
            // SAFETY: `x86_simd` confirmed that this CPU has AVX2 and FMA.
            unsafe { row20_fma_sub_avx2(dst, src, factor) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for k in 0..20 {
            dst[k] -= factor * src[k];
        }
    }
}

/// AVX2 path of [`row20_scale`]: `out[k] = s * src[k]`, four lanes at a time.
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row20_scale_avx2(out: &mut [f64; 20], src: &[f64; 20], s: f64) {
    use std::arch::x86_64::*;
    let op = out.as_mut_ptr();
    let sp = src.as_ptr();
    let ss = _mm256_set1_pd(s);
    let mut k = 0usize;
    while k < 20 {
        // SAFETY: `k` is a multiple of 4 below 20, so `k + 4 <= 20`, the length
        // of both arrays; the unaligned load and store accept any address.
        unsafe {
            let a = _mm256_loadu_pd(sp.add(k));
            _mm256_storeu_pd(op.add(k), _mm256_mul_pd(a, ss));
        }
        k += 4;
    }
}

/// AVX2 path of [`row20_fma_sub`]: `dst[k] -= factor * src[k]`, fused, four
/// lanes at a time.
///
/// # Safety
///
/// The CPU must support both AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row20_fma_sub_avx2(dst: &mut [f64; 20], src: &[f64; 20], factor: f64) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let fv = _mm256_set1_pd(factor);
    let mut k = 0usize;
    while k < 20 {
        // SAFETY: `k` is a multiple of 4 below 20, so `k + 4 <= 20`, the length
        // of both arrays; the unaligned loads and store accept any address.
        unsafe {
            let d = _mm256_loadu_pd(dp.add(k));
            let s = _mm256_loadu_pd(sp.add(k));
            // d - factor * s == fnmadd(factor, s, d)
            _mm256_storeu_pd(dp.add(k), _mm256_fnmadd_pd(fv, s, d));
        }
        k += 4;
    }
}

/// Degrees `[a, b, c]` of each monomial `xᵃ yᵇ zᶜ` in our 20-element basis.
///
/// Indexed by the monomial order declared in the module docs. Used by
/// `Poly3D::mul` to look up the product-monomial index.
#[cfg(test)]
const DEGREES: [[u8; 3]; 20] = [
    [0, 0, 0], // 1
    [1, 0, 0], // x
    [0, 1, 0], // y
    [0, 0, 1], // z
    [2, 0, 0], // x²
    [1, 1, 0], // xy
    [1, 0, 1], // xz
    [0, 2, 0], // y²
    [0, 1, 1], // yz
    [0, 0, 2], // z²
    [3, 0, 0], // x³
    [2, 1, 0], // x²y
    [2, 0, 1], // x²z
    [1, 2, 0], // xy²
    [1, 1, 1], // xyz
    [1, 0, 2], // xz²
    [0, 3, 0], // y³
    [0, 2, 1], // y²z
    [0, 1, 2], // yz²
    [0, 0, 3], // z³
];

/// Dense polynomial of total degree ≤ 3 in 3 variables (`x, y, z`).
///
/// Stored as 20 f64 coefficients in the order declared by [`DEGREES`].
/// Enough to express every polynomial that appears in Nistér's 10 cubic
/// constraints — the input bases are degree-1 and all products stay ≤ 3.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
struct Poly3D {
    c: [f64; 20],
}

#[cfg(test)]
impl Poly3D {
    const ZERO: Poly3D = Poly3D { c: [0.0; 20] };

    /// Degree-1 polynomial `a·x + b·y + c·z + d`.
    fn linear(a: f64, b: f64, c: f64, d: f64) -> Self {
        let mut p = Self::ZERO;
        p.c[0] = d;
        p.c[1] = a;
        p.c[2] = b;
        p.c[3] = c;
        p
    }

    fn add_assign(&mut self, other: &Poly3D) {
        for (a, b) in self.c.iter_mut().zip(&other.c) {
            *a += b;
        }
    }

    fn sub_assign(&mut self, other: &Poly3D) {
        for (a, b) in self.c.iter_mut().zip(&other.c) {
            *a -= b;
        }
    }

    #[inline(always)]
    fn scale(&self, s: f64) -> Poly3D {
        Poly3D {
            c: row20_scale(&self.c, s),
        }
    }

    /// Polynomial product, silently dropping terms of degree > 3.
    /// For Nistér's 10 constraints every intermediate product stays ≤ 3,
    /// so the drop never fires on valid input.
    fn mul(&self, other: &Poly3D) -> Poly3D {
        let mut out = Poly3D::ZERO;
        for i in 0..20 {
            let a = self.c[i];
            if a == 0.0 {
                continue;
            }
            let di = DEGREES[i];
            for j in 0..20 {
                let b = other.c[j];
                if b == 0.0 {
                    continue;
                }
                let dj = DEGREES[j];
                let d = [di[0] + dj[0], di[1] + dj[1], di[2] + dj[2]];
                if d[0] + d[1] + d[2] > 3 {
                    continue;
                }
                // Linear search is fine — 20 entries, well-predicted.
                let mut k = 0;
                while k < 20 && DEGREES[k] != d {
                    k += 1;
                }
                if k < 20 {
                    out.c[k] += a * b;
                }
            }
        }
        out
    }
}

/// The generic `Poly3D` construction [`build_constraint_matrix`] replaced;
/// the reference for the bit-equality test.
#[cfg(test)]
fn build_constraint_matrix_generic(null_basis: &[[f64; 9]; 4]) -> [[f64; 20]; 10] {
    // Each entry E[i][j] is a degree-1 polynomial in (x, y, z):
    //   E[i][j] = X[i][j]·x + Y[i][j]·y + Z[i][j]·z + W[i][j]·1.
    // The null-space basis is stored as row-major [e00, e01, e02, e10, ...]
    // so null_basis[k][3*i + j] is the k-th basis vector's (i, j) entry.
    let mut e_poly = [[Poly3D::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let idx = 3 * i + j;
            e_poly[i][j] = Poly3D::linear(
                null_basis[0][idx],
                null_basis[1][idx],
                null_basis[2][idx],
                null_basis[3][idx],
            );
        }
    }

    // EEt[i][j] = Σ_k E[i][k] * E[j][k].
    let mut eet = [[Poly3D::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = Poly3D::ZERO;
            for k in 0..3 {
                let prod = e_poly[i][k].mul(&e_poly[j][k]);
                s.add_assign(&prod);
            }
            eet[i][j] = s;
        }
    }

    // trace(E Eᵀ).
    let mut trace = Poly3D::ZERO;
    for i in 0..3 {
        trace.add_assign(&eet[i][i]);
    }
    let half_trace = trace.scale(0.5);

    // B[i][j] = (E Eᵀ - 0.5 tr(E Eᵀ) I) E ; the trace constraint is
    //   2 E Eᵀ E - tr(E Eᵀ) E = 0  ⇔  B = 0 (factor of 2 divided out).
    let mut b = [[Poly3D::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = Poly3D::ZERO;
            for k in 0..3 {
                let mut m = eet[i][k];
                if i == k {
                    m.sub_assign(&half_trace);
                }
                let prod = m.mul(&e_poly[k][j]);
                s.add_assign(&prod);
            }
            b[i][j] = s;
        }
    }

    // det(E). Use cofactor expansion across row 0.
    let m01 = e_poly[1][1].mul(&e_poly[2][2]);
    let m02 = e_poly[1][2].mul(&e_poly[2][1]);
    let mut minor0 = m01;
    minor0.sub_assign(&m02);

    let m11 = e_poly[1][0].mul(&e_poly[2][2]);
    let m12 = e_poly[1][2].mul(&e_poly[2][0]);
    let mut minor1 = m11;
    minor1.sub_assign(&m12);

    let m21 = e_poly[1][0].mul(&e_poly[2][1]);
    let m22 = e_poly[1][1].mul(&e_poly[2][0]);
    let mut minor2 = m21;
    minor2.sub_assign(&m22);

    let t0 = e_poly[0][0].mul(&minor0);
    let t1 = e_poly[0][1].mul(&minor1);
    let t2 = e_poly[0][2].mul(&minor2);
    let mut det = t0;
    det.sub_assign(&t1);
    det.add_assign(&t2);

    // Stack the 10 constraints into rows of the 10×20 matrix. Row 0 is the
    // det; rows 1..10 are the nine entries of B in row-major order. Other
    // orderings work; Nistér's paper picks a specific one to make the
    // subsequent elimination structure clean. Our Gauss-Jordan below does
    // full row-reduction so the exact row order is irrelevant for
    // correctness (it can affect the numerics of ill-conditioned inputs).
    let mut mat = [[0.0f64; 20]; 10];
    for k in 0..20 {
        mat[0][k] = det.c[k];
    }
    for i in 0..3 {
        for j in 0..3 {
            let row = 1 + 3 * i + j;
            for k in 0..20 {
                mat[row][k] = b[i][j].c[k];
            }
        }
    }
    mat
}

/// Compute the 4-dimensional null-space of the 5×9 epipolar constraint
/// matrix built from 5 normalized correspondences.
///
/// Returns `None` when the sample is degenerate (e.g. all five correspondences
/// lie on a common epipolar plane or are duplicated) so the null-space has
/// rank < 4. Each returned basis vector is a 9-tuple of row-major E entries
/// `[E₀₀, E₀₁, E₀₂, E₁₀, E₁₁, E₁₂, E₂₀, E₂₁, E₂₂]`.
fn null_space_5x9(x1: &[Vec2F64; 5], x2: &[Vec2F64; 5]) -> Option<[[f64; 9]; 4]> {
    // Row i of the 5×9 constraint matrix A encodes x̂2ᵀ E x̂1 = 0. For
    // x̂1 = (u1, v1, 1), x̂2 = (u2, v2, 1):
    //   [u1 u2, v1 u2, u2, u1 v2, v1 v2, v2, u1, v1, 1] · vec(E) = 0.
    // Stored as the five columns of Aᵀ (9×5).
    let mut cols: [[f64; 9]; 5] = std::array::from_fn(|i| {
        let (u1, v1) = (x1[i].x, x1[i].y);
        let (u2, v2) = (x2[i].x, x2[i].y);
        [u1 * u2, v1 * u2, u2, u1 * v2, v1 * v2, v2, u1, v1, 1.0]
    });
    // A non-finite correspondence has no null space to find; rejecting it here
    // keeps it out of the iterative eigenvalue solve, as the eight-point
    // solver does.
    if cols.as_flattened().iter().any(|v| !v.is_finite()) {
        return None;
    }

    // Householder QR with column pivoting, Aᵀ P = Q R, through the
    // eight-point solver's `householder_step` (unit reflectors H = I − 2 u uᵀ). The last four columns of Q span ker(A) when
    // rank(A) = 5; pivoting only reorders the five correspondences, which
    // leaves ker(A) unchanged, and makes |r₄₄| / |r₀₀| a rank-revealing
    // estimate of σ₄ / σ₀.
    let mut us = [[0.0f64; 9]; 5];
    let mut r_diag = [0.0f64; 5];
    for k in 0..5 {
        let tail_norm2 = |c: &[f64; 9]| c[k..].iter().map(|v| v * v).sum::<f64>();
        let mut piv = k;
        let mut best = tail_norm2(&cols[k]);
        for j in (k + 1)..5 {
            let n2 = tail_norm2(&cols[j]);
            if n2 > best {
                best = n2;
                piv = j;
            }
        }
        cols.swap(k, piv);
        r_diag[k] = householder_step(&mut cols, k, 0.0, &mut us[k])?;
    }

    // A degenerate sample (the null space has dimension > 4) is rejected.
    if r_diag[4].abs() < NULL_SPACE_RANK_TOL * r_diag[0].abs().max(1e-30) {
        return None;
    }

    // Basis vector t is Q [0; m] = H₀ H₁ H₂ H₃ H₄ [0; m], m row t of the mix.
    let mut basis = [[0.0f64; 9]; 4];
    for (q, mix) in basis.iter_mut().zip(&NULL_BASIS_MIX) {
        q[5..].copy_from_slice(mix);
        for k in (0..5).rev() {
            apply_reflector_col(q, &us[k], k);
        }
    }
    Some(basis)
}

/// Coordinates of the basis `X, Y, Z, W` in the last four columns of Q: a
/// reflection of the first and the last into each other.
///
/// The solver sets the coefficient of `W` to 1, so it cannot return an `E`
/// whose `W` part is zero. For a sideways motion with roll `a` about the
/// optical axis, a rectified pair included, `E` is orthogonal to every
/// reflector and its coordinates are exactly `(-1, sin a, cos a, 0)`. The
/// reflection makes the last one -0.6 at every roll; a mix with the middle two
/// can be zero at another roll.
const NULL_BASIS_MIX: [[f64; 4]; 4] = [
    [-0.8, 0.0, 0.0, 0.6],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.6, 0.0, 0.0, 0.8],
];

/// Rank tolerance of [`null_space_5x9`]: a sample whose |r₄₄| / |r₀₀| falls
/// below it has a null space larger than four dimensions.
const NULL_SPACE_RANK_TOL: f64 = 1e-8;

/// View a 9-vec in row-major order as the 9 entries of a 3×3 matrix.
#[inline]
fn vec9_to_mat3(e: &[f64; 9]) -> Mat3F64 {
    // Mat3F64 is column-major via from_cols; entries e00, e01, e02, ...
    // become columns as (e00, e10, e20), (e01, e11, e21), (e02, e12, e22).
    Mat3F64::from_cols(
        Vec3F64::new(e[0], e[3], e[6]),
        Vec3F64::new(e[1], e[4], e[7]),
        Vec3F64::new(e[2], e[5], e[8]),
    )
}

/// Build the 10×20 cubic-constraint matrix whose rows encode the
/// essential-manifold identities
///   det(E(x,y,z,1)) = 0  and  2·E Eᵀ E − tr(E Eᵀ)·E = 0
/// in the 20 monomials of degree ≤ 3 in `(x, y, z)`.
fn build_constraint_matrix(null_basis: &[[f64; 9]; 4]) -> [[f64; 20]; 10] {
    // Each entry E[i][j] is a degree-1 polynomial in (x, y, z):
    //   E[i][j] = X[i][j]·x + Y[i][j]·y + Z[i][j]·z + W[i][j]·1,
    // stored as [W, X, Y, Z] (the first four monomials). The null-space basis
    // is row-major, so null_basis[k][3*i + j] is the k-th basis vector's
    // (i, j) entry. Products use the degree-specialised kernels, which sum
    // in the same order as the generic `Poly3D::mul`.
    let e: [[[f64; 4]; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let idx = 3 * i + j;
            [
                null_basis[3][idx],
                null_basis[0][idx],
                null_basis[1][idx],
                null_basis[2][idx],
            ]
        })
    });

    // EEt[i][j] = Σ_k E[i][k] * E[j][k]  (degree 2).
    let mut eet = [[[0.0f64; 10]; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                let prod = mul_linear_linear(&e[i][k], &e[j][k]);
                for t in 0..10 {
                    eet[i][j][t] += prod[t];
                }
            }
        }
    }

    // trace(E Eᵀ) / 2.
    let mut half_trace = [0.0f64; 10];
    for i in 0..3 {
        for t in 0..10 {
            half_trace[t] += eet[i][i][t];
        }
    }
    for v in half_trace.iter_mut() {
        *v *= 0.5;
    }

    // B[i][j] = (E Eᵀ - 0.5 tr(E Eᵀ) I) E ; the trace constraint is
    //   2 E Eᵀ E - tr(E Eᵀ) E = 0  ⇔  B = 0 (factor of 2 divided out).
    let mut mat = [[0.0f64; 20]; 10];
    for i in 0..3 {
        for j in 0..3 {
            let row = &mut mat[1 + 3 * i + j];
            for k in 0..3 {
                let mut m = eet[i][k];
                if i == k {
                    for t in 0..10 {
                        m[t] -= half_trace[t];
                    }
                }
                let prod = mul_quadratic_linear(&m, &e[k][j]);
                for t in 0..20 {
                    row[t] += prod[t];
                }
            }
        }
    }

    // det(E) by cofactor expansion across row 0.
    let minor = |a: (usize, usize), b: (usize, usize), c: (usize, usize), d: (usize, usize)| {
        let mut m = mul_linear_linear(&e[a.0][a.1], &e[b.0][b.1]);
        let n = mul_linear_linear(&e[c.0][c.1], &e[d.0][d.1]);
        for t in 0..10 {
            m[t] -= n[t];
        }
        m
    };
    let minor0 = minor((1, 1), (2, 2), (1, 2), (2, 1));
    let minor1 = minor((1, 0), (2, 2), (1, 2), (2, 0));
    let minor2 = minor((1, 0), (2, 1), (1, 1), (2, 0));
    let t0 = mul_linear_quadratic(&e[0][0], &minor0);
    let t1 = mul_linear_quadratic(&e[0][1], &minor1);
    let t2 = mul_linear_quadratic(&e[0][2], &minor2);
    // Row 0 is the det; rows 1..10 are the nine entries of B in row-major
    // order. The Gauss-Jordan below fully row-reduces, so the order matters
    // only for the numerics of ill-conditioned inputs.
    for t in 0..20 {
        mat[0][t] = t0[t] - t1[t] + t2[t];
    }
    mat
}

/// Product of two degree-1 polynomials (coefficients `1, x, y, z`), summed in `Poly3D::mul`'s loop order.
#[inline(always)]
fn mul_linear_linear(a: &[f64; 4], b: &[f64; 4]) -> [f64; 10] {
    [
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[2] * b[0],
        a[0] * b[3] + a[3] * b[0],
        a[1] * b[1],
        a[1] * b[2] + a[2] * b[1],
        a[1] * b[3] + a[3] * b[1],
        a[2] * b[2],
        a[2] * b[3] + a[3] * b[2],
        a[3] * b[3],
    ]
}

/// Product of a degree-2 and a degree-1 polynomial, summed in `Poly3D::mul`'s loop order.
#[inline(always)]
fn mul_quadratic_linear(q: &[f64; 10], l: &[f64; 4]) -> [f64; 20] {
    [
        q[0] * l[0],
        q[0] * l[1] + q[1] * l[0],
        q[0] * l[2] + q[2] * l[0],
        q[0] * l[3] + q[3] * l[0],
        q[1] * l[1] + q[4] * l[0],
        q[1] * l[2] + q[2] * l[1] + q[5] * l[0],
        q[1] * l[3] + q[3] * l[1] + q[6] * l[0],
        q[2] * l[2] + q[7] * l[0],
        q[2] * l[3] + q[3] * l[2] + q[8] * l[0],
        q[3] * l[3] + q[9] * l[0],
        q[4] * l[1],
        q[4] * l[2] + q[5] * l[1],
        q[4] * l[3] + q[6] * l[1],
        q[5] * l[2] + q[7] * l[1],
        q[5] * l[3] + q[6] * l[2] + q[8] * l[1],
        q[6] * l[3] + q[9] * l[1],
        q[7] * l[2],
        q[7] * l[3] + q[8] * l[2],
        q[8] * l[3] + q[9] * l[2],
        q[9] * l[3],
    ]
}

/// Product of a degree-1 and a degree-2 polynomial, summed in `Poly3D::mul`'s loop order.
#[inline(always)]
fn mul_linear_quadratic(l: &[f64; 4], q: &[f64; 10]) -> [f64; 20] {
    [
        l[0] * q[0],
        l[0] * q[1] + l[1] * q[0],
        l[0] * q[2] + l[2] * q[0],
        l[0] * q[3] + l[3] * q[0],
        l[0] * q[4] + l[1] * q[1],
        l[0] * q[5] + l[1] * q[2] + l[2] * q[1],
        l[0] * q[6] + l[1] * q[3] + l[3] * q[1],
        l[0] * q[7] + l[2] * q[2],
        l[0] * q[8] + l[2] * q[3] + l[3] * q[2],
        l[0] * q[9] + l[3] * q[3],
        l[1] * q[4],
        l[1] * q[5] + l[2] * q[4],
        l[1] * q[6] + l[3] * q[4],
        l[1] * q[7] + l[2] * q[5],
        l[1] * q[8] + l[2] * q[6] + l[3] * q[5],
        l[1] * q[9] + l[3] * q[6],
        l[2] * q[7],
        l[2] * q[8] + l[3] * q[7],
        l[2] * q[9] + l[3] * q[8],
        l[3] * q[9],
    ]
}

/// In-place Gauss-Jordan reduction of a 10×20 matrix, pivoting on columns
/// 10..20 (the 10 degree-3 monomial columns). After success, the rightmost
/// 10×10 block equals the identity and row `i` expresses the (10+i)-th
/// monomial (`x³, x²y, x²z, xy², xyz, xz², y³, y²z, yz², z³`) as
/// `-Σ_j m[i][j] · B[j]` where `B = {1, x, y, z, x², xy, xz, y², yz, z²}` is
/// the quotient-algebra basis.
///
/// Pivoting on the degree-3 columns (rather than the degree-≤-2 ones) is
/// what exposes the multiplication-by-z action matrix: six of the degree-3
/// monomials are exactly `z·B[k]` for `k ∈ {4..10}`, so the reduction rows
/// hand us those columns of `M_z` directly.
///
/// Uses partial pivoting. Returns `false` when the 10×10 sub-block spanning
/// columns 10..20 is singular (degenerate 5-point sample).
fn gauss_jordan_eliminate_deg3(m: &mut [[f64; 20]; 10]) -> bool {
    for i in 0..10 {
        let col = 10 + i;
        // Partial pivot: find row in [i..10] with max |m[r][col]|.
        let mut piv = i;
        let mut piv_abs = m[i][col].abs();
        for r in (i + 1)..10 {
            let a = m[r][col].abs();
            if a > piv_abs {
                piv_abs = a;
                piv = r;
            }
        }
        if piv_abs < 1e-12 {
            return false;
        }
        if piv != i {
            m.swap(i, piv);
        }

        // Scale pivot row so m[i][col] = 1.
        let inv = 1.0 / m[i][col];
        m[i] = row20_scale(&m[i], inv);

        // Eliminate column `col` in every other row via NEON fused
        // multiply-subtract. Snapshot the pivot row (80 B) so we can
        // borrow `m[r]` mutably without fighting the borrow checker.
        let pivot = m[i];
        for r in 0..10 {
            if r == i {
                continue;
            }
            let factor = m[r][col];
            if factor == 0.0 {
                continue;
            }
            row20_fma_sub(&mut m[r], &pivot, factor);
        }
    }
    true
}

/// Assemble `E = x·X + y·Y + z·Z + W` from the null-space basis and the
/// recovered `(x, y, z)`.
fn assemble_e(null_basis: &[[f64; 9]; 4], x: f64, y: f64, z: f64) -> Mat3F64 {
    let mut e = [0.0f64; 9];
    for k in 0..9 {
        e[k] =
            x * null_basis[0][k] + y * null_basis[1][k] + z * null_basis[2][k] + null_basis[3][k];
    }
    vec9_to_mat3(&e)
}

/// Build the 10×10 action matrix of multiplication-by-z in the quotient
/// algebra basis `B = {1, x, y, z, x², xy, xz, y², yz, z²}`.
///
/// Convention: row `i` holds `z · B[i]` expanded in the basis, i.e.
/// `(M_z)[i][j] = coefficient of B[j] in the reduction of z · B[i]`. With
/// this orientation, the vector `v = (B_0(p), B_1(p), ..., B_9(p))` =
/// `(1, x*, y*, z*, x*², x*y*, x*z*, y*², y*z*, z*²)` is a **right**
/// eigenvector of `M_z` with eigenvalue `z*` at every solution `p = (x*, y*, z*)`
/// of the polynomial system.
///
/// `cm_reduced` must be the output of [`gauss_jordan_eliminate_deg3`] — its
/// right-hand 10×10 block is the identity and row `r` encodes
/// `deg3_monomial_{10+r} = -Σ_j cm_reduced[r][j] · B[j]`.
///
/// Rows 0-3 are permutation-like (`z·1 = z = B[3]`, `z·x = xz = B[6]`,
/// `z·y = yz = B[8]`, `z·z = z² = B[9]`). Rows 4-9 copy the reduction rows
/// for `x²z, xyz, xz², y²z, yz², z³` (monomial indices 12, 14, 15, 17, 18,
/// 19 — rows 2, 4, 5, 7, 8, 9 post-GJ).
fn build_action_matrix(cm_reduced: &[[f64; 20]; 10]) -> [[f64; 10]; 10] {
    let mut mz = [[0.0f64; 10]; 10];
    mz[0][3] = 1.0; // z · B[0] = z · 1 = z = B[3]
    mz[1][6] = 1.0; // z · B[1] = z · x = xz = B[6]
    mz[2][8] = 1.0; // z · B[2] = z · y = yz = B[8]
    mz[3][9] = 1.0; // z · B[3] = z · z = z² = B[9]
                    // Rows 4..10: z · B[i] is a degree-3 monomial for i = 4..10; read the
                    // GJ-produced reduction to express it in the quotient basis.
    let reduction_row: [usize; 6] = [2, 4, 5, 7, 8, 9];
    for (k, &r) in reduction_row.iter().enumerate() {
        let row = 4 + k;
        for j in 0..10 {
            mz[row][j] = -cm_reduced[r][j];
        }
    }
    mz
}

/// Reduce a 10×10 matrix to upper Hessenberg form via Householder similarity
/// transformations. Modifies `a` in place. Result: `a[i][j] = 0` for all
/// `i > j + 1`. Eigenvalues are preserved (it's an orthogonal similarity).
///
/// For the Nistér action matrix this is a 300-flop setup that makes the
/// subsequent QR iteration cost `O(n²)` per step instead of `O(n³)`.
fn hessenberg_reduce_10(a: &mut [[f64; 10]; 10]) {
    for k in 0..8 {
        // Build Householder vector v that zeroes a[k+2..10][k].
        let mut sigma = 0.0f64;
        for i in (k + 2)..10 {
            sigma += a[i][k] * a[i][k];
        }
        if sigma < 1e-28 {
            continue;
        }
        let alpha = a[k + 1][k];
        let mu = (alpha * alpha + sigma).sqrt();
        let d = if alpha >= 0.0 { alpha + mu } else { alpha - mu };
        let mut v = [0.0f64; 10];
        v[k + 1] = 1.0;
        let inv_d = 1.0 / d;
        for i in (k + 2)..10 {
            v[i] = a[i][k] * inv_d;
        }
        // beta = 2 / (vᵀv) = 2 / (1 + Σ_{i≥k+2} (a[i][k]/d)²) = 2 d² / (d² + σ).
        let beta = 2.0 * d * d / (d * d + sigma);

        // Left-apply H = I − β v vᵀ :  rows k+1..10 of columns k..10.
        for j in k..10 {
            let mut dot = a[k + 1][j];
            for i in (k + 2)..10 {
                dot += v[i] * a[i][j];
            }
            dot *= beta;
            a[k + 1][j] -= dot;
            for i in (k + 2)..10 {
                a[i][j] -= dot * v[i];
            }
        }
        // Right-apply H :  columns k+1..10 of all rows.
        for i in 0..10 {
            let mut dot = a[i][k + 1];
            for j in (k + 2)..10 {
                dot += v[j] * a[i][j];
            }
            dot *= beta;
            a[i][k + 1] -= dot;
            for j in (k + 2)..10 {
                a[i][j] -= dot * v[j];
            }
        }
    }
}

/// Compute all 10 eigenvalues of a 10×10 real matrix as `(re, im)` pairs:
/// Hessenberg reduction, then the double-shift QR iteration of EISPACK `hqr`
/// ([`hqr_10`]). If that iteration exhausts its iteration limit, nalgebra's
/// Schur decomposition of `a` supplies the eigenvalues instead; if that fails
/// too, or `a` has a non-finite entry, every entry is NaN, which
/// [`real_eigenvalues_10`] discards.
///
/// The hand-rolled iteration is kept over nalgebra's Schur decomposition for
/// speed: on 20 000 action matrices from real five-point samples (Apple M1),
/// Hessenberg reduction plus `hqr_10` takes 5.1 µs and
/// `Schur::try_new` + `complex_eigenvalues` 7.1 µs per matrix. The 2 µs
/// difference is about a quarter of a whole [`essential_5pt`] call (7.4 µs on
/// the same machine), most of which is this eigenvalue step.
///
/// Operating on the matrix directly (rather than its characteristic
/// polynomial) sidesteps the catastrophic precision loss Faddeev-Leverrier
/// exhibits when the null-basis orientation makes Nistér's (x, y, z)
/// parameters blow up — coefficient magnitudes can span 10³² in that regime,
/// but the matrix itself stays moderately conditioned.
fn eigenvalues_10(a: &[[f64; 10]; 10]) -> [(f64, f64); 10] {
    eigenvalues_10_with_limit(a, HQR_MAX_ITERATIONS)
}

/// EISPACK's limit on the total number of `hqr` double-shift steps, `30·n`.
const HQR_MAX_ITERATIONS: usize = 30 * 10;

/// [`eigenvalues_10`] with the `hqr` iteration limit as an argument, so that
/// tests can force the Schur fallback.
#[inline(always)]
fn eigenvalues_10_with_limit(a: &[[f64; 10]; 10], hqr_max_iterations: usize) -> [(f64, f64); 10] {
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return [(f64::NAN, f64::NAN); 10];
    }
    let mut h = *a;
    hessenberg_reduce_10(&mut h);
    hqr_10(&mut h, hqr_max_iterations).unwrap_or_else(|| eigenvalues_10_schur(a))
}

/// Eigenvalues of `a` from nalgebra's real Schur decomposition, the fallback
/// of [`eigenvalues_10`]; all NaN when the decomposition does not converge.
fn eigenvalues_10_schur(a: &[[f64; 10]; 10]) -> [(f64, f64); 10] {
    let m = nalgebra::SMatrix::<f64, 10, 10>::from_fn(|r, c| a[r][c]);
    match nalgebra::linalg::Schur::try_new(m, f64::EPSILON, SCHUR_MAX_ITERATIONS) {
        Some(schur) => {
            let eigs = schur.complex_eigenvalues();
            std::array::from_fn(|i| (eigs[i].re, eigs[i].im))
        }
        None => [(f64::NAN, f64::NAN); 10],
    }
}

/// Iteration limit of the nalgebra Schur fallback in [`eigenvalues_10_schur`].
const SCHUR_MAX_ITERATIONS: usize = 1000;

/// Fortran `SIGN(a, b)`: `|a|` carrying the sign of `b`, with `b = 0` positive.
#[inline(always)]
fn dsign(a: f64, b: f64) -> f64 {
    if b >= 0.0 {
        a.abs()
    } else {
        -a.abs()
    }
}

/// Eigenvalues of the upper-Hessenberg 10×10 matrix `h` (destroyed), ported
/// from EISPACK `hqr` (netlib `eispack/hqr.f`, version of September 1989; a
/// translation of the Algol procedure of Martin, Peters and Wilkinson, Num.
/// Math. 14, 219–231, 1970).
///
/// netlib's EISPACK carries no licence text. The single-precision version of
/// the same routine, with the same steps, ships in the SLATEC library (netlib
/// `slatec/lin/hqr.f`), whose guide declares the library public domain.
///
/// The port keeps EISPACK's statements and order, with indices from zero and
/// `goto`s as loops. Departures: there is no balancing (`low = 1`, `igh = n`,
/// as for a matrix that `balanc` did not touch), and the eigenvalues are
/// returned bottom-up, in the order the iteration isolates them, rather than
/// indexed by position, so a complex conjugate pair lists the negative
/// imaginary part first (EISPACK's order, reversed). The iteration stops after
/// `max_iterations` double-shift steps in total (EISPACK's `30·n` is
/// [`HQR_MAX_ITERATIONS`]), returning `None`.
fn hqr_10(h: &mut [[f64; 10]; 10], max_iterations: usize) -> Option<[(f64, f64); 10]> {
    const N: usize = 10;
    let mut wr = [0.0f64; N];
    let mut wi = [0.0f64; N];
    let mut norm = 0.0f64;
    for i in 0..N {
        for j in i.saturating_sub(1)..N {
            norm += h[i][j].abs();
        }
    }
    // `en` is the last row of the active block (label 60); it counts below zero.
    let mut en = N as isize - 1;
    let mut t = 0.0f64;
    let mut itn = max_iterations;
    while en >= 0 {
        let e = en as usize;
        let mut its = 0usize;
        // Label 70: look for a single small sub-diagonal element.
        loop {
            let mut l = e;
            while l > 0 {
                let mut s = h[l - 1][l - 1].abs() + h[l][l].abs();
                if s == 0.0 {
                    s = norm;
                }
                let tst1 = s;
                let tst2 = tst1 + h[l][l - 1].abs();
                if tst2 == tst1 {
                    break;
                }
                l -= 1;
            }
            // Label 100: form the shift.
            let mut x = h[e][e];
            if l == e {
                // Label 270: one root found.
                wr[e] = x + t;
                wi[e] = 0.0;
                en -= 1;
                break;
            }
            let na = e - 1;
            let mut y = h[na][na];
            let mut w = h[e][na] * h[na][e];
            if l == na {
                // Label 280: two roots found.
                let p = (y - x) / 2.0;
                let q = p * p + w;
                let mut zz = q.abs().sqrt();
                x += t;
                if q < 0.0 {
                    // Label 320: complex pair.
                    wr[na] = x + p;
                    wr[e] = x + p;
                    wi[na] = zz;
                    wi[e] = -zz;
                } else {
                    // Real pair.
                    zz = p + dsign(zz, p);
                    wr[na] = x + zz;
                    wr[e] = wr[na];
                    if zz != 0.0 {
                        wr[e] = x - w / zz;
                    }
                    wi[na] = 0.0;
                    wi[e] = 0.0;
                }
                en -= 2;
                break;
            }
            if itn == 0 {
                // Label 1000: all eigenvalues have not converged within the limit.
                return None;
            }
            let enm2 = na - 1;
            if its == 10 || its == 20 {
                // Form an exceptional shift.
                t += x;
                for i in 0..=e {
                    h[i][i] -= x;
                }
                let s = h[e][na].abs() + h[na][enm2].abs();
                x = 0.75 * s;
                y = x;
                w = -0.4375 * s * s;
            }
            // Label 130.
            its += 1;
            itn -= 1;
            // Look for two consecutive small sub-diagonal elements, m = en-2 down to l.
            let mut m = enm2;
            let (mut p, mut q, mut r);
            loop {
                let zz = h[m][m];
                let r0 = x - zz;
                let s0 = y - zz;
                p = (r0 * s0 - w) / h[m + 1][m] + h[m][m + 1];
                q = h[m + 1][m + 1] - zz - r0 - s0;
                r = h[m + 2][m + 1];
                let s = p.abs() + q.abs() + r.abs();
                p /= s;
                q /= s;
                r /= s;
                if m == l {
                    break;
                }
                let tst1 = p.abs() * (h[m - 1][m - 1].abs() + zz.abs() + h[m + 1][m + 1].abs());
                let tst2 = tst1 + h[m][m - 1].abs() * (q.abs() + r.abs());
                if tst2 == tst1 {
                    break;
                }
                m -= 1;
            }
            // Label 150.
            let mp2 = m + 2;
            for i in mp2..=e {
                h[i][i - 2] = 0.0;
                if i != mp2 {
                    h[i][i - 3] = 0.0;
                }
            }
            // Double QR step involving rows l to en and columns m to en.
            for k in m..=na {
                let notlas = k != na;
                if k != m {
                    p = h[k][k - 1];
                    q = h[k + 1][k - 1];
                    r = if notlas { h[k + 2][k - 1] } else { 0.0 };
                    x = p.abs() + q.abs() + r.abs();
                    if x == 0.0 {
                        continue;
                    }
                    p /= x;
                    q /= x;
                    r /= x;
                }
                // Label 170.
                let s = dsign((p * p + q * q + r * r).sqrt(), p);
                if k != m {
                    h[k][k - 1] = -s * x;
                } else if l != m {
                    // Label 180.
                    h[k][k - 1] = -h[k][k - 1];
                }
                // Label 190.
                p += s;
                x = p / s;
                y = q / s;
                let zz = r / s;
                q /= p;
                r /= p;
                let jmax = e.min(k + 3);
                if notlas {
                    // Label 225: row modification.
                    for j in k..=e {
                        let pj = h[k][j] + q * h[k + 1][j] + r * h[k + 2][j];
                        h[k][j] -= pj * x;
                        h[k + 1][j] -= pj * y;
                        h[k + 2][j] -= pj * zz;
                    }
                    // Column modification.
                    for row in h.iter_mut().take(jmax + 1).skip(l) {
                        let pi = x * row[k] + y * row[k + 1] + zz * row[k + 2];
                        row[k] -= pi;
                        row[k + 1] -= pi * q;
                        row[k + 2] -= pi * r;
                    }
                } else {
                    // Row modification.
                    for j in k..=e {
                        let pj = h[k][j] + q * h[k + 1][j];
                        h[k][j] -= pj * x;
                        h[k + 1][j] -= pj * y;
                    }
                    // Column modification.
                    for row in h.iter_mut().take(jmax + 1).skip(l) {
                        let pi = x * row[k] + y * row[k + 1];
                        row[k] -= pi;
                        row[k + 1] -= pi * q;
                    }
                }
            }
        }
    }
    // Bottom-up, the order in which the iteration isolates the eigenvalues.
    Some(std::array::from_fn(|i| (wr[N - 1 - i], wi[N - 1 - i])))
}

/// Iterate over real eigenvalues (filtered by relative imaginary threshold)
/// of a 10×10 matrix.
fn real_eigenvalues_10(a: &[[f64; 10]; 10]) -> impl Iterator<Item = f64> + Clone {
    eigenvalues_10(a)
        .into_iter()
        .filter_map(|(re, im)| (im.abs() < 1e-8 * (1.0 + re.abs())).then_some(re))
}

/// Solve a 9×9 linear system via Gaussian elimination with partial pivoting.
/// Returns `None` when the system is singular.
fn solve_9x9(mut a: [[f64; 9]; 9], mut b: [f64; 9]) -> Option<[f64; 9]> {
    for k in 0..9 {
        let mut piv = k;
        let mut piv_abs = a[k][k].abs();
        for r in (k + 1)..9 {
            let v = a[r][k].abs();
            if v > piv_abs {
                piv_abs = v;
                piv = r;
            }
        }
        if piv_abs < 1e-12 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let inv = 1.0 / a[k][k];
        for r in (k + 1)..9 {
            let f = a[r][k] * inv;
            if f == 0.0 {
                continue;
            }
            for c in k..9 {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }
    let mut x = [0.0f64; 9];
    for k in (0..9).rev() {
        let mut s = b[k];
        for c in (k + 1)..9 {
            s -= a[k][c] * x[c];
        }
        x[k] = s / a[k][k];
    }
    Some(x)
}

/// Given a real z-root of the characteristic polynomial of `M_z`, recover
/// `(x, y)` from the corresponding right eigenvector of `M_z`.
///
/// The quotient-algebra eigenvector is `v = (1, x, y, z, x², xy, xz, y², yz, z²)`
/// (up to scale). We fix `v[0] = 1` (the basis element "1") and solve rows
/// 1..10 of `(M_z − z·I) v = 0` for the remaining 9 components. Only the
/// first two — `v[1] = x` and `v[2] = y` — are needed to assemble `E`.
///
/// Returns `None` on the rare case where the 9×9 subsystem is singular at
/// the given z (typically a multiplicity-2 root not in the real slice).
fn back_substitute(mz: &[[f64; 10]; 10], z: f64) -> Option<(f64, f64)> {
    let mut a = [[0.0f64; 9]; 9];
    let mut b = [0.0f64; 9];
    for r in 1..10 {
        for c in 1..10 {
            let v = if r == c { mz[r][c] - z } else { mz[r][c] };
            a[r - 1][c - 1] = v;
        }
        b[r - 1] = -mz[r][0];
    }
    let v = solve_9x9(a, b)?;
    Some((v[0], v[1]))
}

/// Relative size below which a Sturm remainder (or its leading coefficient)
/// counts as zero.
const STURM_REMAINDER_TOL: f64 = 1e-13;
/// Bisection/Newton steps refining one isolated root at most.
const STURM_REFINE_MAX_ITERATIONS: usize = 80;
/// Relative step (or bracket width) at which a refined root is final.
const STURM_ROOT_REL_TOL: f64 = 1e-15;
/// Interval halvings at most while isolating roots. A cluster still unsplit
/// there lies in a bracket `4·2⁻⁵⁰` wide (scaled units), at the refinement's
/// own stopping width, and is taken as a multiple root at its midpoint.
const STURM_MAX_DEPTH: u8 = 50;
/// Floor of `|u|` in the relative stopping tests, so a root at zero stops.
const STURM_ROOT_FLOOR: f64 = 1e-300;
/// Pending intervals at most. Each split pops one interval and pushes two,
/// so depth [`STURM_MAX_DEPTH`] with ten roots fits; an overflow falls back
/// to the QR iteration.
const STURM_STACK: usize = 64;
/// Pivot of the reduced back-substitution's 5×5 normal equations, relative
/// to their largest diagonal entry, below which the system counts as
/// singular and the full 9×9 back-substitution runs instead.
const REDUCED_PIVOT_TOL: f64 = 1e-12;

/// Real eigenvalues of the action matrix as the real roots of its
/// characteristic polynomial, by Sturm bracketing (as in Nistér's solver and
/// PoseLib's `relpose_5pt`, here on the action matrix's polynomial).
///
/// The polynomial comes from the Hessenberg form by the determinant recursion
/// `p_k = (h_kk − z) p_{k−1} + Σ_i (−1)^(k−i) h_ik (Π_{j=i+1..k} h_{j,j−1}) p_{i−1}` (not
/// Faddeev–Leverrier),
/// with z rescaled by a root-magnitude bound so the coefficients stay in range. Real roots are
/// isolated by Sturm counts on `[−R, R]` and refined by Newton safeguarded by bisection.
/// About twice as fast as the QR iteration of [`eigenvalues_10`], which stays
/// as the fallback. `None` sends the caller there: non-finite data or an
/// overflowing scale; an isolated interval above [`STURM_MAX_DEPTH`] whose
/// ends have the same sign (a near-double root that the truncated Sturm
/// sequence counted once, which bisection cannot locate) or whose excluded
/// lower end is itself an exact root; or more pending intervals than
/// [`STURM_STACK`]. On 3000 synthetic samples the result
/// matches the QR iteration's real roots to 1e-6 relative in all but two.
fn real_roots_sturm(mz: &[[f64; 10]; 10]) -> Option<([f64; 10], usize)> {
    if mz.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let mut h = *mz;
    hessenberg_reduce_10(&mut h);
    // Characteristic polynomial det(H − zI) = Σ c[k] z^k, by the Hessenberg recursion.
    let mut p: [[f64; 11]; 11] = [[0.0; 11]; 11];
    p[0][0] = 1.0;
    for k in 1..=10 {
        let hkk = h[k - 1][k - 1];
        // (h_kk − z) p_{k−1}
        for d in 0..k {
            p[k][d] += hkk * p[k - 1][d];
            p[k][d + 1] -= p[k - 1][d];
        }
        let mut prod = 1.0;
        for i in (1..k).rev() {
            prod *= h[i][i - 1];
            // Expansion along the last column: sign (−1)^(k−i).
            let sign = if (k - i) % 2 == 1 { -1.0 } else { 1.0 };
            let coef = sign * h[i - 1][k - 1] * prod;
            if coef != 0.0 {
                for d in 0..i {
                    p[k][d] += coef * p[i - 1][d];
                }
            }
        }
    }
    let c = p[10];
    if !c.iter().all(|v| v.is_finite()) || c[10] == 0.0 {
        return None;
    }
    // Scale z = s·u with s from the Fujiwara bound, so roots satisfy |u| ≤ 2.
    let lead = c[10];
    let mut s = 0.0f64;
    for k in 1..=10 {
        let a = (c[10 - k] / lead).abs();
        if a > 0.0 {
            s = s.max(a.powf(1.0 / k as f64));
        }
    }
    if !(s.is_finite() && s > 0.0) {
        return None;
    }
    // q(u) = p(s u) / (lead s^10): coefficients q[k] = c[k] s^(k−10) / lead.
    let mut q = [0.0f64; 11];
    for (k, qk) in q.iter_mut().enumerate() {
        *qk = c[k] / lead * s.powi(k as i32 - 10);
    }
    if !q.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Sturm sequence.
    let mut seq: [[f64; 11]; 11] = [[0.0; 11]; 11];
    let mut deg = [0usize; 11];
    seq[0] = q;
    deg[0] = 10;
    for k in 0..10 {
        seq[1][k] = (k + 1) as f64 * q[k + 1];
    }
    deg[1] = 9;
    let mut len = 2;
    while deg[len - 1] > 0 {
        let (a, b) = (seq[len - 2], seq[len - 1]);
        let (da, db) = (deg[len - 2], deg[len - 1]);
        // r = −rem(a, b)
        let mut r = a;
        let lb = b[db];
        for shift in (0..=da - db).rev() {
            let f = r[db + shift] / lb;
            for t in 0..=db {
                r[t + shift] -= f * b[t];
            }
            r[db + shift] = 0.0;
        }
        let mut dr = db - 1;
        let scale = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let ref_scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if scale.is_nan() || scale <= STURM_REMAINDER_TOL * ref_scale {
            break; // b divides a (repeated roots): the sequence ends at b
        }
        while dr > 0 && r[dr].abs() <= STURM_REMAINDER_TOL * scale {
            r[dr] = 0.0;
            dr -= 1;
        }
        for v in r.iter_mut() {
            *v = -*v / scale;
        }
        seq[len] = r;
        deg[len] = dr;
        len += 1;
    }
    let eval = |poly: &[f64; 11], d: usize, u: f64| -> f64 {
        let mut acc = poly[d];
        for k in (0..d).rev() {
            acc = acc * u + poly[k];
        }
        acc
    };
    let changes = |u: f64| -> usize {
        let mut n = 0;
        let mut last = 0.0f64;
        for i in 0..len {
            let v = eval(&seq[i], deg[i], u);
            if v != 0.0 {
                if last != 0.0 && (v > 0.0) != (last > 0.0) {
                    n += 1;
                }
                last = v;
            }
        }
        n
    };
    // An interval without a sign change holds an even-multiplicity root or a
    // near-double one the truncated sequence counted once. At the depth limit
    // (`located`) the bracket is already at the stopping width and its
    // midpoint is the root; above it bisection cannot locate the root, so
    // `None` sends the caller to QR.
    let refine = |mut lo: f64, mut hi: f64, located: bool| -> Option<f64> {
        let (mut flo, fhi) = (eval(&q, 10, lo), eval(&q, 10, hi));
        // Sturm counts cover (lo, hi]: a root exactly at `lo` belongs to the
        // interval on its left, and the counted one lies inside. Only at the
        // depth limit is the bracket narrow enough for `lo` to stand for it.
        if flo == 0.0 {
            return located.then_some(lo);
        }
        if fhi == 0.0 {
            return Some(hi);
        }
        if (flo > 0.0) == (fhi > 0.0) {
            return located.then_some(0.5 * (lo + hi));
        }
        let mut u = 0.5 * (lo + hi);
        for _ in 0..STURM_REFINE_MAX_ITERATIONS {
            let fu = eval(&q, 10, u);
            if fu == 0.0 {
                return Some(u);
            }
            if (fu > 0.0) == (flo > 0.0) {
                lo = u;
                flo = fu;
            } else {
                hi = u;
            }
            // Newton step, kept inside the bracket.
            let du = eval(&seq[1], 9, u);
            let mut next = if du != 0.0 { u - fu / du } else { f64::NAN };
            if !(next > lo && next < hi) {
                next = 0.5 * (lo + hi);
            }
            if (next - u).abs() <= STURM_ROOT_REL_TOL * u.abs().max(STURM_ROOT_FLOOR)
                || hi - lo <= STURM_ROOT_REL_TOL * u.abs().max(STURM_ROOT_FLOOR)
            {
                return Some(next);
            }
            u = next;
        }
        // Neither stopping test met: the caller falls back to QR rather than
        // take an unconverged root.
        None
    };
    let mut roots = [0.0f64; 10];
    let mut n = 0;
    // Explicit stack of (lo, hi, V(lo), V(hi)).
    let mut stack = [(0.0f64, 0.0f64, 0usize, 0usize, 0u8); STURM_STACK];
    let mut top = 0;
    let (a0, b0) = (-2.0, 2.0);
    stack[0] = (a0, b0, changes(a0), changes(b0), 0);
    top += 1;
    while top > 0 {
        top -= 1;
        let (lo, hi, vlo, vhi, depth) = stack[top];
        let count = vlo.saturating_sub(vhi);
        if count == 0 {
            continue;
        }
        if count == 1 || depth >= STURM_MAX_DEPTH {
            let u = refine(lo, hi, depth >= STURM_MAX_DEPTH)?;
            for _ in 0..count.min(10 - n) {
                roots[n] = u * s;
                n += 1;
            }
            if n == 10 {
                break;
            }
            continue;
        }
        let mid = 0.5 * (lo + hi);
        let vm = changes(mid);
        if top + 2 > stack.len() {
            return None;
        }
        stack[top] = (mid, hi, vm, vhi, depth + 1);
        stack[top + 1] = (lo, mid, vlo, vm, depth + 1);
        top += 2;
    }
    roots[..n]
        .iter()
        .all(|z| z.is_finite())
        .then_some((roots, n))
}

/// [`back_substitute`] using the trivial rows of `M_z`. With
/// `v = (1, x, y, z, x², xy, xz, y², yz, z²)`, rows 0–3 give `v₃ = z`, `v₆ = z·x`, `v₈ = z·y`,
/// `v₉ = z²`; rows 4–9 are then six linear equations in `(x, y, x², xy, y²)`, solved in least
/// squares (5×5 normal equations, nalgebra's Cholesky). `None` when the
/// factorization fails or a pivot (squared diagonal of the factor) falls below
/// [`REDUCED_PIVOT_TOL`] of the largest diagonal entry (the normal equations
/// square the condition number), so the caller runs the full 9×9
/// back-substitution.
fn back_substitute_reduced(mz: &[[f64; 10]; 10], z: f64) -> Option<(f64, f64)> {
    // Unknown order: u = (v1, v2, v4, v5, v7).
    let mut ata = [[0.0f64; 5]; 5];
    let mut atb = [0.0f64; 5];
    for r in 4..10 {
        let m = &mz[r];
        // Σ_j m[j] v_j − z v_r = 0 with the known v's moved to the right.
        let mut a = [m[1] + z * m[6], m[2] + z * m[8], m[4], m[5], m[7]];
        let mut b = -(m[0] + z * m[3] + z * z * m[9]);
        match r {
            4 => a[2] -= z,
            5 => a[3] -= z,
            6 => a[0] -= z * z, // v6 = z·x
            7 => a[4] -= z,
            8 => a[1] -= z * z,  // v8 = z·y
            9 => b += z * z * z, // v9 = z²
            _ => {}
        }
        for i in 0..5 {
            atb[i] += a[i] * b;
            for j in 0..5 {
                ata[i][j] += a[i] * a[j];
            }
        }
    }
    let floor = REDUCED_PIVOT_TOL * (0..5).map(|i| ata[i][i]).fold(0.0, f64::max);
    let chol = nalgebra::SMatrix::<f64, 5, 5>::from_fn(|r, c| ata[r][c]).cholesky()?;
    let l = chol.l_dirty();
    if (0..5).any(|i| {
        let pivot = l[(i, i)] * l[(i, i)];
        pivot.is_nan() || pivot <= floor
    }) {
        return None;
    }
    let u = chol.solve(&nalgebra::SVector::<f64, 5>::from_column_slice(&atb));
    (u[0].is_finite() && u[1].is_finite()).then_some((u[0], u[1]))
}

/// Nistér 5-point essential-matrix solver.
///
/// Takes 5 pre-normalized correspondences `x̂_i = K⁻¹ x_i` (inhomogeneous
/// `(u, v)`, not homogeneous `(u, v, 1)`) in both views. Returns up to 10
/// candidate essential matrices; downstream code picks among them by
/// cheirality or per-sample inlier scoring.
///
/// Returns an empty `Vec` when the 5-point sample is degenerate (coplanar
/// back-projected rays, duplicated points, or a null-space rank > 4) or
/// when the polynomial system has no real roots (typically only at the
/// boundary of the essential manifold; well-conditioned samples give 2–10
/// real solutions).
///
/// # Algorithm
///
/// 1. Pivoted Householder QR of the 5×9 linear constraint's transpose → 4D
///    orthonormal null basis `{X, Y, Z, W}`.
/// 2. Expand `det(E) = 0` and `2 E Eᵀ E − tr(E Eᵀ) E = 0` to a 10×20
///    cubic-monomial matrix.
/// 3. Gauss-Jordan on the 10 degree-3 columns → reduced form expressing
///    every degree-3 monomial in the quotient basis `{1, x, y, z, x², xy,
///    xz, y², yz, z²}`.
/// 4. Build the 10×10 multiplication-by-z action matrix `M_z` in that basis.
/// 5. Real eigenvalues of `M_z`: Sturm bracketing of its characteristic
///    polynomial (from the Hessenberg form), with the Francis double-shift QR
///    iteration as fallback (see the private `real_roots_sturm` and
///    `eigenvalues_10`).
/// 6. For each real z, recover `(x, y)` from the right null-vector of
///    `M_z − z·I`, then assemble `E = x·X + y·Y + z·Z + W`.
pub fn essential_5pt(x1_norm: &[Vec2F64; 5], x2_norm: &[Vec2F64; 5]) -> Vec<Mat3F64> {
    let mut out = Vec::new();
    essential_5pt_into(x1_norm, x2_norm, &mut out);
    out
}

/// Maximum number of candidates from the five-point essential solver.
pub(crate) const MAX_ESSENTIAL_5PT_CANDIDATES: usize = 10;

/// Variant of [`essential_5pt`] that clears and fills a caller-owned `out`
/// buffer so RANSAC loops can reuse its capacity across minimal draws.
pub(crate) fn essential_5pt_into(
    x1_norm: &[Vec2F64; 5],
    x2_norm: &[Vec2F64; 5],
    out: &mut Vec<Mat3F64>,
) {
    out.clear();
    let Some(basis) = null_space_5x9(x1_norm, x2_norm) else {
        return;
    };

    let mut cm = build_constraint_matrix(&basis);
    if !gauss_jordan_eliminate_deg3(&mut cm) {
        return;
    }

    let mz = build_action_matrix(&cm);
    if let Some((roots, n)) = real_roots_sturm(&mz) {
        out.reserve(n);
        for &z in &roots[..n] {
            if let Some((x, y)) =
                back_substitute_reduced(&mz, z).or_else(|| back_substitute(&mz, z))
            {
                out.push(assemble_e(&basis, x, y, z));
            }
        }
        return;
    }
    let roots = real_eigenvalues_10(&mz);
    if out.capacity() < MAX_ESSENTIAL_5PT_CANDIDATES {
        // The allocating wrapper still reserves at most once.
        out.reserve(roots.clone().count());
    }
    for z in roots {
        if let Some((x, y)) = back_substitute(&mz, z) {
            out.push(assemble_e(&basis, x, y, z));
        }
    }
}

// Re-export helpers for tests without leaking them into the public API.
#[cfg(test)]
pub(crate) fn __test_null_space_5x9(x1: &[Vec2F64; 5], x2: &[Vec2F64; 5]) -> Option<[[f64; 9]; 4]> {
    null_space_5x9(x1, x2)
}

#[cfg(test)]
pub(crate) fn __test_build_constraint_matrix(null_basis: &[[f64; 9]; 4]) -> [[f64; 20]; 10] {
    build_constraint_matrix(null_basis)
}

#[cfg(test)]
pub(crate) fn __test_gauss_jordan_eliminate_deg3(m: &mut [[f64; 20]; 10]) -> bool {
    gauss_jordan_eliminate_deg3(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::frobenius_norm33;

    fn skew(t: Vec3F64) -> Mat3F64 {
        Mat3F64::from_cols(
            Vec3F64::new(0.0, t.z, -t.y),
            Vec3F64::new(-t.z, 0.0, t.x),
            Vec3F64::new(t.y, -t.x, 0.0),
        )
    }

    fn project_normalized(p: Vec3F64) -> Vec2F64 {
        Vec2F64::new(p.x / p.z, p.y / p.z)
    }

    /// Generate 5 synthetic normalized correspondences from a known (R, t)
    /// with all points in front of both cameras. Enough signal that the
    /// null-space should recover E_true in the span of the 4 basis vectors.
    fn synthetic_sample(r: Mat3F64, t: Vec3F64) -> ([Vec2F64; 5], [Vec2F64; 5]) {
        let pts = [
            Vec3F64::new(-0.5, -0.3, 4.0),
            Vec3F64::new(0.4, -0.2, 3.5),
            Vec3F64::new(-0.3, 0.5, 5.0),
            Vec3F64::new(0.6, 0.4, 4.5),
            Vec3F64::new(-0.1, -0.6, 3.0),
        ];
        let mut x1 = [Vec2F64::ZERO; 5];
        let mut x2 = [Vec2F64::ZERO; 5];
        for (i, p) in pts.iter().enumerate() {
            x1[i] = project_normalized(*p);
            x2[i] = project_normalized(r * *p + t);
        }
        (x1, x2)
    }

    /// Null-space columns must all satisfy the epipolar constraint exactly
    /// — each basis vector, viewed as a 3×3 matrix, is a valid bilinear
    /// constraint on the 5 input correspondences.
    #[test]
    fn test_null_space_5x9_kills_input_rows() {
        let angle = 0.1_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(1.0, 0.0, 0.2);
        let (x1, x2) = synthetic_sample(r, t);
        let basis = __test_null_space_5x9(&x1, &x2).expect("null-space must exist");

        // For each basis vector, build E and verify x2ᵀ E x1 = 0 for all 5
        // correspondences.
        for (k, vec9) in basis.iter().enumerate() {
            let e = vec9_to_mat3(vec9);
            for i in 0..5 {
                let x1h = Vec3F64::new(x1[i].x, x1[i].y, 1.0);
                let x2h = Vec3F64::new(x2[i].x, x2[i].y, 1.0);
                let r = x2h.dot(e * x1h);
                assert!(
                    r.abs() < 1e-8,
                    "basis vec {k} fails epipolar on pt {i}: |x2ᵀ E x1| = {r:.3e}"
                );
            }
        }
    }

    /// The true E (from (R, t)) must lie in the span of the 4 basis vectors
    /// — so fitting a 4-coefficient linear combination to `E_true` should
    /// produce a near-zero residual.
    #[test]
    fn test_null_space_5x9_contains_ground_truth_e() {
        let angle = 0.15_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(0.8, 0.1, 0.3).normalize();
        let (x1, x2) = synthetic_sample(r, t);
        let basis = __test_null_space_5x9(&x1, &x2).expect("null-space must exist");

        let e_true = skew(t) * r;
        // Flatten E_true to row-major 9-vec.
        let cols = e_true.to_cols_array();
        let e_vec = [
            cols[0], cols[3], cols[6], cols[1], cols[4], cols[7], cols[2], cols[5], cols[8],
        ];

        // Project E_true onto the 4D basis (orthonormal from the QR).
        let mut coeffs = [0.0; 4];
        for k in 0..4 {
            for row in 0..9 {
                coeffs[k] += basis[k][row] * e_vec[row];
            }
        }
        // Reconstruct and measure residual.
        let mut recon = [0.0; 9];
        for k in 0..4 {
            for row in 0..9 {
                recon[row] += coeffs[k] * basis[k][row];
            }
        }
        let mut residual = 0.0;
        for row in 0..9 {
            residual += (recon[row] - e_vec[row]).powi(2);
        }
        residual = residual.sqrt();
        let e_norm: f64 = e_vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            residual < 1e-8 * e_norm.max(1e-12),
            "E_true should lie in null-space span; residual = {residual:.3e}, ‖E‖ = {e_norm:.3e}"
        );
    }

    /// The constraint polynomials must evaluate to (near) zero at every
    /// `(x, y, z, w=1)` that reconstructs a valid essential. Testing on
    /// `E_true`'s coefficients in the basis verifies the expansion is
    /// algebraically correct.
    #[test]
    fn test_constraint_matrix_vanishes_on_true_e() {
        let angle = 0.1_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(0.9, 0.05, 0.4).normalize();
        let (x1, x2) = synthetic_sample(r, t);
        let basis = __test_null_space_5x9(&x1, &x2).expect("null-space must exist");

        // Project E_true onto the basis. If the W-coefficient is non-zero
        // we can scale so w=1. If it's zero the test is inconclusive — pick
        // a different (R, t).
        let e_true = skew(t) * r;
        let cols = e_true.to_cols_array();
        let e_vec = [
            cols[0], cols[3], cols[6], cols[1], cols[4], cols[7], cols[2], cols[5], cols[8],
        ];

        let mut coeffs = [0.0; 4];
        for k in 0..4 {
            for row in 0..9 {
                coeffs[k] += basis[k][row] * e_vec[row];
            }
        }
        assert!(
            coeffs[3].abs() > 1e-6,
            "test setup: w coefficient is zero, pick a different E"
        );
        let inv_w = 1.0 / coeffs[3];
        let x = coeffs[0] * inv_w;
        let y = coeffs[1] * inv_w;
        let z = coeffs[2] * inv_w;

        // Evaluate the constraint matrix at (x, y, z).
        let cm = __test_build_constraint_matrix(&basis);
        let mut monomials = [0.0f64; 20];
        monomials[0] = 1.0;
        monomials[1] = x;
        monomials[2] = y;
        monomials[3] = z;
        monomials[4] = x * x;
        monomials[5] = x * y;
        monomials[6] = x * z;
        monomials[7] = y * y;
        monomials[8] = y * z;
        monomials[9] = z * z;
        monomials[10] = x * x * x;
        monomials[11] = x * x * y;
        monomials[12] = x * x * z;
        monomials[13] = x * y * y;
        monomials[14] = x * y * z;
        monomials[15] = x * z * z;
        monomials[16] = y * y * y;
        monomials[17] = y * y * z;
        monomials[18] = y * z * z;
        monomials[19] = z * z * z;

        for row_idx in 0..10 {
            let mut s = 0.0;
            for k in 0..20 {
                s += cm[row_idx][k] * monomials[k];
            }
            let scale = coeffs[3].abs().max(1.0).powi(3);
            assert!(
                s.abs() < 1e-6 * scale,
                "constraint row {row_idx} doesn't vanish at E_true: residual = {s:.3e}"
            );
        }
    }

    /// GJ must produce a right 10×10 identity block (columns 10..20 = I)
    /// for non-degenerate inputs, so each row expresses one degree-3
    /// monomial in the quotient basis.
    #[test]
    fn test_gauss_jordan_produces_identity_on_right_block() {
        let angle = 0.1_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(0.9, 0.05, 0.4).normalize();
        let (x1, x2) = synthetic_sample(r, t);
        let basis = __test_null_space_5x9(&x1, &x2).expect("null-space must exist");

        let mut cm = __test_build_constraint_matrix(&basis);
        let ok = __test_gauss_jordan_eliminate_deg3(&mut cm);
        assert!(
            ok,
            "Gauss-Jordan should not fail on a non-degenerate sample"
        );

        for i in 0..10 {
            for j in 0..10 {
                let expected = if i == j { 1.0 } else { 0.0 };
                let val = cm[i][10 + j];
                assert!(
                    (val - expected).abs() < 1e-9,
                    "GJ right block [{i}][{j}] = {val} (expected {expected})"
                );
            }
        }
    }

    /// Full pipeline: synthetic (R, t) → 5 correspondences → essential_5pt
    /// must return at least one candidate matching E_true up to sign/scale.
    #[test]
    fn test_essential_5pt_recovers_true_e() {
        let angle = 0.15_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(0.8, 0.1, 0.3).normalize();
        let (x1, x2) = synthetic_sample(r, t);

        let candidates = essential_5pt(&x1, &x2);
        assert!(
            !candidates.is_empty(),
            "solver must return ≥1 candidate on a non-degenerate sample"
        );

        let e_true = skew(t) * r;
        let flat_true = e_true.to_cols_array();
        let norm_true: f64 = flat_true.iter().map(|v| v * v).sum::<f64>().sqrt();
        let e_true_unit: [f64; 9] = core::array::from_fn(|k| flat_true[k] / norm_true);

        let mut best_err = f64::INFINITY;
        for cand in &candidates {
            let flat = cand.to_cols_array();
            let norm: f64 = flat.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm < 1e-12 {
                continue;
            }
            let mut err_pos = 0.0f64;
            let mut err_neg = 0.0f64;
            for k in 0..9 {
                let u = flat[k] / norm;
                err_pos += (u - e_true_unit[k]).powi(2);
                err_neg += (u + e_true_unit[k]).powi(2);
            }
            let err = err_pos.min(err_neg).sqrt();
            if err < best_err {
                best_err = err;
            }
        }
        assert!(
            best_err < 1e-4,
            "no candidate close to E_true: best Frobenius dist (unit-norm, ±sign) = {best_err:.3e}"
        );
    }

    /// Sideways motion with any roll about the optical axis, roll 0 being a
    /// rectified pair. Without [`NULL_BASIS_MIX`], `E` has no `W` part and is
    /// never among the candidates.
    #[test]
    fn test_essential_5pt_recovers_sideways_motion_at_any_roll() {
        for degrees in 0..360 {
            let roll = Vec3F64::new(0.0, 0.0, f64::from(degrees).to_radians());
            let r = crate::pose::lm_pose::so3_exp(roll);
            let t = Vec3F64::new(1.0, 0.0, 0.0);
            let (x1, x2) = synthetic_sample(r, t);
            let e_true = std::f64::consts::FRAC_1_SQRT_2 * (skew(t) * r);

            let best_err = essential_5pt(&x1, &x2)
                .iter()
                .map(|e| {
                    let e = (1.0 / frobenius_norm33(&e.to_cols_array_2d())) * *e;
                    let dist = |m: Mat3F64| frobenius_norm33(&m.to_cols_array_2d());
                    dist(e - e_true).min(dist(e + e_true))
                })
                .fold(f64::INFINITY, f64::min);
            assert!(best_err < 1e-6, "roll {degrees}°: distance {best_err:.3e}");
        }
    }

    /// All returned candidates should satisfy the epipolar constraint on
    /// every input correspondence — a candidate that doesn't kill x2ᵀ E x1
    /// means the solver emitted a spurious root that back-substitution
    /// didn't catch. Every vector of the 4-D null space kills x2ᵀ E x1, so
    /// each candidate must also be essential: `det E = 0` and
    /// `2·E·Eᵀ·E − tr(E·Eᵀ)·E = 0` (Nistér's cubic constraints), checked on
    /// `E / ‖E‖_F`. The solver's roots meet them to ~1e-8; a null-space
    /// vector that is not essential misses by ~0.1.
    #[test]
    fn test_essential_5pt_candidates_satisfy_epipolar() {
        let angle = 0.12_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(0.7, -0.2, 0.4).normalize();
        let (x1, x2) = synthetic_sample(r, t);

        let candidates = essential_5pt(&x1, &x2);
        assert!(!candidates.is_empty());
        for (idx, e) in candidates.iter().enumerate() {
            for i in 0..5 {
                let x1h = Vec3F64::new(x1[i].x, x1[i].y, 1.0);
                let x2h = Vec3F64::new(x2[i].x, x2[i].y, 1.0);
                let r_val = x2h.dot(*e * x1h);
                assert!(
                    r_val.abs() < 1e-6,
                    "candidate {idx} fails epipolar on pt {i}: |x2ᵀ E x1| = {r_val:.3e}"
                );
            }

            let e_n = (1.0 / frobenius_norm33(&e.to_cols_array_2d())) * *e;
            let det = e_n.determinant();
            assert!(det.abs() < 1e-6, "candidate {idx}: det E = {det:.3e}");
            let eet = e_n * e_n.transpose();
            let eet_arr = eet.to_cols_array();
            let trace = eet_arr[0] + eet_arr[4] + eet_arr[8];
            let cubic = (2.0 * eet * e_n - trace * e_n).to_cols_array();
            let worst = cubic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(
                worst < 1e-6,
                "candidate {idx}: |2·E·Eᵀ·E − tr(E·Eᵀ)·E| = {worst:.3e}"
            );
        }
    }

    fn random_array<const N: usize>(rng: &mut rand::rngs::StdRng) -> [f64; N] {
        use rand::RngExt;
        std::array::from_fn(|_| rng.random_range(-1.0..1.0))
    }

    /// The degree-specialised products sum in the generic `Poly3D::mul`'s
    /// order, so they agree with it exactly.
    #[test]
    fn test_specialised_products_match_generic_mul() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        for _ in 0..500 {
            let a: [f64; 4] = random_array(&mut rng);
            let b: [f64; 4] = random_array(&mut rng);
            let q: [f64; 10] = random_array(&mut rng);
            let pa = Poly3D::linear(a[1], a[2], a[3], a[0]);
            let pb = Poly3D::linear(b[1], b[2], b[3], b[0]);
            let mut pq = Poly3D::ZERO;
            pq.c[..10].copy_from_slice(&q);
            let ab = pa.mul(&pb).c;
            assert_eq!(mul_linear_linear(&a, &b)[..], ab[..10]);
            assert!(ab[10..].iter().all(|&v| v == 0.0));
            assert_eq!(mul_quadratic_linear(&q, &a), pq.mul(&pa).c);
            assert_eq!(mul_linear_quadratic(&a, &q), pa.mul(&pq).c);
        }
    }

    /// The array-based constraint builder reproduces the generic `Poly3D`
    /// construction bit for bit, on random bases and on a real null space.
    #[test]
    fn test_build_constraint_matrix_matches_generic() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        for _ in 0..200 {
            let basis: [[f64; 9]; 4] = std::array::from_fn(|_| random_array(&mut rng));
            assert_eq!(
                build_constraint_matrix(&basis),
                build_constraint_matrix_generic(&basis)
            );
        }
        let ang: f64 = 0.2;
        let r = Mat3F64::from_cols(
            Vec3F64::new(ang.cos(), 0.0, -ang.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(ang.sin(), 0.0, ang.cos()),
        );
        let (x1, x2) = synthetic_sample(r, Vec3F64::new(1.0, 0.1, 0.2));
        let basis = null_space_5x9(&x1, &x2).expect("non-degenerate sample");
        assert_eq!(
            build_constraint_matrix(&basis),
            build_constraint_matrix_generic(&basis)
        );
    }

    fn sorted_eigs(mut v: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        v
    }

    /// Companion matrix (upper Hessenberg) of the monic polynomial with the
    /// given roots; its eigenvalues are exactly those roots.
    fn companion(roots: &[(f64, f64); 10]) -> [[f64; 10]; 10] {
        // Multiply out Π (x - r) with complex coefficients.
        let mut c = vec![(1.0f64, 0.0f64)];
        for &(re, im) in roots {
            let mut next = vec![(0.0, 0.0); c.len() + 1];
            for (k, &(a, b)) in c.iter().enumerate() {
                next[k].0 += a;
                next[k].1 += b;
                next[k + 1].0 -= a * re - b * im;
                next[k + 1].1 -= a * im + b * re;
            }
            c = next;
        }
        let mut m = [[0.0f64; 10]; 10];
        for j in 0..10 {
            m[0][j] = -c[j + 1].0;
        }
        for i in 1..10 {
            m[i][i - 1] = 1.0;
        }
        m
    }

    #[test]
    fn test_eigenvalues_10_recovers_known_real_and_complex_roots() {
        let roots = [
            (-3.0, 0.0),
            (-1.5, 0.0),
            (0.25, 0.0),
            (1.0, 0.0),
            (2.75, 0.0),
            (0.5, 1.2),
            (0.5, -1.2),
            (-2.0, 0.3),
            (-2.0, -0.3),
            (4.0, 0.0),
        ];
        let got = sorted_eigs(eigenvalues_10(&companion(&roots)).to_vec());
        let want = sorted_eigs(roots.to_vec());
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g.0 - w.0).abs() < 1e-9 && (g.1 - w.1).abs() < 1e-9,
                "{g:?} vs {w:?}"
            );
        }
        assert_eq!(real_eigenvalues_10(&companion(&roots)).count(), 6);
    }

    /// Francis double-shift QR converges and agrees with nalgebra on these fixtures.
    #[test]
    fn test_hqr_10_matches_nalgebra_without_fallback() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for _ in 0..200 {
            let a: [[f64; 10]; 10] = std::array::from_fn(|_| random_array(&mut rng));
            let mut h = a;
            hessenberg_reduce_10(&mut h);
            let eigenvalues = hqr_10(&mut h, HQR_MAX_ITERATIONS)
                .expect("hqr should converge at the production iteration limit");
            let got = sorted_eigs(eigenvalues.to_vec());
            let m = nalgebra::SMatrix::<f64, 10, 10>::from_fn(|r, c| a[r][c]);
            let want = sorted_eigs(
                m.complex_eigenvalues()
                    .iter()
                    .map(|z| (z.re, z.im))
                    .collect(),
            );
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g.0 - w.0).abs() < 1e-9 && (g.1 - w.1).abs() < 1e-9,
                    "{g:?} vs {w:?}"
                );
            }
        }
    }

    /// The Schur fallback of `eigenvalues_10` recovers the same known roots.
    #[test]
    fn test_eigenvalues_10_schur_fallback_recovers_known_roots() {
        let roots = [
            (-3.0, 0.0),
            (-1.5, 0.0),
            (0.25, 0.0),
            (1.0, 0.0),
            (2.75, 0.0),
            (0.5, 1.2),
            (0.5, -1.2),
            (-2.0, 0.3),
            (-2.0, -0.3),
            (4.0, 0.0),
        ];
        let got = sorted_eigs(eigenvalues_10_schur(&companion(&roots)).to_vec());
        let want = sorted_eigs(roots.to_vec());
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g.0 - w.0).abs() < 1e-9 && (g.1 - w.1).abs() < 1e-9,
                "{g:?} vs {w:?}"
            );
        }
    }

    /// When `hqr` exhausts its iteration limit, `eigenvalues_10` returns the
    /// Schur fallback's eigenvalues. A limit of zero forces it: the companion
    /// matrix has no zero subdiagonal, so `hqr` needs at least one step.
    #[test]
    fn test_eigenvalues_10_falls_back_to_schur_when_hqr_does_not_converge() {
        let a = companion(&[
            (-3.0, 0.0),
            (-1.5, 0.0),
            (0.25, 0.0),
            (1.0, 0.0),
            (2.75, 0.0),
            (0.5, 1.2),
            (0.5, -1.2),
            (-2.0, 0.3),
            (-2.0, -0.3),
            (4.0, 0.0),
        ]);
        let mut h = a;
        hessenberg_reduce_10(&mut h);
        assert!(hqr_10(&mut h, 0).is_none());
        let got = eigenvalues_10_with_limit(&a, 0);
        let want = eigenvalues_10_schur(&a);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.0.to_bits(), w.0.to_bits(), "{got:?} vs {want:?}");
            assert_eq!(g.1.to_bits(), w.1.to_bits(), "{got:?} vs {want:?}");
        }
        assert!(got.iter().all(|(re, im)| re.is_finite() && im.is_finite()));
    }

    /// A non-finite action matrix yields no real eigenvalue and terminates.
    #[test]
    fn test_eigenvalues_10_of_nan_matrix_returns_no_real_roots() {
        let mut a = [[0.5f64; 10]; 10];
        a[3][4] = f64::NAN;
        assert!(real_eigenvalues_10(&a).next().is_none());
    }

    /// A repeated correspondence, or one moved by 1e-12, leaves a null space
    /// of more than four dimensions, which the rank test rejects.
    #[test]
    fn test_null_space_5x9_rejects_repeated_correspondences() {
        let ang: f64 = 0.2;
        let r = Mat3F64::from_cols(
            Vec3F64::new(ang.cos(), 0.0, -ang.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(ang.sin(), 0.0, ang.cos()),
        );
        let (x1, x2) = synthetic_sample(r, Vec3F64::new(1.0, 0.1, 0.2));
        assert!(null_space_5x9(&x1, &x2).is_some());
        // A repeat of the last correspondence leaves the rank deficiency in the
        // last QR column even without pivoting; a repeat of the first two needs
        // the column pivoting to move it there.
        for (dup, src) in [(4, 1), (1, 0)] {
            let (mut x1, mut x2) = (x1, x2);
            x1[dup] = x1[src];
            x2[dup] = x2[src];
            assert!(
                null_space_5x9(&x1, &x2).is_none(),
                "{src} repeated at {dup}"
            );
            assert!(
                essential_5pt(&x1, &x2).is_empty(),
                "{src} repeated at {dup}"
            );
            x1[dup].x += 1e-12;
            assert!(
                null_space_5x9(&x1, &x2).is_none(),
                "{src} nearly repeated at {dup}"
            );
        }
    }

    /// A non-finite correspondence is rejected before the QR, so it never
    /// reaches the iterative eigenvalue solve.
    #[test]
    fn test_null_space_5x9_rejects_non_finite_correspondences() {
        let ang: f64 = 0.2;
        let r = Mat3F64::from_cols(
            Vec3F64::new(ang.cos(), 0.0, -ang.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(ang.sin(), 0.0, ang.cos()),
        );
        let (mut x1, x2) = synthetic_sample(r, Vec3F64::new(1.0, 0.1, 0.2));
        x1[0].x = f64::NAN;
        assert!(null_space_5x9(&x1, &x2).is_none());
        assert!(essential_5pt(&x1, &x2).is_empty());
        x1[0].x = f64::INFINITY;
        assert!(null_space_5x9(&x1, &x2).is_none());
        let mut a = [[0.5f64; 10]; 10];
        a[3][4] = f64::NAN;
        assert!(eigenvalues_10(&a)
            .iter()
            .all(|(re, im)| re.is_nan() && im.is_nan()));
    }

    /// The action matrix of a noisy synthetic five-point sample.
    fn sample_action_matrix(seed: &mut u64, noise: f64) -> Option<[[f64; 10]; 10]> {
        let mut rnd = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let (ax, ay, az) = (rnd() * 0.6, rnd() * 0.6, rnd() * 0.6);
        let r = crate::pose::lm_pose::so3_exp(Vec3F64::new(ax, ay, az));
        let t = Vec3F64::new(rnd(), rnd(), rnd()).normalize();
        let mut x1 = [Vec2F64::ZERO; 5];
        let mut x2 = [Vec2F64::ZERO; 5];
        for i in 0..5 {
            let p = Vec3F64::new(rnd() * 4.0, rnd() * 3.0, 4.0 + (rnd() + 0.5) * 6.0);
            let q = r * p + t;
            x1[i] = Vec2F64::new(p.x / p.z + noise * rnd(), p.y / p.z + noise * rnd());
            x2[i] = Vec2F64::new(q.x / q.z + noise * rnd(), q.y / q.z + noise * rnd());
        }
        let basis = null_space_5x9(&x1, &x2)?;
        let mut cm = build_constraint_matrix(&basis);
        gauss_jordan_eliminate_deg3(&mut cm).then(|| build_action_matrix(&cm))
    }

    #[test]
    fn sturm_roots_match_the_qr_iteration() {
        let mut seed = 11u64;
        let (mut agree, mut total, mut declined) = (0, 0, 0);
        for case in 0..3000 {
            let noise = if case % 2 == 0 { 0.0 } else { 2e-3 };
            let Some(mz) = sample_action_matrix(&mut seed, noise) else {
                continue;
            };
            let mut qr: Vec<f64> = real_eigenvalues_10(&mz).collect();
            qr.sort_by(f64::total_cmp);
            total += 1;
            // A declined matrix goes to the QR iteration.
            let Some((roots, n)) = real_roots_sturm(&mz) else {
                declined += 1;
                agree += 1;
                continue;
            };
            let mut st = roots[..n].to_vec();
            st.sort_by(f64::total_cmp);
            let same = st.len() == qr.len()
                && st
                    .iter()
                    .zip(&qr)
                    .all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0));
            agree += usize::from(same);
        }
        assert!(total >= 2900, "{total} samples");
        assert!(agree * 100 >= total * 99, "{agree}/{total} root sets agree");
        assert!(declined * 100 <= total, "{declined}/{total} declined");
    }

    /// `Q diag(d) Qᵀ` for a fixed Householder reflection `Q`.
    fn symmetric_with_eigenvalues(d: &[f64; 10]) -> [[f64; 10]; 10] {
        let v = [0.3, -0.5, 0.2, 0.7, -0.1, 0.4, -0.6, 0.25, 0.15, -0.35];
        let vv: f64 = v.iter().map(|a| a * a).sum();
        let q = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * v[i] * v[j] / vv;
        let mut m = [[0.0f64; 10]; 10];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, mij) in row.iter_mut().enumerate() {
                *mij = (0..10).map(|k| q(i, k) * d[k] * q(j, k)).sum();
            }
        }
        m
    }

    #[test]
    fn sturm_never_reports_a_far_root_for_a_double_one() {
        // A double (or near-double) root has no sign change in its interval;
        // the solver must decline (QR fallback) rather than return a
        // bracket midpoint far from it, and must not drop a root.
        for second in [0.5, 0.5 + 1e-7, 0.5 + 1e-5] {
            let d = [-3.0, -1.5, -0.7, 0.2, 0.5, second, 1.4, 2.2, 3.1, 4.0];
            let m = symmetric_with_eigenvalues(&d);
            if let Some((roots, n)) = real_roots_sturm(&m) {
                // All ten roots, matched one to one (a dropped root fails).
                let mut got = roots[..n].to_vec();
                got.sort_by(f64::total_cmp);
                assert_eq!(n, 10, "second root {second}: {got:?}");
                for (z, e) in got.iter().zip(&d) {
                    assert!((z - e).abs() <= 1e-4, "second root {second}: {got:?}");
                }
            }
        }
    }

    #[test]
    fn reduced_back_substitution_matches_the_full_one() {
        let mut seed = 5u64;
        let (mut ok, mut n) = (0, 0);
        for _ in 0..1000 {
            let Some(mz) = sample_action_matrix(&mut seed, 1e-3) else {
                continue;
            };
            for z in real_eigenvalues_10(&mz) {
                let (Some((xa, ya)), Some((xb, yb))) =
                    (back_substitute(&mz, z), back_substitute_reduced(&mz, z))
                else {
                    continue;
                };
                n += 1;
                let d =
                    ((xa - xb).abs() / xa.abs().max(1.0)).max((ya - yb).abs() / ya.abs().max(1.0));
                ok += usize::from(d <= 1e-6);
            }
        }
        assert!(n >= 2000, "{n} roots");
        assert!(ok * 100 >= n * 99, "{ok}/{n} within 1e-6");
    }

    /// Rows 4–9 of an action matrix whose reduced system (at z = 0:
    /// `a = (m1, m2, m4, m5, m7)`, `b = −m0`) is consistent with `truth`;
    /// with `near_dependent`, column 1 is column 0 plus that multiple of
    /// column 2.
    fn reduced_system(near_dependent: Option<f64>) -> [[f64; 10]; 10] {
        let rows = [
            [1.0, 0.2, -0.3, 0.5, 0.1],
            [0.4, -1.0, 0.7, 0.2, -0.6],
            [-0.5, 0.3, 1.0, -0.4, 0.2],
            [0.2, 0.8, -0.1, 1.0, 0.3],
            [0.6, -0.2, 0.4, 0.3, 1.0],
            [-0.3, 0.5, 0.2, -0.7, 0.4],
        ];
        let truth = [0.7, -0.4, 0.49, -0.28, 0.16];
        let mut mz = [[0.0f64; 10]; 10];
        for (k, row) in rows.iter().enumerate() {
            let mut a = *row;
            if let Some(eps) = near_dependent {
                a[1] = a[0] + eps * a[2];
            }
            let b: f64 = a.iter().zip(&truth).map(|(p, q)| p * q).sum();
            let m = &mut mz[4 + k];
            (m[1], m[2], m[4], m[5], m[7]) = (a[0], a[1], a[2], a[3], a[4]);
            m[0] = -b;
        }
        mz
    }

    #[test]
    fn reduced_back_substitution_declines_a_near_singular_system() {
        let (x, y) = back_substitute_reduced(&reduced_system(None), 0.0).expect("well conditioned");
        assert!(
            (x - 0.7).abs() < 1e-12 && (y + 0.4).abs() < 1e-12,
            "{x} {y}"
        );
        // Pivot ≈ 1e-18 of the diagonal: an absolute 1e-300 floor would
        // solve it; the relative one hands it to the 9×9 back-substitution.
        assert!(back_substitute_reduced(&reduced_system(Some(1e-9)), 0.0).is_none());
    }

    #[test]
    fn sturm_does_not_return_an_excluded_endpoint_root() {
        // The first bisection point is z = 0. With an exact root there, the
        // right interval (0, 2] still holds the root at 1; returning its
        // lower end would report 0 twice and lose 1.
        let d = [-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, 0.0, 1.0];
        let mut m = [[0.0f64; 10]; 10];
        for (i, row) in m.iter_mut().enumerate() {
            row[i] = d[i];
        }
        if let Some((roots, n)) = real_roots_sturm(&m) {
            let mut got = roots[..n].to_vec();
            got.sort_by(f64::total_cmp);
            assert_eq!(n, 10, "{got:?}");
            for (g, e) in got.iter().zip(&d) {
                assert!((g - e).abs() <= 1e-9 * e.abs().max(1.0), "{got:?}");
            }
        }
    }

    /// Five calibrated correspondences (from the #1661 bot review) whose
    /// action matrix has a root near 2.8e5, which inflates the Sturm scale;
    /// the refinement of the root near 1.9 then exhausted its iterations at
    /// 10.14 and the solver returned an E off the essential manifold (cubic
    /// residual 0.46). It must decline to QR instead.
    #[test]
    fn sturm_falls_back_on_an_unconverged_root() {
        let x1 = [
            Vec2F64::new(-0.20177827627893244, -0.13203506442705099),
            Vec2F64::new(0.1344842372244636, 0.0006671087634703489),
            Vec2F64::new(0.14411308713377685, 0.08996770744115289),
            Vec2F64::new(-0.03401767206031296, -0.15516035328109218),
            Vec2F64::new(-0.24365654958609406, -0.11248612991630418),
        ];
        let x2 = [
            Vec2F64::new(-0.1174802474485535, -0.1373533158187138),
            Vec2F64::new(0.17996833289034384, 0.047432144421711515),
            Vec2F64::new(0.1830088493056311, 0.1357128913968143),
            Vec2F64::new(0.06253082352703591, -0.15407805974112707),
            Vec2F64::new(-0.1639796725753731, -0.12042482634422264),
        ];
        // Through the public solver.
        let candidates = essential_5pt(&x1, &x2);
        assert!(!candidates.is_empty());
        for e in &candidates {
            // 2 E Eᵀ E − tr(E Eᵀ) E = 0 for the unit-Frobenius-norm E.
            let e = *e * (1.0 / frobenius_norm33(&e.to_cols_array_2d()));
            let eet = e * e.transpose();
            let tr = eet.x_axis.x + eet.y_axis.y + eet.z_axis.z;
            let c = eet * e * 2.0 - e * tr;
            let residual = frobenius_norm33(&c.to_cols_array_2d());
            assert!(residual < 1e-4, "cubic residual {residual:e}");
        }
    }

    #[test]
    fn sturm_declines_non_finite_matrices() {
        let mut mz = [[0.0f64; 10]; 10];
        mz[4][4] = f64::NAN;
        assert!(real_roots_sturm(&mz).is_none());
    }
}
