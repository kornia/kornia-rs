//! # Fundamental Matrix
//!
//! The fundamental matrix F encodes epipolar geometry in **pixel space**: for corresponding
//! points x1, x2 across two views, `x2ᵀ F x1 = 0`.
//!
//! - 7 DOF: 3×3 matrix (9) minus scale (1) minus rank-2 constraint (1).
//! - Singular values: (σ₁, σ₂, 0). The zero enforces rank 2.
//! - Related to the essential matrix by camera intrinsics: `E = K2ᵀ F K1`,
//!   equivalently `F = K2⁻ᵀ E K1⁻¹`.
//!
//! ## 8-point algorithm
//!
//! Build a design matrix A from ≥8 correspondences, take the null vector of A (last
//! column of V from SVD), reshape into 3×3, enforce rank 2 by zeroing the smallest
//! singular value. Hartley normalization (translate centroid to origin, scale mean
//! distance to √2) is critical for numerical stability.
//!
//! ## Relationship to the essential manifold
//!
//! F and E encode the same geometry at different levels. F works in pixel space (depends
//! on camera intrinsics K), E works in metric space (intrinsics removed). The conversion
//! `E = K2ᵀ F K1` is invertible when K is known.
//!
//! F has 7 DOF; E has only 5 DOF because the essential manifold is a constrained subset
//! (the (σ,σ,0) singular value structure) — those 2 extra DOF in F encode the intrinsics.
//! The essential manifold is itself a quotient of SE(3), losing translation scale and sign
//! (see the [`essential`](super::essential) module).
//!
//! ## Pitfalls
//!
//! - **Transpose bugs are silent**: F and Fᵀ both satisfy rank-2, both have the same
//!   singular values. Only asymmetric tests (epipolar constraint direction, Sampson
//!   distance) catch them.
//! - **Column-major storage**: the SVD null vector is in row-major order. When using
//!   `from_cols`, consecutive 3 elements give columns, not rows — grouping wrong gives Fᵀ.

#![allow(clippy::needless_range_loop)]

use kornia_algebra::{linalg::svd::svd3_f64, Mat3F64, Vec2F64, Vec3F64};
use nalgebra::SMatrix;

use super::normalize::{hartley_of, hartley_transform};

/// Error type for fundamental matrix estimation.
#[derive(thiserror::Error, Debug)]
pub enum FundamentalError {
    /// Input correspondences are invalid or insufficient.
    #[error("Invalid correspondence count, unequal lengths, or non-finite coordinates")]
    InvalidInput,
    /// SVD failed or produced an invalid result.
    #[error("SVD failed to produce a valid fundamental matrix")]
    SvdFailure,
    /// The correspondences do not determine isolated rank-two models.
    #[error("Degenerate fundamental matrix configuration")]
    DegenerateConfiguration,
}

/// Estimate a fundamental matrix with the normalized 8-point algorithm.
///
/// Exactly eight correspondences use a stack-only Householder null-space
/// solver. Larger sets use the least-squares minimizer of the complete design
/// matrix, so every correspondence contributes to a RANSAC refit.
///
/// # Arguments
///
/// * `x1` - Finite points in image 1, with at least eight correspondences.
/// * `x2` - Finite points in image 2, in one-to-one correspondence with `x1`.
///
/// # Returns
///
/// A rank-two fundamental matrix in pixel coordinates.
///
/// # Errors
///
/// Returns [`FundamentalError::InvalidInput`] for unequal, insufficient, or
/// non-finite input, including coordinates that cannot be normalized without
/// overflow. Returns [`FundamentalError::DegenerateConfiguration`] when an
/// exact-eight set does not have rank eight, or when a larger set leaves more
/// than one numerically null direction (repeated, collinear or otherwise
/// underdetermined correspondences), and [`FundamentalError::SvdFailure`] when
/// rank enforcement produces non-finite output.
///
/// # Example
///
/// ```no_run
/// use kornia_3d::pose::fundamental_8point;
/// use kornia_algebra::Vec2F64;
/// let x1 = [
///     Vec2F64::new(10.0, 20.0), Vec2F64::new(30.0, 40.0),
///     Vec2F64::new(50.0, 20.0), Vec2F64::new(60.0, 80.0),
///     Vec2F64::new(15.0, 75.0), Vec2F64::new(90.0, 30.0),
///     Vec2F64::new(35.0, 60.0), Vec2F64::new(75.0, 50.0),
/// ];
/// let x2 = [
///     Vec2F64::new(11.0, 18.0), Vec2F64::new(33.0, 38.0),
///     Vec2F64::new(54.0, 19.0), Vec2F64::new(65.0, 78.0),
///     Vec2F64::new(17.0, 70.0), Vec2F64::new(97.0, 28.0),
///     Vec2F64::new(39.0, 58.0), Vec2F64::new(82.0, 47.0),
/// ];
/// let fundamental = fundamental_8point(&x1, &x2)?;
/// # Ok::<(), kornia_3d::pose::FundamentalError>(())
/// ```
pub fn fundamental_8point(x1: &[Vec2F64], x2: &[Vec2F64]) -> Result<Mat3F64, FundamentalError> {
    if x1.len() != x2.len()
        || x1.len() < 8
        || x1
            .iter()
            .chain(x2)
            .any(|point| !point.x.is_finite() || !point.y.is_finite())
    {
        return Err(FundamentalError::InvalidInput);
    }

    // The Householder kernel is an exact eight-row solver: its eight
    // reflections intentionally leave the ninth coordinate as the null
    // vector. Non-minimal fits form AᵀA so every correspondence contributes
    // to the least-squares estimate.
    if x1.len() != 8 {
        return fundamental_lsq(x1, x2, 0..x1.len());
    }
    let (x1n, t1) = normalize_points_2d(x1);
    let (x2n, t2) = normalize_points_2d(x2);
    if !points_are_finite(&x1n)
        || !points_are_finite(&x2n)
        || !matrix_is_finite(&t1)
        || !matrix_is_finite(&t2)
    {
        return Err(FundamentalError::InvalidInput);
    }
    let fvec = null_vector_householder(&x1n, &x2n)?;
    denormalized_rank2(&fvec, &t1, &t2)
}

/// Least-squares eight-point fundamental matrix of the correspondences
/// `x1[i] ↔ x2[i]` for `i` in `idx`, in pixels and of rank two: the
/// non-minimal path of [`fundamental_8point`], on a subset and without
/// allocating, for local optimization.
///
/// # Errors
///
/// [`FundamentalError::InvalidInput`] for fewer than eight indices or
/// non-finite points, and the errors of [`fundamental_8point`] for
/// degenerate correspondences.
pub(crate) fn fundamental_8point_indices(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    idx: &[usize],
) -> Result<Mat3F64, FundamentalError> {
    if idx.len() < 8 {
        return Err(FundamentalError::InvalidInput);
    }
    fundamental_lsq(x1, x2, idx.iter().copied())
}

/// Hartley-normalized AᵀA fit of the correspondences `idx`, then rank two
/// and denormalization. Normalized coordinates are formed on the fly.
fn fundamental_lsq<I: Iterator<Item = usize> + Clone>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    idx: I,
) -> Result<Mat3F64, FundamentalError> {
    let n1 = hartley_of(x1, idx.clone());
    let n2 = hartley_of(x2, idx.clone());
    let (t1, t2) = (hartley_transform(n1), hartley_transform(n2));
    if !matrix_is_finite(&t1) || !matrix_is_finite(&t2) {
        return Err(FundamentalError::InvalidInput);
    }
    let normalized = |p: Vec2F64, (mx, my, scale): (f64, f64, f64)| {
        Vec2F64::new((p.x - mx) * scale, (p.y - my) * scale)
    };
    let fvec = null_vector_mtm(idx.map(|i| (normalized(x1[i], n1), normalized(x2[i], n2))))?;
    denormalized_rank2(&fvec, &t1, &t2)
}

/// Least-squares null vector of the design matrix of the normalized
/// correspondences `pairs`: accumulate M = AᵀA (9×9 symmetric) via rank-1
/// outer products, then take the eigenvector of the smallest eigenvalue.
#[inline]
fn null_vector_mtm(
    pairs: impl Iterator<Item = (Vec2F64, Vec2F64)>,
) -> Result<[f64; 9], FundamentalError> {
    let mut m = [[0.0f64; 9]; 9];
    for (p1, p2) in pairs {
        let (x, y) = (p1.x, p1.y);
        let (xp, yp) = (p2.x, p2.y);
        let row = [xp * x, xp * y, xp, yp * x, yp * y, yp, x, y, 1.0];
        if row.iter().any(|value| !value.is_finite()) {
            return Err(FundamentalError::InvalidInput);
        }
        for a in 0..9 {
            let ra = row[a];
            for b in a..9 {
                m[a][b] += ra * row[b];
            }
        }
    }
    for a in 0..9 {
        for b in 0..a {
            m[a][b] = m[b][a];
        }
    }
    if m.iter().flatten().any(|value| !value.is_finite()) {
        return Err(FundamentalError::InvalidInput);
    }
    smallest_eigenvector_9x9_sym(&m)
}

/// The fundamental matrix of the normalized-frame null vector `fvec`: rank
/// two enforced, then `F = T2ᵀ F T1`.
fn denormalized_rank2(
    fvec: &[f64; 9],
    t1: &Mat3F64,
    t2: &Mat3F64,
) -> Result<Mat3F64, FundamentalError> {
    let f = Mat3F64::from_cols(
        Vec3F64::new(fvec[0], fvec[3], fvec[6]),
        Vec3F64::new(fvec[1], fvec[4], fvec[7]),
        Vec3F64::new(fvec[2], fvec[5], fvec[8]),
    );
    if !matrix_is_finite(&f) {
        return Err(FundamentalError::SvdFailure);
    }
    let f_denorm = t2.transpose() * enforce_rank2(&f)? * *t1;
    if matrix_is_finite(&f_denorm) {
        Ok(f_denorm)
    } else {
        Err(FundamentalError::SvdFailure)
    }
}

/// Return the 9-vector spanning the null space of an eight-row design matrix A
/// built from the normalized correspondences `x1n` and `x2n` (both length 8).
///
/// Builds the eight columns of Aᵀ, runs 8 Householder reflections
/// ([`householder_step`]), and extracts the null vector as `Q·e₈` via
/// reverse-order application of the reflectors.
#[inline]
fn null_vector_householder(x1n: &[Vec2F64], x2n: &[Vec2F64]) -> Result<[f64; 9], FundamentalError> {
    debug_assert_eq!(x1n.len(), 8);
    let mut cols = [[0.0f64; 9]; 8];
    for (col, (p1, p2)) in cols.iter_mut().zip(x1n.iter().zip(x2n)) {
        let (x, y) = (p1.x, p1.y);
        let (xp, yp) = (p2.x, p2.y);
        *col = [xp * x, xp * y, xp, yp * x, yp * y, yp, x, y, 1.0];
    }
    if cols.as_flattened().iter().any(|value| !value.is_finite()) {
        return Err(FundamentalError::InvalidInput);
    }
    let design_scale = cols
        .as_flattened()
        .iter()
        .fold(0.0f64, |scale, value| scale.max(value.abs()));
    if design_scale == 0.0 {
        return Err(FundamentalError::DegenerateConfiguration);
    }
    let pivot_tolerance = 1e-12 * design_scale;

    let mut us = [[0.0f64; 9]; 8];
    for (k, u) in us.iter_mut().enumerate() {
        householder_step(&mut cols, k, pivot_tolerance, u)
            .ok_or(FundamentalError::DegenerateConfiguration)?;
    }

    // Null vector = Q·e₈ = H₀·H₁·…·H₇·e₈. Apply right-to-left.
    let mut v = [0.0f64; 9];
    v[8] = 1.0;
    for k in (0..8).rev() {
        apply_reflector_col(&mut v, &us[k], k);
    }
    Ok(v)
}

/// One step of a Householder QR on nine-row columns: writes into `u` the unit
/// reflector (`H = I − 2 u uᵀ`, non-zero in `k..9`) that maps `cols[k][k..]`
/// onto `α e_k`, and applies it to the columns after `k`. Returns `α`, or
/// `None` when the tail of `cols[k]` has norm at most `tol`. Shared by the
/// eight-point and five-point solvers, inlined and generic over the column
/// count so each keeps its fixed-size, unrolled loops.
#[inline(always)]
pub(super) fn householder_step<const N: usize>(
    cols: &mut [[f64; 9]; N],
    k: usize,
    tol: f64,
    u: &mut [f64; 9],
) -> Option<f64> {
    *u = [0.0f64; 9];
    let mut norm_sq = 0.0;
    for i in k..9 {
        let v = cols[k][i];
        u[i] = v;
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm <= tol {
        return None;
    }
    let x0 = u[k];
    let alpha = if x0 >= 0.0 { -norm } else { norm };
    u[k] = x0 - alpha;
    // ||u||² = 2·norm·(norm ± x0) analytically — avoids a second pass.
    let unorm_sq = 2.0 * norm * (norm - alpha.signum() * x0);
    if unorm_sq <= tol * tol {
        return None;
    }
    let inv_unorm = 1.0 / unorm_sq.sqrt();
    for v in &mut u[k..] {
        *v *= inv_unorm;
    }
    for col in cols.iter_mut().skip(k + 1) {
        apply_reflector_col(col, u, k);
    }
    Some(alpha)
}

/// Apply H = I - 2·u·uᵀ to the nine-element column `col` in place; `u` is
/// non-zero only in indices `k..9`, so we skip `col[0..k]`. `k` must be at
/// most 9: the SIMD paths rely on it to stay inside the arrays.
///
/// aarch64 path: 2-lane f64 `vfmaq_f64` for both the dot and AXPY passes, one
/// scalar tail at the end. 9-k ∈ {1..9} gives up to 4 vector iters + 1 scalar.
#[inline(always)]
pub(super) fn apply_reflector_col(col: &mut [f64; 9], u: &[f64; 9], k: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64. Both slices contain nine entries;
    // vector accesses are bounded by i + 2 <= 9 and the scalar tail by i < 9.
    unsafe {
        use std::arch::aarch64::{
            vaddvq_f64, vdupq_n_f64, vfmaq_f64, vfmsq_f64, vld1q_f64, vst1q_f64,
        };
        let u_ptr = u.as_ptr();
        let c_ptr = col.as_mut_ptr();
        let mut i = k;
        let mut acc = vdupq_n_f64(0.0);
        while i + 2 <= 9 {
            let uv = vld1q_f64(u_ptr.add(i));
            let cv = vld1q_f64(c_ptr.add(i));
            acc = vfmaq_f64(acc, uv, cv);
            i += 2;
        }
        let mut dot = vaddvq_f64(acc);
        if i < 9 {
            dot += u[i] * col[i];
        }
        let two_dot = 2.0 * dot;
        let tdv = vdupq_n_f64(two_dot);
        let mut i = k;
        while i + 2 <= 9 {
            let uv = vld1q_f64(u_ptr.add(i));
            let cv = vld1q_f64(c_ptr.add(i));
            let new = vfmsq_f64(cv, tdv, uv);
            vst1q_f64(c_ptr.add(i), new);
            i += 2;
        }
        if i < 9 {
            col[i] -= two_dot * u[i];
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if kornia_imgproc::simd::cpu_features().has_avx2
            && kornia_imgproc::simd::cpu_features().has_fma
        {
            // SAFETY: AVX2 and FMA were checked at runtime. `k` is the index of
            // a reflector, and both solvers have at most eight, so `k <= 9`.
            unsafe { apply_reflector_col_avx2(col, u, k) };
            return;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut dot = 0.0;
        for i in k..9 {
            dot += u[i] * col[i];
        }
        let two_dot = 2.0 * dot;
        for i in k..9 {
            col[i] -= two_dot * u[i];
        }
    }
}

/// AVX2 mirror of the `apply_reflector_col` NEON path. 4-lane f64 (`__m256d`)
/// FMA covers the dot accumulator and the AXPY pass; 9-element vector means
/// at most 2 vector iters + a 1-3 element scalar tail. Horizontal reduce
/// uses the standard `extractf128 + addhi` chain (AVX2 has no
/// `vaddvq_f64`-equivalent reduction primitive).
///
/// # Safety
///
/// The CPU must support both AVX2 and FMA, and `k` must be at most 9.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_reflector_col_avx2(col: &mut [f64; 9], u: &[f64; 9], k: usize) {
    use std::arch::x86_64::*;
    let u_ptr = u.as_ptr();
    let c_ptr = col.as_mut_ptr();
    let mut i = k;
    let mut acc = _mm256_setzero_pd();
    while i + 4 <= 9 {
        // SAFETY: `i + 4 <= 9`, the length of `u` and `col`; the sum cannot wrap
        // because `i` starts at `k <= 9`. Unaligned loads accept any address.
        let (uv, cv) = unsafe { (_mm256_loadu_pd(u_ptr.add(i)), _mm256_loadu_pd(c_ptr.add(i))) };
        acc = _mm256_fmadd_pd(uv, cv, acc);
        i += 4;
    }
    let lo128 = _mm256_castpd256_pd128(acc);
    let hi128 = _mm256_extractf128_pd::<1>(acc);
    let sum2 = _mm_add_pd(lo128, hi128);
    let sum2_hi = _mm_unpackhi_pd(sum2, sum2);
    let mut dot = _mm_cvtsd_f64(_mm_add_sd(sum2, sum2_hi));
    while i < 9 {
        dot += u[i] * col[i];
        i += 1;
    }
    let two_dot = 2.0 * dot;
    let tdv = _mm256_set1_pd(two_dot);
    let mut i = k;
    while i + 4 <= 9 {
        // SAFETY: `i + 4 <= 9` without wrapping, as in the loop above, so the
        // loads and the store stay inside the nine entries of `u` and `col`.
        unsafe {
            let uv = _mm256_loadu_pd(u_ptr.add(i));
            let cv = _mm256_loadu_pd(c_ptr.add(i));
            let new = _mm256_fnmadd_pd(tdv, uv, cv);
            _mm256_storeu_pd(c_ptr.add(i), new);
        }
        i += 4;
    }
    while i < 9 {
        col[i] -= two_dot * u[i];
        i += 1;
    }
}

/// Smallest-eigenvector of a 9×9 symmetric PSD matrix.
///
/// Non-minimal fits are noisy, so their smallest eigenvalue is generally not
/// zero. A full symmetric eigendecomposition is required here: fixed-count
/// inverse iteration only converges to the least-squares solution when the
/// smallest eigengap happens to be sufficiently large.
#[inline]
fn smallest_eigenvector_9x9_sym(m: &[[f64; 9]; 9]) -> Result<[f64; 9], FundamentalError> {
    // Rayleigh-quotient iteration when the second eigenvalue is clearly above
    // the degeneracy bound below (by 10⁶); otherwise the eigendecomposition
    // decides.
    if let Some(v) =
        super::null_vector::smallest_eigenvector_9(m, Some(DEGENERACY_GAP_MARGIN * DEGENERACY_GAP))
    {
        return Ok(v);
    }
    let eig = SMatrix::<f64, 9, 9>::from_fn(|r, c| m[r][c]).symmetric_eigen();
    let mut min_idx = 0;
    for i in 1..9 {
        if eig.eigenvalues[i] < eig.eigenvalues[min_idx] {
            min_idx = i;
        }
    }
    // More than one numerically null direction leaves the fundamental
    // matrix underdetermined. Use the squared design's rounding scale;
    // the smallest eigenvalue itself may be positive for noisy full-rank fits.
    let largest = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let second = eig
        .eigenvalues
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != min_idx)
        .map(|(_, value)| *value)
        .fold(f64::INFINITY, f64::min);
    if second <= DEGENERACY_GAP * largest {
        return Err(FundamentalError::DegenerateConfiguration);
    }
    let v = eig.eigenvectors.column(min_idx);
    Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]])
}

/// Relative bound on the second-smallest eigenvalue of the eight-point normal
/// matrix below which the fundamental matrix is underdetermined.
const DEGENERACY_GAP: f64 = 64.0 * f64::EPSILON;

/// How far above [`DEGENERACY_GAP`] the Rayleigh-quotient path must see the
/// second eigenvalue (against the trace, which bounds the largest) before
/// skipping the eigendecomposition's exact test.
const DEGENERACY_GAP_MARGIN: f64 = 1e6;

/// Compute the Sampson distance for a correspondence.
pub fn sampson_distance(f: &Mat3F64, x1: &Vec2F64, x2: &Vec2F64) -> f64 {
    crate::ransac::residuals::sampson::sampson(&crate::ransac::residuals::coeffs(f), *x1, *x2)
}

fn normalize_points_2d(x: &[Vec2F64]) -> ([Vec2F64; 8], Mat3F64) {
    debug_assert_eq!(x.len(), 8);
    let (mx, my, scale) = hartley_of(x, 0..x.len());
    let normalized = std::array::from_fn(|i| {
        let p = x[i];
        Vec2F64::new((p.x - mx) * scale, (p.y - my) * scale)
    });
    (normalized, hartley_transform((mx, my, scale)))
}

#[inline]
fn points_are_finite(points: &[Vec2F64]) -> bool {
    points
        .iter()
        .all(|point| point.x.is_finite() && point.y.is_finite())
}

#[inline]
fn matrix_is_finite(matrix: &Mat3F64) -> bool {
    let values: [f64; 9] = (*matrix).into();
    values.iter().all(|value| value.is_finite())
}

fn enforce_rank2(f: &Mat3F64) -> Result<Mat3F64, FundamentalError> {
    let svd = svd3_f64(f);
    let mut s = *svd.s();
    s.z_axis.z = 0.0;
    let f_rank2 = *svd.u() * s * svd.v().transpose();
    Ok(f_rank2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pinned to OpenCV 5.0.0 (4.12.0 gives the same values):
    /// `cv2.findFundamentalMat(x1[idx], x2[idx], cv2.FM_8POINT)` on the 30
    /// inliers of this 36-match LCG scene (every sixth match is an outlier,
    /// left out of `idx`), scaled to F[2][2] = 1. Values from
    /// `opencv_f8_indices_pin.py` (kornia-ai-docs `scratch/`, same
    /// generator). On noisy matches the normalized eight-point solutions of
    /// different libraries differ slightly (here 5.3e-6 of the largest entry
    /// from OpenCV; scikit-image 0.26 differs more), so the gate is 1e-5 of
    /// it: a transposed or mis-indexed fit is off by order one.
    #[test]
    fn fundamental_8point_indices_matches_opencv() -> Result<(), FundamentalError> {
        let mut state = 9u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64) / (1u64 << 31) as f64
        };
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..36 {
            let (u, v) = (rnd() * 640.0, rnd() * 480.0);
            let d = 2.0 + rnd() * 6.0;
            let mut up = u + 40.0 / d + (rnd() - 0.5);
            let mut vp = v + 0.02 * u - 15.0 / d + (rnd() - 0.5);
            if i % 6 == 5 {
                (up, vp) = (rnd() * 640.0, rnd() * 480.0);
            }
            x1.push(Vec2F64::new(u, v));
            x2.push(Vec2F64::new(up, vp));
        }
        let idx: Vec<usize> = (0..36).filter(|i| i % 6 != 5).collect();
        let opencv: [f64; 9] = [
            -4.845198730161141e-06,
            0.00014831012841001214,
            -2.977751301330864,
            -0.00014184702637978224,
            8.059726027633685e-05,
            -8.595997043220155,
            3.1485203541280185,
            8.557911700874246,
            1.0,
        ];
        let f = fundamental_8point_indices(&x1, &x2, &idx)?;
        let f22 = f.z_axis.z;
        let rows = [f.row(0), f.row(1), f.row(2)];
        let largest = opencv.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        for (k, &want) in opencv.iter().enumerate() {
            let got = rows[k / 3][k % 3] / f22;
            assert!(
                (got - want).abs() <= 1e-5 * largest,
                "F[{}][{}] = {got:e}, OpenCV {want:e}",
                k / 3,
                k % 3
            );
        }
        Ok(())
    }

    #[test]
    fn fundamental_8point_indices_is_the_non_minimal_fit_on_a_subset() {
        let (x1, x2, _) = make_test_correspondences();
        let mut x2_bad = x2.clone();
        // An outlier outside `idx` is ignored.
        x2_bad[0] = Vec2F64::new(1e4, -1e4);
        let idx: Vec<usize> = (1..x1.len()).collect();
        let sub = fundamental_8point_indices(&x1, &x2_bad, &idx).unwrap();
        let all = fundamental_8point(&x1[1..], &x2[1..]).unwrap();
        assert_eq!(<[f64; 9]>::from(sub), <[f64; 9]>::from(all));
        assert!(fundamental_8point_indices(&x1, &x2, &idx[..7]).is_err());
    }

    /// Shared test setup: well-conditioned correspondences from a known two-camera geometry.
    /// Returns (x1, x2, F_true) where x2^T * F_true * x1 = 0 for all pairs.
    fn make_test_correspondences() -> (Vec<Vec2F64>, Vec<Vec2F64>, Mat3F64) {
        let k = Mat3F64::from_cols(
            Vec3F64::new(500.0, 0.0, 0.0),
            Vec3F64::new(0.0, 500.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let k_inv = k.inverse();

        // Rotation ~5.7 deg around Y axis
        let angle = 0.1_f64;
        let r = Mat3F64::from_cols(
            Vec3F64::new(angle.cos(), 0.0, -angle.sin()),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(angle.sin(), 0.0, angle.cos()),
        );
        let t = Vec3F64::new(1.0, 0.0, 0.2);
        let t_len = t.length();
        let t_unit = Vec3F64::new(t.x / t_len, t.y / t_len, t.z / t_len);

        // E = [t]_x * R, F = K^{-T} E K^{-1}
        let tx = Mat3F64::from_cols(
            Vec3F64::new(0.0, t_unit.z, -t_unit.y),
            Vec3F64::new(-t_unit.z, 0.0, t_unit.x),
            Vec3F64::new(t_unit.y, -t_unit.x, 0.0),
        );
        let e = tx * r;
        let f_true = k_inv.transpose() * e * k_inv;

        // 3D points well-spread in front of both cameras
        let pts = [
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
            Vec3F64::new(0.3, -0.1, 3.2),
            Vec3F64::new(-0.6, 0.2, 5.8),
        ];

        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        for p in &pts {
            let p1 = k * *p;
            x1.push(Vec2F64::new(p1.x / p1.z, p1.y / p1.z));
            let p2_cam = r * *p + t;
            let p2 = k * p2_cam;
            x2.push(Vec2F64::new(p2.x / p2.z, p2.y / p2.z));
        }

        (x1, x2, f_true)
    }

    #[test]
    fn test_fundamental_8point_epipolar_constraint() {
        let (x1, x2, _) = make_test_correspondences();

        let f_est = fundamental_8point(&x1, &x2).unwrap();

        // Check rank-2 property
        let svd = svd3_f64(&f_est);
        let s = svd.s();
        assert!(
            s.z_axis.z.abs() < 1e-6,
            "smallest singular value should be near zero (rank-2 constraint), got: {}",
            s.z_axis.z
        );

        // Check epipolar constraint: x2^T * F_est * x1 ≈ 0 for all correspondences.
        // This would FAIL with large errors if F were transposed.
        for i in 0..x1.len() {
            let x1h = Vec3F64::new(x1[i].x, x1[i].y, 1.0);
            let x2h = Vec3F64::new(x2[i].x, x2[i].y, 1.0);
            let err = x2h.dot(f_est * x1h);
            assert!(
                err.abs() < 1e-8,
                "epipolar constraint violated for point {i}: err = {err}"
            );
        }
    }

    #[test]
    fn test_fundamental_8point_sampson_distance_near_zero() {
        let (x1, x2, _) = make_test_correspondences();

        let f_est = fundamental_8point(&x1, &x2).unwrap();

        // Sampson distance (first-order geometric error) should be near zero
        // for all correspondences when F is correctly oriented.
        for i in 0..x1.len() {
            let d = sampson_distance(&f_est, &x1[i], &x2[i]);
            assert!(
                d < 1e-10,
                "sampson distance too large for point {i}: d = {d}"
            );
        }
    }

    #[test]
    fn test_fundamental_8point_proportional_to_true() {
        let (x1, x2, f_true) = make_test_correspondences();

        let f_est = fundamental_8point(&x1, &x2).unwrap();

        // Normalize both matrices by Frobenius norm, then check element-wise proportionality.
        // This catches a transpose: F^T normalized differs from F normalized.
        let f_true_arr: [f64; 9] = f_true.into();
        let f_est_arr: [f64; 9] = f_est.into();

        let norm_true: f64 = f_true_arr.iter().map(|v| v * v).sum::<f64>().sqrt();
        let norm_est: f64 = f_est_arr.iter().map(|v| v * v).sum::<f64>().sqrt();

        // Find scale factor from a large element
        let mut scale = 0.0;
        for i in 0..9 {
            let a = f_true_arr[i] / norm_true;
            if a.abs() > 0.05 {
                scale = (f_est_arr[i] / norm_est) / a;
                break;
            }
        }
        assert!(scale.abs() > 1e-6, "could not determine scale factor");

        for i in 0..9 {
            let a = f_true_arr[i] / norm_true;
            let b = f_est_arr[i] / norm_est;
            let diff = (b - scale * a).abs();
            assert!(
                diff < 1e-4,
                "F_est not proportional to F_true at element {i}: expected {}, got {}, diff = {diff}",
                scale * a, b
            );
        }
    }

    #[test]
    fn test_sampson_distance_zero_on_epipolar_line() {
        let (_, _, f_true) = make_test_correspondences();

        // Pick an arbitrary point and find its match on the epipolar line
        let x1 = Vec2F64::new(350.0, 200.0);
        let x1h = Vec3F64::new(x1.x, x1.y, 1.0);
        let l = f_true * x1h;
        // Find x2 on line l: l.x * u + l.y * v + l.z = 0
        // Choose u = 300, solve for v
        let u = 300.0;
        let v = -(l.x * u + l.z) / l.y;
        let x2 = Vec2F64::new(u, v);

        let d = sampson_distance(&f_true, &x1, &x2);
        assert!(d < 1e-10, "sampson distance = {d}");
    }

    // ---------------------------------------------------------------------
    // Solver-internal tests: these exercise the null-space kernels directly,
    // so a regression in Householder/eigensolver/NEON gets caught without being
    // masked by the rank-2 enforcement and denormalization that follow.
    // ---------------------------------------------------------------------

    /// Frobenius norm of a 9-vector treated as a flattened 3×3.
    fn vec9_norm(v: &[f64; 9]) -> f64 {
        v.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// |A·v|₂ for A implicit in the normalized correspondences.
    fn residual_norm(x1n: &[Vec2F64], x2n: &[Vec2F64], v: &[f64; 9]) -> f64 {
        let mut rr = 0.0;
        for i in 0..x1n.len() {
            let (x, y) = (x1n[i].x, x1n[i].y);
            let (xp, yp) = (x2n[i].x, x2n[i].y);
            let r = xp * x * v[0]
                + xp * y * v[1]
                + xp * v[2]
                + yp * x * v[3]
                + yp * y * v[4]
                + yp * v[5]
                + x * v[6]
                + y * v[7]
                + v[8];
            rr += r * r;
        }
        rr.sqrt()
    }

    #[test]
    fn test_null_vector_householder_kills_design_matrix() {
        // Build normalized correspondences with a known planar rank (rank 8 ⇒
        // exact 1-D null space exists). Use fundamental_8point's Hartley
        // normalizer so the design matrix is well-conditioned.
        let (x1, x2, _) = make_test_correspondences();
        let (x1n, _) = normalize_points_2d(&x1[..8]);
        let (x2n, _) = normalize_points_2d(&x2[..8]);

        let v = null_vector_householder(&x1n, &x2n).unwrap();

        let norm = vec9_norm(&v);
        assert!((norm - 1.0).abs() < 1e-10, "null vector not unit: {norm}");

        let res = residual_norm(&x1n, &x2n, &v);
        assert!(res < 1e-10, "A·v residual too large: {res}");
    }

    #[test]
    fn test_null_vector_mtm_kills_design_matrix() {
        // Non-planar clean correspondences determine a unique fundamental
        // matrix; all twelve rows must share the recovered null direction.
        let (x1, x2, _) = make_test_correspondences();
        let normalize_fixture = |points: &[Vec2F64]| {
            let (mx, my, scale) = hartley_of(points, 0..points.len());
            points
                .iter()
                .map(|p| Vec2F64::new((p.x - mx) * scale, (p.y - my) * scale))
                .collect::<Vec<_>>()
        };
        let x1n = normalize_fixture(&x1);
        let x2n = normalize_fixture(&x2);

        let v = null_vector_mtm(x1n.iter().copied().zip(x2n.iter().copied())).unwrap();
        let norm = vec9_norm(&v);
        assert!((norm - 1.0).abs() < 1e-8, "null vector not unit: {norm}");

        let res = residual_norm(&x1n, &x2n, &v);
        assert!(res < 1e-6, "A·v residual too large: {res}");
    }

    #[test]
    fn test_null_vector_householder_and_mtm_agree_on_same_input() {
        // Both kernels must recover the same null vector (up to sign) on
        // identical eight-match input.
        let (x1, x2, _) = make_test_correspondences();
        let (x1n, _) = normalize_points_2d(&x1[..8]);
        let (x2n, _) = normalize_points_2d(&x2[..8]);

        let vh = null_vector_householder(&x1n, &x2n).unwrap();
        let vm = null_vector_mtm(x1n.iter().copied().zip(x2n.iter().copied())).unwrap();

        // Align signs by the largest-magnitude entry so comparison is direction-agnostic.
        let mut k = 0;
        for i in 1..9 {
            if vh[i].abs() > vh[k].abs() {
                k = i;
            }
        }
        let sign = if vh[k] * vm[k] < 0.0 { -1.0 } else { 1.0 };
        for i in 0..9 {
            let d = (vh[i] - sign * vm[i]).abs();
            assert!(d < 1e-6, "paths disagree at {i}: h={} m={}", vh[i], vm[i]);
        }
    }

    #[test]
    fn test_smallest_eigenvector_9x9_sym_known_spectrum() {
        // Build M = Σ λ_i · e_i · e_iᵀ with eigenvalues [10, 9, 8, …, 2, 0]
        // (smallest = 0, eigenvector = e₈). Verify recovery.
        let mut m = [[0.0f64; 9]; 9];
        let evals = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 2.0, 0.0];
        for (i, &lam) in evals.iter().enumerate() {
            m[i][i] = lam;
        }
        let v = smallest_eigenvector_9x9_sym(&m).unwrap();
        // Smallest eigenvalue is at index 8, so v should be ±e₈.
        assert!(v[8].abs() > 0.99, "expected |v[8]|≈1, got {}", v[8]);
        for (i, &x) in v.iter().enumerate().take(8) {
            assert!(x.abs() < 1e-6, "expected v[{i}]≈0, got {x}");
        }
    }

    #[test]
    fn test_smallest_eigenvector_9x9_sym_rotated_spectrum() {
        // Non-diagonal: M = Qᵀ · diag(λ) · Q where Q is a random-ish orthogonal
        // rotation. Verify we recover Qᵀ · e₈ (column 8 of Qᵀ).
        // Use a simple block rotation in (0,1), (2,3), (4,5), (6,7) planes.
        let theta = [0.7_f64, 1.1, -0.4, 2.1];
        // Q = block-diag of 2×2 rotations + 1 on diagonal 8.
        let mut q = [[0.0f64; 9]; 9];
        for b in 0..4 {
            let c = theta[b].cos();
            let s = theta[b].sin();
            q[2 * b][2 * b] = c;
            q[2 * b][2 * b + 1] = -s;
            q[2 * b + 1][2 * b] = s;
            q[2 * b + 1][2 * b + 1] = c;
        }
        q[8][8] = 1.0;
        let diag = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 1e-10];
        // M = Qᵀ · D · Q  (symmetric by construction)
        let mut m = [[0.0f64; 9]; 9];
        for i in 0..9 {
            for j in 0..9 {
                let mut s = 0.0;
                for k in 0..9 {
                    s += q[k][i] * diag[k] * q[k][j];
                }
                m[i][j] = s;
            }
        }
        let v = smallest_eigenvector_9x9_sym(&m).unwrap();
        let norm = vec9_norm(&v);
        assert!((norm - 1.0).abs() < 1e-10, "not unit: {norm}");
        // Verify M·v ≈ 0 (up to the 1e-10 shift).
        let mut mv = [0.0f64; 9];
        for i in 0..9 {
            for j in 0..9 {
                mv[i] += m[i][j] * v[j];
            }
        }
        let res = vec9_norm(&mv);
        assert!(res < 1e-7, "M·v not near zero: {res}");
    }

    #[test]
    fn test_smallest_eigenvector_9x9_sym_resolves_close_full_rank_eigenvalues() {
        // Noisy non-minimal fits have a full-rank AᵀA. With λ₀ and λ₁ this
        // close, three fixed inverse iterations from the old uniform seed
        // retain almost equal components in e₀ and e₁ instead of finding the
        // least-squares direction. The symmetric eigensolver must select e₀.
        let eigenvalues = [1.0, 1.001, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut m = [[0.0f64; 9]; 9];
        for i in 0..9 {
            m[i][i] = eigenvalues[i];
        }

        let v = smallest_eigenvector_9x9_sym(&m).unwrap();
        assert!(v[0].abs() > 0.999_999, "expected the e₀ eigendirection");
        for (i, &component) in v.iter().enumerate().skip(1) {
            assert!(component.abs() < 1e-6, "expected v[{i}]≈0, got {component}");
        }

        // This is the exact behavior of the former three-step inverse
        // iteration on a diagonal matrix. It demonstrates that the regression
        // is full-rank and sensitive to the fixed iteration count.
        let mut old = [1.0 / 3.0; 9];
        for _ in 0..3 {
            for i in 0..9 {
                old[i] /= eigenvalues[i];
            }
            let inv_norm = 1.0 / old.iter().map(|x| x * x).sum::<f64>().sqrt();
            for value in &mut old {
                *value *= inv_norm;
            }
        }
        assert!(
            old[0].abs() < 0.8,
            "three inverse steps unexpectedly resolved the close eigengap"
        );
    }

    /// `householder_step` reflects the tail of column `k` onto `α e_k`, with
    /// `α` of the opposite sign to the leading entry so that a column nearly
    /// parallel to `e_k` does not cancel, and applies the same reflector to
    /// the later columns.
    #[test]
    fn test_householder_step_reflects_onto_e_k_without_cancellation() {
        let later = [0.5, 0.25, -1.0, 2.0, 0.75, -0.5, 1.5, -2.0, 1.0];
        for k in [0, 3] {
            for lead in [1.0, -1.0] {
                let mut cols = [[0.0f64; 9]; 5];
                cols[k][k] = lead;
                cols[k][k + 1] = 1e-9;
                cols[4] = later;
                let column = cols[k];
                let mut u = [0.0; 9];
                let alpha = householder_step(&mut cols, k, 0.0, &mut u)
                    .expect("a non-zero column has a reflector");
                // ‖column‖ = √(1 + 1e-18) rounds to 1.
                assert_eq!(alpha, -lead, "k {k}, lead {lead}");
                let mut reflected = column;
                apply_reflector_col(&mut reflected, &u, k);
                assert!((reflected[k] - alpha).abs() < 1e-15, "{reflected:?}");
                assert!(
                    reflected[k + 1..].iter().all(|v| v.abs() < 1e-15),
                    "{reflected:?}"
                );
                let tail_norm = |c: &[f64; 9]| c[k..].iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!((tail_norm(&cols[4]) - tail_norm(&later)).abs() < 1e-12);
                assert_eq!(cols[4][..k], later[..k]);
            }
        }
    }

    #[test]
    fn test_apply_reflector_col_is_involution() {
        // H = I - 2uuᵀ for unit u is its own inverse — applying twice returns
        // the original vector (to within floating-point roundoff).
        let mut u = [0.0f64; 9];
        u[2] = 0.6;
        u[3] = 0.8;
        // Normalized in indices [2..4].
        let original = [0.1_f64, 0.3, -0.5, 1.2, 2.0, -1.1, 0.7, -0.2, 0.05];
        let mut col = original;
        apply_reflector_col(&mut col, &u, 2);
        apply_reflector_col(&mut col, &u, 2);
        for i in 0..9 {
            assert!(
                (col[i] - original[i]).abs() < 1e-12,
                "H²≠I at {i}: got {} want {}",
                col[i],
                original[i]
            );
        }
    }

    #[test]
    fn test_apply_reflector_col_preserves_norm() {
        // Orthogonal transformation → ‖H·v‖₂ = ‖v‖₂.
        let mut u = [0.0f64; 9];
        // u supported on indices 1..9 (k=1). Normalize.
        let raw = [0.0, 0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.6, -0.1];
        let mut nn = 0.0;
        for (i, &r) in raw.iter().enumerate() {
            u[i] = r;
            nn += r * r;
        }
        let inv = 1.0 / nn.sqrt();
        for i in 1..9 {
            u[i] *= inv;
        }
        let original = [1.0_f64, 2.0, 3.0, -1.0, 0.5, -2.0, 0.1, -0.7, 1.4];
        let before: f64 = original.iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut col = original;
        apply_reflector_col(&mut col, &u, 1);
        let after: f64 = col.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            (before - after).abs() < 1e-12,
            "norm not preserved: {before} vs {after}"
        );
    }

    #[test]
    fn test_apply_reflector_col_reflects_u_to_minus_u() {
        // Classic property: H·u = -u when u is the reflector direction.
        let mut u = [0.0f64; 9];
        // Supported in 3..9, unit-norm.
        let raw = [0.0, 0.0, 0.0, 0.5, -0.3, 0.6, 0.2, -0.4, 0.1];
        let mut nn = 0.0;
        for (i, &r) in raw.iter().enumerate() {
            u[i] = r;
            nn += r * r;
        }
        let inv = 1.0 / nn.sqrt();
        for i in 3..9 {
            u[i] *= inv;
        }
        let mut col = [0.0f64; 9];
        col[3..9].copy_from_slice(&u[3..9]);
        apply_reflector_col(&mut col, &u, 3);
        for i in 3..9 {
            assert!(
                (col[i] + u[i]).abs() < 1e-12,
                "H·u ≠ -u at {i}: got {} want {}",
                col[i],
                -u[i]
            );
        }
    }

    #[test]
    fn test_fundamental_8point_large_n_hits_mtm_path() {
        // n=100 → dispatch sends this through null_vector_mtm. Verify the full
        // pipeline (including the symmetric eigensolver) still
        // produces a valid F.
        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        for i in 0..100 {
            let p = Vec3F64::new(
                (i % 10) as f64 * 0.4 - 2.0,
                (i / 10) as f64 * 0.3 - 1.5,
                3.0 + (i * 7 % 13) as f64 * 0.4,
            );
            let angle = 0.1_f64;
            let q = Vec3F64::new(
                angle.cos() * p.x + angle.sin() * p.z + 0.5,
                p.y + 0.1,
                -angle.sin() * p.x + angle.cos() * p.z + 0.2,
            );
            x1.push(Vec2F64::new(
                800.0 * p.x / p.z + 320.0,
                800.0 * p.y / p.z + 240.0,
            ));
            x2.push(Vec2F64::new(
                800.0 * q.x / q.z + 320.0,
                800.0 * q.y / q.z + 240.0,
            ));
        }
        let f = fundamental_8point(&x1, &x2).expect("should succeed on clean data");
        // Rank-2 constraint enforced by the solver.
        let svd = svd3_f64(&f);
        assert!(
            svd.s().z_axis.z.abs() < 1e-6,
            "rank-2 violated: σ₃={}",
            svd.s().z_axis.z
        );
        // Epipolar constraint residual on every correspondence.
        for i in 0..x1.len() {
            let x1h = Vec3F64::new(x1[i].x, x1[i].y, 1.0);
            let x2h = Vec3F64::new(x2[i].x, x2[i].y, 1.0);
            let err = x2h.dot(f * x1h);
            assert!(err.abs() < 1e-6, "point {i}: x2ᵀFx1 = {err}");
        }
    }

    #[test]
    fn test_fundamental_8point_noisy_data_is_stable() {
        // Small Gaussian-style perturbation (±0.3 px) on projected points
        // should not blow up the solver. A poorly conditioned null-space
        // extraction shows up here as NaN / huge residuals.
        let (mut x1, mut x2, _) = make_test_correspondences();
        // Deterministic pseudo-noise from a linear congruential sequence.
        let mut seed = 12345u64;
        let mut next_noise = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 1.0) * 0.3
        };
        for p in x1.iter_mut().chain(x2.iter_mut()) {
            p.x += next_noise();
            p.y += next_noise();
        }
        let f = fundamental_8point(&x1, &x2).expect("solver should not fail on noisy data");
        // All entries finite.
        let farr: [f64; 9] = f.into();
        for (i, &v) in farr.iter().enumerate() {
            assert!(v.is_finite(), "F[{i}] not finite: {v}");
        }
        // Sampson distance is small but not zero under noise; sanity-check
        // it stays bounded rather than NaN-or-huge.
        let median_d = {
            let mut ds: Vec<f64> = (0..x1.len())
                .map(|i| sampson_distance(&f, &x1[i], &x2[i]))
                .collect();
            ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ds[ds.len() / 2]
        };
        assert!(
            median_d < 1.0,
            "median Sampson distance under light noise exploded: {median_d}"
        );
    }

    #[test]
    fn test_fundamental_8point_nonminimal_noisy_fit_uses_every_match() {
        // A non-minimal RANSAC refit is a least-squares problem. Reordering
        // its noisy matches must therefore leave its estimate unchanged (up
        // to the summation round-off in AᵀA). This catches implementations
        // that accidentally use only the first eight rows of the design
        // matrix.
        let (mut x1, mut x2, _) = make_test_correspondences();
        for (i, p) in x2.iter_mut().enumerate() {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            p.x += s * (0.11 + 0.017 * i as f64);
            p.y -= s * (0.07 + 0.013 * i as f64);
        }

        let f = fundamental_8point(&x1, &x2).expect("non-minimal fit should succeed");
        x1.reverse();
        x2.reverse();
        let f_reversed =
            fundamental_8point(&x1, &x2).expect("permuted non-minimal fit should succeed");

        let a: [f64; 9] = f.into();
        let b: [f64; 9] = f_reversed.into();
        let norm_a = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_b = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        let sign = if a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() < 0.0 {
            -1.0
        } else {
            1.0
        };
        let direction_error = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x / norm_a - sign * y / norm_b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            direction_error < 1e-10,
            "non-minimal fit changed after permutation: direction error = {direction_error}"
        );
    }

    #[test]
    fn test_fundamental_8point_rejects_nonfinite_nonminimal_input() {
        let (mut x1, mut x2, _) = make_test_correspondences();
        x1[8].x = f64::NAN;
        assert!(matches!(
            fundamental_8point(&x1, &x2),
            Err(FundamentalError::InvalidInput)
        ));

        x1[8].x = 0.0;
        x2[10].y = f64::INFINITY;
        assert!(matches!(
            fundamental_8point(&x1, &x2),
            Err(FundamentalError::InvalidInput)
        ));
    }

    #[test]
    fn test_fundamental_8point_rejects_finite_coordinates_that_overflow_normalization() {
        let (mut x1, mut x2, _) = make_test_correspondences();
        x1[0].x = f64::MAX;
        x1[1].x = f64::MAX;
        assert!(matches!(
            fundamental_8point(&x1, &x2),
            Err(FundamentalError::InvalidInput)
        ));

        x1[0].x = 0.0;
        x1[1].x = 0.0;
        x2[0].y = -f64::MAX;
        x2[1].y = -f64::MAX;
        assert!(matches!(
            fundamental_8point(&x1, &x2),
            Err(FundamentalError::InvalidInput)
        ));
    }

    #[test]
    fn test_fundamental_8point_rejects_degenerate_exact_eight_sets() {
        let repeated1 = vec![Vec2F64::new(4.0, -2.0); 8];
        let repeated2 = vec![Vec2F64::new(-3.0, 5.0); 8];
        assert!(matches!(
            fundamental_8point(&repeated1, &repeated2),
            Err(FundamentalError::DegenerateConfiguration)
        ));

        let collinear1: Vec<_> = (0..8)
            .map(|i| Vec2F64::new(i as f64, 2.0 * i as f64 + 1.0))
            .collect();
        let collinear2: Vec<_> = (0..8)
            .map(|i| Vec2F64::new(3.0 * i as f64 - 4.0, -i as f64))
            .collect();
        assert!(matches!(
            fundamental_8point(&collinear1, &collinear2),
            Err(FundamentalError::DegenerateConfiguration)
        ));
    }

    #[test]
    fn test_fundamental_8point_rejects_degenerate_nonminimal_sets() {
        for n in [9, 12, 65] {
            let repeated1 = vec![Vec2F64::new(4.0, -2.0); n];
            let repeated2 = vec![Vec2F64::new(-3.0, 5.0); n];
            assert!(matches!(
                fundamental_8point(&repeated1, &repeated2),
                Err(FundamentalError::DegenerateConfiguration)
            ));
            let collinear1: Vec<_> = (0..n)
                .map(|i| Vec2F64::new(i as f64, 2.0 * i as f64 + 1.0))
                .collect();
            let collinear2: Vec<_> = (0..n)
                .map(|i| Vec2F64::new(3.0 * i as f64 - 4.0, -(i as f64)))
                .collect();
            assert!(matches!(
                fundamental_8point(&collinear1, &collinear2),
                Err(FundamentalError::DegenerateConfiguration)
            ));
        }
    }
}
