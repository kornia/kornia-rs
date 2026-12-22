#![allow(clippy::needless_range_loop)]

use super::normalize::{hartley_of, hartley_transform, has_near_collinear_triplet, Hartley};
use crate::linalg;
use faer::prelude::Solve;
use kornia_algebra::{linalg::svd::svd3_f64, Mat3F64, Vec2F64, Vec3F64};
use nalgebra::SMatrix;

/// Error type for homography estimation.
#[derive(thiserror::Error, Debug)]
pub enum HomographyError {
    /// Homography matrix is singular or near-singular.
    #[error("Homography determinant too small (near-singular matrix)")]
    SingularMatrix,

    /// Cheirality constraint violated.
    #[error("Cheirality check failed")]
    CheiralityCheckFailed,

    /// Input correspondences are invalid or insufficient.
    #[error("Need at least {required} correspondences with equal lengths")]
    InvalidInput {
        /// Minimum required correspondences.
        required: usize,
    },
}

/// Compute the homography matrix from four 2d point correspondences.
///
/// Closed form through the projective basis: with `P = [p0 p1 p2]` and
/// `λ = P⁻¹ p3`, the matrix `A = P diag(λ)` maps the canonical basis and
/// `(1, 1, 1)` to the four source points; `B = Q diag(μ)` with `μ = Q⁻¹ q3`
/// does the same for the destination, and `H ∝ B A⁻¹ = Q diag(μᵢ Λᵢ) P⁻¹`
/// with `Λ = (λ1 λ2, λ0 λ2, λ0 λ1)` (the quadrilateral-to-quadrilateral
/// mapping of P. Heckbert, *Fundamentals of Texture Mapping and Image
/// Warping*, UC Berkeley, 1989). Both point sets are Hartley-normalized
/// first, so precision does not depend on where the points sit. Two 3×3
/// inverses and products on the stack, against an 8×8 LU solve, for the same
/// `H` up to rounding.
///
/// * `x1` - The source 2d points with shape (4, 2).
/// * `x2` - The destination 2d points with shape (4, 2).
/// * `homo` - The output homography matrix from src to dst with shape (3, 3),
///   normalized to `homo[2][2] = 1`.
///
/// # Errors
///
/// Returns [`HomographyError::SingularMatrix`] when the configuration is
/// degenerate: the points of one image coincide, a coordinate is not finite,
/// `homo[2][2]` cannot be normalized to one, the result is not finite, or its
/// determinant is below `1e-8` (for example three collinear points). The
/// `h[2][2]` test is relative to the projective row and the source
/// denormalization terms, so a large destination translation does not reject
/// an otherwise valid fit.
pub fn homography_4pt2d(
    x1: &[[f64; 2]; 4],
    x2: &[[f64; 2]; 4],
    homo: &mut [[f64; 3]; 3],
) -> Result<(), HomographyError> {
    // Each point set is Hartley-normalized (x̂ = σ (x − c)) so the inverses
    // keep their precision far from the origin; H = T2⁻¹ Ĥ T1 undoes it.
    let to_vec = |x: &[[f64; 2]; 4]| -> [Vec2F64; 4] { x.map(|p| Vec2F64::new(p[0], p[1])) };
    let (Some(n1), Some(n2)) = (
        Hartley::new_noncoincident(&to_vec(x1)),
        Hartley::new_noncoincident(&to_vec(x2)),
    ) else {
        return Err(HomographyError::SingularMatrix);
    };
    let y1: [[f64; 2]; 4] = std::array::from_fn(|i| [n1.x[i], n1.y[i]]);
    let y2: [[f64; 2]; 4] = std::array::from_fn(|i| [n2.x[i], n2.y[i]]);
    if has_near_collinear_triplet(&y1, COLLINEAR_AREA_TOL)
        || has_near_collinear_triplet(&y2, COLLINEAR_AREA_TOL)
    {
        return Err(HomographyError::SingularMatrix);
    }
    // P = [p0 p1 p2] and Q = [q0 q1 q2] in homogeneous form. P λ = p3 and
    // Q μ = q3 give H ∝ Q diag(μ / λ) P⁻¹, scaled here by λ0 λ1 λ2 so that no
    // λ is divided by: λi = 0 (p3 on the line through two others) leaves a
    // rank-deficient H that the determinant check rejects. A singular P or Q
    // gives a non-finite inverse, which the checks below reject.
    let hom = |p: [f64; 2]| Vec3F64::new(p[0], p[1], 1.0);
    let p = Mat3F64::from_cols(hom(y1[0]), hom(y1[1]), hom(y1[2]));
    let (q0, q1, q2) = (hom(y2[0]), hom(y2[1]), hom(y2[2]));
    let q = Mat3F64::from_cols(q0, q1, q2);
    let p_inv = p.inverse();
    let lambda = p_inv * hom(y1[3]);
    let mu = q.inverse() * hom(y2[3]);
    let d = Vec3F64::new(
        mu.x * lambda.y * lambda.z,
        mu.y * lambda.x * lambda.z,
        mu.z * lambda.x * lambda.y,
    );
    let qd = Mat3F64::from_cols(q0 * d.x, q1 * d.y, q2 * d.z);
    let hn_cols = (qd * p_inv).to_cols_array();
    let hn: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| hn_cols[3 * c + r]));
    // H = T2⁻¹ Ĥ T1 with T = [[σ, 0, −σ cx], [0, σ, −σ cy], [0, 0, 1]].
    let mut ht1 = [[0.0f64; 3]; 3];
    for r in 0..3 {
        ht1[r][0] = hn[r][0] * n1.scale;
        ht1[r][1] = hn[r][1] * n1.scale;
        ht1[r][2] = hn[r][2] - (hn[r][0] * n1.cx + hn[r][1] * n1.cy) * n1.scale;
    }
    let inv_s2 = 1.0 / n2.scale;
    let mut h = [[0.0f64; 3]; 3];
    for c in 0..3 {
        h[0][c] = ht1[0][c] * inv_s2 + n2.cx * ht1[2][c];
        h[1][c] = ht1[1][c] * inv_s2 + n2.cy * ht1[2][c];
        h[2][c] = ht1[2][c];
    }

    // `h[2][2]` is formed while undoing the source normalization. Compare it
    // only with the terms in that subtraction and the projective row; a large
    // destination translation affects the first two rows but not whether this
    // normalization is well-defined.
    let h22_scale = hn[2][2]
        .abs()
        .max((hn[2][0] * n1.cx * n1.scale).abs())
        .max((hn[2][1] * n1.cy * n1.scale).abs())
        .max(hn[2][0].abs())
        .max(hn[2][1].abs());
    let h22 = h[2][2].abs();
    if h22.is_nan() || h22 <= H22_NORMALIZE_TOL * h22_scale {
        return Err(HomographyError::SingularMatrix);
    }
    let inv = 1.0 / h[2][2];
    for row in h.iter_mut() {
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    h[2][2] = 1.0;
    *homo = h;

    if !homo.iter().flatten().all(|v| v.is_finite()) || linalg::det_mat33(homo).abs() < 1e-8 {
        return Err(HomographyError::SingularMatrix);
    }

    Ok(())
}

/// `h[2][2]` relative to its source-denormalization terms below which it
/// cannot be normalized to one.
const H22_NORMALIZE_TOL: f64 = 1e-12;

// Hartley-normalized coordinates are O(1). This absorbs the two subtracts
// and two products in the area calculation without an input-scale cutoff.
const COLLINEAR_AREA_TOL: f64 = 32.0 * f64::EPSILON;

/// Compute the homography matrix from N≥4 2D point correspondences using the
/// Direct Linear Transform (DLT) with Hartley normalization.
///
/// Equivalent to `cv2.findHomography(src, dst, method=0)` — pure least-squares,
/// no outlier rejection. Use `ransac_homography` when the correspondences contain
/// outliers.
///
/// # Arguments
///
/// * `x1` - Source 2D points (len ≥ 4).
/// * `x2` - Destination 2D points (must match `x1.len()`).
///
/// # Returns
///
/// The 3x3 homography mapping `x1 → x2`, normalized so `H[2][2] = 1`.
///
/// # Errors
///
/// [`HomographyError::InvalidInput`] when the lengths differ or there are
/// fewer than four points; [`HomographyError::SingularMatrix`] when the fit
/// is not finite or `|det H| < 1e-8`.
pub fn homography_dlt(x1: &[Vec2F64], x2: &[Vec2F64]) -> Result<Mat3F64, HomographyError> {
    if x1.len() != x2.len() || x1.len() < 4 {
        return Err(HomographyError::InvalidInput { required: 4 });
    }
    homography_dlt_core(x1, x2, 0..x1.len())
}

/// [`homography_dlt`] of the correspondences `x1[i] → x2[i]` for `i` in
/// `idx`, without allocating, for local optimization.
///
/// # Errors
///
/// Those of [`homography_dlt`], with fewer than four indices as
/// [`HomographyError::InvalidInput`].
pub(crate) fn homography_dlt_indices(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    idx: &[usize],
) -> Result<Mat3F64, HomographyError> {
    if idx.len() < 4 {
        return Err(HomographyError::InvalidInput { required: 4 });
    }
    homography_dlt_core(x1, x2, idx.iter().copied())
}

fn homography_dlt_core<I: Iterator<Item = usize> + Clone>(
    x1: &[Vec2F64],
    x2: &[Vec2F64],
    idx: I,
) -> Result<Mat3F64, HomographyError> {
    // Hartley normalization — raw pixel coords make the DLT system ill-conditioned
    // (entries in M scale as x² → 1e10 range for 1080p). Normalizing brings the
    // condition number back to sensible levels and is standard practice
    // (Hartley 1997, "In defense of the 8-point algorithm" — same trick applies here).
    // The normalized coordinates are formed on the fly.
    let (c1x, c1y, s1) = hartley_of(x1, idx.clone());
    let (c2x, c2y, s2) = hartley_of(x2, idx.clone());

    // DLT system: 2N rows × 9 cols, minimize ‖A h‖ subject to ‖h‖ = 1.
    //
    // Instead of SVD on the 2N×9 A, accumulate M = AᵀA (9×9 symmetric) via
    // streaming rank-1 outer products and pick the eigenvector of M's smallest
    // eigenvalue. Equivalent because the right-singular vector of σ_min(A) is
    // the eigenvector of λ_min(AᵀA). Hartley normalization keeps κ(A) ≈ 10²,
    // so κ(AᵀA) ≈ 10⁴ — well within f64 headroom. O(81·N + 9³) vs O(N·81 + N²·9)
    // for the SVD; drops the LO-RANSAC refit from ~1ms to ≪0.1ms at N≈200.
    let mut m = [[0.0f64; 9]; 9];
    for i in idx {
        let (u, v) = ((x1[i].x - c1x) * s1, (x1[i].y - c1y) * s1);
        let (up, vp) = ((x2[i].x - c2x) * s2, (x2[i].y - c2y) * s2);
        let r0 = [u, v, 1.0, 0.0, 0.0, 0.0, -up * u, -up * v, -up];
        let r1 = [0.0, 0.0, 0.0, u, v, 1.0, -vp * u, -vp * v, -vp];
        for a in 0..9 {
            let r0a = r0[a];
            let r1a = r1[a];
            for b in a..9 {
                m[a][b] += r0a * r0[b] + r1a * r1[b];
            }
        }
    }
    for a in 0..9 {
        for b in 0..a {
            m[a][b] = m[b][a];
        }
    }

    // Rayleigh-quotient iteration, with the eigendecomposition as fallback.
    let h = match super::null_vector::smallest_eigenvector_9(&m, None) {
        Some(h) => h,
        None => {
            let mtm = SMatrix::<f64, 9, 9>::from_fn(|r, c| m[r][c]);
            let eig = mtm.symmetric_eigen();
            let mut min_idx = 0usize;
            let mut min_val = eig.eigenvalues[0];
            for i in 1..9 {
                if eig.eigenvalues[i] < min_val {
                    min_val = eig.eigenvalues[i];
                    min_idx = i;
                }
            }
            let hc = eig.eigenvectors.column(min_idx);
            [
                hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6], hc[7], hc[8],
            ]
        }
    };

    // H_normalized is in the normalized frame: x2n = Hn * x1n.
    // Undo normalization: H = T2⁻¹ · Hn · T1.
    let hn = Mat3F64::from_cols(
        Vec3F64::new(h[0], h[3], h[6]),
        Vec3F64::new(h[1], h[4], h[7]),
        Vec3F64::new(h[2], h[5], h[8]),
    );
    let h_pixel =
        hartley_transform((c2x, c2y, s2)).inverse() * hn * hartley_transform((c1x, c1y, s1));

    // Normalize so H[2][2] = 1 (matches the 4pt2d solver output convention).
    // cols[c * 3 + r] = H[r][c] (column-major glam storage).
    let cols = h_pixel.to_cols_array();
    let mut h_out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            h_out[r][c] = cols[c * 3 + r];
        }
    }
    linalg::normalize_mat33_inplace(&mut h_out);
    // A vanishing `H[2][2]` leaves non-finite entries, whose determinant
    // would compare false against the tolerance.
    if !h_out.iter().flatten().all(|v| v.is_finite()) || linalg::det_mat33(&h_out).abs() < 1e-8 {
        return Err(HomographyError::SingularMatrix);
    }

    Ok(Mat3F64::from_cols(
        Vec3F64::new(h_out[0][0], h_out[1][0], h_out[2][0]),
        Vec3F64::new(h_out[0][1], h_out[1][1], h_out[2][1]),
        Vec3F64::new(h_out[0][2], h_out[1][2], h_out[2][2]),
    ))
}

/// Compute the homography matrix from four 3d point correspondences.
///
/// Inspired by: <https://github.com/PoseLib/PoseLib/blob/56d158f744d3561b0b70174e6d8ca9a7fc9bd9c1/PoseLib/solvers/homography_4pt.cc#L73C4-L76C20>
///
/// The homography matrix is computed by solving the linear system of equations.
///
/// # Arguments
///
/// * `x1` - The source 3d points with shape (4, 3).
/// * `x2` - The destination 3d points with shape (4, 3).
/// * `homo` - The output homography matrix from src to dst with shape (3, 3).
/// * `check_cheirality` - Whether to check the cheirality condition.
pub fn homography_4pt3d(
    x1: &[[f64; 3]; 4],
    x2: &[[f64; 3]; 4],
    homo: &mut [[f64; 3]; 3],
    check_cheirality: bool,
) -> Result<(), HomographyError> {
    if check_cheirality {
        let mut p = [0.0; 3];
        linalg::cross_vec3(&x1[0], &x1[1], &mut p);

        let mut q = [0.0; 3];
        linalg::cross_vec3(&x2[0], &x2[1], &mut q);

        if (linalg::dot_product3(&p, &x1[2]) * linalg::dot_product3(&q, &x2[2])) < 0.0 {
            return Err(HomographyError::CheiralityCheckFailed);
        }

        if linalg::dot_product3(&p, &x1[3]) * linalg::dot_product3(&q, &x2[3]) < 0.0 {
            return Err(HomographyError::CheiralityCheckFailed);
        }

        linalg::cross_vec3(&x1[2], &x1[3], &mut p);
        linalg::cross_vec3(&x2[2], &x2[3], &mut q);

        if (linalg::dot_product3(&p, &x1[0]) * linalg::dot_product3(&q, &x2[0])) < 0.0 {
            return Err(HomographyError::CheiralityCheckFailed);
        }

        if (linalg::dot_product3(&p, &x1[1]) * linalg::dot_product3(&q, &x2[1])) < 0.0 {
            return Err(HomographyError::CheiralityCheckFailed);
        }
    }

    let mut m_mat = faer::Mat::<f64>::zeros(8, 9);
    for i in 0..4 {
        let (x1_0, x1_1, x1_2) = (x1[i][0], x1[i][1], x1[i][2]);
        let (x2_0, x2_1, x2_2) = (x2[i][0], x2[i][1], x2[i][2]);
        m_mat[(2 * i, 0)] = x2_2 * x1_0;
        m_mat[(2 * i, 1)] = x2_2 * x1_1;
        m_mat[(2 * i, 2)] = x2_2 * x1_2;
        m_mat[(2 * i, 6)] = -x2_0 * x1_0;
        m_mat[(2 * i, 7)] = -x2_0 * x1_1;
        m_mat[(2 * i, 8)] = -x2_0 * x1_2;
        m_mat[(2 * i + 1, 3)] = x2_2 * x1_0;
        m_mat[(2 * i + 1, 4)] = x2_2 * x1_1;
        m_mat[(2 * i + 1, 5)] = x2_2 * x1_2;
        m_mat[(2 * i + 1, 6)] = -x2_1 * x1_0;
        m_mat[(2 * i + 1, 7)] = -x2_1 * x1_1;
        m_mat[(2 * i + 1, 8)] = -x2_1 * x1_2;
    }

    // solve -> h_mat: 8x1
    let h_mat = m_mat
        .submatrix(0, 0, 8, 8)
        .partial_piv_lu()
        .solve(-m_mat.submatrix(0, 8, 8, 1));
    let h = h_mat.col(0);

    // copy to homography matrix
    // NOTE: it contains 8 elements as transposed
    homo[0] = [h[0], h[1], h[2]];
    homo[1] = [h[3], h[4], h[5]];
    homo[2] = [h[6], h[7], 1.0];

    let det = linalg::det_mat33(homo);
    if det.abs() < 1e-8 {
        return Err(HomographyError::SingularMatrix);
    }

    Ok(())
}

/// Decompose a homography into candidate (R, t) pairs using a full 8-solution method.
///
/// This mirrors the Faugeras et al. motion-from-homography decomposition and returns
/// up to 8 candidates (some can be invalid if singular values are near-degenerate).
pub fn decompose_homography(h: &Mat3F64, k1: &Mat3F64, k2: &Mat3F64) -> Vec<(Mat3F64, Vec3F64)> {
    let a = k2.inverse() * *h * *k1;
    let svd = svd3_f64(&a);
    let u = *svd.u();
    let v = *svd.v();
    let vt = v.transpose();
    let w = svd.s();

    let s = u.determinant() * vt.determinant();
    let d1 = w.x_axis.x;
    let d2 = w.y_axis.y;
    let d3 = w.z_axis.z;

    if d1 / d2 < 1.00001 || d2 / d3 < 1.00001 {
        return Vec::new();
    }

    let aux1 = ((d1 * d1 - d2 * d2) / (d1 * d1 - d3 * d3)).sqrt();
    let aux3 = ((d2 * d2 - d3 * d3) / (d1 * d1 - d3 * d3)).sqrt();
    let x1 = [aux1, aux1, -aux1, -aux1];
    let x3 = [aux3, -aux3, aux3, -aux3];

    let aux_stheta = ((d1 * d1 - d2 * d2) * (d2 * d2 - d3 * d3)).sqrt() / ((d1 + d3) * d2);
    let ctheta = (d2 * d2 + d1 * d3) / ((d1 + d3) * d2);
    let stheta = [aux_stheta, -aux_stheta, -aux_stheta, aux_stheta];

    let mut out = Vec::with_capacity(8);
    for i in 0..4 {
        let rp = Mat3F64::from_cols(
            Vec3F64::new(ctheta, 0.0, stheta[i]),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(-stheta[i], 0.0, ctheta),
        );
        let r = (u * rp * vt) * s;

        let mut tp = Vec3F64::new(x1[i], 0.0, -x3[i]);
        tp *= d1 - d3;
        let mut t = u * tp;
        let t_norm = t.length();
        if t_norm > 1e-12 {
            t /= t_norm;
            out.push((r, t));
        }
    }

    let aux_sphi = ((d1 * d1 - d2 * d2) * (d2 * d2 - d3 * d3)).sqrt() / ((d1 - d3) * d2);
    let cphi = (d1 * d3 - d2 * d2) / ((d1 - d3) * d2);
    let sphi = [aux_sphi, -aux_sphi, -aux_sphi, aux_sphi];

    for i in 0..4 {
        let rp = Mat3F64::from_cols(
            Vec3F64::new(cphi, 0.0, sphi[i]),
            Vec3F64::new(0.0, -1.0, 0.0),
            Vec3F64::new(sphi[i], 0.0, -cphi),
        );
        let r = (u * rp * vt) * s;

        let mut tp = Vec3F64::new(x1[i], 0.0, x3[i]);
        tp *= d1 + d3;
        let mut t = u * tp;
        let t_norm = t.length();
        if t_norm > 1e-12 {
            t /= t_norm;
            out.push((r, t));
        }
    }

    out
}

#[cfg(test)]
/// The 8×8 LU solver [`homography_4pt2d`] replaced; the reference in tests.
///
/// * `x1` - The source 2d points with shape (4, 2).
/// * `x2` - The destination 2d points with shape (4, 2).
/// * `homo` - The output homography matrix from src to dst with shape (3, 3).
fn homography_4pt2d_lu(
    x1: &[[f64; 2]; 4],
    x2: &[[f64; 2]; 4],
    homo: &mut [[f64; 3]; 3],
) -> Result<(), HomographyError> {
    // Fix h[2][2]=1 and solve the resulting 8×8 system via LU — a minimal 4-point
    // sample has a 1-D null space, so fixing one scale gives an exactly-determined
    // linear system. ~10× cheaper than the full 8×9 SVD for the same H.
    // This is the hot path inside `ransac_homography`.
    let mut mat_a = faer::Mat::<f64>::zeros(8, 8);
    let mut rhs = faer::Mat::<f64>::zeros(8, 1);
    for i in 0..4 {
        let (u, v) = (x1[i][0], x1[i][1]);
        let (up, vp) = (x2[i][0], x2[i][1]);
        mat_a[(2 * i, 0)] = u;
        mat_a[(2 * i, 1)] = v;
        mat_a[(2 * i, 2)] = 1.0;
        mat_a[(2 * i, 6)] = -up * u;
        mat_a[(2 * i, 7)] = -up * v;
        rhs[(2 * i, 0)] = up;
        mat_a[(2 * i + 1, 3)] = u;
        mat_a[(2 * i + 1, 4)] = v;
        mat_a[(2 * i + 1, 5)] = 1.0;
        mat_a[(2 * i + 1, 6)] = -vp * u;
        mat_a[(2 * i + 1, 7)] = -vp * v;
        rhs[(2 * i + 1, 0)] = vp;
    }

    let sol = mat_a.partial_piv_lu().solve(&rhs);
    let h = sol.col(0);

    homo[0] = [h[0], h[1], h[2]];
    homo[1] = [h[3], h[4], h[5]];
    homo[2] = [h[6], h[7], 1.0];

    if linalg::det_mat33(homo).abs() < 1e-8 {
        return Err(HomographyError::SingularMatrix);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homography_dlt_indices_fits_only_the_given_correspondences() {
        let h = Mat3F64::from_cols(
            Vec3F64::new(1.1, 0.05, 1e-4),
            Vec3F64::new(-0.02, 0.95, -2e-4),
            Vec3F64::new(12.0, -7.0, 1.0),
        );
        let x1: Vec<Vec2F64> = (0..30)
            .map(|i| {
                Vec2F64::new(
                    (i % 6) as f64 * 50.0,
                    (i / 6) as f64 * 40.0 + (i % 3) as f64,
                )
            })
            .collect();
        let mut x2: Vec<Vec2F64> = x1
            .iter()
            .map(|p| {
                let q = h * Vec3F64::new(p.x, p.y, 1.0);
                Vec2F64::new(q.x / q.z, q.y / q.z)
            })
            .collect();
        // An outlier outside `idx` is ignored.
        x2[0] = Vec2F64::new(1e4, -1e4);
        let idx: Vec<usize> = (1..30).collect();
        let fit = homography_dlt_indices(&x1, &x2, &idx).expect("fit");
        let (a, b): ([f64; 9], [f64; 9]) = (fit.into(), h.into());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-8, "{a:?} vs {b:?}");
        }
        // The whole-set fit is the same function.
        let all = homography_dlt(&x1[1..], &x2[1..]).expect("fit");
        assert_eq!(<[f64; 9]>::from(all), a);
        assert!(homography_dlt_indices(&x1, &x2, &idx[..3]).is_err());
        // Near-singular maps are rejected as by `homography_dlt`.
        let tiny: Vec<Vec2F64> = x1.iter().map(|p| *p * 1e-5).collect();
        assert!(homography_dlt_indices(&x1, &tiny, &idx).is_err());
    }

    /// A fit whose entries overflow is an error, not a matrix of NaNs.
    /// Source points at 1e-200 scale and destinations at 1e200 normalize to
    /// a well-conditioned system (the Hartley scale now applies to any
    /// spread above zero), but undoing the normalization (`T2⁻¹ · Hn · T1`)
    /// multiplies scales of 1e202 and 1e198. With the finiteness check
    /// removed, this fixture returns `Ok` with NaN entries.
    #[test]
    fn homography_dlt_rejects_a_fit_that_overflows() {
        let x1: Vec<Vec2F64> = (0..12)
            .map(|i| Vec2F64::new((i % 4) as f64 + 0.3 * (i / 4) as f64, (i / 4) as f64) * 1e-200)
            .collect();
        let x2: Vec<Vec2F64> = (0..12)
            .map(|i| Vec2F64::new((i % 4) as f64 * 1.1, (i / 4) as f64 * 0.9 + 0.2) * 1e200)
            .collect();
        assert!(matches!(
            homography_dlt(&x1, &x2),
            Err(HomographyError::SingularMatrix)
        ));
    }
    use approx::assert_relative_eq;

    /// The closed form agrees with the 8×8 LU solve it replaced on random
    /// pixel-scale samples (a generic H plus noise-free and perturbed points).
    #[test]
    fn test_homography_4pt2d_matches_lu_reference() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let mut compared = 0;
        for _ in 0..5000 {
            let x1: [[f64; 2]; 4] = std::array::from_fn(|_| {
                [rng.random_range(0.0..1000.0), rng.random_range(0.0..800.0)]
            });
            let x2: [[f64; 2]; 4] = std::array::from_fn(|_| {
                [rng.random_range(0.0..1000.0), rng.random_range(0.0..800.0)]
            });
            let (mut a, mut b) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
            let (ra, rb) = (
                homography_4pt2d(&x1, &x2, &mut a),
                homography_4pt2d_lu(&x1, &x2, &mut b),
            );
            if ra.is_err() || rb.is_err() || !b.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let num: f64 = (0..9)
                .map(|k| (a[k / 3][k % 3] - b[k / 3][k % 3]).powi(2))
                .sum();
            let den: f64 = (0..9).map(|k| b[k / 3][k % 3].powi(2)).sum();
            assert!((num / den).sqrt() < 1e-6, "closed form {a:?} vs LU {b:?}");
            compared += 1;
        }
        assert!(compared > 4900, "only {compared} samples compared");
    }

    /// A homography whose `h[2][2]` is zero cannot be normalized to one.
    #[test]
    fn test_homography_4pt2d_rejects_a_homography_with_zero_h22() {
        // H = [[0, 0, 1], [0, 1, 0], [1, 0, 0]] maps (x, y) to (1/x, y/x).
        let x1 = [[1.0, 2.0], [2.0, -1.0], [4.0, 3.0], [-3.0, 1.5]];
        let x2 = x1.map(|p| [1.0 / p[0], p[1] / p[0]]);
        let mut homo = [[0.0; 3]; 3];
        assert!(matches!(
            homography_4pt2d(&x1, &x2, &mut homo),
            Err(HomographyError::SingularMatrix)
        ));
    }

    #[test]
    fn test_homography_4pt2d_accepts_identity_squares_across_scales() -> Result<(), HomographyError>
    {
        // The small square bypasses the seven-point spread cutoff, and the
        // extreme scales need rescaling before squaring the centred distances.
        for side in [2.0f64.powi(-54), 2.0f64.powi(-600), 2.0f64.powi(600)] {
            let points = [[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]];
            let mut homo = [[0.0; 3]; 3];
            homography_4pt2d(&points, &points, &mut homo)?;
            for (r, row) in homo.iter().enumerate() {
                for (c, &value) in row.iter().enumerate() {
                    let expected = if r == c { 1.0 } else { 0.0 };
                    assert_relative_eq!(value, expected, epsilon = 1e-12);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_homography_4pt2d_accepts_large_destination_translation() -> Result<(), HomographyError>
    {
        let x1 = [[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 3.0]];
        let translation = 2.0f64.powi(40);
        let x2 = x1.map(|p| [p[0] + translation, p[1] - translation]);
        let mut homo = [[0.0; 3]; 3];
        homography_4pt2d(&x1, &x2, &mut homo)?;

        assert_relative_eq!(homo[0][0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(homo[1][1], 1.0, epsilon = 1e-12);
        assert_relative_eq!(homo[0][2], translation, epsilon = 1e-12);
        assert_relative_eq!(homo[1][2], -translation, epsilon = 1e-12);
        Ok(())
    }

    #[test]
    fn test_homography_4pt2d_rejects_three_collinear_points() {
        let x1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.0, 3.0]];
        let x2 = [[1.0, 0.0], [2.0, 1.0], [3.0, 5.0], [0.0, 4.0]];
        let mut homo = [[0.0; 3]; 3];
        assert!(homography_4pt2d(&x1, &x2, &mut homo).is_err());
    }

    /// Three collinear points among p1, p2, p3 (λ0 = 0 in the closed form)
    /// rather than p0, p1, p2 (a singular P).
    #[test]
    fn test_homography_4pt2d_rejects_collinear_points_including_the_fourth() {
        let x1 = [[0.0, 3.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let x2 = [[1.0, 0.0], [2.0, 1.0], [3.0, 5.0], [0.0, 4.0]];
        let mut homo = [[0.0; 3]; 3];
        assert!(matches!(
            homography_4pt2d(&x1, &x2, &mut homo),
            Err(HomographyError::SingularMatrix)
        ));
    }

    /// This ordering makes the closed form's barycentric coefficient round
    /// away from zero without an explicit all-triples degeneracy check.
    #[test]
    fn test_homography_4pt2d_rejects_collinear_triple_after_normalization() {
        let points = [[1.0, 3.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        let mut homo = [[0.0; 3]; 3];
        assert!(matches!(
            homography_4pt2d(&points, &points, &mut homo),
            Err(HomographyError::SingularMatrix)
        ));
    }

    /// Coincident points and non-finite coordinates are rejected; main's LU
    /// solve returned `Ok` with a NaN matrix for each.
    #[test]
    fn test_homography_4pt2d_rejects_coincident_and_non_finite_points() {
        let x2 = [[1.0, 0.0], [2.0, 1.0], [3.0, 5.0], [0.0, 4.0]];
        let square = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let mut cases = vec![[[2.0, 3.0]; 4]];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x1 = square;
            x1[2][1] = bad;
            cases.push(x1);
        }
        for x1 in cases {
            let mut homo = [[0.0; 3]; 3];
            assert!(
                matches!(
                    homography_4pt2d(&x1, &x2, &mut homo),
                    Err(HomographyError::SingularMatrix)
                ),
                "{x1:?}"
            );
            assert!(
                matches!(
                    homography_4pt2d(&x2, &x1, &mut homo),
                    Err(HomographyError::SingularMatrix)
                ),
                "{x1:?} as destination"
            );
        }
    }

    #[test]
    fn test_homography_4pt2d_identity() -> Result<(), HomographyError> {
        let x1 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let x2 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let expected = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut homo = [[0.0; 3]; 3];
        homography_4pt2d(&x1, &x2, &mut homo)?;

        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(homo[i][j], expected[i][j], epsilon = 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn test_homography_4pt2d_transform() -> Result<(), HomographyError> {
        let x1 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let (tx, ty) = (1.0, 1.0);
        let expected = [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]];
        let mut x2 = [[0.0; 2]; 4];
        for i in 0..4 {
            let x1_i = [x1[i][0], x1[i][1], 1.0];
            let mut x2_i = [0.0; 3];
            linalg::mat33_mul_vec3(&expected, &x1_i, &mut x2_i);
            x2[i] = [x2_i[0], x2_i[1]];
        }
        let mut homo = [[0.0; 3]; 3];
        homography_4pt2d(&x1, &x2, &mut homo)?;

        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(homo[i][j], expected[i][j], epsilon = 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn test_homography_dlt_recovers_known_h() -> Result<(), HomographyError> {
        // Random-looking H (rotation + translation + mild perspective).
        let h_true = [[1.1, -0.2, 30.0], [0.15, 0.95, -10.0], [1e-4, 2e-4, 1.0]];
        let x1_raw = [
            [10.0, 20.0],
            [200.0, 50.0],
            [50.0, 300.0],
            [400.0, 350.0],
            [150.0, 150.0],
            [350.0, 100.0],
            [80.0, 400.0],
            [450.0, 250.0],
        ];
        let mut x1 = Vec::with_capacity(8);
        let mut x2 = Vec::with_capacity(8);
        for p in &x1_raw {
            let u = [p[0], p[1], 1.0];
            let mut v = [0.0; 3];
            linalg::mat33_mul_vec3(&h_true, &u, &mut v);
            x1.push(Vec2F64::new(p[0], p[1]));
            x2.push(Vec2F64::new(v[0] / v[2], v[1] / v[2]));
        }
        let h_est = homography_dlt(&x1, &x2)?;
        // Reproject x1 through h_est, compare to x2 in pixel space.
        let cols = h_est.to_cols_array();
        let h = [
            [cols[0], cols[3], cols[6]],
            [cols[1], cols[4], cols[7]],
            [cols[2], cols[5], cols[8]],
        ];
        for (p1, p2) in x1.iter().zip(x2.iter()) {
            let u = [p1.x, p1.y, 1.0];
            let mut v = [0.0; 3];
            linalg::mat33_mul_vec3(&h, &u, &mut v);
            let (ex, ey) = (v[0] / v[2], v[1] / v[2]);
            assert_relative_eq!(ex, p2.x, epsilon = 1e-6);
            assert_relative_eq!(ey, p2.y, epsilon = 1e-6);
        }
        Ok(())
    }

    #[test]
    fn test_homography_4pt3d_identity() -> Result<(), HomographyError> {
        let x1 = [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let x2 = [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let mut homo = [[0.0; 3]; 3];
        let homo_expected = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        homography_4pt3d(&x1, &x2, &mut homo, true)?;
        assert_eq!(homo, homo_expected);
        Ok(())
    }

    #[test]
    fn test_homography_4pt3d_transform() -> Result<(), HomographyError> {
        let x1 = [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];

        let (tx, ty) = (1.0, 1.0);
        let homo_trans = [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]];

        let mut x2 = [[0.0; 3]; 4];
        for i in 0..4 {
            linalg::mat33_mul_vec3(&homo_trans, &x1[i], &mut x2[i]);
        }

        let mut homo = [[0.0; 3]; 3];
        homography_4pt3d(&x1, &x2, &mut homo, true)?;
        assert_eq!(homo, homo_trans);

        Ok(())
    }
}
