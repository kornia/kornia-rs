//! Rigid alignment utilities (Kabsch / Umeyama), with optional per-point
//! weights, gravity-preserving yaw-only (4-DoF) alignment, and a deterministic
//! outlier-robust fit (Huber IRLS + MAD rejection).

use crate::linalg::svd::svd3_f64;
use crate::{Mat3AF32, Mat3F32, Mat3F64, Vec3AF32, Vec3F32, Vec3F64, SO3F64};
use nalgebra::{Matrix3, SVD};
// `dev-dependencies` link `std` during `--tests`, exposing inherent `f32`/`f64` float methods.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use thiserror::Error;

/// Rotation (R), translation (t), and scale (s) output of Umeyama without scaling (s = 1).
pub type UmeyamaOutput = (Mat3AF32, Vec3AF32, f32);

/// Error type for Umeyama rigid alignment operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum UmeyamaError {
    /// Source and destination arrays must have the same length
    #[error("Source and destination arrays must have the same length")]
    MismatchedInputLengths,
    /// Source and destination arrays must not be empty
    #[error("Source and destination arrays must not be empty")]
    EmptyInput,
    /// Failed to compute U in SVD
    #[error("Failed to compute U in SVD")]
    SvdU,
    /// Failed to compute V^T in SVD
    #[error("Failed to compute V^T in SVD")]
    SvdVT,
    /// Source, destination and weight arrays must have the same length
    #[error("Source, destination and weight arrays must have the same length")]
    MismatchedWeightsLength,
    /// Weights must be finite, non-negative, and have a positive sum
    #[error("Weights must be finite, non-negative, and have a positive sum")]
    InvalidWeights,
    /// Robust-fit Huber threshold must be finite and positive.
    #[error("Robust Umeyama delta must be finite and positive, got {delta}")]
    InvalidDelta {
        /// The invalid Huber threshold.
        delta: f64,
    },
    /// Robust-fit iteration cap must be non-zero.
    #[error("Robust Umeyama max_iters must be greater than zero, got {max_iters}")]
    InvalidMaxIters {
        /// The invalid iteration cap.
        max_iters: usize,
    },
    /// Robust-fit convergence tolerance must be finite and positive.
    #[error("Robust Umeyama tol must be finite and positive, got {tol}")]
    InvalidTol {
        /// The invalid convergence tolerance.
        tol: f64,
    },
    /// Gravity axis must be finite and have a positive norm.
    #[error("Gravity axis must be finite and non-zero, got {axis:?}")]
    InvalidGravityAxis {
        /// The invalid gravity axis.
        axis: Vec3F64,
    },
}

/// Result type alias for Umeyama.
pub type UmeyamaResult = Result<UmeyamaOutput, UmeyamaError>;

/// Umeyama/Kabsch algorithm without scale.
/// Returns (R, t, s) where s == 1.0.
///
/// # Errors
///
/// Returns [`UmeyamaError::MismatchedInputLengths`] if `src` and `dst` differ in
/// length, and [`UmeyamaError::EmptyInput`] if both are empty.
pub fn umeyama(src: &[Vec3AF32], dst: &[Vec3AF32]) -> UmeyamaResult {
    if src.len() != dst.len() {
        return Err(UmeyamaError::MismatchedInputLengths);
    }
    if src.is_empty() {
        return Err(UmeyamaError::EmptyInput);
    }
    let n = src.len() as f32;

    // Centroids
    let mut mu_s = [0.0; 3];
    let mut mu_d = [0.0; 3];
    for i in 0..src.len() {
        mu_s[0] += src[i].x;
        mu_s[1] += src[i].y;
        mu_s[2] += src[i].z;

        mu_d[0] += dst[i].x;
        mu_d[1] += dst[i].y;
        mu_d[2] += dst[i].z;
    }
    for x in &mut mu_s {
        *x /= n;
    }
    for x in &mut mu_d {
        *x /= n;
    }

    // Covariance matrix H = (dst_c)^T * src_c / n
    let mut h = [[0.0f32; 3]; 3];
    for i in 0..src.len() {
        let sc = [src[i].x - mu_s[0], src[i].y - mu_s[1], src[i].z - mu_s[2]];
        let dc = [dst[i].x - mu_d[0], dst[i].y - mu_d[1], dst[i].z - mu_d[2]];
        for (r, &dc_r) in dc.iter().enumerate() {
            for (c, &sc_c) in sc.iter().enumerate() {
                h[r][c] += dc_r * sc_c;
            }
        }
    }
    for row in &mut h {
        for val in row {
            *val /= n;
        }
    }

    let h_na = Matrix3::<f32>::from_row_slice(&[
        h[0][0], h[0][1], h[0][2], h[1][0], h[1][1], h[1][2], h[2][0], h[2][1], h[2][2],
    ]);

    let svd = SVD::new(h_na, true, true);
    let Some(mut u) = svd.u else {
        return Err(UmeyamaError::SvdU);
    };
    let Some(v_t) = svd.v_t else {
        return Err(UmeyamaError::SvdVT);
    };

    // Reflection correction R = U·diag(1, 1, -1)·Vᵀ: the sign goes on the column
    // of U for the smallest singular value (column 2, `SVD::new` sorts them
    // descending). Negating a column of R instead is a rotation, not the optimum.
    if u.determinant() * v_t.determinant() < 0.0 {
        u.column_mut(2).scale_mut(-1.0);
    }
    let r_na = u * v_t;

    let r_arr = [
        [r_na[(0, 0)], r_na[(0, 1)], r_na[(0, 2)]],
        [r_na[(1, 0)], r_na[(1, 1)], r_na[(1, 2)]],
        [r_na[(2, 0)], r_na[(2, 1)], r_na[(2, 2)]],
    ];

    let mut t = [0.0; 3];
    for r in 0..3 {
        t[r] = mu_d[r] - (r_arr[r][0] * mu_s[0] + r_arr[r][1] * mu_s[1] + r_arr[r][2] * mu_s[2]);
    }

    // Convert row-major array to column-major for Mat3F32::from_cols_array
    let r_flat = [
        r_arr[0][0],
        r_arr[1][0],
        r_arr[2][0], // first column
        r_arr[0][1],
        r_arr[1][1],
        r_arr[2][1], // second column
        r_arr[0][2],
        r_arr[1][2],
        r_arr[2][2], // third column
    ];
    let r = Mat3F32::from_cols_array(&r_flat);
    let t = Vec3F32::from_array(t);

    let r_cols: [f32; 9] = r.into();
    Ok((
        Mat3AF32::from_cols_array(&r_cols),
        Vec3AF32::new(t.x, t.y, t.z),
        1.0,
    ))
}

/// Rotation `R`, translation `t`, and scale `s` returned by Umeyama alignment (f64).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UmeyamaOutputF64 {
    /// Rotation matrix (column-major, `det = 1`).
    pub r: Mat3F64,
    /// Translation vector.
    pub t: Vec3F64,
    /// Scale factor (`1.0` when scale estimation is disabled).
    pub s: f64,
}

/// Result type alias for Umeyama (f64).
pub type UmeyamaResultF64 = Result<UmeyamaOutputF64, UmeyamaError>;

/// Umeyama alignment with optional per-point weights and scale estimation (f64).
///
/// Solves for the rotation `R`, translation `t`, and optional scale `s` that
/// minimize the sum of weighted residuals `Σ wᵢ ‖dstᵢ − (s·R·srcᵢ + t)‖²`. With
/// `weights == None` every point is weighted equally, i.e. the unweighted
/// Umeyama/Kabsch solution.
///
/// Point coordinates are assumed finite; non-finite coordinates of points with
/// a non-zero weight are not validated. A debug build trips the SVD's internal
/// assertion; a release build propagates a non-finite result. A point with
/// weight `0` is ignored entirely.
///
/// # Arguments
///
/// * `src` - Source points. Must have the same length as `dst` (and `weights`,
///   when provided).
/// * `dst` - Destination points. Must have the same length as `src`.
/// * `weights` - Optional per-point weights, one entry per point. `None` is the
///   unweighted case. When `Some`, weights must be finite, non-negative, and have
///   a positive sum; they are normalized internally (only their relative values
///   matter), and a point with weight `0` is ignored.
/// * `with_scale` - If `true`, estimates the scale `s`; otherwise `s` is fixed
///   to `1.0` (rigid alignment only). If the source points have (near-)zero
///   variance, `s` falls back to `1.0`.
///
/// # Returns
///
/// `Ok(UmeyamaOutputF64 { r, t, s })` on success, where `r` is a proper rotation
/// matrix (`det(r) = 1`), `t` is the translation vector, and `s` is the
/// estimated scale (`1.0` when `with_scale` is `false`).
///
/// # Errors
///
/// Returns [`UmeyamaError::MismatchedInputLengths`] if `src` and `dst` differ in
/// length.
/// Returns [`UmeyamaError::EmptyInput`] if `src` and `dst` are both empty.
/// Returns [`UmeyamaError::InvalidWeights`] if `weights` is empty, contains a
/// non-finite or negative value, or is all zero. This is checked before the
/// weights-length check, so it takes precedence over
/// [`UmeyamaError::MismatchedWeightsLength`] (but not over
/// [`UmeyamaError::MismatchedInputLengths`] or [`UmeyamaError::EmptyInput`]).
/// Returns [`UmeyamaError::MismatchedWeightsLength`] if otherwise-valid
/// `weights` do not have exactly one entry per point.
///
/// # Example
///
/// ```rust
/// use kornia_algebra::linalg::rigid::umeyama_f64;
/// use kornia_algebra::Vec3F64;
///
/// let src = [
///     Vec3F64::new(0.0, 0.0, 0.0),
///     Vec3F64::new(1.0, 0.0, 0.0),
///     Vec3F64::new(0.0, 1.0, 0.0),
///     Vec3F64::new(0.0, 0.0, 1.0),
/// ];
/// // Pure translation by (1, 2, 3).
/// let dst: Vec<Vec3F64> = src.iter().map(|p| *p + Vec3F64::new(1.0, 2.0, 3.0)).collect();
///
/// // Unweighted.
/// let out = umeyama_f64(&src, &dst, None, false)?;
/// assert!((out.t.x - 1.0).abs() < 1e-12);
///
/// // Weighted (weights only rescale the residuals).
/// let weights = [1.0, 2.0, 3.0, 4.0];
/// let out = umeyama_f64(&src, &dst, Some(&weights), false)?;
/// assert!((out.t.x - 1.0).abs() < 1e-12);
///
/// // A zero weight ignores a point entirely (here a corrupted destination),
/// // and the scale can still be estimated from the remaining points.
/// let mut noisy = dst.clone();
/// noisy[3] = Vec3F64::new(1e6, -1e6, 1e6);
/// let weights = [1.0, 1.0, 1.0, 0.0];
/// let out = umeyama_f64(&src, &noisy, Some(&weights), true)?;
/// assert!((out.t.x - 1.0).abs() < 1e-9 && (out.s - 1.0).abs() < 1e-9);
/// # Ok::<(), kornia_algebra::linalg::rigid::UmeyamaError>(())
/// ```
pub fn umeyama_f64(
    src: &[Vec3F64],
    dst: &[Vec3F64],
    weights: Option<&[f64]>,
    with_scale: bool,
) -> UmeyamaResultF64 {
    if src.len() != dst.len() {
        return Err(UmeyamaError::MismatchedInputLengths);
    }
    if src.is_empty() {
        return Err(UmeyamaError::EmptyInput);
    }

    let Moments {
        mu_s,
        mu_d,
        h,
        var_src,
    } = moments(src, dst, weights)?;

    // SVD of H via the crate's `svd3_f64` (handles repeated singular values).
    let svd = svd3_f64(&h);
    let (u, sigma, v) = (svd.u(), svd.s(), svd.v());

    // Reflection correction: S = diag(1, 1, det(U)·det(V)) (det(V^T) == det(V))
    let s_sign = if u.determinant() * v.determinant() < 0.0 {
        -1.0
    } else {
        1.0
    };

    // R = U · S · V^T
    let r = *u * Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, s_sign)) * v.transpose();

    // Scale: s = tr(S · Σ) / σ²_src
    let scale = if with_scale && var_src > 1e-15 {
        (sigma.x_axis.x + sigma.y_axis.y + s_sign * sigma.z_axis.z) / var_src
    } else {
        1.0
    };

    // Translation: t = μ_d − s·R·μ_s
    let t = mu_d - scale * r * mu_s;

    Ok(UmeyamaOutputF64 { r, t, s: scale })
}

/// Relative threshold for yaw degeneracy: yaw falls back to `0.0` when the
/// in-plane source or destination variance is `<= DEGENERATE_YAW_TOL * var_src`
/// or `<= DEGENERATE_YAW_TOL * var_dst` (collinear with gravity or coincident),
/// or when the dimensionless in-plane correlation
/// `hypot(a, b) / (sqrt(var_src_perp) * sqrt(var_dst_perp))` is `<= DEGENERATE_YAW_TOL`.
const DEGENERATE_YAW_TOL: f64 = 1e-15;

/// Gravity-preserving yaw-only (4-DoF) rigid alignment with optional per-point
/// weights (f64).
///
/// Solves for the yaw rotation `R = exp(θ · [u]×)` about the unit gravity axis
/// `u = gravity_axis / ‖gravity_axis‖` (`R · u = u`) and 3D translation `t`
/// (with scale fixed to `s = 1.0`) minimizing `Σ wᵢ ‖dstᵢ − (R·srcᵢ + t)‖²`,
/// following ORB-SLAM3's 4-DoF inertial alignment convention (Campos et al.,
/// IEEE T-RO 2021) and the 2D in-plane reduction of Umeyama (IEEE TPAMI 1991).
///
/// After centering at the weighted centroids `(μ_s, μ_d)` and projecting into
/// the plane orthogonal to `u` (`p_⊥ = p − (p · u) u`, `q_⊥ = q − (q · u) u`),
/// the optimal yaw angle is `θ = atan2(b, a)` with
/// `a = Σ wᵢ (p_⊥ · q_⊥) / Σ wᵢ` and `b = Σ wᵢ (u · (p_⊥ × q_⊥)) / Σ wᵢ`.
/// When `var_src_perp <= 1e-15 * var_src`, `var_dst_perp <= 1e-15 * var_dst`,
/// or `hypot(a, b) <= 1e-15 * sqrt(var_src_perp) * sqrt(var_dst_perp)` (scale-
/// invariant degeneracy checks), yaw is unobservable and `R` falls back to
/// [`Mat3F64::IDENTITY`]. Point coordinates are assumed finite; a point with
/// weight `0` is ignored entirely.
///
/// # Arguments
///
/// * `src` - Source points (same length as `dst` and `weights`).
/// * `dst` - Destination points (same length as `src`).
/// * `gravity_axis` - Non-zero finite gravity vector (normalized internally).
/// * `weights` - Optional finite non-negative per-point weights with positive
///   sum (`None` for uniform weights; `0` ignores the point).
///
/// # Returns
///
/// `Ok(UmeyamaOutputF64 { r, t, s: 1.0 })` with `det(r) = 1` and `r * u = u`.
///
/// # Errors
///
/// Checked in order: [`UmeyamaError::MismatchedInputLengths`] (`src.len() != dst.len()`),
/// [`UmeyamaError::EmptyInput`] (`src.is_empty()`),
/// [`UmeyamaError::InvalidGravityAxis`] (zero or non-finite `gravity_axis`),
/// [`UmeyamaError::InvalidWeights`] (empty, non-finite, negative, or all-zero weights),
/// and [`UmeyamaError::MismatchedWeightsLength`] (`weights.len() != src.len()`).
///
/// # Example
///
/// ```rust
/// use kornia_algebra::linalg::rigid::umeyama_yaw_f64;
/// use kornia_algebra::{SO3F64, Vec3F64};
///
/// let gravity = Vec3F64::new(0.0, 0.0, 1.0);
/// let r_true = SO3F64::exp(gravity * 0.6).matrix();
/// let t_true = Vec3F64::new(1.5, -0.5, 2.0);
/// let src = [
///     Vec3F64::new(1.0, 0.0, 0.2),
///     Vec3F64::new(0.0, 2.0, -0.4),
///     Vec3F64::new(-1.0, -1.0, 0.8),
/// ];
/// let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
///
/// let out = umeyama_yaw_f64(&src, &dst, gravity, None)?;
/// assert!((out.r * gravity - gravity).length() < 1e-12);
/// assert!((out.t - t_true).length() < 1e-12 && out.s == 1.0);
/// # Ok::<(), kornia_algebra::linalg::rigid::UmeyamaError>(())
/// ```
pub fn umeyama_yaw_f64(
    src: &[Vec3F64],
    dst: &[Vec3F64],
    gravity_axis: Vec3F64,
    weights: Option<&[f64]>,
) -> UmeyamaResultF64 {
    if src.len() != dst.len() {
        return Err(UmeyamaError::MismatchedInputLengths);
    }
    if src.is_empty() {
        return Err(UmeyamaError::EmptyInput);
    }
    if !gravity_axis.x.is_finite() || !gravity_axis.y.is_finite() || !gravity_axis.z.is_finite() {
        return Err(UmeyamaError::InvalidGravityAxis { axis: gravity_axis });
    }
    let max_abs = gravity_axis
        .x
        .abs()
        .max(gravity_axis.y.abs())
        .max(gravity_axis.z.abs());
    if max_abs == 0.0 {
        return Err(UmeyamaError::InvalidGravityAxis { axis: gravity_axis });
    }
    let scaled = gravity_axis / max_abs;
    let u = scaled / scaled.length();

    let WeightedCentroids {
        mu_s,
        mu_d,
        max_w,
        sum_w,
    } = weighted_centroids(src, dst, weights)?;
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    let mut var_src = 0.0f64;
    let mut var_dst = 0.0f64;
    let mut var_src_perp = 0.0f64;
    let mut var_dst_perp = 0.0f64;
    let mut first_active: Option<(Vec3F64, Vec3F64)> = None;
    let mut all_src_coincident = true;
    let mut all_dst_coincident = true;
    for (i, (s, d)) in src.iter().zip(dst).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i] / max_w);
        if wi == 0.0 {
            continue;
        }
        match first_active {
            None => first_active = Some((*s, *d)),
            Some((s0, d0)) => {
                all_src_coincident &= *s == s0;
                all_dst_coincident &= *d == d0;
            }
        }
        let sc = *s - mu_s;
        let dc = *d - mu_d;
        let sc_perp = sc - u * sc.dot(u);
        let dc_perp = dc - u * dc.dot(u);
        a += sc_perp.dot(dc_perp) * wi;
        b += u.dot(sc_perp.cross(dc_perp)) * wi;
        var_src += sc.dot(sc) * wi;
        var_dst += dc.dot(dc) * wi;
        var_src_perp += sc_perp.dot(sc_perp) * wi;
        var_dst_perp += dc_perp.dot(dc_perp) * wi;
    }
    a /= sum_w;
    b /= sum_w;
    var_src /= sum_w;
    var_dst /= sum_w;
    var_src_perp /= sum_w;
    var_dst_perp /= sum_w;

    let has_in_plane_spread =
        var_src_perp > DEGENERATE_YAW_TOL * var_src && var_dst_perp > DEGENERATE_YAW_TOL * var_dst;
    let has_correlation =
        a.hypot(b) > DEGENERATE_YAW_TOL * var_src_perp.sqrt() * var_dst_perp.sqrt();
    let r = if !all_src_coincident && !all_dst_coincident && has_in_plane_spread && has_correlation
    {
        SO3F64::exp(u * b.atan2(a)).matrix()
    } else {
        Mat3F64::IDENTITY
    };
    Ok(UmeyamaOutputF64 {
        r,
        t: mu_d - r * mu_s,
        s: 1.0,
    })
}

/// σ̂ = MAD / Φ⁻¹(3/4): the MAD → pseudo-σ consistency factor for Gaussian
/// residuals (`Φ⁻¹(3/4) = 0.6744897501960817…`, so the factor is
/// `1.4826022185056018…`). Distribution-dependent for non-Gaussian data.
#[cfg(feature = "std")]
const MAD_TO_SIGMA: f64 = 1.0 / 0.674_489_750_196_081_7;

/// Hard-rejection threshold in units of the MAD pseudo-σ: residuals farther
/// than this from the median residual are dropped before the final refit.
#[cfg(feature = "std")]
const OUTLIER_SIGMA_MULT: f64 = 3.5;

/// One-sided MAD rejection: a residual is an inlier when it is at or below
/// `med + 3.5·σ̂`. Residuals are norms, so a residual below the median is a
/// better fit, never an outlier.
#[cfg(feature = "std")]
fn keep_residual(residual: f64, med: f64, sigma: f64) -> bool {
    residual <= med + OUTLIER_SIGMA_MULT * sigma
}

/// Median of a mutable slice, selected in place with [`f64::total_cmp`]
/// (positive NaN sorts above `+∞`, negative NaN below `-∞`). Reorders the
/// slice; empty input yields `0.0`.
#[cfg(feature = "std")]
fn median_in_place(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let m = values.len() / 2;
    if values.len() % 2 == 1 {
        values.select_nth_unstable_by(m, f64::total_cmp);
        values[m]
    } else {
        values.select_nth_unstable_by(m - 1, f64::total_cmp);
        let lower = values[m - 1];
        // The tail is non-empty (`m >= 1`); select its total_cmp-minimum, the
        // m-th order statistic, without disturbing `lower`.
        values[m..].select_nth_unstable_by(0, f64::total_cmp);
        let upper = values[m];
        0.5 * (lower + upper)
    }
}

/// Configuration for the robust weighted Umeyama fit.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct RobustUmeyamaConfig {
    /// Huber threshold as an absolute residual distance, in the units of the
    /// input coordinates: residuals below `delta` keep full weight, above it
    /// are down-weighted as `delta / residual`.
    pub delta: f64,
    /// Maximum number of IRLS iterations. The loop stops earlier on
    /// convergence, and on clean data it may exit before performing any
    /// reweighted solve.
    pub max_iters: usize,
    /// Convergence tolerance on the maximum relative change of scale,
    /// rotation and translation between iterations.
    pub tol: f64,
}

#[cfg(feature = "std")]
impl Default for RobustUmeyamaConfig {
    /// Huber threshold 1.0, 20 IRLS iterations, tolerance 1e-6.
    fn default() -> Self {
        Self {
            delta: 1.0,
            max_iters: 20,
            tol: 1e-6,
        }
    }
}

#[cfg(feature = "std")]
impl RobustUmeyamaConfig {
    /// Validates the config fields, one specific error variant per field.
    fn validate(&self) -> Result<(), UmeyamaError> {
        if !self.delta.is_finite() || self.delta <= 0.0 {
            return Err(UmeyamaError::InvalidDelta { delta: self.delta });
        }
        if self.max_iters == 0 {
            return Err(UmeyamaError::InvalidMaxIters {
                max_iters: self.max_iters,
            });
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(UmeyamaError::InvalidTol { tol: self.tol });
        }
        Ok(())
    }
}

/// Huber-weighted IRLS robust Umeyama fit with a MAD hard-rejection pass (f64).
///
/// Solves `(R, t, s)` minimizing `Σ ρ(‖dstᵢ − (s·R·srcᵢ + t)‖)` where `ρ` is
/// the Huber loss, by iteratively reweighted least squares over
/// [`umeyama_f64`] solves. After convergence, the residual scale is estimated
/// robustly as `σ̂ = MAD / Φ⁻¹(3/4) ≈ 1.4826 · MAD` of the residuals around
/// their median, and correspondences whose residual exceeds
/// `med + 3.5 · σ̂` are dropped before a final unweighted fit on the
/// survivors. Returns the fit as an [`UmeyamaOutputF64`] with `r`, `t` and
/// `s` fields.
///
/// Rejection is one-sided: residuals are norms, so only residuals above the
/// consensus are outliers — a residual below the median is a better fit, not a
/// worse one. At least half of the correspondences satisfy `rᵢ <= med`, so a
/// heavy outlier cluster cannot empty the inlier set. When the MAD is exactly
/// zero the consensus is the median itself (`rᵢ <= med`), so noise-free data
/// with outliers still recovers exactly.
/// The refit requires at least three survivors; with fewer, the converged
/// IRLS fit is returned unchanged.
/// The fit is deterministic (no randomness, no parallelism).
///
/// With `with_scale = false` the estimator assumes the true scale is `1.0`:
/// a genuine scale mismatch surfaces as inflated inlier residuals, which
/// loosens the MAD threshold and weakens rejection.
///
/// Point coordinates are assumed finite. Non-finite coordinates are not
/// validated: a debug build trips the SVD's internal assertion, and a release
/// build propagates a non-finite result.
///
/// # Arguments
///
/// * `src` - Source points. Must have the same length as `dst`.
/// * `dst` - Destination points. Must have the same length as `src`.
/// * `config` - Robust-fit configuration (Huber threshold, iteration cap,
///   convergence tolerance). Invalid field values are rejected before the
///   input is inspected.
/// * `with_scale` - If `true`, estimates the scale `s`; otherwise `s` is
///   fixed to `1.0` (rigid alignment only).
///
/// # Returns
///
/// `Ok(UmeyamaOutputF64 { r, t, s })` on success, where `r` is a proper rotation
/// matrix (`det(r) = 1`), `t` is the translation, and `s` is the estimated
/// scale (exactly `1.0` when `with_scale` is `false`).
///
/// # Errors
///
/// Returns [`UmeyamaError::InvalidDelta`], [`UmeyamaError::InvalidMaxIters`],
/// or [`UmeyamaError::InvalidTol`] if the corresponding config field is
/// invalid. Config validation runs before the input checks below, so it
/// takes precedence over them.
/// Returns [`UmeyamaError::MismatchedInputLengths`] if `src` and `dst`
/// differ in length, and [`UmeyamaError::EmptyInput`] if both are empty.
///
/// # Example
///
/// ```rust
/// use kornia_algebra::linalg::rigid::{umeyama_f64_robust, RobustUmeyamaConfig};
/// use kornia_algebra::Vec3F64;
///
/// let src = [
///     Vec3F64::new(0.0, 0.0, 0.0),
///     Vec3F64::new(1.0, 0.0, 0.0),
///     Vec3F64::new(0.0, 1.0, 0.0),
///     Vec3F64::new(1.0, 1.0, 0.0),
///     Vec3F64::new(0.5, 0.5, 1.0),
///     Vec3F64::new(1.0, 0.5, 0.5),
/// ];
/// // True transform (scale 2, translation (1, 2, 3)), one corrupted corner.
/// let mut dst: Vec<Vec3F64> = src
///     .iter()
///     .map(|p| *p * 2.0 + Vec3F64::new(1.0, 2.0, 3.0))
///     .collect();
/// dst[0] = Vec3F64::new(-50.0, 50.0, 50.0);
///
/// let out = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
/// // The corrupted corner keeps a large residual while the good corners map tightly.
/// let bad_res = ((out.r * src[0]) * out.s + out.t - dst[0]).length();
/// let good_res = ((out.r * src[1]) * out.s + out.t - dst[1]).length();
/// assert!(good_res < 0.5 && bad_res > 20.0 && (out.s - 2.0).abs() < 0.5);
/// # Ok::<(), kornia_algebra::linalg::rigid::UmeyamaError>(())
/// ```
#[cfg(feature = "std")]
pub fn umeyama_f64_robust(
    src: &[Vec3F64],
    dst: &[Vec3F64],
    config: &RobustUmeyamaConfig,
    with_scale: bool,
) -> UmeyamaResultF64 {
    config.validate()?;

    let n = src.len();
    let mut weights = vec![1.0_f64; n];

    // Initial unweighted fit; also enforces the length/empty checks.
    let mut fit = umeyama_f64(src, dst, Some(&weights), with_scale)?;

    // r_i = |(s·R·src_i + t) - dst_i| for the current fit.
    let write_residuals = |fit: &UmeyamaOutputF64, out: &mut [f64]| {
        for (i, (p, d)) in src.iter().zip(dst).enumerate() {
            let mapped = (fit.r * *p) * fit.s + fit.t;
            out[i] = (mapped - *d).length();
        }
    };

    // Convergence denominators use EPSILON floors.
    let eps = f64::EPSILON;

    let mut residuals = vec![0.0_f64; n];
    for iter in 0..config.max_iters {
        write_residuals(&fit, &mut residuals);
        // Huber weights: full weight below `delta`, `delta / r` above.
        let mut all_full = true;
        for (w, &r) in weights.iter_mut().zip(&residuals) {
            *w = if r > 0.0 {
                (config.delta / r).min(1.0)
            } else {
                1.0
            };
            all_full &= *w == 1.0;
        }
        // Only the first iteration's `fit` was produced by these all-ones
        // weights, so only there would the reweighted solve reproduce it
        // bit-for-bit. Later iterations must re-solve: their `fit` may come
        // from down-weighted weights, where all-ones is a different fit.
        if iter == 0 && all_full {
            break;
        }
        let new_fit = umeyama_f64(src, dst, Some(&weights), with_scale)?;

        // Convergence: maximum relative change of scale, rotation columns
        // and translation between the two fits. `scale_rel` is 0 in rigid
        // mode, so those fits converge on R/t alone. `t_rel` uses an
        // `EPSILON` floor on the translation norm.
        let scale_rel = ((new_fit.s - fit.s) / fit.s.max(eps)).abs();
        let rot_rel = (0..3)
            .map(|c| (new_fit.r.col(c) - fit.r.col(c)).length() / fit.r.col(c).length().max(eps))
            .fold(0.0_f64, f64::max);
        let t_rel = (new_fit.t - fit.t).length() / fit.t.length().max(eps);

        fit = new_fit;
        if scale_rel.max(rot_rel).max(t_rel) < config.tol {
            break;
        }
    }

    // Residuals under the converged fit.
    write_residuals(&fit, &mut residuals);

    // Robust residual scale: σ̂ = MAD / Φ⁻¹(3/4) ≈ 1.4826 · MAD, where MAD is
    // the median of |r_i − med|. Both medians select in place from the dead
    // IRLS weights buffer, so no allocation is needed; the raw residuals stay
    // untouched for the one-sided rejection below.
    weights.copy_from_slice(&residuals);
    let med = median_in_place(&mut weights);
    weights.copy_from_slice(&residuals);
    for w in &mut weights {
        *w = (*w - med).abs();
    }
    let mad = median_in_place(&mut weights);
    let sigma = MAD_TO_SIGMA * mad;

    // Rejection is one-sided: residuals are norms, so only residuals above the
    // consensus are outliers — a residual below the median is a better fit,
    // not a worse one. Keep r_i <= med + 3.5·σ̂; when MAD is exactly 0 the
    // consensus is the median itself (r_i <= med). At least half of the
    // residuals satisfy r_i <= med, so the survivors are never empty.
    //
    // The refit masks the (now dead) IRLS weights instead of building inlier
    // subsets: the weighted core skips zero-weight points, so this is
    // arithmetically identical and copy-free.
    if mad == 0.0 || sigma > f64::EPSILON {
        let mut survivors = 0usize;
        for (i, w) in weights.iter_mut().enumerate() {
            let keep = keep_residual(residuals[i], med, sigma);
            *w = if keep { 1.0 } else { 0.0 };
            survivors += usize::from(keep);
        }
        // Require three survivors so the refit is not an underdetermined one-
        // or two-point fit.
        if survivors >= 3 && survivors < n {
            fit = umeyama_f64(src, dst, Some(&weights), with_scale)?;
        }
    }

    Ok(fit)
}

/// Normalized weighted centroids and weight-scaling factors shared by the
/// 6/7-DoF and 4-DoF alignment solvers.
struct WeightedCentroids {
    mu_s: Vec3F64,
    mu_d: Vec3F64,
    max_w: f64,
    sum_w: f64,
}

/// Validates `weights` (when present) and computes the normalized weighted
/// centroids (`mu_s`, `mu_d`) along with weight-scaling factors (`max_w`, `sum_w`).
fn weighted_centroids(
    src: &[Vec3F64],
    dst: &[Vec3F64],
    weights: Option<&[f64]>,
) -> Result<WeightedCentroids, UmeyamaError> {
    // Unit weights when unweighted; otherwise validate and normalize by the
    // maximum. Invalid weights take precedence over the length check (see
    // `umeyama_f64`'s `# Errors`).
    let max_w = match weights {
        None => 1.0,
        Some(w) => {
            let mut max_w = 0.0f64;
            for &wi in w {
                if !wi.is_finite() || wi < 0.0 {
                    return Err(UmeyamaError::InvalidWeights);
                }
                max_w = max_w.max(wi);
            }
            if max_w <= 0.0 {
                return Err(UmeyamaError::InvalidWeights);
            }
            if w.len() != src.len() {
                return Err(UmeyamaError::MismatchedWeightsLength);
            }
            max_w
        }
    };

    // Normalize by max_w (cancels in every ratio): keeps Σw in [1, n] and
    // w_i * p_i bounded, so extreme finite weights cannot overflow. Divide
    // rather than multiply by 1/max_w so a subnormal max_w stays exact.
    let weight_at = |i: usize| weights.map_or(1.0, |w| w[i] / max_w);

    // glam's f64 types are scalar (`DVec3`/`DMat3` set `USES_SCALAR_MATH`), so
    // this accumulation is deliberately scalar — there is no f64 SIMD to use.
    //
    // Weighted centroids μ = Σ wᵢ pᵢ / Σ wᵢ.
    let mut mu_s = Vec3F64::ZERO;
    let mut mu_d = Vec3F64::ZERO;
    let mut sum_w = 0.0f64;
    for (i, (s, d)) in src.iter().zip(dst).enumerate() {
        let wi = weight_at(i);
        // A zero-weight point is ignored entirely: `inf * 0.0 = NaN` would
        // otherwise poison the centroid.
        if wi == 0.0 {
            continue;
        }
        sum_w += wi;
        mu_s += *s * wi;
        mu_d += *d * wi;
    }
    Ok(WeightedCentroids {
        mu_s: mu_s / sum_w,
        mu_d: mu_d / sum_w,
        max_w,
        sum_w,
    })
}

/// Accumulated first- and second-order statistics of the two point sets.
#[derive(Debug)]
struct Moments {
    /// Source centroid.
    mu_s: Vec3F64,
    /// Destination centroid.
    mu_d: Vec3F64,
    /// Cross-covariance columns, normalized by the total weight.
    h: Mat3F64,
    /// Source variance `Σ wᵢ·‖src_c‖²`, normalized by the total weight.
    var_src: f64,
}

/// Accumulates the centroids, cross-covariance, and source variance, weighted by
/// `weights` or uniformly when it is `None`.
fn moments(
    src: &[Vec3F64],
    dst: &[Vec3F64],
    weights: Option<&[f64]>,
) -> Result<Moments, UmeyamaError> {
    let WeightedCentroids {
        mu_s,
        mu_d,
        max_w,
        sum_w,
    } = weighted_centroids(src, dst, weights)?;

    // Weighted cross-covariance columns and source variance.
    let mut h_x = Vec3F64::ZERO;
    let mut h_y = Vec3F64::ZERO;
    let mut h_z = Vec3F64::ZERO;
    let mut var_src = 0.0f64;
    for (i, (s, d)) in src.iter().zip(dst).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i] / max_w);
        // Zero-weight points are ignored; a centered extreme coordinate would
        // otherwise give `0.0 * inf = NaN`.
        if wi == 0.0 {
            continue;
        }
        let sc = *s - mu_s;
        let dc = *d - mu_d;
        h_x += dc * sc.x * wi;
        h_y += dc * sc.y * wi;
        h_z += dc * sc.z * wi;
        var_src += sc.dot(sc) * wi;
    }
    h_x /= sum_w;
    h_y /= sum_w;
    h_z /= sum_w;
    var_src /= sum_w;

    Ok(Moments {
        mu_s,
        mu_d,
        h: Mat3F64::from_cols(h_x, h_y, h_z),
        var_src,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "rand")]
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    use std::{vec, vec::Vec};

    /// 90° rotation about Z, column-major (`[[0, -1, 0], [1, 0, 0], [0, 0, 1]]`).
    fn rot_z90() -> Mat3F64 {
        Mat3F64::from_cols_array(&[0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    }

    #[test]
    #[cfg(feature = "approx")]
    fn test_umeyama_synthetic_z90() -> Result<(), UmeyamaError> {
        use approx::assert_relative_eq;
        // Source points (square in XY plane, z=0)
        let src: [Vec3AF32; 4] = [
            Vec3AF32::new(0.0, 0.0, 0.0),
            Vec3AF32::new(1.0, 0.0, 0.0),
            Vec3AF32::new(1.0, 1.0, 0.0),
            Vec3AF32::new(0.0, 1.0, 0.0),
        ];
        // True transform: 90° about Z, plus translation
        // Rotation matrix (row-major): [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        // Converted to column-major for from_cols
        let r = Mat3AF32::from_cols_array(&[0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let t = Vec3AF32::new(0.5, -0.3, 2.0);
        // Create dst
        let mut dst = [Vec3AF32::new(0.0, 0.0, 0.0); 4];
        for i in 0..4 {
            dst[i] = r * src[i] + t
        }

        let (r_est, t_est, _s) = umeyama(&src, &dst)?;
        assert_relative_eq!(r_est, r, epsilon = 1e-6);
        assert_relative_eq!(t_est, t, epsilon = 1e-6);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_rigid() -> Result<(), UmeyamaError> {
        // 90° rotation about Z + translation, no scale
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(1.0, 1.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();

        let out = umeyama_f64(&src, &dst, None, false)?;
        assert!((out.s - 1.0).abs() < 1e-12);
        for i in 0..9 {
            let r_true_arr: [f64; 9] = r_true.into();
            let r_est_arr: [f64; 9] = out.r.into();
            assert!(
                (r_est_arr[i] - r_true_arr[i]).abs() < 1e-10,
                "R mismatch at {i}"
            );
        }
        assert!((out.t.x - t_true.x).abs() < 1e-10);
        assert!((out.t.y - t_true.y).abs() < 1e-10);
        assert!((out.t.z - t_true.z).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_with_scale() -> Result<(), UmeyamaError> {
        // Identity rotation, no translation, scale = 2.5
        let src = [
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
            Vec3F64::new(1.0, 1.0, 1.0),
        ];
        let scale_true = 2.5;
        let dst: Vec<Vec3F64> = src.iter().map(|p| *p * scale_true).collect();

        let out = umeyama_f64(&src, &dst, None, true)?;
        assert!(
            (out.s - scale_true).abs() < 1e-10,
            "scale: got {}, expected {scale_true}",
            out.s
        );
        assert!(out.t.length() < 1e-10, "translation should be near zero");
        Ok(())
    }

    /// Assert two Umeyama outputs agree component-wise within `eps`.
    fn assert_outputs_close(a: &UmeyamaOutputF64, b: &UmeyamaOutputF64, eps: f64) {
        let ar: [f64; 9] = a.r.into();
        let br: [f64; 9] = b.r.into();
        for i in 0..9 {
            assert!(
                (ar[i] - br[i]).abs() < eps,
                "R mismatch at {i}: {} vs {}",
                ar[i],
                br[i]
            );
        }
        assert!((a.t.x - b.t.x).abs() < eps, "t.x: {} vs {}", a.t.x, b.t.x);
        assert!((a.t.y - b.t.y).abs() < eps, "t.y: {} vs {}", a.t.y, b.t.y);
        assert!((a.t.z - b.t.z).abs() < eps, "t.z: {} vs {}", a.t.z, b.t.z);
        assert!((a.s - b.s).abs() < eps, "s: {} vs {}", a.s, b.s);
    }

    /// Assert a recovered `(R, t, s)` matches the true transform within `eps`.
    fn assert_matches_true(
        got: &UmeyamaOutputF64,
        r_true: &Mat3F64,
        t_true: &Vec3F64,
        s_true: f64,
        eps: f64,
    ) {
        assert_outputs_close(
            got,
            &UmeyamaOutputF64 {
                r: *r_true,
                t: *t_true,
                s: s_true,
            },
            eps,
        );
    }

    /// Assert two [`Moments`] agree component-wise within `eps`.
    fn assert_moments_close(a: &Moments, b: &Moments, eps: f64) {
        let (a_mu_s, b_mu_s) = (a.mu_s.to_array(), b.mu_s.to_array());
        let (a_mu_d, b_mu_d) = (a.mu_d.to_array(), b.mu_d.to_array());
        for k in 0..3 {
            assert!((a_mu_s[k] - b_mu_s[k]).abs() < eps, "mu_s[{k}]");
            assert!((a_mu_d[k] - b_mu_d[k]).abs() < eps, "mu_d[{k}]");
        }
        let a_cols = [a.h.x_axis(), a.h.y_axis(), a.h.z_axis()];
        let b_cols = [b.h.x_axis(), b.h.y_axis(), b.h.z_axis()];
        for c in 0..3 {
            let (a_col, b_col) = (a_cols[c].to_array(), b_cols[c].to_array());
            for r in 0..3 {
                assert!(
                    (a_col[r] - b_col[r]).abs() < eps,
                    "h[{r}][{c}]: {} vs {}",
                    a_col[r],
                    b_col[r]
                );
            }
        }
        assert!(
            (a.var_src - b.var_src).abs() < eps,
            "var_src: {} vs {}",
            a.var_src,
            b.var_src
        );
    }

    /// Assert `H` is symmetric and `trace(H) == var_src` (both equal
    /// `Σ wᵢ‖src_c‖² / Σ wᵢ`).
    fn assert_covariance_symmetric_with_trace(m: &Moments) {
        let cols: [[f64; 3]; 3] = [
            m.h.x_axis().to_array(),
            m.h.y_axis().to_array(),
            m.h.z_axis().to_array(),
        ];
        let trace = cols[0][0] + cols[1][1] + cols[2][2];
        for (r, row_r) in cols.iter().enumerate() {
            for (c, row_c) in cols.iter().enumerate() {
                assert!((row_c[r] - row_r[c]).abs() < 1e-12, "H not symmetric");
            }
        }
        assert!((trace - m.var_src).abs() < 1e-12, "trace(H) != var_src");
    }

    #[test]
    fn test_unweighted_moments_centroids() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        ];
        let m = moments(&src, &src, None)?;
        let (mu_s, mu_d) = (m.mu_s.to_array(), m.mu_d.to_array());

        for k in 0..3 {
            assert!((mu_s[k] - 0.25).abs() < 1e-12, "mu_s[{k}]");
            assert!((mu_d[k] - 0.25).abs() < 1e-12, "mu_d[{k}]");
        }
        Ok(())
    }

    #[test]
    fn test_unweighted_moments_covariance_is_symmetric_with_matching_trace(
    ) -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        ];
        let m = moments(&src, &src, None)?;

        // Σ‖sc‖² / 4 = 2.25 / 4.
        assert!((m.var_src - 0.5625).abs() < 1e-12, "var_src: {}", m.var_src);

        // H is symmetric and trace(H) == var_src.
        assert_covariance_symmetric_with_trace(&m);
        Ok(())
    }

    #[test]
    fn test_weighted_moments_weighted_centroids() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];
        let w = [1.0, 2.0, 3.0];
        let m = moments(&src, &src, Some(&w))?;
        let mu_s = m.mu_s.to_array();

        // μ = Σ w_i p_i / Σ w_i, with Σ w_i = 6.
        assert!((mu_s[0] - 2.0 / 6.0).abs() < 1e-12, "mu_s[0]");
        assert!((mu_s[1] - 3.0 / 6.0).abs() < 1e-12, "mu_s[1]");
        assert!(mu_s[2].abs() < 1e-12, "mu_s[2]");
        Ok(())
    }

    #[test]
    fn test_weighted_moments_covariance_is_symmetric_with_matching_trace(
    ) -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];
        let w = [1.0, 2.0, 3.0];
        let m = moments(&src, &src, Some(&w))?;

        assert_covariance_symmetric_with_trace(&m);
        Ok(())
    }

    #[test]
    fn test_weighted_moments_normalization_invariant() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
        ];
        let dst = [
            Vec3F64::new(0.5, 0.1, 1.0),
            Vec3F64::new(1.1, 0.9, -0.2),
            Vec3F64::new(-0.3, 2.4, 0.6),
        ];
        let w = [0.5, 3.0, 1.0];
        let scaled: Vec<f64> = w.iter().map(|x| x * 7.5).collect();

        let a = moments(&src, &dst, Some(&w))?;
        let b = moments(&src, &dst, Some(&scaled))?;
        assert_moments_close(&a, &b, 1e-12);
        Ok(())
    }

    #[test]
    fn test_weighted_moments_uniform_equals_unweighted() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
            Vec3F64::new(0.9, -1.2, 2.4),
        ];
        let dst = [
            Vec3F64::new(0.5, 0.1, 1.0),
            Vec3F64::new(1.1, 0.9, -0.2),
            Vec3F64::new(-0.3, 2.4, 0.6),
            Vec3F64::new(1.2, -1.0, 2.0),
        ];
        let unweighted = moments(&src, &dst, None)?;
        let weights = vec![1.0; src.len()];
        let weighted = moments(&src, &dst, Some(&weights))?;
        assert_moments_close(&unweighted, &weighted, 1e-12);
        Ok(())
    }

    #[test]
    fn test_weighted_moments_errors() {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];

        // empty weights
        let err = moments(&src, &src, Some(&[])).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // non-finite weights
        let err = moments(&src, &src, Some(&[1.0, f64::NAN, 1.0])).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // all-zero weights
        let err = moments(&src, &src, Some(&[0.0, 0.0, 0.0])).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // negative sum
        let err = moments(&src, &src, Some(&[1.0, -5.0, 1.0])).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // mixed-sign weights whose sum is positive
        let err = moments(&src, &src, Some(&[2.0, -1.0, 1.0])).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // a single negative weight
        let err = moments(&src, &src, Some(&[-1.0, 1.0, 1.0])).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // wrong length (otherwise valid weights)
        let err = moments(&src, &src, Some(&[1.0])).unwrap_err();
        assert!(
            matches!(err, UmeyamaError::MismatchedWeightsLength),
            "got {err:?}"
        );
    }

    #[test]
    fn test_weighted_moments_extreme_weights_are_scale_invariant() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
        ];
        let dst = [
            Vec3F64::new(0.5, 0.1, 1.0),
            Vec3F64::new(1.1, 0.9, -0.2),
            Vec3F64::new(-0.3, 2.4, 0.6),
        ];
        // These raw weights sum to +inf, but only their ratios matter.
        let huge = [f64::MAX, f64::MAX, f64::MAX / 2.0];
        let unit = [1.0, 1.0, 0.5];

        let a = moments(&src, &dst, Some(&huge))?;
        let b = moments(&src, &dst, Some(&unit))?;
        assert_moments_close(&a, &b, 1e-12);
        Ok(())
    }

    #[test]
    fn test_weighted_moments_zero_weight_extreme_point_ignored() -> Result<(), UmeyamaError> {
        // Two points at +f64::MAX/2 put the centroid at +f64::MAX/2 (their sum is
        // still finite). A third, zero-weight point at -f64::MAX then overflows to
        // -inf when centered, so it must be skipped before its `0.0 * inf = NaN`
        // can poison the sums.
        let big = f64::MAX / 2.0;
        let src = [
            Vec3F64::new(big, 0.0, 0.0),
            Vec3F64::new(big, 1.0, 0.0),
            Vec3F64::new(-f64::MAX, 0.0, 0.0),
        ];
        let dst = src;
        let weights = [1.0, 1.0, 0.0];

        let base = moments(&src[..2], &dst[..2], Some(&[1.0, 1.0]))?;
        let with_extreme = moments(&src, &dst, Some(&weights))?;
        assert_moments_close(&base, &with_extreme, 1e-12);
        Ok(())
    }

    #[test]
    fn test_weighted_moments_zero_weight_non_finite_point_ignored() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(f64::INFINITY, f64::NAN, f64::NEG_INFINITY),
        ];
        let dst = src;
        let base = moments(&src[..2], &dst[..2], Some(&[1.0, 1.0]))?;
        let with_non_finite = moments(&src, &dst, Some(&[1.0, 1.0, 0.0]))?;
        assert_moments_close(&base, &with_non_finite, 1e-12);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_recovers_exact_transform() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
            Vec3F64::new(1.0, 1.0, 1.0),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 2.0;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        let weights = [0.5, 3.0, 1.0, 2.0, 4.0];

        let got = umeyama_f64(&src, &dst, Some(&weights), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 1e-9);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_uniform_equals_unweighted() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
            Vec3F64::new(0.9, -1.2, 2.4),
            Vec3F64::new(1.7, 1.5, -1.9),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();

        let unweighted = umeyama_f64(&src, &dst, None, true)?;
        let weights = vec![1.0; src.len()];
        let weighted = umeyama_f64(&src, &dst, Some(&weights), true)?;

        assert_outputs_close(&unweighted, &weighted, 1e-12);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_normalization_invariant() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
            Vec3F64::new(0.9, -1.2, 2.4),
            Vec3F64::new(1.7, 1.5, -1.9),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();

        let weights = [0.5, 3.0, 1.0, 2.0, 4.0];
        let scaled_weights: Vec<f64> = weights.iter().map(|w| w * 7.5).collect();

        let a = umeyama_f64(&src, &dst, Some(&weights), true)?;
        let b = umeyama_f64(&src, &dst, Some(&scaled_weights), true)?;
        assert_outputs_close(&a, &b, 1e-12);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_small_cloud_recovers_rotation() -> Result<(), UmeyamaError> {
        // A 10 cm object: the cross-covariance is ~1e-3, where the SVD used to
        // stop its Jacobi sweeps early and return a rotation 25 degrees off.
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(0.1, 0.0, 0.0),
            Vec3F64::new(0.0, 0.07, 0.0),
            Vec3F64::new(0.0, 0.0, 0.04),
            Vec3F64::new(0.1, 0.07, 0.0),
            Vec3F64::new(0.03, 0.02, 0.04),
        ];
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let r_true = Mat3F64::from_cols(
            Vec3F64::new(c, s, 0.0),
            Vec3F64::new(-s, c, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        );
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();

        let got = umeyama_f64(&src, &dst, None, false)?;
        assert_matches_true(&got, &r_true, &t_true, 1.0, 1e-9);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_zero_weight_point_ignored() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
            Vec3F64::new(0.5, 0.5, 0.5),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let mut dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
        // Corrupt the last destination wildly; its weight is zero so it must be
        // ignored entirely.
        dst[4] = Vec3F64::new(1e6, -1e6, 1e6);
        let weights = [1.0, 2.0, 0.5, 1.5, 0.0];

        let got = umeyama_f64(&src, &dst, Some(&weights), false)?;
        assert_matches_true(&got, &r_true, &t_true, 1.0, 1e-9);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_coplanar_input() -> Result<(), UmeyamaError> {
        // Eight tag-like corners, all on the z = 0 plane (rank-deficient H).
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(1.0, 1.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.5, 0.0, 0.0),
            Vec3F64::new(1.0, 0.5, 0.0),
            Vec3F64::new(0.5, 1.0, 0.0),
            Vec3F64::new(0.0, 0.5, 0.0),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.3;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        let weights = [1.0, 2.0, 1.5, 0.7, 1.1, 3.0, 0.9, 1.3];

        let got = umeyama_f64(&src, &dst, Some(&weights), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 1e-9);
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_collinear_input() -> Result<(), UmeyamaError> {
        // Points along the x-axis: the covariance has rank 1.
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(2.0, 0.0, 0.0),
            Vec3F64::new(3.0, 0.0, 0.0),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 2.0;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        let weights = [1.0, 2.0, 0.5, 1.5];

        let UmeyamaOutputF64 { r, t, s } = umeyama_f64(&src, &dst, Some(&weights), true)?;

        // Rank-deficient: (R, t, s) is not unique, but the recovered transform
        // must still reproduce every destination point exactly.
        assert!((s - s_true).abs() < 1e-9, "scale: got {s}");
        for (i, p) in src.iter().enumerate() {
            let mapped = (r * *p) * s + t;
            assert!(
                (mapped.x - dst[i].x).abs() < 1e-9
                    && (mapped.y - dst[i].y).abs() < 1e-9
                    && (mapped.z - dst[i].z).abs() < 1e-9,
                "point {i} not reproduced"
            );
        }
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_identical_points() -> Result<(), UmeyamaError> {
        // All source points coincide: zero variance, rank-0 covariance.
        let p = Vec3F64::new(1.0, 2.0, 3.0);
        let src = [p, p, p];
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let dst: Vec<Vec3F64> = src.iter().map(|q| *q + t_true).collect();
        let weights = [1.0, 2.0, 3.0];

        let UmeyamaOutputF64 { r, t, s } = umeyama_f64(&src, &dst, Some(&weights), true)?;

        assert!(
            (s - 1.0).abs() < 1e-12,
            "scale must fall back to 1.0, got {s}"
        );
        // Zero variance leaves the rotation underdetermined; the translation
        // must still map the common point onto its destination.
        let mapped = (r * p) * s + t;
        assert!((mapped.x - dst[0].x).abs() < 1e-9, "x");
        assert!((mapped.y - dst[0].y).abs() < 1e-9, "y");
        assert!((mapped.z - dst[0].z).abs() < 1e-9, "z");
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_repeated_singular_values() -> Result<(), UmeyamaError> {
        // Regular hexagon, pre-rotated so the cross-covariance is dense with two
        // equal non-zero singular values — the degenerate case `svd3_f64`'s Jacobi
        // solver must actually diagonalize (axis-aligned would already be diagonal).
        use crate::SO3F64;
        let pre = SO3F64::exp(Vec3F64::new(0.37, -0.52, 0.61)).matrix();
        let src: Vec<Vec3F64> = (0..6)
            .map(|k| {
                let a = k as f64 * std::f64::consts::FRAC_PI_3;
                pre * Vec3F64::new(a.cos(), a.sin(), 0.0)
            })
            .collect();

        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();

        let UmeyamaOutputF64 { r, t, s } = umeyama_f64(&src, &dst, None, true)?;

        // In-plane singular vectors are ambiguous; assert the transform reproduces
        // the data rather than matching the planted rotation.
        assert!(
            (s - s_true).abs() < 1e-12,
            "scale: got {s}, expected {s_true}"
        );
        assert!(
            (r.determinant() - 1.0).abs() < 1e-12,
            "R must be a proper rotation"
        );
        for (i, p) in src.iter().enumerate() {
            let mapped = (r * *p) * s + t;
            assert!(
                (mapped - dst[i]).length() < 1e-12,
                "point {i} not reproduced: {mapped:?} vs {:?}",
                dst[i]
            );
        }
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_errors() {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];
        let dst: Vec<Vec3F64> = src.to_vec();

        // src/dst length mismatch takes precedence over weight validation.
        let err = umeyama_f64(&src, &dst[..2], Some(&[1.0, 1.0]), true).unwrap_err();
        assert!(
            matches!(err, UmeyamaError::MismatchedInputLengths),
            "got {err:?}"
        );

        // weights length mismatch
        let err = umeyama_f64(&src, &dst, Some(&[1.0]), true).unwrap_err();
        assert!(
            matches!(err, UmeyamaError::MismatchedWeightsLength),
            "got {err:?}"
        );

        // empty weights
        let err = umeyama_f64(&src, &dst, Some(&[]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // non-finite weights
        let err = umeyama_f64(&src, &dst, Some(&[1.0, f64::NAN, 1.0]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");
        let err = umeyama_f64(&src, &dst, Some(&[1.0, f64::INFINITY, 1.0]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // non-positive weight sums
        let err = umeyama_f64(&src, &dst, Some(&[0.0, 0.0, 0.0]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");
        let err = umeyama_f64(&src, &dst, Some(&[1.0, -5.0, 1.0]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");

        // a negative weight even when the sum stays positive
        let err = umeyama_f64(&src, &dst, Some(&[2.0, -1.0, 1.0]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::InvalidWeights), "got {err:?}");
    }

    #[test]
    fn test_umeyama_f64_empty_input_is_rejected() {
        let err = umeyama_f64(&[], &[], None, true).unwrap_err();
        assert!(matches!(err, UmeyamaError::EmptyInput), "got {err:?}");

        // Empty input is rejected before weight validation.
        let err = umeyama_f64(&[], &[], Some(&[]), true).unwrap_err();
        assert!(matches!(err, UmeyamaError::EmptyInput), "got {err:?}");
    }

    #[test]
    fn test_umeyama_f64_no_scale_returns_unit() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
            Vec3F64::new(0.9, -1.2, 2.4),
        ];
        // dst is scaled by 3.0, but with_scale = false must ignore that.
        let dst: Vec<Vec3F64> = src.iter().map(|p| *p * 3.0).collect();
        let weights = [1.0, 2.0, 0.5, 1.5];

        let UmeyamaOutputF64 { r: _, t: _, s } = umeyama_f64(&src, &dst, Some(&weights), false)?;
        assert!((s - 1.0).abs() < 1e-15, "scale should be 1.0, got {s}");
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_weighted_is_stationary() -> Result<(), UmeyamaError> {
        // Noisy (non-exact) data with non-uniform weights. The exact-recovery
        // tests can pass even if the objective is subtly wrong, so check the
        // first-order optimality conditions instead:
        //   ∂/∂t: Σ wᵢ·rᵢ = 0,   ∂/∂s: Σ wᵢ·rᵢ·(R·srcᵢ) = 0,
        //   ∂/∂R: Σ wᵢ·(R·srcᵢ) × rᵢ = 0,   rᵢ = dstᵢ − (s·R·srcᵢ + t).
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
            Vec3F64::new(0.9, -1.2, 2.4),
            Vec3F64::new(1.7, 1.5, -1.9),
            Vec3F64::new(-1.4, 0.6, 0.8),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        let noise = [
            Vec3F64::new(0.01, -0.02, 0.03),
            Vec3F64::new(-0.04, 0.02, -0.01),
            Vec3F64::new(0.02, 0.03, -0.02),
            Vec3F64::new(-0.03, -0.01, 0.04),
            Vec3F64::new(0.01, 0.02, 0.01),
            Vec3F64::new(-0.02, 0.04, -0.03),
        ];
        let dst: Vec<Vec3F64> = src
            .iter()
            .zip(noise)
            .map(|(p, n)| (r_true * *p) * s_true + t_true + n)
            .collect();
        let weights = [0.5, 3.0, 1.0, 2.0, 4.0, 1.5];

        let UmeyamaOutputF64 { r, t, s } = umeyama_f64(&src, &dst, Some(&weights), true)?;

        let mut mean_res = Vec3F64::ZERO;
        let mut rot = Vec3F64::ZERO;
        let mut scale_cond = 0.0f64;
        let mut bound = 0.0f64;
        for (i, (p, d)) in src.iter().zip(&dst).enumerate() {
            let wi = weights[i];
            let rs = r * *p;
            let res = *d - (rs * s + t);
            mean_res += res * wi;
            rot += rs.cross(res) * wi;
            scale_cond += res.dot(rs) * wi;
            bound += wi * res.length() * rs.length();
        }
        let tol = 1e-9 * (bound + 1.0);
        assert!(mean_res.length() <= tol, "Σw·r = 0 violated: {mean_res:?}");
        assert!(
            rot.length() <= tol,
            "rotation stationarity violated: {rot:?}"
        );
        assert!(
            scale_cond.abs() <= tol,
            "scale stationarity violated: {scale_cond}"
        );
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_small_scale_cloud_falls_back_to_unit_scale() -> Result<(), UmeyamaError> {
        // Coordinates ~1e-8 put `var_src` below the 1e-15 guard, so the scale
        // falls back to 1.0 even though the destination is scaled by 2.
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1e-8, 0.0, 0.0),
            Vec3F64::new(0.0, 1e-8, 0.0),
            Vec3F64::new(1e-8, 1e-8, 0.0),
        ];
        let dst: Vec<Vec3F64> = src.iter().map(|p| *p * 2.0).collect();

        let UmeyamaOutputF64 { r: _, t: _, s } = umeyama_f64(&src, &dst, None, true)?;
        assert!((s - 1.0).abs() < 1e-12, "documented fallback, got {s}");
        Ok(())
    }

    #[test]
    fn test_umeyama_f64_single_nonzero_weight_is_reproduced() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
        ];
        let dst = [
            Vec3F64::new(0.5, 0.1, 1.0),
            Vec3F64::new(1.1, 0.9, -0.2),
            Vec3F64::new(-0.3, 2.4, 0.6),
        ];

        // Only the third correspondence counts: `var_src` is zero, so the scale
        // falls back to 1.0 and the single point must be reproduced.
        let weights = [0.0, 0.0, 1.0];
        let UmeyamaOutputF64 { r, t, s } = umeyama_f64(&src, &dst, Some(&weights), true)?;

        assert!((s - 1.0).abs() < 1e-12, "s: {s}");
        let mapped = (r * src[2]) * s + t;
        assert!(
            (mapped - dst[2]).length() < 1e-9,
            "single weighted point not reproduced: {mapped:?} vs {:?}",
            dst[2]
        );
        Ok(())
    }

    /// `n` seeded-random points in `[-half, half]^3` (deterministic per seed).
    #[cfg(feature = "rand")]
    fn random_points(seed: u64, n: usize, half: f64) -> Vec<Vec3F64> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                Vec3F64::new(
                    (rng.random::<f64>() * 2.0 - 1.0) * half,
                    (rng.random::<f64>() * 2.0 - 1.0) * half,
                    (rng.random::<f64>() * 2.0 - 1.0) * half,
                )
            })
            .collect()
    }

    /// Adds seeded uniform noise in `[-amp, amp]^3` to each point.
    #[cfg(feature = "rand")]
    fn add_noise(seed: u64, points: &mut [Vec3F64], amp: f64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for p in points {
            *p += Vec3F64::new(
                (rng.random::<f64>() * 2.0 - 1.0) * amp,
                (rng.random::<f64>() * 2.0 - 1.0) * amp,
                (rng.random::<f64>() * 2.0 - 1.0) * amp,
            );
        }
    }

    #[cfg(feature = "std")]
    fn median_of(values: &[f64]) -> f64 {
        median_in_place(&mut values.to_vec())
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_median() {
        assert_eq!(median_of(&[]), 0.0);
        assert_eq!(median_of(&[3.0]), 3.0);
        assert_eq!(median_of(&[1.0, 3.0, 2.0]), 2.0);
        assert_eq!(median_of(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        // Selection is permutation-invariant.
        assert_eq!(median_of(&[1.0, 2.0, 3.0]), median_of(&[3.0, 1.0, 2.0]));
        // `total_cmp` places positive NaN above +∞ and negative NaN below -∞.
        assert_eq!(median_of(&[f64::NAN, 1.0, 2.0]), 2.0);
        assert!(median_of(&[f64::NAN, f64::NAN, 1.0]).is_nan());
        assert_eq!(median_of(&[-f64::NAN, 1.0, 2.0]), 1.0);
        assert_eq!(median_of(&[f64::INFINITY, 1.0, 2.0]), 2.0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_umeyama_f64_robust_invalid_config() {
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];
        let dst: Vec<Vec3F64> = src.to_vec();
        let default = RobustUmeyamaConfig::default();

        let err = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                delta: 0.0,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidDelta { delta: 0.0 }),
            "got {err:?}"
        );

        let err = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                delta: -1.0,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidDelta { .. }),
            "got {err:?}"
        );

        let err = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                delta: f64::NAN,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidDelta { delta } if delta.is_nan()),
            "got {err:?}"
        );

        let err = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                max_iters: 0,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidMaxIters { max_iters: 0 }),
            "got {err:?}"
        );

        let err = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                tol: 0.0,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidTol { tol: 0.0 }),
            "got {err:?}"
        );

        let err = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                tol: f64::INFINITY,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidTol { .. }),
            "got {err:?}"
        );

        // Config validation takes precedence over the input-shape checks.
        let err = umeyama_f64_robust(
            &src,
            &dst[..2],
            &RobustUmeyamaConfig {
                delta: 0.0,
                ..default
            },
            true,
        )
        .unwrap_err();
        assert!(
            matches!(err, UmeyamaError::InvalidDelta { .. }),
            "got {err:?}"
        );

        // With a valid config, the core's errors surface unchanged.
        let err = umeyama_f64_robust(&src, &dst[..2], &default, true).unwrap_err();
        assert!(
            matches!(err, UmeyamaError::MismatchedInputLengths),
            "got {err:?}"
        );
        let err = umeyama_f64_robust(&[], &[], &default, true).unwrap_err();
        assert!(matches!(err, UmeyamaError::EmptyInput), "got {err:?}");
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_exact_recovery_equals_unweighted() -> Result<(), UmeyamaError> {
        let src = random_points(0x9e37_79b9_7f4a_7c15, 12, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();

        let got = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 1e-9);

        // The IRLS loop converges in one iteration (residuals sit at the SVD
        // error floor, so every Huber weight stays exactly 1). The MAD pass
        // may still refit on those SVD-noise-level residuals, so the robust
        // fit agrees with the plain unweighted fit only to the module's
        // ~1e-9 recovery precision, not bit-for-bit.
        let plain = umeyama_f64(&src, &dst, None, true)?;
        assert_outputs_close(&got, &plain, 1e-9);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_clean_data_is_stable_across_iteration_budgets(
    ) -> Result<(), UmeyamaError> {
        let src = random_points(0x5eed_5eed_5eed_5eed, 10, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();

        // The fit on clean data must not depend on the iteration budget.
        // (The early exit is not observable through the public API; the IRLS
        // loop itself is guarded by the heavy-outlier test below.)
        let full = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        let cfg_one = RobustUmeyamaConfig {
            max_iters: 1,
            ..RobustUmeyamaConfig::default()
        };
        let one = umeyama_f64_robust(&src, &dst, &cfg_one, true)?;
        assert_outputs_close(&full, &one, 1e-12);
        Ok(())
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_umeyama_f64_robust_coplanar_corners() -> Result<(), UmeyamaError> {
        // Eight tag-like corners on the z = 0 plane (rank-deficient
        // covariance; the crate's `svd3_f64` must carry the fit, no
        // conditioning hacks).
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(1.0, 1.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.5, 0.0, 0.0),
            Vec3F64::new(1.0, 0.5, 0.0),
            Vec3F64::new(0.5, 1.0, 0.0),
            Vec3F64::new(0.0, 0.5, 0.0),
        ];
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.3;
        let dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();

        let got = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 1e-9);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_rejects_gross_outliers() -> Result<(), UmeyamaError> {
        let mut src = random_points(0x1001, 20, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;

        // Realistic inlier noise so the MAD pass has a meaningful positive
        // scale to work with (on noiseless synthetic inliers the scale sits
        // at the SVD error floor, where rejection adds little).
        add_noise(0x1002, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        add_noise(0x1003, &mut dst, 5e-4);

        // 10% gross outliers: displace 2 of 20 by 40-60 units.
        dst[3] += Vec3F64::new(50.0, 0.0, 0.0);
        dst[17] += Vec3F64::new(0.0, -40.0, 30.0);

        let got = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 5e-3);

        // Good points keep tiny residuals; the corrupted ones keep large ones
        // (proof of down-weighting and rejection).
        let mut max_good = 0.0_f64;
        for (i, (p, d)) in src.iter().zip(&dst).enumerate() {
            let r = ((got.r * *p) * got.s + got.t - *d).length();
            if i == 3 || i == 17 {
                assert!(r > 20.0, "outlier {i} residual too small: {r}");
            } else {
                max_good = max_good.max(r);
            }
        }
        assert!(max_good < 5e-3, "good-point residual too large: {max_good}");
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_is_order_invariant() -> Result<(), UmeyamaError> {
        let mut src = random_points(0x2001, 24, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        // Noisy inliers and outliers so the MAD refit path is order-checked too.
        add_noise(0x2002, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        add_noise(0x2003, &mut dst, 5e-4);
        for i in [2usize, 11, 20] {
            dst[i] += Vec3F64::new(45.0, -45.0, 45.0);
        }

        let a = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;

        // Identical permutation of both sets: the fit is a symmetric function
        // of the correspondences, so only floating-point reassociation differs.
        let mut perm: Vec<usize> = (0..src.len()).collect();
        perm.reverse();
        perm.rotate_left(5);
        let src_b: Vec<Vec3F64> = perm.iter().map(|&i| src[i]).collect();
        let dst_b: Vec<Vec3F64> = perm.iter().map(|&i| dst[i]).collect();
        let b = umeyama_f64_robust(&src_b, &dst_b, &RobustUmeyamaConfig::default(), true)?;

        assert_outputs_close(&a, &b, 1e-9);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_is_deterministic() -> Result<(), UmeyamaError> {
        let mut src = random_points(0x3001, 16, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        add_noise(0x3002, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        add_noise(0x3003, &mut dst, 5e-4);
        dst[7] += Vec3F64::new(0.0, 60.0, -30.0);

        let a = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        let b = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;

        let ar: [f64; 9] = a.r.into();
        let br: [f64; 9] = b.r.into();
        assert_eq!(ar, br, "R must be bit-for-bit identical");
        assert_eq!(a.t, b.t, "t must be bit-for-bit identical");
        assert_eq!(a.s, b.s, "s must be bit-for-bit identical");
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_mad_refit_rejects_heavy_outliers() -> Result<(), UmeyamaError> {
        // 40% gross outliers: the IRLS-only Huber fixpoint stays visibly
        // biased (bias ~ delta * outlier fraction), so passing the tight
        // tolerance below proves the centered MAD pass fired and the
        // unweighted refit on survivors landed on the clean inliers. The
        // centered window is what makes this work: at the biased fixpoint
        // the inlier residuals sit ~bias away from zero, where a raw
        // residual threshold would reject them too. This case also requires
        // the IRLS loop: with the loop disabled, the unweighted seed fit is
        // too biased for the MAD pass to recover (verified during review).
        let mut src = random_points(0x4001, 20, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        add_noise(0x4002, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        add_noise(0x4003, &mut dst, 5e-4);
        for i in [1usize, 4, 7, 9, 12, 14, 16, 19] {
            dst[i] += Vec3F64::new(30.0, 40.0, -50.0);
        }

        let got = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 5e-3);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_rigid_rejects_gross_outliers() -> Result<(), UmeyamaError> {
        // Rigid mode (`with_scale = false`): the true scale is 1, so the fit
        // must return exactly 1.0 while still rejecting gross outliers.
        let mut src = random_points(0x5001, 20, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        add_noise(0x5002, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
        add_noise(0x5003, &mut dst, 5e-4);
        // 3 of 20 corrupted by 40-60 units.
        dst[2] += Vec3F64::new(50.0, 0.0, 0.0);
        dst[9] += Vec3F64::new(0.0, -40.0, 30.0);
        dst[15] += Vec3F64::new(45.0, 45.0, 0.0);

        let UmeyamaOutputF64 { r, t, s } =
            umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), false)?;

        assert_eq!(s, 1.0, "rigid mode must return s = 1.0 exactly");
        assert_matches_true(&UmeyamaOutputF64 { r, t, s }, &r_true, &t_true, 1.0, 5e-3);

        // Good points map tightly; the corrupted ones keep large residuals.
        let mut max_good = 0.0_f64;
        for (i, (p, d)) in src.iter().zip(&dst).enumerate() {
            let res = (r * *p + t - *d).length();
            if i == 2 || i == 9 || i == 15 {
                assert!(res > 20.0, "outlier {i} residual too small: {res}");
            } else {
                max_good = max_good.max(res);
            }
        }
        assert!(max_good < 5e-3, "good-point residual too large: {max_good}");
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_zero_mad_exact_inliers_reject_outlier() -> Result<(), UmeyamaError> {
        // Six ±e basis points; only +e_x is displaced in dst. Exact inliers
        // make MAD exactly 0, which must still select the zero-deviation
        // consensus and refit — otherwise the fit keeps the Huber bias.
        let src = [
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(-1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, -1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
            Vec3F64::new(0.0, 0.0, -1.0),
        ];
        let mut dst: Vec<Vec3F64> = src.to_vec();
        dst[0] += Vec3F64::new(100.0, 0.0, 0.0);
        let cfg = RobustUmeyamaConfig {
            delta: 30.0,
            ..RobustUmeyamaConfig::default()
        };

        let UmeyamaOutputF64 { r, t, s } = umeyama_f64_robust(&src, &dst, &cfg, false)?;
        assert_eq!(s, 1.0);
        // The bias must be gone: the five untouched correspondences are
        // reproduced exactly (identity is one valid rotation here).
        assert!(t.length() < 1e-9, "biased translation kept: {t:?}");
        for (p, d) in src.iter().zip(&dst).skip(1) {
            assert!((r * *p + t - *d).length() < 1e-9);
        }
        // The outlier keeps its large residual.
        assert!((r * src[0] + t - dst[0]).length() > 90.0);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_near_zero_translation_converges() -> Result<(), UmeyamaError> {
        // Near-zero true translation: a valid scenario where the translation
        // is at the origin throughout, with one down-weighted correspondence.
        // The returned fit must still recover rotation, scale and translation.
        let mut src = random_points(0x6001, 20, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.0, 0.0, 0.0);
        let s_true = 1.7;
        add_noise(0x6002, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        add_noise(0x6003, &mut dst, 5e-4);
        // One gross outlier so at least one correspondence is down-weighted.
        dst[5] += Vec3F64::new(50.0, -40.0, 30.0);

        let got = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_matches_true(&got, &r_true, &t_true, s_true, 5e-3);
        Ok(())
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_keep_residual_is_one_sided() {
        // A residual below the median is a better fit: a two-sided test
        // (|r - med|) would reject it whenever med is far from zero.
        assert!(keep_residual(0.0, 2.0, 0.0));
        assert!(keep_residual(1.9, 2.0, 0.01));
        // Above med + 3.5 sigma is rejected.
        assert!(!keep_residual(2.5, 2.0, 0.1));
        // Exactly at the bound is kept.
        assert!(keep_residual(2.35, 2.0, 0.1));
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_two_and_three_points_are_supported() -> Result<(), UmeyamaError> {
        // Too few survivors for the refit: the call must still return a valid
        // similarity rather than erroring or panicking.
        for n in [2usize, 3] {
            let mut src = random_points(0x9000 + n as u64, n, 2.0);
            let r_true = rot_z90();
            let t_true = Vec3F64::new(0.5, -0.3, 2.0);
            let s_true = 1.7;
            let mut dst: Vec<Vec3F64> = src
                .iter()
                .map(|p| (r_true * *p) * s_true + t_true)
                .collect();
            dst[0] += Vec3F64::new(50.0, -40.0, 30.0);
            add_noise(0x9000 + n as u64 + 100, &mut src, 1e-4);

            let out = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
            assert!((out.r.determinant() - 1.0).abs() < 1e-9, "n={n}");
            assert!(out.s.is_finite() && out.s > 0.0, "n={n}");
            assert!(out.t.length().is_finite(), "n={n}");
        }
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_uniform_residuals_do_not_refit() -> Result<(), UmeyamaError> {
        // Every correspondence is identical, so every residual is identical:
        // MAD is 0, the whole set is the consensus and no refit is needed.
        let p = Vec3F64::new(1.0, 2.0, 3.0);
        let q = Vec3F64::new(0.5, -0.3, 2.0);
        let src = [p; 4];
        let dst = [q; 4];

        let out = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_eq!(out.s, 1.0, "zero source variance falls back to scale 1");
        assert!(
            ((out.r * p) * out.s + out.t - q).length() < 1e-9,
            "the common point must be reproduced"
        );
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_single_iteration_budget_still_recovers() -> Result<(), UmeyamaError>
    {
        // One reweighted solve plus the MAD refit must already recover the
        // transform; `max_iters` is an upper bound, not a required count.
        let mut src = random_points(0x9101, 20, 2.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let s_true = 1.7;
        add_noise(0x9102, &mut src, 5e-4);
        let mut dst: Vec<Vec3F64> = src
            .iter()
            .map(|p| (r_true * *p) * s_true + t_true)
            .collect();
        add_noise(0x9103, &mut dst, 5e-4);
        dst[5] += Vec3F64::new(50.0, -40.0, 30.0);

        let one = umeyama_f64_robust(
            &src,
            &dst,
            &RobustUmeyamaConfig {
                max_iters: 1,
                ..RobustUmeyamaConfig::default()
            },
            true,
        )?;
        let full = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_matches_true(&one, &r_true, &t_true, s_true, 5e-3);
        assert_matches_true(&full, &r_true, &t_true, s_true, 5e-3);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand", debug_assertions))]
    #[test]
    #[should_panic]
    fn test_umeyama_f64_robust_non_finite_inputs_trip_the_debug_assert() {
        // Documented contract: non-finite coordinates are not validated. Debug
        // builds trip the SVD's internal assertion rather than returning.
        let mut src = random_points(0x9201, 12, 2.0);
        src[3] = Vec3F64::new(f64::NAN, 0.0, 0.0);
        let dst: Vec<Vec3F64> = src.iter().map(|p| (rot_z90() * *p) * 1.7).collect();
        let _ = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true);
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_tiny_scale_falls_back_to_unit_scale() -> Result<(), UmeyamaError> {
        // At 1e-8 coordinates `var_src` is below the core's 1e-15 guard, so the
        // scale falls back to 1.0 (documented in `umeyama_f64`); the covariance
        // is also below the SVD's absolute tolerance, so the rotation is
        // underdetermined. The robust wrapper must still return a finite fit.
        let src = random_points(0x9301, 12, 1e-8);
        let r_true = rot_z90();
        let s_true = 1.7;
        let dst: Vec<Vec3F64> = src.iter().map(|p| (r_true * *p) * s_true).collect();

        let out = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
        assert_eq!(out.s, 1.0, "documented unit-scale fallback");
        assert!(out.t.length().is_finite());
        assert!((out.r.determinant() - 1.0).abs() < 1e-9);
        Ok(())
    }

    #[cfg(all(feature = "std", feature = "rand"))]
    #[test]
    fn test_umeyama_f64_robust_seeded_stress_sweep() -> Result<(), UmeyamaError> {
        // Deterministic stress across sizes, transforms and outlier fractions:
        // outputs stay valid and every uncorrupted correspondence is reproduced.
        use crate::SO3F64;
        for k in 0..50usize {
            let seed = 0xA000 + k as u64;
            let n = 8 + (k % 20);
            let src = random_points(seed, n, 2.0);
            let rot = SO3F64::exp(Vec3F64::new(0.1 + k as f64 * 0.05, -0.2, 0.15)).matrix();
            let t = Vec3F64::new((k % 5) as f64 * 0.3, -0.4, 1.0);
            let s = 0.8 + (k % 4) as f64 * 0.4;
            let mut dst: Vec<Vec3F64> = src.iter().map(|p| (rot * *p) * s + t).collect();
            let mut corrupted = vec![false; n];
            for j in ((k % 5)..n).step_by(7) {
                dst[j] += Vec3F64::new(40.0, -30.0, 25.0);
                corrupted[j] = true;
            }

            let out = umeyama_f64_robust(&src, &dst, &RobustUmeyamaConfig::default(), true)?;
            assert!(
                (out.r.determinant() - 1.0).abs() < 1e-9,
                "case {k}: R is not a proper rotation"
            );
            assert!(out.s.is_finite() && out.s > 0.0, "case {k}: invalid scale");
            for (j, (p, d)) in src.iter().zip(&dst).enumerate() {
                if corrupted[j] {
                    continue;
                }
                let res = ((out.r * *p) * out.s + out.t - *d).length();
                assert!(res < 1e-6, "case {k} point {j}: residual {res}");
            }
        }
        Ok(())
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_umeyama_reflection_case_matches_kabsch() -> Result<(), UmeyamaError> {
        // dst mirrored in z plus noise gives det(U·Vᵀ) < 0. The optimum under
        // det(R) = +1 is U·diag(1, 1, -1)·Vᵀ, which `umeyama_f64` computes.
        let mirror = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
        for k in 0..50u64 {
            let src = random_points(0xB000 + k, 6, 1.0);
            let mut dst: Vec<Vec3F64> = src.iter().map(|p| mirror * *p).collect();
            add_noise(0xC000 + k, &mut dst, 0.3);
            let reference = umeyama_f64(&src, &dst, None, false)?;
            let cost_f64: f64 = src
                .iter()
                .zip(&dst)
                .map(|(p, d)| (reference.r * *p + reference.t - *d).length().powi(2))
                .sum();

            let src32: Vec<Vec3AF32> = src.iter().map(|p| p.as_vec3af32()).collect();
            let dst32: Vec<Vec3AF32> = dst.iter().map(|p| p.as_vec3af32()).collect();
            let (r, t, _) = umeyama(&src32, &dst32)?;
            let cost_f32: f64 = src32
                .iter()
                .zip(&dst32)
                .map(|(p, d)| f64::from((r * *p + t - *d).length()).powi(2))
                .sum();

            assert!(
                (r.determinant() - 1.0).abs() < 1e-5,
                "case {k}: R is not a proper rotation"
            );
            assert!(
                cost_f32 <= cost_f64 * (1.0 + 1e-4) + 1e-6,
                "case {k}: cost {cost_f32} above the Kabsch optimum {cost_f64}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_umeyama_empty_input_is_an_error() {
        // n = 0 would divide by zero and hand an all-NaN matrix to the SVD.
        assert!(matches!(umeyama(&[], &[]), Err(UmeyamaError::EmptyInput)));
    }

    #[test]
    fn test_umeyama_yaw_f64_reference_pinned() -> Result<(), UmeyamaError> {
        // Analytical / NumPy reference for u = (1, -2, 2)/3, mu_s = (1, 1, 1), mu_d = (1, 2, 2):
        //   a = Σ (sc_perp · dc_perp) / 4 = 27/4,  b = Σ (u · (sc × dc)) / 4 = 49/6
        //   cos(θ) = 81 / √16165,  sin(θ) = 98 / √16165,  R = I + sin(θ)[u]× + (1 - cos(θ))[u]×²
        let src = [
            Vec3F64::new(2.0, 1.0, 3.0),
            Vec3F64::new(-1.0, 4.0, 0.0),
            Vec3F64::new(0.0, -2.0, -3.0),
            Vec3F64::new(3.0, 1.0, 4.0),
        ];
        let dst = [
            Vec3F64::new(1.0, 4.0, 2.0),
            Vec3F64::new(-3.0, 0.0, 1.0),
            Vec3F64::new(4.0, 1.0, -2.0),
            Vec3F64::new(2.0, 3.0, 7.0),
        ];
        let gravity = Vec3F64::new(1.0, -2.0, 2.0);
        let out = umeyama_yaw_f64(&src, &dst, gravity, None)?;

        let hyp = (16165.0_f64).sqrt();
        let (c, s, omc) = (81.0 / hyp, 98.0 / hyp, 1.0 - 81.0 / hyp);
        let (ux, uy, uz) = (1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0);
        let r_ref = Mat3F64::from_cols_array(&[
            c + ux * ux * omc,
            uz * s + ux * uy * omc,
            -uy * s + ux * uz * omc,
            -uz * s + ux * uy * omc,
            c + uy * uy * omc,
            ux * s + uy * uz * omc,
            uy * s + ux * uz * omc,
            -ux * s + uy * uz * omc,
            c + uz * uz * omc,
        ]);
        let t_ref = Vec3F64::new(1.0, 2.0, 2.0) - r_ref * Vec3F64::new(1.0, 1.0, 1.0);

        assert_matches_true(&out, &r_ref, &t_ref, 1.0, 1e-13);
        let u = gravity.normalize();
        assert!((out.r * u - u).length() < 1e-14 && (out.r.determinant() - 1.0).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn test_umeyama_yaw_f64_recovers_exact_across_gravity_axes() -> Result<(), UmeyamaError> {
        let src = [
            Vec3F64::new(0.2, -0.4, 1.1),
            Vec3F64::new(1.3, 0.7, -0.5),
            Vec3F64::new(-0.8, 2.1, 0.3),
            Vec3F64::new(0.9, -1.2, 2.4),
            Vec3F64::new(1.7, 1.5, -1.9),
        ];
        let weights = [0.5, 3.0, 1.0, 2.0, 4.0];
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        for (gravity, yaw) in [
            (Vec3F64::new(0.0, 0.0, 1.0), 0.73),
            (Vec3F64::new(0.0, -1.0, 0.0), -1.24),
            (Vec3F64::new(1.2, -3.4, 5.6), 2.15),
            (Vec3F64::new(0.0, 0.0, -9.80665), std::f64::consts::PI),
        ] {
            let u = gravity.normalize();
            let r_true = SO3F64::exp(u * yaw).matrix();
            let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
            for w in [None, Some(&weights[..])] {
                let got = umeyama_yaw_f64(&src, &dst, gravity, w)?;
                assert_matches_true(&got, &r_true, &t_true, 1.0, 1e-12);
                assert!((got.r * u - u).length() < 1e-14);
            }
        }
        Ok(())
    }

    #[test]
    fn test_umeyama_yaw_f64_locks_gravity_under_vertical_noise() -> Result<(), UmeyamaError> {
        // Coplanar floor points with +2 cm vertical corner noise: 6-DoF tilts gravity, 4-DoF locks it.
        let gravity = Vec3F64::new(0.0, 0.0, 1.0);
        let r_true = SO3F64::exp(gravity * 0.45).matrix();
        let t_true = Vec3F64::new(1.0, -2.0, 0.5);
        let src = [
            Vec3F64::new(0.0, 0.0, 0.0),
            Vec3F64::new(2.0, 0.0, 0.0),
            Vec3F64::new(2.0, 2.0, 0.0),
            Vec3F64::new(0.0, 2.0, 0.0),
        ];
        let mut dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
        dst[2].z += 0.02;

        let full_6dof = umeyama_f64(&src, &dst, None, false)?;
        let yaw_4dof = umeyama_yaw_f64(&src, &dst, gravity, None)?;
        assert!((full_6dof.r * gravity - gravity).length() > 1e-3);
        assert!((yaw_4dof.r * gravity - gravity).length() < 1e-15);
        let t_exp = t_true + Vec3F64::new(0.0, 0.0, 0.005);
        assert_matches_true(&yaw_4dof, &r_true, &t_exp, 1.0, 1e-12);
        Ok(())
    }

    #[test]
    fn test_umeyama_yaw_f64_degenerate_flagpole_along_gravity() -> Result<(), UmeyamaError> {
        // Points collinear with gravity (axis-aligned or tilted), identical points, or a single
        // non-zero weight have zero in-plane variance and fall back to R = I.
        let t_true = Vec3F64::new(10.0, -20.0, 30.0);
        for gravity in [
            Vec3F64::new(0.0, 0.0, 1.0),
            Vec3F64::new(1.0, 1.0, 1.0),
            Vec3F64::new(-2.0, 5.0, -3.0),
        ] {
            let u = gravity.normalize();
            let src: Vec<Vec3F64> = [-2.0, -0.5, 1.0, 3.5].iter().map(|&k| u * k).collect();
            let dst: Vec<Vec3F64> = src.iter().map(|p| *p + t_true).collect();
            let out = umeyama_yaw_f64(&src, &dst, gravity, None)?;
            assert_matches_true(&out, &Mat3F64::IDENTITY, &t_true, 1.0, 1e-12);
        }

        let (p, q) = (Vec3F64::new(1.0, 2.0, 3.0), Vec3F64::new(4.0, -1.0, 5.0));
        let g = Vec3F64::new(1.0, 2.0, 3.0);
        let out_id = umeyama_yaw_f64(&[p, p, p], &[q, q, q], g, None)?;
        assert_matches_true(&out_id, &Mat3F64::IDENTITY, &(q - p), 1.0, 1e-12);

        // Coincident fractional points: `(0.1 + 0.1 + 0.1) / 3.0 != 0.1` in f64 leaves
        // 1-ULP centered residuals that would otherwise look like a 90° yaw.
        let p_frac = Vec3F64::new(0.1, 0.0, 0.0);
        let q_frac = Vec3F64::new(0.0, 0.1, 0.0);
        let out_frac = umeyama_yaw_f64(
            &[p_frac; 3],
            &[q_frac; 3],
            Vec3F64::new(0.0, 0.0, 1.0),
            None,
        )?;
        assert_matches_true(
            &out_frac,
            &Mat3F64::IDENTITY,
            &(q_frac - p_frac),
            1.0,
            1e-12,
        );

        let src3 = [Vec3F64::ZERO, Vec3F64::new(1.0, 2.0, 3.0), p];
        let dst3 = [Vec3F64::new(9.0, 9.0, 9.0), Vec3F64::new(-5.0, 4.0, 1.0), q];
        let out_1 = umeyama_yaw_f64(&src3, &dst3, g, Some(&[0.0, 0.0, 1.0]))?;
        assert_matches_true(&out_1, &Mat3F64::IDENTITY, &(q - p), 1.0, 1e-12);

        // Full-3D src mapped onto a dst collinear with a tilted gravity axis:
        // 1-ULP projection rounding in `dc_perp` must not trigger an arbitrary yaw.
        #[cfg(feature = "rand")]
        {
            let tilted = Vec3F64::new(1.0, 1.0, 1.0);
            let u_tilted = tilted.normalize();
            let src_full = random_points(0x7A06, 4, 2.0);
            let dst_collinear: Vec<Vec3F64> = [-2.0, -0.5, 1.0, 3.5]
                .iter()
                .map(|&k| u_tilted * k + t_true)
                .collect();
            let out_dst_col = umeyama_yaw_f64(&src_full, &dst_collinear, tilted, None)?;
            for (a, b) in out_dst_col
                .r
                .to_cols_array()
                .iter()
                .zip(Mat3F64::IDENTITY.to_cols_array())
            {
                assert!((a - b).abs() < 1e-12, "expected R = I, got {a} vs {b}");
            }
        }
        Ok(())
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_umeyama_yaw_f64_weighted_is_stationary() -> Result<(), UmeyamaError> {
        // First-order stationarity: Σ wᵢ rᵢ = 0 and u · Σ wᵢ ((R·srcᵢ) × rᵢ) = 0.
        let src = random_points(0x7A01, 6, 2.0);
        let gravity = Vec3F64::new(0.4, -0.7, 1.2);
        let u = gravity.normalize();
        let r_true = SO3F64::exp(u * 1.1).matrix();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let mut dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
        add_noise(0x7A02, &mut dst, 0.05);
        let weights = [0.5, 3.0, 1.0, 2.0, 4.0, 1.5];

        let UmeyamaOutputF64 { r, t, s } = umeyama_yaw_f64(&src, &dst, gravity, Some(&weights))?;
        assert!(s == 1.0 && (r * u - u).length() < 1e-14);

        let mut mean_res = Vec3F64::ZERO;
        let mut torque = Vec3F64::ZERO;
        let mut opt_cost = 0.0f64;
        for ((p, d), w) in src.iter().zip(&dst).zip(weights) {
            let rp = r * *p;
            let res = *d - (rp + t);
            mean_res += res * w;
            torque += rp.cross(res) * w;
            opt_cost += w * res.dot(res);
        }
        assert!(mean_res.length() < 1e-11 && u.dot(torque).abs() < 1e-11);

        for delta in [-1e-3, 1e-3, std::f64::consts::PI] {
            let r_pert = SO3F64::exp(u * delta).matrix() * r;
            let cost_pert: f64 = src
                .iter()
                .zip(&dst)
                .zip(weights)
                .map(|((p, d), w)| w * (*d - (r_pert * *p + t)).dot(*d - (r_pert * *p + t)))
                .sum();
            assert!(cost_pert > opt_cost);
        }
        Ok(())
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_umeyama_yaw_f64_weight_invariance_and_zero_weight() -> Result<(), UmeyamaError> {
        let src = random_points(0x7A03, 4, 2.0);
        let gravity = Vec3F64::new(0.0, 0.0, 1.0);
        let r_true = rot_z90();
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);
        let mut dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();

        let unweighted = umeyama_yaw_f64(&src, &dst, gravity, None)?;
        let uniform = umeyama_yaw_f64(&src, &dst, gravity, Some(&[1.0; 4]))?;
        assert_outputs_close(&unweighted, &uniform, 1e-13);

        let w = [0.5, 3.0, 1.0, 2.0];
        let w_scaled = [0.5 * 9.5, 3.0 * 9.5, 1.0 * 9.5, 2.0 * 9.5];
        let fit_w = umeyama_yaw_f64(&src, &dst, gravity, Some(&w))?;
        let fit_scaled = umeyama_yaw_f64(&src, &dst, gravity, Some(&w_scaled))?;
        assert_outputs_close(&fit_w, &fit_scaled, 1e-13);

        dst[3] = Vec3F64::new(f64::INFINITY, f64::NAN, f64::NEG_INFINITY);
        let fit_masked = umeyama_yaw_f64(&src, &dst, gravity, Some(&[1.0, 2.0, 1.5, 0.0]))?;
        assert_matches_true(&fit_masked, &r_true, &t_true, 1.0, 1e-12);
        Ok(())
    }

    #[test]
    fn test_umeyama_yaw_f64_errors() {
        let src = [
            Vec3F64::ZERO,
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
        ];
        let g = Vec3F64::new(0.0, 0.0, 1.0);

        assert!(matches!(
            umeyama_yaw_f64(&src, &src[..2], Vec3F64::ZERO, Some(&[])),
            Err(UmeyamaError::MismatchedInputLengths)
        ));
        assert!(matches!(
            umeyama_yaw_f64(&[], &[], Vec3F64::ZERO, Some(&[])),
            Err(UmeyamaError::EmptyInput)
        ));
        for bad_g in [
            Vec3F64::ZERO,
            Vec3F64::new(0.0, f64::NAN, 1.0),
            Vec3F64::new(f64::INFINITY, 0.0, 1.0),
            Vec3F64::new(0.0, f64::NEG_INFINITY, 0.0),
        ] {
            assert!(matches!(
                umeyama_yaw_f64(&src, &src, bad_g, Some(&[])),
                Err(UmeyamaError::InvalidGravityAxis { .. })
            ));
        }
        assert!(matches!(
            umeyama_yaw_f64(&src, &src, g, Some(&[])),
            Err(UmeyamaError::InvalidWeights)
        ));
        assert!(matches!(
            umeyama_yaw_f64(&src, &src, g, Some(&[-1.0])),
            Err(UmeyamaError::InvalidWeights)
        ));
        assert!(matches!(
            umeyama_yaw_f64(&src, &src, g, Some(&[1.0, 2.0])),
            Err(UmeyamaError::MismatchedWeightsLength)
        ));
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_umeyama_yaw_f64_small_scale_cloud_recovers_yaw() -> Result<(), UmeyamaError> {
        // Coordinates ~1e-8 give length² variances ~1e-16 (below an absolute 1e-15
        // threshold), yet yaw is well-defined and must be recovered scale-invariantly.
        let gravity = Vec3F64::new(1.0, -2.0, 2.0);
        let u = gravity.normalize();
        let r_true = SO3F64::exp(u * 0.85).matrix();
        let t_true = Vec3F64::new(3e-8, -2e-8, 5e-8);
        let src: Vec<Vec3F64> = random_points(0x7A04, 5, 1.0)
            .into_iter()
            .map(|p| p * 1e-8)
            .collect();
        let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();

        let out = umeyama_yaw_f64(&src, &dst, gravity, None)?;
        assert_matches_true(&out, &r_true, &t_true, 1.0, 1e-12);
        assert!((out.r * u - u).length() < 1e-14);
        Ok(())
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_umeyama_yaw_f64_extreme_gravity_axis_magnitudes() -> Result<(), UmeyamaError> {
        let src = random_points(0x7A05, 5, 2.0);
        let t_true = Vec3F64::new(0.5, -0.3, 2.0);

        for (gravity, u_true) in [
            (
                Vec3F64::new(1.5e-161, 0.0, 0.0),
                Vec3F64::new(1.0, 0.0, 0.0),
            ),
            (
                Vec3F64::new(1e-160, -2e-160, 2e-160),
                Vec3F64::new(1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0),
            ),
            (
                Vec3F64::new(1e200, -2e200, 2e200),
                Vec3F64::new(1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0),
            ),
        ] {
            let r_true = SO3F64::exp(u_true * 0.85).matrix();
            let dst: Vec<Vec3F64> = src.iter().map(|p| r_true * *p + t_true).collect();
            let out = umeyama_yaw_f64(&src, &dst, gravity, None)?;
            assert_matches_true(&out, &r_true, &t_true, 1.0, 1e-12);
            assert!((out.r * u_true - u_true).length() < 1e-14);
        }
        Ok(())
    }
}
