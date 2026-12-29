//! Efficient Perspective-n-Point (EPnP) solver
//! Paper: [Lepetit et al., IJCV 2009](https://www.tugraz.at/fileadmin/user_upload/Institute/ICG/Images/team_lepetit/publications/lepetit_ijcv08.pdf)
//! Reference: [OpenCV EPnP implementation](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/src/epnp.cpp)
//!
//! # Known limitation: long-range / small-object regime
//!
//! When the world-frame object extent is very small relative to its depth from
//! the camera (about 1:20 or less, e.g. a ~1 m object at 20–50 m, fx ≈ 600–800 px)
//! and only 5–6 points are given, the PCA-derived control points placed at
//! `centroid + sqrt(λᵢ)·axisᵢ` project close together, the 12-column design
//! matrix M approaches rank-deficiency and the null-space extraction in `MᵀM`'s
//! eigendecomposition becomes poorly conditioned. Plain EPnP can still miss the
//! pose, especially with very few points. Larger errors at milder ratios
//! (e.g. 1 m at 5 m) came from pairing
//! the null-space vectors with the wrong betas (kornia-rs#1181), now fixed; the
//! `epnp_long_range_scene_is_exact` test pins that scene.
//!
//! This is the degeneracy the EPnP paper itself documents (Lepetit, Moreno-Noguer & Fua, IJCV
//! 2009, Sect. 3.3 and Fig. 3). For a purely perspective camera the null space of `MᵀM` has
//! dimension one, from the scale ambiguity; for an AFFINE camera it has dimension four, from the
//! depth uncertainty of the four control points. A large focal length approximates an affine
//! model, so the paper states the dimension "could be any value between 1 and 4" and Fig. 3 plots
//! the singular values of `MᵀM` across f = 100…10000.
//!
//! Reading a small object at long range as the same regime is an inference, not the paper's
//! framing — it argues from focal length and the affine approximation, not from angular extent.
//!
//! The control points lie at `sqrt(λ_scatter / n)` from the centroid, one standard deviation along
//! each principal axis.
//!
//! OpenCV and COLMAP run EPnP entirely in `f64`. Here the design coefficients
//! and pose fit use `f32`, but accumulation and eigendecomposition of `MᵀM`
//! use `f64`: the normal matrix squares the condition number, and rounding
//! its entries to `f32` can obscure the smallest eigenvalues. For four
//! noncoplanar points, the solver can instead derive the null space directly
//! from the viewing rays, with equal depth as the first basis direction.
//! Workarounds for callers stuck in this regime: (1) feed EPnP through
//! `LMRefineParams` (already supported via `EPnPParams::refine_lm`) which
//! polishes any pose to sub-pixel given enough iterations; (2) prefer
//! P3P-RANSAC when N ≥ 4 — its minimal solver doesn't rely on
//! control-point conditioning.
//!
//! # Flat targets
//!
//! On a plane the fourth control point falls on the centroid and no match constrains it, so the
//! null space no longer gives the pose. [`solve_epnp`] therefore returns the pose of
//! [`solve_sqpnp`] when the standard deviation across the best plane is at most 0.3 % of the
//! largest one. The paper instead drops the fourth control point (Sect. 3.4). SQPnP also compares
//! the two tilts that fit a flat target. Unlike EPnP it allocates, and it takes two to four times
//! as long.
//!
//! Points near a line but thicker than that, like a rod 50 times as long as it is wide, stay with
//! EPnP and are often solved wrongly. Call [`solve_sqpnp`] for them.

use super::ops::{centroid_and_covariance, compute_centroid, intrinsics_as_vectors};
use super::refine::{refine_pose_lm, LMRefineParams};
use super::sqpnp::solve_sqpnp;
use super::{NumericTol, PnPError, PnPResult, PnPSolver};
use kornia_algebra::linalg::rigid::umeyama;
use kornia_algebra::linalg::svd::svd3_f32;
use kornia_algebra::{Mat3AF32, Mat3F32, Vec2F32, Vec3AF32, Vec3F32, SO3F32};
use kornia_imgproc::calibration::{
    distortion::{distort_point_polynomial, PolynomialDistortion},
    CameraIntrinsic,
};
use nalgebra::{linalg::SVD, SMatrix, SVector, Vector4};

/// Points are flat when their standard deviation across the best plane is at most this fraction of
/// the largest one. EPnP's error stops falling with the thickness at about 6e-4 on a square target
/// and 3e-3 on a 10:1 one. Rounded to `f32` 1 km from the origin, flat targets 2 m long measure up
/// to 2e-4, and 99 % of those 10 cm long up to 1.3e-3.
const EPNP_MIN_THICKNESS: f64 = 3e-3;

/// Marker type representing the Efficient PnP algorithm.
pub struct EPnP;

impl PnPSolver for EPnP {
    type Param = EPnPParams;

    fn solve(
        points_world: &[Vec3AF32],
        points_image: &[Vec2F32],
        k: &Mat3AF32,
        distortion: Option<&PolynomialDistortion>,
        params: &Self::Param,
    ) -> Result<PnPResult, PnPError> {
        solve_epnp(points_world, points_image, k, distortion, params)
    }
}

/// Parameters controlling the EPnP solver.
#[derive(Debug, Clone, Default)]
pub struct EPnPParams {
    /// Shared numeric tolerances.
    pub tol: NumericTol,
    /// Optional LM refinement parameters. If `Some`, the pose will be refined
    /// after the initial EPnP solution.
    pub refine_lm: Option<LMRefineParams>,
}

/// Solve Perspective-n-Point (EPnP), or SQPnP when the points are [flat](self#flat-targets).
///
/// # Arguments
/// * `points_world` – 3-D coordinates in the world frame, shape *(N,3)* with `N≥4`.
/// * `points_image` – Corresponding pixel coordinates, shape *(N,2)*.
/// * `k` – Camera intrinsics matrix.
///
/// # Returns
/// Tuple (`R`, `t`, `rvec`) where
/// - `R`: 3×3 rotation, mapping from world → camera
/// - `t`: 3-vector translation
/// - `rvec`: Rodrigues axis-angle representation of `R`
///
/// # Errors
/// * [`PnPError::MismatchedArrayLengths`] - The slices differ in length.
/// * [`PnPError::InsufficientCorrespondences`] - There are fewer than four matches.
/// * [`PnPError::InvalidInput`] - A value is not finite or too large for `f32`.
/// * [`PnPError::SvdFailed`] - The control points cannot be aligned.
/// * For flat points, which include points on a line, also the errors of [`solve_sqpnp`].
pub fn solve_epnp(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    params: &EPnPParams,
) -> Result<PnPResult, PnPError> {
    let n = points_world.len();
    if n != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: n,
            right_name: "image points",
            right_len: points_image.len(),
        });
    }
    if n < 4 {
        return Err(PnPError::InsufficientCorrespondences {
            required: 4,
            actual: n,
        });
    }

    let pose = if is_flat(points_world) {
        solve_sqpnp(points_world, points_image, k, distortion)?
    } else {
        solve_spatial(points_world, points_image, k, distortion, &params.tol)?
    };
    match &params.refine_lm {
        Some(lm_params) => refine_pose_lm(
            points_world,
            points_image,
            k,
            &pose.rotation,
            &pose.translation,
            distortion,
            lm_params,
        ),
        None => Ok(pose),
    }
}

/// EPnP without refinement for at least four points that are not flat.
pub(super) fn solve_spatial(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    tol: &NumericTol,
) -> Result<PnPResult, PnPError> {
    let overflow =
        || PnPError::InvalidInput("EPnP: a value is not finite or too large for f32".to_string());
    // The solve reads only four entries of `k`.
    if !k.is_finite() {
        return Err(overflow());
    }
    let cw = &select_control_points(points_world);
    let weights = barycentric_weights(cw, tol.eps);
    let alpha0 = weights(points_world[0]);
    let null4 = <&[_; 4]>::try_from(points_world)
        .ok()
        .zip(<&[_; 4]>::try_from(points_image).ok())
        .and_then(|(world, image)| four_point_basis(world, image, k, &weights))
        .or_else(|| {
            let alphas =
                core::iter::once(alpha0).chain(points_world[1..].iter().copied().map(weights));
            eigenbasis(alphas.zip(points_image.iter().copied()), k)
        })
        .ok_or_else(overflow)?;
    let pair_diffs = control_pair_diffs(&null4);
    let l = build_l6x10(&pair_diffs);
    let rho = SVector::from(rho_ctrlpts(cw));
    let tol = tol.svd;
    // A least-squares solve does not need the singular values sorted.
    let guesses = [
        betas_from_solution(
            SVD::new_unordered(l_submatrix(&l, [0, 1, 3, 6]), true, true).solve(&rho, tol),
        ),
        betas_from_solution(
            SVD::new_unordered(l_submatrix(&l, [0, 1, 2]), true, true).solve(&rho, tol),
        ),
        betas_from_solution(
            SVD::new_unordered(l_submatrix(&l, [0, 1, 2, 3, 4]), true, true).solve(&rho, tol),
        ),
    ];

    let mut best_err = f32::INFINITY;
    let mut best_r = Mat3AF32::IDENTITY;
    let mut best_t = Vec3AF32::ZERO;

    for guess in guesses.into_iter().flatten() {
        let bet = gauss_newton(guess, &null4, &pair_diffs, &rho);
        let (r_c, t_c) = pose_from_betas(&bet, &null4, cw, alpha0)?;
        let err = rmse_px(points_world, points_image, &r_c, &t_c, k, distortion)?;
        if err < best_err {
            best_err = err;
            best_r = r_c;
            best_t = t_c;
        }
    }
    if !best_err.is_finite() {
        return Err(overflow());
    }

    Ok(PnPResult {
        rotation: best_r,
        translation: best_t,
        rvec: SO3F32::from_matrix(&best_r).log(),
        reproj_rmse: Some(best_err),
        num_iterations: None,
        converged: Some(true),
    })
}

/// Lift a basis of control-point depths through four calibrated projection rays.
///
/// With A the square barycentric weight matrix and x, y the normalized image
/// coordinates, control-point depths z give horizontal coordinates
/// A⁻¹ diag(x) A z and vertical coordinates A⁻¹ diag(y) A z. Use equal depth
/// first, then independent changes to the last three control depths. This
/// fixes the directions used by the beta approximations in the control frame.
fn four_point_basis(
    world: &[Vec3AF32; 4],
    image: &[Vec2F32; 4],
    k: &Mat3AF32,
    weights: impl Fn(Vec3AF32) -> [f32; 4],
) -> Option<SMatrix<f32, 12, 4>> {
    // A flat sample cannot encode four independent depths. Use the existing
    // eigensolve when the tetrahedron is too thin for inversion.
    const MIN_RELATIVE_VOLUME: f32 = 1e-4;
    const MIN_RELATIVE_ALPHA_DET: f64 = 1e-6;
    let edges = [
        world[1] - world[0],
        world[2] - world[0],
        world[3] - world[0],
    ];
    let scale = CP_PAIRS
        .iter()
        .map(|&(i, j)| {
            let edge = world[i] - world[j];
            edge.dot(edge)
        })
        .fold(0.0, f32::max)
        .sqrt();
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let [a, b, c] = edges.map(|edge| edge / scale);
    let volume = a.dot(b.cross(c)).abs();
    if !volume.is_finite() || volume <= MIN_RELATIVE_VOLUME {
        return None;
    }

    let fx = f64::from(k.x_axis().x);
    let fy = f64::from(k.y_axis().y);
    if fx == 0.0 || fy == 0.0 {
        return None;
    }
    let cx = f64::from(k.z_axis().x);
    let cy = f64::from(k.z_axis().y);
    let alphas = world.map(weights);
    let a = SMatrix::<f64, 4, 4>::from_fn(|r, c| f64::from(alphas[r][c]));
    let lu = a.lu();
    // At very small scales the control frame can come from a pseudoinverse.
    // Check the resulting weights before treating them as a change of basis.
    let determinant = lu.determinant().abs();
    if !determinant.is_finite() || determinant <= MIN_RELATIVE_ALPHA_DET * a.norm_squared().powi(2)
    {
        return None;
    }
    let mut depths = SMatrix::<f64, 4, 4>::identity();
    depths.column_mut(0).fill(1.0);
    let sample_depths = a * depths;
    let x = lu.solve(&SMatrix::<f64, 4, 4>::from_fn(|r, c| {
        sample_depths[(r, c)] * (f64::from(image[r].x) - cx) / fx
    }))?;
    let y = lu.solve(&SMatrix::<f64, 4, 4>::from_fn(|r, c| {
        sample_depths[(r, c)] * (f64::from(image[r].y) - cy) / fy
    }))?;
    let basis = SMatrix::<f64, 12, 4>::from_fn(|r, c| {
        [x[(r / 3, c)], y[(r / 3, c)], depths[(r / 3, c)]][r % 3]
    });
    basis.iter().all(|v| v.is_finite()).then(|| {
        SMatrix::from_columns(&core::array::from_fn::<_, 4, _>(|c| {
            basis.column(c).normalize()
        }))
        .cast()
    })
}

/// Recover the four eigenvectors with the smallest absolute eigenvalues, or `None` when a value
/// is not finite.
fn eigenbasis(
    correspondences: impl Iterator<Item = ([f32; 4], Vec2F32)>,
    k: &Mat3AF32,
) -> Option<SMatrix<f32, 12, 4>> {
    let mtm = normal_matrix(correspondences, k);
    // The eigenvalue solver does not return on NaN.
    if !mtm.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eig = mtm.symmetric_eigen();
    let mut order: [usize; 12] = core::array::from_fn(|i| i);
    // Keep the original index order when absolute eigenvalues compare equal.
    order.sort_unstable_by(|&a, &b| {
        eig.eigenvalues[a]
            .abs()
            .total_cmp(&eig.eigenvalues[b].abs())
            .then(a.cmp(&b))
    });
    Some(SMatrix::from_fn(|r, c| {
        eig.eigenvectors[(r, order[c])] as f32
    }))
}

/// Reconstruct the four camera-frame control points from the null-space basis.
fn camera_control_points(null4: &SMatrix<f32, 12, 4>, betas: &Vector4<f32>) -> [Vec3AF32; 4] {
    let cc = null4 * betas;
    core::array::from_fn(|i| Vec3AF32::new(cc[3 * i], cc[3 * i + 1], cc[3 * i + 2]))
}

/// Compute pose (R, t) from a set of betas using the null-space vectors.
fn pose_from_betas(
    betas: &[f32; 4],
    null4: &SMatrix<f32, 12, 4>,
    cw: &[Vec3AF32; 4],
    alpha0: [f32; 4],
) -> Result<(Mat3AF32, Vec3AF32), PnPError> {
    let mut cc = camera_control_points(null4, &Vector4::from(*betas));
    let mut pc0_vec = Vec3AF32::ZERO;
    for j in 0..4 {
        pc0_vec += cc[j] * alpha0[j];
    }

    if pc0_vec.z < 0.0 {
        for pt in &mut cc {
            *pt *= -1.0;
        }
    }

    let (r, t, _s) = umeyama(cw, &cc).map_err(|e| PnPError::SvdFailed(e.to_string()))?;
    Ok((r, t))
}

/// Root-mean-square reprojection error in pixels.
fn rmse_px(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    r: &Mat3AF32,
    t: &Vec3AF32,
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
) -> Result<f32, PnPError> {
    if points_world.len() != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: points_world.len(),
            right_name: "image points",
            right_len: points_image.len(),
        });
    }

    let (intr_x, intr_y) = intrinsics_as_vectors(k);
    let fx = k.x_axis().x;
    let fy = k.y_axis().y;
    let cx = k.z_axis().x;
    let cy = k.z_axis().y;

    let mut sum_sq = 0.0;
    let n = points_world.len() as f32;

    // Prepare camera intrinsic for distortion if needed
    let cam_intr = CameraIntrinsic {
        fx: fx as f64,
        fy: fy as f64,
        cx: cx as f64,
        cy: cy as f64,
    };

    for (&pw, &uv) in points_world.iter().zip(points_image.iter()) {
        let pc = *r * pw + *t; // camera-frame point

        let inv_z = 1.0 / pc.z;
        let u_undist = intr_x.dot(pc) * inv_z; // (fx * x + cx * z) / z
        let v_undist = intr_y.dot(pc) * inv_z; // (fy * y + cy * z) / z

        // Apply distortion model if provided
        let (u_hat, v_hat) = if let Some(d) = distortion {
            let (ud, vd) = distort_point_polynomial(u_undist as f64, v_undist as f64, &cam_intr, d);
            (ud as f32, vd as f32)
        } else {
            (u_undist, v_undist)
        };

        let du = u_hat - uv.x;
        let dv = v_hat - uv.y;
        sum_sq += du.mul_add(du, dv * dv); // FMA where available
    }

    Ok((sum_sq / n).sqrt())
}

/// The centroid and one point per principal axis at its standard deviation, largest first.
fn select_control_points(points_world: &[Vec3AF32]) -> [Vec3AF32; 4] {
    let n = points_world.len();
    let c = compute_centroid(points_world);

    // Compute covariance using glam for consistency
    let mut cov_mat = Mat3F32::from_cols_array(&[0.0; 9]);
    for p in points_world {
        // svd3 currently expects Mat3F32; keep covariance math on Vec3F32.
        let diff = Vec3F32::new(p.x - c.x, p.y - c.y, p.z - c.z);
        // Outer product diff * diffᵀ via column scaling
        let outer_product = Mat3F32::from_cols(diff * diff.x, diff * diff.y, diff * diff.z);
        cov_mat += outer_product;
    }
    cov_mat *= 1.0 / n as f32;

    let svd = svd3_f32(&cov_mat);
    let v = svd.v();
    let s = svd.s(); // diagonal matrix of singular values (eigenvalues)

    let s_x = s.x_axis();
    let s_y = s.y_axis();
    let s_z = s.z_axis();
    let s_diag = [s_x.x, s_y.y, s_z.z];
    let v_x = v.x_axis();
    let v_y = v.y_axis();
    let v_z = v.z_axis();
    let mut axes_sig = [
        (s_diag[0].sqrt(), Vec3AF32::new(v_x.x, v_x.y, v_x.z)),
        (s_diag[1].sqrt(), Vec3AF32::new(v_y.x, v_y.y, v_y.z)),
        (s_diag[2].sqrt(), Vec3AF32::new(v_z.x, v_z.y, v_z.z)),
    ];
    axes_sig.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut cw = [Vec3AF32::ZERO; 4];
    cw[0] = c;

    for (i, (sigma, axis)) in axes_sig.iter().enumerate() {
        let cp = c + *axis * *sigma;
        cw[i + 1] = cp;
    }

    cw
}

/// Whether the points are flat (see [`EPNP_MIN_THICKNESS`]). False when a point is not finite.
pub(super) fn is_flat(points_world: &[Vec3AF32]) -> bool {
    let (_, covariance) = centroid_and_covariance::<Mat3AF32>(points_world);
    let limit = EPNP_MIN_THICKNESS.powi(2);
    // With eigenvalues a >= b >= c, c / a = det / a²b >= 27/4 det / (a + b + c)³. That settles
    // most thick points without the eigenvalues.
    let may_be_flat = 6.75 * covariance.determinant() <= limit * covariance.trace().powi(3);
    may_be_flat && {
        let eigenvalues = covariance.symmetric_eigenvalues();
        eigenvalues.min() <= limit * eigenvalues.max()
    }
}

/// Prepare the mapping from world points to barycentric weights.
fn barycentric_weights(cw: &[Vec3AF32; 4], eps: f32) -> impl Fn(Vec3AF32) -> [f32; 4] + use<> {
    // Build B = [C1 - C0, C2 - C0, C3 - C0].
    // Keep the linear algebra here on Mat3F32 for simplicity (svd3 and friends are Mat3F32-based).
    let c0 = Vec3F32::new(cw[0].x, cw[0].y, cw[0].z);
    let d1 = Vec3F32::new(cw[1].x - cw[0].x, cw[1].y - cw[0].y, cw[1].z - cw[0].z);
    let d2 = Vec3F32::new(cw[2].x - cw[0].x, cw[2].y - cw[0].y, cw[2].z - cw[0].z);
    let d3 = Vec3F32::new(cw[3].x - cw[0].x, cw[3].y - cw[0].y, cw[3].z - cw[0].z);

    let b = Mat3F32::from_cols(d1, d2, d3);

    // Invert or pseudo-invert B.
    let b_inv = if b.determinant().abs() > eps {
        // Safe to invert.
        b.inverse()
    } else {
        // Moore–Penrose pseudo-inverse: B⁺ = V Σ⁺ Uᵀ
        let svd = svd3_f32(&b);
        let u = *svd.u();
        let v_mat = *svd.v();
        let s_mat = *svd.s();
        let s_x = s_mat.x_axis();
        let s_y = s_mat.y_axis();
        let s_z = s_mat.z_axis();
        let s_diag = [s_x.x, s_y.y, s_z.z];
        let inv_diag = Vec3F32::new(
            if s_diag[0].abs() > eps {
                1.0 / s_diag[0]
            } else {
                0.0
            },
            if s_diag[1].abs() > eps {
                1.0 / s_diag[1]
            } else {
                0.0
            },
            if s_diag[2].abs() > eps {
                1.0 / s_diag[2]
            } else {
                0.0
            },
        );
        let sigma_inv = Mat3F32::from_diagonal(inv_diag);
        v_mat * sigma_inv * u.transpose()
    };

    move |p| {
        let diff = Vec3F32::new(p.x - c0.x, p.y - c0.y, p.z - c0.z);
        let lamb = b_inv * diff;
        [1.0 - (lamb.x + lamb.y + lamb.z), lamb.x, lamb.y, lamb.z]
    }
}

/// Accumulate the lower triangle of MᵀM without storing EPnP's 2N × 12 design matrix.
fn normal_matrix(
    correspondences: impl Iterator<Item = ([f32; 4], Vec2F32)>,
    k: &Mat3AF32,
) -> SMatrix<f64, 12, 12> {
    // Each projection equation has eight nonzero entries. The x and y
    // equations share the depth columns but never touch each other's axes.
    const X_COLS: [usize; 8] = [0, 2, 3, 5, 6, 8, 9, 11];
    const Y_COLS: [usize; 8] = [1, 2, 4, 5, 7, 8, 10, 11];
    let fu = k.x_axis().x;
    let fv = k.y_axis().y;
    let uc = k.z_axis().x;
    let vc = k.z_axis().y;
    let mut mtm = SMatrix::zeros();
    for (alpha, uv) in correspondences {
        let du = uc - uv.x;
        let dv = vc - uv.y;
        let mut x = [0.0; 8];
        let mut y = [0.0; 8];
        for (i, a) in alpha.into_iter().enumerate() {
            x[2 * i] = a * fu;
            x[2 * i + 1] = a * du;
            y[2 * i] = a * fv;
            y[2 * i + 1] = a * dv;
        }
        for j in 0..8 {
            for i in j..8 {
                mtm[(X_COLS[i], X_COLS[j])] += f64::from(x[i]) * f64::from(x[j]);
                mtm[(Y_COLS[i], Y_COLS[j])] += f64::from(y[i]) * f64::from(y[j]);
            }
        }
    }
    mtm
}

/// Differences of the four null-space vectors' control points for each pair.
fn control_pair_diffs(null4: &SMatrix<f32, 12, 4>) -> [[Vec3AF32; 4]; 6] {
    CP_PAIRS.map(|(i, j)| {
        core::array::from_fn(|k| {
            let col = null4.column(k);
            Vec3AF32::new(
                col[3 * i] - col[3 * j],
                col[3 * i + 1] - col[3 * j + 1],
                col[3 * i + 2] - col[3 * j + 2],
            )
        })
    })
}

/// Build EPnP's 6×10 distance-constraint matrix from the null-space
/// differences of each control-point pair.
fn build_l6x10(pair_diffs: &[[Vec3AF32; 4]; 6]) -> [[f32; 10]; 6] {
    pair_diffs.map(|[a, b, c, d]| {
        [
            a.dot(a),
            2.0 * a.dot(b),
            b.dot(b),
            2.0 * a.dot(c),
            2.0 * b.dot(c),
            c.dot(c),
            2.0 * a.dot(d),
            2.0 * b.dot(d),
            2.0 * c.dot(d),
            d.dot(d),
        ]
    })
}

/// Pick the columns of the distance system for one beta approximation.
fn l_submatrix<const K: usize>(l: &[[f32; 10]; 6], cols: [usize; K]) -> SMatrix<f32, 6, K> {
    SMatrix::from_fn(|r, c| l[r][cols[c]])
}

/// Decode the beta approximation from its least-squares solution.
fn betas_from_solution<const K: usize>(sol: Result<SVector<f32, K>, &str>) -> Option<[f32; 4]> {
    let x = sol.ok()?;
    match K {
        4 => {
            let b0 = x[0].abs().sqrt();
            let sign = if x[0] < 0.0 { -1.0 } else { 1.0 };
            Some([
                b0 * sign,
                (x[1] / b0) * sign,
                (x[2] / b0) * sign,
                (x[3] / b0) * sign,
            ])
        }
        3 | 5 => {
            // x starts with [B11, B12, B22] (OpenCV find_betas_approx_2 and _3).
            let negative = x[0] < 0.0;
            let b0 = if negative {
                (-x[0]).sqrt()
            } else {
                x[0].sqrt()
            };
            let b1 = if negative {
                if x[2] > 0.0 {
                    0.0
                } else {
                    (-x[2]).sqrt()
                }
            } else if x[2] < 0.0 {
                0.0
            } else {
                x[2].sqrt()
            };
            let b2 = if K == 5 { x[3] / b0 } else { 0.0 };
            Some([if x[1] < 0.0 { -b0 } else { b0 }, b1, b2, 0.0])
        }
        _ => None,
    }
}

const CP_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// Compute the six squared distances (ρ vector) between the 4 control points.
fn rho_ctrlpts(cw: &[Vec3AF32; 4]) -> [f32; 6] {
    CP_PAIRS.map(|(i, j)| {
        let dx = cw[i].x - cw[j].x;
        let dy = cw[i].y - cw[j].y;
        let dz = cw[i].z - cw[j].z;
        dx.mul_add(dx, dy.mul_add(dy, dz * dz))
    })
}

/// Refine the control-point distance constraints with damped Gauss–Newton.
fn gauss_newton(
    beta_init: [f32; 4],
    null4: &SMatrix<f32, 12, 4>,
    pair_diffs: &[[Vec3AF32; 4]; 6],
    rho: &SVector<f32, 6>,
) -> [f32; 4] {
    const ITERATIONS: usize = 6;
    const DAMPING: f32 = 1e-9;
    const STEP_TOL: f32 = 1e-8;

    let mut bet = Vector4::from(beta_init);
    for _ in 0..ITERATIONS {
        // Compute each control point once, not once for every pair it belongs to.
        let cc = camera_control_points(null4, &bet);
        let diffs = CP_PAIRS.map(|(i, j)| cc[i] - cc[j]);
        let residual = SVector::<f32, 6>::from_fn(|r, _| diffs[r].dot(diffs[r]) - rho[r]);
        let jac = SMatrix::<f32, 6, 4>::from_fn(|r, k| 2.0 * pair_diffs[r][k].dot(diffs[r]));
        let mut normal = jac.tr_mul(&jac);
        for i in 0..4 {
            normal[(i, i)] += DAMPING;
        }
        let Some(delta) = normal.lu().solve(&jac.tr_mul(&residual)) else {
            break;
        };
        bet -= delta;
        if delta.norm() < STEP_TOL {
            break;
        }
    }
    bet.into()
}

#[cfg(test)]
mod solve_epnp_tests {
    use super::*;
    use approx::assert_relative_eq;
    use nalgebra::DMatrix;

    #[test]
    fn streaming_normal_matrix_matches_dense_design() {
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 760.0, 0.0, 611.0, 457.0, 1.0]);
        let alphas = [
            [0.1, -0.5, 0.6, 0.8],
            [0.4, 0.2, 0.1, 0.3],
            [0.25, 0.5, 0.75, -0.5],
            [-0.5, 0.0, 0.75, 0.75],
            [0.25, 0.25, 0.25, 0.25],
        ];
        let pixels = [
            Vec2F32::new(602.0, 501.0),
            Vec2F32::new(307.0, 180.0),
            Vec2F32::new(460.0, 711.0),
            Vec2F32::new(712.0, 199.0),
            Vec2F32::new(538.0, 581.0),
        ];
        let actual = normal_matrix(alphas.into_iter().zip(pixels), &k);
        let mut design = DMatrix::zeros(2 * alphas.len(), 12);
        for (i, (alpha, pixel)) in alphas.into_iter().zip(pixels).enumerate() {
            for (j, a) in alpha.into_iter().enumerate() {
                design[(2 * i, 3 * j)] = f64::from(a * 800.0);
                design[(2 * i, 3 * j + 2)] = f64::from(a * (611.0 - pixel.x));
                design[(2 * i + 1, 3 * j + 1)] = f64::from(a * 760.0);
                design[(2 * i + 1, 3 * j + 2)] = f64::from(a * (457.0 - pixel.y));
            }
        }
        let expected = design.tr_mul(&design);
        for j in 0..12 {
            for i in j..12 {
                assert_relative_eq!(
                    actual[(i, j)],
                    expected[(i, j)],
                    epsilon = 1e-9,
                    max_relative = 1e-12
                );
            }
        }
    }

    #[test]
    fn gauss_newton_recovers_control_point_scale() {
        let control = [
            Vec3AF32::ZERO,
            Vec3AF32::new(1.0, 0.3, 0.2),
            Vec3AF32::new(0.0, 2.0, 0.5),
            Vec3AF32::new(-0.2, 0.5, 1.0),
        ];
        // Only beta[0] affects the pair distances; the true scale is 2.
        let basis = SMatrix::<f32, 12, 4>::from_fn(|r, c| {
            if c == 0 {
                control[r / 3].to_array()[r % 3]
            } else {
                0.0
            }
        });
        let rho = SVector::from(rho_ctrlpts(&control.map(|p| p * 2.0)));
        let beta = gauss_newton(
            [1.0, 0.0, 0.0, 0.0],
            &basis,
            &control_pair_diffs(&basis),
            &rho,
        );
        assert_relative_eq!(beta[0], 2.0, epsilon = 1e-6);
        assert_eq!(beta[1..], [0.0; 3]);
    }

    /// 6 noise-free world points spanning ~1 m, centred at ~5 m depth, focal length 600 px.
    /// Plain EPnP (no LM) must fit them exactly; before kornia-rs#1181 it was ~15 px off even
    /// with LM, which the module docs blamed on the long-range regime.
    #[test]
    fn epnp_long_range_scene_is_exact() {
        let fx = 600.0_f32;
        let fy = 600.0_f32;
        let cx = 320.0_f32;
        let cy = 240.0_f32;
        let k = Mat3AF32::from_cols(
            Vec3AF32::new(fx, 0.0, 0.0),
            Vec3AF32::new(0.0, fy, 0.0),
            Vec3AF32::new(cx, cy, 1.0),
        );
        // 1 m object centred at ~5 m depth.
        let world = [
            Vec3AF32::new(-0.4, -0.3, 5.0),
            Vec3AF32::new(0.3, -0.2, 4.5),
            Vec3AF32::new(-0.2, 0.4, 6.0),
            Vec3AF32::new(0.5, 0.3, 5.5),
            Vec3AF32::new(-0.1, -0.5, 4.8),
            Vec3AF32::new(0.2, 0.1, 5.2),
        ];
        // Perfect projection at (R = small Y rot, t = small).
        let angle = 0.05_f32;
        let r = [
            [angle.cos(), 0.0, -angle.sin()],
            [0.0, 1.0, 0.0],
            [angle.sin(), 0.0, angle.cos()],
        ];
        let t = [0.1_f32, -0.05, 0.2];
        let image: Vec<Vec2F32> = world
            .iter()
            .map(|p| {
                let pc = [
                    r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z + t[0],
                    r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z + t[1],
                    r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z + t[2],
                ];
                Vec2F32::new(fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy)
            })
            .collect();

        let params = EPnPParams {
            refine_lm: None,
            ..Default::default()
        };
        let result =
            solve_epnp(&world, &image, &k, None, &params).expect("solver returned an error");
        let rmse = result.reproj_rmse.unwrap_or(f32::INFINITY);
        assert!(
            rmse < 1e-2,
            "EPnP reprojection RMSE {rmse} px on noise-free points"
        );
        let tr = result.translation;
        assert_relative_eq!(tr.x, t[0], epsilon = 1e-3);
        assert_relative_eq!(tr.y, t[1], epsilon = 1e-3);
        assert_relative_eq!(tr.z, t[2], epsilon = 1e-3);
    }

    /// Noise-free points give the exact pose for 5 to 8 points (kornia-rs#1181: `build_l6x10`
    /// and `pose_from_betas` used the null-space columns in opposite orders).
    #[test]
    fn epnp_is_exact_on_noise_free_points() -> Result<(), PnPError> {
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
        let rvec = Vec3AF32::new(0.3, -0.2, 0.1);
        let r = SO3F32::exp(rvec).matrix();
        let t = Vec3AF32::new(0.2, -0.1, 5.0);
        let world = [
            Vec3AF32::new(-1.0, -0.8, -0.5),
            Vec3AF32::new(0.9, -0.7, 0.3),
            Vec3AF32::new(-0.6, 0.9, 0.8),
            Vec3AF32::new(0.7, 0.6, -0.9),
            Vec3AF32::new(0.1, -0.2, 1.0),
            Vec3AF32::new(-0.9, 0.2, -0.2),
            Vec3AF32::new(0.4, 0.8, 0.1),
            Vec3AF32::new(0.2, -0.9, -0.7),
        ];
        let image: Vec<Vec2F32> = world
            .iter()
            .map(|&p| {
                let c = r * p + t;
                Vec2F32::new(800.0 * c.x / c.z + 640.0, 800.0 * c.y / c.z + 480.0)
            })
            .collect();
        let params = EPnPParams {
            refine_lm: None,
            ..Default::default()
        };

        for n in 5..=world.len() {
            let result = solve_epnp(&world[..n], &image[..n], &k, None, &params)?;
            let rmse = result.reproj_rmse.unwrap_or(f32::INFINITY);
            assert!(rmse < 1e-2, "{n} points: reprojection RMSE {rmse} px");
            assert!((result.translation - t).length() < 1e-3, "{n} points");
            assert!((result.rvec - rvec).length() < 1e-3, "{n} points");
        }
        Ok(())
    }

    #[test]
    fn epnp_four_point_pose_from_ray_depths() -> Result<(), PnPError> {
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0]);
        let rvec = Vec3AF32::new(0.26, -0.21, 0.1);
        let r = SO3F32::exp(rvec).matrix();
        let t = Vec3AF32::new(0.02, -0.01, 6.0);
        let world = [
            Vec3AF32::new(-0.35950935, -0.30840933, -0.9685267),
            Vec3AF32::new(-0.0016657114, 0.2856747, 0.93842316),
            Vec3AF32::new(0.097358465, 0.98594785, -0.2259407),
            Vec3AF32::new(0.94938755, 0.8352573, -0.062097788),
        ];
        let image = world.map(|p| {
            let pc = r * p + t;
            Vec2F32::new(800.0 * pc.x / pc.z + 640.0, 780.0 * pc.y / pc.z + 480.0)
        });
        let params = EPnPParams::default();
        let result = solve_epnp(&world, &image, &k, None, &params)?;
        assert!(result.reproj_rmse.is_some_and(|rmse| rmse < 0.01));
        assert!((result.translation - t).length() < 0.001);
        assert!((result.rvec - rvec).length() < 0.001);
        Ok(())
    }

    #[test]
    fn four_point_depth_basis_skips_flat_samples_at_different_scales_and_orders() {
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0]);
        let image = [
            Vec2F32::new(600.0, 450.0),
            Vec2F32::new(680.0, 460.0),
            Vec2F32::new(630.0, 520.0),
            Vec2F32::new(675.0, 540.0),
        ];
        let r = SO3F32::exp(Vec3AF32::new(0.26, -0.21, 0.1)).matrix();
        for scale in [0.01, 1000.0] {
            for height in [0.0, 1e-6, 2e-4] {
                let world = [
                    Vec3AF32::ZERO,
                    Vec3AF32::new(1.0, 0.0, 0.0),
                    Vec3AF32::new(0.0, 1.0, 0.0),
                    Vec3AF32::new(0.9, 0.8, height),
                ]
                .map(|p| r * (p * scale));
                for order in [[0, 1, 2, 3], [1, 0, 2, 3]] {
                    let world = order.map(|idx| world[idx]);
                    let image = order.map(|idx| image[idx]);
                    let cw = select_control_points(&world);
                    let weights = barycentric_weights(&cw, NumericTol::default().eps);
                    assert!(four_point_basis(&world, &image, &k, weights).is_none());
                }
            }
        }
    }

    #[test]
    fn epnp_fits_noisy_nearly_planar_points() -> Result<(), PnPError> {
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0]);
        let rvec = Vec3AF32::new(0.26, -0.21, 0.1);
        let r = SO3F32::exp(rvec).matrix();
        let t = Vec3AF32::new(0.02, -0.01, 6.0);
        // The depth span is 4 cm, against ~2 m in the plane.
        let world = [
            Vec3AF32::new(-1.0, -0.8, -0.015),
            Vec3AF32::new(0.9, -0.7, 0.009),
            Vec3AF32::new(-0.6, 0.9, 0.024),
            Vec3AF32::new(0.7, 0.6, -0.018),
            Vec3AF32::new(0.1, -0.2, 0.01),
            Vec3AF32::new(-0.9, 0.2, -0.006),
        ];
        let noise = [
            (0.03, -0.04),
            (-0.08, 0.05),
            (0.06, 0.07),
            (-0.02, -0.09),
            (0.02, 0.08),
            (0.04, -0.03),
        ];
        let image: [_; 6] = std::array::from_fn(|i| {
            let pc = r * world[i] + t;
            Vec2F32::new(
                800.0 * pc.x / pc.z + 640.0 + noise[i].0,
                780.0 * pc.y / pc.z + 480.0 + noise[i].1,
            )
        });

        let result = solve_epnp(&world, &image, &k, None, &EPnPParams::default())?;
        let rmse = result.reproj_rmse.unwrap_or(f32::INFINITY);
        assert!(rmse < 0.15, "near-planar reprojection RMSE {rmse} px");
        assert!((result.translation - t).length() < 0.02);
        assert!((result.rvec - rvec).length() < 0.02);
        Ok(())
    }

    #[test]
    fn epnp_fits_small_object_at_long_range() -> Result<(), PnPError> {
        let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0]);
        let rvec = Vec3AF32::new(0.26, -0.21, 0.1);
        let r = SO3F32::exp(rvec).matrix();
        let t = Vec3AF32::new(0.02, -0.01, 6.0);
        // A roughly 4 cm object at 6 m. Accumulating and diagonalizing MᵀM
        // in f32 moves this thin null space enough to miss the pose.
        let world = [
            Vec3AF32::new(0.02147017, 0.011_539_5, 0.02726244),
            Vec3AF32::new(0.01239722, 0.02569041, -0.00671976),
            Vec3AF32::new(0.01429265, -0.01802947, 0.00274402),
            Vec3AF32::new(0.00526627, 0.01722716, 0.00290346),
            Vec3AF32::new(-0.01935274, -0.012_935_3, 0.00681037),
            Vec3AF32::new(-0.00320319, 0.01959811, -0.00987162),
        ];
        let noise = [
            (-0.0475329, -0.0076037),
            (-0.0169243, -0.0101097),
            (0.0486782, -0.0100821),
            (0.0435476, 0.0321274),
            (-0.0369180, 0.0344227),
            (-0.0269313, 0.0014763),
        ];
        let image: [_; 6] = std::array::from_fn(|i| {
            let pc = r * world[i] + t;
            Vec2F32::new(
                800.0 * pc.x / pc.z + 640.0 + noise[i].0,
                780.0 * pc.y / pc.z + 480.0 + noise[i].1,
            )
        });

        let result = solve_epnp(&world, &image, &k, None, &EPnPParams::default())?;
        let rmse = result.reproj_rmse.unwrap_or(f32::INFINITY);
        assert!(rmse < 0.1, "long-range reprojection RMSE {rmse} px");
        assert!((result.translation - t).length() < 0.1);
        assert!((result.rvec - rvec).length() < 0.08);
        Ok(())
    }

    /// The 3-column guess solves for [B11, B12, B22] and must put sqrt(B22) into beta[1].
    #[test]
    fn two_beta_guess_fills_beta_0_and_1() {
        // beta = (2, 0.5): B11 = 4, B12 = 1, B22 = 0.25.
        let mut l = [[0.0f32; 10]; 6];
        let rows = [
            [1.0, 0.5, 2.0],
            [0.3, 1.0, -1.0],
            [2.0, -0.4, 0.5],
            [-1.0, 0.2, 1.5],
            [0.7, 1.3, 0.1],
            [0.4, -0.8, -0.6],
        ];
        let mut rho = SVector::<f32, 6>::zeros();
        for (i, r) in rows.iter().enumerate() {
            l[i][..3].copy_from_slice(r);
            rho[i] = 4.0 * r[0] + r[1] + 0.25 * r[2];
        }
        let sol = SVD::new_unordered(l_submatrix(&l, [0, 1, 2]), true, true)
            .solve(&rho, EPnPParams::default().tol.svd);
        let beta = betas_from_solution(sol);
        let beta = beta.unwrap_or([f32::NAN; 4]);
        for (got, want) in beta.iter().zip([2.0, 0.5, 0.0, 0.0]) {
            assert_relative_eq!(*got, want, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_solve_epnp() -> Result<(), PnPError> {
        // Hardcoded noise-free test data (pose given at the asserts below)
        let points_world: [Vec3AF32; 6] = [
            Vec3AF32::new(0.0315, 0.03333, -0.10409),
            Vec3AF32::new(-0.0315, 0.03333, -0.10409),
            Vec3AF32::new(0.0, -0.00102, -0.12977),
            Vec3AF32::new(0.02646, -0.03167, -0.1053),
            Vec3AF32::new(-0.02646, -0.031667, -0.1053),
            Vec3AF32::new(0.0, 0.04515, -0.11033),
        ];

        // Image points (uv)
        let points_image: [Vec2F32; 6] = [
            Vec2F32::new(722.96466, 502.0828),
            Vec2F32::new(669.88837, 498.61877),
            Vec2F32::new(707.0025, 478.48975),
            Vec2F32::new(728.05634, 447.56918),
            Vec2F32::new(682.6069, 443.91776),
            Vec2F32::new(696.4414, 511.96442),
        ];

        let k = Mat3AF32::from_cols(
            Vec3AF32::new(800.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 800.0, 0.0),
            Vec3AF32::new(640.0, 480.0, 1.0),
        );

        let cw = select_control_points(&points_world);

        let alphas = points_world.map(barycentric_weights(&cw, EPnPParams::default().tol.eps));

        for (p, alpha) in points_world.iter().zip(alphas.iter()) {
            let mut recon = Vec3AF32::ZERO;
            for j in 0..4 {
                recon += cw[j] * alpha[j];
            }
            for k in 0..3 {
                assert_relative_eq!(recon.to_array()[k], p.to_array()[k], epsilon = 1e-6);
            }

            assert_relative_eq!(alpha.iter().sum::<f32>(), 1.0, epsilon = 1e-6);
        }

        let result = EPnP::solve(
            &points_world,
            &points_image,
            &k,
            None,
            &EPnPParams::default(),
        )?;
        let t = result.translation;
        let rvec = result.rvec;

        // The points were projected from rvec = (0.3, -0.2, 0.1), t = (0.05, -0.04, 1.0).
        assert_relative_eq!(t.x, 0.05, epsilon = 1e-3);
        assert_relative_eq!(t.y, -0.04, epsilon = 1e-3);
        assert_relative_eq!(t.z, 1.0, epsilon = 1e-3);

        assert_relative_eq!(rvec.x, 0.3, epsilon = 1e-3);
        assert_relative_eq!(rvec.y, -0.2, epsilon = 1e-3);
        assert_relative_eq!(rvec.z, 0.1, epsilon = 1e-3);

        let rmse = result.reproj_rmse.unwrap_or(f32::INFINITY);
        assert!(rmse < 1e-2, "EPnP reprojection RMSE {rmse} px");
        Ok(())
    }
}
