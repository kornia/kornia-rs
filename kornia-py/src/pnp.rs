//! `kornia_rs.k3d.solve_pnp_ransac` and `kornia_rs.k3d.solve_pnp_ransac_normalized`.
//!
//! Thin bindings over [`kornia_3d::pnp::solve_pnp_ransac`] and
//! [`kornia_3d::pnp::solve_pnp_ransac_normalized`]: same engine, same minimal
//! solvers (4-point EPnP / 3-point AP3P or P3P), same adaptive without-replacement
//! cap, optional LO, and incumbent-based LM polish.

use kornia_3d::pnp::{
    solve_pnp_ransac, solve_pnp_ransac_guided, solve_pnp_ransac_normalized,
    solve_pnp_ransac_normalized_guided, PnPMethod, PnPRansacError, PnPRansacResult,
    RansacParams as PnpRansacParams,
};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::pyutils::{mask_to_py, read_rows, require_valid_confidence, unpack_mat3};
use crate::sampling::{owned_guidance, PyRansacStats, PySampling, RansacFailureError};

/// A PnP error as a Python exception on the guided path: a fit that ran and
/// kept too few inliers is a `RansacFailureError`.
fn map_guided_pnp_error(err: PnPRansacError, fn_name: &str, method: PnPSolverMethod) -> PyErr {
    if matches!(err, PnPRansacError::InsufficientInliers { .. }) {
        let message = no_model_message(fn_name, method);
        return RansacFailureError::new_err(message);
    }
    map_pnp_error(err, fn_name, method)
}

/// `(R, t, inlier_mask, inlier_count)`, plus a `RansacStats` with
/// `return_stats`.
fn pack_pnp_any(py: Python<'_>, res: PnPRansacResult, return_stats: bool) -> PyResult<Py<PyAny>> {
    let stats = PyRansacStats::new(res.num_iterations, res.termination_reason);
    let (r, t, mask, count) = pack_pnp_result(py, res)?;
    Ok(if return_stats {
        (r, t, mask, count, Py::new(py, stats)?)
            .into_pyobject(py)?
            .into_any()
            .unbind()
    } else {
        (r, t, mask, count).into_pyobject(py)?.into_any().unbind()
    })
}

/// Defines the underlying algebraic kernel used by the PnP RANSAC estimator.
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PnPSolverMethod {
    /// Efficient Perspective-n-Point (requires N >= 4).
    EPnP = 0,
    /// Algebraic Perspective-3-Point (requires N >= 3).
    AP3P = 1,
    /// Perspective-3-Point of Ding et al., CVPR 2023 (requires N >= 3): the
    /// poses of `AP3P` on well-posed samples, plus the roots its quartic
    /// misses on real ones.
    P3P = 2,
}

impl PnPSolverMethod {
    /// The method's name as Python shows it.
    fn as_str(self) -> &'static str {
        match self {
            Self::EPnP => "EPnP",
            Self::AP3P => "AP3P",
            Self::P3P => "P3P",
        }
    }

    /// The Rust kernel this method selects.
    fn to_pnp_method(self) -> PnPMethod {
        match self {
            Self::EPnP => PnPMethod::EPnPDefault,
            Self::AP3P => PnPMethod::AP3PDefault,
            Self::P3P => PnPMethod::P3P,
        }
    }
}

/// Validate and copy `(N, 3)` world points and `(N, 2)` image points
/// (C-contiguous or aligned strided) into kornia-algebra f32 slices.
fn unpack_pnp_points(
    world: &Bound<'_, PyArray2<f64>>,
    image: &Bound<'_, PyArray2<f64>>,
) -> PyResult<(Vec<Vec3AF32>, Vec<Vec2F32>)> {
    let world_rows = read_rows::<3>(world, "world")?;
    let image_rows = read_rows::<2>(image, "image")?;
    if world_rows.len() != image_rows.len() {
        return Err(PyValueError::new_err(
            "world and image must have matching N",
        ));
    }
    let world_pts = world_rows
        .iter()
        .map(|&[x, y, z]| Vec3AF32::new(x as f32, y as f32, z as f32))
        .collect();
    let image_pts = image_rows
        .iter()
        .map(|&[u, v]| Vec2F32::new(u as f32, v as f32))
        .collect();
    Ok((world_pts, image_pts))
}

/// Validate and copy a `(3, 3)` float64 intrinsics matrix into a `Mat3AF32`.
fn unpack_k_f32(k: &Bound<'_, PyArray2<f64>>) -> PyResult<Mat3AF32> {
    let cols = unpack_mat3(k)?.to_cols_array();
    Ok(Mat3AF32::from_cols_array(&cols.map(|v| v as f32)))
}

/// Validate RANSAC options and construct [`PnpRansacParams`].
fn build_pnp_params(
    threshold: f64,
    max_iterations: usize,
    confidence: f64,
    lo_every: u32,
    seed: Option<u64>,
    refit: bool,
    auto_refit: bool,
) -> PyResult<PnpRansacParams> {
    require_valid_confidence(confidence)?;
    Ok(PnpRansacParams {
        max_iterations,
        threshold,
        confidence,
        random_seed: seed,
        refit,
        auto_refit,
        lo_every,
    })
}

fn no_model_message(fn_name: &str, method: PnPSolverMethod) -> String {
    format!(
        "{fn_name} ({}): no model recovered (check threshold + iter budget)",
        method.as_str()
    )
}

/// Map [`PnPRansacError`] to a descriptive Python `ValueError`.
fn map_pnp_error(err: PnPRansacError, fn_name: &str, method: PnPSolverMethod) -> PyErr {
    match err {
        PnPRansacError::InsufficientInliers { .. } => {
            PyValueError::new_err(no_model_message(fn_name, method))
        }
        other => PyValueError::new_err(format!("{fn_name} ({}): {other}", method.as_str())),
    }
}

/// Pack a [`PnPRansacResult`] into `(R, t, inlier_mask, inlier_count)`.
#[allow(clippy::type_complexity)]
fn pack_pnp_result<'py>(
    py: Python<'py>,
    res: PnPRansacResult,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    usize,
)> {
    // Row-major repack of column-major Mat3AF32: row i = (col0[i], col1[i], col2[i]).
    let r_arr = res.pose.rotation.to_cols_array();
    let r_rmaj: Vec<f64> = vec![
        r_arr[0] as f64,
        r_arr[3] as f64,
        r_arr[6] as f64,
        r_arr[1] as f64,
        r_arr[4] as f64,
        r_arr[7] as f64,
        r_arr[2] as f64,
        r_arr[5] as f64,
        r_arr[8] as f64,
    ];
    let r_py = numpy::PyArray::from_vec(py, r_rmaj).reshape([3usize, 3])?;
    let t_py = [
        res.pose.translation.x as f64,
        res.pose.translation.y as f64,
        res.pose.translation.z as f64,
    ]
    .to_pyarray(py);
    let mask_py = mask_to_py(py, &res.inlier_mask);
    let inlier_count = res.inliers.len();
    Ok((r_py, t_py, mask_py, inlier_count))
}

/// `cv2.solvePnPRansac` analog. Recovers `(R, t)` from 3D-2D correspondences.
///
/// Args:
///     world: `(N, 3)` float64 world points.
///     image: `(N, 2)` float64 pixel observations (same length as world).
///     k: `(3, 3)` float64 row-major pinhole intrinsics.
///     method: `PnPSolverMethod` to use (`P3P`, `AP3P` or `EPnP`). Default is
///         `P3P` (Ding et al., CVPR 2023): on the EPOS and PoseBench records
///         of the #1463 RANSAC frontier it matches `AP3P`'s pose mAA in up to
///         1.7 % less time, and it also finds the minimal poses `AP3P`'s
///         quartic misses. Both are 2–9× faster than `EPnP` on EPOS LM-O,
///         T-LESS and YCB-V within ±0.01 pose mAA (`EPnP` is 0.009 more
///         accurate on LM-O). `P3P` and `AP3P` need at least 3
///         correspondences (`EPnP` 4); with exactly 3 they return one of
///         their up to four exact poses.
///     threshold: reprojection-error threshold in pixels, inclusive (default 4.0).
///     max_iterations: RANSAC iteration cap (default 1000).
///     confidence: target probability of an all-inlier sample, finite and
///         strictly between 0 and 1 (default 0.9999).
///     lo_every: also refit the best pose after every `lo_every` minimal poses
///         that replace it; 0 disables this periodic refit (default 0). It
///         does not disable LO-RANSAC, which `refit` controls.
///     seed: RNG seed for deterministic runs (default `0`). Pass `None` to draw
///         a random seed from the OS RNG.
///     auto_refit: With refit enabled, select refinement by max_iterations
///         (default False). Pinhole AP3P and P3P take two Huber steps with reselection on up to
///         128, 256 or 512 matches through 25, 100 or 250 draws. EPnP is unchanged.
///         Larger budgets keep full refinement. Latency can jump at cutoffs.
///     refit: LO-RANSAC, and a final refit (default `True`). During
///         sampling, from draw `min(25, max_iterations)` on, every minimal
///         pose that beats all earlier minimal poses is refined by Huber
///         Levenberg-Marquardt on at most 128 correspondences within 1.5
///         thresholds of it. After sampling, the winner is polished once by
///         Huber Levenberg-Marquardt on the correspondences within 1.5
///         thresholds of it and returned unless it keeps fewer than 4
///         inliers (or the minimum support).
///     sampling: `Sampling` that draws the minimal samples (default `None`:
///         uniform). PROSAC needs `scores`; it ranks only the sampleable
///         correspondences.
///     scores: `(N,)` float64 per-correspondence match quality, for samplers
///         that rank (default `None`).
///     higher_is_better: orientation of `scores`, required with them.
///     return_stats: also return a `RansacStats` (default
///         `False`).
///
/// Returns:
///     With `return_stats=True`, the tuple below plus a `RansacStats`.
///     `(R, t, inlier_mask, inlier_count)` where:
///     * `R` — `(3, 3)` float64 row-major rotation (world → camera).
///     * `t` — `(3,)` float64 translation in the camera frame.
///     * `inlier_mask` — `(N,)` uint8 per-correspondence mask (1 = inlier).
///     * `inlier_count` — total inliers (int).
///
/// Raises:
///     RansacFailureError: (a `ValueError`) when `sampling`, `scores` or
///         `return_stats` is passed and RANSAC recovers no model.
///     ValueError: on shape mismatches, invalid `threshold`/`confidence`,
///         insufficient correspondences, or when RANSAC recovers no model.
#[pyfunction(name = "solve_pnp_ransac")]
#[pyo3(
    text_signature = "(world, image, k, method=..., threshold=4.0, max_iterations=1000, confidence=0.9999, lo_every=0, seed=0, *, refit=True, auto_refit=False, sampling=None, scores=None, higher_is_better=None, return_stats=False)"
)]
#[pyo3(signature = (
    world,
    image,
    k,
    method=PnPSolverMethod::P3P,
    threshold=PnpRansacParams::DEFAULT.threshold,
    max_iterations=PnpRansacParams::DEFAULT.max_iterations,
    confidence=PnpRansacParams::DEFAULT.confidence,
    lo_every=PnpRansacParams::DEFAULT.lo_every,
    seed=PnpRansacParams::DEFAULT.random_seed,
    *,
    refit=PnpRansacParams::DEFAULT.refit,
    auto_refit=PnpRansacParams::DEFAULT.auto_refit,
    sampling=None,
    scores=None,
    higher_is_better=None,
    return_stats=false,
))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn solve_pnp_ransac_py<'py>(
    py: Python<'py>,
    world: Bound<'py, PyArray2<f64>>,
    image: Bound<'py, PyArray2<f64>>,
    k: Bound<'py, PyArray2<f64>>,
    method: PnPSolverMethod,
    threshold: f64,
    max_iterations: usize,
    confidence: f64,
    lo_every: u32,
    seed: Option<u64>,
    refit: bool,
    auto_refit: bool,
    sampling: Option<PyRef<'py, PySampling>>,
    scores: Option<PyReadonlyArray1<'py, f64>>,
    higher_is_better: Option<bool>,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let (world_pts, image_pts) = unpack_pnp_points(&world, &image)?;
    let k_mat = unpack_k_f32(&k)?;
    let params = build_pnp_params(
        threshold,
        max_iterations,
        confidence,
        lo_every,
        seed,
        refit,
        auto_refit,
    )?;
    let base = method.to_pnp_method();

    let guided = owned_guidance(
        world_pts.len(),
        sampling.as_deref(),
        scores,
        higher_is_better,
    )?;
    if guided.is_none() && !return_stats {
        let res = py
            .detach(|| solve_pnp_ransac(&world_pts, &image_pts, &k_mat, None, base, &params))
            .map_err(|e| map_pnp_error(e, "solve_pnp_ransac", method))?;
        return pack_pnp_any(py, res, false);
    }
    let guided = guided.unwrap_or_default();
    let res = py
        .detach(|| {
            solve_pnp_ransac_guided(
                &world_pts,
                &image_pts,
                &k_mat,
                None,
                base,
                &params,
                &guided.as_guidance(),
            )
        })
        .map_err(|e| map_guided_pnp_error(e, "solve_pnp_ransac", method))?;
    pack_pnp_any(py, res, return_stats)
}

/// Robust PnP RANSAC on calibrated normalized image coordinates `(x/z, y/z)`.
///
/// Equivalent to `solve_pnp_ransac` with identity intrinsics and a threshold
/// in normalized image units (default `0.01`).
///
/// Args:
///     world: `(N, 3)` float64 world points.
///     normalized_image: `(N, 2)` float64 undistorted normalized camera coordinates.
///     method: `PnPSolverMethod` to use (`P3P`, `AP3P` or `EPnP`). Default is
///         `P3P` (Ding et al., CVPR 2023): on the EPOS and PoseBench records
///         of the #1463 RANSAC frontier it matches `AP3P`'s pose mAA in up to
///         1.7 % less time, and it also finds the minimal poses `AP3P`'s
///         quartic misses. Both are 2–9× faster than `EPnP` on EPOS LM-O,
///         T-LESS and YCB-V within ±0.01 pose mAA (`EPnP` is 0.009 more
///         accurate on LM-O). `P3P` and `AP3P` need at least 3
///         correspondences (`EPnP` 4); with exactly 3 they return one of
///         their up to four exact poses.
///     threshold: reprojection-error threshold in normalized units, inclusive
///         (default 0.01).
///     max_iterations: RANSAC iteration cap (default 1000).
///     confidence: target probability of an all-inlier sample, finite and
///         strictly between 0 and 1 (default 0.9999).
///     lo_every: also refit the best pose after every `lo_every` minimal poses
///         that replace it; 0 disables this periodic refit (default 0). It
///         does not disable LO-RANSAC, which `refit` controls.
///     seed: RNG seed for deterministic runs (default `0`). Pass `None` to draw
///         a random seed from the OS RNG.
///     auto_refit: With refit enabled, select refinement by max_iterations
///         (default False). Pinhole AP3P and P3P take two Huber steps with reselection on up to
///         128, 256 or 512 matches through 25, 100 or 250 draws. EPnP is unchanged.
///         Larger budgets keep full refinement. Latency can jump at cutoffs.
///     refit: LO-RANSAC, and a final refit (default `True`). During
///         sampling, from draw `min(25, max_iterations)` on, every minimal
///         pose that beats all earlier minimal poses is refined by Huber
///         Levenberg-Marquardt on at most 128 correspondences within 1.5
///         thresholds of it. After sampling, the winner is polished once by
///         Huber Levenberg-Marquardt on the correspondences within 1.5
///         thresholds of it and returned unless it keeps fewer than 4
///         inliers (or the minimum support).
///     sampling: `Sampling` that draws the minimal samples (default `None`:
///         uniform). PROSAC needs `scores`; it ranks only the sampleable
///         correspondences.
///     scores: `(N,)` float64 per-correspondence match quality, for samplers
///         that rank (default `None`).
///     higher_is_better: orientation of `scores`, required with them.
///     return_stats: also return a `RansacStats` (default
///         `False`).
///
/// Returns:
///     With `return_stats=True`, the tuple below plus a `RansacStats`.
///     `(R, t, inlier_mask, inlier_count)` with the same shapes as
///     `solve_pnp_ransac`.
///
/// Raises:
///     RansacFailureError: (a `ValueError`) when `sampling`, `scores` or
///         `return_stats` is passed and RANSAC recovers no model.
///     ValueError: on shape mismatches, invalid `threshold`/`confidence`,
///         insufficient correspondences, or when RANSAC recovers no model.
#[pyfunction(name = "solve_pnp_ransac_normalized")]
#[pyo3(
    text_signature = "(world, normalized_image, method=..., threshold=0.01, max_iterations=1000, confidence=0.9999, lo_every=0, seed=0, *, refit=True, auto_refit=False, sampling=None, scores=None, higher_is_better=None, return_stats=False)"
)]
#[pyo3(signature = (
    world,
    normalized_image,
    method=PnPSolverMethod::P3P,
    threshold=PnpRansacParams::DEFAULT_NORMALIZED.threshold,
    max_iterations=PnpRansacParams::DEFAULT_NORMALIZED.max_iterations,
    confidence=PnpRansacParams::DEFAULT_NORMALIZED.confidence,
    lo_every=PnpRansacParams::DEFAULT_NORMALIZED.lo_every,
    seed=PnpRansacParams::DEFAULT_NORMALIZED.random_seed,
    *,
    refit=PnpRansacParams::DEFAULT_NORMALIZED.refit,
    auto_refit=PnpRansacParams::DEFAULT_NORMALIZED.auto_refit,
    sampling=None,
    scores=None,
    higher_is_better=None,
    return_stats=false,
))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn solve_pnp_ransac_normalized_py<'py>(
    py: Python<'py>,
    world: Bound<'py, PyArray2<f64>>,
    normalized_image: Bound<'py, PyArray2<f64>>,
    method: PnPSolverMethod,
    threshold: f64,
    max_iterations: usize,
    confidence: f64,
    lo_every: u32,
    seed: Option<u64>,
    refit: bool,
    auto_refit: bool,
    sampling: Option<PyRef<'py, PySampling>>,
    scores: Option<PyReadonlyArray1<'py, f64>>,
    higher_is_better: Option<bool>,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let (world_pts, image_pts) = unpack_pnp_points(&world, &normalized_image)?;
    let params = build_pnp_params(
        threshold,
        max_iterations,
        confidence,
        lo_every,
        seed,
        refit,
        auto_refit,
    )?;
    let base = method.to_pnp_method();

    let guided = owned_guidance(
        world_pts.len(),
        sampling.as_deref(),
        scores,
        higher_is_better,
    )?;
    if guided.is_none() && !return_stats {
        let res = py
            .detach(|| solve_pnp_ransac_normalized(&world_pts, &image_pts, base, &params))
            .map_err(|e| map_pnp_error(e, "solve_pnp_ransac_normalized", method))?;
        return pack_pnp_any(py, res, false);
    }
    let guided = guided.unwrap_or_default();
    let res = py
        .detach(|| {
            solve_pnp_ransac_normalized_guided(
                &world_pts,
                &image_pts,
                base,
                &params,
                &guided.as_guidance(),
            )
        })
        .map_err(|e| map_guided_pnp_error(e, "solve_pnp_ransac_normalized", method))?;
    pack_pnp_any(py, res, return_stats)
}
