//! `kornia_rs.k3d.solve_pnp_ransac` and `kornia_rs.k3d.solve_pnp_ransac_normalized`.
//!
//! Thin bindings over [`kornia_3d::pnp::solve_pnp_ransac`] and
//! [`kornia_3d::pnp::solve_pnp_ransac_normalized`]: same engine, same minimal
//! solvers (4-point EPnP / 3-point AP3P), same adaptive without-replacement
//! cap, optional SPRT, optional LO, and incumbent-based LM polish.

use kornia_3d::pnp::{
    solve_pnp_ransac, solve_pnp_ransac_normalized, EPnPParams, LMRefineParams, PnPMethod,
    PnPRansacError, PnPRansacResult, RansacParams as PnpRansacParams,
};
use kornia_3d::ransac::SPRTConfig;
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::pyutils::{mask_to_py, require_aligned, require_valid_confidence, require_valid_sprt};

/// Defines the underlying algebraic kernel used by the PnP RANSAC estimator.
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PnPSolverMethod {
    /// Efficient Perspective-n-Point (requires N >= 4).
    EPnP = 0,
    /// Algebraic Perspective-3-Point (requires N >= 3).
    AP3P = 1,
}

impl PnPSolverMethod {
    fn as_str(self) -> &'static str {
        match self {
            Self::EPnP => "EPnP",
            Self::AP3P => "AP3P",
        }
    }

    fn to_pnp_method(self) -> PnPMethod {
        match self {
            Self::EPnP => PnPMethod::EPnP(EPnPParams {
                refine_lm: Some(LMRefineParams::default()),
                ..Default::default()
            }),
            Self::AP3P => PnPMethod::AP3PDefault,
        }
    }
}

/// Validate and copy `(N, 3)` world points and `(N, 2)` image points into
/// kornia-algebra f32 slices.
fn unpack_pnp_points(
    world: &Bound<'_, PyArray2<f64>>,
    image: &Bound<'_, PyArray2<f64>>,
) -> PyResult<(Vec<Vec3AF32>, Vec<Vec2F32>)> {
    let world_shape = world.shape();
    let image_shape = image.shape();
    if world_shape.len() != 2 || world_shape[1] != 3 {
        return Err(PyValueError::new_err("world must be (N, 3) float64"));
    }
    if image_shape.len() != 2 || image_shape[1] != 2 {
        return Err(PyValueError::new_err("image must be (N, 2) float64"));
    }
    if world_shape[0] != image_shape[0] {
        return Err(PyValueError::new_err(
            "world and image must have matching N",
        ));
    }
    require_aligned(world, "world")?;
    require_aligned(image, "image")?;
    // SAFETY: read-only views copied into Vec below; element alignment was
    // checked above and ndarray honours arbitrary strides.
    let world_ro = unsafe { world.as_array() };
    let image_ro = unsafe { image.as_array() };

    let n = world_shape[0];
    let mut world_pts = Vec::with_capacity(n);
    let mut image_pts = Vec::with_capacity(n);
    for i in 0..n {
        world_pts.push(Vec3AF32::new(
            world_ro[[i, 0]] as f32,
            world_ro[[i, 1]] as f32,
            world_ro[[i, 2]] as f32,
        ));
        image_pts.push(Vec2F32::new(
            image_ro[[i, 0]] as f32,
            image_ro[[i, 1]] as f32,
        ));
    }
    Ok((world_pts, image_pts))
}

/// Validate and copy a `(3, 3)` row-major float64 intrinsics matrix into a
/// column-major `Mat3AF32`.
fn unpack_k_f32(k: &Bound<'_, PyArray2<f64>>) -> PyResult<Mat3AF32> {
    let k_shape = k.shape();
    if k_shape.len() != 2 || k_shape[0] != 3 || k_shape[1] != 3 {
        return Err(PyValueError::new_err("k must be (3, 3) float64"));
    }
    require_aligned(k, "k")?;
    // SAFETY: read-only view; element alignment checked above.
    let k_ro = unsafe { k.as_array() };
    Ok(Mat3AF32::from_cols(
        Vec3AF32::new(
            k_ro[[0, 0]] as f32,
            k_ro[[1, 0]] as f32,
            k_ro[[2, 0]] as f32,
        ),
        Vec3AF32::new(
            k_ro[[0, 1]] as f32,
            k_ro[[1, 1]] as f32,
            k_ro[[2, 1]] as f32,
        ),
        Vec3AF32::new(
            k_ro[[0, 2]] as f32,
            k_ro[[1, 2]] as f32,
            k_ro[[2, 2]] as f32,
        ),
    ))
}

/// Validate RANSAC options and construct [`PnpRansacParams`].
#[allow(clippy::too_many_arguments)]
fn build_pnp_params(
    threshold: f64,
    max_iterations: usize,
    confidence: f64,
    lo_every: u32,
    seed: Option<u64>,
    use_sprt: bool,
    sprt_epsilon: f64,
    sprt_delta: f64,
    refine: bool,
) -> PyResult<PnpRansacParams> {
    require_valid_confidence(confidence)?;
    require_valid_sprt(sprt_epsilon, sprt_delta)?;
    Ok(PnpRansacParams {
        max_iterations,
        threshold,
        confidence,
        random_seed: seed,
        refine,
        lo_every,
        sprt: if use_sprt {
            Some(SPRTConfig {
                epsilon: sprt_epsilon,
                delta: sprt_delta,
                // Plain Wald decision threshold `A = ln((1 - beta) / alpha)`
                // (`t_M == t_m`).
                t_M: 1.0,
                t_m: 1.0,
            })
        } else {
            None
        },
    })
}

/// Map [`PnPRansacError`] to a descriptive Python `ValueError`.
fn map_pnp_error(
    err: PnPRansacError,
    fn_name: &str,
    method: PnPSolverMethod,
    use_sprt: bool,
) -> PyErr {
    match err {
        PnPRansacError::InsufficientInliers { .. } => {
            let hint = if use_sprt {
                "check threshold + iter budget; with use_sprt=True, an sprt_epsilon well above \
                 the inlier ratio can reject every pose"
            } else {
                "check threshold + iter budget"
            };
            PyValueError::new_err(format!(
                "{fn_name} ({}): no model recovered ({hint})",
                method.as_str()
            ))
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
///     method: `PnPSolverMethod` to use (`EPnP` or `AP3P`). Default is `EPnP`.
///     threshold: reprojection-error threshold in pixels, inclusive (default 4.0).
///     max_iterations: RANSAC iteration cap (default 1000).
///     confidence: target probability of an all-inlier sample, finite and
///         strictly between 0 and 1 (default 0.999).
///     lo_every: frequency of local optimization passes; 0 disables LO (default 0).
///     seed: RNG seed for deterministic runs (default `0`). Pass `None` to draw
///         a random seed from the OS RNG.
///     use_sprt: enable Wald's Sequential Probability Ratio Test to reject bad
///         hypotheses early without scanning all points (default `False`).
///     sprt_epsilon: expected inlier ratio passed to SPRT when `use_sprt=True`
///         (default 0.5).
///     sprt_delta: Type I error probability for SPRT (default 0.01).
///     refine: run non-minimal EPnP refit and incumbent LM polish after sampling
///         (default `True`).
///
/// Returns:
///     `(R, t, inlier_mask, inlier_count)` where:
///     * `R` — `(3, 3)` float64 row-major rotation (world → camera).
///     * `t` — `(3,)` float64 translation in the camera frame.
///     * `inlier_mask` — `(N,)` uint8 per-correspondence mask (1 = inlier).
///     * `inlier_count` — total inliers (int).
///
/// Raises:
///     ValueError: on shape mismatches, invalid `threshold`/`confidence`/`sprt_*`,
///         insufficient correspondences, or when RANSAC recovers no model.
#[pyfunction(name = "solve_pnp_ransac")]
#[pyo3(
    text_signature = "(world, image, k, method=..., threshold=4.0, max_iterations=1000, confidence=0.999, lo_every=0, seed=0, use_sprt=False, sprt_epsilon=0.5, sprt_delta=0.01, *, refine=True)"
)]
#[pyo3(signature = (
    world,
    image,
    k,
    method=PnPSolverMethod::EPnP,
    threshold=PnpRansacParams::DEFAULT.threshold,
    max_iterations=PnpRansacParams::DEFAULT.max_iterations,
    confidence=PnpRansacParams::DEFAULT.confidence,
    lo_every=PnpRansacParams::DEFAULT.lo_every,
    seed=PnpRansacParams::DEFAULT.random_seed,
    use_sprt=false,
    sprt_epsilon=0.5,
    sprt_delta=0.01,
    *,
    refine=PnpRansacParams::DEFAULT.refine,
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
    use_sprt: bool,
    sprt_epsilon: f64,
    sprt_delta: f64,
    refine: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    usize,
)> {
    let (world_pts, image_pts) = unpack_pnp_points(&world, &image)?;
    let k_mat = unpack_k_f32(&k)?;
    let params = build_pnp_params(
        threshold,
        max_iterations,
        confidence,
        lo_every,
        seed,
        use_sprt,
        sprt_epsilon,
        sprt_delta,
        refine,
    )?;
    let base = method.to_pnp_method();

    let res = py
        .detach(|| solve_pnp_ransac(&world_pts, &image_pts, &k_mat, None, base, &params))
        .map_err(|e| map_pnp_error(e, "solve_pnp_ransac", method, use_sprt))?;
    pack_pnp_result(py, res)
}

/// Robust PnP RANSAC on calibrated normalized image coordinates `(x/z, y/z)`.
///
/// Equivalent to `solve_pnp_ransac` with identity intrinsics and a threshold
/// in normalized image units (default `0.01`).
///
/// Args:
///     world: `(N, 3)` float64 world points.
///     normalized_image: `(N, 2)` float64 undistorted normalized camera coordinates.
///     method: `PnPSolverMethod` to use (`EPnP` or `AP3P`). Default is `EPnP`.
///     threshold: reprojection-error threshold in normalized units, inclusive
///         (default 0.01).
///     max_iterations: RANSAC iteration cap (default 1000).
///     confidence: target probability of an all-inlier sample, finite and
///         strictly between 0 and 1 (default 0.999).
///     lo_every: frequency of local optimization passes; 0 disables LO (default 0).
///     seed: RNG seed for deterministic runs (default `0`). Pass `None` to draw
///         a random seed from the OS RNG.
///     use_sprt: enable Wald's SPRT (default `False`).
///     sprt_epsilon: expected inlier ratio for SPRT (default 0.5).
///     sprt_delta: Type I error probability for SPRT (default 0.01).
///     refine: run non-minimal EPnP refit and incumbent LM polish after sampling
///         (default `True`).
///
/// Returns:
///     `(R, t, inlier_mask, inlier_count)` with the same shapes as
///     `solve_pnp_ransac`.
///
/// Raises:
///     ValueError: on shape mismatches, invalid `threshold`/`confidence`/`sprt_*`,
///         insufficient correspondences, or when RANSAC recovers no model.
#[pyfunction(name = "solve_pnp_ransac_normalized")]
#[pyo3(
    text_signature = "(world, normalized_image, method=..., threshold=0.01, max_iterations=1000, confidence=0.999, lo_every=0, seed=0, use_sprt=False, sprt_epsilon=0.5, sprt_delta=0.01, *, refine=True)"
)]
#[pyo3(signature = (
    world,
    normalized_image,
    method=PnPSolverMethod::EPnP,
    threshold=PnpRansacParams::DEFAULT_NORMALIZED.threshold,
    max_iterations=PnpRansacParams::DEFAULT_NORMALIZED.max_iterations,
    confidence=PnpRansacParams::DEFAULT_NORMALIZED.confidence,
    lo_every=PnpRansacParams::DEFAULT_NORMALIZED.lo_every,
    seed=PnpRansacParams::DEFAULT_NORMALIZED.random_seed,
    use_sprt=false,
    sprt_epsilon=0.5,
    sprt_delta=0.01,
    *,
    refine=PnpRansacParams::DEFAULT_NORMALIZED.refine,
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
    use_sprt: bool,
    sprt_epsilon: f64,
    sprt_delta: f64,
    refine: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    usize,
)> {
    let (world_pts, image_pts) = unpack_pnp_points(&world, &normalized_image)?;
    let params = build_pnp_params(
        threshold,
        max_iterations,
        confidence,
        lo_every,
        seed,
        use_sprt,
        sprt_epsilon,
        sprt_delta,
        refine,
    )?;
    let base = method.to_pnp_method();

    let res = py
        .detach(|| solve_pnp_ransac_normalized(&world_pts, &image_pts, base, &params))
        .map_err(|e| map_pnp_error(e, "solve_pnp_ransac_normalized", method, use_sprt))?;
    pack_pnp_result(py, res)
}
