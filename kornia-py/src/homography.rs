//! Python bindings for two-view model estimation: `find_homography`,
//! `find_fundamental`, `find_essential`, and `find_essential_normalized`.
//!
//! Every entry point delegates to the canonical Rust two-view solvers in
//! [`kornia_3d::pose`] with shared defaults from [`kornia_3d::pose::RansacParams`].

use numpy::{PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use kornia_3d::pose::{
    fundamental_8point as fundamental_8point_fn, homography_dlt as homography_dlt_fn,
    ransac_essential_5pt as ransac_essential_5pt_fn, ransac_essential_5pt_guided,
    ransac_essential_5pt_normalized as ransac_essential_5pt_normalized_fn,
    ransac_essential_5pt_normalized_guided, ransac_fundamental as ransac_fundamental_fn,
    ransac_fundamental_8point, ransac_fundamental_8point_guided, ransac_fundamental_guided,
    ransac_homography as ransac_homography_fn, ransac_homography_guided, RansacParams,
    RansacResult, TwoViewError,
};
use kornia_algebra::Mat3F64;

use crate::pyutils::{
    mask_to_py, mat3_to_py, require_valid_confidence, unpack_mat3, unpack_point_pair, value_err,
};
use crate::sampling::{
    owned_guidance, reject_for_direct_method, OwnedGuidance, PyRansacStats, PySampling,
    RansacFailureError,
};

/// A two-view error as a Python exception on the guided path: a fit that
/// ran and recovered no model is a `RansacFailureError`.
fn guided_two_view_err(err: TwoViewError) -> PyErr {
    match err {
        TwoViewError::RansacFailure => RansacFailureError::new_err(err.to_string()),
        other => value_err(other),
    }
}

/// `(model, inlier_mask)`, plus a `RansacStats` when `stats` is given.
fn pack_two_view(
    py: Python<'_>,
    model: &Mat3F64,
    inliers: &[bool],
    stats: Option<PyRansacStats>,
) -> PyResult<Py<PyAny>> {
    let model = mat3_to_py(py, model);
    let mask = mask_to_py(py, inliers);
    Ok(match stats {
        None => (model, mask).into_pyobject(py)?.into_any().unbind(),
        Some(stats) => (model, mask, Py::new(py, stats)?)
            .into_pyobject(py)?
            .into_any()
            .unbind(),
    })
}

/// A guided run's model, mask and statistics.
fn guided_parts(res: RansacResult<Mat3F64>) -> (Mat3F64, Vec<bool>, Option<PyRansacStats>) {
    let stats = PyRansacStats::new(res.num_iterations, res.termination_reason);
    (res.model, res.inliers, Some(stats))
}

/// The guidance of a call, default (uniform) when only `return_stats` asked
/// for the guided path.
fn guidance_or_default(guided: Option<OwnedGuidance>) -> OwnedGuidance {
    guided.unwrap_or_default()
}

const METHOD_RANSAC: i32 = 8;

/// RANSAC threshold (pixels) of `find_homography` when the caller passes none
/// and `refit=False`: without the final DLT on the tight core, the 16 px of
/// `RansacParams::DEFAULT_HOMOGRAPHY` loses accuracy (#1463), so the previous
/// 4 px default applies.
const HOMOGRAPHY_THRESHOLD_WITHOUT_REFIT: f64 = 4.0;

/// Estimate a homography between two point sets — `cv2.findHomography`-style.
///
/// Args:
///     pts1: `(N, 2)` float64 source points (N ≥ 4).
///     pts2: `(N, 2)` float64 destination points (same length as pts1).
///     method: `0` for direct DLT (least-squares over all points, no outlier
///         rejection; default), `8` (alias for `cv2.RANSAC`) for RANSAC with
///         forward transfer error in pixels.
///     ransac_threshold: inlier reprojection-error threshold in pixels,
///         inclusive (RANSAC only). Default `None`: 16.0 with `refit` (Rust
///         `RansacParams::DEFAULT_HOMOGRAPHY`, tuned for LO-RANSAC and the
///         final DLT on the matches within half the threshold), 4.0 with
///         `refit=False`, which skips that DLT. An explicit value is used in
///         both modes.
///     max_iterations: RANSAC iteration cap (default 2000).
///     min_inliers: minimum inliers required for a valid RANSAC fit (default 4,
///         the minimal sample size for OpenCV parity; Rust `RansacParams::DEFAULT`
///         uses 15).
///     seed: RNG seed for deterministic RANSAC runs (default `0`). Pass `None`
///         to draw a random seed from the OS RNG.
///     confidence: target probability of an all-inlier minimal sample, finite
///         and strictly in `(0, 1)` (RANSAC only; default 0.9999).
///     auto_refit: With refit enabled, select refinement by max_iterations
///         (default False). H uses two capped DLT fits through 100 draws, then one final
///         annealed pass through 1000. Larger budgets keep full refinement. Latency can
///         jump at cutoffs.
///     refit: LO-RANSAC: refine every new best minimal model that has more
///         inliers than any model refined before with DLT refits
///         on its inliers at annealed thresholds; a refit replaces the model
///         only if it scores strictly better. Then refit the winner once by DLT
///         on the matches within half the threshold and return that homography
///         unless it keeps fewer than `min_inliers` (RANSAC only; default
///         `True`).
///     sampling: `Sampling` that draws the minimal samples (default `None`:
///         uniform). PROSAC needs `scores`.
///     scores: `(N,)` float64 per-correspondence match quality, for samplers
///         that rank (default `None`).
///     higher_is_better: orientation of `scores`, required with them: `False`
///         for an SNN ratio, `True` for a matcher confidence.
///     return_stats: also return a `RansacStats` (default
///         `False`).
///
/// Returns:
///     With `return_stats=True`, the tuple below plus a `RansacStats`.
///     `(H, inlier_mask)` where:
///     * `H` — `(3, 3)` float64 row-major homography mapping `pts1 → pts2`.
///     * `inlier_mask` — `(N,)` uint8; for `method=0` it is all-ones; for
///       RANSAC it is 1 on inliers and 0 on outliers.
///
/// Raises:
///     RansacFailureError: (a `ValueError`) when `sampling`, `scores` or
///         `return_stats` is passed and RANSAC recovers no model.
///     ValueError: on singular/insufficient input, invalid `confidence` or
///         `ransac_threshold`, unknown `method`, or RANSAC failure.
#[pyfunction(name = "find_homography")]
#[pyo3(
    text_signature = "(pts1, pts2, method=0, ransac_threshold=None, max_iterations=2000, min_inliers=4, seed=0, *, confidence=0.9999, refit=True, auto_refit=False, sampling=None, scores=None, higher_is_better=None, return_stats=False)"
)]
#[pyo3(signature = (
    pts1,
    pts2,
    method=0,
    ransac_threshold=None,
    max_iterations=RansacParams::DEFAULT_HOMOGRAPHY.max_iterations,
    min_inliers=4,
    seed=RansacParams::DEFAULT_HOMOGRAPHY.random_seed,
    *,
    confidence=RansacParams::DEFAULT_HOMOGRAPHY.confidence,
    refit=RansacParams::DEFAULT_HOMOGRAPHY.refit,
    auto_refit=RansacParams::DEFAULT_HOMOGRAPHY.auto_refit,
    sampling=None,
    scores=None,
    higher_is_better=None,
    return_stats=false,
))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn find_homography_py(
    py: Python<'_>,
    pts1: Bound<'_, PyArray2<f64>>,
    pts2: Bound<'_, PyArray2<f64>>,
    method: i32,
    ransac_threshold: Option<f64>,
    max_iterations: usize,
    min_inliers: usize,
    seed: Option<u64>,
    confidence: f64,
    refit: bool,
    auto_refit: bool,
    sampling: Option<PyRef<'_, PySampling>>,
    scores: Option<PyReadonlyArray1<'_, f64>>,
    higher_is_better: Option<bool>,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let (x1, x2) = unpack_point_pair(&pts1, &pts2)?;
    let n = x1.len();
    let guided = owned_guidance(x1.len(), sampling.as_deref(), scores, higher_is_better)?;

    let (h, inliers, stats) = match method {
        0 => {
            reject_for_direct_method("find_homography", guided.is_some(), return_stats)?;
            let h = py
                .detach(|| homography_dlt_fn(&x1, &x2))
                .map_err(value_err)?;
            (h, vec![true; n], None)
        }
        METHOD_RANSAC => {
            require_valid_confidence(confidence)?;
            let threshold = ransac_threshold.unwrap_or(if refit {
                RansacParams::DEFAULT_HOMOGRAPHY.threshold
            } else {
                HOMOGRAPHY_THRESHOLD_WITHOUT_REFIT
            });
            let params = RansacParams {
                max_iterations,
                threshold,
                min_inliers,
                random_seed: seed,
                confidence,
                refit,
                auto_refit,
            };
            if guided.is_none() && !return_stats {
                let res = py
                    .detach(|| ransac_homography_fn(&x1, &x2, &params))
                    .map_err(value_err)?;
                (res.model, res.inliers, None)
            } else {
                let guided = guidance_or_default(guided);
                let res = py
                    .detach(|| ransac_homography_guided(&x1, &x2, &params, &guided.as_guidance()))
                    .map_err(guided_two_view_err)?;
                guided_parts(res)
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported method {method} — use 0 (DLT) or 8 (RANSAC)"
            )));
        }
    };

    pack_two_view(py, &h, &inliers, stats.filter(|_| return_stats))
}

/// Estimate a fundamental matrix between two point sets — `cv2.findFundamentalMat`-style.
///
/// Args:
///     pts1: `(N, 2)` float64 source points (N ≥ 7 for 7-point RANSAC, N ≥ 8 for 8-point/DLT).
///     pts2: `(N, 2)` float64 destination points (same length as pts1).
///     method: `8` (alias for `cv2.FM_RANSAC`; default) for RANSAC on the
///         selected minimal solver with Sampson-distance inlier scoring, or `0`
///         for direct 8-point DLT (least-squares over all points, no outlier
///         rejection).
///     ransac_threshold: inlier Sampson-distance threshold in pixels, inclusive
///         (RANSAC only; default 0.5, Rust `RansacParams::DEFAULT`, tuned for
///         LO-RANSAC).
///     max_iterations: RANSAC iteration cap (default 1000, Rust
///         `RansacParams::DEFAULT`).
///     min_inliers: minimum inliers required for a valid RANSAC fit (default 8
///         for OpenCV `findFundamentalMat` parity; Rust `RansacParams::DEFAULT`
///         uses 15). Set to 7 when passing exactly seven matches with
///         `solver="7point"`.
///     seed: RNG seed for deterministic RANSAC runs (default `0`). Pass `None`
///         to draw a random seed from the OS RNG.
///     solver: `"7point"` (default; minimal solutions violating the oriented
///         epipolar constraint are skipped) or `"8point"` for RANSAC;
///         `method=0` uses 8-point DLT.
///     confidence: target probability of an all-inlier minimal sample, finite
///         and strictly in `(0, 1)` (RANSAC only; default 0.999999, Rust
///         `RansacParams::DEFAULT`).
///     auto_refit: With refit enabled, select refinement by max_iterations
///         (default False). F uses two capped eight-point fits through 50 draws,
///         then final-only LO through 150. Both skip DEGENSAC. Larger budgets
///         keep full refinement. Latency can jump at cutoffs.
///     refit: In the default full schedule, from draw `min(25, max_iterations)` on, refine
///         every new best minimal model with least
///         squares on random samples of its inliers followed by annealed
///         eight-point refits, then run DEGENSAC dominant-plane recovery once,
///         then polish the winner by Cauchy Levenberg–Marquardt on the Sampson
///         error of the matches within 4× the threshold (returned unless it
///         keeps fewer than `min_inliers`) (RANSAC only; ignored for
///         `method=0`). Default `True`.
///     sampling: `Sampling` that draws the minimal samples (default `None`:
///         uniform). PROSAC needs `scores`.
///     scores: `(N,)` float64 per-correspondence match quality, for samplers
///         that rank (default `None`).
///     higher_is_better: orientation of `scores`, required with them: `False`
///         for an SNN ratio, `True` for a matcher confidence.
///     return_stats: also return a `RansacStats` (default
///         `False`).
///
/// Returns:
///     With `return_stats=True`, the tuple below plus a `RansacStats`.
///     `(F, inlier_mask)` where:
///     * `F` — `(3, 3)` float64 row-major fundamental matrix satisfying
///       `x2ᵀ · F · x1 = 0` for corresponding points.
///     * `inlier_mask` — `(N,)` uint8; for `method=0` it is all-ones; for
///       RANSAC it is 1 on inliers and 0 on outliers.
///
/// Raises:
///     RansacFailureError: (a `ValueError`) when `sampling`, `scores` or
///         `return_stats` is passed and RANSAC recovers no model.
///     ValueError: on singular/insufficient input, unknown `solver` or `method`,
///         invalid `confidence` or `ransac_threshold`, or RANSAC failure.
///
/// Example:
///     ```python
///     f, mask = kornia_rs.k3d.find_fundamental(pts1, pts2, seed=0, refit=True)
///     ```
#[pyfunction(name = "find_fundamental")]
#[pyo3(
    text_signature = "(pts1, pts2, method=8, ransac_threshold=0.5, max_iterations=1000, min_inliers=8, seed=0, *, solver='7point', confidence=0.999999, refit=True, auto_refit=False, sampling=None, scores=None, higher_is_better=None, return_stats=False)"
)]
#[pyo3(signature = (
    pts1,
    pts2,
    method=METHOD_RANSAC,
    ransac_threshold=RansacParams::DEFAULT.threshold,
    max_iterations=RansacParams::DEFAULT.max_iterations,
    min_inliers=8,
    seed=RansacParams::DEFAULT.random_seed,
    *,
    solver="7point",
    confidence=RansacParams::DEFAULT.confidence,
    refit=RansacParams::DEFAULT.refit,
    auto_refit=RansacParams::DEFAULT.auto_refit,
    sampling=None,
    scores=None,
    higher_is_better=None,
    return_stats=false,
))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn find_fundamental_py(
    py: Python<'_>,
    pts1: Bound<'_, PyArray2<f64>>,
    pts2: Bound<'_, PyArray2<f64>>,
    method: i32,
    ransac_threshold: f64,
    max_iterations: usize,
    min_inliers: usize,
    seed: Option<u64>,
    solver: &str,
    confidence: f64,
    refit: bool,
    auto_refit: bool,
    sampling: Option<PyRef<'_, PySampling>>,
    scores: Option<PyReadonlyArray1<'_, f64>>,
    higher_is_better: Option<bool>,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let eight_point = match solver {
        "7point" => false,
        "8point" => true,
        _ => {
            return Err(PyValueError::new_err("solver must be '7point' or '8point'"));
        }
    };
    let (x1, x2) = unpack_point_pair(&pts1, &pts2)?;
    let n = x1.len();
    let guided = owned_guidance(x1.len(), sampling.as_deref(), scores, higher_is_better)?;

    let (f, inliers, stats) = match method {
        0 => {
            reject_for_direct_method("find_fundamental", guided.is_some(), return_stats)?;
            let f = py
                .detach(|| fundamental_8point_fn(&x1, &x2))
                .map_err(value_err)?;
            (f, vec![true; n], None)
        }
        METHOD_RANSAC => {
            require_valid_confidence(confidence)?;
            let params = RansacParams {
                max_iterations,
                threshold: ransac_threshold,
                min_inliers,
                random_seed: seed,
                confidence,
                refit,
                auto_refit,
            };
            if guided.is_none() && !return_stats {
                let res = py
                    .detach(|| {
                        if eight_point {
                            ransac_fundamental_8point(&x1, &x2, &params)
                        } else {
                            ransac_fundamental_fn(&x1, &x2, &params)
                        }
                    })
                    .map_err(value_err)?;
                (res.model, res.inliers, None)
            } else {
                let guided = guidance_or_default(guided);
                let res = py
                    .detach(|| {
                        let guidance = guided.as_guidance();
                        if eight_point {
                            ransac_fundamental_8point_guided(&x1, &x2, &params, &guidance)
                        } else {
                            ransac_fundamental_guided(&x1, &x2, &params, &guidance)
                        }
                    })
                    .map_err(guided_two_view_err)?;
                guided_parts(res)
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported method {method} — use 0 (8-point DLT) or 8 (RANSAC)"
            )));
        }
    };

    pack_two_view(py, &f, &inliers, stats.filter(|_| return_stats))
}

/// Estimate an essential matrix from pixel correspondences via Nistér 5-point RANSAC.
///
/// Normalizes `pts1` and `pts2` by `k1⁻¹` and `k2⁻¹`, solves 5-point essential
/// hypotheses, and scores candidates by pixel-space Sampson distance.
///
/// Args:
///     pts1: `(N, 2)` float64 pixel coordinates in view 1 (N ≥ 5).
///     pts2: `(N, 2)` float64 pixel coordinates in view 2 (same length as pts1).
///     k1: `(3, 3)` float64 row-major intrinsics for view 1.
///     k2: optional `(3, 3)` float64 row-major intrinsics for view 2; defaults
///         to `k1` when `None`.
///     ransac_threshold: inlier Sampson-distance threshold in pixels, inclusive
///         (default 0.75, Rust `RansacParams::DEFAULT_ESSENTIAL`, tuned for
///         LO-RANSAC and the final polish).
///     max_iterations: RANSAC iteration cap (default 1000, Rust
///         `RansacParams::DEFAULT`).
///     min_inliers: minimum inliers required for a valid fit (default 5, the
///         minimal sample size for OpenCV parity; Rust `RansacParams::DEFAULT`
///         uses 15).
///     seed: RNG seed for deterministic runs (default `0`). Pass `None` to draw
///         a random seed from the OS RNG.
///     confidence: target probability of an all-inlier 5-point sample, finite
///         and strictly in `(0, 1)` (default 0.999999, Rust
///         `RansacParams::DEFAULT`).
///     auto_refit: With refit enabled, select refinement by max_iterations
///         (default False). E uses two capped fits through 5 draws, then one inner
///         repetition and capped polish through 20. Larger budgets keep full refinement.
///         Latency can jump at cutoffs.
///     refit: LO-RANSAC: from draw `min(25, max_iterations)` on, refine
///         every new best minimal model by inner RANSAC: linear
///         eight-point fits on samples of its inliers, each projected to the
///         essential manifold and refined by Levenberg–Marquardt in `(R, t)`;
///         a refined model replaces it only if it scores strictly better. Then
///         polish the winner by two Cauchy Levenberg–Marquardt iterations on its
///         inliers and return it unless it keeps fewer than `min_inliers`.
///         Default `True`.
///     sampling: `Sampling` that draws the minimal samples (default `None`:
///         uniform). PROSAC needs `scores`.
///     scores: `(N,)` float64 per-correspondence match quality, for samplers
///         that rank (default `None`).
///     higher_is_better: orientation of `scores`, required with them: `False`
///         for an SNN ratio, `True` for a matcher confidence.
///     return_stats: also return a `RansacStats` (default
///         `False`).
///
/// Returns:
///     With `return_stats=True`, the tuple below plus a `RansacStats`.
///     `(E, inlier_mask)` where `E` is `(3, 3)` float64 and `inlier_mask` is
///     `(N,)` uint8 (`1` = inlier, `0` = outlier).
///
/// Raises:
///     RansacFailureError: (a `ValueError`) when `sampling`, `scores` or
///         `return_stats` is passed and RANSAC recovers no model.
///     ValueError: on shape/contiguity/alignment mismatches, invalid `confidence`
///         or `ransac_threshold`, insufficient points, or RANSAC failure.
#[pyfunction(name = "find_essential")]
#[pyo3(
    text_signature = "(pts1, pts2, k1, k2=None, *, ransac_threshold=0.75, max_iterations=1000, min_inliers=5, seed=0, confidence=0.999999, refit=True, auto_refit=False, sampling=None, scores=None, higher_is_better=None, return_stats=False)"
)]
#[pyo3(signature = (
    pts1,
    pts2,
    k1,
    k2=None,
    *,
    ransac_threshold=RansacParams::DEFAULT_ESSENTIAL.threshold,
    max_iterations=RansacParams::DEFAULT_ESSENTIAL.max_iterations,
    min_inliers=5,
    seed=RansacParams::DEFAULT_ESSENTIAL.random_seed,
    confidence=RansacParams::DEFAULT_ESSENTIAL.confidence,
    refit=RansacParams::DEFAULT_ESSENTIAL.refit,
    auto_refit=RansacParams::DEFAULT_ESSENTIAL.auto_refit,
    sampling=None,
    scores=None,
    higher_is_better=None,
    return_stats=false,
))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn find_essential_py(
    py: Python<'_>,
    pts1: Bound<'_, PyArray2<f64>>,
    pts2: Bound<'_, PyArray2<f64>>,
    k1: Bound<'_, PyArray2<f64>>,
    k2: Option<Bound<'_, PyArray2<f64>>>,
    ransac_threshold: f64,
    max_iterations: usize,
    min_inliers: usize,
    seed: Option<u64>,
    confidence: f64,
    refit: bool,
    auto_refit: bool,
    sampling: Option<PyRef<'_, PySampling>>,
    scores: Option<PyReadonlyArray1<'_, f64>>,
    higher_is_better: Option<bool>,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let (x1, x2) = unpack_point_pair(&pts1, &pts2)?;
    let k1_mat = unpack_mat3(&k1)?;
    let k2_mat = match k2 {
        Some(ref k) => unpack_mat3(k)?,
        None => k1_mat,
    };
    require_valid_confidence(confidence)?;
    let params = RansacParams {
        max_iterations,
        threshold: ransac_threshold,
        min_inliers,
        random_seed: seed,
        confidence,
        refit,
        auto_refit,
    };
    let guided = owned_guidance(x1.len(), sampling.as_deref(), scores, higher_is_better)?;
    if guided.is_none() && !return_stats {
        let res = py
            .detach(|| ransac_essential_5pt_fn(&x1, &x2, &k1_mat, &k2_mat, &params))
            .map_err(value_err)?;
        return pack_two_view(py, &res.model, &res.inliers, None);
    }
    let guided = guidance_or_default(guided);
    let res = py
        .detach(|| {
            ransac_essential_5pt_guided(&x1, &x2, &k1_mat, &k2_mat, &params, &guided.as_guidance())
        })
        .map_err(guided_two_view_err)?;
    let (e, inliers, stats) = guided_parts(res);
    pack_two_view(py, &e, &inliers, stats.filter(|_| return_stats))
}

/// Estimate an essential matrix from pre-normalized correspondences via Nistér 5-point RANSAC.
///
/// Expects points already normalized on the `z = 1` plane (`K⁻¹ [u, v, 1]ᵀ`)
/// and evaluates Sampson distance directly in normalized units.
///
/// Args:
///     pts1: `(N, 2)` float64 normalized coordinates in view 1 (N ≥ 5).
///     pts2: `(N, 2)` float64 normalized coordinates in view 2 (same length as pts1).
///     ransac_threshold: inlier Sampson-distance threshold in normalized image
///         units, inclusive (default `0.00075`, Rust
///         `RansacParams::DEFAULT_NORMALIZED`).
///     max_iterations: RANSAC iteration cap (default 1000, Rust
///         `RansacParams::DEFAULT_NORMALIZED`).
///     min_inliers: minimum inliers required for a valid fit (default 5, the
///         minimal sample size for OpenCV parity; Rust `RansacParams::DEFAULT`
///         uses 15).
///     seed: RNG seed for deterministic runs (default `0`). Pass `None` to draw
///         a random seed from the OS RNG.
///     confidence: target probability of an all-inlier 5-point sample, finite
///         and strictly in `(0, 1)` (default 0.999999, Rust
///         `RansacParams::DEFAULT_NORMALIZED`).
///     auto_refit: With refit enabled, select refinement by max_iterations
///         (default False). Uses the same draw cutoffs as find_essential. Larger budgets
///         keep full refinement. Latency can jump at cutoffs.
///     refit: LO-RANSAC, as in `find_essential` (default `True`).
///     sampling: `Sampling` that draws the minimal samples (default `None`:
///         uniform). PROSAC needs `scores`.
///     scores: `(N,)` float64 per-correspondence match quality, for samplers
///         that rank (default `None`).
///     higher_is_better: orientation of `scores`, required with them: `False`
///         for an SNN ratio, `True` for a matcher confidence.
///     return_stats: also return a `RansacStats` (default
///         `False`).
///
/// Returns:
///     With `return_stats=True`, the tuple below plus a `RansacStats`.
///     `(E, inlier_mask)` where `E` is `(3, 3)` float64 and `inlier_mask` is
///     `(N,)` uint8 (`1` = inlier, `0` = outlier).
///
/// Raises:
///     RansacFailureError: (a `ValueError`) when `sampling`, `scores` or
///         `return_stats` is passed and RANSAC recovers no model.
///     ValueError: on shape/contiguity/alignment mismatches, invalid `confidence`
///         or `ransac_threshold`, insufficient points, or RANSAC failure.
#[pyfunction(name = "find_essential_normalized")]
#[pyo3(
    text_signature = "(pts1, pts2, *, ransac_threshold=0.00075, max_iterations=1000, min_inliers=5, seed=0, confidence=0.999999, refit=True, auto_refit=False, sampling=None, scores=None, higher_is_better=None, return_stats=False)"
)]
#[pyo3(signature = (
    pts1,
    pts2,
    *,
    ransac_threshold=RansacParams::DEFAULT_NORMALIZED.threshold,
    max_iterations=RansacParams::DEFAULT_NORMALIZED.max_iterations,
    min_inliers=5,
    seed=RansacParams::DEFAULT_NORMALIZED.random_seed,
    confidence=RansacParams::DEFAULT_NORMALIZED.confidence,
    refit=RansacParams::DEFAULT_NORMALIZED.refit,
    auto_refit=RansacParams::DEFAULT_NORMALIZED.auto_refit,
    sampling=None,
    scores=None,
    higher_is_better=None,
    return_stats=false,
))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn find_essential_normalized_py(
    py: Python<'_>,
    pts1: Bound<'_, PyArray2<f64>>,
    pts2: Bound<'_, PyArray2<f64>>,
    ransac_threshold: f64,
    max_iterations: usize,
    min_inliers: usize,
    seed: Option<u64>,
    confidence: f64,
    refit: bool,
    auto_refit: bool,
    sampling: Option<PyRef<'_, PySampling>>,
    scores: Option<PyReadonlyArray1<'_, f64>>,
    higher_is_better: Option<bool>,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let (x1, x2) = unpack_point_pair(&pts1, &pts2)?;
    require_valid_confidence(confidence)?;
    let params = RansacParams {
        max_iterations,
        threshold: ransac_threshold,
        min_inliers,
        random_seed: seed,
        confidence,
        refit,
        auto_refit,
    };
    let guided = owned_guidance(x1.len(), sampling.as_deref(), scores, higher_is_better)?;
    if guided.is_none() && !return_stats {
        let res = py
            .detach(|| ransac_essential_5pt_normalized_fn(&x1, &x2, &params))
            .map_err(value_err)?;
        return pack_two_view(py, &res.model, &res.inliers, None);
    }
    let guided = guidance_or_default(guided);
    let res = py
        .detach(|| ransac_essential_5pt_normalized_guided(&x1, &x2, &params, &guided.as_guidance()))
        .map_err(guided_two_view_err)?;
    let (e, inliers, stats) = guided_parts(res);
    pack_two_view(py, &e, &inliers, stats.filter(|_| return_stats))
}
