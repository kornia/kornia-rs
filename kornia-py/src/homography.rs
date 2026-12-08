//! Python bindings for two-view model estimation: `find_homography`,
//! `find_fundamental`, `find_essential`, and `find_essential_normalized`.
//!
//! Every entry point delegates to the canonical Rust two-view solvers in
//! [`kornia_3d::pose`] with shared defaults from [`kornia_3d::pose::RansacParams`].

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use kornia_3d::pose::{
    fundamental_8point as fundamental_8point_fn, homography_dlt as homography_dlt_fn,
    ransac_essential_5pt as ransac_essential_5pt_fn,
    ransac_essential_5pt_normalized as ransac_essential_5pt_normalized_fn,
    ransac_fundamental as ransac_fundamental_fn, ransac_fundamental_8point,
    ransac_homography as ransac_homography_fn, RansacParams,
};

use crate::pyutils::{
    mask_to_py, mat3_to_py, require_valid_confidence, unpack_mat3, unpack_point_pair, value_err,
};

const METHOD_RANSAC: i32 = 8;

/// Draft-only.
#[pyfunction(name = "_draft_sprt_stats")]
pub fn draft_sprt_stats_py(py: Python<'_>) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
    let Some(s) = kornia_3d::ransac::draft::take_last_sprt_stats() else {
        return Ok(None);
    };
    let d = pyo3::types::PyDict::new(py);
    d.set_item("models_verified", s.models_verified)?;
    d.set_item("sprt_rejections", s.sprt_rejections)?;
    d.set_item("bound_rejections", s.bound_rejections)?;
    d.set_item("points_evaluated", s.points_evaluated)?;
    d.set_item("tests_designed", s.tests_designed)?;
    d.set_item("epsilon", s.epsilon)?;
    d.set_item("delta", s.delta)?;
    d.set_item("a", s.a)?;
    d.set_item("active", s.active)?;
    d.set_item("warmup_done", s.warmup_done)?;
    d.set_item("lambda_hat", s.lambda_hat)?;
    d.set_item("m_s", s.m_s)?;
    d.set_item("t_m", s.t_m)?;
    d.set_item("draws", s.draws)?;
    Ok(Some(d.unbind()))
}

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
///
/// Returns:
///     `(H, inlier_mask)` where:
///     * `H` — `(3, 3)` float64 row-major homography mapping `pts1 → pts2`.
///     * `inlier_mask` — `(N,)` uint8; for `method=0` it is all-ones; for
///       RANSAC it is 1 on inliers and 0 on outliers.
///
/// Raises:
///     ValueError: on singular/insufficient input, invalid `confidence` or
///         `ransac_threshold`, unknown `method`, or RANSAC failure.
#[pyfunction(name = "find_homography")]
#[pyo3(
    text_signature = "(pts1, pts2, method=0, ransac_threshold=None, max_iterations=2000, min_inliers=4, seed=0, *, confidence=0.9999, refit=True, auto_refit=False)"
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
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<u8>>)> {
    let (x1, x2) = unpack_point_pair(&pts1, &pts2)?;
    let n = x1.len();

    let (h, inliers) = match method {
        0 => {
            let h = py
                .detach(|| homography_dlt_fn(&x1, &x2))
                .map_err(value_err)?;
            (h, vec![true; n])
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
            let res = py
                .detach(|| ransac_homography_fn(&x1, &x2, &params))
                .map_err(value_err)?;
            (res.model, res.inliers)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported method {method} — use 0 (DLT) or 8 (RANSAC)"
            )));
        }
    };

    let h_arr = mat3_to_py(py, &h);
    let mask_arr = mask_to_py(py, &inliers);
    Ok((h_arr.unbind(), mask_arr.unbind()))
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
///
/// Returns:
///     `(F, inlier_mask)` where:
///     * `F` — `(3, 3)` float64 row-major fundamental matrix satisfying
///       `x2ᵀ · F · x1 = 0` for corresponding points.
///     * `inlier_mask` — `(N,)` uint8; for `method=0` it is all-ones; for
///       RANSAC it is 1 on inliers and 0 on outliers.
///
/// Raises:
///     ValueError: on singular/insufficient input, unknown `solver` or `method`,
///         invalid `confidence` or `ransac_threshold`, or RANSAC failure.
///
/// Example:
///     ```python
///     f, mask = kornia_rs.k3d.find_fundamental(pts1, pts2, seed=0, refit=True)
///     ```
#[pyfunction(name = "find_fundamental")]
#[pyo3(
    text_signature = "(pts1, pts2, method=8, ransac_threshold=0.5, max_iterations=1000, min_inliers=8, seed=0, *, solver='7point', confidence=0.999999, refit=True, auto_refit=False)"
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
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<u8>>)> {
    let ransac_solver = match solver {
        "7point" => ransac_fundamental_fn,
        "8point" => ransac_fundamental_8point,
        _ => {
            return Err(PyValueError::new_err("solver must be '7point' or '8point'"));
        }
    };
    let (x1, x2) = unpack_point_pair(&pts1, &pts2)?;
    let n = x1.len();

    let (f, inliers) = match method {
        0 => {
            let f = py
                .detach(|| fundamental_8point_fn(&x1, &x2))
                .map_err(value_err)?;
            (f, vec![true; n])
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
            let res = py
                .detach(|| ransac_solver(&x1, &x2, &params))
                .map_err(value_err)?;
            (res.model, res.inliers)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unsupported method {method} — use 0 (8-point DLT) or 8 (RANSAC)"
            )));
        }
    };

    let f_arr = mat3_to_py(py, &f);
    let mask_arr = mask_to_py(py, &inliers);
    Ok((f_arr.unbind(), mask_arr.unbind()))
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
///
/// Returns:
///     `(E, inlier_mask)` where `E` is `(3, 3)` float64 and `inlier_mask` is
///     `(N,)` uint8 (`1` = inlier, `0` = outlier).
///
/// Raises:
///     ValueError: on shape/contiguity/alignment mismatches, invalid `confidence`
///         or `ransac_threshold`, insufficient points, or RANSAC failure.
#[pyfunction(name = "find_essential")]
#[pyo3(
    text_signature = "(pts1, pts2, k1, k2=None, *, ransac_threshold=0.75, max_iterations=1000, min_inliers=5, seed=0, confidence=0.999999, refit=True, auto_refit=False)"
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
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<u8>>)> {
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
    let res = py
        .detach(|| ransac_essential_5pt_fn(&x1, &x2, &k1_mat, &k2_mat, &params))
        .map_err(value_err)?;

    let e_arr = mat3_to_py(py, &res.model);
    let mask_arr = mask_to_py(py, &res.inliers);
    Ok((e_arr.unbind(), mask_arr.unbind()))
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
///
/// Returns:
///     `(E, inlier_mask)` where `E` is `(3, 3)` float64 and `inlier_mask` is
///     `(N,)` uint8 (`1` = inlier, `0` = outlier).
///
/// Raises:
///     ValueError: on shape/contiguity/alignment mismatches, invalid `confidence`
///         or `ransac_threshold`, insufficient points, or RANSAC failure.
#[pyfunction(name = "find_essential_normalized")]
#[pyo3(
    text_signature = "(pts1, pts2, *, ransac_threshold=0.00075, max_iterations=1000, min_inliers=5, seed=0, confidence=0.999999, refit=True, auto_refit=False)"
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
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<u8>>)> {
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
    let res = py
        .detach(|| ransac_essential_5pt_normalized_fn(&x1, &x2, &params))
        .map_err(value_err)?;

    let e_arr = mat3_to_py(py, &res.model);
    let mask_arr = mask_to_py(py, &res.inliers);
    Ok((e_arr.unbind(), mask_arr.unbind()))
}
