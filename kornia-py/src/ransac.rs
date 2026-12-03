//! Python bindings for `kornia_3d::ransac`.
//!
//! Exposes the generic RANSAC machinery + the four built-in estimators
//! (Fundamental, Essential, Homography, EPnP) as plain functions returning
//! frozen result classes. The intent is `pytest-benchmark` parity with
//! `cv2.findFundamentalMat` / `findEssentialMat` / `findHomography` /
//! `solvePnPRansac`, so the Python signatures follow the OpenCV calling
//! convention as closely as makes sense.
//!
//! NumPy is the IO format: `(N, 4) float64` for two-view matches
//! (`x1.x, x1.y, x2.x, x2.y`), `(N, 5) float64` for PnP
//! (`world.x, world.y, world.z, image.x, image.y`).
//!
//! The result types are `#[pyclass(frozen)]` and own all their data — no
//! lifetimes leak across the FFI boundary.

use kornia_3d::ransac::{
    estimators::{
        EssentialEstimator, Fundamental8PointEstimator, FundamentalEstimator, HomographyEstimator,
    },
    run_with_rng, Estimator, MagsacConsensus, Match2d2d, RansacConfig, RansacResult, SPRTConfig,
    ThresholdConsensus, UniformSampler,
};
use kornia_algebra::{Mat3F64, Vec2F64};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::{rngs::StdRng, SeedableRng};

/// XORed into `seed` for the SPRT point-order RNG, so it is deterministic in
/// `seed` but not correlated with the sampler's stream.
const SPRT_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// A 3×3 model (F / E / H) returned from a RANSAC run, plus its inlier mask.
#[pyclass(frozen, name = "RansacTwoViewResult", module = "kornia_rs.ransac")]
pub struct PyRansacTwoViewResult {
    /// Best-scoring 3×3 model (row-major, 9 floats).
    #[pyo3(get)]
    pub model: Option<Vec<f64>>,
    /// Inlier mask aligned to the input rows.
    #[pyo3(get)]
    pub inliers: Vec<bool>,
    /// Number of hypotheses evaluated.
    #[pyo3(get)]
    pub num_iters: u32,
    /// Best consensus score (higher is better): the inlier count with
    /// `scorer="threshold"`, the σ-weighted sum with `scorer="magsac"`.
    #[pyo3(get)]
    pub score: f64,
}

fn parse_two_view_matches(arr: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<Match2d2d>> {
    let shape = arr.shape();
    if shape.len() != 2 || shape[1] != 4 {
        return Err(PyValueError::new_err(
            "expected (N, 4) float64 array of [x1.x, x1.y, x2.x, x2.y] rows",
        ));
    }
    crate::pyutils::require_aligned(&arr, "matches")?;
    let view = arr.as_array();
    Ok((0..shape[0])
        .map(|i| {
            Match2d2d::new(
                Vec2F64::new(view[[i, 0]], view[[i, 1]]),
                Vec2F64::new(view[[i, 2]], view[[i, 3]]),
            )
        })
        .collect())
}

fn mat3_to_row_major_vec(m: &Mat3F64) -> Vec<f64> {
    let cols: [f64; 9] = (*m).into(); // column-major
    vec![
        cols[0], cols[3], cols[6], cols[1], cols[4], cols[7], cols[2], cols[5], cols[8],
    ]
}

/// How hypotheses are scored.
#[derive(Clone, Copy)]
enum Scorer {
    /// Inlier count at the hard threshold.
    Threshold,
    /// Simplified σ-consensus with this upper σ bound (residual units).
    Magsac(f64),
}

/// The engine options shared by `fundamental`, `essential` and `homography`,
/// validated.
struct EngineOptions {
    cfg: RansacConfig,
    scorer: Scorer,
    seed: u64,
}

impl EngineOptions {
    /// Validates the Python arguments and builds the engine configuration.
    ///
    /// Raises `ValueError` for a confidence outside (0, 1); SPRT ε or δ
    /// outside (0, 1), whether or not SPRT is on; an unknown `scorer`;
    /// `max_sigma` without `scorer="magsac"`; a resolved `max_sigma` that is
    /// not finite and positive; and `scorer="magsac"` with SPRT.
    #[allow(clippy::too_many_arguments)]
    fn new(
        threshold: f64,
        max_iters: u32,
        confidence: f64,
        seed: Option<u64>,
        lo_every: u32,
        use_sprt: bool,
        sprt_epsilon: f64,
        sprt_delta: f64,
        scorer: &str,
        max_sigma: Option<f64>,
    ) -> PyResult<Self> {
        crate::pyutils::require_valid_confidence(confidence)?;
        crate::pyutils::require_valid_sprt(sprt_epsilon, sprt_delta)?;
        let scorer = match scorer {
            "threshold" => {
                if max_sigma.is_some() {
                    return Err(PyValueError::new_err(
                        "max_sigma is only used with scorer=\"magsac\"",
                    ));
                }
                Scorer::Threshold
            }
            "magsac" => {
                let sigma = max_sigma.unwrap_or(threshold);
                if !(sigma.is_finite() && sigma > 0.0) {
                    return Err(PyValueError::new_err(
                        "max_sigma (or threshold, its default) must be finite and > 0 \
                         with scorer=\"magsac\"",
                    ));
                }
                if use_sprt {
                    return Err(PyValueError::new_err(
                        "use_sprt=True needs scorer=\"threshold\": SPRT tests the hard \
                         threshold, which the sigma-consensus scorer does not use",
                    ));
                }
                Scorer::Magsac(sigma)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "scorer must be \"threshold\" or \"magsac\"",
                ))
            }
        };
        Ok(Self {
            cfg: RansacConfig {
                max_iters,
                confidence,
                inlier_threshold: threshold,
                lo_every,
                sprt: use_sprt.then(|| SPRTConfig::new(sprt_epsilon, sprt_delta)),
                ..Default::default()
            },
            scorer,
            seed: seed.unwrap_or(0),
        })
    }

    /// Runs `estimator` on `samples` with these options.
    fn run<E>(&self, estimator: &E, samples: &[Match2d2d]) -> PyRansacTwoViewResult
    where
        E: Estimator<Model = Mat3F64, Sample = Match2d2d>,
    {
        let mut sampler = UniformSampler::new(StdRng::seed_from_u64(self.seed));
        // Only consumed with SPRT on; without SPRT the run is as before.
        let mut sprt_rng = StdRng::seed_from_u64(self.seed ^ SPRT_SEED_SALT);
        let result: RansacResult<Mat3F64> = match self.scorer {
            Scorer::Threshold => run_with_rng(
                estimator,
                &ThresholdConsensus {
                    threshold: self.cfg.inlier_threshold,
                },
                &mut sampler,
                samples,
                &self.cfg,
                &mut sprt_rng,
            ),
            Scorer::Magsac(sigma) => run_with_rng(
                estimator,
                &MagsacConsensus::new(sigma),
                &mut sampler,
                samples,
                &self.cfg,
                &mut sprt_rng,
            ),
        };
        PyRansacTwoViewResult {
            model: result.model.as_ref().map(mat3_to_row_major_vec),
            inliers: result.inliers,
            num_iters: result.num_iters,
            score: result.score,
        }
    }
}

/// Estimate a fundamental matrix with seven-point RANSAC and Sampson scoring.
///
/// Args:
///     matches: `(N, 4)` float64 pixel correspondences `[x1, y1, x2, y2]`.
///     threshold: Sampson cutoff in squared pixels (strict `<`).
///     max_iters: maximum number of minimal samples drawn.
///     confidence: target probability of drawing an all-inlier sample,
///         strictly between 0 and 1.
///     seed: deterministic RNG seed (defaults to 0).
///     solver: `"7point"` (default; minimal solutions violating the oriented
///         epipolar constraint are skipped) or `"8point"`.
///     lo_every: run a local-optimisation refit of the best inliers every
///         `lo_every` accepted hypotheses (LO-RANSAC); 0 disables it.
///     use_sprt: reject bad hypotheses early with Wald's SPRT. It can also
///         reject good ones: see `sprt_epsilon`.
///     sprt_epsilon: the inlier ratio SPRT assumes until it has a model to
///         measure one from, in (0, 1); capped at 0.3. A value well above
///         the true ratio (with the default, once fewer than about 15% of
///         matches are inliers) makes SPRT reject good hypotheses too,
///         often every one, and the result then has no model. At or below
///         0.05, the chance that a bad model matches a point, SPRT rejects
///         nothing until then.
///     sprt_delta: SPRT's Type I error probability α (the probability of
///         rejecting a good model), in (0, 1), as in
///         `k3d.solve_pnp_ransac`. It sets Wald's decision threshold
///         `ln((1 - β) / α)` with β = 0.05; a larger value rejects sooner.
///         The probability that a bad model matches a point is fixed at
///         0.05.
///     scorer: `"threshold"` (inlier count) or `"magsac"` (a simplified
///         σ-consensus with Tukey weights, not the full MAGSAC++).
///     max_sigma: upper noise bound for `"magsac"`, in the same squared
///         units as `threshold` (defaults to `threshold`).
///
/// Returns:
///     A `RansacTwoViewResult` with the best matrix, its inlier mask, the
///     number of draws and its score (the inlier count, or the σ-weighted
///     sum under `"magsac"`).
///
/// Raises:
///     ValueError: invalid input arrays, an unknown solver, a confidence,
///         `sprt_epsilon` or `sprt_delta` outside (0, 1), an unknown
///         `scorer`, `max_sigma` without `scorer="magsac"`, a non-positive or
///         non-finite σ bound, or `scorer="magsac"` with `use_sprt=True`.
///         Insufficient or degenerate matches yield a result with no model.
///
/// Example:
///     ```python
///     result = kornia_rs.ransac.fundamental(matches, seed=0, use_sprt=True, lo_every=1)
///     ```
#[pyfunction]
#[pyo3(signature = (
    matches, threshold=1.0, max_iters=1000, confidence=0.999, seed=None, *,
    solver="7point", lo_every=0, use_sprt=false, sprt_epsilon=0.5, sprt_delta=0.01,
    scorer="threshold", max_sigma=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn fundamental(
    matches: PyReadonlyArray2<'_, f64>,
    threshold: f64,
    max_iters: u32,
    confidence: f64,
    seed: Option<u64>,
    solver: &str,
    lo_every: u32,
    use_sprt: bool,
    sprt_epsilon: f64,
    sprt_delta: f64,
    scorer: &str,
    max_sigma: Option<f64>,
) -> PyResult<PyRansacTwoViewResult> {
    let samples = parse_two_view_matches(matches)?;
    let opts = EngineOptions::new(
        threshold,
        max_iters,
        confidence,
        seed,
        lo_every,
        use_sprt,
        sprt_epsilon,
        sprt_delta,
        scorer,
        max_sigma,
    )?;
    match solver {
        "7point" => Ok(opts.run(&FundamentalEstimator, &samples)),
        "8point" => Ok(opts.run(&Fundamental8PointEstimator, &samples)),
        _ => Err(PyValueError::new_err("solver must be '7point' or '8point'")),
    }
}

/// `cv2.findEssentialMat` analog on **normalised** correspondences.
///
/// Args:
///     matches: `(N, 4)` float64 normalised correspondences (`K⁻¹x` applied).
///     threshold: Sampson cutoff in squared normalised units (strict `<`);
///         about `(1 / f)²` for a one-pixel tolerance at focal length `f`.
///     max_iters, confidence, seed: as in `fundamental`.
///     lo_every: as in `fundamental`. The essential estimator's refit
///         re-solves from the first five inliers only, so LO helps less here.
///     use_sprt, sprt_epsilon, sprt_delta, scorer, max_sigma: as in
///         `fundamental`, in squared normalised units.
///
/// Returns:
///     A `RansacTwoViewResult`, as in `fundamental`.
///
/// Raises:
///     ValueError: as in `fundamental`.
#[pyfunction]
#[pyo3(signature = (
    matches, threshold=1e-4, max_iters=1000, confidence=0.999, seed=None, *,
    lo_every=0, use_sprt=false, sprt_epsilon=0.5, sprt_delta=0.01,
    scorer="threshold", max_sigma=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn essential(
    matches: PyReadonlyArray2<'_, f64>,
    threshold: f64,
    max_iters: u32,
    confidence: f64,
    seed: Option<u64>,
    lo_every: u32,
    use_sprt: bool,
    sprt_epsilon: f64,
    sprt_delta: f64,
    scorer: &str,
    max_sigma: Option<f64>,
) -> PyResult<PyRansacTwoViewResult> {
    let samples = parse_two_view_matches(matches)?;
    let opts = EngineOptions::new(
        threshold,
        max_iters,
        confidence,
        seed,
        lo_every,
        use_sprt,
        sprt_epsilon,
        sprt_delta,
        scorer,
        max_sigma,
    )?;
    Ok(opts.run(&EssentialEstimator, &samples))
}

/// `cv2.findHomography` analog with forward transfer error.
///
/// Args:
///     matches: `(N, 4)` float64 pixel correspondences.
///     threshold: transfer-error cutoff in squared pixels (strict `<`).
///     max_iters, confidence, seed, lo_every, use_sprt, sprt_epsilon,
///         sprt_delta, scorer, max_sigma: as in `fundamental`.
///
/// Returns:
///     A `RansacTwoViewResult`, as in `fundamental`.
///
/// Raises:
///     ValueError: as in `fundamental`.
#[pyfunction]
#[pyo3(signature = (
    matches, threshold=4.0, max_iters=1000, confidence=0.999, seed=None, *,
    lo_every=0, use_sprt=false, sprt_epsilon=0.5, sprt_delta=0.01,
    scorer="threshold", max_sigma=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn homography(
    matches: PyReadonlyArray2<'_, f64>,
    threshold: f64,
    max_iters: u32,
    confidence: f64,
    seed: Option<u64>,
    lo_every: u32,
    use_sprt: bool,
    sprt_epsilon: f64,
    sprt_delta: f64,
    scorer: &str,
    max_sigma: Option<f64>,
) -> PyResult<PyRansacTwoViewResult> {
    let samples = parse_two_view_matches(matches)?;
    let opts = EngineOptions::new(
        threshold,
        max_iters,
        confidence,
        seed,
        lo_every,
        use_sprt,
        sprt_epsilon,
        sprt_delta,
        scorer,
        max_sigma,
    )?;
    Ok(opts.run(&HomographyEstimator, &samples))
}

// PnP RANSAC moved to `kornia_rs.k3d.solve_pnp_ransac` (see `crate::pnp`)
// to align with the OpenCV-shaped `find_fundamental` / `find_homography`
// neighbours. The lower-level generic-trait path stays accessible via
// the Rust API (`kornia_3d::ransac::run` + `EPnPEstimator`).

/// Build the `kornia_rs.ransac` submodule and return it, so the caller can
/// also register it in `sys.modules`.
///
/// Two-view-only here; PnP/EPnP RANSAC has moved to
/// [`kornia_rs.k3d.solve_pnp_ransac`] to align with the OpenCV-shape
/// namespace convention used by `find_fundamental` / `find_homography`.
pub fn register<'py>(
    py: Python<'py>,
    parent: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let m = PyModule::new(py, "ransac")?;
    m.add_class::<PyRansacTwoViewResult>()?;
    m.add_function(wrap_pyfunction!(fundamental, &m)?)?;
    m.add_function(wrap_pyfunction!(essential, &m)?)?;
    m.add_function(wrap_pyfunction!(homography, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(m)
}
