//! `kornia_rs.k3d.Sampling`, the guided-sampling keywords shared by the k3d
//! RANSAC functions, and the `RansacStats` diagnostics.

use kornia_3d::ransac::{
    BansacFeedback, BansacParams, BansacPrior, Guidance, GuidanceError, ProsacParams, Sampling,
    Scores, TerminationReason,
};
use numpy::{PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::pyutils::{require_aligned, value_err};

pyo3::create_exception!(
    kornia_rs.k3d,
    RansacFailureError,
    PyValueError,
    "A RANSAC fit ran and recovered no model with the required support (raised \
     when `sampling`, `scores` or `return_stats` is passed)."
);

/// How a k3d RANSAC function draws its minimal samples.
///
/// Build one with `Sampling.uniform()`, `Sampling.prosac(...)` or
/// `Sampling.bansac(...)` and pass it as `sampling=`. PROSAC and ranked
/// BANSAC also need `scores=` and `higher_is_better=`.
/// Empirically, a ranking has worked best with a looser match filter (SNN
/// 0.85 instead of 0.8 in the RANSAC in 2025 tutorial).
#[pyclass(name = "Sampling", module = "kornia_rs.k3d", frozen)]
#[derive(Clone, Copy, Debug)]
pub struct PySampling {
    pub(crate) inner: Sampling,
}

#[pymethods]
impl PySampling {
    /// Uniform sampling without replacement (the default).
    #[staticmethod]
    fn uniform() -> Self {
        Self {
            inner: Sampling::Uniform,
        }
    }

    /// PROSAC progressively expands a prefix of the best matches.
    /// Until a model has at least as many inliers as a minimal sample,
    /// each progressive draw admits another match to escape degenerate prefixes.
    ///
    /// Args:
    ///     max_prosac_draws: T_N; sampling turns uniform after at most T_N - 1 progressive draws
    ///         (default 100000).
    ///     uniform_fraction: probability in [0, 1] that a draw is uniform
    ///         instead; the adaptive stopping bound then counts only the
    ///         uniform draws (default 0).
    ///
    /// Raises:
    ///     ValueError: for `max_prosac_draws` = 0 or `uniform_fraction`
    ///         outside [0, 1].
    #[staticmethod]
    #[pyo3(signature = (
        max_prosac_draws=ProsacParams::DEFAULT.max_prosac_draws,
        uniform_fraction=ProsacParams::DEFAULT.uniform_fraction,
    ))]
    fn prosac(max_prosac_draws: usize, uniform_fraction: f64) -> PyResult<Self> {
        let params = ProsacParams {
            max_prosac_draws,
            uniform_fraction,
        };
        params.validate().map_err(value_err)?;
        Ok(Self {
            inner: Sampling::Prosac(params),
        })
    }

    /// BANSAC: sampling weighted by per-correspondence inlier probabilities
    /// that a dynamic Bayesian network updates after every draw.
    ///
    /// Args:
    ///     feedback: `"every_draw"` (the paper: every draw's best model votes,
    ///         with raw-candidate pruning off) or `"record_only"` (only a draw
    ///         that sets a new best votes; pruning stays on). Default
    ///         `"every_draw"`.
    ///     prior: `"flat"` (0.5 everywhere) or `"ranked"` (P-BANSAC: 0.95 for
    ///         the best score down to 0.05; needs `scores`). Default `"flat"`.
    ///     stop_threshold: tau of the BANSAC stopping rule in (0, 1), or
    ///         `None` (default) to disable it.
    ///     uniform_fraction: probability in [0, 1] that a draw is uniform
    ///         instead (default 0).
    ///
    /// Raises:
    ///     ValueError: for an unknown `feedback` or `prior`, or a parameter
    ///         out of range.
    #[staticmethod]
    #[pyo3(signature = (
        feedback="every_draw",
        prior="flat",
        stop_threshold=BansacParams::DEFAULT.stop_threshold,
        uniform_fraction=BansacParams::DEFAULT.uniform_fraction,
    ))]
    fn bansac(
        feedback: &str,
        prior: &str,
        stop_threshold: Option<f64>,
        uniform_fraction: f64,
    ) -> PyResult<Self> {
        let feedback = match feedback {
            "every_draw" => BansacFeedback::EveryDraw,
            "record_only" => BansacFeedback::RecordOnly,
            other => {
                return Err(PyValueError::new_err(format!(
                    "feedback must be 'every_draw' or 'record_only', got {other:?}"
                )));
            }
        };
        let prior = match prior {
            "flat" => BansacPrior::Flat,
            "ranked" => BansacPrior::Ranked,
            other => {
                return Err(PyValueError::new_err(format!(
                    "prior must be 'flat' or 'ranked', got {other:?}"
                )));
            }
        };
        let params = BansacParams {
            feedback,
            prior,
            stop_threshold,
            uniform_fraction,
        };
        params.validate().map_err(value_err)?;
        Ok(Self {
            inner: Sampling::Bansac(params),
        })
    }

    fn __repr__(&self) -> String {
        format!("Sampling.{:?}", self.inner)
    }
}

/// Statistics of one RANSAC run (`return_stats=True`).
#[pyclass(name = "RansacStats", module = "kornia_rs.k3d", frozen)]
pub struct PyRansacStats {
    /// Minimal-sample draws made before sampling stopped.
    #[pyo3(get)]
    num_iterations: usize,
    /// Why sampling stopped: `"insufficient_samples"`, `"full_support"`,
    /// `"confidence_reached"`, `"stagnation"`, `"max_iterations"` or
    /// `"sampler_converged"`.
    #[pyo3(get)]
    termination_reason: &'static str,
}

#[pymethods]
impl PyRansacStats {
    fn __repr__(&self) -> String {
        format!(
            "RansacStats(num_iterations={}, termination_reason={:?})",
            self.num_iterations, self.termination_reason
        )
    }
}

impl PyRansacStats {
    /// The statistics of a run that made `num_iterations` draws.
    pub(crate) fn new(num_iterations: usize, reason: TerminationReason) -> Self {
        Self {
            num_iterations,
            termination_reason: reason_str(reason),
        }
    }
}

/// The Python name of a [`TerminationReason`].
pub(crate) fn reason_str(reason: TerminationReason) -> &'static str {
    match reason {
        TerminationReason::InsufficientSamples => "insufficient_samples",
        TerminationReason::FullSupport => "full_support",
        TerminationReason::ConfidenceReached => "confidence_reached",
        TerminationReason::Stagnation => "stagnation",
        TerminationReason::MaxIterations => "max_iterations",
        TerminationReason::SamplerConverged => "sampler_converged",
        _ => "unknown",
    }
}

/// A [`Guidance`] whose scores the binding owns, so the GIL can be released.
#[derive(Debug, Default)]
pub(crate) struct OwnedGuidance {
    sampling: Sampling,
    scores: Option<Vec<f64>>,
    higher_is_better: bool,
}

impl OwnedGuidance {
    /// The guidance, borrowing the owned scores.
    pub(crate) fn as_guidance(&self) -> Guidance<'_> {
        Guidance {
            sampling: self.sampling,
            scores: self.scores.as_deref().map(|values| {
                if self.higher_is_better {
                    Scores::HigherIsBetter(values)
                } else {
                    Scores::LowerIsBetter(values)
                }
            }),
        }
    }
}

/// The guidance of the `sampling`, `scores` and `higher_is_better` keywords,
/// or `None` when none is given. Copies the scores (any aligned stride) while holding
/// the GIL.
///
/// # Errors
///
/// `ValueError` when `scores` comes without `higher_is_better` or the other
/// way round, or if scores are misaligned or have the wrong length.
pub(crate) fn owned_guidance(
    expected: usize,
    sampling: Option<&PySampling>,
    scores: Option<PyReadonlyArray1<'_, f64>>,
    higher_is_better: Option<bool>,
) -> PyResult<Option<OwnedGuidance>> {
    if sampling.is_none() && scores.is_none() && higher_is_better.is_none() {
        return Ok(None);
    }
    let higher_is_better = match (&scores, higher_is_better) {
        (Some(_), None) => {
            return Err(PyValueError::new_err(
                "`scores` needs `higher_is_better=True` or `higher_is_better=False`",
            ));
        }
        (None, Some(_)) => {
            return Err(PyValueError::new_err("`higher_is_better` needs `scores`"));
        }
        (_, value) => value.unwrap_or(false),
    };
    if let Some(values) = &scores {
        // A broadcast view can describe a huge array in a few bytes.
        // Validate its length before materializing the scores.
        let got = values.len();
        if got != expected {
            return Err(value_err(GuidanceError::ScoresLengthMismatch {
                expected,
                got,
            }));
        }
        require_aligned(values, "scores")?;
    }
    Ok(Some(OwnedGuidance {
        sampling: sampling.map_or(Sampling::Uniform, |s| s.inner),
        scores: scores.map(|values| values.as_array().iter().copied().collect()),
        higher_is_better,
    }))
}

/// `ValueError` for a direct (non-RANSAC) method given RANSAC-only keywords.
pub(crate) fn reject_for_direct_method(
    function: &str,
    guided: bool,
    return_stats: bool,
) -> PyResult<()> {
    if guided || return_stats {
        return Err(PyValueError::new_err(format!(
            "{function}: `sampling`, `scores`, `higher_is_better` and `return_stats` \
             apply to the RANSAC method (method=8) only"
        )));
    }
    Ok(())
}
