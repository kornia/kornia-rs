//! `kornia_rs.k3d.Sampling`, the guided-sampling keywords shared by the k3d
//! RANSAC functions, and the `RansacStats` diagnostics.

use kornia_3d::ransac::{
    Guidance, GuidanceError, ProsacParams, Sampling, Scores, TerminationReason,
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
/// Build one with `Sampling.uniform()` or `Sampling.prosac(...)` and pass it
/// as `sampling=`. PROSAC reads a best-first input order when `scores` is
/// omitted. With `scores`, it ranks by the explicit
/// `higher_is_better=` orientation. Homography RANSAC defaults to PROSAC
/// when scores are supplied. Other presets require explicit PROSAC for scores.
#[pyclass(name = "Sampling", module = "kornia_rs.k3d", frozen)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PySampling {
    pub(crate) inner: Sampling,
}

#[pymethods]
impl PySampling {
    /// Uniform sampling without replacement. Omit scores with this sampler.
    #[staticmethod]
    fn uniform() -> Self {
        Self {
            inner: Sampling::Uniform,
        }
    }

    /// PROSAC progressively expands a prefix of the best correspondences.
    /// Without `scores`, input rows must already be ordered best first.
    /// Until a model has at least as many inliers as a minimal sample,
    /// each progressive draw admits another match to escape degenerate prefixes.
    ///
    /// Args:
    ///     max_prosac_draws: T_N; sampling turns uniform after at most T_N - 1 progressive draws
    ///         (default 100000).
    ///     uniform_fraction: probability in [0, 1] that a draw is uniform
    ///         instead. With the default 0, confidence-based stopping is a
    ///         heuristic. A positive value gives the stated confidence bound
    ///         for the uniform draws (default 0).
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
    /// `"confidence_reached"`, `"stagnation"` or `"max_iterations"`.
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
    let sampling = sampling.map_or(Sampling::Uniform, |value| value.inner);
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
        if matches!(sampling, Sampling::Uniform) {
            return Err(value_err(GuidanceError::UnexpectedScores));
        }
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
        sampling,
        scores: scores.map(|values| values.as_array().iter().copied().collect()),
        higher_is_better,
    }))
}

/// `ValueError` for a direct (non-RANSAC) method given RANSAC-only keywords.
pub(crate) fn reject_for_direct_method(
    function: &str,
    sampling_given: bool,
    scores_given: bool,
    higher_is_better_given: bool,
    return_stats: bool,
) -> PyResult<()> {
    if sampling_given || scores_given || higher_is_better_given || return_stats {
        return Err(PyValueError::new_err(format!(
            "{function}: `sampling`, `scores`, `higher_is_better` and `return_stats` \
             apply to the RANSAC method (method=8) only"
        )));
    }
    Ok(())
}
