//! RANSAC driver configuration.

/// Top-level configuration for the generic [`super::run`] driver.
///
/// The canonical geometry estimators (`pose::ransac_*`, `pnp::solve_pnp_ransac`)
/// take their own domain parameter structs with explicit coordinate units.
/// `RansacConfig` is for custom [`super::Estimator`] compositions.
#[derive(Debug, Clone)]
pub struct RansacConfig {
    /// Hard cap on hypotheses drawn before the driver returns the best so far.
    pub max_iterations: usize,
    /// Target probability that at least one drawn sample is all-inlier.
    /// Used to adapt `max_iterations` downwards once a high-inlier hypothesis lands.
    /// A value outside `(0, 1)`, or NaN, disables adaptive stopping, so the
    /// driver draws all `max_iterations` samples.
    pub confidence: f64,
    /// LO-RANSAC: refit each new best minimal hypothesis that gains support
    /// on its own inliers ([`super::Estimator::refit`]) during sampling. On
    /// by default; `false` gives plain RANSAC, where the estimator's refit
    /// runs only through `lo_every` and the final refit.
    pub local_optimization: bool,
    /// Also run a local-optimisation refit every `lo_every` *accepted*
    /// hypotheses; `0` disables this periodic refit. It does not disable
    /// LO-RANSAC (see [`Self::local_optimization`]). A hypothesis counts as
    /// accepted when it replaces the incumbent, which LO-RANSAC's polished
    /// models make rarer than in plain RANSAC.
    pub lo_every: u32,
}

/// Whether `confidence` is a usable RANSAC success probability.
///
/// Adaptive stopping needs `ln(1 - confidence)` to be finite and negative,
/// which holds exactly for finite values strictly between zero and one. The
/// PnP and two-view entry points reject any other value, and so do the Python
/// bindings; the generic driver instead treats it as "never stop early" (see
/// [`RansacConfig::confidence`]).
///
/// # Arguments
///
/// * `confidence` - Target probability that at least one drawn sample is
///   all-inlier.
///
/// # Returns
///
/// `true` if `confidence` is finite and `0 < confidence < 1`.
///
/// # Errors
///
/// This function is infallible.
///
/// # Example
///
/// ```rust
/// use kornia_3d::ransac::is_valid_confidence;
///
/// assert!(is_valid_confidence(0.999));
/// assert!(!is_valid_confidence(1.0));
/// assert!(!is_valid_confidence(f64::NAN));
/// ```
#[inline]
pub fn is_valid_confidence(confidence: f64) -> bool {
    confidence.is_finite() && confidence > 0.0 && confidence < 1.0
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            confidence: 0.9999,
            local_optimization: true,
            lo_every: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_finite_confidences_strictly_inside_the_unit_interval_are_valid() {
        for confidence in [f64::MIN_POSITIVE, 0.5, 0.99, 1.0 - f64::EPSILON] {
            assert!(is_valid_confidence(confidence), "{confidence}");
        }
        for confidence in [0.0, -0.0, 1.0, -0.1, 1.5, f64::NAN, f64::INFINITY] {
            assert!(!is_valid_confidence(confidence), "{confidence}");
        }
    }
}
