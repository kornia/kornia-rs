//! RANSAC driver output.

use super::TerminationReason;

/// Result of a generic RANSAC run ([`super::run`] / [`super::run_with_rng`]).
///
/// Holds owned data only — no borrows, no trait objects.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RansacResult<M> {
    /// The returned model, or `None` if no hypothesis produced any inliers:
    /// the best-scoring model after the final refit, then replaced by the
    /// estimator's [`super::Estimator::polish`] if it returns one. A polished
    /// model can score below the model it came from.
    pub model: Option<M>,
    /// Inlier mask of [`Self::model`], aligned to the input sample slice.
    /// Empty iff `model` is `None`.
    pub inliers: Vec<bool>,
    /// Number of minimal samples drawn before the sampling loop stopped.
    pub num_iterations: usize,
    /// Consensus score of [`Self::model`]. Higher is better. Units are defined
    /// by the active [`super::Consensus`] strategy (inlier count for
    /// [`super::ThresholdConsensus`]).
    pub score: f64,
    /// Why the sampling loop stopped.
    pub termination_reason: TerminationReason,
}

impl<M> RansacResult<M> {
    /// Number of inliers in [`Self::inliers`]. O(n) over the mask.
    pub fn inlier_count(&self) -> usize {
        self.inliers.iter().filter(|&&b| b).count()
    }
}
