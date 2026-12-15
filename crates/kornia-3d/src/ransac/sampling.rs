//! Uniform and progressive sampling for the geometry RANSAC presets.
//!
//! Use [`Guidance::default()`] for uniform draws. For PROSAC (Chum and
//! Matas, CVPR 2005), supply matches in best-first order or pass one finite
//! score per input match. Ranking is stable and masks always refer to the
//! original inputs. Only the order matters, not the magnitude of the scores.
//!
//! PROSAC expands a ranked prefix, admitting an extra match on each draw
//! until a model has minimal support. Unused draws for each skipped prefix
//! are discarded, so even the first successful draw releases its newest
//! match on the next draw. It uses the preset's adaptive stopping
//! rule, without a separate prefix-based termination test.
//!
//! # Stopping
//!
//! The adaptive cap estimates the probability of drawing an all-inlier
//! sample from the best consensus found so far. Under pure PROSAC this
//! uniform bound is a heuristic and can be optimistic for poor rankings.
//! With a positive [`ProsacParams::uniform_fraction`], the bound counts only
//! the probability of success through uniform draws. In all modes, the draw
//! budget may end the run earlier and a large incorrect consensus can
//! tighten the cap.
//!
//! # Example
//!
//! ```
//! use kornia_3d::ransac::{Guidance, ProsacParams, Sampling, Scores};
//!
//! let ordered = Guidance {
//!     sampling: Sampling::Prosac(ProsacParams::default()),
//!     scores: None, // Input matches are already ordered best first.
//! };
//! let distances = [0.7, 0.1, 0.2, 0.4];
//! let ranked = Guidance {
//!     scores: Some(Scores::LowerIsBetter(&distances)),
//!     ..ordered
//! };
//! assert!(ranked.validate(distances.len()).is_ok());
//! ```

use std::cmp::Ordering;

/// How a RANSAC preset draws its minimal samples.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Sampling {
    /// Choose PROSAC for homography with scores and uniform sampling otherwise.
    /// Other presets require explicit PROSAC to accept scores.
    #[default]
    Auto,
    /// Uniform sampling without replacement. Rejects scores.
    Uniform,
    /// PROSAC: progressive sampling from a quality ranking. Uses input order when scores are omitted.
    Prosac(ProsacParams),
}

impl Sampling {
    /// Check the sampler before supplying any correspondences.
    ///
    /// # Arguments
    ///
    /// * `self` - The requested sampling strategy.
    ///
    /// # Returns
    ///
    /// `Ok(())` for uniform or automatic sampling, or for valid PROSAC parameters.
    ///
    /// # Errors
    ///
    /// Returns [`GuidanceError::InvalidParameter`] for an out-of-range or
    /// non-finite parameter.
    pub fn validate(&self) -> Result<(), GuidanceError> {
        match self {
            Self::Auto | Self::Uniform => Ok(()),
            Self::Prosac(params) => params.validate(),
        }
    }
}

/// Parameters of [`Sampling::Prosac`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProsacParams {
    /// Growth horizon T_N, at least 1. Sampling becomes uniform after at
    /// most T_N − 1 progressive draws (immediately for 1). Default 100 000.
    /// Until a model has at least as many inliers as a minimal sample,
    /// each progressive draw admits one more match. If this exhausts the
    /// ranking, sampling becomes uniform to avoid forcing the last match.
    pub max_prosac_draws: usize,
    /// λ: probability, in `[0, 1]`, that a draw is uniform over all
    /// observations instead of progressive. With λ > 0 the adaptive cap
    /// counts only the uniform share of the draws (see the module
    /// documentation). Default 0.
    pub uniform_fraction: f64,
}

impl ProsacParams {
    /// T_N = 100 000 and no uniform share.
    pub const DEFAULT: Self = Self {
        max_prosac_draws: 100_000,
        uniform_fraction: 0.0,
    };

    /// Check the PROSAC growth horizon and uniform draw probability.
    ///
    /// # Arguments
    ///
    /// * `self` - The parameters to check.
    ///
    /// # Returns
    ///
    /// `Ok(())` for a positive horizon and a finite probability in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`GuidanceError::InvalidParameter`] when `max_prosac_draws` is
    /// zero or `uniform_fraction` is not a finite value in `[0, 1]`.
    pub fn validate(&self) -> Result<(), GuidanceError> {
        if self.max_prosac_draws == 0 {
            return Err(GuidanceError::InvalidParameter {
                name: "max_prosac_draws",
                value: 0.0,
                reason: "must be at least 1",
            });
        }
        validate_uniform_fraction(self.uniform_fraction)
    }
}

impl Default for ProsacParams {
    /// Use the full progressive schedule with no uniform mixture.
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Per-correspondence match quality, with an explicit orientation.
///
/// Only the ranking of the values matters.
#[derive(Clone, Copy, Debug)]
pub enum Scores<'a> {
    /// Lower values are better, e.g. the SNN ratio.
    LowerIsBetter(&'a [f64]),
    /// Higher values are better, e.g. a matcher confidence.
    HigherIsBetter(&'a [f64]),
}

impl Scores<'_> {
    /// The raw values.
    #[inline]
    fn values(&self) -> &[f64] {
        match self {
            Self::LowerIsBetter(values) | Self::HigherIsBetter(values) => values,
        }
    }

    /// Sort sampleable observation indices best first. Stable sorting preserves
    /// input order for ties, including signed zeros. Scores are finite
    /// after guidance validation.
    pub(crate) fn sort_indices(&self, order: &mut [usize]) {
        let values = self.values();
        order.sort_by(|&i, &j| {
            let cmp = values[i].partial_cmp(&values[j]).unwrap_or(Ordering::Equal);
            match self {
                Self::LowerIsBetter(_) => cmp,
                Self::HigherIsBetter(_) => cmp.reverse(),
            }
        });
    }
}

/// A sampling strategy and optional per-correspondence scores.
#[derive(Clone, Copy, Debug, Default)]
pub struct Guidance<'a> {
    /// The sampler.
    pub sampling: Sampling,
    /// PROSAC uses best-first input order for `None`. Otherwise it ranks the
    /// input using these scores, preserving input order for ties. Uniform
    /// sampling requires `None`.
    pub scores: Option<Scores<'a>>,
}

impl Guidance<'_> {
    /// Resolve the preset's default before validating the correspondence data.
    pub(crate) fn resolve(
        mut self,
        n: usize,
        scored_default: Sampling,
    ) -> Result<Self, GuidanceError> {
        if self.sampling == Sampling::Auto {
            self.sampling = if self.scores.is_some() {
                scored_default
            } else {
                Sampling::Uniform
            };
        }
        self.validate(n)?;
        Ok(self)
    }

    /// Check the sampler and scores independently of the estimator.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of original correspondences, before any filtering by PnP.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the sampler parameters and any scores are valid for `n` inputs.
    /// With [`Sampling::Auto`], only homography accepts scores at run time.
    ///
    /// # Errors
    ///
    /// Returns, in this order of checks:
    /// - [`GuidanceError::InvalidParameter`] for an invalid sampler parameter;
    /// - [`GuidanceError::UnexpectedScores`] for scores with uniform sampling;
    /// - [`GuidanceError::ScoresLengthMismatch`] when scores are given for a
    ///   different number of correspondences;
    /// - [`GuidanceError::NonFiniteScore`] for a NaN or infinite score.
    pub fn validate(&self, n: usize) -> Result<(), GuidanceError> {
        self.sampling.validate()?;
        if let Some(scores) = &self.scores {
            if matches!(self.sampling, Sampling::Uniform) {
                return Err(GuidanceError::UnexpectedScores);
            }
            let values = scores.values();
            if values.len() != n {
                return Err(GuidanceError::ScoresLengthMismatch {
                    expected: n,
                    got: values.len(),
                });
            }
            if let Some((index, &value)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(GuidanceError::NonFiniteScore { index, value });
            }
        }
        Ok(())
    }
}

/// Invalid [`Guidance`].
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum GuidanceError {
    /// Uniform sampling does not use a ranking.
    #[error("scores require PROSAC sampling")]
    UnexpectedScores,
    /// The scores do not match the correspondences one to one.
    #[error("expected {expected} scores, got {got}")]
    ScoresLengthMismatch {
        /// Number of correspondences.
        expected: usize,
        /// Number of scores.
        got: usize,
    },
    /// A score is NaN or infinite.
    #[error("score {index} is not finite: {value}")]
    NonFiniteScore {
        /// Index of the first such score.
        index: usize,
        /// Its value.
        value: f64,
    },
    /// A sampler parameter is out of range.
    #[error("invalid {name} = {value}: {reason}")]
    InvalidParameter {
        /// The parameter.
        name: &'static str,
        /// Its value.
        value: f64,
        /// The valid range.
        reason: &'static str,
    },
}

/// `uniform_fraction` must be a finite value in `[0, 1]`.
fn validate_uniform_fraction(lambda: f64) -> Result<(), GuidanceError> {
    if lambda.is_finite() && (0.0..=1.0).contains(&lambda) {
        Ok(())
    } else {
        Err(GuidanceError::InvalidParameter {
            name: "uniform_fraction",
            value: lambda,
            reason: "must be finite and in [0, 1]",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_bad_scores_and_parameters() {
        let s = [0.1, 0.2];
        let g = |sampling, scores| Guidance { sampling, scores };
        assert_eq!(
            g(Sampling::Prosac(ProsacParams::DEFAULT), None).validate(2),
            Ok(())
        );
        assert_eq!(
            g(Sampling::Uniform, Some(Scores::LowerIsBetter(&s))).validate(2),
            Err(GuidanceError::UnexpectedScores)
        );
        let prosac = Sampling::Prosac(ProsacParams::DEFAULT);
        assert_eq!(
            g(prosac, Some(Scores::LowerIsBetter(&s))).validate(3),
            Err(GuidanceError::ScoresLengthMismatch {
                expected: 3,
                got: 2
            })
        );
        let nan = [0.1, f64::NAN];
        assert!(matches!(
            g(prosac, Some(Scores::LowerIsBetter(&nan))).validate(2),
            Err(GuidanceError::NonFiniteScore { index: 1, .. })
        ));
        let bad = ProsacParams {
            max_prosac_draws: 0,
            ..ProsacParams::DEFAULT
        };
        assert!(matches!(
            g(Sampling::Prosac(bad), Some(Scores::LowerIsBetter(&s))).validate(2),
            Err(GuidanceError::InvalidParameter {
                name: "max_prosac_draws",
                ..
            })
        ));
        let lam = ProsacParams {
            uniform_fraction: 1.5,
            ..ProsacParams::DEFAULT
        };
        assert!(g(Sampling::Prosac(lam), Some(Scores::LowerIsBetter(&s)))
            .validate(2)
            .is_err());
        for bad in [f64::NAN, f64::INFINITY, -0.1] {
            let l = ProsacParams {
                uniform_fraction: bad,
                ..ProsacParams::DEFAULT
            };
            assert!(matches!(
                l.validate(),
                Err(GuidanceError::InvalidParameter {
                    name: "uniform_fraction",
                    ..
                })
            ));
        }
        assert_eq!(Guidance::default().validate(5), Ok(()));
    }

    #[test]
    fn ranking_is_stable_best_first_and_oriented() {
        let rank = |scores: Scores<'_>| {
            let mut indices: Vec<_> = (0..scores.values().len()).collect();
            scores.sort_indices(&mut indices);
            indices
        };
        let rank_order = |values: &[f64]| rank(Scores::LowerIsBetter(values));
        assert_eq!(rank_order(&[0.3, 0.1, 0.3, -0.0, 0.0]), vec![3, 4, 1, 0, 2]);
        assert_eq!(
            rank(Scores::HigherIsBetter(&[1.0, 3.0, 2.0])),
            vec![1, 2, 0]
        );
        assert_eq!(rank_order(&[5.0; 4]), vec![0, 1, 2, 3]);
    }
}
