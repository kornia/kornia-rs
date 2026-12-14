//! How the RANSAC presets draw their minimal samples.
//!
//! Every preset samples uniformly by default. The `_guided` entry points of
//! [`crate::pose`] and [`crate::pnp`] take a [`Guidance`] that selects
//! another [`Sampling`] and carries the per-correspondence [`Scores`] it
//! needs:
//!
//! - [`Sampling::Prosac`]: PROSAC (Chum and Matas, CVPR 2005), progressive sampling from a quality ranking.
//! - [`Sampling::Bansac`]: BANSAC (Piedade and Miraldo, ICCV 2023): sampling
//!   weighted by per-correspondence inlier probabilities that a dynamic
//!   Bayesian network updates after every draw.
//!
//! # Stopping
//!
//! Every sampler stops on the preset's adaptive cap, whose bound assumes
//! uniform sampling:
//!
//! | Configuration | What stopping at `confidence` means |
//! |---|---|
//! | Uniform | the conventional RANSAC bound: with probability `confidence`, an all-inlier minimal sample was drawn |
//! | Guided, `uniform_fraction == 0` | a heuristic: the uniform bound applied to a non-uniform sampler; it can be optimistic under an adversarial ranking |
//! | Guided, `uniform_fraction > 0` | conservative: the cap counts only the uniform share of the draws, so the same statement holds whatever the ranking |
//! | BANSAC `stop_threshold` | a heuristic convergence test of the sampler, independent of `confidence` |
//!
//! Each statement is about drawing an all-inlier sample, not about recovering
//! the correct model, and it is conditional on the inlier count the cap was
//! computed from: the best model found so far. A large wrong consensus
//! tightens the cap under any sampler.
//!
//! A ranking has, empirically, worked best with a looser match filter: in the
//! RANSAC in 2025 tutorial the best SNN ratio moved from 0.8 to 0.85 with
//! PROSAC. That is an observation, not a requirement of PROSAC.

use std::cmp::Ordering;

/// How a RANSAC preset draws its minimal samples.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Sampling {
    /// Uniform sampling without replacement.
    #[default]
    Uniform,
    /// PROSAC: progressive sampling from a quality ranking. Requires scores.
    Prosac(ProsacParams),
    /// BANSAC: sampling weighted by per-observation inlier probabilities that
    /// a dynamic Bayesian network updates after every draw.
    Bansac(BansacParams),
}

impl Sampling {
    /// Check the sampler's parameters, without any data.
    ///
    /// # Errors
    ///
    /// Returns [`GuidanceError::InvalidParameter`] for an out-of-range or
    /// non-finite parameter.
    pub fn validate(&self) -> Result<(), GuidanceError> {
        match self {
            Self::Uniform => Ok(()),
            Self::Prosac(params) => params.validate(),
            Self::Bansac(params) => params.validate(),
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

    /// Check the parameters.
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
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Parameters of [`Sampling::Bansac`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BansacParams {
    /// Which draws update the probabilities. Default
    /// [`BansacFeedback::EveryDraw`].
    pub feedback: BansacFeedback,
    /// Initial inlier probabilities. Default [`BansacPrior::Flat`].
    pub prior: BansacPrior,
    /// τ of the BANSAC stopping rule, in `(0, 1)`: stop once at least as
    /// many observations have an inlier probability below τ as the best
    /// model has outliers. `None` (default) disables the rule. The paper uses
    /// 0.01 for BANSAC and 0.1 with a ranked prior.
    pub stop_threshold: Option<f64>,
    /// λ, as in [`ProsacParams::uniform_fraction`]. Default 0.
    pub uniform_fraction: f64,
}

impl BansacParams {
    /// Every draw votes, flat prior, no stopping rule, no uniform share.
    pub const DEFAULT: Self = Self {
        feedback: BansacFeedback::EveryDraw,
        prior: BansacPrior::Flat,
        stop_threshold: None,
        uniform_fraction: 0.0,
    };

    /// Check the parameters.
    ///
    /// # Errors
    ///
    /// Returns [`GuidanceError::InvalidParameter`] when `stop_threshold` is
    /// not a finite value in `(0, 1)` or `uniform_fraction` is not a finite
    /// value in `[0, 1]`.
    pub fn validate(&self) -> Result<(), GuidanceError> {
        if let Some(tau) = self.stop_threshold
            && !(tau.is_finite() && tau > 0.0 && tau < 1.0)
        {
            return Err(GuidanceError::InvalidParameter {
                name: "stop_threshold",
                value: tau,
                reason: "must be finite and strictly between 0 and 1",
            });
        }
        validate_uniform_fraction(self.uniform_fraction)
    }
}

impl Default for BansacParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Which draws update BANSAC's probabilities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BansacFeedback {
    /// The paper: every draw's best minimal model votes. Raw candidates are
    /// scored in full (no pruning), so every draw has a vote.
    #[default]
    EveryDraw,
    /// Only a raw candidate that sets a new record votes: one that beats the
    /// best raw score so far, or the best model when the preset runs without
    /// local optimization. Pruning stays on.
    RecordOnly,
}

/// Initial inlier probabilities of BANSAC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BansacPrior {
    /// 0.5 for every observation.
    #[default]
    Flat,
    /// P-BANSAC: from the score ranking, linearly from 0.95 for the best
    /// observation to 0.05 for the worst; tied scores share their average
    /// rank. Requires scores.
    Ranked,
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

    /// Rank positions in the sampleable subset. Stable sorting preserves
    /// input order for ties, including signed zeros. Scores are finite
    /// after guidance validation.
    pub(crate) fn rank_order(&self, valid: Option<&[usize]>) -> Vec<usize> {
        let values = self.values();
        let mut order: Vec<_> = (0..valid.map_or(values.len(), <[usize]>::len)).collect();
        let score = |i: usize| values[valid.map_or(i, |indices| indices[i])];
        order.sort_by(|&i, &j| {
            let cmp = score(i).partial_cmp(&score(j)).unwrap_or(Ordering::Equal);
            match self {
                Self::LowerIsBetter(_) => cmp,
                Self::HigherIsBetter(_) => cmp.reverse(),
            }
        });
        order
    }

    /// Zero-based ranks in sampleable order, averaging ties.
    pub(crate) fn average_ranks(&self, valid: Option<&[usize]>) -> Vec<f64> {
        let order = self.rank_order(valid);
        let mut ranks = vec![0.0; order.len()];
        let score = |i: usize| self.values()[valid.map_or(i, |indices| indices[i])];
        let mut start = 0;
        while start < order.len() {
            let value = score(order[start]);
            let mut end = start + 1;
            while end < order.len() && score(order[end]) == value {
                end += 1;
            }
            let mean = (start + end - 1) as f64 / 2.0;
            for &index in &order[start..end] {
                ranks[index] = mean;
            }
            start = end;
        }
        ranks
    }
}

/// A [`Sampling`] and the scores it needs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Guidance<'a> {
    /// The sampler.
    pub sampling: Sampling,
    /// One score per correspondence. Required by [`Sampling::Prosac`] and by
    /// [`Sampling::Bansac`] with [`BansacPrior::Ranked`]. Validated whenever
    /// given, and otherwise ignored by samplers that do not rank.
    pub scores: Option<Scores<'a>>,
}

impl Guidance<'_> {
    /// Check the guidance for a run over `n` correspondences.
    ///
    /// # Errors
    ///
    /// Returns, in this order of checks:
    /// - [`GuidanceError::InvalidParameter`] for an invalid sampler parameter;
    /// - [`GuidanceError::ScoresLengthMismatch`] when scores are given for a
    ///   different number of correspondences;
    /// - [`GuidanceError::NonFiniteScore`] for a NaN or infinite score;
    /// - [`GuidanceError::MissingScores`] when the sampler ranks and no scores
    ///   are given.
    pub fn validate(&self, n: usize) -> Result<(), GuidanceError> {
        self.sampling.validate()?;
        if let Some(scores) = &self.scores {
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
        if self.scores.is_none() {
            let sampler = match self.sampling {
                Sampling::Prosac(_) => Some("PROSAC"),
                Sampling::Bansac(BansacParams {
                    prior: BansacPrior::Ranked,
                    ..
                }) => Some("BANSAC (ranked prior)"),
                _ => None,
            };
            if let Some(sampler) = sampler {
                return Err(GuidanceError::MissingScores { sampler });
            }
        }
        Ok(())
    }
}

/// Invalid [`Guidance`].
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum GuidanceError {
    /// The sampler ranks correspondences but no scores were given.
    #[error("{sampler} sampling needs per-correspondence scores")]
    MissingScores {
        /// The sampler that needs them.
        sampler: &'static str,
    },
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
            Err(GuidanceError::MissingScores { sampler: "PROSAC" })
        );
        assert_eq!(
            g(Sampling::Uniform, Some(Scores::LowerIsBetter(&s))).validate(3),
            Err(GuidanceError::ScoresLengthMismatch {
                expected: 3,
                got: 2
            })
        );
        let nan = [0.1, f64::NAN];
        assert!(matches!(
            g(Sampling::Uniform, Some(Scores::LowerIsBetter(&nan))).validate(2),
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
        let tau = BansacParams {
            stop_threshold: Some(1.0),
            ..BansacParams::DEFAULT
        };
        assert!(g(Sampling::Bansac(tau), None).validate(2).is_err());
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
            let t = BansacParams {
                stop_threshold: Some(bad),
                ..BansacParams::DEFAULT
            };
            assert!(matches!(
                t.validate(),
                Err(GuidanceError::InvalidParameter {
                    name: "stop_threshold",
                    ..
                })
            ));
        }
        // A ranked BANSAC with bad parameters reports the parameter, even
        // without scores.
        let bad_ranked = BansacParams {
            prior: BansacPrior::Ranked,
            uniform_fraction: 2.0,
            ..BansacParams::DEFAULT
        };
        assert!(matches!(
            g(Sampling::Bansac(bad_ranked), None).validate(2),
            Err(GuidanceError::InvalidParameter {
                name: "uniform_fraction",
                ..
            })
        ));
        let ranked = BansacParams {
            prior: BansacPrior::Ranked,
            ..BansacParams::DEFAULT
        };
        assert_eq!(
            g(Sampling::Bansac(ranked), None).validate(2),
            Err(GuidanceError::MissingScores {
                sampler: "BANSAC (ranked prior)"
            })
        );
        assert_eq!(Guidance::default().validate(5), Ok(()));
    }

    #[test]
    fn ranking_is_stable_best_first_and_oriented() {
        let rank_order = |values: &[f64]| Scores::LowerIsBetter(values).rank_order(None);
        let average_ranks = |values: &[f64]| Scores::LowerIsBetter(values).average_ranks(None);
        assert_eq!(rank_order(&[0.3, 0.1, 0.3, -0.0, 0.0]), vec![3, 4, 1, 0, 2]);
        assert_eq!(
            Scores::HigherIsBetter(&[1.0, 3.0, 2.0]).rank_order(None),
            vec![1, 2, 0]
        );
        assert_eq!(
            Scores::HigherIsBetter(&[1.0, 3.0, 2.0, 1.0]).average_ranks(Some(&[0, 2, 3])),
            vec![1.5, 0.0, 1.5]
        );
        assert_eq!(rank_order(&[5.0; 4]), vec![0, 1, 2, 3]);
        assert_eq!(
            average_ranks(&[0.2, 0.1, 0.2, 0.9]),
            vec![1.5, 0.0, 1.5, 3.0]
        );
        assert_eq!(average_ranks(&[7.0; 3]), vec![1.0; 3]);
    }
}
