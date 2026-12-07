//! Which sampler a preset's run uses, chosen once per run.
//!
//! [`SamplerPlan`] turns a validated [`Guidance`] into a concrete sampler
//! type and hands it to a [`RunWith`], so every sampler gets its own
//! monomorphized loop and uniform sampling runs exactly the code it ran
//! before guided sampling existed.

use super::bansac::{ranked_prior, BansacDraw};
use super::prosac::ProsacDraw;
use super::MinimalSampler;
use crate::ransac::sampling::{
    average_ranks, rank_order, BansacParams, BansacPrior, Guidance, GuidanceError, Sampling,
};
use rand::{Rng, RngExt};

/// Draws uniformly with probability `lambda`, from the guided sampler
/// otherwise.
///
/// Every draw consumes one `f64` from the RNG for the choice. A uniform draw
/// does not advance the guided sampler, which therefore counts only its own
/// draws (PROSAC's schedule). Feedback goes to the guided sampler, which
/// learns from the uniform draws too.
pub(crate) struct Mixed<G, U> {
    guided: G,
    uniform: U,
    lambda: f64,
}

impl<G, U> Mixed<G, U> {
    /// Mix `guided` with `uniform` at the uniform share `lambda`.
    pub(crate) fn new(guided: G, uniform: U, lambda: f64) -> Self {
        Self {
            guided,
            uniform,
            lambda,
        }
    }
}

impl<R: Rng, G: MinimalSampler<R>, U: MinimalSampler<R>> MinimalSampler<R> for Mixed<G, U> {
    const OBSERVES: bool = G::OBSERVES;

    #[inline]
    fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]) {
        if rng.random::<f64>() < self.lambda {
            self.uniform.sample(rng, population, out);
        } else {
            self.guided.sample(rng, population, out);
        }
    }

    #[inline]
    fn needs_exhaustive_scores(&self) -> bool {
        self.guided.needs_exhaustive_scores()
    }

    #[inline]
    fn observe_candidate(&mut self, mask: &[bool], support: usize, record: bool) {
        self.guided.observe_candidate(mask, support, record);
    }

    #[inline]
    fn end_draw(&mut self, best: Option<(&[bool], usize)>) {
        self.guided.end_draw(best);
    }

    #[inline]
    fn converged(&self) -> bool {
        self.guided.converged()
    }
}

/// A run that can be performed with any sampler.
pub(crate) trait RunWith<R> {
    /// The run's result.
    type Output;

    /// Perform the run with `sampler`.
    fn run<S: MinimalSampler<R>>(self, sampler: S) -> Self::Output;
}

/// The sampler of one run.
enum PlanKind {
    Uniform,
    Prosac {
        order: Vec<usize>,
        max_draws: usize,
    },
    Bansac {
        params: BansacParams,
        prior: Vec<f64>,
        valid: Option<Vec<usize>>,
    },
}

/// The sampler of one preset run, prepared from a [`Guidance`].
pub(crate) struct SamplerPlan {
    kind: PlanKind,
    sample_size: usize,
    /// Number of observations.
    n: usize,
    /// The support the caller requires of a model.
    min_support: usize,
    /// The uniform share λ of a guided sampler; 0 for none.
    lambda: f64,
}

impl SamplerPlan {
    /// Validate `guidance` for `n` observations and prepare its sampler for
    /// minimal samples of `sample_size`. `valid`, when given, lists the
    /// sampleable observations (PnP); the sampler then draws only from them.
    /// `min_support` is the support the caller requires of a model.
    ///
    /// # Errors
    ///
    /// Returns the [`GuidanceError`] of [`Guidance::validate`].
    pub(crate) fn new(
        guidance: &Guidance<'_>,
        n: usize,
        sample_size: usize,
        valid: Option<&[usize]>,
        min_support: usize,
    ) -> Result<Self, GuidanceError> {
        guidance.validate(n)?;
        let (kind, lambda) = match guidance.sampling {
            Sampling::Uniform => (PlanKind::Uniform, 0.0),
            Sampling::Prosac(params) => {
                let Some(scores) = guidance.scores else {
                    return Err(GuidanceError::MissingScores { sampler: "PROSAC" });
                };
                let mut order = rank_order(&scores.oriented());
                if let Some(valid) = valid {
                    let mut sampleable = vec![false; n];
                    for &index in valid {
                        sampleable[index] = true;
                    }
                    order.retain(|&index| sampleable[index]);
                }
                (
                    PlanKind::Prosac {
                        order,
                        max_draws: params.max_prosac_draws,
                    },
                    params.uniform_fraction,
                )
            }
            Sampling::Bansac(params) => {
                let sampleable = valid.map_or(n, <[usize]>::len);
                let prior = match params.prior {
                    BansacPrior::Flat => vec![0.5; sampleable],
                    BansacPrior::Ranked => {
                        let Some(scores) = guidance.scores else {
                            return Err(GuidanceError::MissingScores {
                                sampler: "BANSAC (ranked prior)",
                            });
                        };
                        let oriented = scores.oriented();
                        let ranked = match valid {
                            Some(valid) => valid.iter().map(|&index| oriented[index]).collect(),
                            None => oriented,
                        };
                        ranked_prior(&average_ranks(&ranked))
                    }
                };
                (
                    PlanKind::Bansac {
                        params,
                        prior,
                        valid: valid.map(<[usize]>::to_vec),
                    },
                    params.uniform_fraction,
                )
            }
        };
        Ok(Self {
            kind,
            sample_size,
            n,
            min_support,
            lambda,
        })
    }

    /// The uniform share λ to count in the adaptive cap; 0 for plain uniform
    /// sampling and for guided sampling without a uniform share.
    pub(crate) fn uniform_fraction(&self) -> f64 {
        self.lambda
    }

    /// PROSAC's best-first order, after any valid-subset filter.
    #[cfg(test)]
    pub(crate) fn order(&self) -> Option<&[usize]> {
        match &self.kind {
            PlanKind::Prosac { order, .. } => Some(order),
            PlanKind::Uniform | PlanKind::Bansac { .. } => None,
        }
    }

    /// Perform `w` with this plan's sampler, `uniform` being the preset's
    /// uniform sampler (also the uniform branch of a λ mixture).
    pub(crate) fn run<R: Rng, U: MinimalSampler<R>, W: RunWith<R>>(
        self,
        uniform: U,
        w: W,
    ) -> W::Output {
        match self.kind {
            PlanKind::Uniform => w.run(uniform),
            PlanKind::Prosac { order, max_draws } => {
                let prosac = ProsacDraw::new(order, self.sample_size, max_draws);
                if self.lambda > 0.0 {
                    w.run(Mixed::new(prosac, uniform, self.lambda))
                } else {
                    w.run(prosac)
                }
            }
            PlanKind::Bansac {
                params,
                prior,
                valid,
            } => {
                let bansac = BansacDraw::new(params, prior, valid, self.n, self.min_support);
                if self.lambda > 0.0 {
                    w.run(Mixed::new(bansac, uniform, self.lambda))
                } else {
                    w.run(bansac)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::engine::{UniformDraw, ValidIndexSampler};
    use crate::ransac::{ProsacParams, Sampling, Scores};
    use rand::{rngs::StdRng, Rng, RngExt, SeedableRng};

    /// A guided sampler that counts what reaches it.
    #[derive(Default)]
    struct Counting {
        samples: usize,
        observed: usize,
        ends: usize,
    }

    impl<R: Rng> MinimalSampler<R> for Counting {
        const OBSERVES: bool = true;

        fn sample(&mut self, rng: &mut R, population: usize, out: &mut [usize]) {
            self.samples += 1;
            UniformDraw.sample(rng, population, out);
        }

        fn observe_candidate(&mut self, _mask: &[bool], _support: usize, _record: bool) {
            self.observed += 1;
        }

        fn end_draw(&mut self, _best: Option<(&[bool], usize)>) {
            self.ends += 1;
        }

        fn converged(&self) -> bool {
            self.ends >= 2
        }
    }

    #[test]
    fn mixture_with_lambda_one_never_calls_the_guided_sampler() {
        let mut mixed = Mixed::new(Counting::default(), UniformDraw, 1.0);
        let mut rng = StdRng::seed_from_u64(9);
        let mut out = [0usize; 3];
        for _ in 0..100 {
            MinimalSampler::sample(&mut mixed, &mut rng, 10, &mut out);
        }
        assert_eq!(mixed.guided.samples, 0);
    }

    #[test]
    fn mixture_with_lambda_one_equals_uniform_after_the_coin() {
        let mut mixed = Mixed::new(Counting::default(), UniformDraw, 1.0);
        let mut mixed_rng = StdRng::seed_from_u64(9);
        let mut plain_rng = StdRng::seed_from_u64(9);
        let (mut a, mut b) = ([0usize; 4], [0usize; 4]);
        for _ in 0..100 {
            MinimalSampler::sample(&mut mixed, &mut mixed_rng, 20, &mut a);
            let _coin: f64 = plain_rng.random();
            UniformDraw.sample(&mut plain_rng, 20, &mut b);
            assert_eq!(a, b);
        }
        assert_eq!(mixed_rng.random::<u64>(), plain_rng.random::<u64>());
    }

    #[test]
    fn mixture_forwards_feedback_to_the_guided_sampler() {
        let mut mixed = Mixed::new(Counting::default(), UniformDraw, 0.5);
        const { assert!(<Mixed<Counting, UniformDraw> as MinimalSampler<StdRng>>::OBSERVES) };
        MinimalSampler::<StdRng>::observe_candidate(&mut mixed, &[true], 1, true);
        MinimalSampler::<StdRng>::end_draw(&mut mixed, None);
        assert!(!MinimalSampler::<StdRng>::converged(&mixed));
        MinimalSampler::<StdRng>::end_draw(&mut mixed, Some((&[true], 1)));
        assert!(MinimalSampler::<StdRng>::converged(&mixed));
        assert_eq!((mixed.guided.observed, mixed.guided.ends), (1, 2));
    }

    #[test]
    fn mixture_uniform_branch_stays_in_the_valid_subset() {
        let valid = vec![1, 4, 7, 9];
        let prosac = ProsacDraw::new(vec![9, 7, 4, 1], 2, 100_000);
        let uniform = ValidIndexSampler {
            valid_indices: Some(valid.clone()),
        };
        let mut mixed = Mixed::new(prosac, uniform, 0.5);
        let mut rng = StdRng::seed_from_u64(4);
        let mut out = [0usize; 2];
        for _ in 0..500 {
            MinimalSampler::sample(&mut mixed, &mut rng, 10, &mut out);
            assert!(out.iter().all(|i| valid.contains(i)), "{out:?}");
            assert_ne!(out[0], out[1]);
        }
    }

    #[test]
    fn plan_orders_by_score_and_filters_to_valid() {
        let scores = [0.9, 0.1, 0.5, 0.3];
        let guidance = Guidance {
            sampling: Sampling::Prosac(ProsacParams::DEFAULT),
            scores: Some(Scores::LowerIsBetter(&scores)),
        };
        let plan = SamplerPlan::new(&guidance, 4, 2, Some(&[0, 2, 3]), 2).unwrap();
        assert_eq!(plan.order(), Some(&[3, 2, 0][..]));
        let all = SamplerPlan::new(&guidance, 4, 2, None, 2).unwrap();
        assert_eq!(all.order(), Some(&[1, 3, 2, 0][..]));
        assert_eq!(all.uniform_fraction(), 0.0);
        let uniform = SamplerPlan::new(&Guidance::default(), 4, 2, None, 2).unwrap();
        assert_eq!(uniform.order(), None);
    }

    #[test]
    fn plan_rejects_invalid_guidance() {
        let scores = [0.1, 0.2];
        let guidance = Guidance {
            sampling: Sampling::Prosac(ProsacParams::DEFAULT),
            scores: Some(Scores::LowerIsBetter(&scores)),
        };
        assert!(matches!(
            SamplerPlan::new(&guidance, 3, 2, None, 2),
            Err(GuidanceError::ScoresLengthMismatch { .. })
        ));
    }
}
