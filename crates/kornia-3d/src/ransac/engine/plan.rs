//! Which sampler a preset's run uses, chosen once per run.
//!
//! [`SamplerPlan`] turns a validated [`Guidance`] into a concrete sampler
//! type and hands it to a [`RunWith`], so every sampler gets its own
//! monomorphized loop and uniform sampling runs exactly the code it ran
//! before guided sampling existed.

use super::prosac::ProsacDraw;
use super::MinimalSampler;
use crate::ransac::sampling::{Guidance, GuidanceError, Sampling};
use rand::{Rng, RngExt};

/// Draws uniformly with probability `lambda`, from the guided sampler
/// otherwise.
///
/// Every draw consumes one `f64` from the RNG for the choice. A uniform draw
/// does not advance the guided sampler, which therefore counts only its own
/// draws (PROSAC's schedule).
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
    /// Choose one sampler for the entire draw. Uniform draws leave the ranked prefix unchanged.
    #[inline]
    fn sample(&mut self, rng: &mut R, population: usize, support: usize, out: &mut [usize]) {
        if rng.random::<f64>() < self.lambda {
            self.uniform.sample(rng, population, support, out);
        } else {
            self.guided.sample(rng, population, support, out);
        }
    }
}

/// A run that can be performed with any sampler.
pub(crate) trait RunWith<R> {
    /// The run's result.
    type Output;

    /// Perform the run with `sampler`.
    fn run<S: MinimalSampler<R>>(self, sampler: S) -> Self::Output;
}

/// Validated once per run so the inner loop uses a concrete sampler.
pub(crate) enum SamplerPlan {
    Uniform,
    Prosac {
        draw: ProsacDraw,
        uniform_fraction: f64,
    },
}

impl SamplerPlan {
    /// Rank only the sampleable observations, retaining original indices.
    pub(crate) fn new(
        guidance: &Guidance<'_>,
        n: usize,
        sample_size: usize,
        valid: Option<&[usize]>,
    ) -> Result<Self, GuidanceError> {
        let guidance = guidance.resolve(n, Sampling::Uniform)?;
        Ok(Self::from_validated(&guidance, n, sample_size, valid))
    }

    /// Build after input filtering, using guidance already checked against
    /// the original correspondence count `n`.
    pub(crate) fn from_validated(
        guidance: &Guidance<'_>,
        n: usize,
        sample_size: usize,
        valid: Option<&[usize]>,
    ) -> Self {
        match guidance.sampling {
            Sampling::Auto | Sampling::Uniform => Self::Uniform,
            Sampling::Prosac(params) => {
                let horizon = params.max_prosac_draws;
                let draw = match (guidance.scores, valid) {
                    (None, None) => ProsacDraw::presorted(n, sample_size, horizon),
                    (scores, valid) => {
                        let mut order = valid.map_or_else(|| (0..n).collect(), <[usize]>::to_vec);
                        if let Some(scores) = scores {
                            scores.sort_indices(&mut order);
                        }
                        ProsacDraw::new(order, sample_size, horizon)
                    }
                };
                Self::Prosac {
                    draw,
                    uniform_fraction: params.uniform_fraction,
                }
            }
        }
    }

    /// The uniform share to count in the adaptive cap, or zero to use the
    /// preset's ordinary adaptive bound.
    pub(crate) fn uniform_fraction(&self) -> f64 {
        match self {
            Self::Uniform => 0.0,
            Self::Prosac {
                uniform_fraction, ..
            } => *uniform_fraction,
        }
    }

    /// Select the concrete sampler once so pure PROSAC draws consume no mixture coin flips.
    pub(crate) fn run<R: Rng, U: MinimalSampler<R>, W: RunWith<R>>(
        self,
        uniform: U,
        w: W,
    ) -> W::Output {
        match self {
            Self::Uniform => w.run(uniform),
            Self::Prosac {
                draw,
                uniform_fraction,
            } => {
                if uniform_fraction > 0.0 {
                    w.run(Mixed::new(draw, uniform, uniform_fraction))
                } else {
                    w.run(draw)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::engine::UniformDraw;
    use crate::ransac::{ProsacParams, Scores};
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn mixture_with_lambda_one_equals_uniform_after_the_coin() {
        let guided = ProsacDraw::new((0..20).collect(), 4, 100_000);
        let mut mixed = Mixed::new(guided, UniformDraw, 1.0);
        let mut mixed_rng = StdRng::seed_from_u64(9);
        let mut plain_rng = StdRng::seed_from_u64(9);
        let (mut a, mut b) = ([0usize; 4], [0usize; 4]);
        for _ in 0..100 {
            MinimalSampler::sample(&mut mixed, &mut mixed_rng, 20, 0, &mut a);
            let _coin: f64 = plain_rng.random();
            UniformDraw.sample(&mut plain_rng, 20, 0, &mut b);
            assert_eq!(a, b);
        }
        assert_eq!(mixed_rng.random::<u64>(), plain_rng.random::<u64>());
    }

    #[test]
    fn first_sample_uses_best_sampleable_indices() {
        let scores = [0.9, 0.1, 0.5, 0.3];
        let valid = [0, 2, 3];
        for (scores, subset, expected) in [
            (None, None, [0, 1]),
            (None, Some(valid.as_slice()), [0, 2]),
            (Some(Scores::LowerIsBetter(&scores)), None, [1, 3]),
            (
                Some(Scores::LowerIsBetter(&scores)),
                Some(valid.as_slice()),
                [3, 2],
            ),
        ] {
            let guidance = Guidance {
                sampling: Sampling::Prosac(ProsacParams::DEFAULT),
                scores,
            };
            let plan = SamplerPlan::new(&guidance, 4, 2, subset).unwrap();
            let SamplerPlan::Prosac { mut draw, .. } = plan else {
                unreachable!()
            };
            let mut out = [0; 2];
            draw.sample(&mut StdRng::seed_from_u64(4), 4, 0, &mut out);
            assert_eq!(out, expected);
        }
    }
}
