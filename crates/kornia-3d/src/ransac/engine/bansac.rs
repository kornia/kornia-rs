//! BANSAC (Piedade and Miraldo, "BANSAC: A dynamic BAyesian Network for
//! adaptive SAmple Consensus", ICCV 2023), implemented from the paper and its
//! supplementary material only.
//!
//! Every observation carries a probability of being an inlier, the
//! first-order dynamic Bayesian network of the paper's §4.2, with the
//! conditional probability tables of supplement Table 2 and the γ1 activation
//! of supplement eq. 1. Each update is normalized (supplement Alg. 1 with the
//! normalization folded into every step) and clamped away from 0 and 1.
//! Minimal samples are drawn without replacement with probability
//! proportional to the inlier probabilities (supplement ρ1).

use super::MinimalSampler;
use crate::ransac::{BansacFeedback, BansacParams};
use rand::{Rng, RngExt};

/// Inlier probabilities are clamped to `[P_MIN, 1 − P_MIN]`: without it a
/// perfect model (ε = 1) drives an outlier to exactly 0, and an inlier state
/// of 1 is absorbing under the transition table.
pub(crate) const P_MIN: f64 = 1e-6;

/// Supplement eq. 1: the probability that a model with inlier ratio `eps`
/// classifies an inlier as an inlier, γ1(ε) = 0.62 ε + 0.5 below ε = 0.7143
/// and 0.2 ε + 0.8 above.
#[inline]
pub(crate) fn gamma1(eps: f64) -> f64 {
    if eps < 0.7143 {
        0.62 * eps + 0.5
    } else {
        0.2 * eps + 0.8
    }
}

/// One normalized update of an inlier probability `p` from a model with
/// γ = `gamma` that classified the observation as an inlier or not.
///
/// With P(c = I | x = I) = γ, P(c = I | x = O) = 1 − γ and the transition
/// P(x' = I | x = I) = 1, P(x' = I | x = O, c = I) = 0.2,
/// P(x' = I | x = O, c = O) = 0 (supplement Table 2):
/// - inlier vote: `a = γ p + 0.2 (1 − γ)(1 − p)`, `b = 0.8 (1 − γ)(1 − p)`;
/// - outlier vote: `a = (1 − γ) p`, `b = γ (1 − p)`;
///
/// and `p' = a / (a + b)`, clamped to `[P_MIN, 1 − P_MIN]`.
#[inline]
pub(crate) fn bansac_update(p: f64, inlier: bool, gamma: f64) -> f64 {
    let (a, b) = if inlier {
        (
            gamma * p + 0.2 * (1.0 - gamma) * (1.0 - p),
            0.8 * (1.0 - gamma) * (1.0 - p),
        )
    } else {
        ((1.0 - gamma) * p, gamma * (1.0 - p))
    };
    let total = a + b;
    let updated = if total > 0.0 { a / total } else { p };
    updated.clamp(P_MIN, 1.0 - P_MIN)
}

/// P-BANSAC's prior from the average ranks of the scores (0 = best): a line
/// from 0.95 for the best observation to 0.05 for the worst, written as
/// `0.5 + 0.45 (1 − 2r / (N − 1))` so that the middle rank, and therefore
/// constant scores, give exactly 0.5. A single observation gets 0.95.
pub(crate) fn ranked_prior(average_ranks: &[f64]) -> Vec<f64> {
    let n = average_ranks.len();
    if n <= 1 {
        return vec![0.95; n];
    }
    let span = (n - 1) as f64;
    average_ranks
        .iter()
        .map(|&rank| 0.5 + 0.45 * (1.0 - 2.0 * rank / span))
        .collect()
}

/// Minimal samples of distinct positions drawn by successive sampling
/// without replacement, with probability proportional to the weights.
#[derive(Debug, Default)]
pub(crate) struct WeightedDraw {
    /// Inclusive prefix sums of the weights: position `i` owns the half-open
    /// interval `[prefix[i − 1], prefix[i])`.
    prefix: Vec<f64>,
}

/// Most positions drawn without allocating; larger samples use a vector.
const MAX_STACK_SAMPLE: usize = 16;

/// Redraws of a slot that rounding put on an already picked position before
/// the slot falls back to a uniform draw among the unpicked ones.
const MAX_REDRAWS: usize = 8;

impl WeightedDraw {
    /// Recompute the prefix sums from `weights` (non-negative), reusing the
    /// buffer.
    pub(crate) fn rebuild(&mut self, weights: impl Iterator<Item = f64>) {
        self.prefix.clear();
        let mut sum = 0.0;
        for w in weights {
            sum += w;
            self.prefix.push(sum);
        }
    }

    /// Fill `out` with distinct positions in `0..weights.len()`, each slot
    /// drawn in proportion to the weights of the positions not drawn yet.
    /// `weights` must be the ones of the last [`Self::rebuild`] and hold at
    /// least `out.len()` positions. When no weight remains (or rounding keeps
    /// landing on a drawn position), a slot is drawn uniformly among the
    /// positions not drawn yet.
    pub(crate) fn draw<R: Rng + ?Sized>(&self, rng: &mut R, weights: &[f64], out: &mut [usize]) {
        let mut stack = [0usize; MAX_STACK_SAMPLE];
        let mut heap = Vec::new();
        let picked: &mut [usize] = if out.len() <= MAX_STACK_SAMPLE {
            &mut stack[..out.len()]
        } else {
            heap.resize(out.len(), 0);
            &mut heap
        };
        let n = weights.len().min(self.prefix.len());
        let total = self.prefix.last().copied().unwrap_or(0.0);
        let mut removed = 0.0;
        for slot in 0..out.len() {
            let chosen = &picked[..slot];
            let remaining = total - removed;
            let mut index = None;
            if remaining > 0.0 && remaining.is_finite() {
                for _ in 0..MAX_REDRAWS {
                    let candidate =
                        self.locate(rng.random::<f64>() * remaining, weights, chosen, n);
                    if let Some(candidate) = candidate
                        && chosen.binary_search(&candidate).is_err()
                    {
                        index = Some(candidate);
                        break;
                    }
                }
            }
            let index = index.unwrap_or_else(|| uniform_unpicked(rng, n, chosen));
            removed += weights[index];
            let at = chosen.partition_point(|&p| p < index);
            picked.copy_within(at..slot, at + 1);
            picked[at] = index;
            out[slot] = index;
        }
    }

    /// The position whose interval holds `u`, a point of the line with the
    /// `chosen` positions' intervals removed (`chosen` sorted). Rounding is
    /// clamped to the last position with a positive weight.
    fn locate(&self, mut u: f64, weights: &[f64], chosen: &[usize], n: usize) -> Option<usize> {
        for &p in chosen {
            let start = self.prefix[p] - weights[p];
            if u >= start {
                u += weights[p];
            } else {
                break;
            }
        }
        let mut index = self.prefix[..n].partition_point(|&s| s <= u);
        if index >= n {
            index = (0..n).rev().find(|&i| weights[i] > 0.0)?;
        }
        (weights[index] > 0.0).then_some(index)
    }
}

/// BANSAC over the sampleable observations.
///
/// The state (one inlier probability per sampleable observation) covers only
/// the observations the run can sample: all of them for two-view problems,
/// the valid subset for PnP. Masks reaching the hooks are full-length, and
/// every count the sampler makes (a vote's support, its inlier ratio ε, the
/// τ rule's low-probability count and the incumbent's support) is over the
/// sampleable observations only.
///
/// One update per draw: from the draw's best fully scored raw candidate
/// (largest sampleable support, the first root on ties), or, with
/// [`BansacFeedback::RecordOnly`], its best candidate that set a new record.
/// A draw without such a candidate does not update.
pub(crate) struct BansacDraw {
    params: BansacParams,
    /// Inlier probability of every sampleable observation.
    p: Vec<f64>,
    /// Observation index of every sampleable position, or `None` when every
    /// observation is sampleable.
    valid: Option<Vec<usize>>,
    min_support: usize,
    draw: WeightedDraw,
    /// The draw's vote: a full-length inlier mask.
    vote: Vec<bool>,
    vote_support: usize,
    pending: bool,
    /// Whether the last draw applied an update.
    updated: bool,
    /// Sampleable observations below `stop_threshold` after the last update.
    low_count: usize,
    /// The incumbent's sampleable support at the last draw, if it existed.
    best_support: Option<usize>,
}

impl BansacDraw {
    /// A sampler with the initial probabilities `prior` (one per sampleable
    /// observation) over `n_total` observations, of which `valid` lists the
    /// sampleable ones (`None`: all). `min_support` is the support the caller
    /// requires of a model, below which the τ rule never stops.
    pub(crate) fn new(
        params: BansacParams,
        prior: Vec<f64>,
        valid: Option<Vec<usize>>,
        n_total: usize,
        min_support: usize,
    ) -> Self {
        let mut draw = WeightedDraw::default();
        draw.rebuild(prior.iter().copied());
        Self {
            params,
            p: prior,
            valid,
            min_support,
            draw,
            vote: Vec::with_capacity(n_total),
            vote_support: 0,
            pending: false,
            updated: false,
            low_count: 0,
            best_support: None,
        }
    }

    /// Number of inliers of `mask` among the sampleable observations;
    /// `support` is its total count, the answer when every observation is
    /// sampleable.
    fn sampleable_support(&self, mask: &[bool], support: usize) -> usize {
        match &self.valid {
            None => support,
            Some(valid) => valid.iter().filter(|&&index| mask[index]).count(),
        }
    }
}

impl<R: Rng> MinimalSampler<R> for BansacDraw {
    const OBSERVES: bool = true;

    fn sample(&mut self, rng: &mut R, _population: usize, out: &mut [usize]) {
        self.draw.draw(rng, &self.p, out);
        if let Some(valid) = &self.valid {
            for slot in out.iter_mut() {
                *slot = valid[*slot];
            }
        }
    }

    fn needs_exhaustive_scores(&self) -> bool {
        self.params.feedback == BansacFeedback::EveryDraw
    }

    fn observe_candidate(&mut self, mask: &[bool], support: usize, record: bool) {
        if self.params.feedback == BansacFeedback::RecordOnly && !record {
            return;
        }
        let support = self.sampleable_support(mask, support);
        if !self.pending || support > self.vote_support {
            self.vote.clear();
            self.vote.extend_from_slice(mask);
            self.vote_support = support;
            self.pending = true;
        }
    }

    fn end_draw(&mut self, best: Option<(&[bool], usize)>) {
        self.updated = false;
        if self.pending {
            let gamma = gamma1(self.vote_support as f64 / self.p.len() as f64);
            let tau = self.params.stop_threshold;
            let mut low = 0;
            for (position, p) in self.p.iter_mut().enumerate() {
                let observation = self.valid.as_ref().map_or(position, |v| v[position]);
                *p = bansac_update(*p, self.vote[observation], gamma);
                low += tau.is_some_and(|tau| *p < tau) as usize;
            }
            self.draw.rebuild(self.p.iter().copied());
            self.low_count = low;
            self.updated = true;
            self.pending = false;
        }
        self.best_support = match best {
            Some((mask, support)) if self.updated && self.params.stop_threshold.is_some() => {
                Some(self.sampleable_support(mask, support))
            }
            Some((_, support)) => Some(support),
            None => None,
        };
    }

    fn converged(&self) -> bool {
        self.params.stop_threshold.is_some()
            && self.updated
            && self.best_support.is_some_and(|support| {
                support >= self.min_support
                    && self.low_count >= self.p.len().saturating_sub(support)
            })
    }
}

/// A uniform position among the `n` positions not in `chosen` (sorted).
fn uniform_unpicked<R: Rng + ?Sized>(rng: &mut R, n: usize, chosen: &[usize]) -> usize {
    let free = n.saturating_sub(chosen.len()).max(1);
    let mut index = rng.random_range(0..free);
    for &p in chosen {
        if p <= index {
            index += 1;
        }
    }
    index.min(n.saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn update_matches_the_hand_values() {
        let g = gamma1(0.3);
        assert!((g - 0.686).abs() < 1e-12);
        assert!((bansac_update(0.5, true, g) - 0.7488).abs() < 1e-12);
        assert!((bansac_update(0.5, false, g) - 0.314).abs() < 1e-12);
        assert!((gamma1(0.7143) - (0.2 * 0.7143 + 0.8)).abs() < 1e-12);
        assert_eq!(bansac_update(0.9, false, gamma1(1.0)), P_MIN);
        assert_eq!(bansac_update(1.0 - P_MIN, true, gamma1(1.0)), 1.0 - P_MIN);
    }

    #[test]
    fn ranked_prior_spans_095_to_005_with_tied_ranks_equal() {
        let p = ranked_prior(&[0.0, 1.0, 2.0]);
        assert!((p[0] - 0.95).abs() < 1e-12 && (p[2] - 0.05).abs() < 1e-12);
        assert_eq!(p[1], 0.5);
        for n in [2usize, 3, 4, 7, 1000] {
            let mid = (n - 1) as f64 / 2.0;
            assert!(
                ranked_prior(&vec![mid; n]).iter().all(|&x| x == 0.5),
                "n={n}"
            );
        }
        assert_eq!(ranked_prior(&[0.0]), vec![0.95]);
    }

    fn sampler(weights: &[f64]) -> WeightedDraw {
        let mut draw = WeightedDraw::default();
        draw.rebuild(weights.iter().copied());
        draw
    }

    #[test]
    fn weighted_draw_never_repeats_and_never_picks_zero_weight() {
        let weights = [0.0, 1.0, 1.0, 0.0, 5.0, 1e-9, 3.0];
        let draw = sampler(&weights);
        let mut rng = StdRng::seed_from_u64(1);
        let mut out = [0usize; 4];
        for _ in 0..10_000 {
            draw.draw(&mut rng, &weights, &mut out);
            let mut sorted = out;
            sorted.sort();
            assert!(sorted.windows(2).all(|w| w[0] != w[1]), "{out:?}");
            assert!(!out.contains(&0) && !out.contains(&3), "{out:?}");
        }
    }

    #[test]
    fn first_slot_frequencies_follow_the_weights() {
        let weights = [1.0, 2.0, 3.0, 4.0];
        let draw = sampler(&weights);
        let mut rng = StdRng::seed_from_u64(2);
        let mut counts = [0usize; 4];
        let mut out = [0usize; 1];
        let draws = 200_000;
        for _ in 0..draws {
            draw.draw(&mut rng, &weights, &mut out);
            counts[out[0]] += 1;
        }
        for (i, &count) in counts.iter().enumerate() {
            let freq = count as f64 / draws as f64;
            assert!((freq - weights[i] / 10.0).abs() < 0.005, "{i}: {freq}");
        }
    }

    #[test]
    fn whole_sample_frequencies_match_successive_sampling() {
        let weights = [1.0, 2.0, 3.0];
        let total: f64 = weights.iter().sum();
        let draw = sampler(&weights);
        let mut rng = StdRng::seed_from_u64(3);
        let mut counts = [[0usize; 3]; 3];
        let mut out = [0usize; 2];
        let draws = 300_000;
        for _ in 0..draws {
            draw.draw(&mut rng, &weights, &mut out);
            counts[out[0]][out[1]] += 1;
        }
        for i in 0..3 {
            for j in 0..3 {
                let freq = counts[i][j] as f64 / draws as f64;
                let want = if i == j {
                    0.0
                } else {
                    weights[i] / total * weights[j] / (total - weights[i])
                };
                assert!((freq - want).abs() < 0.005, "({i}, {j}): {freq} vs {want}");
            }
        }
    }

    #[test]
    fn fallback_when_all_remaining_weight_is_zero() {
        let weights = [1.0, 0.0, 0.0];
        let draw = sampler(&weights);
        let mut rng = StdRng::seed_from_u64(4);
        let mut out = [0usize; 2];
        for _ in 0..1000 {
            draw.draw(&mut rng, &weights, &mut out);
            assert_ne!(out[0], out[1]);
            assert!(out.contains(&0), "{out:?}");
        }
    }

    #[test]
    fn n_equal_m_draws_every_position() {
        let weights = [0.2, 0.7, 0.1];
        let draw = sampler(&weights);
        let mut rng = StdRng::seed_from_u64(5);
        let mut out = [0usize; 3];
        for _ in 0..1000 {
            draw.draw(&mut rng, &weights, &mut out);
            let mut sorted = out;
            sorted.sort();
            assert_eq!(sorted, [0, 1, 2]);
        }
    }

    use crate::ransac::engine::MinimalSampler;
    use crate::ransac::{BansacFeedback, BansacParams, BansacPrior};

    fn flat(n: usize, params: BansacParams, min_support: usize) -> BansacDraw {
        BansacDraw::new(params, vec![0.5; n], None, n, min_support)
    }

    fn mask(n: usize, inliers: &[usize]) -> Vec<bool> {
        (0..n).map(|i| inliers.contains(&i)).collect()
    }

    fn observe(s: &mut BansacDraw, m: &[bool], record: bool) {
        let support = m.iter().filter(|&&x| x).count();
        MinimalSampler::<StdRng>::observe_candidate(s, m, support, record);
    }

    fn end(s: &mut BansacDraw, best: Option<(&[bool], usize)>) {
        MinimalSampler::<StdRng>::end_draw(s, best);
    }

    fn converged(s: &BansacDraw) -> bool {
        MinimalSampler::<StdRng>::converged(s)
    }

    #[test]
    fn record_only_ignores_fully_scored_non_records() {
        let m = mask(5, &[0, 1, 2]);
        let lite = BansacParams {
            feedback: BansacFeedback::RecordOnly,
            ..BansacParams::DEFAULT
        };
        let mut s = flat(5, lite, 1);
        observe(&mut s, &m, false);
        end(&mut s, None);
        assert_eq!(s.p, vec![0.5; 5]);
        observe(&mut s, &m, true);
        end(&mut s, None);
        assert_ne!(s.p, vec![0.5; 5]);
        let mut every = flat(5, BansacParams::DEFAULT, 1);
        observe(&mut every, &m, false);
        end(&mut every, None);
        assert_ne!(every.p, vec![0.5; 5]);
    }

    #[test]
    fn first_root_wins_a_support_tie() {
        let mut s = flat(4, BansacParams::DEFAULT, 1);
        observe(&mut s, &mask(4, &[0, 1]), true);
        observe(&mut s, &mask(4, &[2, 3]), true);
        end(&mut s, None);
        assert!(s.p[0] > 0.5 && s.p[1] > 0.5, "{:?}", s.p);
        assert!(s.p[2] < 0.5 && s.p[3] < 0.5, "{:?}", s.p);
    }

    #[test]
    fn no_update_means_no_convergence() {
        let tau = BansacParams {
            stop_threshold: Some(0.5),
            ..BansacParams::DEFAULT
        };
        let mut s = BansacDraw::new(tau, vec![0.1; 6], None, 6, 1);
        let best = mask(6, &[0, 1, 2, 3, 4, 5]);
        end(&mut s, Some((&best, 6)));
        assert!(!converged(&s), "no vote, no update");
        let mut s = flat(6, tau, 1);
        observe(&mut s, &mask(6, &[0, 1, 2]), true);
        end(&mut s, Some((&best, 6)));
        assert!(converged(&s));
        end(&mut s, Some((&best, 6)));
        assert!(!converged(&s), "the next draw had no vote");
    }

    #[test]
    fn zero_support_first_root_is_a_vote() {
        let mut s = flat(5, BansacParams::DEFAULT, 1);
        observe(&mut s, &mask(5, &[]), true);
        end(&mut s, None);
        // An ε = 0 vote has γ = 0.5: it updates, and leaves 0.5 at 0.5.
        assert!(s.updated);
        assert_eq!(s.p, vec![0.5; 5]);
        observe(&mut s, &mask(5, &[]), true);
        observe(&mut s, &mask(5, &[0, 1, 2]), true);
        end(&mut s, None);
        assert!(s.p[0] > 0.5 && s.p[3] < 0.5, "{:?}", s.p);
    }

    #[test]
    fn tau_boundary_is_exact() {
        let tau = BansacParams {
            stop_threshold: Some(0.1),
            ..BansacParams::DEFAULT
        };
        let vote = mask(10, &[0, 1, 2, 3, 4, 5, 6]);
        let run = |best: Option<usize>| {
            let mut s = flat(10, tau, 3);
            observe(&mut s, &vote, true);
            let best_mask = best.map(|k| mask(10, &(0..k).collect::<Vec<_>>()));
            end(&mut s, best_mask.as_deref().zip(best));
            assert!((s.p[9] - 0.066).abs() < 1e-9, "{}", s.p[9]);
            assert_eq!(s.low_count, 3);
            converged(&s)
        };
        assert!(run(Some(7)));
        assert!(!run(Some(6)));
        assert!(!run(None));
    }

    #[test]
    fn first_sample_uses_the_prior() {
        let ranks: Vec<f64> = (0..50).map(f64::from).collect();
        let ranked = BansacParams {
            prior: BansacPrior::Ranked,
            ..BansacParams::DEFAULT
        };
        let mut s = BansacDraw::new(ranked, ranked_prior(&ranks), None, 50, 1);
        let mut rng = StdRng::seed_from_u64(6);
        let mut counts = [0usize; 50];
        let mut out = [0usize; 1];
        for _ in 0..5000 {
            MinimalSampler::sample(&mut s, &mut rng, 50, &mut out);
            counts[out[0]] += 1;
        }
        assert!(counts[0] > counts[49], "{} vs {}", counts[0], counts[49]);
    }

    #[test]
    fn valid_subset_state_ignores_invalid_observations() {
        let tau = BansacParams {
            stop_threshold: Some(0.3),
            ..BansacParams::DEFAULT
        };
        let mut s = BansacDraw::new(tau, vec![0.5; 3], Some(vec![0, 2, 5]), 7, 1);
        assert_eq!(s.p.len(), 3);
        // Observations 1 and 3 are invalid; only 0 counts among the valid ones.
        let vote = mask(7, &[0, 1, 3]);
        MinimalSampler::<StdRng>::observe_candidate(&mut s, &vote, 3, true);
        end(&mut s, None);
        let gamma = gamma1(1.0 / 3.0);
        assert_eq!(s.p[0], bansac_update(0.5, true, gamma));
        assert_eq!(s.p[1], bansac_update(0.5, false, gamma));
        assert_eq!(s.p[2], bansac_update(0.5, false, gamma));
        assert_eq!(s.low_count, 2);
        let mut rng = StdRng::seed_from_u64(7);
        let mut out = [0usize; 2];
        for _ in 0..500 {
            MinimalSampler::sample(&mut s, &mut rng, 7, &mut out);
            assert!(out.iter().all(|i| [0, 2, 5].contains(i)), "{out:?}");
            assert_ne!(out[0], out[1]);
        }
    }
}
