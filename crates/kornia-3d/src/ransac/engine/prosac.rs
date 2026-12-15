//! PROSAC sampling (Chum and Matas, "Matching with PROSAC — Progressive
//! Sample Consensus", CVPR 2005).
//!
//! Map sampled ranks back to observation indices so masks keep input order.
//!
//! Draw `t` (counting from 1) takes the newest point of the current prefix
//! `U_n` of the ranking plus `m − 1` points drawn uniformly from the `n − 1`
//! before it. The prefix grows by at most one point per draw, when its
//! quota (the paper's eqs. 3 and 4) is spent or the draw began without
//! minimal support. Unused quotas are discarded. After at most `T_N − 1` such draws,
//! sampling is uniform over all observations. There is no prefix-based
//! termination: the preset's adaptive cap stops the run.

use super::MinimalSampler;
use crate::ransac::sample_distinct_indices;
use rand::Rng;

/// Sample ranks and map them back to observation indices for scored or
/// filtered inputs. Only the current prefix's quota is needed.
pub(crate) struct ProsacDraw {
    order: Option<Vec<usize>>,
    total: usize,
    /// Progressive draws left before the global horizon.
    remaining: usize,
    /// Current prefix size and its expected draw count (paper, eq. 3).
    n: usize,
    t_n: f64,
    /// Unspent part of T'_n − T'_{n-1}, initially one for U_m.
    quota: usize,
}

impl ProsacDraw {
    /// PROSAC over `order` (observation indices, best first) for minimal
    /// samples of `sample_size`, uniform after `max_prosac_draws − 1` draws.
    /// `order` must hold at least `sample_size` entries.
    pub(crate) fn new(order: Vec<usize>, sample_size: usize, max_prosac_draws: usize) -> Self {
        let mut draw = Self::presorted(order.len(), sample_size, max_prosac_draws);
        draw.order = Some(order);
        draw
    }

    /// Input indices are already ranks. No permutation is needed.
    pub(crate) fn presorted(total: usize, sample_size: usize, max_prosac_draws: usize) -> Self {
        let mut t_n = max_prosac_draws as f64;
        for i in 0..sample_size.min(total) {
            t_n *= (sample_size - i) as f64 / (total - i) as f64;
        }
        Self {
            order: None,
            total,
            remaining: max_prosac_draws.saturating_sub(1),
            n: sample_size.min(total),
            t_n,
            quota: 1,
        }
    }

    /// Discard any unused quota and admit one more rank, or switch to uniform draws.
    fn advance(&mut self, m: usize) {
        if self.n == self.total {
            // Even if this draw finally found a fit, never pin the last rank
            // after escaping a degenerate prefix.
            self.remaining = 0;
            return;
        }
        self.n += 1;
        let next = self.t_n * self.n as f64 / (self.n - m) as f64;
        // Eq. 4, local to this prefix. Skipped quotas never carry over.
        self.quota = ((next - self.t_n).ceil() as usize).max(1);
        self.t_n = next;
    }

    /// Size of the prefix the next progressive draw samples from.
    #[cfg(test)]
    pub(crate) fn prefix(&self) -> usize {
        self.n
    }
}

impl<R: Rng> MinimalSampler<R> for ProsacDraw {
    /// Sample ranks and return indices into the original correspondence arrays.
    fn sample(&mut self, rng: &mut R, _population: usize, support: usize, out: &mut [usize]) {
        let m = out.len();
        if self.remaining > 0 && m > 0 && self.n >= m {
            let newest = self.n - 1;
            sample_distinct_indices(rng, newest, &mut out[..m - 1]);
            out[m - 1] = newest;
            self.remaining -= 1;
            self.quota -= 1;
            // Decide using support *before* this draw. The first valid fit
            // after a degenerate prefix can itself contain an outlier.
            if support < m || self.quota == 0 {
                self.advance(m);
            }
        } else {
            sample_distinct_indices(rng, self.total, out);
        }
        if let Some(order) = &self.order {
            for slot in out {
                *slot = order[*slot];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn growth_matches_the_independent_table() {
        let mut s = ProsacDraw::presorted(10, 4, 100);
        let mut cumulative = 0;
        for expected in [1, 3, 8, 18, 35, 62, 102] {
            cumulative += s.quota;
            assert_eq!(cumulative, expected);
            s.advance(4);
        }
        let mut huge = ProsacDraw::presorted(50, 7, usize::MAX);
        while huge.n < 50 {
            huge.advance(7);
            assert!(huge.quota > 0);
        }
    }

    #[test]
    fn first_fit_after_degeneracy_does_not_pin_the_outlier() {
        let mut s = ProsacDraw::presorted(12, 3, 100_000);
        let mut rng = StdRng::seed_from_u64(4);
        let mut out = [0; 3];
        for newest in 2..=6 {
            s.sample(&mut rng, 12, 0, &mut out);
            assert_eq!(out[2], newest);
        }
        // Rank 6 gave a three-point fit. The next prefix gets only its
        // own quota, even though we skipped thousands of scheduled draws.
        assert_eq!(s.quota, 9546);
        for _ in 0..9546 {
            s.sample(&mut rng, 12, 3, &mut out);
            assert_eq!(out[2], 7);
        }
        s.sample(&mut rng, 12, 3, &mut out);
        assert_eq!(out[2], 8);
    }

    #[test]
    fn samples_contain_the_newest_point_and_stay_in_the_prefix() {
        // Rank r is observation 9 - r.
        let order: Vec<usize> = (0..10).rev().collect();
        let mut s = ProsacDraw::new(order, 4, 100);
        let mut rng = StdRng::seed_from_u64(1);
        let mut out = [0usize; 4];
        // T_N - 1 = 99 progressive draws.
        for _ in 0..99 {
            let n = s.prefix();
            MinimalSampler::sample(&mut s, &mut rng, 10, 4, &mut out);
            let pos: Vec<usize> = out.iter().map(|&i| 9 - i).collect();
            assert!(pos.contains(&(n - 1)), "{pos:?} n={n}");
            assert!(pos.iter().all(|&p| p < n), "{pos:?} n={n}");
            let mut distinct = pos.clone();
            distinct.sort();
            distinct.dedup();
            assert_eq!(distinct.len(), 4);
        }
    }

    #[test]
    fn unsupported_prefix_expands_then_releases_the_last_rank() {
        let mut sampler = ProsacDraw::new((0..8).collect(), 3, 100_000);
        let mut rng = StdRng::seed_from_u64(4);
        let mut out = [0; 3];
        for newest in 2..8 {
            sampler.sample(&mut rng, 8, 0, &mut out);
            assert_eq!(out[2], newest);
        }
        let mut rng = StdRng::seed_from_u64(5);
        let mut reference = StdRng::seed_from_u64(5);
        for _ in 0..10 {
            sampler.sample(&mut rng, 8, 3, &mut out);
            let mut expected = [0; 3];
            sample_distinct_indices(&mut reference, 8, &mut expected);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn one_draw_horizon_is_uniform_at_once_and_n_equal_m_works() {
        let mut s = ProsacDraw::new((0..30).collect(), 4, 1);
        let mut rng = StdRng::seed_from_u64(2);
        let mut seen = [false; 30];
        let mut out = [0usize; 4];
        for _ in 0..400 {
            MinimalSampler::sample(&mut s, &mut rng, 30, 4, &mut out);
            for &i in &out {
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&x| x));
        let mut tiny = ProsacDraw::new(vec![2, 0, 1], 3, 100_000);
        MinimalSampler::sample(&mut tiny, &mut rng, 3, 4, &mut out[..3]);
        let mut got = out[..3].to_vec();
        got.sort();
        assert_eq!(got, vec![0, 1, 2]);
    }
}
