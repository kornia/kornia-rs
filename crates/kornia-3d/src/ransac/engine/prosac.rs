//! PROSAC sampling (Chum and Matas, "Matching with PROSAC — Progressive
//! Sample Consensus", CVPR 2005), with PoseLib's schedule.
//!
//! Behavioural reference: PoseLib, `PoseLib/robust/sampling.cc`
//! (`RandomSampler::initialize_prosac` and `RandomSampler::generate_sample`)
//! at commit `db542cc`, <https://github.com/PoseLib/PoseLib>, BSD-3-Clause,
//! Copyright (c) 2021 Viktor Larsson. This module implements the same
//! schedule independently. Intentional departures:
//! - draws come from the run's RNG through Floyd's algorithm
//!   ([`sample_distinct_indices`]) rather than PoseLib's splitmix64
//!   rejection draws, so the samples are not PoseLib's bit for bit;
//! - the sampler draws rank positions and maps them through a best-first
//!   order, so the correspondences, and every mask, keep the caller's order.
//!
//! Draw `t` (counting from 1) takes the newest point of the current prefix
//! `U_n` of the ranking plus `m − 1` points drawn uniformly from the `n − 1`
//! before it. The prefix grows by at most one point per draw, once `t`
//! exceeds `T'_n` (the paper's eqs. 3 and 4). After `T_N − 1` such draws,
//! sampling is uniform over all observations. There is no prefix-based
//! termination: the preset's adaptive cap stops the run.

use super::MinimalSampler;
use crate::ransac::sample_distinct_indices;
use rand::Rng;

/// PROSAC's growth table for `n` ranked observations, minimal samples of
/// `sample_size` and `T_N = max_prosac_draws`: entry `k` is `T'_{k+1}` for
/// `k >= sample_size` (eq. 4), and 1 below. A draw count `t` above entry
/// `n − 1` grows a prefix of size `n`.
pub(crate) fn prosac_growth(n: usize, sample_size: usize, max_prosac_draws: usize) -> Vec<usize> {
    let m = sample_size;
    let mut growth = vec![1usize; n.max(m)];
    if n < m {
        return growth;
    }
    // T_m: the expected number of the T_N samples drawn from U_m alone.
    let mut t = max_prosac_draws as f64;
    for i in 0..m {
        t *= (m - i) as f64 / (n - i) as f64;
    }
    let mut t_prime = 1usize;
    for (k, entry) in growth.iter_mut().enumerate().take(n).skip(m) {
        // Eq. 3, then eq. 4: T'_{k+1} = T'_k + ceil(T_{k+1} − T_k).
        let t_next = t * (k + 1) as f64 / (k + 1 - m) as f64;
        // `as` saturates, so a huge T_N cannot overflow.
        t_prime = t_prime.saturating_add((t_next - t).ceil() as usize);
        *entry = t_prime;
        t = t_next;
    }
    growth
}

/// PROSAC over a best-first `order` of the observations.
///
/// The sampler's population is `order.len()`, which may be a subset of the
/// problem's observations (PnP's valid ones): it ignores the `population`
/// the loop passes and returns `order`'s entries.
pub(crate) struct ProsacDraw {
    /// Observation index of every rank, best first.
    order: Vec<usize>,
    /// [`prosac_growth`] for `order.len()` observations.
    growth: Vec<usize>,
    /// T_N.
    max_draws: usize,
    /// Count of the next draw, from 1.
    t: usize,
    /// Size of the current prefix.
    n: usize,
}

impl ProsacDraw {
    /// PROSAC over `order` (observation indices, best first) for minimal
    /// samples of `sample_size`, uniform after `max_prosac_draws − 1` draws.
    /// `order` must hold at least `sample_size` entries.
    #[cfg_attr(not(test), expect(dead_code, reason = "used by the sampler plan"))]
    pub(crate) fn new(order: Vec<usize>, sample_size: usize, max_prosac_draws: usize) -> Self {
        let growth = prosac_growth(order.len(), sample_size, max_prosac_draws);
        let n = sample_size.min(order.len());
        Self {
            order,
            growth,
            max_draws: max_prosac_draws,
            t: 1,
            n,
        }
    }

    /// Size of the prefix the next progressive draw samples from.
    #[cfg(test)]
    pub(crate) fn prefix(&self) -> usize {
        self.n
    }
}

impl<R: Rng> MinimalSampler<R> for ProsacDraw {
    fn sample(&mut self, rng: &mut R, _population: usize, out: &mut [usize]) {
        let total = self.order.len();
        let m = out.len();
        if self.t < self.max_draws && m > 0 && self.n >= m {
            let newest = self.n - 1;
            sample_distinct_indices(rng, newest, &mut out[..m - 1]);
            out[m - 1] = newest;
            self.t += 1;
            if self.t < self.max_draws && self.t > self.growth[newest] {
                self.n = (self.n + 1).min(total);
            }
        } else {
            sample_distinct_indices(rng, total, out);
        }
        for slot in out.iter_mut() {
            *slot = self.order[*slot];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn growth_matches_the_independent_table() {
        assert_eq!(
            prosac_growth(10, 4, 100),
            vec![1, 1, 1, 1, 3, 8, 18, 35, 62, 102]
        );
        assert!(prosac_growth(50, 7, usize::MAX)
            .windows(2)
            .skip(7)
            .all(|w| w[1] >= w[0]));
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
            MinimalSampler::sample(&mut s, &mut rng, 10, &mut out);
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
    fn one_draw_horizon_is_uniform_at_once_and_n_equal_m_works() {
        let mut s = ProsacDraw::new((0..30).collect(), 4, 1);
        let mut rng = StdRng::seed_from_u64(2);
        let mut seen = [false; 30];
        let mut out = [0usize; 4];
        for _ in 0..400 {
            MinimalSampler::sample(&mut s, &mut rng, 30, &mut out);
            for &i in &out {
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&x| x));
        let mut tiny = ProsacDraw::new(vec![2, 0, 1], 3, 100_000);
        MinimalSampler::sample(&mut tiny, &mut rng, 3, &mut out[..3]);
        let mut got = out[..3].to_vec();
        got.sort();
        assert_eq!(got, vec![0, 1, 2]);
    }
}
