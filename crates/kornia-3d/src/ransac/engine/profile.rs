//! Profile-marginal (Student-t / uniform) hypothesis scoring, EXPERIMENT.
//!
//! Pritts, Seegräber and Köser, "RANSAC Scoring Done Right", arXiv:2606.27385
//! (Eq. 8, 10 and Algorithm 1). Inlier residual vectors are isotropic
//! Gaussian `N(0, σ² I_{d_g})`, outliers uniform on `[-a, a]^{d_g}`. For a
//! fixed inlier set `I` the noise variance is integrated out under Jeffreys'
//! prior `π(σ²) ∝ 1/σ²`:
//!
//! ```text
//! S(θ, I) = lnΓ(ν/2) − (ν/2) ln(π RSS_I) − (N − |I|) d_g ln(2a),
//! ν       = |I| d_g − n_θ,
//! ```
//!
//! and the model score is `max_I S(θ, I)`. For a fixed `|I|` the smallest
//! residuals minimise `RSS_I`, so the maximum is over prefixes of the sorted
//! residuals: one sort and one sweep. The selected prefix is the inlier set
//! (mask and support), so termination and local optimization read it.
//!
//! Residuals arrive as squared residual norms divided by the squared run
//! threshold `θ²` ([`super::lo::LocalFit::scaled_residuals`]); the score's
//! argmax is invariant to that unit change (it adds `(N d_g − n_θ) ln θ`, a
//! constant). The outlier half-width is tied to the run threshold through the
//! paper's calibration map (arXiv:2610.05743, Eq. 38) with `θ = k_score s₀`:
//! `a / θ = √(π/2) · exp(k_score² / (2 d_g)) / k_score`, so for a noise scale
//! `ŝ = θ / k_score` the implicit threshold is the run threshold.

use super::lo::LocalFit;
use super::{Objective, Score, Scorer, Ties, Workspace};

/// Residual dimension and model degrees of freedom of a problem.
pub(crate) trait ProfileDims: LocalFit {
    /// Codimension `d_g`: entries of one residual vector.
    const CODIM: usize;
    /// Model degrees of freedom `n_θ`.
    const MODEL_DOF: usize;

    /// The scaled residuals the profile scorer sweeps; by default
    /// [`LocalFit::scaled_residuals`]. A problem may override it with a
    /// faster pass that writes the same values up to rounding.
    #[inline]
    fn profile_residuals(&self, model: &Self::Model, out: &mut [f64]) {
        self.scaled_residuals(model, out);
    }
}

/// Profile-marginal score of a model, and its inliers' residual sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProfileObjective {
    /// `max_I S(θ, I)` up to a constant shared by every model of the run.
    pub score: f64,
    /// Sum of the selected inliers' squared residuals, in squared pixels.
    pub rss: f64,
}

impl Objective for ProfileObjective {
    #[inline]
    fn worst() -> Self {
        Self {
            score: f64::NEG_INFINITY,
            rss: f64::INFINITY,
        }
    }

    #[inline]
    fn beats(&self, incumbent: &Self, ties: Ties) -> bool {
        match ties {
            Ties::Strict => self.score > incumbent.score,
            Ties::AcceptTies => self.score >= incumbent.score,
        }
    }
}

/// `lnΓ(1/2)`.
const LN_GAMMA_HALF: f64 = 0.572_364_942_924_700_1;
/// Floor of a prefix's residual sum, in squared thresholds, so an exact fit
/// does not score `+∞`.
const MIN_RSS: f64 = 1e-300;

/// Sort-and-sweep state of [`ProfileScorer`].
#[derive(Debug, Clone)]
pub(crate) struct ProfileMarginal {
    codim: usize,
    model_dof: usize,
    /// `lnΓ(ν_k/2) − (ν_k/2) ln π + k d_g ln(2a)` for prefix size `k`, or
    /// `−∞` when `ν_k ≤ 0`.
    table: Vec<f64>,
    /// `ν_k / 2`.
    half_nu: Vec<f64>,
    /// Residuals above this (squared thresholds) never enter the sweep.
    cap_sq: f64,
    sorted: Vec<f64>,
}

/// `a / θ` for a run threshold `θ = k_score · s₀` (arXiv:2610.05743, Eq. 38).
pub(crate) fn halfwidth_over_threshold(codim: usize, k_score: f64) -> f64 {
    (std::f64::consts::PI / 2.0).sqrt() * (k_score * k_score / (2.0 * codim as f64)).exp()
        / k_score
}

impl ProfileMarginal {
    /// Scoring of `n` observations with residual dimension `codim` and
    /// `model_dof` model parameters; `a_over_thr` is the outlier half-width
    /// in run thresholds.
    pub(crate) fn new(
        n: usize,
        codim: usize,
        model_dof: usize,
        a_over_thr: f64,
        cap_mult: f64,
    ) -> Self {
        let max_nu = n * codim;
        // lnΓ(j/2) for j = 0..=max_nu by lnΓ(x + 1) = lnΓ(x) + ln x.
        let mut lg = vec![0.0; max_nu + 3];
        if lg.len() > 1 {
            lg[1] = LN_GAMMA_HALF;
        }
        for j in 1..=max_nu {
            lg[j + 2] = lg[j] + (j as f64 / 2.0).ln();
        }
        let log_2a = (2.0 * a_over_thr).ln();
        let ln_pi = std::f64::consts::PI.ln();
        let mut table = vec![f64::NEG_INFINITY; n + 1];
        let mut half_nu = vec![0.0; n + 1];
        for k in 0..=n {
            let nu = (k * codim) as isize - model_dof as isize;
            if nu > 0 {
                let h = nu as f64 / 2.0;
                half_nu[k] = h;
                table[k] = lg[nu as usize] - h * ln_pi + (k * codim) as f64 * log_2a;
            }
        }
        // A residual adds to the score only while it is below the implicit
        // threshold τ*² = 2 ŝ² d_g ln(a √(2/π) / ŝ), which is at most
        // (2/(π e)) d_g a² over all ŝ (arXiv:2606.27385, Eq. 11). Residuals
        // `cap_mult` times past that bound are dropped before sorting.
        let cap_sq = cap_mult * 2.0 / (std::f64::consts::PI * std::f64::consts::E)
            * codim as f64
            * a_over_thr
            * a_over_thr;
        Self {
            codim,
            model_dof,
            table,
            half_nu,
            cap_sq,
            sorted: Vec::with_capacity(n),
        }
    }

    /// Best prefix of the scaled residuals: `(score, k*, cutoff, rss)` with
    /// `cutoff` the largest selected scaled residual and `rss` their sum.
    /// `k* = 0` (score `−∞`) when no prefix has positive degrees of freedom.
    pub(crate) fn sweep(&mut self, scaled_sq: &[f64]) -> (f64, usize, f64, f64) {
        self.sorted.clear();
        let cap = self.cap_sq;
        self.sorted
            .extend(scaled_sq.iter().copied().filter(|&r| r <= cap));
        self.sorted.sort_unstable_by(f64::total_cmp);
        let first = self.model_dof / self.codim + 1;
        let mut rss = 0.0;
        let mut best = (f64::NEG_INFINITY, 0usize, 0.0, 0.0);
        for (i, &r) in self.sorted.iter().enumerate() {
            rss += r;
            let k = i + 1;
            if k < first {
                continue;
            }
            let s = self.table[k] - self.half_nu[k] * rss.max(MIN_RSS).ln();
            if s > best.0 {
                best = (s, k, r, rss);
            }
        }
        best
    }
}

/// Profile-marginal scorer for any [`ProfileDims`] problem: residuals from
/// [`LocalFit::scaled_residuals`], no pruning.
pub(crate) struct ProfileScorer {
    sweep: ProfileMarginal,
    thresh_sq: f64,
}

impl ProfileScorer {
    /// Scorer of a `P` run over `n` observations at squared threshold
    /// `thresh_sq`, with the half-width set by `k_score`.
    pub(crate) fn new<P: ProfileDims>(
        n: usize,
        thresh_sq: f64,
        k_score: f64,
        cap_mult: f64,
    ) -> Self {
        Self {
            sweep: ProfileMarginal::new(
                n,
                P::CODIM,
                P::MODEL_DOF,
                halfwidth_over_threshold(P::CODIM, k_score),
                cap_mult,
            ),
            thresh_sq,
        }
    }
}

impl<P: ProfileDims> Scorer<P> for ProfileScorer {
    type Objective = ProfileObjective;
    const USES_RESIDUALS: bool = true;

    fn score_full(
        &mut self,
        problem: &P,
        model: &P::Model,
        ws: &mut Workspace,
    ) -> Score<ProfileObjective> {
        let n = problem.num_observations();
        ws.residuals.resize(n, 0.0);
        problem.profile_residuals(model, &mut ws.residuals);
        let (score, k, cutoff, rss) = self.sweep.sweep(&ws.residuals);
        let mut support = 0;
        for (m, &r) in ws.mask.iter_mut().zip(&ws.residuals) {
            *m = k > 0 && r <= cutoff;
            support += *m as usize;
        }
        Score {
            objective: ProfileObjective {
                score,
                rss: rss * self.thresh_sq,
            },
            support,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: score every prefix directly with an independent lnΓ.
    fn brute(res: &[f64], codim: usize, dof: usize, a: f64) -> (f64, usize) {
        let mut s: Vec<f64> = res.to_vec();
        s.sort_by(f64::total_cmp);
        let n = s.len();
        let mut best = (f64::NEG_INFINITY, 0);
        for k in 1..=n {
            let nu = (k * codim) as f64 - dof as f64;
            if nu <= 0.0 {
                continue;
            }
            let rss: f64 = s[..k].iter().sum();
            let sc = ln_gamma(nu / 2.0)
                - nu / 2.0 * (std::f64::consts::PI * rss).ln()
                - ((n - k) * codim) as f64 * (2.0 * a).ln();
            if sc > best.0 {
                best = (sc, k);
            }
        }
        best
    }

    /// Lanczos lnΓ for x > 0.
    fn ln_gamma(x: f64) -> f64 {
        const G: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }

    #[test]
    fn sweep_matches_brute_force_prefix_scores() {
        // 60 inliers with unit-ish noise, 140 outliers spread wide.
        let mut res = Vec::new();
        let mut state = 12345u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for _ in 0..60 {
            let r = 0.3 * next();
            res.push(r * r);
        }
        for _ in 0..140 {
            let r = 50.0 * next();
            res.push(r * r);
        }
        for &(codim, dof) in &[(1usize, 7usize), (1, 5), (2, 8)] {
            let a = halfwidth_over_threshold(codim, 2.0);
            let mut pm = ProfileMarginal::new(res.len(), codim, dof, a, 4.0);
            let (s, k, _, _) = pm.sweep(&res);
            let (sb, kb) = brute(&res, codim, dof, a);
            assert_eq!(k, kb, "codim {codim} dof {dof}");
            // The sweep drops the constant −N d_g ln(2a).
            let shift = (res.len() * codim) as f64 * (2.0 * a).ln();
            assert!((s - shift - sb).abs() < 1e-6 * sb.abs().max(1.0), "{s} {sb}");
        }
    }

    #[test]
    fn halfwidth_puts_the_implicit_threshold_at_the_run_threshold() {
        // τ* = ŝ √(2 d_g ln(a √(2/π) / ŝ)) at ŝ = θ / k equals θ.
        for &codim in &[1usize, 2] {
            for &k in &[1.5, 2.0, 3.0] {
                let a = halfwidth_over_threshold(codim, k);
                let s = 1.0 / k;
                let tau = s * (2.0 * codim as f64 * (a * (2.0 / std::f64::consts::PI).sqrt() / s).ln()).sqrt();
                assert!((tau - 1.0).abs() < 1e-12, "{codim} {k} {tau}");
            }
        }
    }
}
