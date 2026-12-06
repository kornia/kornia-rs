//! EXPERIMENT ONLY (not for merging): pick the two-view LO-RANSAC scoring and
//! local optimization at run time from the `KORNIA_EXP` environment variable,
//! a comma-separated list of `key=value`:
//!
//! - `score=stut`: profile-marginal Student-t/uniform scoring
//!   (arXiv:2606.27385) instead of inlier count then residual sum;
//! - `score=msac`: MSAC (truncated quadratic, PoseLib's scoring) instead
//!   of inlier count then residual sum;
//! - `lo=hq`: partition-anchored Welsch half-quadratic LO (arXiv:2610.05743)
//!   instead of the preset's tuned LO;
//! - `klo=<f64>`: Welsch width over the seed's noise scale (default 1.597,
//!   the reference implementation's essential-matrix value);
//! - `ks=<f64>`: scoring coordinate `k_score` mapping the run threshold to
//!   the outlier half-width (default 2);
//! - `iters=<usize>`: half-quadratic update cap (default 25);
//! - `cap=<f64>`: residuals above `cap` times the largest implicit threshold
//!   skip the profile sweep (default 4; `inf` sweeps every residual);
//! - `trigger=all`: LO on every new raw best from the first draw, as in the
//!   reference RANSAC loop (VisualGeometryToolkitEstimation `loop.jl`),
//!   instead of main's support gate and draw-50 start;
//! - `zc=1`: zero-clamp Welsch-HQ z-block (curvature 0 at weight 1), the
//!   variant behind the authors' published numbers;
//! - `hqcap=<n>`: HQ on an even stride of at most n observations (0 = all);
//! - `hqtol=<f>`: stop HQ once an update lowers the Welsch cost by less than
//!   that fraction (0 = never);
//! - `hqsub=<f>`: HQ only on observations within f partition cutoffs of
//!   the seed (0 = all);
//! - `final=1`: one full HQ (25 updates, all observations) of the incumbent
//!   after sampling (cascade);
//! - `polish=cauchy|gm|huber`, `pscale=<px>` (default 1), `piters=<n>`
//!   (default 100), `pmode=always|support|strict` (default always): E only, a
//!   PoseLib-style final robust LM of the incumbent on its inliers
//!   (`estimate_relative_pose` → `refine_relpose`, Cauchy at 1 px);
//! - `start=<n>`, `gate=0|1`: LO start draw and support gate, overriding
//!   `trigger`.
//!
//! Unset (or empty), every preset runs exactly as on `main`.

/// Experiment selection of one call.
#[derive(Debug, Clone, Copy)]
pub(super) struct Knob {
    pub profile: bool,
    pub hq: bool,
    pub k_lo: f64,
    pub k_score: f64,
    pub iters: usize,
    pub cap: f64,
    pub trigger_all: bool,
    pub zc: bool,
    pub hqcap: usize,
    pub hqtol: f64,
    pub start: Option<usize>,
    pub gate: Option<bool>,
    pub hqsub: f64,
    pub final_hq: bool,
    pub polish: Option<crate::ransac::engine::lo::Loss>,
    pub pscale: f64,
    pub piters: usize,
    pub pmode: crate::ransac::engine::lo::PolishMode,
    pub msac: bool,
}

impl Knob {
    /// Whether anything differs from `main`.
    pub(super) fn active(&self) -> bool {
        self.profile
            || self.hq
            || self.trigger_all
            || self.start.is_some()
            || self.gate.is_some()
            || self.polish.is_some()
            || self.msac
    }

    /// The in-loop Welsch-HQ optimizer this knob selects.
    pub(super) fn hq_lo(&self) -> crate::ransac::engine::lo::WelschHq {
        crate::ransac::engine::lo::WelschHq::new(self.k_lo, self.iters)
            .with_zero_clamp(self.zc)
            .with_speed(self.hqcap, self.hqtol)
            .with_sub(self.hqsub)
    }

    /// The final full Welsch-HQ of the cascade (25 updates, all
    /// observations); zero iterations when `final` is off.
    pub(super) fn final_lo(&self) -> crate::ransac::engine::lo::WelschHq {
        crate::ransac::engine::lo::WelschHq::new(self.k_lo, if self.final_hq { 25 } else { 0 })
            .with_zero_clamp(self.zc)
    }

    /// The final polish of a run at `threshold` pixels (EXPERIMENT).
    pub(super) fn final_polish<S>(&self, threshold: f64, inner: S) -> crate::ransac::engine::lo::FinalPolish<S> {
        use crate::ransac::engine::lo::{FinalPolish, Loss};
        let w = self.pscale / threshold;
        FinalPolish {
            loss: self.polish.unwrap_or(Loss::Cauchy),
            width_sq: if w.is_finite() { w * w } else { 1.0 },
            iterations: if self.polish.is_some() { self.piters } else { 0 },
            mode: self.pmode,
            inner,
        }
    }

    /// Whether a seed needs more support than every polished seed.
    pub(super) fn support_gate(&self) -> bool {
        self.gate.unwrap_or(!self.trigger_all)
    }

    /// First draw at which LO may run.
    pub(super) fn lo_start(&self, max_draws: usize) -> usize {
        if let Some(s) = self.start {
            return s.min(max_draws);
        }
        if self.trigger_all {
            0
        } else {
            crate::ransac::engine::lo::lo_start(max_draws)
        }
    }
}

/// Parse `KORNIA_EXP`; unknown entries are reported on stderr and ignored.
pub(super) fn knob() -> Knob {
    let mut k = Knob {
        profile: false,
        hq: false,
        k_lo: 1.597,
        k_score: 2.0,
        iters: 25,
        cap: 4.0,
        trigger_all: false,
        zc: false,
        hqcap: 0,
        hqtol: 0.0,
        start: None,
        gate: None,
        hqsub: 0.0,
        final_hq: false,
        polish: None,
        pscale: 1.0,
        piters: 100,
        pmode: crate::ransac::engine::lo::PolishMode::Always,
        msac: false,
    };
    let Ok(spec) = std::env::var("KORNIA_EXP") else {
        return k;
    };
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let ok = match part.split_once('=') {
            Some(("score", "stut")) => {
                k.profile = true;
                true
            }
            Some(("score", "count")) => true,
            Some(("score", "msac")) => {
                k.msac = true;
                true
            }
            Some(("lo", "hq")) => {
                k.hq = true;
                true
            }
            Some(("lo", "main")) => true,
            Some(("klo", v)) => v.parse().map(|x| k.k_lo = x).is_ok(),
            Some(("ks", v)) => v.parse().map(|x| k.k_score = x).is_ok(),
            Some(("iters", v)) => v.parse().map(|x| k.iters = x).is_ok(),
            Some(("cap", v)) => v.parse().map(|x| k.cap = x).is_ok(),
            Some(("trigger", "all")) => {
                k.trigger_all = true;
                true
            }
            Some(("trigger", "main")) => true,
            Some(("hqcap", v)) => v.parse().map(|x| k.hqcap = x).is_ok(),
            Some(("hqsub", v)) => v.parse().map(|x| k.hqsub = x).is_ok(),
            Some(("polish", v)) => {
                use crate::ransac::engine::lo::Loss;
                k.polish = match v {
                    "cauchy" => Some(Loss::Cauchy),
                    "gm" => Some(Loss::GemanMcClure),
                    "huber" => Some(Loss::Huber),
                    _ => None,
                };
                k.polish.is_some()
            }
            Some(("pscale", v)) => v.parse().map(|x| k.pscale = x).is_ok(),
            Some(("piters", v)) => v.parse().map(|x| k.piters = x).is_ok(),
            Some(("pmode", v)) => {
                use crate::ransac::engine::lo::PolishMode;
                let m = match v {
                    "always" => Some(PolishMode::Always),
                    "support" => Some(PolishMode::Support),
                    "strict" => Some(PolishMode::Strict),
                    _ => None,
                };
                m.map(|m| k.pmode = m).is_some()
            }
            Some(("final", "1")) => {
                k.final_hq = true;
                true
            }
            Some(("hqtol", v)) => v.parse().map(|x| k.hqtol = x).is_ok(),
            Some(("start", v)) => v.parse().map(|x| k.start = Some(x)).is_ok(),
            Some(("gate", v)) => v.parse::<u8>().map(|x| k.gate = Some(x != 0)).is_ok(),
            Some(("zc", "1")) => {
                k.zc = true;
                true
            }
            _ => false,
        };
        if !ok {
            eprintln!("KORNIA_EXP: ignoring unknown entry {part:?}");
        }
    }
    k
}
