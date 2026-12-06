//! Robust Levenberg–Marquardt refinement of essential matrices in `(R, t)`
//! and of rank-two fundamental matrices on the Sampson error, for local
//! optimization and the final polish.
//!
//! Residuals are in threshold units (a residual of 1 is at the inlier
//! threshold) and weighted by an M-estimator [`Loss`], as in PoseLib's
//! robust refinement (`refine_relpose`) with its loss swapped.
//!
//! [`crate::pose::refine_pose_lm`] refines the same `(R, t)` on SO(3) × S²
//! for [`super::TwoViewEstimator`]'s final pose. This one differs where local
//! optimization needs it: it accepts a step by the robust cost `Σρ` rather
//! than the plain Sampson sum, uses the analytic Jacobian, and allocates
//! nothing per call. Folding the two into one LM is a #1463 follow-up.

use crate::pose::lm_pose::{hat, so3_exp, tangent_basis};
use crate::ransac::engine::lo::Loss;
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use nalgebra::{SMatrix, SVector};

/// A model with a local parametrization of `D` degrees of freedom.
pub(super) trait LmFit<const D: usize> {
    /// The model in its working parametrization.
    type State: Clone;
    /// Per-state precomputation shared by every observation.
    type Prep;

    /// Precompute what [`Self::eval`] needs at `s`.
    fn prepare(&self, s: &Self::State, jacobian: bool) -> Self::Prep;

    /// Residual rows (at most two) of observation `i`, and their Jacobians
    /// when `jacobian`. Returns the number of rows, 0 for an invalid point.
    fn eval(
        &self,
        prep: &Self::Prep,
        i: usize,
        r: &mut [f64; 2],
        j: &mut [[f64; D]; 2],
        jacobian: bool,
    ) -> usize;

    /// Move `s` by `delta` in the local parametrization.
    fn retract(&self, s: &Self::State, delta: &[f64; D]) -> Self::State;
}

/// Total robust cost of `idx` at `s`. An invalid point, or one with a
/// non-finite residual, costs the loss's limit at infinity, `∞` under the
/// Huber and Cauchy losses, which rejects the step.
fn cost<const D: usize, F: LmFit<D>>(
    fit: &F,
    s: &F::State,
    idx: &[usize],
    loss: Loss,
    c2: f64,
) -> f64 {
    let prep = fit.prepare(s, false);
    let (mut r, mut j) = ([0.0; 2], [[0.0; D]; 2]);
    let mut total = 0.0;
    for &i in idx {
        let rows = fit.eval(&prep, i, &mut r, &mut j, false);
        let r2: f64 = r[..rows].iter().map(|x| x * x).sum();
        let r2 = if rows == 0 || !r2.is_finite() {
            f64::INFINITY
        } else {
            r2
        };
        total += loss.rho(r2, c2);
    }
    total
}

/// Initial Levenberg–Marquardt damping, relative to the diagonal of `JᵀWJ`.
const INITIAL_DAMPING: f64 = 1e-3;
/// Damping bounds; a step that fails at the upper one ends the refinement.
const MIN_DAMPING: f64 = 1e-10;
const MAX_DAMPING: f64 = 1e10;
/// Damping factor applied after a rejected (×) or accepted (÷) step.
const DAMPING_FACTOR: f64 = 10.0;
/// Rejected steps tried per iteration before giving up.
const MAX_STEP_TRIALS: usize = 10;
/// Floor of a diagonal entry when damping it.
const MIN_DIAGONAL: f64 = 1e-12;
/// Convergence: largest parameter step, and relative cost decrease.
const STEP_TOLERANCE: f64 = 1e-12;
const COST_TOLERANCE: f64 = 1e-10;

/// Robust Levenberg–Marquardt from `s0` over the observations `idx`, with
/// `loss` of squared width `c2`, at most `iters` iterations. Returns the
/// state with the lowest robust cost found (`s0` if no step lowered it).
pub(super) fn lm<const D: usize, F: LmFit<D>>(
    fit: &F,
    s0: &F::State,
    idx: &[usize],
    loss: Loss,
    c2: f64,
    iters: usize,
) -> F::State {
    let mut s = s0.clone();
    let mut current = cost(fit, &s, idx, loss, c2);
    if !current.is_finite() {
        return s;
    }
    let mut lambda = INITIAL_DAMPING;
    let (mut r, mut j) = ([0.0; 2], [[0.0; D]; 2]);
    for _ in 0..iters {
        let prep = fit.prepare(&s, true);
        let mut jtj = SMatrix::<f64, D, D>::zeros();
        let mut jtr = SVector::<f64, D>::zeros();
        for &i in idx {
            let rows = fit.eval(&prep, i, &mut r, &mut j, true);
            if rows == 0 {
                continue;
            }
            let r2: f64 = r[..rows].iter().map(|x| x * x).sum();
            let w = loss.weight(r2, c2);
            // Also skips non-finite residuals, whose weight is 0 or NaN.
            if !(w > 0.0 && r2.is_finite()) {
                continue;
            }
            for row in 0..rows {
                let jr = &j[row];
                for a in 0..D {
                    let wa = w * jr[a];
                    jtr[a] += wa * r[row];
                    for b in a..D {
                        jtj[(a, b)] += wa * jr[b];
                    }
                }
            }
        }
        for a in 0..D {
            for b in 0..a {
                jtj[(a, b)] = jtj[(b, a)];
            }
        }
        let mut improved = false;
        let mut step_small = false;
        for _ in 0..MAX_STEP_TRIALS {
            let mut damped = jtj;
            for a in 0..D {
                damped[(a, a)] += lambda * jtj[(a, a)].max(MIN_DIAGONAL);
            }
            let Some(chol) = damped.cholesky() else {
                lambda *= DAMPING_FACTOR;
                continue;
            };
            let delta = chol.solve(&(-jtr));
            let mut d = [0.0; D];
            for a in 0..D {
                d[a] = delta[a];
            }
            step_small = delta.amax() < STEP_TOLERANCE;
            let s1 = fit.retract(&s, &d);
            let c1 = cost(fit, &s1, idx, loss, c2);
            if c1 < current {
                let rel = (current - c1) / current.max(1e-300);
                s = s1;
                current = c1;
                lambda = (lambda / DAMPING_FACTOR).max(MIN_DAMPING);
                improved = true;
                step_small |= rel < COST_TOLERANCE;
                break;
            }
            lambda *= DAMPING_FACTOR;
            if lambda > MAX_DAMPING {
                break;
            }
        }
        if !improved || step_small {
            break;
        }
    }
    s
}

const E_BASIS: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
fn basis(k: usize) -> Vec3F64 {
    Vec3F64::new(E_BASIS[k][0], E_BASIS[k][1], E_BASIS[k][2])
}

/// Sampson residual `C / √g` of `f` at `(x1, x2)` and its derivatives along
/// `dfs`, all scaled by `inv_thr`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sampson_rows<const D: usize>(
    f: &Mat3F64,
    dfs: &[Mat3F64; D],
    x1: Vec2F64,
    x2: Vec2F64,
    inv_thr: f64,
    r: &mut [f64; 2],
    j: &mut [[f64; D]; 2],
    jacobian: bool,
) -> usize {
    let p1 = Vec3F64::new(x1.x, x1.y, 1.0);
    let p2 = Vec3F64::new(x2.x, x2.y, 1.0);
    let u = *f * p1;
    let v = f.transpose() * p2;
    let c = p2.dot(u);
    let g = u.x * u.x + u.y * u.y + v.x * v.x + v.y * v.y;
    if g.is_nan() || g <= 1e-300 || !g.is_finite() {
        return 0;
    }
    let inv_sqrt_g = 1.0 / g.sqrt();
    r[0] = c * inv_sqrt_g * inv_thr;
    if jacobian {
        let half_c_g32 = 0.5 * c * inv_sqrt_g / g;
        for (k, df) in dfs.iter().enumerate() {
            let du = *df * p1;
            let dv = df.transpose() * p2;
            let dc = p2.dot(du);
            let dg = 2.0 * (u.x * du.x + u.y * du.y + v.x * dv.x + v.y * dv.y);
            j[0][k] = (dc * inv_sqrt_g - half_c_g32 * dg) * inv_thr;
        }
    }
    1
}

/// Essential-matrix refinement: `E = [t]× R` with `F = A E B` scored on the
/// points `x1`, `x2` (pixel space with `A = K2⁻ᵀ`, `B = K1⁻¹`, or normalized
/// space with identities).
pub(super) struct EssentialLm<'a> {
    /// Points in the first image, in the scoring space.
    pub x1: &'a [Vec2F64],
    /// Corresponding points in the second image.
    pub x2: &'a [Vec2F64],
    /// Left factor of the scoring matrix `F = A E B`.
    pub a: Mat3F64,
    /// Right factor of the scoring matrix.
    pub b: Mat3F64,
    /// Inverse inlier threshold, so residuals are in threshold units.
    pub inv_thr: f64,
}

/// `(R, t)` with `t` of unit length.
#[derive(Clone)]
pub(super) struct Pose {
    /// Rotation.
    pub r: Mat3F64,
    /// Unit translation direction.
    pub t: Vec3F64,
}

impl Pose {
    /// The essential matrix `[t]× R`.
    pub(super) fn essential(&self) -> Mat3F64 {
        hat(self.t) * self.r
    }
}

impl<'a> LmFit<5> for EssentialLm<'a> {
    type State = Pose;
    type Prep = (Mat3F64, [Mat3F64; 5]);

    fn prepare(&self, s: &Pose, jacobian: bool) -> Self::Prep {
        let tx = hat(s.t);
        let f = self.a * tx * s.r * self.b;
        let mut dfs = [Mat3F64::ZERO; 5];
        if jacobian {
            for k in 0..3 {
                dfs[k] = self.a * tx * s.r * hat(basis(k)) * self.b;
            }
            let (b1, b2) = tangent_basis(s.t);
            dfs[3] = self.a * hat(b1) * s.r * self.b;
            dfs[4] = self.a * hat(b2) * s.r * self.b;
        }
        (f, dfs)
    }

    #[inline]
    fn eval(
        &self,
        prep: &Self::Prep,
        i: usize,
        r: &mut [f64; 2],
        j: &mut [[f64; 5]; 2],
        jacobian: bool,
    ) -> usize {
        sampson_rows(
            &prep.0,
            &prep.1,
            self.x1[i],
            self.x2[i],
            self.inv_thr,
            r,
            j,
            jacobian,
        )
    }

    fn retract(&self, s: &Pose, d: &[f64; 5]) -> Pose {
        let (b1, b2) = tangent_basis(s.t);
        Pose {
            r: s.r * so3_exp(Vec3F64::new(d[0], d[1], d[2])),
            t: (s.t + b1 * d[3] + b2 * d[4]).normalize(),
        }
    }
}

/// Rank-two fundamental matrix `F = A · U diag(cos φ, sin φ, 0) Vᵀ · B`,
/// Bartoli and Sturm's minimal parametrization ("Non-linear estimation of the
/// fundamental matrix with minimal parameters", PAMI 2004; also SupeRANSAC's F
/// refinement), scored by the Sampson error on pixel points. `A = T₂ᵀ` and
/// `B = T₁` are Hartley normalizations of the refined observations, so the
/// rotations are well conditioned.
pub(super) struct FundamentalLm<'a> {
    /// Points in the first image (pixels).
    pub x1: &'a [Vec2F64],
    /// Corresponding points in the second image.
    pub x2: &'a [Vec2F64],
    /// Left factor `T₂ᵀ`.
    pub a: Mat3F64,
    /// Right factor `T₁`.
    pub b: Mat3F64,
    /// Inverse inlier threshold, so residuals are in threshold units.
    pub inv_thr: f64,
}

/// `(U, V, φ)` of a rank-two fundamental matrix.
#[derive(Clone)]
pub(super) struct RankTwo {
    /// Left rotation.
    pub u: Mat3F64,
    /// Right rotation.
    pub v: Mat3F64,
    /// Singular-value angle: `σ₁ : σ₂ = cos φ : sin φ`.
    pub phi: f64,
}

impl FundamentalLm<'_> {
    /// The pixel-space fundamental matrix of `s`.
    pub(super) fn fundamental(&self, s: &RankTwo) -> Mat3F64 {
        let d = Mat3F64::from_diagonal(Vec3F64::new(s.phi.cos(), s.phi.sin(), 0.0));
        self.a * s.u * d * s.v.transpose() * self.b
    }

    /// The parametrization of the pixel-space `f`, projected to rank two;
    /// `None` when its SVD fails.
    pub(super) fn state_of(&self, f: &Mat3F64) -> Option<RankTwo> {
        let normalized = self.a.inverse() * *f * self.b.inverse();
        let (mut u, sv, mut v) = crate::pose::essential::svd3_robust(&normalized)?;
        if u.determinant() < 0.0 {
            u = Mat3F64::from_cols(u.x_axis.into(), u.y_axis.into(), (-u.z_axis).into());
        }
        if v.determinant() < 0.0 {
            v = Mat3F64::from_cols(v.x_axis.into(), v.y_axis.into(), (-v.z_axis).into());
        }
        let phi = sv.y.atan2(sv.x);
        phi.is_finite().then_some(RankTwo { u, v, phi })
    }
}

impl LmFit<7> for FundamentalLm<'_> {
    type State = RankTwo;
    type Prep = (Mat3F64, [Mat3F64; 7]);

    fn prepare(&self, s: &RankTwo, jacobian: bool) -> Self::Prep {
        let (c, sn) = (s.phi.cos(), s.phi.sin());
        let d = Mat3F64::from_diagonal(Vec3F64::new(c, sn, 0.0));
        let vt = s.v.transpose();
        let f = self.a * s.u * d * vt * self.b;
        let mut dfs = [Mat3F64::ZERO; 7];
        if jacobian {
            for k in 0..3 {
                // U exp([δ]×) and V exp([δ]×): ∂/∂δₖ at 0.
                dfs[k] = self.a * s.u * hat(basis(k)) * d * vt * self.b;
                dfs[k + 3] = self.a * s.u * d * hat(basis(k)).transpose() * vt * self.b;
            }
            let dd = Mat3F64::from_diagonal(Vec3F64::new(-sn, c, 0.0));
            dfs[6] = self.a * s.u * dd * vt * self.b;
        }
        (f, dfs)
    }

    #[inline]
    fn eval(
        &self,
        prep: &Self::Prep,
        i: usize,
        r: &mut [f64; 2],
        j: &mut [[f64; 7]; 2],
        jacobian: bool,
    ) -> usize {
        sampson_rows(
            &prep.0,
            &prep.1,
            self.x1[i],
            self.x2[i],
            self.inv_thr,
            r,
            j,
            jacobian,
        )
    }

    fn retract(&self, s: &RankTwo, d: &[f64; 7]) -> RankTwo {
        RankTwo {
            u: s.u * so3_exp(Vec3F64::new(d[0], d[1], d[2])),
            v: s.v * so3_exp(Vec3F64::new(d[3], d[4], d[5])),
            phi: s.phi + d[6],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points() -> (Vec<Vec2F64>, Vec<Vec2F64>) {
        let x1: Vec<Vec2F64> = (0..12)
            .map(|i| Vec2F64::new(100.0 + 37.0 * i as f64, 80.0 + 23.0 * ((i * 7) % 11) as f64))
            .collect();
        let x2: Vec<Vec2F64> = x1
            .iter()
            .enumerate()
            .map(|(i, p)| Vec2F64::new(p.x + 5.0 + (i % 3) as f64, p.y - 3.0 + 0.1 * i as f64))
            .collect();
        (x1, x2)
    }

    /// The analytic Sampson Jacobian matches central differences through
    /// `retract`.
    #[test]
    fn essential_jacobian_matches_finite_differences() {
        let (x1, x2) = points();
        let k_inv = Mat3F64::from_cols(
            Vec3F64::new(1.0 / 500.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0 / 500.0, 0.0),
            Vec3F64::new(-0.64, -0.48, 1.0),
        );
        let fit = EssentialLm {
            x1: &x1,
            x2: &x2,
            a: k_inv.transpose(),
            b: k_inv,
            inv_thr: 2.0,
        };
        let s = Pose {
            r: so3_exp(Vec3F64::new(0.05, -0.1, 0.02)),
            t: Vec3F64::new(0.9, 0.1, 0.3).normalize(),
        };
        let prep = fit.prepare(&s, true);
        for i in 0..x1.len() {
            let (mut r, mut j) = ([0.0; 2], [[0.0; 5]; 2]);
            assert_eq!(fit.eval(&prep, i, &mut r, &mut j, true), 1);
            for k in 0..5 {
                let h = 1e-6;
                let mut d = [0.0; 5];
                d[k] = h;
                let (mut rp, mut rm, mut jj) = ([0.0; 2], [0.0; 2], [[0.0; 5]; 2]);
                fit.eval(
                    &fit.prepare(&fit.retract(&s, &d), false),
                    i,
                    &mut rp,
                    &mut jj,
                    false,
                );
                d[k] = -h;
                fit.eval(
                    &fit.prepare(&fit.retract(&s, &d), false),
                    i,
                    &mut rm,
                    &mut jj,
                    false,
                );
                let num = (rp[0] - rm[0]) / (2.0 * h);
                assert!(
                    (num - j[0][k]).abs() < 1e-5 * (1.0 + num.abs()),
                    "obs {i} dof {k}: {num} vs {}",
                    j[0][k]
                );
            }
        }
    }

    /// From a perturbed pose on exact correspondences, the refinement
    /// converges to the ground-truth `(R, t)` in pixel space.
    #[test]
    fn essential_lm_converges_to_the_true_pose() {
        let k = Mat3F64::from_cols(
            Vec3F64::new(500.0, 0.0, 0.0),
            Vec3F64::new(0.0, 500.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let k_inv = k.inverse();
        let truth = Pose {
            r: so3_exp(Vec3F64::new(0.04, -0.12, 0.03)),
            t: Vec3F64::new(0.8, 0.15, 0.25).normalize(),
        };
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        for _ in 0..40 {
            let p = Vec3F64::new(rnd() * 4.0 - 2.0, rnd() * 3.0 - 1.5, rnd() * 4.0 + 4.0);
            let q = truth.r * p + truth.t;
            let (a, b) = (k * p, k * q);
            x1.push(Vec2F64::new(a.x / a.z, a.y / a.z));
            x2.push(Vec2F64::new(b.x / b.z, b.y / b.z));
        }
        let fit = EssentialLm {
            x1: &x1,
            x2: &x2,
            a: k_inv.transpose(),
            b: k_inv,
            inv_thr: 1.0,
        };
        let s0 = Pose {
            r: truth.r * so3_exp(Vec3F64::new(0.01, -0.008, 0.012)),
            t: (truth.t + Vec3F64::new(0.03, -0.02, 0.02)).normalize(),
        };
        let idx: Vec<usize> = (0..x1.len()).collect();
        for loss in [Loss::Cauchy, Loss::Huber] {
            let s = lm(&fit, &s0, &idx, loss, 4.0, 50);
            let dr = s.r.transpose() * truth.r;
            let angle = ((dr.x_axis.x + dr.y_axis.y + dr.z_axis.z - 1.0) / 2.0)
                .clamp(-1.0, 1.0)
                .acos();
            assert!(angle < 1e-7, "{loss:?}: rotation off by {angle} rad");
            assert!(
                (s.t - truth.t).length() < 1e-7,
                "{loss:?}: translation {:?} vs {:?}",
                s.t,
                truth.t
            );
        }
    }

    /// Pinned to PoseLib 2.0.5: `refine_relative_pose` with `loss_type`
    /// `HUBER`, `loss_scale` 1e-3, unit-focal `SIMPLE_PINHOLE` cameras and
    /// tolerances 1e-16, from the perturbed pose below, on 40 correspondences
    /// with ±1e-3 noise plus 6 outliers in normalized coordinates (same LCG
    /// and scene). PoseLib stopped at gradient norm 2.7e-11; the values come
    /// from `poselib_relpose_huber_pin.py` (kornia-ai-docs `scratch/`). Both
    /// minimize the Huber cost of the Sampson error, so they must reach the
    /// same optimum.
    #[test]
    fn essential_lm_matches_poselib_huber_refinement() {
        let truth = Pose {
            r: so3_exp(Vec3F64::new(0.04, -0.12, 0.03)),
            t: Vec3F64::new(0.8, 0.15, 0.25).normalize(),
        };
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..46 {
            let p = Vec3F64::new(rnd() * 4.0 - 2.0, rnd() * 3.0 - 1.5, rnd() * 4.0 + 4.0);
            let q = truth.r * p + truth.t;
            let mut a = Vec2F64::new(p.x / p.z, p.y / p.z);
            let mut b = Vec2F64::new(q.x / q.z, q.y / q.z);
            if i % 8 == 7 {
                b = Vec2F64::new(rnd() * 0.8 - 0.4, rnd() * 0.6 - 0.3);
            } else {
                a += Vec2F64::new(rnd() * 2e-3 - 1e-3, rnd() * 2e-3 - 1e-3);
                b += Vec2F64::new(rnd() * 2e-3 - 1e-3, rnd() * 2e-3 - 1e-3);
            }
            x1.push(a);
            x2.push(b);
        }
        // Residuals in units of the 1e-3 Huber width.
        let fit = EssentialLm {
            x1: &x1,
            x2: &x2,
            a: Mat3F64::IDENTITY,
            b: Mat3F64::IDENTITY,
            inv_thr: 1e3,
        };
        let s0 = Pose {
            r: truth.r * so3_exp(Vec3F64::new(0.01, -0.008, 0.012)),
            t: (truth.t + Vec3F64::new(0.03, -0.02, 0.02)).normalize(),
        };
        let poselib_r = Mat3F64::from_cols(
            Vec3F64::new(0.9915693383848054, 0.028196604873310657, 0.1264721259754008),
            Vec3F64::new(
                -0.03315596235391154,
                0.9987546473743443,
                0.037280511108823786,
            ),
            Vec3F64::new(
                -0.1252634397400345,
                -0.041159516782483335,
                0.9912693704754159,
            ),
        );
        let poselib_t = Vec3F64::new(0.945335353050402, 0.16726268940265399, 0.27993617666686693);
        let idx: Vec<usize> = (0..x1.len()).collect();
        // The objective: our cost at PoseLib's pose is PoseLib's reported
        // final cost (0.0012345488472163798 in normalized units, ×1e6 here).
        let at_poselib = cost(
            &fit,
            &Pose {
                r: poselib_r,
                t: poselib_t,
            },
            &idx,
            Loss::Huber,
            1.0,
        );
        assert!(
            (at_poselib / 1234.5488472163798 - 1.0).abs() < 1e-12,
            "{at_poselib}"
        );
        // The optimum: the refinement reaches PoseLib's cost (to 1e-10; it
        // stops about 1e-11 above it, relative) and its pose.
        let s = lm(&fit, &s0, &idx, Loss::Huber, 1.0, 200);
        assert!(cost(&fit, &s, &idx, Loss::Huber, 1.0) < at_poselib * (1.0 + 1e-10));
        let dr = s.r.transpose() * poselib_r;
        let angle = ((dr.x_axis.x + dr.y_axis.y + dr.z_axis.z - 1.0) / 2.0)
            .clamp(-1.0, 1.0)
            .acos();
        let dt = (s.t - poselib_t).length();
        assert!(angle < 1e-6, "rotation off PoseLib's by {angle:e} rad");
        assert!(dt < 1e-5, "translation off PoseLib's by {dt:e}");
        // The start is far enough off that the refinement has to move.
        assert!((s0.t - poselib_t).length() > 1e-2);
    }

    #[test]
    fn essential_lm_lowers_the_robust_cost() {
        let (x1, x2) = points();
        let fit = EssentialLm {
            x1: &x1,
            x2: &x2,
            a: Mat3F64::IDENTITY,
            b: Mat3F64::IDENTITY,
            inv_thr: 1.0,
        };
        let s0 = Pose {
            r: so3_exp(Vec3F64::new(0.01, 0.02, 0.0)),
            t: Vec3F64::new(1.0, -0.5, 0.0).normalize(),
        };
        let idx: Vec<usize> = (0..x1.len()).collect();
        for loss in [Loss::Cauchy, Loss::Huber] {
            let c0 = cost(&fit, &s0, &idx, loss, 1e4);
            let s1 = lm(&fit, &s0, &idx, loss, 1e4, 25);
            assert!(cost(&fit, &s1, &idx, loss, 1e4) < c0, "{loss:?}");
        }
    }

    /// Exact correspondences of a two-camera scene, in pixels.
    fn epipolar_points() -> (Vec<Vec2F64>, Vec<Vec2F64>) {
        let r = so3_exp(Vec3F64::new(0.05, -0.1, 0.02));
        let t = Vec3F64::new(0.3, 0.05, 0.02);
        let k = Mat3F64::from_cols(
            Vec3F64::new(800.0, 0.0, 0.0),
            Vec3F64::new(0.0, 800.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..40 {
            let p = Vec3F64::new(
                -2.0 + 0.1 * i as f64,
                -1.5 + 0.075 * ((i * 7) % 40) as f64,
                4.0 + 0.15 * ((i * 13) % 40) as f64,
            );
            let (a, b) = (k * p, k * (r * p + t));
            x1.push(Vec2F64::new(a.x / a.z, a.y / a.z));
            x2.push(Vec2F64::new(b.x / b.z, b.y / b.z));
        }
        (x1, x2)
    }

    fn fundamental_fit<'a>(x1: &'a [Vec2F64], x2: &'a [Vec2F64]) -> FundamentalLm<'a> {
        use crate::pose::normalize::{hartley_of, hartley_transform};
        FundamentalLm {
            x1,
            x2,
            a: hartley_transform(hartley_of(x2, 0..x2.len())).transpose(),
            b: hartley_transform(hartley_of(x1, 0..x1.len())),
            inv_thr: 2.0,
        }
    }

    /// The rank-two Sampson Jacobian matches central differences through
    /// `retract`.
    #[test]
    fn fundamental_jacobian_matches_finite_differences() {
        let (x1, x2) = epipolar_points();
        let fit = fundamental_fit(&x1, &x2);
        let f = crate::pose::fundamental_8point(&x1, &x2).expect("eight-point fit");
        let s0 = fit.state_of(&f).expect("rank-two state");
        let s = fit.retract(&s0, &[0.01, -0.02, 0.005, 0.01, 0.0, -0.01, 0.02]);
        let prep = fit.prepare(&s, true);
        for i in 0..x1.len() {
            let (mut r, mut j) = ([0.0; 2], [[0.0; 7]; 2]);
            assert_eq!(fit.eval(&prep, i, &mut r, &mut j, true), 1);
            for k in 0..7 {
                let h = 1e-6;
                let mut d = [0.0; 7];
                d[k] = h;
                let (mut rp, mut rm, mut jj) = ([0.0; 2], [0.0; 2], [[0.0; 7]; 2]);
                fit.eval(
                    &fit.prepare(&fit.retract(&s, &d), false),
                    i,
                    &mut rp,
                    &mut jj,
                    false,
                );
                d[k] = -h;
                fit.eval(
                    &fit.prepare(&fit.retract(&s, &d), false),
                    i,
                    &mut rm,
                    &mut jj,
                    false,
                );
                let fd = (rp[0] - rm[0]) / (2.0 * h);
                assert!(
                    (fd - j[0][k]).abs() <= 1e-5 * (1.0 + fd.abs()),
                    "{i} {k}: {fd} vs {}",
                    j[0][k]
                );
            }
        }
    }

    /// From a perturbed start, LM returns to the exact rank-two F under both
    /// Huber and Cauchy losses.
    #[test]
    fn fundamental_lm_converges_to_the_exact_matrix() {
        let (x1, x2) = epipolar_points();
        let fit = fundamental_fit(&x1, &x2);
        let f = crate::pose::fundamental_8point(&x1, &x2).expect("eight-point fit");
        let s0 = fit.state_of(&f).expect("rank-two state");
        let max_sampson = |f: &Mat3F64| {
            x1.iter()
                .zip(&x2)
                .map(|(a, b)| crate::pose::sampson_distance(f, a, b))
                .fold(0.0, f64::max)
        };
        assert!(max_sampson(&fit.fundamental(&s0)) < 1e-8);
        let off = fit.retract(&s0, &[0.01, -0.02, 0.005, 0.01, 0.0, -0.01, 0.02]);
        assert!(max_sampson(&fit.fundamental(&off)) > 1e-2);
        let idx: Vec<usize> = (0..x1.len()).collect();
        for loss in [Loss::Huber, Loss::Cauchy] {
            let back = lm(&fit, &off, &idx, loss, 1.0, 50);
            assert!(max_sampson(&fit.fundamental(&back)) < 1e-8, "{loss:?}");
        }
    }

    /// Pinned to PoseLib 2.0.5: `refine_fundamental` with `loss_type`
    /// `CAUCHY`, `loss_scale` 1 px and tolerances 1e-16, from the perturbed
    /// rank-two start below, on 40 correspondences with ±0.5 px noise plus 6
    /// outliers in pixels (same LCG and scene). The values come from
    /// `poselib_fundamental_cauchy_pin.py` (kornia-ai-docs `scratch/`);
    /// PoseLib stopped at gradient norm 9.6e-12. PoseLib reports its cost on
    /// internally rescaled points (a constant 1/76249.7 of ours at both the
    /// start and the optimum), so the objective is pinned to the script's
    /// own evaluation of `Σ ln(1 + Sampson² / (1 px)²)` at PoseLib's F. Both
    /// minimize that cost over rank-two F, so they must reach the same
    /// optimum; a 2 px width must not.
    #[test]
    fn fundamental_lm_matches_poselib_cauchy_refinement() {
        let k = Mat3F64::from_cols(
            Vec3F64::new(800.0, 0.0, 0.0),
            Vec3F64::new(0.0, 800.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let r = so3_exp(Vec3F64::new(0.05, -0.1, 0.02));
        let t = Vec3F64::new(0.3, 0.05, 0.02);
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..46 {
            let p = Vec3F64::new(rnd() * 4.0 - 2.0, rnd() * 3.0 - 1.5, rnd() * 4.0 + 4.0);
            let q = r * p + t;
            let (pa, qb) = (k * p, k * q);
            let mut a = Vec2F64::new(pa.x / p.z, pa.y / p.z);
            let mut b = Vec2F64::new(qb.x / q.z, qb.y / q.z);
            if i % 8 == 7 {
                b = Vec2F64::new(rnd() * 640.0, rnd() * 480.0);
            } else {
                a += Vec2F64::new(rnd() - 0.5, rnd() - 0.5);
                b += Vec2F64::new(rnd() - 0.5, rnd() - 0.5);
            }
            x1.push(a);
            x2.push(b);
        }
        let rows = |m: [f64; 9]| {
            Mat3F64::from_cols(
                Vec3F64::new(m[0], m[3], m[6]),
                Vec3F64::new(m[1], m[4], m[7]),
                Vec3F64::new(m[2], m[5], m[8]),
            )
        };
        let f0 = rows([
            -8.855821358719734e-06,
            7.898179070130929e-05,
            0.0006891401095426805,
            -6.275821732668486e-05,
            1.2850554393374926e-05,
            -0.02013022416545354,
            -0.006718342217545551,
            0.026638757700148424,
            -0.9994195961690561,
        ]);
        let poselib_f = rows([
            -3.301241015800895e-07,
            4.465248932164454e-06,
            -0.0043815418090920434,
            -1.9214005835365696e-06,
            1.3592524832805968e-06,
            0.021993422808820128,
            0.003439168827688818,
            -0.023365666750286642,
            0.9994695138692476,
        ]);
        let mut fit = fundamental_fit(&x1, &x2);
        // Residuals in units of the 1 px Cauchy width.
        fit.inv_thr = 1.0;
        let idx: Vec<usize> = (0..x1.len()).collect();
        // Compared in the Hartley-normalized frame, where the entries are
        // balanced, at unit norm and a fixed sign.
        let normalized = |f: Mat3F64| {
            let m = fit.a.inverse() * f * fit.b.inverse();
            let n = m.to_cols_array().iter().map(|v| v * v).sum::<f64>().sqrt();
            let sign = if m.z_axis.z < 0.0 { -1.0 } else { 1.0 };
            m * (sign / n)
        };
        let max_abs = |m: Mat3F64| {
            m.to_cols_array()
                .iter()
                .fold(0.0f64, |acc, v| acc.max(v.abs()))
        };
        let target = normalized(poselib_f);
        // The objective: our cost at PoseLib's F is the script's.
        let at_poselib = cost(
            &fit,
            &fit.state_of(&poselib_f).expect("rank two"),
            &idx,
            Loss::Cauchy,
            1.0,
        );
        assert!(
            (at_poselib / 51.93928395567414 - 1.0).abs() < 1e-10,
            "{at_poselib}"
        );
        // The optimum: from the same start, LM reaches PoseLib's cost and F.
        let s0 = fit.state_of(&f0).expect("rank two");
        assert!(cost(&fit, &s0, &idx, Loss::Cauchy, 1.0) > 2.0 * at_poselib);
        let s = lm(&fit, &s0, &idx, Loss::Cauchy, 1.0, 200);
        let ours = cost(&fit, &s, &idx, Loss::Cauchy, 1.0);
        assert!(ours < at_poselib * (1.0 + 1e-10), "{ours} vs {at_poselib}");
        let off = max_abs(normalized(fit.fundamental(&s)) - target);
        assert!(off < 1e-6, "F off PoseLib's by {off:e}");
        // A wrong width (2 px) reaches a different optimum.
        let wrong = lm(&fit, &s0, &idx, Loss::Cauchy, 4.0, 200);
        let miss = max_abs(normalized(fit.fundamental(&wrong)) - target);
        assert!(miss > 1e3 * off.max(1e-9), "2 px width only {miss:e} off");
    }
}
