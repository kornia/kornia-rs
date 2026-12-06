//! Robust Levenberg–Marquardt refinement of essential matrices in `(R, t)`
//! on the Sampson error, for local optimization.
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
/// non-finite residual, costs the loss's limit at infinity: `c²` under
/// Geman-McClure, so the step is judged on the other points, and `∞` under
/// Huber, which rejects the step.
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

// ---------------------------------------------------------------------------
// EXPERIMENT: joint half-quadratic Welsch refinement (arXiv:2610.05743).
// ---------------------------------------------------------------------------

/// Lower and upper bound of a half-quadratic weight `w = z²`, the flat
/// starting weight and the z-pivot regularizer of the reference
/// implementation (LocalOptimizationDoneRight.jl `lift_core.jl`).
const HQ_W_LO: f64 = 1e-9;
const HQ_W_HI: f64 = 1.0;
const HQ_W0: f64 = 0.95;
const HQ_MU: f64 = 1e-9;
/// Ridge added to the reduced normal matrix before solving.
const HQ_RIDGE: f64 = 1e-9;
/// A model increment below this ends the refinement.
const HQ_INCREMENT_TOL: f64 = 1e-10;

/// Welsch cost `ρ(r²) = c²/2 (1 − exp(−r²/c²))`; an invalid point costs the
/// limit `c²/2`.
#[inline]
fn welsch(r2: f64, c2: f64) -> f64 {
    if r2.is_finite() {
        0.5 * c2 * (1.0 - (-r2 / c2).exp())
    } else {
        0.5 * c2
    }
}

/// Total Welsch cost of all `n` observations at `s`.
fn welsch_cost<const D: usize, F: LmFit<D>>(fit: &F, s: &F::State, idx: &[usize], c2: f64) -> f64 {
    let prep = fit.prepare(s, false);
    let (mut r, mut j) = ([0.0; 2], [[0.0; D]; 2]);
    let mut total = 0.0;
    for &i in idx {
        let rows = fit.eval(&prep, i, &mut r, &mut j, false);
        let r2 = if rows == 0 {
            f64::INFINITY
        } else {
            r[..rows].iter().map(|x| x * x).sum()
        };
        total += welsch(r2, c2);
    }
    total
}

/// `κ'(z)²` of the Welsch lift `κ(z)² = c² (w ln w − w + 1)`, `w = z²`:
/// `c² w (ln w)² / (w ln w − w + 1)`, with its limit `2c²` at `w → 1`.
#[inline]
fn welsch_hreg(w: f64, lnw: f64, c2: f64, zero_clamp: bool) -> f64 {
    if zero_clamp && w >= HQ_W_HI {
        return 0.0;
    }
    let den = w * lnw - w + 1.0;
    if 1.0 - w < 1e-5 || den <= 0.0 {
        2.0 * c2
    } else {
        c2 * w * lnw * lnw / den
    }
}

/// Joint Gauss–Newton on the lifted Welsch residuals `[z r; κ(z)]` over the
/// model and one weight per observation (all `n` of them), the weights
/// eliminated by a Schur complement; at most `iters` model updates. Every
/// step is taken; the iterate with the lowest Welsch cost is returned (`s0`
/// if none is lower).
pub(super) fn hq_welsch<const D: usize, F: LmFit<D>>(
    fit: &F,
    s0: &F::State,
    n: usize,
    c2: f64,
    iters: usize,
    zero_clamp: bool,
) -> F::State {
    let idx: Vec<usize> = (0..n).collect();
    hq_welsch_on(fit, s0, &idx, c2, iters, zero_clamp, 0.0)
}

/// [`hq_welsch`] over the observations `idx`; `cost_tol > 0` also stops once
/// an update lowers the Welsch cost by less than that fraction.
pub(super) fn hq_welsch_on<const D: usize, F: LmFit<D>>(
    fit: &F,
    s0: &F::State,
    idx: &[usize],
    c2: f64,
    iters: usize,
    zero_clamp: bool,
    cost_tol: f64,
) -> F::State {
    let n = idx.len();
    let mut s = s0.clone();
    let mut best = s0.clone();
    let mut best_cost = welsch_cost(fit, &s, idx, c2);
    if !best_cost.is_finite() {
        return best;
    }
    let mut z = vec![HQ_W0.sqrt(); n];
    let mut di = vec![0.0; n];
    let mut gz = vec![0.0; n];
    let mut jtr_all = vec![[0.0; D]; n];
    let (mut r, mut j) = ([0.0; 2], [[0.0; D]; 2]);
    let (z_lo, z_hi) = (HQ_W_LO.sqrt(), HQ_W_HI.sqrt());
    for _ in 0..iters {
        let prep = fit.prepare(&s, true);
        let mut h = SMatrix::<f64, D, D>::zeros();
        let mut g = SVector::<f64, D>::zeros();
        for (slot, &obs) in idx.iter().enumerate() {
            let i = slot;
            let rows = fit.eval(&prep, obs, &mut r, &mut j, true);
            let rsq: f64 = r[..rows].iter().map(|x| x * x).sum();
            if rows == 0 || !rsq.is_finite() {
                di[i] = 0.0;
                continue;
            }
            let zi = z[i];
            let w = (zi * zi).clamp(HQ_W_LO, HQ_W_HI);
            let lnw = w.ln();
            let rinv2 = -c2 * lnw;
            let d = 1.0 / (rsq + welsch_hreg(w, lnw, c2, zero_clamp) + HQ_MU);
            let gzi = zi * (rsq - rinv2);
            let mut jtr = [0.0; D];
            for row in 0..rows {
                for a in 0..D {
                    jtr[a] += j[row][a] * r[row];
                }
            }
            // b = z Jᵀr; g += (z − d gz) b; H += w JᵀJ − d b bᵀ.
            let gcoef = (zi - d * gzi) * zi;
            let bb = d * zi * zi;
            for a in 0..D {
                g[a] += gcoef * jtr[a];
                for b in a..D {
                    let mut jtj = 0.0;
                    for row in 0..rows {
                        jtj += j[row][a] * j[row][b];
                    }
                    h[(a, b)] += w * jtj - bb * jtr[a] * jtr[b];
                }
            }
            di[i] = d;
            gz[i] = gzi;
            jtr_all[i] = jtr;
        }
        for a in 0..D {
            for b in 0..a {
                h[(a, b)] = h[(b, a)];
            }
            h[(a, a)] += HQ_RIDGE;
        }
        // The reduced matrix is positive semidefinite; a failed solve ends
        // the refinement, as in the reference implementation.
        let Some(chol) = h.cholesky() else {
            break;
        };
        let delta = chol.solve(&(-g));
        if !delta.iter().all(|x| x.is_finite()) {
            break;
        }
        let mut dvec = [0.0; D];
        for a in 0..D {
            dvec[a] = delta[a];
        }
        for i in 0..n {
            if di[i] == 0.0 {
                continue;
            }
            let mut jd = 0.0;
            for a in 0..D {
                jd += jtr_all[i][a] * dvec[a];
            }
            let dz = -di[i] * (gz[i] + z[i] * jd);
            z[i] = (z[i] + dz).clamp(z_lo, z_hi);
        }
        s = fit.retract(&s, &dvec);
        let c = welsch_cost(fit, &s, idx, c2);
        let stalled = cost_tol > 0.0 && c <= best_cost && best_cost - c < cost_tol * best_cost;
        if c < best_cost {
            best_cost = c;
            best = s.clone();
        }
        if stalled {
            break;
        }
        if delta.norm() < HQ_INCREMENT_TOL {
            break;
        }
    }
    best
}

/// Rank-two fundamental matrix `F = A · U diag(cos φ, sin φ, 0) Vᵀ · B`
/// (Bartoli and Sturm's minimal parametrization) scored on pixel points,
/// with `A = T₂ᵀ`, `B = T₁` Hartley normalizations so the factors are well
/// conditioned.
pub(super) struct FundamentalLm<'a> {
    /// Points in the first image (pixels).
    pub x1: &'a [Vec2F64],
    /// Corresponding points in the second image.
    pub x2: &'a [Vec2F64],
    /// Left factor `T₂ᵀ`.
    pub a: Mat3F64,
    /// Right factor `T₁`.
    pub b: Mat3F64,
    /// Inverse inlier threshold.
    pub inv_thr: f64,
}

/// `(U, V, φ)` of a rank-two fundamental matrix.
#[derive(Clone)]
pub(super) struct RankTwo {
    /// Left rotation.
    pub u: Mat3F64,
    /// Right rotation.
    pub v: Mat3F64,
    /// Singular-value angle.
    pub phi: f64,
}

impl FundamentalLm<'_> {
    /// The pixel-space fundamental matrix of `s`.
    pub(super) fn fundamental(&self, s: &RankTwo) -> Mat3F64 {
        let d = Mat3F64::from_diagonal(Vec3F64::new(s.phi.cos(), s.phi.sin(), 0.0));
        self.a * s.u * d * s.v.transpose() * self.b
    }

    /// The parametrization of the pixel-space `f` (projected to rank two).
    pub(super) fn state_of(&self, f: &Mat3F64) -> Option<RankTwo> {
        let fnorm = self.a.inverse() * *f * self.b.inverse();
        let (mut u, sv, mut v) = crate::pose::essential::svd3_robust(&fnorm)?;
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
                dfs[k] = self.a * s.u * hat(basis(k)) * d * vt * self.b;
                let e = basis(k);
                let neg = hat(Vec3F64::new(-e.x, -e.y, -e.z));
                dfs[k + 3] = self.a * s.u * d * neg * vt * self.b;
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

/// Homography `H = T₂⁻¹ Hₙ T₁` with unit-norm `Hₙ` in Hartley-normalized
/// coordinates, eight tangent directions, scored by the forward transfer
/// error in pixels (two residual rows).
pub(super) struct HomographyLm<'a> {
    /// Points in the first image (pixels).
    pub x1: &'a [Vec2F64],
    /// Corresponding points in the second image.
    pub x2: &'a [Vec2F64],
    /// `T₁`.
    pub t1: Mat3F64,
    /// `T₂⁻¹`.
    pub t2_inv: Mat3F64,
    /// Inverse inlier threshold.
    pub inv_thr: f64,
}

/// Orthonormal basis of the 8-dimensional complement of the unit 9-vector
/// `h` (Householder reflection), each as a column-major 3×3 matrix.
fn tangent9(h: &[f64; 9]) -> [Mat3F64; 8] {
    let mut i0 = 0;
    for i in 1..9 {
        if h[i].abs() > h[i0].abs() {
            i0 = i;
        }
    }
    let sign = if h[i0] >= 0.0 { 1.0 } else { -1.0 };
    let mut v = *h;
    v[i0] += sign;
    let vv: f64 = v.iter().map(|x| x * x).sum();
    let mut out = [Mat3F64::ZERO; 8];
    let mut slot = 0;
    for col in 0..9 {
        if col == i0 {
            continue;
        }
        // Column `col` of I − 2 v vᵀ / vᵀv.
        let mut e = [0.0; 9];
        for (row, x) in e.iter_mut().enumerate() {
            *x = if row == col { 1.0 } else { 0.0 } - 2.0 * v[row] * v[col] / vv;
        }
        out[slot] = Mat3F64::from_cols_array(&e);
        slot += 1;
    }
    out
}

impl HomographyLm<'_> {
    /// The pixel-space homography of the unit-norm normalized `hn`.
    pub(super) fn homography(&self, hn: &[f64; 9]) -> Mat3F64 {
        self.t2_inv * Mat3F64::from_cols_array(hn) * self.t1
    }

    /// The unit-norm normalized state of the pixel-space `h`.
    pub(super) fn state_of(&self, h: &Mat3F64) -> Option<[f64; 9]> {
        let hn: [f64; 9] = (self.t2_inv.inverse() * *h * self.t1.inverse()).into();
        let norm = hn.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        Some(hn.map(|x| x / norm))
    }
}

impl LmFit<8> for HomographyLm<'_> {
    type State = [f64; 9];
    type Prep = (Mat3F64, [Mat3F64; 8]);

    fn prepare(&self, s: &[f64; 9], jacobian: bool) -> Self::Prep {
        let h = self.homography(s);
        let mut dhs = [Mat3F64::ZERO; 8];
        if jacobian {
            for (k, b) in tangent9(s).iter().enumerate() {
                dhs[k] = self.t2_inv * *b * self.t1;
            }
        }
        (h, dhs)
    }

    #[inline]
    fn eval(
        &self,
        prep: &Self::Prep,
        i: usize,
        r: &mut [f64; 2],
        j: &mut [[f64; 8]; 2],
        jacobian: bool,
    ) -> usize {
        let p1 = Vec3F64::new(self.x1[i].x, self.x1[i].y, 1.0);
        let p = prep.0 * p1;
        if !(p.z.abs() > 1e-12) {
            return 0;
        }
        let iw = 1.0 / p.z;
        let (u, v) = (p.x * iw, p.y * iw);
        r[0] = (u - self.x2[i].x) * self.inv_thr;
        r[1] = (v - self.x2[i].y) * self.inv_thr;
        if jacobian {
            for (k, dh) in prep.1.iter().enumerate() {
                let dp = *dh * p1;
                j[0][k] = (dp.x - u * dp.z) * iw * self.inv_thr;
                j[1][k] = (dp.y - v * dp.z) * iw * self.inv_thr;
            }
        }
        2
    }

    fn retract(&self, s: &[f64; 9], d: &[f64; 8]) -> [f64; 9] {
        let basis = tangent9(s);
        let mut m: [f64; 9] = *s;
        for (k, b) in basis.iter().enumerate() {
            let arr: [f64; 9] = (*b).into();
            for (x, y) in m.iter_mut().zip(arr) {
                *x += d[k] * y;
            }
        }
        let norm = m.iter().map(|x| x * x).sum::<f64>().sqrt();
        m.map(|x| x / norm)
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
        for loss in [Loss::GemanMcClure, Loss::Huber] {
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
        for loss in [Loss::GemanMcClure, Loss::Huber] {
            let c0 = cost(&fit, &s0, &idx, loss, 1e4);
            let s1 = lm(&fit, &s0, &idx, loss, 1e4, 25);
            assert!(cost(&fit, &s1, &idx, loss, 1e4) < c0, "{loss:?}");
        }
    }

    // ---- EXPERIMENT: half-quadratic Welsch -------------------------------

    /// Central differences of `fit.eval` along each tangent direction.
    fn check_jacobian<const D: usize, F: LmFit<D>>(fit: &F, s: &F::State, n: usize, h: f64) {
        let prep = fit.prepare(s, true);
        for i in 0..n {
            let (mut r, mut j) = ([0.0; 2], [[0.0; D]; 2]);
            let rows = fit.eval(&prep, i, &mut r, &mut j, true);
            assert!(rows > 0);
            for k in 0..D {
                let mut d = [0.0; D];
                d[k] = h;
                let (mut rp, mut rm, mut jj) = ([0.0; 2], [0.0; 2], [[0.0; D]; 2]);
                fit.eval(&fit.prepare(&fit.retract(s, &d), false), i, &mut rp, &mut jj, false);
                d[k] = -h;
                fit.eval(&fit.prepare(&fit.retract(s, &d), false), i, &mut rm, &mut jj, false);
                for row in 0..rows {
                    let num = (rp[row] - rm[row]) / (2.0 * h);
                    assert!(
                        (num - j[row][k]).abs() < 1e-5 * (1.0 + num.abs()),
                        "obs {i} row {row} dof {k}: {num} vs {}",
                        j[row][k]
                    );
                }
            }
        }
    }

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f64) / (1u64 << 31) as f64
    }

    /// A pixel-space stereo scene: 80 inliers with ±`noise` px, then 20
    /// outliers; returns the points and the true fundamental matrix.
    fn stereo_scene(noise: f64) -> (Vec<Vec2F64>, Vec<Vec2F64>, Mat3F64) {
        let k = Mat3F64::from_cols(
            Vec3F64::new(500.0, 0.0, 0.0),
            Vec3F64::new(0.0, 500.0, 0.0),
            Vec3F64::new(320.0, 240.0, 1.0),
        );
        let r = so3_exp(Vec3F64::new(0.04, -0.12, 0.03));
        let t = Vec3F64::new(0.8, 0.15, 0.25).normalize();
        let mut seed = 7u64;
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for i in 0..100 {
            let p = Vec3F64::new(
                lcg(&mut seed) * 4.0 - 2.0,
                lcg(&mut seed) * 3.0 - 1.5,
                lcg(&mut seed) * 4.0 + 4.0,
            );
            let q = r * p + t;
            let (a, b) = (k * p, k * q);
            let mut u = Vec2F64::new(a.x / a.z, a.y / a.z);
            let mut v = Vec2F64::new(b.x / b.z, b.y / b.z);
            if i >= 80 {
                v = Vec2F64::new(lcg(&mut seed) * 640.0, lcg(&mut seed) * 480.0);
            } else {
                u += Vec2F64::new(
                    (lcg(&mut seed) - 0.5) * 2.0 * noise,
                    (lcg(&mut seed) - 0.5) * 2.0 * noise,
                );
                v += Vec2F64::new(
                    (lcg(&mut seed) - 0.5) * 2.0 * noise,
                    (lcg(&mut seed) - 0.5) * 2.0 * noise,
                );
            }
            x1.push(u);
            x2.push(v);
        }
        let k_inv = k.inverse();
        let f = k_inv.transpose() * hat(t) * r * k_inv;
        (x1, x2, f)
    }

    fn hartley(pts: &[Vec2F64]) -> Mat3F64 {
        crate::pose::normalize::hartley_transform(crate::pose::normalize::hartley_of(
            pts,
            0..pts.len(),
        ))
    }

    /// RMS of the residual norms of the first `m` observations.
    fn rms<const D: usize, F: LmFit<D>>(fit: &F, s: &F::State, m: usize) -> f64 {
        let prep = fit.prepare(s, false);
        let (mut r, mut j) = ([0.0; 2], [[0.0; D]; 2]);
        let mut acc = 0.0;
        for i in 0..m {
            let rows = fit.eval(&prep, i, &mut r, &mut j, false);
            acc += r[..rows].iter().map(|x| x * x).sum::<f64>();
        }
        (acc / m as f64).sqrt()
    }

    #[test]
    fn fundamental_lm_jacobian_and_round_trip() {
        let (x1, x2, f) = stereo_scene(0.3);
        let fit = FundamentalLm {
            x1: &x1,
            x2: &x2,
            a: hartley(&x2).transpose(),
            b: hartley(&x1),
            inv_thr: 2.0,
        };
        let s = fit.state_of(&f).expect("state");
        // The parametrization reproduces F up to scale.
        let g = fit.fundamental(&s);
        let (fa, ga): ([f64; 9], [f64; 9]) = (f.into(), g.into());
        let (nf, ng) = (
            fa.iter().map(|x| x * x).sum::<f64>().sqrt(),
            ga.iter().map(|x| x * x).sum::<f64>().sqrt(),
        );
        let d = fa
            .iter()
            .zip(ga)
            .map(|(a, b)| (a / nf - b / ng).abs().min((a / nf + b / ng).abs()))
            .fold(0.0, f64::max);
        assert!(d < 1e-9, "{d}");
        check_jacobian(&fit, &s, 30, 1e-6);
    }

    #[test]
    fn homography_lm_jacobian_and_round_trip() {
        let h = Mat3F64::from_cols(
            Vec3F64::new(1.1, 0.05, 1e-4),
            Vec3F64::new(-0.08, 0.95, -2e-4),
            Vec3F64::new(12.0, -7.0, 1.0),
        );
        let x1: Vec<Vec2F64> = (0..30)
            .map(|i| Vec2F64::new(40.0 + 19.0 * i as f64, 30.0 + 13.0 * ((i * 7) % 11) as f64))
            .collect();
        let x2: Vec<Vec2F64> = x1
            .iter()
            .map(|p| {
                let q = h * Vec3F64::new(p.x, p.y, 1.0);
                Vec2F64::new(q.x / q.z + 0.3, q.y / q.z - 0.2)
            })
            .collect();
        let fit = HomographyLm {
            x1: &x1,
            x2: &x2,
            t1: hartley(&x1),
            t2_inv: hartley(&x2).inverse(),
            inv_thr: 0.5,
        };
        let s = fit.state_of(&h).expect("state");
        let g = fit.homography(&s);
        let g = g * (1.0 / g.z_axis.z);
        let (ha, ga): ([f64; 9], [f64; 9]) = (h.into(), g.into());
        for (a, b) in ha.iter().zip(ga) {
            assert!((a - b).abs() < 1e-9 * (1.0 + a.abs()), "{a} {b}");
        }
        check_jacobian(&fit, &s, 30, 1e-6);
        // Retraction keeps unit norm.
        let s1 = fit.retract(&s, &[0.01, -0.02, 0.0, 0.03, 0.0, 0.0, -0.01, 0.02]);
        assert!((s1.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// From a perturbed seed on noisy matches with 20 % gross outliers, the
    /// half-quadratic Welsch refinement over all points moves the model
    /// close to the noise floor of the inliers.
    #[test]
    fn hq_welsch_recovers_fundamental_under_outliers() {
        let (x1, x2, f) = stereo_scene(0.3);
        let fit = FundamentalLm {
            x1: &x1,
            x2: &x2,
            a: hartley(&x2).transpose(),
            b: hartley(&x1),
            inv_thr: 1.0,
        };
        let truth = fit.state_of(&f).expect("state");
        let seed = fit.retract(&truth, &[0.004, -0.003, 0.002, 0.003, 0.002, -0.004, 0.01]);
        let (r_truth, r_seed) = (rms(&fit, &truth, 80), rms(&fit, &seed, 80));
        // Width 1.6 × the ~0.25 px Sampson noise.
        let s = hq_welsch(&fit, &seed, x1.len(), 0.16, 25, false);
        let r_hq = rms(&fit, &s, 80);
        assert!(r_seed > 3.0 * r_truth, "seed {r_seed} truth {r_truth}");
        assert!(r_hq < 1.1 * r_truth, "hq {r_hq} truth {r_truth} seed {r_seed}");
    }

    #[test]
    fn hq_welsch_recovers_essential_and_homography_under_outliers() {
        // Essential: same scene, (R, t) refinement in pixel space.
        let (x1, x2, _) = stereo_scene(0.3);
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
            inv_thr: 1.0,
        };
        let truth = Pose {
            r: so3_exp(Vec3F64::new(0.04, -0.12, 0.03)),
            t: Vec3F64::new(0.8, 0.15, 0.25).normalize(),
        };
        let seed = fit.retract(&truth, &[0.01, -0.008, 0.006, 0.05, -0.04]);
        let (r_truth, r_seed) = (rms(&fit, &truth, 80), rms(&fit, &seed, 80));
        let s = hq_welsch(&fit, &seed, x1.len(), 0.16, 25, false);
        let r_hq = rms(&fit, &s, 80);
        assert!(r_seed > 3.0 * r_truth, "seed {r_seed} truth {r_truth}");
        assert!(r_hq < 1.1 * r_truth, "E: hq {r_hq} truth {r_truth} seed {r_seed}");

        // Homography: a plane with ±0.5 px noise and 25 % outliers.
        let h = Mat3F64::from_cols(
            Vec3F64::new(1.1, 0.05, 1e-4),
            Vec3F64::new(-0.08, 0.95, -2e-4),
            Vec3F64::new(12.0, -7.0, 1.0),
        );
        let mut seed_rng = 11u64;
        let (mut y1, mut y2) = (Vec::new(), Vec::new());
        for i in 0..100 {
            let p = Vec2F64::new(lcg(&mut seed_rng) * 600.0, lcg(&mut seed_rng) * 450.0);
            let q = h * Vec3F64::new(p.x, p.y, 1.0);
            let mut v = Vec2F64::new(q.x / q.z, q.y / q.z);
            if i >= 75 {
                v = Vec2F64::new(lcg(&mut seed_rng) * 640.0, lcg(&mut seed_rng) * 480.0);
            } else {
                v += Vec2F64::new(lcg(&mut seed_rng) - 0.5, lcg(&mut seed_rng) - 0.5);
            }
            y1.push(p);
            y2.push(v);
        }
        let hfit = HomographyLm {
            x1: &y1,
            x2: &y2,
            t1: hartley(&y1),
            t2_inv: hartley(&y2).inverse(),
            inv_thr: 1.0,
        };
        let truth = hfit.state_of(&h).expect("state");
        let seed = hfit.retract(&truth, &[0.003, -0.002, 0.002, 0.001, -0.003, 0.002, 0.001, -0.001]);
        let (r_truth, r_seed) = (rms(&hfit, &truth, 75), rms(&hfit, &seed, 75));
        // Per-coordinate noise ≈ 0.29 px; width 1.6 × that.
        let s = hq_welsch(&hfit, &seed, y1.len(), 0.21, 25, false);
        let r_hq = rms(&hfit, &s, 75);
        assert!(r_seed > 3.0 * r_truth, "seed {r_seed} truth {r_truth}");
        assert!(r_hq < 1.05 * r_truth, "H: hq {r_hq} truth {r_truth} seed {r_seed}");
    }
}
