//! Least-squares null vectors of 9×9 normal matrices (`AᵀA` of the
//! eight-point and DLT systems) by Rayleigh-quotient iteration.
//!
//! A full symmetric eigendecomposition is the robust way to take the
//! eigenvector of the smallest eigenvalue, but most of its work goes into the
//! eight eigenpairs nobody uses. Three inverse iterations followed by
//! Rayleigh-quotient iteration (cubically convergent, whatever the eigenvalue
//! gap) find the one that is needed in a fraction of the time. The result is
//! verified, and callers fall back to their eigendecomposition when the
//! verification fails, so the returned vector is always the smallest
//! eigenvalue's, to rounding. The solves and the definiteness checks use
//! nalgebra's fixed-size Cholesky and LU factorizations.

use nalgebra::{SMatrix, SVector};

type Mat9 = SMatrix<f64, 9, 9>;
type Vec9 = SVector<f64, 9>;

/// `m + shift·I`.
fn shifted(m: &Mat9, shift: f64) -> Mat9 {
    let mut s = *m;
    for i in 0..9 {
        s[(i, i)] += shift;
    }
    s
}

/// Whether `m + shift·I` is positive definite (its Cholesky factor exists).
fn positive_definite(m: &Mat9, shift: f64) -> bool {
    shifted(m, shift).cholesky().is_some()
}

/// Scale `x` to unit length; `false` if its norm is zero or not finite.
fn normalize(x: &mut Vec9) -> bool {
    let n = x.norm();
    if !(n.is_finite() && n > 0.0) {
        return false;
    }
    *x /= n;
    true
}

/// Rayleigh quotient `xᵀ m x` of the unit `x` and the residual `‖m x − λ x‖`.
fn rayleigh(m: &Mat9, x: &Vec9) -> (f64, f64) {
    let y = m * x;
    let lambda = x.dot(&y);
    (lambda, (y - x * lambda).norm())
}

/// Shift of the starting Cholesky factor, relative to the trace.
const START_SHIFT: f64 = 1e-13;
/// Accepted eigen-residual `‖m x − λ x‖`, relative to the trace.
const RESIDUAL_TOL: f64 = 1e-12;
/// Margin below `λ` that `m − (λ − margin) I` must stay positive definite at,
/// relative to the trace.
const ORDER_MARGIN: f64 = 1e-12;
/// Rayleigh-quotient iterations at most.
const MAX_RQI: usize = 8;
/// Inverse iterations with the shifted Cholesky factor before the
/// Rayleigh-quotient iterations.
const INVERSE_ITERATIONS: usize = 3;
/// The Rayleigh-quotient iterations stop early once the residual is this
/// fraction of [`RESIDUAL_TOL`].
const EARLY_STOP_FRACTION: f64 = 0.01;
/// Largest accepted angle (radians) between the result and the smallest
/// eigenvalue's eigenvector, bounded by Davis–Kahan as the residual over the
/// gap to the second-smallest eigenvalue.
const ANGLE_TOL: f64 = 1e-6;

/// Unit eigenvector of the smallest eigenvalue of the symmetric positive
/// semidefinite `m`, by Rayleigh-quotient iteration.
///
/// The result is verified: its eigen-residual `r` is at most
/// `1e-12 · trace(m)`; `m − (λ − ε) I` is positive definite, so no eigenvalue
/// lies below its own; and the second-smallest eigenvalue (that of `m` with
/// the result deflated) exceeds `λ + r / 1e-6`, so by Davis–Kahan the result
/// is within 1e-6 rad of the true eigenvector even when the two smallest
/// eigenvalues are close (a clustered spectrum falls back). With `min_gap`,
/// the second-smallest eigenvalue must also exceed `min_gap · trace(m)`, for
/// callers whose degeneracy test reads it.
///
/// Returns `None` when `m` has a non-finite entry or a non-positive trace,
/// or when a check fails; callers then use a full eigendecomposition. The
/// sign is normalized so the largest-magnitude entry is positive.
pub(super) fn smallest_eigenvector_9(m: &[[f64; 9]; 9], min_gap: Option<f64>) -> Option<[f64; 9]> {
    let m = Mat9::from_fn(|r, c| m[r][c]);
    let tr = m.trace();
    if !(tr.is_finite() && tr > 0.0) {
        return None;
    }
    let start = shifted(&m, START_SHIFT * tr).cholesky()?;
    // A fixed start with every direction present.
    let mut x = Vec9::from_column_slice(&[1.0, -0.73, 0.51, 0.37, -0.29, 0.23, -0.19, 0.17, 0.13]);
    for _ in 0..INVERSE_ITERATIONS {
        start.solve_mut(&mut x);
        if !normalize(&mut x) {
            return None;
        }
    }
    for _ in 0..MAX_RQI {
        let (lambda, res) = rayleigh(&m, &x);
        if res <= EARLY_STOP_FRACTION * RESIDUAL_TOL * tr {
            break;
        }
        // `None`: exactly singular at λ, so x is the eigenvector.
        let Some(mut z) = shifted(&m, -lambda).lu().solve(&x) else {
            break;
        };
        if !z.iter().all(|v| v.is_finite()) {
            break;
        }
        if !normalize(&mut z) {
            return None;
        }
        x = z;
    }
    let (lambda, res) = rayleigh(&m, &x);
    if res.is_nan() || res > RESIDUAL_TOL * tr {
        return None;
    }
    if !positive_definite(&m, ORDER_MARGIN * tr - lambda) {
        return None;
    }
    // `m + tr x xᵀ` moves the smallest eigenvalue above the others, so its
    // smallest eigenvalue is m's second; it must clear the Davis–Kahan floor
    // (and the caller's gap).
    let floor = (lambda + res / ANGLE_TOL).max(min_gap.map_or(0.0, |gap| gap * tr));
    let deflated = m + x * x.transpose() * tr;
    if !positive_definite(&deflated, -floor) {
        return None;
    }
    let k = x.iamax();
    if x[k] < 0.0 {
        x.neg_mut();
    }
    let mut out = [0.0; 9];
    out.copy_from_slice(x.as_slice());
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Normal matrix of `rows` noisy eight-point design rows.
    fn design(rows: usize, seed: u64, noise: f64) -> [[f64; 9]; 9] {
        let mut s = seed;
        let mut rnd = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        // A fixed rank-two F; points x2ᵀ F x1 ≈ 0 by solving for x2.y.
        let f = [[0.1, -0.4, 0.2], [0.3, 0.05, -0.6], [-0.2, 0.7, 0.01]];
        let mut m = [[0.0f64; 9]; 9];
        for _ in 0..rows {
            let (x, y) = (2.0 * rnd(), 2.0 * rnd());
            let l = [
                f[0][0] * x + f[0][1] * y + f[0][2],
                f[1][0] * x + f[1][1] * y + f[1][2],
                f[2][0] * x + f[2][1] * y + f[2][2],
            ];
            let xp = 2.0 * rnd();
            let yp = -(l[0] * xp + l[2]) / l[1] + noise * rnd();
            let row = [xp * x, xp * y, xp, yp * x, yp * y, yp, x, y, 1.0];
            for a in 0..9 {
                for b in 0..9 {
                    m[a][b] += row[a] * row[b];
                }
            }
        }
        m
    }

    #[test]
    fn matches_the_eigendecomposition() {
        let mut accepted = 0;
        for seed in 0..200 {
            let m = design(10 + (seed as usize % 50), seed, 1e-3 * (seed % 4) as f64);
            let eig = SMatrix::<f64, 9, 9>::from_fn(|r, c| m[r][c]).symmetric_eigen();
            let k = (0..9)
                .min_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]))
                .unwrap_or(0);
            let v = eig.eigenvectors.column(k);
            if let Some(w) = smallest_eigenvector_9(&m, Some(1e6 * 64.0 * f64::EPSILON)) {
                accepted += 1;
                let dot: f64 = (0..9).map(|i| v[i] * w[i]).sum();
                assert!((dot.abs() - 1.0).abs() < 1e-9, "seed {seed}: {dot}");
            }
        }
        assert!(accepted >= 190, "accepted {accepted}/200");
    }

    #[test]
    fn declines_a_two_dimensional_null_space() {
        // Seven exact rows leave two null directions.
        let m = design(7, 3, 0.0);
        assert!(smallest_eigenvector_9(&m, Some(1e6 * 64.0 * f64::EPSILON)).is_none());
    }

    #[test]
    fn declines_or_resolves_a_clustered_spectrum() {
        // The two smallest eigenvalues 1e-14 apart (relative to the trace):
        // the residual and order checks alone accept a mixture of their
        // eigenvectors, so the gap check must decline it (or the result must
        // be the true null direction).
        let mut m = [[0.0f64; 9]; 9];
        m[1][1] = 1e-14;
        for (i, row) in m.iter_mut().enumerate().skip(2) {
            row[i] = 1.0;
        }
        if let Some(x) = smallest_eigenvector_9(&m, None) {
            assert!(x[0].abs() >= (1e-6f64).cos(), "{x:?}");
        }
    }

    #[test]
    fn declines_non_finite_input() {
        let mut m = design(20, 1, 1e-3);
        m[0][0] = f64::NAN;
        assert!(smallest_eigenvector_9(&m, None).is_none());
    }
}
