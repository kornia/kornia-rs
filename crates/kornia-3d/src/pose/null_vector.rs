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
//! eigenvalue's, to rounding.

/// Lower Cholesky factor of `m + shift·I`, or `None` if that is not positive
/// definite.
fn cholesky(m: &[[f64; 9]; 9], shift: f64) -> Option<[[f64; 9]; 9]> {
    let mut l = [[0.0f64; 9]; 9];
    for i in 0..9 {
        for j in 0..=i {
            let dot: f64 = l[i][..j].iter().zip(&l[j][..j]).map(|(a, b)| a * b).sum();
            let acc = m[i][j] + if i == j { shift } else { 0.0 } - dot;
            if i == j {
                // Not positive definite (or NaN).
                if acc.is_nan() || acc <= 0.0 {
                    return None;
                }
                l[i][i] = acc.sqrt();
            } else {
                l[i][j] = acc / l[j][j];
            }
        }
    }
    Some(l)
}

/// Solve `L Lᵀ x = b` in place.
fn cholesky_solve(l: &[[f64; 9]; 9], x: &mut [f64; 9]) {
    for i in 0..9 {
        let mut acc = x[i];
        for k in 0..i {
            acc -= l[i][k] * x[k];
        }
        x[i] = acc / l[i][i];
    }
    for i in (0..9).rev() {
        let mut acc = x[i];
        for k in i + 1..9 {
            acc -= l[k][i] * x[k];
        }
        x[i] = acc / l[i][i];
    }
}

/// Solve `a y = x` in place by Gaussian elimination with partial pivoting;
/// `false` if `a` is singular or the solution is not finite.
fn lu_solve(mut a: [[f64; 9]; 9], x: &mut [f64; 9]) -> bool {
    for c in 0..9 {
        let mut p = c;
        for r in c + 1..9 {
            if a[r][c].abs() > a[p][c].abs() {
                p = r;
            }
        }
        if a[p][c] == 0.0 || a[p][c].is_nan() {
            return false;
        }
        a.swap(c, p);
        x.swap(c, p);
        let pivot = a[c];
        for r in c + 1..9 {
            let f = a[r][c] / pivot[c];
            for (v, p) in a[r][c..].iter_mut().zip(&pivot[c..]) {
                *v -= f * p;
            }
            x[r] -= f * x[c];
        }
    }
    for c in (0..9).rev() {
        let mut acc = x[c];
        for k in c + 1..9 {
            acc -= a[c][k] * x[k];
        }
        x[c] = acc / a[c][c];
    }
    x.iter().all(|v| v.is_finite())
}

/// Scale `x` to unit length; `false` if its norm is zero or not finite.
fn normalize(x: &mut [f64; 9]) -> bool {
    let n = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(n.is_finite() && n > 0.0) {
        return false;
    }
    x.iter_mut().for_each(|v| *v /= n);
    true
}

fn mat_vec(m: &[[f64; 9]; 9], x: &[f64; 9]) -> [f64; 9] {
    let mut y = [0.0; 9];
    for (yi, row) in y.iter_mut().zip(m) {
        *yi = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    y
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

/// Unit eigenvector of the smallest eigenvalue of the symmetric positive
/// semidefinite `m`, by Rayleigh-quotient iteration.
///
/// The result is verified: its eigen-residual is at most `1e-12 · trace(m)`,
/// and `m − (λ − ε) I` is positive definite, so no eigenvalue lies below its
/// own. With `min_gap`, the second-smallest eigenvalue (that of `m` with the
/// result deflated) must also exceed `min_gap · trace(m)`, for callers whose
/// degeneracy test reads it.
///
/// Returns `None` when `m` has a non-finite entry or a non-positive trace,
/// or when a check fails; callers then use a full eigendecomposition. The
/// sign is normalized so the largest-magnitude entry is positive.
pub(super) fn smallest_eigenvector_9(m: &[[f64; 9]; 9], min_gap: Option<f64>) -> Option<[f64; 9]> {
    let tr: f64 = (0..9).map(|i| m[i][i]).sum();
    if !(tr.is_finite() && tr > 0.0) {
        return None;
    }
    let l = cholesky(m, START_SHIFT * tr)?;
    // A fixed start with every direction present.
    let mut x = [1.0, -0.73, 0.51, 0.37, -0.29, 0.23, -0.19, 0.17, 0.13];
    for _ in 0..3 {
        cholesky_solve(&l, &mut x);
        if !normalize(&mut x) {
            return None;
        }
    }
    for _ in 0..MAX_RQI {
        let y = mat_vec(m, &x);
        let lambda: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        let res = y
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - lambda * b).powi(2))
            .sum::<f64>()
            .sqrt();
        if res <= 0.01 * RESIDUAL_TOL * tr {
            break;
        }
        let mut shifted = *m;
        for (i, row) in shifted.iter_mut().enumerate() {
            row[i] -= lambda;
        }
        let mut z = x;
        if !lu_solve(shifted, &mut z) {
            break; // exactly singular at λ: x is the eigenvector
        }
        if !normalize(&mut z) {
            return None;
        }
        x = z;
    }
    let y = mat_vec(m, &x);
    let lambda: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
    let res = y
        .iter()
        .zip(&x)
        .map(|(a, b)| (a - lambda * b).powi(2))
        .sum::<f64>()
        .sqrt();
    if res.is_nan() || res > RESIDUAL_TOL * tr {
        return None;
    }
    cholesky(m, ORDER_MARGIN * tr - lambda)?;
    if let Some(gap) = min_gap {
        // `m + tr x xᵀ` moves the smallest eigenvalue above the others, so
        // its smallest eigenvalue is m's second.
        let mut d = *m;
        for (i, row) in d.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += tr * x[i] * x[j];
            }
        }
        cholesky(&d, -gap * tr)?;
    }
    let k = (0..9).fold(0, |k, i| if x[i].abs() > x[k].abs() { i } else { k });
    if x[k] < 0.0 {
        x.iter_mut().for_each(|v| *v = -*v);
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::SMatrix;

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
    fn declines_non_finite_input() {
        let mut m = design(20, 1, 1e-3);
        m[0][0] = f64::NAN;
        assert!(smallest_eigenvector_9(&m, None).is_none());
    }
}
