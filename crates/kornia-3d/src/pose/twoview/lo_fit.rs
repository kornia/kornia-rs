//! Non-minimal two-view least-squares fits for local optimization.
//!
//! Each fit takes the correspondences as slices and the indices to fit, and
//! does not allocate. Points are Hartley normalized (centroid and mean
//! distance of the selected points) before the design matrix `AᵀA` is
//! accumulated, and the fit is the eigenvector of its smallest eigenvalue.

use crate::pose::fundamental::{enforce_rank2, smallest_eigenvector_9x9_sym};
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};

/// Hartley normalization of `pts[idx]`: `(cx, cy, s)` with `p_n = s (p - c)`.
#[inline]
fn normalization(pts: &[Vec2F64], idx: &[usize]) -> Option<(f64, f64, f64)> {
    let (mut sw, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for &i in idx {
        sw += 1.0;
        cx += pts[i].x;
        cy += pts[i].y;
    }
    if sw <= 0.0 {
        return None;
    }
    cx /= sw;
    cy /= sw;
    let mut md = 0.0;
    for &i in idx {
        md += ((pts[i].x - cx).powi(2) + (pts[i].y - cy).powi(2)).sqrt();
    }
    md /= sw;
    if md.is_nan() || md <= MIN_MEAN_DISTANCE || !md.is_finite() {
        return None;
    }
    Some((cx, cy, std::f64::consts::SQRT_2 / md))
}

/// Mean distance to the centroid below which a point set is degenerate.
const MIN_MEAN_DISTANCE: f64 = 1e-12;

#[inline]
fn transform((cx, cy, s): (f64, f64, f64)) -> Mat3F64 {
    Mat3F64::from_cols(
        Vec3F64::new(s, 0.0, 0.0),
        Vec3F64::new(0.0, s, 0.0),
        Vec3F64::new(-s * cx, -s * cy, 1.0),
    )
}

#[inline]
fn accumulate(m: &mut [[f64; 9]; 9], row: &[f64; 9]) {
    for a in 0..9 {
        let ra = row[a];
        for b in a..9 {
            m[a][b] += ra * row[b];
        }
    }
}

#[inline]
fn symmetrize(m: &mut [[f64; 9]; 9]) {
    for a in 0..9 {
        for b in 0..a {
            m[a][b] = m[b][a];
        }
    }
}

#[inline]
fn finite(m: &Mat3F64) -> bool {
    let v: [f64; 9] = (*m).into();
    v.iter().all(|x| x.is_finite())
}

/// Eight-point fundamental matrix of `x1[idx] ↔ x2[idx]` in pixels (rank
/// two), or `None` for fewer than eight or degenerate correspondences.
pub(super) fn fit_fundamental(x1: &[Vec2F64], x2: &[Vec2F64], idx: &[usize]) -> Option<Mat3F64> {
    if idx.len() < 8 {
        return None;
    }
    let n1 = normalization(x1, idx)?;
    let n2 = normalization(x2, idx)?;
    let mut m = [[0.0f64; 9]; 9];
    for &i in idx {
        let (x, y) = ((x1[i].x - n1.0) * n1.2, (x1[i].y - n1.1) * n1.2);
        let (xp, yp) = ((x2[i].x - n2.0) * n2.2, (x2[i].y - n2.1) * n2.2);
        accumulate(&mut m, &[xp * x, xp * y, xp, yp * x, yp * y, yp, x, y, 1.0]);
    }
    symmetrize(&mut m);
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let v = smallest_eigenvector_9x9_sym(&m).ok()?;
    let fn_ = Mat3F64::from_cols(
        Vec3F64::new(v[0], v[3], v[6]),
        Vec3F64::new(v[1], v[4], v[7]),
        Vec3F64::new(v[2], v[5], v[8]),
    );
    if !finite(&fn_) {
        return None;
    }
    let f = transform(n2).transpose() * enforce_rank2(&fn_).ok()? * transform(n1);
    finite(&f).then_some(f)
}

/// DLT homography of `x1[idx] → x2[idx]` in pixels, scaled so
/// `H[2][2] = 1`, or `None` for fewer than four or degenerate
/// correspondences.
pub(super) fn fit_homography(x1: &[Vec2F64], x2: &[Vec2F64], idx: &[usize]) -> Option<Mat3F64> {
    if idx.len() < 4 {
        return None;
    }
    let n1 = normalization(x1, idx)?;
    let n2 = normalization(x2, idx)?;
    let mut m = [[0.0f64; 9]; 9];
    for &i in idx {
        let (u, v) = ((x1[i].x - n1.0) * n1.2, (x1[i].y - n1.1) * n1.2);
        let (up, vp) = ((x2[i].x - n2.0) * n2.2, (x2[i].y - n2.1) * n2.2);
        accumulate(&mut m, &[u, v, 1.0, 0.0, 0.0, 0.0, -up * u, -up * v, -up]);
        accumulate(&mut m, &[0.0, 0.0, 0.0, u, v, 1.0, -vp * u, -vp * v, -vp]);
    }
    symmetrize(&mut m);
    if m.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let h = smallest_eigenvector_9x9_sym(&m).ok()?;
    let hn = Mat3F64::from_cols(
        Vec3F64::new(h[0], h[3], h[6]),
        Vec3F64::new(h[1], h[4], h[7]),
        Vec3F64::new(h[2], h[5], h[8]),
    );
    let (cx2, cy2, s2) = n2;
    // T2⁻¹ = [[1/s, 0, cx], [0, 1/s, cy], [0, 0, 1]].
    let t2_inv = Mat3F64::from_cols(
        Vec3F64::new(1.0 / s2, 0.0, 0.0),
        Vec3F64::new(0.0, 1.0 / s2, 0.0),
        Vec3F64::new(cx2, cy2, 1.0),
    );
    let hp = t2_inv * hn * transform(n1);
    let h22 = hp.z_axis.z;
    if h22.is_nan() || h22.abs() <= MIN_H22 {
        return None;
    }
    let hp = hp * (1.0 / h22);
    (finite(&hp) && hp.determinant().abs() > MIN_H22).then_some(hp)
}

/// Smallest `|H[2][2]|` (before scaling) and `|det H|` (after) of a fitted
/// homography.
const MIN_H22: f64 = 1e-12;

#[cfg(test)]
mod tests {
    use super::*;

    fn project(m: &Mat3F64, p: Vec2F64) -> Vec2F64 {
        let q = *m * Vec3F64::new(p.x, p.y, 1.0);
        Vec2F64::new(q.x / q.z, q.y / q.z)
    }

    #[test]
    fn homography_fit_recovers_an_exact_homography_from_a_subset() {
        let h = Mat3F64::from_cols(
            Vec3F64::new(1.1, 0.05, 1e-4),
            Vec3F64::new(-0.02, 0.95, -2e-4),
            Vec3F64::new(12.0, -7.0, 1.0),
        );
        let x1: Vec<Vec2F64> = (0..30)
            .map(|i| {
                Vec2F64::new(
                    (i % 6) as f64 * 50.0,
                    (i / 6) as f64 * 40.0 + (i % 3) as f64,
                )
            })
            .collect();
        let mut x2: Vec<Vec2F64> = x1.iter().map(|&p| project(&h, p)).collect();
        // Points outside `idx` are ignored.
        x2[0] = Vec2F64::new(1e4, -1e4);
        let idx: Vec<usize> = (1..30).collect();
        let fit = fit_homography(&x1, &x2, &idx).expect("fit");
        let (a, b): ([f64; 9], [f64; 9]) = (fit.into(), h.into());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-8, "{a:?} vs {b:?}");
        }
        assert!(fit_homography(&x1, &x2, &idx[..3]).is_none());
    }

    #[test]
    fn fundamental_fit_satisfies_the_epipolar_constraint() {
        // Two pinhole views of a random point cloud.
        let k = 500.0;
        let mut seed = 3u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        let (mut x1, mut x2) = (Vec::new(), Vec::new());
        for _ in 0..40 {
            let (x, y, z) = (rnd() * 4.0 - 2.0, rnd() * 3.0 - 1.5, rnd() * 4.0 + 4.0);
            x1.push(Vec2F64::new(k * x / z + 320.0, k * y / z + 240.0));
            let (x, z) = (x * 0.995 + z * 0.0998 - 0.8, -x * 0.0998 + z * 0.995);
            x2.push(Vec2F64::new(k * x / z + 320.0, k * (y + 0.1) / z + 240.0));
        }
        let idx: Vec<usize> = (0..40).collect();
        let f = fit_fundamental(&x1, &x2, &idx).expect("fit");
        assert!(
            f.determinant().abs()
                < 1e-9
                    * f.to_cols_array()
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0, f64::max)
                        .powi(3)
        );
        for (&a, &b) in x1.iter().zip(&x2) {
            let e = Vec3F64::new(b.x, b.y, 1.0).dot(f * Vec3F64::new(a.x, a.y, 1.0));
            let fx1 = f * Vec3F64::new(a.x, a.y, 1.0);
            let ftx2 = f.transpose() * Vec3F64::new(b.x, b.y, 1.0);
            let g = fx1.x * fx1.x + fx1.y * fx1.y + ftx2.x * ftx2.x + ftx2.y * ftx2.y;
            assert!(e * e / g < 1e-12, "Sampson {}", e * e / g);
        }
        assert!(fit_fundamental(&x1, &x2, &idx[..7]).is_none());
    }
}
