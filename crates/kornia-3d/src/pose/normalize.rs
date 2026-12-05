//! Hartley normalization of fixed-size point sets, shared by the seven-point
//! fundamental solver and the four-point homography.

use kornia_algebra::Vec2F64;

/// Hartley normalization of `N` points: centred on their centroid and scaled
/// so the mean distance to it is √2, represented by
/// `T = [[s, 0, -s c_x], [0, s, -s c_y], [0, 0, 1]]`.
pub(super) struct Hartley<const N: usize> {
    /// Normalized x coordinates, `s (x_i − c_x)`.
    pub(super) x: [f64; N],
    /// Normalized y coordinates, `s (y_i − c_y)`.
    pub(super) y: [f64; N],
    /// The scale `s`.
    pub(super) scale: f64,
    /// The centroid's x coordinate `c_x`.
    pub(super) cx: f64,
    /// The centroid's y coordinate `c_y`.
    pub(super) cy: f64,
}

impl<const N: usize> Hartley<N> {
    /// `None` for coincident (or non-finite) points.
    #[inline(always)]
    pub(super) fn new(points: &[Vec2F64; N]) -> Option<Self> {
        let xs: [f64; N] = std::array::from_fn(|i| points[i].x);
        let ys: [f64; N] = std::array::from_fn(|i| points[i].y);
        let cx = pairwise_sum(&xs) / N as f64;
        let cy = pairwise_sum(&ys) / N as f64;
        let mut x = [0.0; N];
        let mut y = [0.0; N];
        let mut distance = [0.0; N];
        for i in 0..N {
            x[i] = xs[i] - cx;
            y[i] = ys[i] - cy;
            distance[i] = (x[i] * x[i] + y[i] * y[i]).sqrt();
        }
        let mean_distance = pairwise_sum(&distance) / N as f64;
        if !mean_distance.is_finite() || mean_distance <= f64::EPSILON {
            return None;
        }
        let scale = std::f64::consts::SQRT_2 / mean_distance;
        for i in 0..N {
            x[i] *= scale;
            y[i] *= scale;
        }
        Some(Self {
            x,
            y,
            scale,
            cx,
            cy,
        })
    }
}

/// Sum of `v` in a fixed order: `((v0+v1)+(v2+v3)) + ((v4+v5)+v6)` for seven
/// terms, `(v0+v1)+(v2+v3)` for four, and left to right for any other length.
/// The trees for the seven- and four-point solvers are written out so that
/// they compile to straight-line code.
#[inline(always)]
fn pairwise_sum(v: &[f64]) -> f64 {
    match v {
        [a, b, c, d, e, f, g] => ((a + b) + (c + d)) + ((e + f) + g),
        [a, b, c, d] => (a + b) + (c + d),
        _ => v.iter().sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The normalized points have their centroid at the origin and mean
    /// distance √2, and `s (p − c)` reproduces them from the input.
    #[test]
    fn hartley_centres_and_scales_the_points() {
        fn check<const N: usize>(points: [Vec2F64; N]) {
            let h = Hartley::new(&points).expect("points are spread out");
            let mean = |v: &[f64; N]| v.iter().sum::<f64>() / N as f64;
            assert!(mean(&h.x).abs() < 1e-12 && mean(&h.y).abs() < 1e-12);
            let distance = (0..N).map(|i| h.x[i].hypot(h.y[i])).sum::<f64>() / N as f64;
            assert!((distance - std::f64::consts::SQRT_2).abs() < 1e-12);
            for (i, p) in points.iter().enumerate() {
                assert!((h.scale * (p.x - h.cx) - h.x[i]).abs() < 1e-12);
                assert!((h.scale * (p.y - h.cy) - h.y[i]).abs() < 1e-12);
            }
        }
        check([
            Vec2F64::new(120.0, 40.0),
            Vec2F64::new(610.0, 52.0),
            Vec2F64::new(590.0, 470.0),
            Vec2F64::new(101.0, 433.0),
        ]);
        check([
            Vec2F64::new(-3.0, 1.0),
            Vec2F64::new(2.5, 0.5),
            Vec2F64::new(0.25, -4.0),
            Vec2F64::new(1.0, 1.0),
            Vec2F64::new(-0.5, 2.0),
            Vec2F64::new(4.0, -1.5),
            Vec2F64::new(0.0, 0.0),
        ]);
    }

    #[test]
    fn hartley_rejects_coincident_and_non_finite_points() {
        assert!(Hartley::new(&[Vec2F64::new(2.0, 3.0); 4]).is_none());
        let mut points = [
            Vec2F64::new(0.0, 0.0),
            Vec2F64::new(1.0, 0.0),
            Vec2F64::new(0.0, 1.0),
            Vec2F64::new(1.0, 1.0),
        ];
        points[2].y = f64::NAN;
        assert!(Hartley::new(&points).is_none());
        points[2].y = f64::INFINITY;
        assert!(Hartley::new(&points).is_none());
    }
}
