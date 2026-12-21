//! Hartley normalization: of fixed-size point sets, shared by the seven-point
//! fundamental solver and the four-point homography, and of index subsets,
//! shared by the non-minimal eight-point and DLT fits.

use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};

/// Hartley normalization `(cx, cy, s)` of `pts[i]` for `i` in `idx`, the
/// variable-size counterpart of [`Hartley`] for the non-minimal fits:
/// `p_n = s · (p − c)` has its centroid at the origin and mean distance √2
/// from it. Coincident points (mean distance 0) keep `s = 1`, so the fit
/// downstream reports the degeneracy.
pub(super) fn hartley_of<I: Iterator<Item = usize> + Clone>(
    pts: &[Vec2F64],
    idx: I,
) -> (f64, f64, f64) {
    let mut count = 0usize;
    let (mut cx, mut cy) = (0.0, 0.0);
    for i in idx.clone() {
        cx += pts[i].x;
        cy += pts[i].y;
        count += 1;
    }
    let n = count as f64;
    cx /= n;
    cy /= n;
    let mut mean_dist = 0.0;
    for i in idx {
        let (dx, dy) = (pts[i].x - cx, pts[i].y - cy);
        mean_dist += (dx * dx + dy * dy).sqrt();
    }
    mean_dist /= n;
    let s = if mean_dist > 0.0 {
        std::f64::consts::SQRT_2 / mean_dist
    } else {
        1.0
    };
    (cx, cy, s)
}

/// `T = [[s, 0, -s c_x], [0, s, -s c_y], [0, 0, 1]]`, so `p_n = T p`, for
/// the normalization `(cx, cy, s)` of [`hartley_of`].
pub(super) fn hartley_transform((cx, cy, s): (f64, f64, f64)) -> Mat3F64 {
    Mat3F64::from_cols(
        Vec3F64::new(s, 0.0, 0.0),
        Vec3F64::new(0.0, s, 0.0),
        Vec3F64::new(-s * cx, -s * cy, 1.0),
    )
}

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
        Self::new_with_minimum_distance(points, f64::EPSILON)
    }

    /// Hartley normalization with a positive, representable scale and no
    /// absolute spread cutoff. Returns `None` for coincident or non-finite
    /// points, or if the normalization scale cannot be represented.
    #[inline(always)]
    pub(super) fn new_noncoincident(points: &[Vec2F64; N]) -> Option<Self> {
        Self::new_with_minimum_distance(points, 0.0).or_else(|| Self::new_rescaled(points))
    }

    /// Retry after scaling coordinates when centroid sums or squared distances
    /// overflow or underflow. Fold the coordinate scaling into the transform.
    #[cold]
    fn new_rescaled(points: &[Vec2F64; N]) -> Option<Self> {
        let magnitude = points
            .iter()
            .fold(0.0_f64, |m, p| m.max(p.x.abs()).max(p.y.abs()));
        if magnitude == 0.0 || !magnitude.is_finite() {
            return None;
        }
        // A power-of-two rescaling preserves coordinate differences when a
        // large common offset would make division by the magnitude lossy.
        // Use the smallest normal power of two for subnormal coordinates.
        const EXPONENT_MASK: u64 = 0x7ff0_0000_0000_0000;
        let divisor = f64::from_bits(magnitude.to_bits() & EXPONENT_MASK).max(f64::MIN_POSITIVE);
        let scaled_points = points.map(|p| Vec2F64::new(p.x / divisor, p.y / divisor));
        let mut normalization = Self::new_with_minimum_distance(&scaled_points, 0.0)?;
        normalization.scale /= divisor;
        normalization.cx *= divisor;
        normalization.cy *= divisor;
        (normalization.scale > 0.0 && normalization.scale.is_finite()).then_some(normalization)
    }

    #[inline(always)]
    fn new_with_minimum_distance(points: &[Vec2F64; N], minimum_distance: f64) -> Option<Self> {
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
        if !mean_distance.is_finite() || mean_distance <= minimum_distance {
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

/// True if any three points have twice their signed area below `area_tolerance`.
///
/// Callers choose a tolerance in their own normalized coordinate system: the
/// RANSAC sampler uses a sample-relative tolerance, while the four-point
/// homography solver only absorbs floating-point roundoff after normalization.
#[inline(always)]
pub(super) fn has_near_collinear_triplet(points: &[[f64; 2]; 4], area_tolerance: f64) -> bool {
    signed_triangle_areas(points).any(|area| area.abs() < area_tolerance)
}

/// Iterate over twice the signed area of each of the four triangles.
#[inline]
pub(super) fn signed_triangle_areas(points: &[[f64; 2]; 4]) -> impl Iterator<Item = f64> + '_ {
    const TRIPLES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    TRIPLES.into_iter().map(|(i, j, k)| {
        (points[j][0] - points[i][0]) * (points[k][1] - points[i][1])
            - (points[j][1] - points[i][1]) * (points[k][0] - points[i][0])
    })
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

    #[test]
    fn hartley_rescaling_preserves_the_transform_at_large_offsets() {
        let offset = 2.0_f64.powi(600);
        let unit = 2.0_f64.powi(549);
        let points = [[-19.0, 4.0], [-26.0, -32.0], [-3.0, 13.0], [25.0, 18.0]]
            .map(|[x, y]| Vec2F64::new(offset + unit * x, offset + unit * y));
        assert!(Hartley::new(&points).is_none());
        let h = Hartley::new_noncoincident(&points).expect("rescaling keeps the spread");
        for (i, p) in points.iter().enumerate() {
            assert!((h.scale * (p.x - h.cx) - h.x[i]).abs() < 1e-12);
            assert!((h.scale * (p.y - h.cy) - h.y[i]).abs() < 1e-12);
        }
    }
}
