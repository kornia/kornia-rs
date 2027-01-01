//! Douglas–Peucker simplification of pixel contours from [`crate::contours`].

use crate::contours::Contour;

/// An invalid pixel tolerance passed to [`approx_poly_dp`].
#[derive(Debug, thiserror::Error)]
#[error("epsilon must be finite and non-negative, got {0}")]
pub struct InvalidEpsilon(f64);

/// Simplify a polyline or closed contour using the Douglas–Peucker algorithm.
///
/// # Arguments
///
/// * `points` – Pixel coordinates `[x, y]` in traversal order.
/// * `epsilon` – Maximum distance in pixels from an omitted point to the
///   segment replacing its part of the curve. Zero removes only points lying
///   exactly on that segment.
/// * `closed` – If true, include the edge from the last point to the first.
///
/// # Returns
///
/// A subsequence of the input points in traversal order.
///
/// Open curves keep both endpoints. Closed curves start at the first point
/// and split at the first farthest point from it, unless the entire curve
/// lies within `epsilon` of the start. Changing the starting point cyclically
/// can change the resulting polygon. Closure is implicit in the output.
///
/// Empty input stays empty. A curve that collapses to a point, including
/// an all-equal input, returns just that point. The algorithm uses an explicit
/// stack and takes quadratic time in the worst case.
///
/// # Errors
///
/// Returns [`InvalidEpsilon`] if `epsilon` is negative or non-finite.
///
/// # Example
///
/// ```
/// use kornia_imgproc::approx_poly_dp::approx_poly_dp;
///
/// let points = [[0, 0], [1, 1], [2, 1], [4, 2], [4, 5]];
/// assert_eq!(approx_poly_dp(&points, 0.5, false)?, [[0, 0], [4, 2], [4, 5]]);
/// # Ok::<(), kornia_imgproc::approx_poly_dp::InvalidEpsilon>(())
/// ```
pub fn approx_poly_dp(
    points: &[[i32; 2]],
    epsilon: f64,
    closed: bool,
) -> Result<Contour, InvalidEpsilon> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(InvalidEpsilon(epsilon));
    }
    if points.len() < 2 {
        return Ok(points.to_vec());
    }

    let endpoint_limit = squared_limit(epsilon, 1);

    // A virtual copy of the start closes the curve. The initial zero-length
    // segment makes the first split select the farthest point from the start.
    let last = if closed {
        points.len()
    } else {
        points.len() - 1
    };
    let mut stack = vec![(0, last)];
    let mut result = Vec::new();
    while let Some((start, end)) = stack.pop() {
        let [ax, ay] = points[start].map(i128::from);
        let [bx, by] = points[end % points.len()].map(i128::from);
        let (dx, dy) = (bx - ax, by - ay);
        let length_sq = dx * dx + dy * dy;
        let mut max_endpoint_sq = endpoint_limit;
        let mut max_cross = 0;
        let mut interior = None;
        let mut split = None;
        for (offset, point) in points[start + 1..end].iter().enumerate() {
            // Products of i32 differences can overflow i64. Keep them exact
            // through the subtraction so even a cross product of ±1 survives.
            let [x, y] = point.map(i128::from);
            let (px, py) = (x - ax, y - ay);
            let projection = px * dx + py * dy;
            let index = start + 1 + offset;
            if projection > 0 && projection < length_sq {
                let cross = (px * dy - py * dx).unsigned_abs();
                if cross > max_cross {
                    max_cross = cross;
                    interior = Some(index);
                }
                continue;
            }
            let dist_sq = if projection <= 0 {
                px * px + py * py
            } else {
                (x - bx).pow(2) + (y - by).pow(2)
            } as u128;
            if dist_sq > max_endpoint_sq {
                max_endpoint_sq = dist_sq;
                split = Some(index);
            }
        }

        // All interior projections share one denominator. The cross product
        // is twice a triangle's area in the i32 square, at most u32::MAX².
        if let Some(index) = interior {
            let cross_sq = max_cross * max_cross;
            let farther = if let Some(endpoint) = split {
                let scaled = max_endpoint_sq.saturating_mul(length_sq as u128);
                cross_sq > scaled || (cross_sq == scaled && index < endpoint)
            } else {
                cross_sq > squared_limit(epsilon, length_sq as u128)
            };
            if farther {
                split = Some(index);
            }
        }

        if let Some(mid) = split {
            // Visit the left half first so accepted segments emit in order.
            stack.push((mid, end));
            stack.push((start, mid));
        } else {
            result.push(points[start]);
        }
    }
    if !closed && (result.len() > 1 || points[0] != points[last]) {
        result.push(points[last]);
    }
    Ok(result)
}

/// Compute `floor(epsilon² * scale)` for a validated tolerance, saturating
/// above the largest possible distance numerator. The scale is one for
/// endpoint distances and the squared segment length for interior projections.
/// Rounding to f64 can erase a one-unit difference in squared distances.
fn squared_limit(epsilon: f64, scale: u128) -> u128 {
    // All i32 segment lengths are below 2^33. A nonzero cross product is
    // at least one, so no positive distance is smaller than 2^-33.
    const BOUND: f64 = (1_u64 << 33) as f64;
    if epsilon < 1.0 / BOUND {
        return 0;
    }
    if epsilon >= BOUND {
        return u128::MAX;
    }

    // A normal binary64 is its 53-bit significand times 2^(exponent-1023-52).
    // Multiplication by the squared segment length can require up to 171 bits.
    let bits = epsilon.to_bits();
    let significand = u128::from((bits & ((1 << 52) - 1)) | (1 << 52));
    let shift = 2 * (1023 + 52 - (bits >> 52));
    let (lo, hi) = (significand * significand).carrying_mul(scale, 0);
    if shift >= 128 {
        hi >> (shift - 128)
    } else if hi >> shift != 0 {
        u128::MAX
    } else {
        (hi << (128 - shift)) | (lo >> shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Vec2F64;
    use rand::{rngs::StdRng, seq::SliceRandom, RngExt, SeedableRng};

    #[test]
    fn rejects_invalid_epsilon_even_for_empty_input() {
        for epsilon in [-0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(approx_poly_dp(&[], epsilon, false).is_err());
        }
    }

    #[test]
    fn short_and_constant_curves() -> Result<(), InvalidEpsilon> {
        let points = [[0, 0], [3, 4]];
        for closed in [false, true] {
            for n in 0..=2 {
                assert_eq!(approx_poly_dp(&points[..n], 0.0, closed)?, points[..n]);
            }
            assert_eq!(approx_poly_dp(&[[2, 5]; 8], 0.0, closed)?, [[2, 5]]);
        }
        assert_eq!(approx_poly_dp(&points, 5.0, true)?, [points[0]]);
        assert_eq!(approx_poly_dp(&points, 5.0, false)?, points);
        Ok(())
    }

    #[test]
    fn collinear_backtracking_uses_finite_segments() -> Result<(), InvalidEpsilon> {
        let points = [[0, 0], [1, 0], [5, 0], [3, 0]];
        assert_eq!(
            approx_poly_dp(&points, 0.0, false)?,
            [[0, 0], [5, 0], [3, 0]]
        );
        assert_eq!(approx_poly_dp(&points, 2.0, false)?, [[0, 0], [3, 0]]);
        let reversed = [[3, 0], [5, 0], [0, 0]];
        assert_eq!(approx_poly_dp(&reversed, 1.99, false)?, reversed);
        Ok(())
    }

    #[test]
    fn near_collinear_across_full_pixel_range() -> Result<(), InvalidEpsilon> {
        let (lo, hi) = (i32::MIN, i32::MAX);
        // The two products in the cross product exceed i64::MAX but differ by one.
        let points = [[lo, lo], [hi - 1, hi - 2], [hi, hi - 1]];
        assert_eq!(approx_poly_dp(&points, 0.0, false)?, points);
        assert_eq!(
            approx_poly_dp(&points, 1e-9, false)?,
            [points[0], points[2]]
        );
        // The largest cross product fits when squared, but the scaled
        // tolerance can exceed u128::MAX.
        let triangle = [[lo, lo], [hi, lo], [hi, hi]];
        assert_eq!(approx_poly_dp(&triangle, -0.0, false)?, triangle);
        assert_eq!(
            approx_poly_dp(&triangle, f64::from(u32::MAX), false)?,
            [triangle[0], triangle[2]]
        );
        assert_eq!(approx_poly_dp(&triangle, f64::MAX, true)?, [triangle[0]]);
        Ok(())
    }

    #[test]
    fn preserves_unit_gaps_in_large_squared_distances() -> Result<(), InvalidEpsilon> {
        let a = 1 << 30;
        let points = [[0, 0], [a, 0], [a, 1]];
        for epsilon in [1.0, f64::from(a)] {
            assert_eq!(
                approx_poly_dp(&points, epsilon, true)?,
                [points[0], points[2]]
            );
        }
        let open = [[-1, 0], [a, 1], [0, 0]];
        assert_eq!(approx_poly_dp(&open, f64::from(a), false)?, open);
        let interior = [[0, 0], [1, -a], [a + 1, 1]];
        assert_eq!(approx_poly_dp(&interior, f64::from(a), false)?, interior);
        assert_eq!(
            approx_poly_dp(&interior, f64::from(a) + 0.5, false)?,
            [interior[0], interior[2]]
        );
        Ok(())
    }

    #[test]
    fn closed_curve_uses_first_farthest_and_implicit_closure() -> Result<(), InvalidEpsilon> {
        let tied = [[0, 0], [4, 3], [3, 4]];
        assert_eq!(approx_poly_dp(&tied, 2.0, true)?, tied[..2]);
        let square = [[0, 0], [4, 0], [4, 4], [0, 4], [0, 2], [0, 0]];
        assert_eq!(approx_poly_dp(&square, 0.0, true)?, square[..4]);
        assert_eq!(
            approx_poly_dp(&square, 0.0, false)?,
            [square[0], square[1], square[2], square[3], square[0]]
        );
        Ok(())
    }

    /// Measure distance to the closest point independently of the cross product.
    fn segment_distance(p: [i32; 2], a: [i32; 2], b: [i32; 2]) -> f64 {
        let [p, a, b] = [p, a, b].map(|v| Vec2F64::from_array(v.map(f64::from)));
        let d = b - a;
        if a == b {
            return (p - a).length();
        }
        let t = ((p - a).dot(d) / d.dot(d)).clamp(0.0, 1.0);
        (p - (a + d * t)).length()
    }

    #[test]
    fn ordered_subsequence_bounds_each_omitted_arc() -> Result<(), InvalidEpsilon> {
        let mut rng = StdRng::seed_from_u64(2106);
        for _ in 0..256 {
            // Unique x coordinates make every retained point unambiguous.
            let mut points: Contour = (0..rng.random_range(3..80))
                .map(|x| [x, rng.random_range(-40..=40)])
                .collect();
            points.shuffle(&mut rng);
            for closed in [false, true] {
                for epsilon in [0.0, 0.5, 8.0, 35.0, 128.0] {
                    let mut kept = approx_poly_dp(&points, epsilon, closed)?;
                    assert_eq!(kept.first(), points.first());
                    if closed {
                        kept.push(points[0]);
                        points.push(points[0]);
                    }
                    let mut start = 0;
                    for edge in kept.windows(2) {
                        let rest = &points[start + 1..];
                        let skipped = rest
                            .iter()
                            .position(|&p| p == edge[1])
                            .expect("subsequence");
                        for &p in &rest[..skipped] {
                            let distance = segment_distance(p, edge[0], edge[1]);
                            assert!(
                                distance <= epsilon + 1e-12,
                                "{p:?} to {edge:?}: {distance} > {epsilon}"
                            );
                        }
                        start += skipped + 1;
                    }
                    assert_eq!(start, points.len() - 1);
                    if closed {
                        points.pop();
                    }
                }
            }
        }
        Ok(())
    }
}
