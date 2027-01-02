//! Shared valid-span computation for the warp fast paths.
//!
//! `warp_affine`, `warp_affine_u8`, and `warp_perspective_u8` all derive, per
//! destination row, the half-open column range `[lo, hi)` whose inverse-mapped
//! source coordinates land inside the image, so everything outside can be
//! zero-filled with a memset and the inner loop can run unchecked.
//!
//! Each source-bounds condition reduces to a linear constraint `a*x + b >= 0`
//! or `a*x + b < 0` on the destination column `x`. The subtlety this module
//! exists to centralize: **which end of the solution interval is inclusive
//! flips with the sign of `a`**, and integer boundaries must be rounded
//! accordingly:
//!
//! ```text
//! a*x + b >= 0,  a > 0:  x >= -b/a  (inclusive)  → lo = ceil(-b/a)
//! a*x + b >= 0,  a < 0:  x <= -b/a  (inclusive)  → hi = floor(-b/a) + 1
//! a*x + b <  0,  a > 0:  x <  -b/a  (strict)     → hi = ceil(-b/a)
//! a*x + b <  0,  a < 0:  x >  -b/a  (strict)     → lo = floor(-b/a) + 1
//! ```
//!
//! Applying `ceil` uniformly (as three hand-maintained copies of this logic
//! once did) drops a valid column — or admits an invalid one — whenever the
//! boundary lands exactly on an integer, which is the common case for
//! axis-aligned transforms (flips, 90° rotations, integer translations).

/// Intersect the half-open integer range `[lo, hi)` with the solutions of one
/// linear constraint on `x`:
///
/// * `ge = true`:  `a*x + b >= 0`
/// * `ge = false`: `a*x + b <  0`
///
/// `eps` is the degenerate-slope threshold: when `|a| < eps` (or `a == 0`) the
/// constraint does not depend on `x`, so it is either vacuous or infeasible —
/// infeasible collapses the range to empty (`hi = lo`). Callers pick `eps` to
/// match their coordinate scale (see call sites).
pub(crate) fn constrain_span(a: f32, b: f32, ge: bool, eps: f32, lo: &mut i64, hi: &mut i64) {
    if a.abs() < eps || a == 0.0 {
        let feasible = if ge { b >= 0.0 } else { b < 0.0 };
        if !feasible {
            *hi = *lo;
        }
        return;
    }
    // Limited, or the `+ 1` below can wrap. The two device copies do the same.
    let k = (-b / a).clamp(-1e18, 1e18);
    // Inclusive bound ⇔ (ge XOR a<0): see the table in the module doc.
    match (ge, a > 0.0) {
        // x >= k (inclusive lower)
        (true, true) => *lo = (*lo).max(k.ceil() as i64),
        // x <= k (inclusive upper)
        (true, false) => *hi = (*hi).min(k.floor() as i64 + 1),
        // x < k (strict upper)
        (false, true) => *hi = (*hi).min(k.ceil() as i64),
        // x > k (strict lower)
        (false, false) => *lo = (*lo).max(k.floor() as i64 + 1),
    }
}

/// Valid destination-column span for one row of an (inverse-mapped) affine
/// warp: the `x` for which `0 <= d*x + s0 < upper` holds on both axes,
/// treating steps below `eps` as zero. Returns an empty span as `(0, 0)`.
pub(crate) fn affine_valid_span(
    axes: [(f32, f32, f32); 2], // (d, s0, upper) per axis
    dst_w: usize,
    eps: f32,
) -> (usize, usize) {
    let (mut lo, mut hi) = (0, dst_w);
    for (d, s0, upper) in axes {
        if !(d.is_finite() && s0.is_finite() && upper > 0.0) {
            return (0, 0);
        }
        if d.abs() < eps || d == 0.0 {
            if !(0.0..upper).contains(&s0) {
                return (0, 0);
            }
            continue;
        }

        // Each rounded coordinate is monotone. Correct each crossing before
        // intersecting: the two quotients can round to the same column.
        let increasing = d > 0.0;
        let boundary = |bound: f32| {
            let before = |x: usize| (d * x as f32 + s0 < bound) == increasing;
            let q = (bound - s0) / d;
            let x = if increasing {
                (q.ceil() as usize).min(dst_w)
            } else {
                // First column strictly past q. The cast saturates at both ends.
                let floor = (q as usize).min(dst_w);
                floor + usize::from(q >= 0.0 && floor < dst_w)
            };
            // Check x and its neighbors first. Rounding can keep a tiny step
            // on the same edge for many columns, so bisect any remaining range.
            let (mut lo, mut hi) = if x > 0 && !before(x - 1) {
                if x == 1 || before(x - 2) {
                    return x - 1;
                }
                (0, x - 2)
            } else if x < dst_w && before(x) {
                if x + 1 == dst_w || !before(x + 1) {
                    return x + 1;
                }
                (x + 2, dst_w)
            } else {
                return x;
            };
            loop {
                if lo == hi {
                    return lo;
                }
                let mid = lo + ((hi - lo) >> 1);
                if before(mid) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
        };
        let (start, end) = if increasing {
            (0.0, upper)
        } else {
            (upper, 0.0)
        };
        lo = lo.max(boundary(start));
        hi = hi.min(boundary(end));
        if lo >= hi {
            return (0, 0);
        }
    }
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(a: f32, b: f32, ge: bool, dst_w: i64) -> (i64, i64) {
        let (mut lo, mut hi) = (0i64, dst_w);
        constrain_span(a, b, ge, 1e-6, &mut lo, &mut hi);
        (lo, hi)
    }

    /// Inclusive bounds at exact integers must keep the boundary column.
    #[test]
    fn inclusive_integer_boundary_is_kept() {
        // x >= 3 (a>0, ge): lo = 3, x = 3 valid.
        assert_eq!(span(1.0, -3.0, true, 10), (3, 10));
        // x <= 3 (a<0, ge): valid x ∈ [0, 3], half-open hi = 4.
        assert_eq!(span(-1.0, 3.0, true, 10), (0, 4));
    }

    /// Strict bounds at exact integers must exclude the boundary column.
    #[test]
    fn strict_integer_boundary_is_excluded() {
        // x < 3 (a>0, lt): hi = 3.
        assert_eq!(span(1.0, -3.0, false, 10), (0, 3));
        // x > 3 (a<0, lt): lo = 4.
        assert_eq!(span(-1.0, 3.0, false, 10), (4, 10));
    }

    /// Non-integer boundaries: ceil and floor+1 agree, both ends behave.
    #[test]
    fn fractional_boundaries() {
        // x >= 2.5 → lo = 3;  x <= 2.5 → hi = 3;  x < 2.5 → hi = 3;  x > 2.5 → lo = 3.
        assert_eq!(span(1.0, -2.5, true, 10), (3, 10));
        assert_eq!(span(-1.0, 2.5, true, 10), (0, 3));
        assert_eq!(span(1.0, -2.5, false, 10), (0, 3));
        assert_eq!(span(-1.0, 2.5, false, 10), (3, 10));
    }

    /// Degenerate slope: constraint is x-independent — vacuous or infeasible.
    #[test]
    fn degenerate_slope() {
        assert_eq!(span(0.0, 1.0, true, 10), (0, 10)); // 1 >= 0 always
        assert_eq!(span(0.0, -1.0, true, 10), (0, 0)); // -1 >= 0 never
        assert_eq!(span(0.0, -1.0, false, 10), (0, 10)); // -1 < 0 always
        assert_eq!(span(0.0, 1.0, false, 10), (0, 0)); // 1 < 0 never
    }

    /// The horizontal-flip case that motivated this module: dst x = 3 maps to
    /// src x = 0.0 exactly (d = -1, s0 = 3, upper = 4) — column 3 is valid.
    /// The y axis of a horizontal flip does not depend on the column
    /// (d = 0, source row fixed at 0.5, in bounds), so it constrains nothing.
    #[test]
    fn flip_keeps_edge_column() {
        let (lo, hi) = affine_valid_span([(-1.0, 3.0, 4.0), (0.0, 0.5, 2.0)], 4, 1e-6);
        assert_eq!((lo, hi), (0, 4), "flip must keep the src-x==0 column");
    }

    #[test]
    fn affine_extreme_boundaries() {
        let span = |d, s0, upper, width| {
            affine_valid_span([(d, s0, upper), (0.0, 0.0, 1.0)], width, 1e-12)
        };
        for d in [1.0, -1.0] {
            assert_eq!(span(d, 1e30, 1.0, 3), (0, 0));
            assert_eq!(span(d, -1e30, 1.0, 3), (0, 0));
            for scale in [2.0_f32.powi(24), 2.0_f32.powi(53), 1e30] {
                assert_eq!(span(d * scale, -d * scale, 1.0, 3), (1, 2));
            }
        }
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(span(1.0, v, 1.0, 3), (0, 0));
            assert_eq!(span(v, 0.0, 1.0, 3), (0, 0));
        }
        assert_eq!(span(-1.0, -0.0, 1.0, 3), (0, 1));
        // The quotient underflows to -0.0, but column zero is already outside.
        assert_eq!(span(-1e30, -1e-30, 1.0, 3), (0, 0));
        assert_eq!(span(1.0, 0.0, 1.0, 0), (0, 0));
        for upper in [0.0, -1.0, f32::NAN] {
            assert_eq!(span(1.0, 0.0, upper, 3), (0, 0));
        }
        assert_eq!(span(-4.371139e-8, 1024.0, 1024.0, 1024), (699, 1024));
        // Every column still rounds to the excluded upper edge.
        assert_eq!(span(-4.4e-8, 4096.0, 4096.0, 1920), (0, 0));
        for width in [1920, 3840] {
            assert_eq!(span(-1e-12, 4096.0, 4096.0, width), (0, 0));
            let axes = [(-1e-12, 4096.0, 4096.0), (0.0, -1.0, 1.0)];
            assert_eq!(affine_valid_span(axes, width, 1e-12), (0, 0));
        }
    }

    #[test]
    fn affine_span_matches_each_column() {
        use rand::{rngs::SmallRng, RngExt, SeedableRng};

        let mut rng = SmallRng::seed_from_u64(2104);
        for _ in 0..24_000 {
            let width = rng.random_range(1..=1920);
            let mut axis = || {
                let upper = rng.random_range(1..=4096) as f32;
                let d = match rng.random_range(0..8) {
                    0 => 0.0,
                    1 => 4.371139e-8,
                    2 => 10.0_f32.powi(rng.random_range(-13..=-6)),
                    3 => 2.0_f32.powi(rng.random_range(24..=100)),
                    _ => rng.random_range(0.1..10.0),
                } * if rng.random() { 1.0 } else { -1.0 };
                // Put a crossing on an integer or within an ulp of it.
                let edge = if rng.random() { upper } else { 0.0 };
                let offset = edge - d * rng.random_range(0..=width) as f32;
                let s0 = match rng.random_range(0..5) {
                    0 => offset.next_up(),
                    1 => offset.next_down(),
                    2 => rng.random_range(-4096.0..4096.0),
                    _ => offset,
                };
                (d, s0, upper)
            };
            let axes = [axis(), axis()];
            for eps in [1e-6, 1e-12] {
                let (lo, hi) = affine_valid_span(axes, width, eps);
                assert!(hi <= width && (lo < hi || (lo, hi) == (0, 0)));
                for x in 0..width {
                    let valid = axes.iter().all(|&(d, s0, upper)| {
                        let s = if d.abs() < eps { s0 } else { d * x as f32 + s0 };
                        s >= 0.0 && s < upper
                    });
                    assert_eq!((lo..hi).contains(&x), valid, "{axes:?} {eps} {width} {x}");
                }
            }
        }
    }
}
