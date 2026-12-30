//! Progressive probabilistic Hough transform for finite line segments.

use super::{edge_points, Grid, HoughError};
use kornia_image::{Image, ImageError};
use std::f64::consts::PI;

/// Voting grid and tracing parameters for [`hough_segments`].
#[derive(Debug, Clone, Copy)]
pub struct HoughSegmentParams {
    /// Finite positive distance step in pixels.
    pub rho_step: f32,
    /// Finite positive normal angle step in radians over the half turn from zero.
    pub theta_step: f32,
    /// A bin must have strictly more votes than this value.
    pub threshold: u32,
    /// Minimum Euclidean distance between endpoints in pixels, finite and nonnegative.
    pub min_length: f32,
    /// Maximum consecutive missing pixels bridged along the dominant axis.
    pub max_gap: usize,
    /// Seed for the repeatable random order of edge pixels.
    pub seed: u64,
}

/// Endpoints in integer pixel coordinates, with the origin at the top left.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct HoughSegment {
    /// Lexicographically smaller `[x, y]` (upper endpoint for a vertical segment).
    pub start: [usize; 2],
    /// Lexicographically larger `[x, y]`.
    pub end: [usize; 2],
}

impl HoughSegment {
    /// Squared length is at most 2⁴⁹ under the point coordinate bound.
    fn squared_length(&self) -> u64 {
        let [x, y] = self.start;
        (x.abs_diff(self.end[0]) as u64).pow(2) + (y.abs_diff(self.end[1]) as u64).pow(2)
    }
}

/// Detects finite segments by the progressive probabilistic Hough transform.
///
/// Nonzero pixels vote in seeded order. The strongest qualifying bin through
/// each pixel (first angle on ties) determines the direction to follow both
/// ways. Accepted segments consume their edge pixels, including intersections.
/// A crossing can therefore leave a gap in a later segment. Zero minimum
/// length permits coincident endpoints. The input is unchanged.
///
/// # Arguments
///
/// * `src` - Single-channel edge map. Any nonzero pixel is an edge.
/// * `params` - Voting grid, vote threshold, minimum length, gap limit and seed.
/// * `segments` - Output buffer, cleared on entry even if detection fails.
///
/// # Returns
///
/// `Ok(())` with `segments` ordered longest first, then by start and end
/// coordinates. Empty images yield no segments.
///
/// # Errors
///
/// Returns [`HoughError`] for invalid steps or length, an unrepresentable
/// grid, or unreadable input. Coordinates must fit exactly in the shared
/// `f32` point table (at most 2²⁴ on each axis), and the number of pixels
/// must fit in a `u32` vote count.
///
/// # Example
///
/// ```
/// use kornia_image::Image;
/// use kornia_imgproc::hough::{hough_segments, HoughSegmentParams};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let edges = Image::new([4, 1].into(), vec![1, 1, 1, 1])?;
/// let params = HoughSegmentParams {
///     rho_step: 1.0, theta_step: std::f32::consts::FRAC_PI_2,
///     threshold: 2, min_length: 3.0, max_gap: 0, seed: 42,
/// };
/// let mut segments = Vec::new();
/// hough_segments(&edges, &params, &mut segments)?;
/// assert_eq!(segments[0].end, [3, 0]);
/// # Ok(())
/// # }
/// ```
pub fn hough_segments(
    src: &Image<u8, 1>,
    params: &HoughSegmentParams,
    segments: &mut Vec<HoughSegment>,
) -> Result<(), HoughError> {
    segments.clear();
    let HoughSegmentParams {
        rho_step,
        theta_step,
        threshold,
        min_length,
        max_gap,
        mut seed,
    } = *params;
    super::validate_steps(rho_step, theta_step)?;
    if !min_length.is_finite() || min_length < 0.0 {
        return Err(HoughError::InvalidLength(min_length));
    }
    if !src.storage.domain().is_host_accessible() {
        return Err(ImageError::UnsupportedDevice.into());
    }
    let (w, h) = (src.cols(), src.rows());
    if w == 0 || h == 0 {
        return Ok(());
    }
    let len = src.size().checked_len(1)?;
    if w.max(h) - 1 > 1 << 24 || u32::try_from(len).is_err() {
        return Err(ImageError::CastError.into());
    }
    let pixels = src.as_slice();
    if len != pixels.len() {
        return Err(ImageError::InvalidChannelShape(pixels.len(), len).into());
    }
    let grid = Grid::new(w, h, rho_step, theta_step, 0.0, PI)?;
    let min_length_sq = f64::from(min_length).powi(2);
    let diagonal_sq = ((w - 1) as f64).powi(2) + ((h - 1) as f64).powi(2);
    if grid.num_rho == 0 || min_length_sq > diagonal_sq {
        return Ok(());
    }
    let mut points = Vec::new();
    edge_points(pixels, w, &mut points);
    if points.len() <= threshold as usize {
        return Ok(());
    }
    let mut accum = Vec::new();
    grid.reset_accumulator(&mut accum)?;
    let mut trig = Vec::new();
    grid.trig_table(rho_step, theta_step, 0.0, PI, &mut trig, direction)?;

    // 0 = absent or consumed, 1 = unvisited edge, 2 = has votes to retract.
    let mut state: Vec<u8> = pixels.iter().map(|&v| u8::from(v != 0)).collect();
    let mut hits = Vec::new();
    while !points.is_empty() {
        let i = draw(&mut seed, points.len());
        let [x, y] = points.swap_remove(i);
        let p = [x as usize, y as usize];
        let index = p[1] * w + p[0];
        if state[index] == 0 {
            continue;
        }
        state[index] = 2;
        let mut best = threshold;
        let mut normal = None;
        for (n, bin) in bins(&grid, &trig, p) {
            accum[bin] += 1;
            if accum[bin] > best {
                best = accum[bin];
                normal = Some(trig[n]);
            }
        }
        let Some([cos, sin]) = normal else { continue };
        hits.clear();
        hits.push(p);
        // A unit step on the dominant axis visits each traced pixel at most once.
        let major = usize::from(cos.abs() >= sin.abs());
        let slope = if major == 0 { -cos / sin } else { -sin / cos };
        let mut trace = |step: i32| {
            let mut end = p;
            let mut gap = 0;
            let mut d = step;
            loop {
                let mut q = p;
                q[major] = (p[major] as i32 + d) as usize;
                let shift = (f64::from(d) * f64::from(slope)).round_ties_even() as i32;
                q[1 - major] = (p[1 - major] as i32 + shift) as usize;
                if q[0] >= w || q[1] >= h {
                    break;
                }
                if state[q[1] * w + q[0]] != 0 {
                    hits.push(q);
                    end = q;
                    gap = 0;
                } else if gap == max_gap {
                    break;
                } else {
                    gap += 1;
                }
                d += step;
            }
            end
        };
        let (a, b) = (trace(-1), trace(1));
        let segment = HoughSegment {
            start: a.min(b),
            end: a.max(b),
        };
        if (segment.squared_length() as f64) < min_length_sq {
            continue;
        }
        segments.push(segment);
        for &q in &hits {
            let pixel = &mut state[q[1] * w + q[0]];
            if *pixel == 2 {
                for (_, bin) in bins(&grid, &trig, q) {
                    accum[bin] -= 1;
                }
            }
            *pixel = 0;
        }
    }
    segments.sort_unstable_by_key(|s| (std::cmp::Reverse(s.squared_length()), *s));
    Ok(())
}

/// Use the identical rounded distance bin for inserting and retracting a vote.
fn bins<'a>(
    grid: &'a Grid,
    trig: &'a [[f32; 2]],
    [x, y]: [usize; 2],
) -> impl Iterator<Item = (usize, usize)> + 'a {
    trig.iter().enumerate().filter_map(move |(n, &[c, s])| {
        let rho = (x as f32 * c + y as f32 * s).round_ties_even() as i64;
        let r = usize::try_from(rho + grid.half_rho()).ok()?;
        (r < grid.num_rho).then(|| (n, (n + 1) * grid.cols() + r + 1))
    })
}

/// SplitMix64 and multiply-high range reduction keep draws independent of word size.
fn draw(seed: &mut u64, count: usize) -> usize {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((u128::from(z) * count as u128) >> 64) as usize
}

/// Evaluate the half-turn table with fixed arithmetic rather than platform
/// trigonometric functions. On [0, pi] the first omitted cosine term is
/// at most pi^34 / 34! < 3e-22, before rounding the table to f32.
fn direction(angle: f64) -> [f64; 2] {
    let x = -angle * angle;
    let (mut c, mut s) = (1.0, 1.0);
    for k in (1..=16).rev() {
        let n = f64::from(2 * k);
        c = 1.0 + x * c / (n * (n - 1.0));
        s = 1.0 + x * s / (n * (n + 1.0));
    }
    [c, angle * s]
}
