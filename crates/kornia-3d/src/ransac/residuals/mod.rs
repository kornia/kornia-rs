//! Residual kernels shared by the two-view RANSAC presets in this crate.
//!
//! One module per residual type ([`sampson`] for F/E, [`transfer`] for H).
//! Each owns the only scalar formula for its residual, one arithmetic core per
//! ISA (NEON on aarch64, AVX2+FMA on x86_64, scalar elsewhere), SoA coordinate
//! loads ([`Soa`]), and the epilogues the presets need. Scalar and SIMD
//! results may differ by FMA rounding, nothing else, and never in a degenerate
//! guard's decision: the scalar Sampson code performs the active SIMD core's
//! exact operations, so Sampson residuals are bit-identical in every path (see
//! [`sampson`]), and the scalar H code rounds `w` as the H kernel does (see
//! [`transfer`]).

pub(crate) mod sampson;
pub(crate) mod transfer;

use kornia_algebra::{Mat3F64, Vec2F64};

/// Row-major entries of a 3×3 model matrix.
pub(crate) type Coeffs = [f64; 9];

/// Correspondences per chunk of the bounded scorers, a multiple of every
/// SIMD lane width.
const SCORE_CHUNK: usize = 64;

/// End of the bounded scorers' next chunk from `start`, with `count` inliers
/// so far: even an all-outlier prefix cannot lose before `n - best_count`, so
/// the first chunk runs that far. Needs `count + n >= best_count`.
#[inline]
fn chunk_end(count: usize, n: usize, best_count: usize, start: usize) -> usize {
    (count + n - best_count)
        .next_multiple_of(SCORE_CHUNK)
        .max(start + SCORE_CHUNK)
        .min(n)
}

/// Score in input order, stopping once even perfect remaining matches cannot
/// win. On equal support, only a strictly smaller residual sum wins. Chunk
/// boundaries must preserve the SIMD lane grouping of an exhaustive pass.
#[inline]
fn score_bounded(
    n: usize,
    best_count: usize,
    best_sum: f64,
    mut score_range: impl FnMut(usize, usize, &mut usize, &mut f64),
) -> Option<(usize, f64)> {
    let (mut count, mut sum, mut start) = (0, 0.0, 0);
    loop {
        let possible = count + (n - start);
        if possible < best_count || (possible == best_count && sum >= best_sum) {
            return None;
        }
        if start == n {
            return Some((count, sum));
        }
        let end = chunk_end(count, n, best_count, start);
        score_range(start, end, &mut count, &mut sum);
        start = end;
    }
}

/// [`score_bounded`] in two passes, for scorers whose residual sum is a
/// serial chain of dependent adds. `count_range` counts inliers without
/// summing residuals or writing the mask, in the same chunks, stopping once
/// even perfect remaining matches cannot reach `best_count`. Only a candidate
/// that reaches it pays for `score_full` (count, mask and residual sum in
/// index order over all `n` correspondences); most candidates lose on count
/// and never need their sum or mask.
///
/// Returns what [`score_bounded`] returns: inlier residuals are non-negative,
/// so a partial sum never exceeds the full one, and a tie that
/// [`score_bounded`] prunes part-way also fails the final comparison. After
/// `None`, the mask is untouched if the candidate fell short of `best_count`
/// and holds its inliers if it tied and lost on the sum.
#[inline]
fn score_two_pass(
    n: usize,
    best_count: usize,
    best_sum: f64,
    mut count_range: impl FnMut(usize, usize, &mut usize),
    score_full: impl FnOnce() -> (usize, f64),
) -> Option<(usize, f64)> {
    let (mut count, mut start) = (0, 0);
    while start < n {
        if count + (n - start) < best_count {
            return None;
        }
        let end = chunk_end(count, n, best_count, start);
        count_range(start, end, &mut count);
        start = end;
    }
    if count < best_count {
        return None;
    }
    let (count, sum) = score_full();
    (count > best_count || sum < best_sum).then_some((count, sum))
}

/// Row-major coefficients of `m`, the layout every kernel takes.
#[inline]
pub(crate) fn coeffs(m: &Mat3F64) -> Coeffs {
    [
        m.x_axis.x, m.y_axis.x, m.z_axis.x, m.x_axis.y, m.y_axis.y, m.z_axis.y, m.x_axis.z,
        m.y_axis.z, m.z_axis.z,
    ]
}

/// Magnitude below which a Sampson denominator or a homogeneous `w` counts
/// as degenerate. NaN also counts as degenerate (every guard is `!(x > eps)`).
pub(crate) const DEGENERATE_EPS: f64 = 1e-12;

/// Whether the x86_64 kernels may run: they are compiled with
/// `target_feature(enable = "avx2,fma")`, so both features are required.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // tested on every target
#[inline]
pub(crate) fn use_avx2_fma(has_avx2: bool, has_fma: bool) -> bool {
    has_avx2 && has_fma
}

/// Whether this CPU runs the x86_64 AVX2+FMA kernels (these, the PnP
/// reprojection scorer's and the five-point solver's).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn x86_simd() -> bool {
    let f = kornia_imgproc::simd::cpu_features();
    use_avx2_fma(f.has_avx2, f.has_fma)
}

/// Whether this CPU runs the SIMD kernels: this module's and the PnP
/// reprojection scorer's. Always on aarch64 (NEON), on x86_64 when the CPU has
/// AVX2 and FMA, never elsewhere.
#[inline]
pub(crate) fn has_simd_kernels() -> bool {
    #[cfg(target_arch = "aarch64")]
    let has = true;
    #[cfg(target_arch = "x86_64")]
    let has = x86_simd();
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let has = false;
    has
}

/// Correspondences as four coordinate slices of one common length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Soa<'a> {
    x1_x: &'a [f64],
    x1_y: &'a [f64],
    x2_x: &'a [f64],
    x2_y: &'a [f64],
}

impl<'a> Soa<'a> {
    /// Borrows the four slices, cut to their common length.
    #[inline]
    pub(crate) fn new(x1_x: &'a [f64], x1_y: &'a [f64], x2_x: &'a [f64], x2_y: &'a [f64]) -> Self {
        let n = x1_x.len().min(x1_y.len()).min(x2_x.len()).min(x2_y.len());
        Self {
            x1_x: &x1_x[..n],
            x1_y: &x1_y[..n],
            x2_x: &x2_x[..n],
            x2_y: &x2_y[..n],
        }
    }

    /// Number of correspondences.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.x1_x.len()
    }

    /// The correspondences `start..end`.
    #[inline]
    fn slice(&self, start: usize, end: usize) -> Self {
        Self {
            x1_x: &self.x1_x[start..end],
            x1_y: &self.x1_y[start..end],
            x2_x: &self.x2_x[start..end],
            x2_y: &self.x2_y[start..end],
        }
    }

    /// Correspondence `i` as `(x1, x2)`.
    #[inline]
    fn pair(&self, i: usize) -> (Vec2F64, Vec2F64) {
        (
            Vec2F64::new(self.x1_x[i], self.x1_y[i]),
            Vec2F64::new(self.x2_x[i], self.x2_y[i]),
        )
    }

    /// Raw pointers for the SIMD loads, valid for `len()` correspondences.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline]
    fn raw(&self) -> Raw {
        Raw {
            ptr: [
                self.x1_x.as_ptr(),
                self.x1_y.as_ptr(),
                self.x2_x.as_ptr(),
                self.x2_y.as_ptr(),
            ],
            len: self.len(),
        }
    }
}

/// Splits points into their x and y coordinate vectors.
pub(crate) fn split_xy(pts: &[Vec2F64]) -> (Vec<f64>, Vec<f64>) {
    pts.iter().map(|p| (p.x, p.y)).unzip()
}

/// Raw pointer view of [`Soa`] for the SIMD loads: four coordinate slices of
/// length `len`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct Raw {
    ptr: [*const f64; 4],
    len: usize,
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Raw;
    use std::arch::aarch64::*;

    /// Lane width of the NEON f64 kernels.
    pub(super) const LANES: usize = 2;

    /// `(x1, y1, x2, y2)` of correspondences `i` and `i + 1`.
    ///
    /// # Safety
    /// `i + 2 <= p.len`, and `p` was built from live slices.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn load(p: &Raw, i: usize) -> [float64x2_t; 4] {
        // SAFETY: the caller guarantees two correspondences at `i` in each
        // coordinate slice.
        unsafe {
            [
                vld1q_f64(p.ptr[0].add(i)),
                vld1q_f64(p.ptr[1].add(i)),
                vld1q_f64(p.ptr[2].add(i)),
                vld1q_f64(p.ptr[3].add(i)),
            ]
        }
    }

    /// Broadcasts the nine coefficients.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn broadcast(c: &super::Coeffs) -> [float64x2_t; 9] {
        c.map(|v| vdupq_n_f64(v))
    }

    /// The scorers' epilogue for two lanes, without a branch: returns the
    /// inlier flags `keep` (all ones for an inlier) of residuals `r`, adds
    /// the inliers to `count` and their residuals to `sum` in lane order,
    /// `+0.0` for the others (see [`super::kept_residual`]).
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn epilogue(
        r: float64x2_t,
        keep: uint64x2_t,
        count: &mut usize,
        sum: &mut f64,
    ) -> [bool; LANES] {
        let kept = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(r), keep));
        *count += vaddvq_u64(vshrq_n_u64::<63>(keep)) as usize;
        *sum += vgetq_lane_f64::<0>(kept);
        *sum += vgetq_lane_f64::<1>(kept);
        [
            vgetq_lane_u64::<0>(keep) != 0,
            vgetq_lane_u64::<1>(keep) != 0,
        ]
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Raw;
    use std::arch::x86_64::*;

    /// Lane width of the AVX2 f64 kernels.
    pub(super) const LANES: usize = 4;

    /// `(x1, y1, x2, y2)` of correspondences `i..i + 4`.
    ///
    /// # Safety
    /// AVX2 and FMA are available, `i + 4 <= p.len`, and `p` was built from
    /// live slices.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn load(p: &Raw, i: usize) -> [__m256d; 4] {
        // SAFETY: the caller guarantees four correspondences at `i` in each
        // coordinate slice.
        unsafe {
            [
                _mm256_loadu_pd(p.ptr[0].add(i)),
                _mm256_loadu_pd(p.ptr[1].add(i)),
                _mm256_loadu_pd(p.ptr[2].add(i)),
                _mm256_loadu_pd(p.ptr[3].add(i)),
            ]
        }
    }

    /// Broadcasts the nine coefficients.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn broadcast(c: &super::Coeffs) -> [__m256d; 9] {
        c.map(|v| _mm256_set1_pd(v))
    }

    /// The inlier flags and inlier count of each four-lane `movemask`. The
    /// AVX2+FMA feature set the kernels are compiled for does not include
    /// POPCNT.
    const LANE_FLAGS: [([bool; LANES], u8); 16] = {
        let mut table = [([false; LANES], 0u8); 16];
        let mut bits = 0;
        while bits < 16 {
            let mut lane = 0;
            while lane < LANES {
                table[bits].0[lane] = (bits >> lane) & 1 == 1;
                lane += 1;
            }
            table[bits].1 = (bits as u32).count_ones() as u8;
            bits += 1;
        }
        table
    };

    /// The scorers' epilogue for four lanes, without a branch: returns the
    /// inlier flags `keep` (all ones for an inlier) of residuals `r`, adds
    /// the inliers to `count` and their residuals to `sum` in lane order,
    /// `+0.0` for the others (see [`super::kept_residual`]).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn epilogue(
        r: __m256d,
        keep: __m256d,
        count: &mut usize,
        sum: &mut f64,
    ) -> [bool; LANES] {
        let (flags, inliers) = LANE_FLAGS[(_mm256_movemask_pd(keep) & 0xf) as usize];
        *count += usize::from(inliers);
        let mut kept = [0.0f64; LANES];
        // SAFETY: `kept` holds four lanes; `storeu` needs no alignment.
        unsafe { _mm256_storeu_pd(kept.as_mut_ptr(), _mm256_and_pd(r, keep)) };
        for r in kept {
            *sum += r;
        }
        flags
    }

    /// Sum of four 64-bit lane counters.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn sum_epi64(v: __m256i) -> usize {
        let pair = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        (_mm_cvtsi128_si64(pair) + _mm_extract_epi64::<1>(pair)) as usize
    }
}

/// `r` where `keep`, `+0.0` otherwise, without a branch: the scorers add it
/// to their residual sum. Under round-to-nearest a sum is `-0.0` only when
/// both addends are, so a sum that starts at `+0.0` is never `-0.0`, whatever
/// the signs of the residuals. Inlier residuals are finite and non-negative,
/// so the sum is never NaN either (at worst it overflows to `+∞`), and adding
/// `+0.0` to it for an outlier leaves its bits unchanged: the sum equals one
/// that adds only the inliers, in the same order.
#[inline(always)]
fn kept_residual(r: f64, keep: bool) -> f64 {
    f64::from_bits(r.to_bits() & u64::from(keep).wrapping_neg())
}

/// Inclusive inlier test with the "non-finite is never an inlier" rule:
/// returns the cutoff to compare `residual <= cutoff` against. A finite or
/// infinite threshold is capped at `f64::MAX`, so `+∞` and NaN residuals fail;
/// a NaN threshold stays NaN and admits nothing.
#[inline]
fn inclusive_cutoff(thresh: f64) -> f64 {
    if thresh.is_nan() {
        thresh
    } else {
        thresh.min(f64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A residual's `score_range`: scores `pts` against a cutoff already
    /// passed through [`inclusive_cutoff`].
    pub(super) type ScoreRange = fn(&Coeffs, Soa<'_>, f64, &mut [bool], &mut usize, &mut f64);
    /// A residual's `score_inclusive`.
    pub(super) type FullScore = fn(&Coeffs, Soa<'_>, f64, &mut [bool]) -> (usize, f64);
    /// A residual's `score_inclusive_bounded`.
    pub(super) type BoundedScore =
        fn(&Coeffs, Soa<'_>, f64, &mut [bool], usize, f64) -> Option<(usize, f64)>;

    /// Checks a residual's exhaustive and bounded scorers against
    /// `reference`, the branchy `score_range` they had before: the same
    /// mask, count and residual-sum bits, and, against incumbents below, at
    /// and above that score, the same `None` or `Some` with the same sum bits
    /// and the same mask from the same patterned start (so the same chunks
    /// were scored). Where `two_pass(best_count, n)` holds (the bounded
    /// scorer counts first against that incumbent, see `score_two_pass`),
    /// the mask after `None` is unspecified and is not compared.
    ///
    /// Runs on the first `n` correspondences of `cols` for `n` in `1..=8`,
    /// where the scalar tail's residuals make up most of the sum, so its
    /// summation order shows in the sum's bits, and for the last four
    /// lengths, so the tail takes every length below the lane width. Every
    /// candidate is checked at `preset` and at fixed thresholds (zero,
    /// infinite and NaN included); the first one also at each
    /// correspondence's own residual and the float below it, as a SIMD lane
    /// and as the scalar tail compute it (every correspondence at the full
    /// length, the last four of each shorter prefix).
    pub(super) fn assert_epilogues_match_reference(
        name: &str,
        (full, bounded, reference): (FullScore, BoundedScore, ScoreRange),
        candidates: &[Coeffs],
        preset: f64,
        cols: &[Vec<f64>; 4],
        two_pass: fn(usize, usize) -> bool,
    ) {
        let [x1_x, x1_y, x2_x, x2_y] = cols;
        let all = Soa::new(x1_x, x1_y, x2_x, x2_y);
        let len = all.len();
        let bits = |(count, sum): (usize, f64)| (count, sum.to_bits());
        let check = |c: &Coeffs, pts: Soa<'_>, thresh_sq: f64| {
            let n = pts.len();
            let at = format!("{name}, n = {n}, threshold {thresh_sq}, model {c:?}");
            let cutoff = inclusive_cutoff(thresh_sq);
            let (mut mask, mut expect) = (vec![false; n], vec![true; n]);
            let got = full(c, pts, thresh_sq, &mut mask);
            let (mut count, mut sum) = (0, 0.0);
            reference(c, pts, cutoff, &mut expect, &mut count, &mut sum);
            assert_eq!(bits(got), bits((count, sum)), "{at}");
            assert_eq!(mask, expect, "{at}");
            for (best_count, best_sum) in [
                (0, f64::INFINITY),
                (count.saturating_sub(1), sum),
                (count, sum),
                (count, sum.next_up()),
                (count + 1, 0.0),
                (n / 2, f64::MAX),
            ] {
                mask = (0..n).map(|i| i % 3 == 0).collect();
                expect.clone_from(&mask);
                let got = bounded(c, pts, thresh_sq, &mut mask, best_count, best_sum);
                let want = score_bounded(n, best_count, best_sum, |start, end, count, sum| {
                    let range = &mut expect[start..end];
                    reference(c, pts.slice(start, end), cutoff, range, count, sum);
                });
                let at = format!("{at}, incumbent ({best_count}, {best_sum})");
                assert_eq!(got.map(bits), want.map(bits), "{at}");
                // After `None` a two-pass scorer's mask is unspecified: it is
                // untouched when the count falls short, while the reference
                // marks the chunks it scored.
                if got.is_some() || !two_pass(best_count, n) {
                    assert_eq!(mask, expect, "{at}");
                }
            }
        };
        // Correspondence `i`'s residual under `c`, alone (the scalar tail)
        // and in lane 0 of a group padded with NaN, which is never an
        // inlier; `None` when it is not finite.
        let own_residuals = |c: &Coeffs, i: usize| {
            let alone = |n: usize| {
                let pad = |v: &Vec<f64>| {
                    let mut lane = vec![f64::NAN; n];
                    lane[0] = v[i];
                    lane
                };
                let [a, b, c2, d] = [pad(x1_x), pad(x1_y), pad(x2_x), pad(x2_y)];
                let (mut count, mut sum) = (0, 0.0);
                let pts = Soa::new(&a, &b, &c2, &d);
                reference(c, pts, f64::MAX, &mut vec![false; n], &mut count, &mut sum);
                (count == 1).then_some(sum)
            };
            [alone(1), alone(4)].into_iter().flatten()
        };
        let fixed = [0.0, 0.25, 9.0, 1e4, f64::INFINITY, f64::NAN];
        for n in (1..=8).chain(len - 3..=len) {
            let pts = all.slice(0, n);
            for c in candidates {
                for t in std::iter::once(preset).chain(fixed) {
                    check(c, pts, t);
                }
            }
            let swept = if n == len { 0 } else { n.saturating_sub(4) };
            for i in swept..n {
                for r in own_residuals(&candidates[0], i) {
                    check(&candidates[0], pts, r);
                    check(&candidates[0], pts, r.next_down());
                }
            }
        }
    }

    #[test]
    fn avx2_needs_fma() {
        assert!(!use_avx2_fma(true, false));
        assert!(!use_avx2_fma(false, true));
        assert!(!use_avx2_fma(false, false));
        assert!(use_avx2_fma(true, true));
    }

    #[test]
    fn soa_clamps_to_the_common_length() {
        let a = [0.0; 5];
        let b = [0.0; 4];
        assert_eq!(Soa::new(&a, &b, &a, &a).len(), 4);
    }

    #[test]
    fn coeffs_are_row_major() {
        use kornia_algebra::Vec3F64;
        let m = Mat3F64::from_cols(
            Vec3F64::new(1.0, 4.0, 7.0),
            Vec3F64::new(2.0, 5.0, 8.0),
            Vec3F64::new(3.0, 6.0, 9.0),
        );
        assert_eq!(coeffs(&m), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn inclusive_cutoff_rejects_non_finite_residuals() {
        let c = inclusive_cutoff(f64::INFINITY);
        assert!(f64::MAX <= c);
        assert!(f64::INFINITY > c);
        assert!(f64::NAN.partial_cmp(&c).is_none());
        assert!(inclusive_cutoff(f64::NAN).is_nan());
    }
}
