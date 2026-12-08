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
    const CHUNK: usize = 64;
    let (mut count, mut sum, mut start) = (0, 0.0, 0);
    loop {
        let possible = count + (n - start);
        if possible < best_count || (possible == best_count && sum >= best_sum) {
            return None;
        }
        if start == n {
            return Some((count, sum));
        }
        // Even an all-outlier prefix cannot lose before n - best_count.
        let end = (count + n - best_count)
            .next_multiple_of(CHUNK)
            .max(start + CHUNK)
            .min(n);
        score_range(start, end, &mut count, &mut sum);
        start = end;
    }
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

/// Whether this CPU runs the x86_64 AVX2+FMA kernels (these and the PnP
/// reprojection scorer's).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn x86_simd() -> bool {
    let f = kornia_imgproc::simd::cpu_features();
    use_avx2_fma(f.has_avx2, f.has_fma)
}

/// Proof that this CPU runs the AVX2+FMA kernels ([`x86_simd`]). Only
/// [`WalkIsa::detect`] builds one, after that check, so a kernel that takes
/// it may use AVX2 and FMA instructions.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx2Fma(());

/// The kernels a chunked SPRT walk counts inliers with, chosen once per
/// walk. They decide exactly as the preset scorers under the instance
/// [`Self::detect`] returns, which is the one the scorers run.
#[derive(Clone, Copy, Debug)]
pub(crate) enum WalkIsa {
    /// Scalar code: x86_64 without AVX2 and FMA, and other targets.
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    Scalar,
    /// The AVX2+FMA kernels.
    #[cfg(target_arch = "x86_64")]
    Avx2Fma(Avx2Fma),
    /// The NEON kernels, baseline on aarch64.
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl WalkIsa {
    /// The kernels the scorers run on this CPU.
    #[inline]
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        let isa = Self::Neon;
        #[cfg(target_arch = "x86_64")]
        let isa = if x86_simd() {
            Self::Avx2Fma(Avx2Fma(()))
        } else {
            Self::Scalar
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let isa = Self::Scalar;
        isa
    }
}

/// Set bits of every byte: the lanes set in a `movemask` of up to eight
/// lanes. The proven AVX2+FMA feature set does not include POPCNT.
#[cfg(target_arch = "x86_64")]
pub(crate) const MASK_POPCOUNT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = (byte as u32).count_ones() as u8;
        byte += 1;
    }
    table
};

/// Lane width of the f64 kernels that run on this CPU: correspondences
/// `0..n - n % lanes` of a pass fill complete SIMD lane groups and the rest
/// run the scalar code. 1 without a SIMD kernel.
#[inline]
pub(crate) fn simd_lanes() -> usize {
    #[cfg(target_arch = "aarch64")]
    let lanes = neon::LANES;
    #[cfg(target_arch = "x86_64")]
    let lanes = if x86_simd() { avx2::LANES } else { 1 };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let lanes = 1;
    lanes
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

/// Owned coordinates of a [`Soa`] in a visit order: entry `p` holds
/// correspondence `perm[p]`. Built once per run for the chunked SPRT walk.
pub(crate) struct PermutedSoa {
    x1_x: Vec<f64>,
    x1_y: Vec<f64>,
    x2_x: Vec<f64>,
    x2_y: Vec<f64>,
    /// [`simd_lanes`] when the layout was built.
    lanes: usize,
    /// Entries whose correspondence a pass over all of them in input order
    /// scores in its scalar tail (input index `>= n - n % lanes`), ascending.
    scalar_tail: Vec<usize>,
}

impl PermutedSoa {
    /// The correspondences of `pts` in the order `perm`, a permutation of
    /// `0..pts.len()`.
    pub(crate) fn new(pts: Soa<'_>, perm: &[usize]) -> Self {
        debug_assert_eq!(perm.len(), pts.len(), "not a permutation of the points");
        let gather = |coord: &[f64]| perm.iter().map(|&i| coord[i]).collect::<Vec<f64>>();
        let n = pts.len();
        let lanes = simd_lanes();
        let tail_start = n - n % lanes;
        Self {
            x1_x: gather(pts.x1_x),
            x1_y: gather(pts.x1_y),
            x2_x: gather(pts.x2_x),
            x2_y: gather(pts.x2_y),
            lanes,
            scalar_tail: (0..perm.len()).filter(|&p| perm[p] >= tail_start).collect(),
        }
    }

    /// Entries `start..end`.
    #[inline(always)]
    fn range(&self, start: usize, end: usize) -> Soa<'_> {
        Soa {
            x1_x: &self.x1_x[start..end],
            x1_y: &self.x1_y[start..end],
            x2_x: &self.x2_x[start..end],
            x2_y: &self.x2_y[start..end],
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

    /// The inlier flags of the lanes set in a four-lane `movemask`.
    const LANE_FLAGS: [[bool; LANES]; 16] = {
        let mut table = [[false; LANES]; 16];
        let mut bits = 0;
        while bits < 16 {
            let mut lane = 0;
            while lane < LANES {
                table[bits][lane] = (bits >> lane) & 1 == 1;
                lane += 1;
            }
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
        let lanes = (_mm256_movemask_pd(keep) & 0xf) as usize;
        *count += super::MASK_POPCOUNT[lanes] as usize;
        let mut kept = [0.0f64; LANES];
        // SAFETY: `kept` holds four lanes; `storeu` needs no alignment.
        unsafe { _mm256_storeu_pd(kept.as_mut_ptr(), _mm256_and_pd(r, keep)) };
        for r in kept {
            *sum += r;
        }
        LANE_FLAGS[lanes]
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
/// `+0.0` to it for an outlier leaves its bits unchanged.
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
