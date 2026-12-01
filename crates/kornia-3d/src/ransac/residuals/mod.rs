//! Residual kernels shared by every RANSAC path in this crate.
//!
//! One module per residual type ([`sampson`] for F/E, [`transfer`] for H).
//! Each owns the only scalar formula for its residual, one arithmetic core per
//! ISA (NEON on aarch64, AVX2+FMA on x86_64, scalar elsewhere), loads for the
//! two point layouts the callers keep ([`Points::Aos`] for the generic
//! estimators' `Match2d2d` slices, [`Points::Soa`] for the two-view presets),
//! and the epilogues those callers need. Scalar and SIMD results may differ
//! by FMA rounding, nothing else, and never in a degenerate guard's decision:
//! the scalar Sampson code performs the active SIMD core's exact operations,
//! so Sampson residuals are bit-identical in every path (see [`sampson`]),
//! and the scalar H code rounds `w` as the H kernel does (see [`transfer`]).

pub(crate) mod sampson;
pub(crate) mod transfer;

use kornia_algebra::{Mat3F64, Vec2F64};

use crate::ransac::Match2d2d;

/// Row-major entries of a 3×3 model matrix.
pub(crate) type Coeffs = [f64; 9];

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

/// Whether this CPU runs the x86_64 AVX2+FMA kernels.
#[cfg(target_arch = "x86_64")]
#[inline]
fn x86_simd() -> bool {
    let f = kornia_imgproc::simd::cpu_features();
    use_avx2_fma(f.has_avx2, f.has_fma)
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
}

/// Correspondences in either layout the callers keep.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Points<'a> {
    /// `Match2d2d` rows (generic estimators).
    Aos(&'a [Match2d2d]),
    /// Coordinate slices (two-view presets).
    Soa(Soa<'a>),
}

impl<'a> Points<'a> {
    /// Number of correspondences.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Points::Aos(s) => s.len(),
            Points::Soa(s) => s.len(),
        }
    }

    /// Correspondence `i` as `(x1, x2)`.
    #[inline]
    fn pair(&self, i: usize) -> (Vec2F64, Vec2F64) {
        match self {
            Points::Aos(s) => (s[i].x1, s[i].x2),
            Points::Soa(s) => (
                Vec2F64::new(s.x1_x[i], s.x1_y[i]),
                Vec2F64::new(s.x2_x[i], s.x2_y[i]),
            ),
        }
    }

    /// Raw pointers for the SIMD loads, valid for `len()` correspondences.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline]
    fn raw(&self) -> Raw {
        match self {
            Points::Aos(s) => Raw {
                aos: true,
                ptr: [s.as_ptr() as *const f64; 4],
                len: s.len(),
            },
            Points::Soa(s) => Raw {
                aos: false,
                ptr: [
                    s.x1_x.as_ptr(),
                    s.x1_y.as_ptr(),
                    s.x2_x.as_ptr(),
                    s.x2_y.as_ptr(),
                ],
                len: s.len(),
            },
        }
    }
}

/// Splits points into their x and y coordinate vectors.
pub(crate) fn split_xy(pts: &[Vec2F64]) -> (Vec<f64>, Vec<f64>) {
    pts.iter().map(|p| (p.x, p.y)).unzip()
}

// The AoS loads read each `Match2d2d` as `[x1.x, x1.y, x2.x, x2.y]`.
// `Match2d2d` is `#[repr(C)]` but `Vec2F64` is not, so check both layouts.
const _: () = {
    use std::mem::{offset_of, size_of};
    const F: usize = size_of::<f64>();
    assert!(size_of::<Vec2F64>() == 2 * F);
    assert!(offset_of!(Vec2F64, x) == 0 && offset_of!(Vec2F64, y) == F);
    assert!(size_of::<Match2d2d>() == 4 * F);
    assert!(offset_of!(Match2d2d, x1) == 0 && offset_of!(Match2d2d, x2) == 2 * F);
};

/// Layout-erased view of [`Points`] for the SIMD loads. With `aos`, `ptr[0]`
/// points at `len` consecutive `Match2d2d`, each four f64 in the order
/// `x1.x, x1.y, x2.x, x2.y` (checked at compile time above); otherwise `ptr`
/// holds the four coordinate slices of length `len`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct Raw {
    aos: bool,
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
        // SAFETY: the caller guarantees two correspondences at `i`. AoS rows
        // are 4 consecutive f64 (layout asserted at compile time above),
        // which `vld4q_f64` de-interleaves; SoA slices are each read two
        // lanes at `i`.
        unsafe {
            if p.aos {
                let v = vld4q_f64(p.ptr[0].add(4 * i));
                [v.0, v.1, v.2, v.3]
            } else {
                [
                    vld1q_f64(p.ptr[0].add(i)),
                    vld1q_f64(p.ptr[1].add(i)),
                    vld1q_f64(p.ptr[2].add(i)),
                    vld1q_f64(p.ptr[3].add(i)),
                ]
            }
        }
    }

    /// Broadcasts the nine coefficients.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn broadcast(c: &super::Coeffs) -> [float64x2_t; 9] {
        c.map(|v| vdupq_n_f64(v))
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
        // SAFETY: the caller guarantees four correspondences at `i`. AoS:
        // four `Match2d2d` rows are four 256-bit loads, transposed 4×4 into
        // coordinate lanes. SoA: four lanes of each slice.
        unsafe {
            if p.aos {
                let base = p.ptr[0].add(4 * i);
                let a = _mm256_loadu_pd(base);
                let b = _mm256_loadu_pd(base.add(4));
                let c = _mm256_loadu_pd(base.add(8));
                let d = _mm256_loadu_pd(base.add(12));
                let t0 = _mm256_unpacklo_pd(a, b);
                let t1 = _mm256_unpackhi_pd(a, b);
                let t2 = _mm256_unpacklo_pd(c, d);
                let t3 = _mm256_unpackhi_pd(c, d);
                [
                    _mm256_permute2f128_pd::<0x20>(t0, t2),
                    _mm256_permute2f128_pd::<0x20>(t1, t3),
                    _mm256_permute2f128_pd::<0x31>(t0, t2),
                    _mm256_permute2f128_pd::<0x31>(t1, t3),
                ]
            } else {
                [
                    _mm256_loadu_pd(p.ptr[0].add(i)),
                    _mm256_loadu_pd(p.ptr[1].add(i)),
                    _mm256_loadu_pd(p.ptr[2].add(i)),
                    _mm256_loadu_pd(p.ptr[3].add(i)),
                ]
            }
        }
    }

    /// Broadcasts the nine coefficients.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn broadcast(c: &super::Coeffs) -> [__m256d; 9] {
        c.map(|v| _mm256_set1_pd(v))
    }

    /// Sum of four 64-bit lane counters.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn sum_epi64(v: __m256i) -> usize {
        let pair = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        (_mm_cvtsi128_si64(pair) + _mm_extract_epi64::<1>(pair)) as usize
    }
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
