//! Forward transfer error `‖x2 − π(H·[x1; 1])‖²` for H (squared pixels).
//!
//! One reciprocal of `w` per point, then fused multiply-subtracts: on an
//! Apple M-series core this was 14 % faster than dividing `x` and `y` by `w`
//! separately (isolated kernel microbenchmark, n = 300 and 1500). A point with
//! `!(|w| > 1e-12)` (at or near the line at infinity, or NaN) has residual
//! `+∞` and is never an inlier.
//!
//! `w` decides that guard, so the scalar code and this target's SIMD kernel
//! round it the same way ([`homogeneous_w`]): with the NEON kernel's two
//! fused multiply-adds on aarch64, where FMA is baseline, and with unfused
//! products and sums elsewhere, which the AVX2 kernel mirrors. Rounding it
//! differently lets a cancelling `w` land on opposite sides of `1e-12` in a
//! SIMD lane and in the scalar code, which turns a residual of 0 into `+∞`.

use kornia_algebra::Vec2F64;

use super::{inclusive_cutoff, Coeffs, Points, Soa, DEGENERATE_EPS};
use crate::ransac::Match2d2d;

/// The transfer error of one correspondence: the scalar reference for the
/// SIMD paths and the only scalar implementation.
#[inline]
pub(crate) fn transfer(h: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> f64 {
    let [h00, h01, h02, h10, h11, h12, h20, h21, h22] = *h;
    let w = homogeneous_w(h20, h21, h22, x1);
    // `>` is false for NaN, so a NaN `w` is degenerate too.
    if w.abs() > DEGENERATE_EPS {
        let iw = 1.0 / w;
        let dx = (h00 * x1.x + h01 * x1.y + h02) * iw - x2.x;
        let dy = (h10 * x1.x + h11 * x1.y + h12) * iw - x2.y;
        dx * dx + dy * dy
    } else {
        f64::INFINITY
    }
}

/// `h20·x + h21·y + h22`, rounded exactly as this target's SIMD kernel
/// rounds it, so the scalar and SIMD guards decide alike.
#[inline]
fn homogeneous_w(h20: f64, h21: f64, h22: f64, x1: Vec2F64) -> f64 {
    // `vfmaq_f64(vfmaq_f64(h22, x, h20), y, h21)` in `neon_transfer`.
    #[cfg(target_arch = "aarch64")]
    let w = h21.mul_add(x1.y, h20.mul_add(x1.x, h22));
    // Unfused, in this order, in `avx2_transfer`.
    #[cfg(not(target_arch = "aarch64"))]
    let w = (h20 * x1.x + h21 * x1.y) + h22;
    w
}

/// Writes the transfer error of every correspondence into `out`.
///
/// Only the first `min(samples.len(), out.len())` entries are written.
pub(crate) fn residuals(h: &Coeffs, samples: &[Match2d2d], out: &mut [f64]) {
    let n = samples.len().min(out.len());
    let pts = Points::Aos(&samples[..n]);
    let out = &mut out[..n];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `raw` describes `n` live
    // correspondences, `out` holds `n` entries, and the kernel touches only
    // complete lane groups below `n`.
    let start = unsafe { neon_residuals(h, &pts.raw(), n, out.as_mut_ptr()) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_residuals(h, &pts.raw(), n, out.as_mut_ptr()) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0usize;
    for (i, r) in out.iter_mut().enumerate().skip(start) {
        let (x1, x2) = pts.pair(i);
        *r = transfer(h, x1, x2);
    }
}

/// Marks inliers (residual `<= thresh_sq`, finite) in `mask` and returns
/// their count and residual sum, accumulated in index order.
///
/// Writes `true` or `false` for every correspondence; entries of `mask`
/// beyond `pts.len()` are untouched, and only `min(pts.len(), mask.len())`
/// correspondences are scored.
pub(crate) fn score_inclusive(
    h: &Coeffs,
    pts: Soa<'_>,
    thresh_sq: f64,
    mask: &mut [bool],
) -> (usize, f64) {
    let n = pts.len().min(mask.len());
    let pts = Points::Soa(pts.slice(0, n));
    let mask = &mut mask[..n];
    let cutoff = inclusive_cutoff(thresh_sq);
    let mut count = 0usize;
    let mut sum = 0.0f64;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `raw` describes `n` live
    // correspondences, `mask` holds `n` entries, and the kernel touches only
    // complete lane groups below `n`.
    let start = unsafe { neon_score(h, &pts.raw(), n, cutoff, mask, &mut count, &mut sum) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_score(h, &pts.raw(), n, cutoff, mask, &mut count, &mut sum) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0usize;
    for (i, m) in mask.iter_mut().enumerate().skip(start) {
        let (x1, x2) = pts.pair(i);
        let r = transfer(h, x1, x2);
        let keep = r <= cutoff;
        *m = keep;
        if keep {
            count += 1;
            sum += r;
        }
    }
    (count, sum)
}

// ---------------------------------------------------------------------------
// NEON (aarch64): 2 lanes.
// ---------------------------------------------------------------------------

/// Transfer error of two correspondences, `+∞` where `w` is degenerate.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn neon_transfer(
    h: &[std::arch::aarch64::float64x2_t; 9],
    p: [std::arch::aarch64::float64x2_t; 4],
) -> std::arch::aarch64::float64x2_t {
    use std::arch::aarch64::*;
    let [x1, y1, x2, y2] = p;
    let mx = vfmaq_f64(vfmaq_f64(h[2], x1, h[0]), y1, h[1]);
    let my = vfmaq_f64(vfmaq_f64(h[5], x1, h[3]), y1, h[4]);
    // Rounded as in `homogeneous_w`: the guard below must decide as it does
    // in the scalar code.
    let w = vfmaq_f64(vfmaq_f64(h[8], x1, h[6]), y1, h[7]);
    let one = vdupq_n_f64(1.0);
    let ok = vcgtq_f64(vabsq_f64(w), vdupq_n_f64(DEGENERATE_EPS));
    let iw = vdivq_f64(one, vbslq_f64(ok, w, one));
    // x2 − mx·iw: the sign flip is harmless, the terms are squared.
    let dx = vfmsq_f64(x2, mx, iw);
    let dy = vfmsq_f64(y2, my, iw);
    let dd = vfmaq_f64(vmulq_f64(dx, dx), dy, dy);
    vbslq_f64(ok, dd, vdupq_n_f64(f64::INFINITY))
}

/// Residuals of the leading complete lane groups; returns where the scalar
/// tail starts.
///
/// # Safety
/// `p` describes at least `n` live correspondences and `out` points at `n`
/// writable f64.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_residuals(h: &Coeffs, p: &super::Raw, n: usize, out: *mut f64) -> usize {
    use std::arch::aarch64::*;
    let hv = super::neon::broadcast(h);
    let end = n - n % super::neon::LANES;
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences and output slots.
        unsafe { vst1q_f64(out.add(i), neon_transfer(&hv, super::neon::load(p, i))) };
        i += super::neon::LANES;
    }
    end
}

/// Inclusive scoring of the leading complete lane groups; returns where the
/// scalar tail starts.
///
/// # Safety
/// `p` describes at least `n` live correspondences and `mask.len() >= n`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_score(
    h: &Coeffs,
    p: &super::Raw,
    n: usize,
    cutoff: f64,
    mask: &mut [bool],
    count: &mut usize,
    sum: &mut f64,
) -> usize {
    use std::arch::aarch64::*;
    let hv = super::neon::broadcast(h);
    let end = n - n % super::neon::LANES;
    let mut buf = [0.0f64; 2];
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences; `buf` holds 2 lanes.
        unsafe {
            vst1q_f64(
                buf.as_mut_ptr(),
                neon_transfer(&hv, super::neon::load(p, i)),
            )
        };
        for (k, &r) in buf.iter().enumerate() {
            let keep = r <= cutoff;
            mask[i + k] = keep;
            if keep {
                *count += 1;
                *sum += r;
            }
        }
        i += super::neon::LANES;
    }
    end
}

// ---------------------------------------------------------------------------
// AVX2 + FMA (x86_64): 4 lanes.
// ---------------------------------------------------------------------------

/// Transfer error of four correspondences, `+∞` where `w` is degenerate.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn avx2_transfer(
    h: &[std::arch::x86_64::__m256d; 9],
    p: [std::arch::x86_64::__m256d; 4],
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let [x1, y1, x2, y2] = p;
    let mx = _mm256_fmadd_pd(x1, h[0], _mm256_fmadd_pd(y1, h[1], h[2]));
    let my = _mm256_fmadd_pd(x1, h[3], _mm256_fmadd_pd(y1, h[4], h[5]));
    // Unfused, as in `homogeneous_w`: the guard below must decide as it does
    // in the scalar code, which cannot assume FMA.
    let w = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(h[6], x1), _mm256_mul_pd(h[7], y1)),
        h[8],
    );
    let one = _mm256_set1_pd(1.0);
    let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), w);
    let ok = _mm256_cmp_pd::<_CMP_GT_OQ>(abs, _mm256_set1_pd(DEGENERATE_EPS));
    let iw = _mm256_div_pd(one, _mm256_blendv_pd(one, w, ok));
    let dx = _mm256_fmsub_pd(mx, iw, x2);
    let dy = _mm256_fmsub_pd(my, iw, y2);
    let dd = _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx));
    _mm256_blendv_pd(_mm256_set1_pd(f64::INFINITY), dd, ok)
}

/// AVX2 version of [`neon_residuals`].
///
/// # Safety
/// AVX2 and FMA are available; otherwise as [`neon_residuals`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_residuals(h: &Coeffs, p: &super::Raw, n: usize, out: *mut f64) -> usize {
    use std::arch::x86_64::*;
    let hv = super::avx2::broadcast(h);
    let end = n - n % super::avx2::LANES;
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences and output slots.
        unsafe { _mm256_storeu_pd(out.add(i), avx2_transfer(&hv, super::avx2::load(p, i))) };
        i += super::avx2::LANES;
    }
    end
}

/// AVX2 version of [`neon_score`].
///
/// # Safety
/// AVX2 and FMA are available; otherwise as [`neon_score`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_score(
    h: &Coeffs,
    p: &super::Raw,
    n: usize,
    cutoff: f64,
    mask: &mut [bool],
    count: &mut usize,
    sum: &mut f64,
) -> usize {
    use std::arch::x86_64::*;
    let hv = super::avx2::broadcast(h);
    let end = n - n % super::avx2::LANES;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences; `buf` holds 4 lanes.
        unsafe {
            _mm256_storeu_pd(
                buf.as_mut_ptr(),
                avx2_transfer(&hv, super::avx2::load(p, i)),
            )
        };
        for (k, &r) in buf.iter().enumerate() {
            let keep = r <= cutoff;
            mask[i + k] = keep;
            if keep {
                *count += 1;
                *sum += r;
            }
        }
        i += super::avx2::LANES;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ransac::residuals::sampson::tests::{close_px, soa_of, Lcg};

    fn h() -> Coeffs {
        [1.02, 0.03, 5.0, -0.02, 0.98, -3.0, 1e-5, -2e-5, 1.0]
    }

    /// Half the matches follow `h` up to sub-pixel noise, half are random.
    fn scene(n: usize, seed: u64) -> Vec<Match2d2d> {
        let h = h();
        let mut rng = Lcg(seed | 1);
        (0..n)
            .map(|_| {
                let x1 = Vec2F64::new(rng.next() * 640.0, rng.next() * 480.0);
                let x2 = if rng.next() < 0.5 {
                    let w = h[6] * x1.x + h[7] * x1.y + h[8];
                    Vec2F64::new(
                        (h[0] * x1.x + h[1] * x1.y + h[2]) / w + rng.next() - 0.5,
                        (h[3] * x1.x + h[4] * x1.y + h[5]) / w + rng.next() - 0.5,
                    )
                } else {
                    Vec2F64::new(rng.next() * 640.0, rng.next() * 480.0)
                };
                Match2d2d::new(x1, x2)
            })
            .collect()
    }

    fn projective(h: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> f64 {
        let w = h[6] * x1.x + h[7] * x1.y + h[8];
        let dx = (h[0] * x1.x + h[1] * x1.y + h[2]) / w - x2.x;
        let dy = (h[3] * x1.x + h[4] * x1.y + h[5]) / w - x2.y;
        dx * dx + dy * dy
    }

    #[test]
    fn pointwise_matches_projective_division() {
        for s in scene(500, 1) {
            assert!(close_px(
                transfer(&h(), s.x1, s.x2),
                projective(&h(), s.x1, s.x2)
            ));
        }
    }

    #[test]
    fn simd_matches_pointwise_on_random_scenes() {
        let m = scene(1500, 2);
        let mut out = vec![0.0; m.len()];
        residuals(&h(), &m, &mut out);
        for (s, r) in m.iter().zip(&out) {
            assert!(close_px(*r, transfer(&h(), s.x1, s.x2)), "{r}");
        }
    }

    #[test]
    fn residuals_matches_pointwise_for_every_short_length() {
        let m = scene(9, 3);
        for n in 0..=9 {
            let mut out = vec![-1.0; n];
            residuals(&h(), &m[..n], &mut out);
            for (s, r) in m[..n].iter().zip(&out) {
                assert!(close_px(*r, transfer(&h(), s.x1, s.x2)), "n = {n}");
            }
        }
    }

    #[test]
    fn degenerate_w_is_infinite_everywhere() {
        // w = h6·x + h7·y + h8 with h = I except h8 chosen per point: put
        // x1 = (1, 0) and pick h6 so that w ∈ {0, 1e-13, -1e-13, NaN}.
        let mut m = scene(13, 4);
        let ws = [0.0, 1e-13, -1e-13, f64::NAN];
        let hs: Vec<Coeffs> = ws
            .iter()
            .map(|&w| [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, w, 0.0, 0.0])
            .collect();
        for (k, hk) in hs.iter().enumerate() {
            m[k].x1 = Vec2F64::new(1.0, 0.0);
            assert_eq!(
                transfer(hk, m[k].x1, m[k].x2),
                f64::INFINITY,
                "w = {}",
                ws[k]
            );
            let mut out = vec![0.0; m.len()];
            residuals(hk, &m, &mut out);
            assert_eq!(out[k], f64::INFINITY, "w = {}", ws[k]);
            let [a, b, c, d] = soa_of(&m);
            for t in [4.0, f64::INFINITY] {
                let mut mask = vec![true; m.len()];
                let _ = score_inclusive(hk, Soa::new(&a, &b, &c, &d), t, &mut mask);
                assert!(!mask[k], "w = {}, t = {t}", ws[k]);
            }
        }
    }

    /// H with rows `[1, 0, -x]`, `[0, 1, -y]`, `[a, b, c]` maps `x1 = (x, y)`
    /// to `(0, 0, w)`, so the residual of `(x1, 0)` is 0 when the `w` guard
    /// passes and `+∞` when it fails.
    fn null_mapping(x1: Vec2F64, a: f64, b: f64, c: f64) -> Coeffs {
        [1.0, 0.0, -x1.x, 0.0, 1.0, -x1.y, a, b, c]
    }

    /// Scores `s` in every lane position and in the scalar tail (n = 1..=9)
    /// and checks each result against the pointwise one; returns that.
    fn assert_guard_agrees(h: &Coeffs, s: Match2d2d) -> f64 {
        let expect = transfer(h, s.x1, s.x2);
        for n in 1..=9 {
            let m = vec![s; n];
            let mut out = vec![-1.0; n];
            residuals(h, &m, &mut out);
            assert!(
                out.iter().all(|r| r.to_bits() == expect.to_bits()),
                "n = {n}: batch {out:?}, pointwise {expect}"
            );
            let [a, b, c, d] = soa_of(&m);
            let mut mask = vec![!expect.is_finite(); n];
            let (count, _) = score_inclusive(h, Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
            let want = if expect.is_finite() { n } else { 0 };
            assert_eq!(count, want, "n = {n}");
            assert!(mask.iter().all(|&k| k == expect.is_finite()), "n = {n}");
        }
        expect
    }

    #[test]
    fn w_guard_decides_alike_in_lanes_tail_and_pointwise() {
        // Unfused, w = 1.00009e-12 passes the guard; both fused orders the
        // kernels used round it below 1e-12. The kernels used to fuse w
        // while the scalar code did not, on both targets.
        let x1 = Vec2F64::new(86.36308684516871, 1485.5786715997037);
        let h = null_mapping(
            x1,
            0.00029438280412231316,
            -0.007252570041482021,
            10.748839560231529,
        );
        let r = assert_guard_agrees(&h, Match2d2d::new(x1, Vec2F64::ZERO));
        assert!(r == 0.0 || r == f64::INFINITY, "{r}");

        // A cancelling w within 0.2 % of the cutoff: fused and unfused w land
        // on opposite sides of it for about one case in eight.
        let mut rng = Lcg(0x5EED);
        let (mut passed, mut failed) = (0, 0);
        for _ in 0..512 {
            let x1 = Vec2F64::new(rng.next() * 2000.0, rng.next() * 2000.0);
            let a = (rng.next() - 0.5) * 0.02;
            let b = (rng.next() - 0.5) * 0.02;
            let c = -(a * x1.x + b * x1.y) + DEGENERATE_EPS * (0.998 + 0.004 * rng.next());
            let s = Match2d2d::new(x1, Vec2F64::ZERO);
            if assert_guard_agrees(&null_mapping(x1, a, b, c), s).is_finite() {
                passed += 1;
            } else {
                failed += 1;
            }
        }
        assert!(passed > 100 && failed > 100, "{passed} pass, {failed} fail");
    }

    #[test]
    fn score_inclusive_is_inclusive_and_writes_false() {
        let m = scene(300, 5);
        let [a, b, c, d] = soa_of(&m);
        let mut out = vec![0.0; m.len()];
        residuals(&h(), &m, &mut out);
        let t = out[11];
        let mut mask = vec![true; m.len()];
        let (count, sum) = score_inclusive(&h(), Soa::new(&a, &b, &c, &d), t, &mut mask);
        let expect: Vec<bool> = out.iter().map(|&r| r <= t).collect();
        assert_eq!(mask, expect);
        assert_eq!(count, expect.iter().filter(|&&k| k).count());
        let s: f64 = out.iter().filter(|&&r| r <= t).sum();
        assert!((sum - s).abs() <= 1e-9 * s.max(1.0));
    }

    #[test]
    fn epilogues_touch_only_the_scored_prefix() {
        let m = scene(37, 6);
        let mut out = vec![-7.0; 50];
        residuals(&h(), &m, &mut out);
        assert!(out[37..].iter().all(|&r| r == -7.0));
        let [a, b, c, d] = soa_of(&m);
        let mut mask = vec![true; 50];
        let _ = score_inclusive(&h(), Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
        assert!(mask[37..].iter().all(|&k| k));
    }
}
