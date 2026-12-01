//! Sampson distance `e² / d` for F and E, with `e = x2ᵀ F x1` and
//! `d = ‖(F x1)₁₂‖² + ‖(Fᵀ x2)₁₂‖²` (squared residual units).
//!
//! Every exact path and the support upper bound evaluate `(e², d)` with the
//! same per-ISA core ([`neon_terms`], [`avx2_terms`]); the upper bound's
//! `1 + 8ε` slack argument relies on that.
//!
//! The scalar [`terms`] performs the same fused operations, in the same
//! order, as the SIMD core that runs on this CPU, so a residual is
//! bit-identical in a SIMD lane, in the scalar tail and point by point. That
//! matters most for the `d > 1e-12` guard: the guard is absolute, so for an
//! `F` of small norm a `d` within rounding of `1e-12` occurs anywhere in the
//! image, and rounding it differently turned an outlier (`e²/d`) into an
//! inlier (`e²`) depending on the batch size. Unfusing the SIMD cores
//! instead made F and E RANSAC 3–19 % slower on an Apple M1.

use kornia_algebra::Vec2F64;

use super::{inclusive_cutoff, Coeffs, Points, Soa, DEGENERATE_EPS};
use crate::ransac::Match2d2d;

/// Correspondences per pruning check of [`count_below`].
const COUNT_CHUNK: usize = 128;
/// Correspondences per pruning check of [`score_inclusive_bounded`]; a
/// multiple of every lane width, so chunked and full scoring accumulate the
/// same residuals in the same order.
const BOUNDED_CHUNK: usize = 64;
/// Correspondences per pruning check of [`support_upper_bound`].
const BOUND_CHUNK: usize = 32;
/// Threshold inflation of the upper bound: `e² <= t'·d` rounds three times
/// where the exact `e²/d <= t` rounds once.
const BOUND_SLACK: f64 = 1.0 + 8.0 * f64::EPSILON;
/// Smallest threshold for which `t'·d` stays normal whenever `d > 1e-12`.
const BOUND_MIN_THRESHOLD: f64 = 1e-280;

/// `e²/d`, or `e²` when `d` is degenerate (`!(d > 1e-12)`, NaN included).
#[inline]
fn guarded(e_sq: f64, d: f64) -> f64 {
    if d > DEGENERATE_EPS {
        e_sq / d
    } else {
        e_sq
    }
}

/// `(e², d)` of one correspondence, rounded exactly as the SIMD core that
/// runs on this CPU rounds them (see the module docs).
#[inline]
fn terms(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> (f64, f64) {
    #[cfg(target_arch = "aarch64")]
    let t = terms_neon_order(f, x1, x2);
    #[cfg(target_arch = "x86_64")]
    let t = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe { terms_avx2_order(f, x1, x2) }
    } else {
        terms_unfused(f, x1, x2)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let t = terms_unfused(f, x1, x2);
    t
}

/// [`neon_terms`] for one correspondence: the same fused multiply-adds in
/// the same order. FMA is baseline on aarch64, so `mul_add` is one
/// instruction.
#[cfg(target_arch = "aarch64")]
#[inline]
fn terms_neon_order(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> (f64, f64) {
    let [f00, f01, f02, f10, f11, f12, f20, f21, f22] = *f;
    let fx = x1.y.mul_add(f01, x1.x.mul_add(f00, f02));
    let fy = x1.y.mul_add(f11, x1.x.mul_add(f10, f12));
    let fz = x1.y.mul_add(f21, x1.x.mul_add(f20, f22));
    let tx = x2.y.mul_add(f10, x2.x.mul_add(f00, f20));
    let ty = x2.y.mul_add(f11, x2.x.mul_add(f01, f21));
    let e = x2.y.mul_add(fy, x2.x.mul_add(fx, fz));
    let d = ty.mul_add(ty, tx.mul_add(tx, fy.mul_add(fy, fx * fx)));
    (e * e, d)
}

/// [`avx2_terms`] for one correspondence: the same fused multiply-adds in
/// the same order. Compiled with FMA so `mul_add` is one instruction; runs
/// only where the AVX2+FMA kernels do.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "fma")]
fn terms_avx2_order(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> (f64, f64) {
    let [f00, f01, f02, f10, f11, f12, f20, f21, f22] = *f;
    let fx = x1.x.mul_add(f00, x1.y.mul_add(f01, f02));
    let fy = x1.x.mul_add(f10, x1.y.mul_add(f11, f12));
    let fz = x1.x.mul_add(f20, x1.y.mul_add(f21, f22));
    let tx = x2.x.mul_add(f00, x2.y.mul_add(f10, f20));
    let ty = x2.x.mul_add(f01, x2.y.mul_add(f11, f21));
    let e = fx.mul_add(x2.x, fy.mul_add(x2.y, fz));
    let d = ty.mul_add(ty, tx.mul_add(tx, fy.mul_add(fy, fx * fx)));
    (e * e, d)
}

/// `(e², d)` without FMA, where no SIMD core runs.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn terms_unfused(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> (f64, f64) {
    let [f00, f01, f02, f10, f11, f12, f20, f21, f22] = *f;
    let fx = f00 * x1.x + f01 * x1.y + f02;
    let fy = f10 * x1.x + f11 * x1.y + f12;
    let fz = f20 * x1.x + f21 * x1.y + f22;
    let tx = f00 * x2.x + f10 * x2.y + f20;
    let ty = f01 * x2.x + f11 * x2.y + f21;
    let e = fx * x2.x + fy * x2.y + fz;
    (e * e, fx * fx + fy * fy + tx * tx + ty * ty)
}

/// The Sampson distance of one correspondence: the scalar reference for the
/// SIMD paths and the only scalar implementation.
///
/// Falls back to `e²` when the denominator is degenerate.
#[inline]
pub(crate) fn sampson(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> f64 {
    let (e_sq, d) = terms(f, x1, x2);
    guarded(e_sq, d)
}

/// Writes the Sampson distance of every correspondence into `out`.
///
/// Only the first `min(samples.len(), out.len())` entries are written.
pub(crate) fn residuals(f: &Coeffs, samples: &[Match2d2d], out: &mut [f64]) {
    let n = samples.len().min(out.len());
    residuals_range(f, Points::Aos(&samples[..n]), &mut out[..n]);
}

/// Counts correspondences with residual `< threshold` (strict), writing every
/// residual into `out`.
///
/// Before scoring and after every 128 correspondences, returns `None` once
/// the count plus the unscored remainder is `<= prune_at`, so `Some(count)`
/// implies `count > prune_at` (an empty `samples` gives `None`). Non-finite
/// residuals are never counted. Only the first `samples.len()` entries of
/// `out` are touched. Also `None`, with nothing written, if `out` is shorter
/// than `samples`; callers size `out` first.
pub(crate) fn count_below(
    f: &Coeffs,
    samples: &[Match2d2d],
    out: &mut [f64],
    threshold: f64,
    prune_at: usize,
) -> Option<usize> {
    let n = samples.len();
    if out.len() < n || n <= prune_at {
        return None;
    }
    let mut count = 0usize;
    let mut start = 0usize;
    while start < n {
        let end = (start + COUNT_CHUNK).min(n);
        residuals_range(f, Points::Aos(&samples[start..end]), &mut out[start..end]);
        count += out[start..end].iter().filter(|&&r| r < threshold).count();
        if count + (n - end) <= prune_at {
            return None;
        }
        start = end;
    }
    // Every chunk end checked `count + rest > prune_at`, and `n > prune_at`
    // means the loop ran.
    Some(count)
}

/// Marks inliers (residual `<= thresh_sq`, finite) in `mask` and returns
/// their count and residual sum, accumulated in index order.
///
/// Writes `true` or `false` for every correspondence; entries of `mask`
/// beyond `pts.len()` are untouched, and only `min(pts.len(), mask.len())`
/// correspondences are scored.
pub(crate) fn score_inclusive(
    f: &Coeffs,
    pts: Soa<'_>,
    thresh_sq: f64,
    mask: &mut [bool],
) -> (usize, f64) {
    let n = pts.len().min(mask.len());
    let mut count = 0usize;
    let mut sum = 0.0f64;
    score_range(
        f,
        Points::Soa(pts.slice(0, n)),
        inclusive_cutoff(thresh_sq),
        &mut mask[..n],
        &mut count,
        &mut sum,
    );
    (count, sum)
}

/// [`score_inclusive`] in 64-correspondence chunks, returning `None` once the
/// candidate provably cannot beat an incumbent with `best_count` inliers and
/// residual sum `best_sum` (more inliers wins; equal counts need a strictly
/// smaller sum).
///
/// A `Some` result equals [`score_inclusive`]'s, mask included. After `None`,
/// mask entries past the last scored chunk are unspecified.
pub(crate) fn score_inclusive_bounded(
    f: &Coeffs,
    pts: Soa<'_>,
    thresh_sq: f64,
    mask: &mut [bool],
    best_count: usize,
    best_sum: f64,
) -> Option<(usize, f64)> {
    let n = pts.len().min(mask.len());
    let cutoff = inclusive_cutoff(thresh_sq);
    // `possible` inliers with residual sum at least `sum` cannot win.
    let beaten = |possible: usize, sum: f64| {
        possible < best_count || (possible == best_count && sum >= best_sum)
    };
    // Checked before scoring too, so an empty or short candidate is pruned
    // even when no chunk runs.
    if beaten(n, 0.0) {
        return None;
    }
    let mut count = 0usize;
    let mut sum = 0.0f64;
    let mut start = 0usize;
    while start < n {
        let end = (start + BOUNDED_CHUNK).min(n);
        score_range(
            f,
            Points::Soa(pts.slice(start, end)),
            cutoff,
            &mut mask[start..end],
            &mut count,
            &mut sum,
        );
        if beaten(count + (n - end), sum) {
            return None;
        }
        start = end;
    }
    Some((count, sum))
}

/// Upper bound on the number of correspondences with residual `<= thresh`,
/// or `None` once the bound proves it cannot exceed `prune_at`.
///
/// The SIMD paths test `e² <= t'·d` with `t' = t·(1 + 8ε)` instead of
/// dividing, using the exact paths' `(e², d)` core, and always count
/// degenerate denominators; the scalar tail and non-SIMD targets count exact
/// residuals. Every exact inlier is therefore counted. For a NaN threshold
/// or one below `1e-280` (outside the rounding argument) the bound is the
/// trivial `Some(pts.len())`.
pub(crate) fn support_upper_bound(
    f: &Coeffs,
    pts: Points<'_>,
    thresh: f64,
    prune_at: usize,
) -> Option<usize> {
    let n = pts.len();
    if thresh.is_nan() || thresh < BOUND_MIN_THRESHOLD {
        return Some(n);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `raw` describes `n` live
    // correspondences and the kernel loads only complete lane groups below `n`.
    let (mut count, simd_end) = unsafe { neon_upper_bound(f, &pts.raw(), thresh, prune_at) }?;
    #[cfg(target_arch = "x86_64")]
    let (mut count, simd_end) = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; `raw` describes `n`
        // live correspondences and the kernel loads only complete lane groups.
        unsafe { avx2_upper_bound(f, &pts.raw(), thresh, prune_at) }?
    } else {
        (0, 0)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let (mut count, simd_end) = (0usize, 0usize);

    // Exact scalar counting for the tail (or everything without SIMD), with
    // the same pruning cadence.
    let mut start = simd_end;
    while start < n {
        let end = (start + BOUND_CHUNK).min(n);
        for i in start..end {
            let (x1, x2) = pts.pair(i);
            count += (sampson(f, x1, x2) <= thresh) as usize;
        }
        if count + (n - end) <= prune_at {
            return None;
        }
        start = end;
    }
    (count > prune_at).then_some(count)
}

/// Writes residuals for every correspondence of `pts` into `out`
/// (`out.len() == pts.len()`).
#[inline]
fn residuals_range(f: &Coeffs, pts: Points<'_>, out: &mut [f64]) {
    let n = pts.len().min(out.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `raw` describes `n` live
    // correspondences, `out` holds at least `n` entries, and the kernel
    // touches only complete lane groups below `n`.
    let start = unsafe { neon_residuals(f, &pts.raw(), n, out.as_mut_ptr()) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_residuals(f, &pts.raw(), n, out.as_mut_ptr()) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0usize;
    for (i, r) in out.iter_mut().enumerate().take(n).skip(start) {
        let (x1, x2) = pts.pair(i);
        *r = sampson(f, x1, x2);
    }
}

/// Inclusive scoring of every correspondence of `pts` against `cutoff`
/// (already passed through `inclusive_cutoff`), accumulating into
/// `count`/`sum` in index order (`mask.len() == pts.len()`).
#[inline]
fn score_range(
    f: &Coeffs,
    pts: Points<'_>,
    cutoff: f64,
    mask: &mut [bool],
    count: &mut usize,
    sum: &mut f64,
) {
    let n = pts.len().min(mask.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `raw` describes `n` live
    // correspondences, `mask` holds at least `n` entries, and the kernel
    // touches only complete lane groups below `n`.
    let start = unsafe { neon_score(f, &pts.raw(), n, cutoff, mask, count, sum) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_score(f, &pts.raw(), n, cutoff, mask, count, sum) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0usize;
    for (i, m) in mask.iter_mut().enumerate().take(n).skip(start) {
        let (x1, x2) = pts.pair(i);
        let r = sampson(f, x1, x2);
        let keep = r <= cutoff;
        *m = keep;
        if keep {
            *count += 1;
            *sum += r;
        }
    }
}

// ---------------------------------------------------------------------------
// NEON (aarch64): 2 lanes.
// ---------------------------------------------------------------------------

/// `(e², d)` for two correspondences. [`terms_neon_order`] repeats these
/// operations per correspondence; change both together.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn neon_terms(
    f: &[std::arch::aarch64::float64x2_t; 9],
    p: [std::arch::aarch64::float64x2_t; 4],
) -> (
    std::arch::aarch64::float64x2_t,
    std::arch::aarch64::float64x2_t,
) {
    use std::arch::aarch64::*;
    let [x1, y1, x2, y2] = p;
    let fx = vfmaq_f64(vfmaq_f64(f[2], x1, f[0]), y1, f[1]);
    let fy = vfmaq_f64(vfmaq_f64(f[5], x1, f[3]), y1, f[4]);
    let fz = vfmaq_f64(vfmaq_f64(f[8], x1, f[6]), y1, f[7]);
    let tx = vfmaq_f64(vfmaq_f64(f[6], x2, f[0]), y2, f[3]);
    let ty = vfmaq_f64(vfmaq_f64(f[7], x2, f[1]), y2, f[4]);
    let e = vfmaq_f64(vfmaq_f64(fz, x2, fx), y2, fy);
    let d = vfmaq_f64(
        vfmaq_f64(vfmaq_f64(vmulq_f64(fx, fx), fy, fy), tx, tx),
        ty,
        ty,
    );
    (vmulq_f64(e, e), d)
}

/// Guarded `e²/d` for two lanes.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn neon_guarded(
    e_sq: std::arch::aarch64::float64x2_t,
    d: std::arch::aarch64::float64x2_t,
) -> std::arch::aarch64::float64x2_t {
    use std::arch::aarch64::*;
    let ok = vcgtq_f64(d, vdupq_n_f64(DEGENERATE_EPS));
    let q = vdivq_f64(e_sq, vbslq_f64(ok, d, vdupq_n_f64(1.0)));
    vbslq_f64(ok, q, e_sq)
}

/// Residuals of the leading complete lane groups; returns where the scalar
/// tail starts.
///
/// # Safety
/// `p` describes at least `n` live correspondences and `out` points at `n`
/// writable f64.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_residuals(f: &Coeffs, p: &super::Raw, n: usize, out: *mut f64) -> usize {
    use std::arch::aarch64::*;
    let fv = super::neon::broadcast(f);
    let end = n - n % super::neon::LANES;
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences and output slots.
        unsafe {
            let (e_sq, d) = neon_terms(&fv, super::neon::load(p, i));
            vst1q_f64(out.add(i), neon_guarded(e_sq, d));
        }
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
    f: &Coeffs,
    p: &super::Raw,
    n: usize,
    cutoff: f64,
    mask: &mut [bool],
    count: &mut usize,
    sum: &mut f64,
) -> usize {
    use std::arch::aarch64::*;
    let fv = super::neon::broadcast(f);
    let end = n - n % super::neon::LANES;
    let mut buf = [0.0f64; 2];
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences; `buf` holds 2 lanes.
        unsafe {
            let (e_sq, d) = neon_terms(&fv, super::neon::load(p, i));
            vst1q_f64(buf.as_mut_ptr(), neon_guarded(e_sq, d));
        }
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

/// Upper bound over the leading complete lane groups. Returns
/// `(count so far, scalar tail start)`, or `None` once pruned.
///
/// # Safety
/// `p` describes at least `p.len` live correspondences.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_upper_bound(
    f: &Coeffs,
    p: &super::Raw,
    thresh: f64,
    prune_at: usize,
) -> Option<(usize, usize)> {
    use std::arch::aarch64::*;
    let fv = super::neon::broadcast(f);
    let bound = vdupq_n_f64(thresh * BOUND_SLACK);
    let eps = vdupq_n_f64(DEGENERATE_EPS);
    let n = p.len;
    let end = n - n % super::neon::LANES;
    // A true comparison is all ones, i.e. -1 as an integer.
    let mut possible = vdupq_n_u64(0);
    let mut i = 0;
    let mut next_check = BOUND_CHUNK.min(end);
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences.
        let (e_sq, d) = unsafe { neon_terms(&fv, super::neon::load(p, i)) };
        let inside = vcleq_f64(e_sq, vmulq_f64(bound, d));
        // `!(d > eps)` also catches NaN denominators.
        let degenerate = vmvnq_u32(vreinterpretq_u32_u64(vcgtq_f64(d, eps)));
        possible = vsubq_u64(
            possible,
            vorrq_u64(inside, vreinterpretq_u64_u32(degenerate)),
        );
        i += super::neon::LANES;
        if i == next_check {
            if vaddvq_u64(possible) as usize + (n - i) <= prune_at {
                return None;
            }
            next_check = (i + BOUND_CHUNK).min(end);
        }
    }
    Some((vaddvq_u64(possible) as usize, end))
}

// ---------------------------------------------------------------------------
// AVX2 + FMA (x86_64): 4 lanes.
// ---------------------------------------------------------------------------

/// `(e², d)` for four correspondences. [`terms_avx2_order`] repeats these
/// operations per correspondence; change both together.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn avx2_terms(
    f: &[std::arch::x86_64::__m256d; 9],
    p: [std::arch::x86_64::__m256d; 4],
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    let [x1, y1, x2, y2] = p;
    let fx = _mm256_fmadd_pd(x1, f[0], _mm256_fmadd_pd(y1, f[1], f[2]));
    let fy = _mm256_fmadd_pd(x1, f[3], _mm256_fmadd_pd(y1, f[4], f[5]));
    let fz = _mm256_fmadd_pd(x1, f[6], _mm256_fmadd_pd(y1, f[7], f[8]));
    let tx = _mm256_fmadd_pd(x2, f[0], _mm256_fmadd_pd(y2, f[3], f[6]));
    let ty = _mm256_fmadd_pd(x2, f[1], _mm256_fmadd_pd(y2, f[4], f[7]));
    let e = _mm256_fmadd_pd(fx, x2, _mm256_fmadd_pd(fy, y2, fz));
    let d = _mm256_fmadd_pd(
        ty,
        ty,
        _mm256_fmadd_pd(tx, tx, _mm256_fmadd_pd(fy, fy, _mm256_mul_pd(fx, fx))),
    );
    (_mm256_mul_pd(e, e), d)
}

/// Guarded `e²/d` for four lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn avx2_guarded(
    e_sq: std::arch::x86_64::__m256d,
    d: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let ok = _mm256_cmp_pd::<_CMP_GT_OQ>(d, _mm256_set1_pd(DEGENERATE_EPS));
    let q = _mm256_div_pd(e_sq, _mm256_blendv_pd(_mm256_set1_pd(1.0), d, ok));
    _mm256_blendv_pd(e_sq, q, ok)
}

/// AVX2 version of [`neon_residuals`].
///
/// # Safety
/// AVX2 and FMA are available; otherwise as [`neon_residuals`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_residuals(f: &Coeffs, p: &super::Raw, n: usize, out: *mut f64) -> usize {
    use std::arch::x86_64::*;
    let fv = super::avx2::broadcast(f);
    let end = n - n % super::avx2::LANES;
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences and output slots.
        unsafe {
            let (e_sq, d) = avx2_terms(&fv, super::avx2::load(p, i));
            _mm256_storeu_pd(out.add(i), avx2_guarded(e_sq, d));
        }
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
    f: &Coeffs,
    p: &super::Raw,
    n: usize,
    cutoff: f64,
    mask: &mut [bool],
    count: &mut usize,
    sum: &mut f64,
) -> usize {
    use std::arch::x86_64::*;
    let fv = super::avx2::broadcast(f);
    let end = n - n % super::avx2::LANES;
    let mut buf = [0.0f64; 4];
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences; `buf` holds 4 lanes.
        unsafe {
            let (e_sq, d) = avx2_terms(&fv, super::avx2::load(p, i));
            _mm256_storeu_pd(buf.as_mut_ptr(), avx2_guarded(e_sq, d));
        }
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

/// AVX2 version of [`neon_upper_bound`].
///
/// # Safety
/// AVX2 and FMA are available; otherwise as [`neon_upper_bound`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_upper_bound(
    f: &Coeffs,
    p: &super::Raw,
    thresh: f64,
    prune_at: usize,
) -> Option<(usize, usize)> {
    use std::arch::x86_64::*;
    let fv = super::avx2::broadcast(f);
    let bound = _mm256_set1_pd(thresh * BOUND_SLACK);
    let eps = _mm256_set1_pd(DEGENERATE_EPS);
    let n = p.len;
    let end = n - n % super::avx2::LANES;
    // A true comparison is all ones, i.e. -1 as an integer.
    let mut possible = _mm256_setzero_si256();
    let mut i = 0;
    let mut next_check = BOUND_CHUNK.min(end);
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences.
        let (e_sq, d) = unsafe { avx2_terms(&fv, super::avx2::load(p, i)) };
        let inside = _mm256_cmp_pd::<_CMP_LE_OQ>(e_sq, _mm256_mul_pd(bound, d));
        // `!(d > eps)` also catches NaN denominators.
        let degenerate = _mm256_cmp_pd::<_CMP_NGT_UQ>(d, eps);
        possible = _mm256_sub_epi64(
            possible,
            _mm256_castpd_si256(_mm256_or_pd(inside, degenerate)),
        );
        i += super::avx2::LANES;
        if i == next_check {
            if super::avx2::sum_epi64(possible) + (n - i) <= prune_at {
                return None;
            }
            next_check = (i + BOUND_CHUNK).min(end);
        }
    }
    Some((super::avx2::sum_epi64(possible), end))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ransac::residuals::split_xy;

    /// xorshift64, so the tests need no RNG dependency.
    pub(crate) struct Lcg(pub(crate) u64);
    impl Lcg {
        pub(crate) fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A rank-2 F (K⁻ᵀ [t]× R K⁻¹ for a small motion) and correspondences of
    /// which roughly half satisfy it up to sub-pixel noise.
    pub(crate) fn scene(n: usize, seed: u64) -> (Coeffs, Vec<Match2d2d>) {
        // F for K = diag(500, 500, 1) with c = (320, 240), R = Rz(2°), t = (1, 0.1, 0).
        let f: Coeffs = [
            -3.4e-8, -4.0e-7, 1.0e-4, 4.0e-6, 1.4e-7, -2.1e-3, -1.0e-3, 1.9e-3, 0.3,
        ];
        let mut rng = Lcg(seed | 1);
        let matches = (0..n)
            .map(|_| {
                let x1 = Vec2F64::new(rng.next() * 640.0, rng.next() * 480.0);
                let x2 = if rng.next() < 0.5 {
                    // Project x1 onto its epipolar line l = F x1 and jitter it.
                    let l = [
                        f[0] * x1.x + f[1] * x1.y + f[2],
                        f[3] * x1.x + f[4] * x1.y + f[5],
                        f[6] * x1.x + f[7] * x1.y + f[8],
                    ];
                    let x = rng.next() * 640.0;
                    let y = if l[1].abs() > 1e-12 {
                        -(l[0] * x + l[2]) / l[1]
                    } else {
                        rng.next() * 480.0
                    };
                    Vec2F64::new(x + rng.next() - 0.5, y + rng.next() - 0.5)
                } else {
                    Vec2F64::new(rng.next() * 640.0, rng.next() * 480.0)
                };
                Match2d2d::new(x1, x2)
            })
            .collect();
        (f, matches)
    }

    pub(crate) fn soa_of(m: &[Match2d2d]) -> [Vec<f64>; 4] {
        let x1: Vec<Vec2F64> = m.iter().map(|m| m.x1).collect();
        let x2: Vec<Vec2F64> = m.iter().map(|m| m.x2).collect();
        let (a, b) = split_xy(&x1);
        let (c, d) = split_xy(&x2);
        [a, b, c, d]
    }

    fn close(a: f64, b: f64) -> bool {
        a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-300)
    }

    /// Fused and unfused arithmetic differ by rounding, which `e = x2ᵀFx1`
    /// amplifies relative to tiny residuals; compare distances (√ of the
    /// squared residual) to 1e-9 px instead.
    pub(crate) fn close_px(a: f64, b: f64) -> bool {
        a == b || (a.sqrt() - b.sqrt()).abs() <= 1e-9 * (1.0 + a.sqrt().max(b.sqrt()))
    }

    fn textbook(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> f64 {
        let fx = [
            f[0] * x1.x + f[1] * x1.y + f[2],
            f[3] * x1.x + f[4] * x1.y + f[5],
            f[6] * x1.x + f[7] * x1.y + f[8],
        ];
        let ftx = [
            f[0] * x2.x + f[3] * x2.y + f[6],
            f[1] * x2.x + f[4] * x2.y + f[7],
        ];
        let e = x2.x * fx[0] + x2.y * fx[1] + fx[2];
        let d = fx[0] * fx[0] + fx[1] * fx[1] + ftx[0] * ftx[0] + ftx[1] * ftx[1];
        if d > 1e-12 {
            e * e / d
        } else {
            e * e
        }
    }

    #[test]
    fn pointwise_matches_the_textbook_formula() {
        let (f, m) = scene(500, 1);
        // The scalar code is fused where a SIMD core is, the textbook formula
        // is not: compare distances.
        for s in &m {
            assert!(close_px(sampson(&f, s.x1, s.x2), textbook(&f, s.x1, s.x2)));
        }
        // d ≤ 1e-12: the epipole of a pure-translation F maps to e².
        let zero_d: Coeffs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let r = sampson(&zero_d, Vec2F64::new(3.0, 4.0), Vec2F64::new(5.0, 6.0));
        assert_eq!(r, 4.0);
    }

    /// The scalar code rounds as the active SIMD core does, so batch and
    /// pointwise residuals are bit-identical.
    #[test]
    fn simd_matches_pointwise_on_random_scenes() {
        let (f, m) = scene(1500, 2);
        let mut out = vec![0.0; m.len()];
        residuals(&f, &m, &mut out);
        for (s, r) in m.iter().zip(&out) {
            assert_eq!(r.to_bits(), sampson(&f, s.x1, s.x2).to_bits(), "{r}");
        }
    }

    #[test]
    fn residuals_matches_pointwise_for_every_short_length() {
        let (f, m) = scene(9, 3);
        for n in 0..=9 {
            let mut out = vec![-1.0; n];
            residuals(&f, &m[..n], &mut out);
            for (s, r) in m[..n].iter().zip(&out) {
                assert_eq!(r.to_bits(), sampson(&f, s.x1, s.x2).to_bits(), "n = {n}");
            }
        }
    }

    /// `d` in plain arithmetic, the rounding the scalar code used to have.
    fn unfused_d(f: &Coeffs, x1: Vec2F64, x2: Vec2F64) -> f64 {
        let fx = f[0] * x1.x + f[1] * x1.y + f[2];
        let fy = f[3] * x1.x + f[4] * x1.y + f[5];
        let tx = f[0] * x2.x + f[3] * x2.y + f[6];
        let ty = f[1] * x2.x + f[4] * x2.y + f[7];
        fx * fx + fy * fy + tx * tx + ty * ty
    }

    /// Scores `s` in every lane position and in the scalar tail (n = 1..=9)
    /// through every epilogue and checks each against the pointwise
    /// residual, at the threshold 1.
    fn assert_classified_alike(f: &Coeffs, s: Match2d2d) {
        let expect = sampson(f, s.x1, s.x2);
        for n in 1..=9 {
            let m = vec![s; n];
            let mut out = vec![-1.0; n];
            residuals(f, &m, &mut out);
            assert!(
                out.iter().all(|r| r.to_bits() == expect.to_bits()),
                "n = {n}: batch {out:?}, pointwise {expect}"
            );
            let strict = count_below(f, &m, &mut out, 1.0, 0);
            assert_eq!(strict, (expect < 1.0).then_some(n), "n = {n}");
            let [a, b, c, d] = soa_of(&m);
            let mut mask = vec![expect > 1.0; n];
            let (count, _) = score_inclusive(f, Soa::new(&a, &b, &c, &d), 1.0, &mut mask);
            assert_eq!(count, if expect <= 1.0 { n } else { 0 }, "n = {n}");
            assert!(mask.iter().all(|&k| k == (expect <= 1.0)), "n = {n}");
        }
    }

    #[test]
    fn d_guard_classifies_alike_in_lanes_tail_and_pointwise() {
        // An F of small norm puts d within rounding of 1e-12 hundreds of
        // pixels from both epipoles (at the origin): unfused,
        // d = 1.0000000000000002e-12 passes the guard and the match is an
        // outlier (1.4e5); with either SIMD core's FMAs, d = 1e-12 fails it
        // and the residual is e² = 1.4e-7.
        let f: Coeffs = [
            4.765462489025842e-10,
            0.0,
            0.0,
            0.0,
            4.009195049961068e-10,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let s = Match2d2d::new(
            Vec2F64::new(-786.5259562683295, 350.32242457423763),
            Vec2F64::new(1529.9160033274306, 1384.789673713251),
        );
        assert_classified_alike(&f, s);

        // Scene matches under scene F rescaled so that d is within a few ulps
        // of 1e-12: fused and unfused d fall on opposite sides of the cutoff
        // for some of them.
        #[cfg(target_arch = "x86_64")]
        let fused = crate::ransac::residuals::x86_simd();
        #[cfg(not(target_arch = "x86_64"))]
        let fused = cfg!(target_arch = "aarch64");
        let (f0, m) = scene(64, 13);
        let mut flips = 0;
        for s in &m {
            let d0 = unfused_d(&f0, s.x1, s.x2);
            let scale = (DEGENERATE_EPS / d0).sqrt();
            for k in -4..=4 {
                let ks = scale * (1.0 + f64::from(k) * f64::EPSILON);
                let fk = f0.map(|v| v * ks);
                assert_classified_alike(&fk, *s);
                let (_, d) = terms(&fk, s.x1, s.x2);
                flips += usize::from(
                    (d > DEGENERATE_EPS) != (unfused_d(&fk, s.x1, s.x2) > DEGENERATE_EPS),
                );
            }
        }
        if fused {
            assert!(
                flips > 0,
                "no case straddles the cutoff; the test lost its point"
            );
        }
    }

    #[test]
    fn aos_and_soa_loads_give_the_same_residuals() {
        let (f, m) = scene(257, 4);
        let [a, b, c, d] = soa_of(&m);
        let mut out = vec![0.0; m.len()];
        residuals(&f, &m, &mut out);
        let mut mask = vec![false; m.len()];
        let (count, sum) = score_inclusive(&f, Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
        let mut expect = 0.0;
        for (r, &keep) in out.iter().zip(&mask) {
            assert_eq!(keep, *r <= 4.0);
            if keep {
                expect += r;
            }
        }
        assert_eq!(count, mask.iter().filter(|&&k| k).count());
        assert!(close(sum, expect));
    }

    #[test]
    fn count_below_is_strict_and_prunes_only_losers() {
        let (f, m) = scene(700, 5);
        let mut out = vec![0.0; m.len()];
        residuals(&f, &m, &mut out);
        // Put the threshold exactly on one residual: strict `<` excludes it.
        let t = out[17];
        let exact = out.iter().filter(|&&r| r < t).count();
        let mut scratch = vec![0.0; m.len()];
        assert_eq!(count_below(&f, &m, &mut scratch, t, 0), Some(exact));
        assert!(exact > 0);
        assert_eq!(count_below(&f, &m, &mut scratch, t, exact - 1), Some(exact));
        assert_eq!(count_below(&f, &m, &mut scratch, t, exact), None);
    }

    #[test]
    fn score_inclusive_is_inclusive_and_writes_false() {
        let (f, m) = scene(300, 6);
        let [a, b, c, d] = soa_of(&m);
        let pts = Soa::new(&a, &b, &c, &d);
        let t = sampson(&f, m[11].x1, m[11].x2);
        let mut mask = vec![true; m.len()];
        let (count, _) = score_inclusive(&f, pts, t, &mut mask);
        let mut out = vec![0.0; m.len()];
        residuals(&f, &m, &mut out);
        let expect: Vec<bool> = out.iter().map(|&r| r <= t).collect();
        assert_eq!(mask, expect);
        assert_eq!(count, expect.iter().filter(|&&k| k).count());
    }

    #[test]
    fn bounded_equals_full_when_not_pruned() {
        let (f, m) = scene(1000, 7);
        let [a, b, c, d] = soa_of(&m);
        let pts = Soa::new(&a, &b, &c, &d);
        let mut full = vec![false; m.len()];
        let (count, sum) = score_inclusive(&f, pts, 4.0, &mut full);
        let mut bounded = vec![false; m.len()];
        let r = score_inclusive_bounded(&f, pts, 4.0, &mut bounded, count, sum * 2.0);
        assert_eq!(r, Some((count, sum)));
        assert_eq!(full, bounded);
        // Equal count and an equal-or-smaller incumbent sum is pruned.
        assert_eq!(
            score_inclusive_bounded(&f, pts, 4.0, &mut bounded, count, sum),
            None
        );
        assert_eq!(
            score_inclusive_bounded(&f, pts, 4.0, &mut bounded, count + 1, f64::MAX),
            None
        );
    }

    #[test]
    fn epilogues_touch_only_the_scored_prefix() {
        let (f, m) = scene(37, 8);
        let mut out = vec![-7.0; 50];
        residuals(&f, &m, &mut out);
        assert!(out[37..].iter().all(|&r| r == -7.0));
        let mut out = vec![-7.0; 50];
        let _ = count_below(&f, &m, &mut out, 4.0, 0);
        assert!(out[37..].iter().all(|&r| r == -7.0));
        let [a, b, c, d] = soa_of(&m);
        let mut mask = vec![true; 50];
        let _ = score_inclusive(&f, Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
        assert!(mask[37..].iter().all(|&k| k));
    }

    #[test]
    fn empty_or_short_candidates_are_pruned_before_scoring() {
        let (f, m) = scene(10, 12);
        let mut out = vec![-7.0; 10];
        assert_eq!(count_below(&f, &[], &mut out, 4.0, 0), None);
        assert_eq!(count_below(&f, &m, &mut out, 4.0, 10), None);
        assert!(out.iter().all(|&r| r == -7.0));

        let e: [f64; 0] = [];
        let empty = Soa::new(&e, &e, &e, &e);
        let bounded =
            |best_count| score_inclusive_bounded(&f, empty, 4.0, &mut [], best_count, 1.0);
        assert_eq!(bounded(1), None);
        assert_eq!(bounded(0), Some((0, 0.0)));

        let [a, b, c, d] = soa_of(&m);
        let mut mask = vec![true; 10];
        let pts = Soa::new(&a, &b, &c, &d);
        assert_eq!(
            score_inclusive_bounded(&f, pts, 4.0, &mut mask, 11, f64::MAX),
            None
        );
        assert!(mask.iter().all(|&k| k), "no chunk should have been scored");
    }

    #[test]
    fn non_finite_residuals_are_never_inliers() {
        let (f, mut m) = scene(40, 9);
        m[3].x2.x = f64::NAN;
        m[10].x1.y = f64::INFINITY;
        m[21].x2.y = f64::NEG_INFINITY;
        let [a, b, c, d] = soa_of(&m);
        let pts = Soa::new(&a, &b, &c, &d);
        for t in [4.0, f64::MAX, f64::INFINITY] {
            let mut mask = vec![false; m.len()];
            let (count, sum) = score_inclusive(&f, pts, t, &mut mask);
            assert!(!mask[3] && !mask[10] && !mask[21], "t = {t}");
            assert!(sum.is_finite());
            let bounded = score_inclusive_bounded(&f, pts, t, &mut mask, 0, f64::MAX);
            assert_eq!(bounded, Some((count, sum)));
            let mut out = vec![0.0; m.len()];
            let strict = count_below(&f, &m, &mut out, t, 0).unwrap_or(0);
            let finite_below = out.iter().filter(|r| r.is_finite() && **r < t).count();
            assert_eq!(strict, finite_below);
        }
    }

    #[test]
    fn upper_bound_never_undercounts() {
        let mut rng = Lcg(99);
        for k in 0..200 {
            let (f0, m) = scene(1000, 100 + k);
            let f = f0.map(|v| v * (1.0 + 0.2 * (rng.next() - 0.5)));
            let [a, b, c, d] = soa_of(&m);
            let pts = Soa::new(&a, &b, &c, &d);
            let mut mask = vec![false; m.len()];
            let (exact, _) = score_inclusive(&f, pts, 4.0, &mut mask);
            for p in [Points::Aos(&m), Points::Soa(pts)] {
                match support_upper_bound(&f, p, 4.0, 0) {
                    Some(bound) => assert!(bound >= exact, "{bound} < {exact}"),
                    None => assert_eq!(exact, 0),
                }
                if exact > 0 {
                    assert!(support_upper_bound(&f, p, 4.0, exact - 1).is_some());
                }
            }
        }
    }

    #[test]
    fn upper_bound_is_trivial_outside_its_range() {
        let (f, m) = scene(100, 11);
        for t in [f64::NAN, 0.0, 1e-300] {
            assert_eq!(
                support_upper_bound(&f, Points::Aos(&m), t, 99),
                Some(100),
                "t = {t}"
            );
        }
        // +∞ admits every finite residual; the bound must not prune.
        assert!(support_upper_bound(&f, Points::Aos(&m), f64::INFINITY, 50).is_some());
    }
}
