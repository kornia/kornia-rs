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

use super::{inclusive_cutoff, Coeffs, Soa, DEGENERATE_EPS};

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
    let mut count = 0;
    let mut sum = 0.0;
    score_range(
        h,
        pts,
        inclusive_cutoff(thresh_sq),
        mask,
        &mut count,
        &mut sum,
    );
    (count, sum)
}

/// [`score_inclusive`] in SIMD-aligned chunks, returning `None` once the candidate
/// provably cannot beat an incumbent with `best_count` inliers and residual
/// sum `best_sum`.
///
/// A `Some` result equals [`score_inclusive`]'s, mask included. After `None`,
/// mask entries are unspecified. Where a count-only kernel runs (NEON, or
/// AVX2+FMA) and [`counts_first`] holds for the incumbent, candidates are first
/// only counted (see `score_two_pass`), so a losing one skips the serial
/// residual sum and the mask writes.
pub(crate) fn score_inclusive_bounded(
    h: &Coeffs,
    pts: Soa<'_>,
    thresh_sq: f64,
    mask: &mut [bool],
    best_count: usize,
    best_sum: f64,
) -> Option<(usize, f64)> {
    let n = pts.len().min(mask.len());
    let cutoff = inclusive_cutoff(thresh_sq);
    // The count-only kernels (`neon_count`, `avx2_count`) run wherever the
    // SIMD kernels do. Without them, counting with the full kernel would score
    // every winner twice.
    if !counts_first(best_count, n) || !super::has_simd_kernels() {
        return super::score_bounded(n, best_count, best_sum, |start, end, count, sum| {
            score_range(
                h,
                pts.slice(start, end),
                cutoff,
                &mut mask[start..end],
                count,
                sum,
            );
        });
    }
    super::score_two_pass(
        n,
        best_count,
        best_sum,
        |start, end, count| count_range(h, pts.slice(start, end), cutoff, count),
        || {
            let (mut count, mut sum) = (0, 0.0);
            score_range(
                h,
                pts.slice(0, n),
                cutoff,
                &mut mask[..n],
                &mut count,
                &mut sum,
            );
            (count, sum)
        },
    )
}

/// Largest share of the `n` matches, as `NUM / DEN`, an incumbent may hold for
/// [`score_inclusive_bounded`] to count first.
///
/// Chosen on the 145 HPatchesSeq test pairs on an Apple M1 (#1725), the only
/// data it was tuned on. With the no-incumbent rule, 3/5 measured about the
/// same as 3/4, and 9/10 left more of the cost above 80 % inliers (1.026x of
/// one pass against 1.003x).
const COUNT_FIRST_MAX_SHARE: (usize, usize) = (3, 4);

/// Whether [`score_inclusive_bounded`] counts a candidate's inliers before
/// scoring it, against an incumbent with `best_count` of `n` inliers.
///
/// Counting first pays off only when most candidates fall short of the
/// incumbent's count: each one that reaches it is counted and then scored in
/// full. With no incumbent (`best_count == 0`) every candidate reaches it, and
/// against an incumbent above [`COUNT_FIRST_MAX_SHARE`] of the matches too many
/// do. Both are scored in one pass. On real HPatchesSeq pairs above 80 %
/// inliers this cut the two passes' cost from 1.045x to 1.012x of one pass on
/// an Apple M1, keeping the 0.91x below 60 % inliers (#1725).
#[inline]
fn counts_first(best_count: usize, n: usize) -> bool {
    let (num, den) = COUNT_FIRST_MAX_SHARE;
    best_count > 0 && best_count * den <= n * num
}

/// [`score_range`]'s inlier count of `pts`, without the residual sum or the
/// mask.
#[inline]
fn count_range(h: &Coeffs, pts: Soa<'_>, cutoff: f64, count: &mut usize) {
    let n = pts.len();
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; `raw` describes `n` live
    // correspondences, and the kernel touches only complete lane groups
    // below `n`.
    let start = unsafe { neon_count(h, &pts.raw(), n, cutoff, count) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_count(h, &pts.raw(), n, cutoff, count) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0;
    for i in start..n {
        let (x1, x2) = pts.pair(i);
        *count += usize::from(transfer(h, x1, x2) <= cutoff);
    }
}

/// [`neon_score`]'s inlier count, without the residual sum or the mask:
/// returns where the scalar tail starts.
///
/// # Safety
/// `p` describes at least `n` live correspondences.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_count(
    h: &Coeffs,
    p: &super::Raw,
    n: usize,
    cutoff: f64,
    count: &mut usize,
) -> usize {
    use std::arch::aarch64::*;
    let hv = super::neon::broadcast(h);
    let cut = vdupq_n_f64(cutoff);
    let end = n - n % super::neon::LANES;
    // A true comparison is all ones, i.e. -1 as an integer.
    let mut inliers = vdupq_n_u64(0);
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences.
        let r = neon_transfer::<false>(&hv, unsafe { super::neon::load(p, i) });
        // Ordered, as `r <= cutoff`: false for NaN.
        inliers = vsubq_u64(inliers, vcleq_f64(r, cut));
        i += super::neon::LANES;
    }
    *count += vaddvq_u64(inliers) as usize;
    end
}

/// Inclusive scoring of every correspondence against `cutoff`, accumulating
/// into `count` and `sum` in index order, without a branch per
/// correspondence.
#[inline]
fn score_range(
    h: &Coeffs,
    pts: Soa<'_>,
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
    let start = unsafe { neon_score(h, &pts.raw(), n, cutoff, mask, count, sum) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_score(h, &pts.raw(), n, cutoff, mask, count, sum) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0usize;
    for (i, m) in mask.iter_mut().enumerate().take(n).skip(start) {
        let (x1, x2) = pts.pair(i);
        let r = transfer(h, x1, x2);
        let keep = r <= cutoff;
        *m = keep;
        *count += usize::from(keep);
        *sum += super::kept_residual(r, keep);
    }
}

/// [`score_range`] with the per-lane branches it had before its epilogues
/// became branch-free: the reference its outputs must equal bit for bit.
#[cfg(test)]
pub(super) fn score_range_reference(
    h: &Coeffs,
    pts: Soa<'_>,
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
    let start = unsafe { neon_score_reference(h, &pts.raw(), n, cutoff, mask, count, sum) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime; same bounds as above.
        unsafe { avx2_score_reference(h, &pts.raw(), n, cutoff, mask, count, sum) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0usize;
    for (i, m) in mask.iter_mut().enumerate().take(n).skip(start) {
        let (x1, x2) = pts.pair(i);
        let r = transfer(h, x1, x2);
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

/// Transfer error of two correspondences, `+∞` where `w` is degenerate.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn neon_transfer<const SCALAR_ORDER: bool>(
    h: &[std::arch::aarch64::float64x2_t; 9],
    p: [std::arch::aarch64::float64x2_t; 4],
) -> std::arch::aarch64::float64x2_t {
    use std::arch::aarch64::*;
    let [x1, y1, x2, y2] = p;
    let (mx, my) = if SCALAR_ORDER {
        (
            vaddq_f64(vaddq_f64(vmulq_f64(h[0], x1), vmulq_f64(h[1], y1)), h[2]),
            vaddq_f64(vaddq_f64(vmulq_f64(h[3], x1), vmulq_f64(h[4], y1)), h[5]),
        )
    } else {
        (
            vfmaq_f64(vfmaq_f64(h[2], x1, h[0]), y1, h[1]),
            vfmaq_f64(vfmaq_f64(h[5], x1, h[3]), y1, h[4]),
        )
    };
    // Rounded as in `homogeneous_w`: the guard below must decide as it does
    // in the scalar code.
    let w = vfmaq_f64(vfmaq_f64(h[8], x1, h[6]), y1, h[7]);
    let one = vdupq_n_f64(1.0);
    let ok = vcgtq_f64(vabsq_f64(w), vdupq_n_f64(DEGENERATE_EPS));
    let iw = vdivq_f64(one, vbslq_f64(ok, w, one));
    let dd = if SCALAR_ORDER {
        // Refinement used the scalar residual. Preserve its rounding at the cutoff.
        let dx = vsubq_f64(vmulq_f64(mx, iw), x2);
        let dy = vsubq_f64(vmulq_f64(my, iw), y2);
        vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy))
    } else {
        // x2 − mx·iw: the sign flip is harmless, the terms are squared.
        let dx = vfmsq_f64(x2, mx, iw);
        let dy = vfmsq_f64(y2, my, iw);
        vfmaq_f64(vmulq_f64(dx, dx), dy, dy)
    };
    vbslq_f64(ok, dd, vdupq_n_f64(f64::INFINITY))
}

/// Append the indices `i` with `transfer(h, x1_i, x2_i) * inv <= bound`, in
/// input order: the scalar refinement predicate, evaluated on SIMD lanes where
/// the target has them. `inv` and `bound` are finite.
pub(crate) fn collect_near(h: &Coeffs, pts: Soa<'_>, inv: f64, bound: f64, out: &mut Vec<usize>) {
    debug_assert!(inv.is_finite() && bound.is_finite());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    let start = unsafe { neon_collect_near(h, pts, inv, bound, out) };
    #[cfg(target_arch = "x86_64")]
    let start = if super::x86_simd() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe { avx2_collect_near(h, pts, inv, bound, out) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let start = 0;
    for i in start..pts.len() {
        let (a, b) = pts.pair(i);
        if transfer(h, a, b) * inv <= bound {
            out.push(i);
        }
    }
}

/// [`collect_near`] over the leading complete lane groups; returns where the
/// scalar tail starts.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn neon_collect_near(
    h: &Coeffs,
    pts: Soa<'_>,
    inv: f64,
    bound: f64,
    out: &mut Vec<usize>,
) -> usize {
    use std::arch::aarch64::*;
    let hv = super::neon::broadcast(h);
    let raw = pts.raw();
    let scale = vdupq_n_f64(inv);
    let cutoff = vdupq_n_f64(bound);
    let mut i = 0;
    while i + 2 <= pts.len() {
        // SAFETY: two complete correspondences remain in all coordinate slices.
        let points = unsafe { super::neon::load(&raw, i) };
        let keep = vcleq_f64(vmulq_f64(neon_transfer::<true>(&hv, points), scale), cutoff);
        if vgetq_lane_u64::<0>(keep) != 0 {
            out.push(i);
        }
        if vgetq_lane_u64::<1>(keep) != 0 {
            out.push(i + 1);
        }
        i += 2;
    }
    i
}

/// Inclusive scoring of the leading complete lane groups, without a branch
/// per lane; returns where the scalar tail starts.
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
    let cut = vdupq_n_f64(cutoff);
    let end = n - n % super::neon::LANES;
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 2 <= end <= n` correspondences.
        let r = neon_transfer::<false>(&hv, unsafe { super::neon::load(p, i) });
        // Ordered, as `r <= cutoff`: false for NaN.
        let keep = vcleq_f64(r, cut);
        let flags = super::neon::epilogue(r, keep, count, sum);
        mask[i..i + super::neon::LANES].copy_from_slice(&flags);
        i += super::neon::LANES;
    }
    end
}

/// [`neon_score`] with per-lane branches, for [`score_range_reference`].
///
/// # Safety
/// `p` describes at least `n` live correspondences and `mask.len() >= n`.
#[cfg(all(test, target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn neon_score_reference(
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
                neon_transfer::<false>(&hv, super::neon::load(p, i)),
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
/// With `SCALAR_ORDER`, every lane rounds as [`transfer`] does.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn avx2_transfer<const SCALAR_ORDER: bool>(
    h: &[std::arch::x86_64::__m256d; 9],
    p: [std::arch::x86_64::__m256d; 4],
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let [x1, y1, x2, y2] = p;
    // `(a·x + b·y) + c`, unfused, as `transfer` evaluates it.
    let unfused =
        |a, b, c| _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a, x1), _mm256_mul_pd(b, y1)), c);
    let (mx, my) = if SCALAR_ORDER {
        (unfused(h[0], h[1], h[2]), unfused(h[3], h[4], h[5]))
    } else {
        (
            _mm256_fmadd_pd(x1, h[0], _mm256_fmadd_pd(y1, h[1], h[2])),
            _mm256_fmadd_pd(x1, h[3], _mm256_fmadd_pd(y1, h[4], h[5])),
        )
    };
    // Unfused, as in `homogeneous_w`: the guard below must decide as it does
    // in the scalar code, which cannot assume FMA.
    let w = unfused(h[6], h[7], h[8]);
    let one = _mm256_set1_pd(1.0);
    let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), w);
    let ok = _mm256_cmp_pd::<_CMP_GT_OQ>(abs, _mm256_set1_pd(DEGENERATE_EPS));
    let iw = _mm256_div_pd(one, _mm256_blendv_pd(one, w, ok));
    let dd = if SCALAR_ORDER {
        // Refinement used the scalar residual. Preserve its rounding at the cutoff.
        let dx = _mm256_sub_pd(_mm256_mul_pd(mx, iw), x2);
        let dy = _mm256_sub_pd(_mm256_mul_pd(my, iw), y2);
        _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy))
    } else {
        let dx = _mm256_fmsub_pd(mx, iw, x2);
        let dy = _mm256_fmsub_pd(my, iw, y2);
        _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
    };
    _mm256_blendv_pd(_mm256_set1_pd(f64::INFINITY), dd, ok)
}

/// AVX2 version of [`neon_collect_near`].
///
/// # Safety
/// AVX2 and FMA are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_collect_near(
    h: &Coeffs,
    pts: Soa<'_>,
    inv: f64,
    bound: f64,
    out: &mut Vec<usize>,
) -> usize {
    use std::arch::x86_64::*;
    let hv = super::avx2::broadcast(h);
    let raw = pts.raw();
    let scale = _mm256_set1_pd(inv);
    let cutoff = _mm256_set1_pd(bound);
    let mut i = 0;
    while i + super::avx2::LANES <= pts.len() {
        // SAFETY: AVX2 and FMA are available (caller), and four complete
        // correspondences remain in all coordinate slices.
        let points = unsafe { super::avx2::load(&raw, i) };
        let scaled = _mm256_mul_pd(avx2_transfer::<true>(&hv, points), scale);
        // Ordered: a NaN residual is never kept.
        let keep = _mm256_cmp_pd::<_CMP_LE_OQ>(scaled, cutoff);
        let mut bits = _mm256_movemask_pd(keep) as u32;
        while bits != 0 {
            out.push(i + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
        i += super::avx2::LANES;
    }
    i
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
    let cut = _mm256_set1_pd(cutoff);
    let end = n - n % super::avx2::LANES;
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences.
        let r = avx2_transfer::<false>(&hv, unsafe { super::avx2::load(p, i) });
        // Ordered, as `r <= cutoff`: false for NaN.
        let keep = _mm256_cmp_pd::<_CMP_LE_OQ>(r, cut);
        let flags = super::avx2::epilogue(r, keep, count, sum);
        mask[i..i + super::avx2::LANES].copy_from_slice(&flags);
        i += super::avx2::LANES;
    }
    end
}

/// AVX2 version of [`neon_count`].
///
/// # Safety
/// AVX2 and FMA are available; otherwise as [`neon_count`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_count(
    h: &Coeffs,
    p: &super::Raw,
    n: usize,
    cutoff: f64,
    count: &mut usize,
) -> usize {
    use std::arch::x86_64::*;
    let hv = super::avx2::broadcast(h);
    let cut = _mm256_set1_pd(cutoff);
    let end = n - n % super::avx2::LANES;
    // A true comparison is all ones, i.e. -1 as an integer.
    let mut inliers = _mm256_setzero_si256();
    let mut i = 0;
    while i < end {
        // SAFETY: `i + 4 <= end <= n` correspondences.
        let r = avx2_transfer::<false>(&hv, unsafe { super::avx2::load(p, i) });
        // Ordered, as `r <= cutoff`: false for NaN.
        let keep = _mm256_cmp_pd::<_CMP_LE_OQ>(r, cut);
        inliers = _mm256_sub_epi64(inliers, _mm256_castpd_si256(keep));
        i += super::avx2::LANES;
    }
    *count += super::avx2::sum_epi64(inliers);
    end
}

/// [`avx2_score`] with per-lane branches, for [`score_range_reference`].
///
/// # Safety
/// AVX2 and FMA are available; otherwise as [`neon_score`].
#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_score_reference(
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
                avx2_transfer::<false>(&hv, super::avx2::load(p, i)),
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
    use crate::ransac::Match2d2d;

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
        let [a, b, c, d] = soa_of(&m);
        let mut mask = vec![false; m.len()];
        let (count, sum) = score_inclusive(&h(), Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
        let mut expect_count = 0usize;
        let mut expect_sum = 0.0f64;
        for (s, &keep) in m.iter().zip(&mask) {
            let r = transfer(&h(), s.x1, s.x2);
            assert_eq!(keep, r <= 4.0);
            if keep {
                expect_count += 1;
                expect_sum += r;
            }
        }
        assert_eq!(count, expect_count);
        assert!((sum - expect_sum).abs() <= 1e-9 * expect_sum.max(1.0));
    }

    #[test]
    fn score_inclusive_matches_pointwise_for_every_short_length() {
        let m = scene(9, 3);
        for n in 0..=9 {
            let [a, b, c, d] = soa_of(&m[..n]);
            let mut mask = vec![false; n];
            let (count, sum) = score_inclusive(&h(), Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
            let mut expect_count = 0usize;
            let mut expect_sum = 0.0f64;
            for (s, &keep) in m[..n].iter().zip(&mask) {
                let r = transfer(&h(), s.x1, s.x2);
                assert_eq!(keep, r <= 4.0, "n = {n}");
                if keep {
                    expect_count += 1;
                    expect_sum += r;
                }
            }
            assert_eq!(count, expect_count, "n = {n}");
            assert!(
                (sum - expect_sum).abs() <= 1e-9 * expect_sum.max(1.0),
                "n = {n}"
            );
        }
    }

    #[test]
    fn bounded_equals_full_when_not_pruned() {
        let m = scene(1003, 4);
        let [a, b, c, d] = soa_of(&m);
        let pts = Soa::new(&a, &b, &c, &d);
        let mut full = vec![false; m.len()];
        let (count, sum) = score_inclusive(&h(), pts, 4.0, &mut full);
        let mut bounded = vec![false; m.len()];
        let result = score_inclusive_bounded(&h(), pts, 4.0, &mut bounded, count, sum.next_up());
        assert_eq!(result, Some((count, sum)));
        assert_eq!(bounded, full);
        assert_eq!(
            score_inclusive_bounded(&h(), pts, 4.0, &mut bounded, count, sum),
            None
        );
        assert_eq!(
            score_inclusive_bounded(&h(), pts, 4.0, &mut bounded, count + 1, f64::MAX),
            None
        );
    }

    #[test]
    fn bounded_transfer_skips_the_tail_of_a_losing_model() {
        let zeros = [0.0; 131];
        let ones = [1.0; 131];
        let pts = Soa::new(&zeros, &zeros, &ones, &ones);
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        // An incumbent above 3/4 of the matches takes the one-pass scorer on
        // every target: it marks its first chunk and stops before the tail.
        let mut mask = [true; 131];
        assert_eq!(
            score_inclusive_bounded(&eye, pts, 1.0, &mut mask, 100, 0.0),
            None
        );
        assert!(!mask[0] && mask[130]);
        // Below it, where a count-only kernel runs, the candidate is only
        // counted and the mask is not written; elsewhere the one-pass scorer
        // again marks its first chunk.
        let mut mask = [true; 131];
        assert_eq!(
            score_inclusive_bounded(&eye, pts, 1.0, &mut mask, 50, 0.0),
            None
        );
        assert_eq!(mask[0], crate::ransac::residuals::has_simd_kernels());
        assert!(mask[130]);
    }

    #[test]
    fn counts_first_between_no_incumbent_and_three_quarters() {
        assert!(!counts_first(0, 100));
        assert!(counts_first(1, 100));
        assert!(counts_first(75, 100));
        assert!(!counts_first(76, 100));
        assert!(counts_first(3, 4));
        assert!(!counts_first(4, 4));
        assert!(!counts_first(0, 0));
    }

    #[test]
    fn collect_near_matches_scalar_at_each_cutoff() {
        let mut matches = scene(11, 5);
        matches[3].x1.x = f64::NAN;
        matches[7].x2.y = f64::INFINITY;
        let [a, b, c, d] = soa_of(&matches);
        let points = Soa::new(&a, &b, &c, &d);
        let degenerate = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, DEGENERATE_EPS];
        let mut chosen = Vec::new();
        for model in [h(), degenerate] {
            for inv in [0.0, 0.3, 4.0, f64::MAX] {
                let residuals = matches
                    .iter()
                    .map(|pair| transfer(&model, pair.x1, pair.x2) * inv)
                    .collect::<Vec<_>>();
                let cutoffs = [0.0, 1.0].into_iter().chain(
                    residuals
                        .iter()
                        .filter(|r| r.is_finite())
                        .flat_map(|&r| [r, r.next_down()]),
                );
                for cutoff in cutoffs {
                    let expected = residuals
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &r)| (r <= cutoff).then_some(i))
                        .collect::<Vec<_>>();
                    chosen.clear();
                    collect_near(&model, points, inv, cutoff, &mut chosen);
                    assert_eq!(chosen, expected, "inv = {inv}, cutoff = {cutoff}");
                }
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
        // Exact dyadic inputs under H = I so scalar and SIMD (FMA/non-FMA)
        // produce bit-identical squared residuals at the threshold boundary.
        let eye: Coeffs = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut m = Vec::with_capacity(17);
        for i in 0..17 {
            let dx = match i % 3 {
                0 => 0.0, // residual = 0.0 < 4.0
                1 => 2.0, // residual = 4.0 == 4.0 (exact boundary)
                _ => 3.0, // residual = 9.0 > 4.0
            };
            m.push(Match2d2d::new(Vec2F64::ZERO, Vec2F64::new(dx, 0.0)));
        }
        let [a, b, c, d] = soa_of(&m);
        let t = 4.0;
        let mut mask = vec![true; m.len()];
        let (count, sum) = score_inclusive(&eye, Soa::new(&a, &b, &c, &d), t, &mut mask);
        let residuals: Vec<f64> = m.iter().map(|s| transfer(&eye, s.x1, s.x2)).collect();
        let expect: Vec<bool> = residuals.iter().map(|&r| r <= t).collect();
        assert_eq!(mask, expect);
        assert_eq!(count, expect.iter().filter(|&&k| k).count());
        let s: f64 = residuals.iter().filter(|&&r| r <= t).sum();
        assert_eq!(sum, s);
    }

    /// The two-pass driver returns what the one-pass scorer returns, with the
    /// same mask on `Some` and an untouched one when the count falls short,
    /// against incumbents below, at and above each candidate's score. Runs on
    /// every target, through whichever `count_range` path it has (NEON,
    /// AVX2+FMA or scalar).
    #[test]
    fn two_pass_matches_one_pass() {
        let mut m = scene(203, 9);
        m[4].x2.x = f64::NAN;
        m[150].x1.y = f64::INFINITY;
        let cols = soa_of(&m);
        let [a, b, c, d] = &cols;
        let pts = Soa::new(a, b, c, d);
        let n = pts.len();
        let mut rng = Lcg(5);
        let candidates = (0..12).map(|k| {
            let amplitude = 1e-6 * 4f64.powi(k);
            h().map(|v| v * (1.0 + amplitude * (2.0 * rng.next() - 1.0)))
        });
        let bits = |(count, sum): (usize, f64)| (count, sum.to_bits());
        for c in candidates {
            // Each point's own residual as the threshold catches a strict
            // comparison: the tail's last point and a SIMD lane's.
            let own = |i: usize| {
                let (x1, x2) = pts.pair(i);
                transfer(&c, x1, x2)
            };
            for thresh_sq in [4.0, 0.0, f64::INFINITY, f64::NAN, own(n - 1), own(0)] {
                let cutoff = inclusive_cutoff(thresh_sq);
                let mut full = vec![false; n];
                let (count, sum) = score_inclusive(&c, pts, thresh_sq, &mut full);
                for (best_count, best_sum) in [
                    (0, f64::INFINITY),
                    (count.saturating_sub(1), sum),
                    (count, sum),
                    (count, sum.next_up()),
                    (count + 1, 0.0),
                ] {
                    let (mut one, mut two) = (vec![false; n], vec![false; n]);
                    let want =
                        super::super::score_bounded(n, best_count, best_sum, |s, e, k, r| {
                            score_range(&c, pts.slice(s, e), cutoff, &mut one[s..e], k, r);
                        });
                    let got = super::super::score_two_pass(
                        n,
                        best_count,
                        best_sum,
                        |s, e, k| count_range(&c, pts.slice(s, e), cutoff, k),
                        || {
                            let (mut k, mut r) = (0, 0.0);
                            score_range(&c, pts, cutoff, &mut two, &mut k, &mut r);
                            (k, r)
                        },
                    );
                    let at = format!("threshold {thresh_sq}, incumbent ({best_count}, {best_sum})");
                    assert_eq!(got.map(bits), want.map(bits), "{at}");
                    if got.is_some() {
                        assert_eq!(two, one, "{at}");
                        assert_eq!(two, full, "{at}");
                    } else if count < best_count {
                        assert!(two.iter().all(|&m| !m), "{at}: mask written after None");
                    }
                }
            }
        }
    }

    /// The branch-free epilogues return what the branchy ones they replaced
    /// returned, bit for bit: on the scene H and 29 perturbations of it
    /// (relative amplitude 1.3e-4 to 0.081, from near-exact to far off), with
    /// non-finite residuals among the first correspondences and in the SIMD
    /// lanes.
    #[test]
    fn epilogues_match_reference() {
        let mut m = scene(403, 14);
        m[2].x2.x = f64::NAN;
        m[5].x1.y = f64::INFINITY;
        m[200].x2.y = f64::NEG_INFINITY;
        let mut rng = Lcg(15);
        let perturbed = (1..30).map(|k| {
            let amplitude = 1e-4 * 2f64.powf(f64::from(k) / 3.0);
            h().map(|v| v * (1.0 + amplitude * (2.0 * rng.next() - 1.0)))
        });
        let candidates: Vec<Coeffs> = std::iter::once(h()).chain(perturbed).collect();
        crate::ransac::residuals::tests::assert_epilogues_match_reference(
            "transfer",
            (
                score_inclusive,
                score_inclusive_bounded,
                score_range_reference,
            ),
            &candidates,
            4.0,
            &soa_of(&m),
            |best_count, n| {
                crate::ransac::residuals::has_simd_kernels() && counts_first(best_count, n)
            },
        );
    }

    #[test]
    fn epilogues_touch_only_the_scored_prefix() {
        let m = scene(37, 6);
        let [a, b, c, d] = soa_of(&m);
        let mut mask = vec![true; 50];
        let _ = score_inclusive(&h(), Soa::new(&a, &b, &c, &d), 4.0, &mut mask);
        assert!(mask[37..].iter().all(|&k| k));
    }
}
