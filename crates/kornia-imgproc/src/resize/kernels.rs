//! Per-architecture row-level kernels for resize.
//!
//! This module centralizes the arch-specific fast paths used by the resize
//! algorithms (`pyramid::pyrdown_2x_rgb_u8`, `pyramid::pyrup_2x_rgb_u8`,
//! `separable::resize_separable_u8`, `bilinear::resize_bilinear_u8_nch`).
//! Each public kernel is a dispatcher that selects the best implementation at
//! compile time via `cfg`; algorithm code never carries `#[cfg(target_arch)]`
//! pairs of its own.
//!
//! # Kernels exposed
//!
//! - [`pyrdown_row_rgb_u8`]     — 2× horizontal-pair-and-vertical-pair average
//!   of two RGB u8 source rows (used by pyrdown). Scalar + aarch64 NEON.
//! - [`hinterp_row_rgb_u8`]     — 2× horizontal bilinear upscale of one RGB u8
//!   row (used by pyrup). Scalar + aarch64 NEON.
//! - [`blend_75_25_row`]        — byte-wise `0.75·a + 0.25·b` (rounded) via
//!   the `vrhaddq_u8(a, vrhaddq_u8(a, b))` identity. Scalar + aarch64 NEON.
//! - [`horizontal_row_rgb_u8`]  — Q14 separable horizontal pass for RGB.
//!   Generic over channels via the `const C: usize` parameter. Scalar +
//!   aarch64 NEON (C=3 and C=1) + x86_64 AVX2 (C=3 and C=1).
//! - [`horizontal_rows_rgb_u8_x4`] — 4-row NEON variant of the above that
//!   shares one coefficient LUT fetch across four src rows. aarch64 only.
//! - [`vertical_row`]           — Q14 separable vertical pass. Scalar +
//!   aarch64 NEON + x86_64 AVX2.
//! - [`bilinear_row_u8`]        — Q14 two-row bilinear blend for one
//!   destination row (generic `C`). Scalar + aarch64 NEON and x86_64 AVX2/SSE2 (C=1 only).
//! - [`nearest_row_u8`]         — LUT-gather nearest row (generic `C`).
//!   Scalar (memcpy-bound).
//! - [`nearest_row_uyvy`]       — LUT-gather nearest packed UYVY row. Scalar.
//! - [`planes_from_uyvy_row`] / [`uyvy_row_from_planes`] — UYVY row to planes
//!   and back. Scalar + aarch64 NEON + x86_64 AVX2.
//! - [`pyrdown_row_uyvy`]       — 2× box average of two packed UYVY rows.
//!   Scalar + aarch64 NEON + x86_64 AVX2.
//!
//! # Adding a new backend
//!
//! To add (e.g.) an AVX2 / SSE4.1 / SVE / WASM-SIMD path:
//!
//! 1. Add a `#[cfg(target_arch = "…")]` block below the existing aarch64
//!    block in the relevant dispatch function.
//! 2. Implement the kernel as an `unsafe fn` with the right
//!    `#[target_feature]` attribute.
//! 3. Use the `_scalar` fallback as the reference for both semantics and
//!    numerical behavior. Add correctness tests that compare lane-equivalent
//!    output against the scalar kernel.

// ──────────────────────────────────────────────────────────────────────────
// pyrdown: 2× box-average of two RGB u8 rows → one RGB u8 row.
// ──────────────────────────────────────────────────────────────────────────

/// 2× box-averaging downsample row kernel for RGB u8.
///
/// Given two consecutive source rows `r0`/`r1` of width `2·dst_w` pixels, write
/// `dst_w` destination pixels where each output channel is the rounded mean of
/// the 2×2 source block of that channel.
#[inline(always)]
pub(super) fn pyrdown_row_rgb_u8(r0: &[u8], r1: &[u8], dst: &mut [u8], dst_w: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        pyrdown_row_rgb_u8_neon(r0, r1, dst, dst_w);
    }
    #[cfg(not(target_arch = "aarch64"))]
    pyrdown_row_rgb_u8_scalar(r0, r1, dst, dst_w);
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn pyrdown_row_rgb_u8_scalar(r0: &[u8], r1: &[u8], dst: &mut [u8], dst_w: usize) {
    for x in 0..dst_w {
        for ch in 0..3 {
            let sum = r0[(2 * x) * 3 + ch] as u16
                + r0[(2 * x + 1) * 3 + ch] as u16
                + r1[(2 * x) * 3 + ch] as u16
                + r1[(2 * x + 1) * 3 + ch] as u16;
            dst[x * 3 + ch] = ((sum + 2) >> 2) as u8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pyrdown_row_rgb_u8_neon(r0: &[u8], r1: &[u8], dst: &mut [u8], dst_w: usize) {
    unsafe {
        use std::arch::aarch64::*;
        // Process 16 output pixels (= 48 bytes dst, 96 bytes per src row) per iter.
        let bulk = dst_w & !15;
        let mut x = 0usize;
        while x < bulk {
            let s0 = vld3q_u8(r0.as_ptr().add(x * 2 * 3));
            let s1 = vld3q_u8(r0.as_ptr().add(x * 2 * 3 + 48));
            let s2 = vld3q_u8(r1.as_ptr().add(x * 2 * 3));
            let s3 = vld3q_u8(r1.as_ptr().add(x * 2 * 3 + 48));
            // Each of s*.N is 16 u8 (two adjacent src pixels per output).
            // Sum adjacent pairs within a row via vpaddlq_u8 → 8 u16 per half,
            // then sum the two rows and rshift-narrow by 2 for /4 with rounding.
            let mut out = uint8x16x3_t(vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0));
            let mut k = 0;
            while k < 3 {
                let a = match k {
                    0 => s0.0,
                    1 => s0.1,
                    _ => s0.2,
                };
                let b = match k {
                    0 => s1.0,
                    1 => s1.1,
                    _ => s1.2,
                };
                let c = match k {
                    0 => s2.0,
                    1 => s2.1,
                    _ => s2.2,
                };
                let d = match k {
                    0 => s3.0,
                    1 => s3.1,
                    _ => s3.2,
                };
                let ab_lo = vpaddlq_u8(a);
                let ab_hi = vpaddlq_u8(b);
                let cd_lo = vpaddlq_u8(c);
                let cd_hi = vpaddlq_u8(d);
                let sum_lo = vaddq_u16(ab_lo, cd_lo);
                let sum_hi = vaddq_u16(ab_hi, cd_hi);
                let o_lo = vrshrn_n_u16(sum_lo, 2);
                let o_hi = vrshrn_n_u16(sum_hi, 2);
                let o = vcombine_u8(o_lo, o_hi);
                match k {
                    0 => out.0 = o,
                    1 => out.1 = o,
                    _ => out.2 = o,
                }
                k += 1;
            }
            vst3q_u8(dst.as_mut_ptr().add(x * 3), out);
            x += 16;
        }
        // Scalar tail.
        while x < dst_w {
            for ch in 0..3 {
                let sum = r0[(2 * x) * 3 + ch] as u16
                    + r0[(2 * x + 1) * 3 + ch] as u16
                    + r1[(2 * x) * 3 + ch] as u16
                    + r1[(2 * x + 1) * 3 + ch] as u16;
                dst[x * 3 + ch] = ((sum + 2) >> 2) as u8;
            }
            x += 1;
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// pyrup: horizontal 2× bilinear upscale of one RGB u8 row.
// ──────────────────────────────────────────────────────────────────────────

/// Horizontally upscale one RGB u8 row by 2× with bilinear weights.
///
/// Emits `2·src_w` destination pixels: two edge pixels (clamped copies of
/// `src[0]` and `src[src_w-1]`) plus `(src_w-1)` interior `{0.75, 0.25}` pairs.
#[inline(always)]
pub(super) fn hinterp_row_rgb_u8(src: &[u8], dst: &mut [u8], src_w: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        hinterp_row_rgb_u8_neon(src, dst, src_w);
    }
    #[cfg(not(target_arch = "aarch64"))]
    hinterp_row_rgb_u8_scalar(src, dst, src_w);
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn hinterp_row_rgb_u8_scalar(src: &[u8], dst: &mut [u8], src_w: usize) {
    dst[..3].copy_from_slice(&src[..3]);
    for j in 0..src_w - 1 {
        for ch in 0..3 {
            let a = src[j * 3 + ch] as u16;
            let b = src[(j + 1) * 3 + ch] as u16;
            let avg = (a + b + 1) >> 1;
            dst[(2 * j + 1) * 3 + ch] = ((a + avg + 1) >> 1) as u8;
            dst[(2 * j + 2) * 3 + ch] = ((b + avg + 1) >> 1) as u8;
        }
    }
    let tail = (2 * src_w - 1) * 3;
    dst[tail..tail + 3].copy_from_slice(&src[(src_w - 1) * 3..(src_w - 1) * 3 + 3]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hinterp_row_rgb_u8_neon(src: &[u8], dst: &mut [u8], src_w: usize) {
    unsafe {
        use std::arch::aarch64::*;
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();

        // Edge: dst[0] ← src[0] (clamped f=0 for dst_x=0).
        for ch in 0..3 {
            *d.add(ch) = *s.add(ch);
        }

        // Bulk: 16 src pixel pairs per iter → 32 dst pixels via vld3q / vst3q.
        // Each iter reads pixels [J..J+15] and [J+1..J+16], so needs J+16 ≤ src_w-1.
        let mut j = 0usize;
        while j + 17 <= src_w {
            let s_a = vld3q_u8(s.add(j * 3));
            let s_b = vld3q_u8(s.add((j + 1) * 3));

            // For each channel: compute both 0.75a+0.25b and 0.25a+0.75b via the
            // double-rhadd identity, then interleave so adjacent dst pixels
            // alternate (hi, lo) — matching the dst[2J+1], dst[2J+2] pattern.
            let blend = |ac: uint8x16_t, bc: uint8x16_t| -> (uint8x16_t, uint8x16_t) {
                let avg = vrhaddq_u8(ac, bc);
                let hi = vrhaddq_u8(ac, avg); // 0.75·ac + 0.25·bc
                let lo = vrhaddq_u8(bc, avg); // 0.25·ac + 0.75·bc
                (vzip1q_u8(hi, lo), vzip2q_u8(hi, lo))
            };

            let (r_lo, r_hi) = blend(s_a.0, s_b.0);
            let (g_lo, g_hi) = blend(s_a.1, s_b.1);
            let (b_lo, b_hi) = blend(s_a.2, s_b.2);

            let out_low = uint8x16x3_t(r_lo, g_lo, b_lo);
            let out_high = uint8x16x3_t(r_hi, g_hi, b_hi);

            vst3q_u8(d.add((2 * j + 1) * 3), out_low);
            vst3q_u8(d.add((2 * j + 17) * 3), out_high);

            j += 16;
        }

        // Scalar tail for the remaining (src_w - 1 - j) interior pairs.
        while j + 1 < src_w {
            let ja = j * 3;
            let jb = (j + 1) * 3;
            for ch in 0..3 {
                let a = *s.add(ja + ch) as u16;
                let b = *s.add(jb + ch) as u16;
                let avg = (a + b + 1) >> 1;
                *d.add((2 * j + 1) * 3 + ch) = ((a + avg + 1) >> 1) as u8;
                *d.add((2 * j + 2) * 3 + ch) = ((b + avg + 1) >> 1) as u8;
            }
            j += 1;
        }

        // Edge: dst[2·src_w-1] ← src[src_w-1] (clamped f=1 for last dst_x).
        for ch in 0..3 {
            *d.add((2 * src_w - 1) * 3 + ch) = *s.add((src_w - 1) * 3 + ch);
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// pyrup: vertical 75/25 blend of two pre-hinterp'd RGB u8 rows.
// ──────────────────────────────────────────────────────────────────────────

/// Byte-wise `dst[i] = round(0.75·a[i] + 0.25·b[i])`.
///
/// Implemented via the `vrhaddq_u8(a, vrhaddq_u8(a, b))` identity on aarch64
/// (and the equivalent `_mm256_avg_epu8(a, _mm256_avg_epu8(a, b))` on x86_64
/// with AVX2). `a` and `b` must have equal length ≥ `dst.len()`.
#[inline(always)]
pub(super) fn blend_75_25_row(a: &[u8], b: &[u8], dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        blend_75_25_row_neon(a, b, dst);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::cpu_features().has_avx2 {
        unsafe { blend_75_25_row_avx2(a, b, dst) };
        return;
    }
    #[allow(unreachable_code)]
    blend_75_25_row_scalar(a, b, dst);
}

#[inline]
#[allow(dead_code)]
fn blend_75_25_row_scalar(a: &[u8], b: &[u8], dst: &mut [u8]) {
    for i in 0..dst.len() {
        let av = a[i] as u16;
        let bv = b[i] as u16;
        let avg = (av + bv + 1) >> 1;
        dst[i] = ((av + avg + 1) >> 1) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_75_25_row_avx2(a: &[u8], b: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let bulk = n & !63; // 2× unroll of 32-byte chunks.
    let mut i = 0;
    while i < bulk {
        let va0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb0 = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let va1 = _mm256_loadu_si256(a.as_ptr().add(i + 32) as *const __m256i);
        let vb1 = _mm256_loadu_si256(b.as_ptr().add(i + 32) as *const __m256i);
        let avg0 = _mm256_avg_epu8(va0, vb0);
        let avg1 = _mm256_avg_epu8(va1, vb1);
        let out0 = _mm256_avg_epu8(va0, avg0);
        let out1 = _mm256_avg_epu8(va1, avg1);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out0);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i + 32) as *mut __m256i, out1);
        i += 64;
    }
    while i + 32 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        let avg = _mm256_avg_epu8(va, vb);
        let out = _mm256_avg_epu8(va, avg);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
        i += 32;
    }
    while i < n {
        let av = a[i] as u16;
        let bv = b[i] as u16;
        let avg = (av + bv + 1) >> 1;
        dst[i] = ((av + avg + 1) >> 1) as u8;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn blend_75_25_row_neon(a: &[u8], b: &[u8], dst: &mut [u8]) {
    unsafe {
        use std::arch::aarch64::*;
        let n = dst.len();
        let bulk = n & !31; // unroll 2× for Cortex-A78AE dual-issue load pair
        let mut i = 0;
        while i < bulk {
            let va0 = vld1q_u8(a.as_ptr().add(i));
            let vb0 = vld1q_u8(b.as_ptr().add(i));
            let va1 = vld1q_u8(a.as_ptr().add(i + 16));
            let vb1 = vld1q_u8(b.as_ptr().add(i + 16));
            let avg0 = vrhaddq_u8(va0, vb0);
            let avg1 = vrhaddq_u8(va1, vb1);
            let out0 = vrhaddq_u8(va0, avg0);
            let out1 = vrhaddq_u8(va1, avg1);
            vst1q_u8(dst.as_mut_ptr().add(i), out0);
            vst1q_u8(dst.as_mut_ptr().add(i + 16), out1);
            i += 32;
        }
        while i + 16 <= n {
            let va = vld1q_u8(a.as_ptr().add(i));
            let vb = vld1q_u8(b.as_ptr().add(i));
            let avg = vrhaddq_u8(va, vb);
            let out = vrhaddq_u8(va, avg);
            vst1q_u8(dst.as_mut_ptr().add(i), out);
            i += 16;
        }
        while i < n {
            let av = a[i] as u16;
            let bv = b[i] as u16;
            let avg = (av + bv + 1) >> 1;
            dst[i] = ((av + avg + 1) >> 1) as u8;
            i += 1;
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// Q14 separable: horizontal row (one row, generic C).
// ──────────────────────────────────────────────────────────────────────────

/// Horizontal Q14 separable pass for one source row.
///
/// For `C == 3` on aarch64 this takes the NEON 4-wide-unroll path that hides
/// the ~4-cycle `vmlal_n_s16` latency with four independent accumulators.
/// `C == 1` takes the [`horizontal_row_c1`] fast path, the rest [`horizontal_row_scalar`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn horizontal_row_rgb_u8<const C: usize, I: Copy + Into<u32>>(
    src_row: &[u8],
    out: &mut [i16],
    dst_w: usize,
    kx: usize,
    xsrc: &[I],
    xw: &[i16],
    last_sx_safe: usize,
    round1: i32,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if C == 3 {
            unsafe {
                horizontal_row_c3_neon(src_row, out, dst_w, kx, xsrc, xw, last_sx_safe, round1);
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if C == 3 && crate::simd::cpu_features().has_avx2 {
            unsafe {
                horizontal_row_c3_avx2(src_row, out, dst_w, kx, xsrc, xw, last_sx_safe, round1);
            }
            return;
        }
    }
    if C == 1 {
        return horizontal_row_c1(src_row, out, kx, xsrc, xw, round1);
    }
    horizontal_row_scalar::<C, I>(src_row, out, dst_w, kx, xsrc, xw, last_sx_safe, round1);
}

/// Single-channel [`horizontal_row_scalar`] that reads each tap window the row
/// edges do not clamp as one contiguous slice.
#[inline]
fn horizontal_row_c1<X: Copy + Into<u32>>(
    src: &[u8],
    out: &mut [i16],
    kx: usize,
    xsrc: &[X],
    xw: &[i16],
    round1: i32,
) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    let done = unsafe { horizontal_row_c1_neon(src, out, kx, xsrc, xw, round1) };
    #[cfg(target_arch = "x86_64")]
    let done = if crate::simd::cpu_features().has_avx2 {
        // SAFETY: `has_avx2` checked above.
        unsafe { horizontal_row_c1_avx2(src, out, kx, xsrc, xw, round1) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    let (xsrc, xw) = (&xsrc[done * kx..], &xw[done * kx..]);
    horizontal_row_c1_scalar(src, &mut out[done..], kx, xsrc, xw, round1);
}

/// Four outputs per step; returns how many are done. Runs the four windows in
/// 16-tap AVX2 blocks plus an optional masked 8-tap tail; clamped or edge
/// groups fall back to [`horizontal_row_c1_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn horizontal_row_c1_avx2<X: Copy + Into<u32>>(
    src: &[u8],
    out: &mut [i16],
    kx: usize,
    xsrc: &[X],
    xw: &[i16],
    round1: i32,
) -> usize {
    use std::arch::x86_64::*;
    let Some(last_tap) = kx.checked_sub(1) else {
        return 0;
    };
    let span = kx.next_multiple_of(8);
    let full16 = span & !15;
    let m16: [i16; 16] = std::array::from_fn(|t| if t + span < kx + 16 { -1 } else { 0 });
    let m8: [i16; 8] = std::array::from_fn(|t| if t + span < kx + 8 { -1 } else { 0 });
    // SAFETY: `m16` holds 16 `i16`s and `m8` holds 8 `i16`s.
    let mask16 = unsafe { _mm256_loadu_si256(m16.as_ptr().cast()) };
    // SAFETY: `m8` holds 8 `i16`s.
    let mask8 = unsafe { _mm_loadu_si128(m8.as_ptr().cast()) };
    let (round_v, zero128) = (_mm_set1_epi32(round1), _mm_setzero_si128());
    let mut done = 0;
    for (o, xs) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(xsrc.chunks_exact(4 * kx))
    {
        let Some(w) = xw[done * kx..].get(..3 * kx + span) else {
            break;
        };
        done += 4;
        let col = |i: usize| xs[i].into() as usize;
        let first = [col(0), col(kx), col(2 * kx), col(3 * kx)];
        let whole =
            |i: usize| first[i] + span <= src.len() && col(i * kx + last_tap) + 1 == first[i] + kx;
        if !(whole(0) && whole(1) && whole(2) && whole(3)) {
            horizontal_row_c1_scalar(src, o, kx, xs, w, round1);
            continue;
        }
        let (sp, wp) = (src.as_ptr(), w.as_ptr());
        let mut acc = [_mm256_setzero_si256(); 4];
        for t in (0..full16).step_by(16) {
            let mask_last = span == full16 && t + 16 == span;
            for (i, acc) in acc.iter_mut().enumerate() {
                // SAFETY: `t + 16 <= full16 <= span`, `first[i] + span <= src.len()`,
                // and `i * kx + span <= w.len()`.
                let (p, wv) = unsafe {
                    (
                        _mm_loadu_si128(sp.add(first[i] + t).cast()),
                        _mm256_loadu_si256(wp.add(i * kx + t).cast()),
                    )
                };
                let wv = if mask_last {
                    _mm256_and_si256(wv, mask16)
                } else {
                    wv
                };
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(_mm256_cvtepu8_epi16(p), wv));
            }
        }
        if span != full16 {
            for (i, acc) in acc.iter_mut().enumerate() {
                // SAFETY: `full16 + 8 == span`, `first[i] + span <= src.len()`,
                // and `i * kx + span <= w.len()`.
                let (p, wv) = unsafe {
                    (
                        _mm_loadl_epi64(sp.add(first[i] + full16).cast()),
                        _mm_loadu_si128(wp.add(i * kx + full16).cast()),
                    )
                };
                let prod = _mm_madd_epi16(_mm_cvtepu8_epi16(p), _mm_and_si128(wv, mask8));
                *acc = _mm256_add_epi32(*acc, _mm256_set_m128i(zero128, prod));
            }
        }
        let s = _mm256_hadd_epi32(
            _mm256_hadd_epi32(acc[0], acc[1]),
            _mm256_hadd_epi32(acc[2], acc[3]),
        );
        let sums = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        let out_i16 = _mm_packs_epi32(_mm_srai_epi32::<14>(_mm_add_epi32(sums, round_v)), sums);
        // SAFETY: `o` holds four `i16`s (8 bytes).
        unsafe { _mm_storel_epi64(o.as_mut_ptr().cast(), out_i16) };
    }
    done
}

/// Four outputs per step; returns how many are done. One tap loop drives the four
/// windows in blocks of eight taps, the last block masked to the taps left. A
/// group with a clamped window, or too close to the row end for whole blocks,
/// takes [`horizontal_row_c1_scalar`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn horizontal_row_c1_neon<X: Copy + Into<u32>>(
    src: &[u8],
    out: &mut [i16],
    kx: usize,
    xsrc: &[X],
    xw: &[i16],
    round1: i32,
) -> usize {
    use std::arch::aarch64::*;
    let span = kx.next_multiple_of(8);
    let mask: [i16; 8] = std::array::from_fn(|t| if t + span < kx + 8 { -1 } else { 0 });
    // SAFETY: `mask` holds eight `i16`s.
    let mask = unsafe { vld1q_s16(mask.as_ptr()) };
    let mut done = 0;
    for (o, xs) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(xsrc.chunks_exact(4 * kx))
    {
        let Some(w) = xw[done * kx..].get(..3 * kx + span) else {
            break;
        };
        done += 4;
        let col = |i: usize| xs[i].into() as usize;
        let first = [col(0), col(kx), col(2 * kx), col(3 * kx)];
        let whole =
            |i: usize| first[i] + span <= src.len() && col(i * kx + kx - 1) + 1 == first[i] + kx;
        if !(whole(0) && whole(1) && whole(2) && whole(3)) {
            horizontal_row_c1_scalar(src, o, kx, xs, w, round1);
            continue;
        }
        let mut acc = [vdupq_n_s32(0); 4];
        for t in (0..span).step_by(8) {
            for (i, acc) in acc.iter_mut().enumerate() {
                // SAFETY: `t + 8 <= span`, `first[i] + span <= src.len()` and
                // `i * kx + span <= w.len()`.
                let (p, w) = unsafe {
                    let p = vld1_u8(src.as_ptr().add(first[i] + t));
                    (p, vld1q_s16(w.as_ptr().add(i * kx + t)))
                };
                let p = vreinterpretq_s16_u16(vmovl_u8(p));
                let w = if t + 8 == span { vandq_s16(w, mask) } else { w };
                let low = vmlal_s16(*acc, vget_low_s16(p), vget_low_s16(w));
                *acc = vmlal_high_s16(low, p, w);
            }
        }
        let sums = vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3]));
        let sums = vqshrn_n_s32::<14>(vaddq_s32(sums, vdupq_n_s32(round1)));
        // SAFETY: `o` holds four `i16`s.
        unsafe { vst1_s16(o.as_mut_ptr(), sums) };
    }
    done
}

#[inline]
fn horizontal_row_c1_scalar<X: Copy + Into<u32>>(
    src: &[u8],
    out: &mut [i16],
    kx: usize,
    xsrc: &[X],
    xw: &[i16],
    round1: i32,
) {
    let taps = xsrc.chunks_exact(kx).zip(xw.chunks_exact(kx));
    for (o, (xs, w)) in out.iter_mut().zip(taps) {
        let col = |x: X| x.into() as usize;
        let mac = |(&p, &w): (&u8, &i16)| p as i32 * w as i32;
        let end = col(xs[0]) + kx;
        let acc: i32 = if col(xs[kx - 1]) + 1 == end {
            src[end - kx..end].iter().zip(w).map(mac).sum()
        } else {
            xs.iter().map(|&x| &src[col(x)]).zip(w).map(mac).sum()
        };
        *o = ((acc + round1) >> 14).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn horizontal_row_scalar<const C: usize, I: Copy + Into<u32>>(
    src_row: &[u8],
    out: &mut [i16],
    dst_w: usize,
    kx: usize,
    xsrc: &[I],
    xw: &[i16],
    _last_sx_safe: usize,
    round1: i32,
) {
    const Q: i32 = 14;
    for x in 0..dst_w {
        let ibase = x * kx;
        for ch in 0..C {
            let mut acc: i32 = 0;
            for t in 0..kx {
                let sx = xsrc[ibase + t].into() as usize;
                acc += src_row[sx * C + ch] as i32 * xw[ibase + t] as i32;
            }
            let v = (acc + round1) >> Q;
            out[x * C + ch] = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }
}

/// Load one RGB pixel (plus the next byte, ignored downstream) as `i16x4`.
///
/// # Safety
///
/// `p..p+4` must be readable. Callers guard with `sx < last_sx_safe`
/// (`= src_w - 1`), so `sx*3 + 4 <= 3*src_w - 2`. This used to be an 8-byte
/// `vld1_u8`, which over-read 2 bytes past the row end for `sx = src_w - 2`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_px(p: *const u8) -> std::arch::aarch64::int16x4_t {
    unsafe {
        use std::arch::aarch64::*;
        let raw = core::ptr::read_unaligned(p as *const u32);
        let bytes = vreinterpret_u8_u32(vcreate_u32(raw as u64));
        vreinterpret_s16_u16(vget_low_u16(vmovl_u8(bytes)))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_px_edge(p: *const u8) -> std::arch::aarch64::int16x4_t {
    unsafe {
        use std::arch::aarch64::*;
        let t: [i16; 4] = [*p as i16, *p.add(1) as i16, *p.add(2) as i16, 0];
        vld1_s16(t.as_ptr())
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn horizontal_row_c3_neon<I: Copy + Into<u32>>(
    src_row: &[u8],
    out: &mut [i16],
    dst_w: usize,
    kx: usize,
    xsrc: &[I],
    xw: &[i16],
    last_sx_safe: usize,
    round1: i32,
) {
    unsafe {
        use std::arch::aarch64::*;
        let round_v = vdupq_n_s32(round1);
        // 4-wide unroll: four independent accumulators hide the ~4-cycle
        // vmlal latency on A-class cores, nearly quadrupling MAC throughput
        // when kx is large (lanczos, bicubic at strong downscales).
        let mut x = 0;
        while x + 4 <= dst_w {
            let b0 = x * kx;
            let b1 = (x + 1) * kx;
            let b2 = (x + 2) * kx;
            let b3 = (x + 3) * kx;
            let mut a0 = round_v;
            let mut a1 = round_v;
            let mut a2 = round_v;
            let mut a3 = round_v;
            for t in 0..kx {
                let sx0 = (*xsrc.get_unchecked(b0 + t)).into() as usize;
                let sx1 = (*xsrc.get_unchecked(b1 + t)).into() as usize;
                let sx2 = (*xsrc.get_unchecked(b2 + t)).into() as usize;
                let sx3 = (*xsrc.get_unchecked(b3 + t)).into() as usize;
                let w0 = *xw.get_unchecked(b0 + t);
                let w1 = *xw.get_unchecked(b1 + t);
                let w2 = *xw.get_unchecked(b2 + t);
                let w3 = *xw.get_unchecked(b3 + t);
                let base = src_row.as_ptr();
                let p0 = if sx0 < last_sx_safe {
                    load_px(base.add(sx0 * 3))
                } else {
                    load_px_edge(base.add(sx0 * 3))
                };
                let p1 = if sx1 < last_sx_safe {
                    load_px(base.add(sx1 * 3))
                } else {
                    load_px_edge(base.add(sx1 * 3))
                };
                let p2 = if sx2 < last_sx_safe {
                    load_px(base.add(sx2 * 3))
                } else {
                    load_px_edge(base.add(sx2 * 3))
                };
                let p3 = if sx3 < last_sx_safe {
                    load_px(base.add(sx3 * 3))
                } else {
                    load_px_edge(base.add(sx3 * 3))
                };
                a0 = vmlal_n_s16(a0, p0, w0);
                a1 = vmlal_n_s16(a1, p1, w1);
                a2 = vmlal_n_s16(a2, p2, w2);
                a3 = vmlal_n_s16(a3, p3, w3);
            }
            let s0 = vqmovn_s32(vshrq_n_s32::<14>(a0));
            let s1 = vqmovn_s32(vshrq_n_s32::<14>(a1));
            let s2 = vqmovn_s32(vshrq_n_s32::<14>(a2));
            let s3 = vqmovn_s32(vshrq_n_s32::<14>(a3));
            let o = out.as_mut_ptr().add(x * 3);
            *o = vget_lane_s16::<0>(s0);
            *o.add(1) = vget_lane_s16::<1>(s0);
            *o.add(2) = vget_lane_s16::<2>(s0);
            *o.add(3) = vget_lane_s16::<0>(s1);
            *o.add(4) = vget_lane_s16::<1>(s1);
            *o.add(5) = vget_lane_s16::<2>(s1);
            *o.add(6) = vget_lane_s16::<0>(s2);
            *o.add(7) = vget_lane_s16::<1>(s2);
            *o.add(8) = vget_lane_s16::<2>(s2);
            *o.add(9) = vget_lane_s16::<0>(s3);
            *o.add(10) = vget_lane_s16::<1>(s3);
            *o.add(11) = vget_lane_s16::<2>(s3);
            x += 4;
        }
        while x < dst_w {
            let ibase = x * kx;
            let mut acc = round_v;
            for t in 0..kx {
                let sx = (*xsrc.get_unchecked(ibase + t)).into() as usize;
                let w = *xw.get_unchecked(ibase + t);
                let p = src_row.as_ptr().add(sx * 3);
                let px = if sx < last_sx_safe {
                    load_px(p)
                } else {
                    load_px_edge(p)
                };
                acc = vmlal_n_s16(acc, px, w);
            }
            let sat = vqmovn_s32(vshrq_n_s32::<14>(acc));
            let o = out.as_mut_ptr().add(x * 3);
            *o = vget_lane_s16::<0>(sat);
            *o.add(1) = vget_lane_s16::<1>(sat);
            *o.add(2) = vget_lane_s16::<2>(sat);
            x += 1;
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// Q14 separable: horizontal over 4 rows (C=3) — NEON only.
// ──────────────────────────────────────────────────────────────────────────

/// Horizontal Q14 separable pass over 4 source rows simultaneously (C=3 only).
///
/// Shares one `xsrc`/`xw` load across all 4 rows so the coefficient LUT is
/// fetched once per tap rather than four times. Available on aarch64 only;
/// callers gate dispatch with `#[cfg(target_arch = "aarch64")]`.
///
/// Output storage uses `vst1_s16` (8-byte vector store) for interior pixels
/// and scalar lane extraction for the final pixel. Interior overflow (the 4th
/// lane's garbage byte) lands on the next pixel's `R` slot and is overwritten
/// by the next iteration's `lane 0`, so it's benign.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn horizontal_rows_rgb_u8_x4<I: Copy + Into<u32>>(
    src_rows: [&[u8]; 4],
    outs: [&mut [i16]; 4],
    dst_w: usize,
    kx: usize,
    xsrc: &[I],
    xw: &[i16],
    last_sx_safe: usize,
    round1: i32,
) {
    unsafe {
        use std::arch::aarch64::*;
        let round_v = vdupq_n_s32(round1);
        let [s0p, s1p, s2p, s3p] = [
            src_rows[0].as_ptr(),
            src_rows[1].as_ptr(),
            src_rows[2].as_ptr(),
            src_rows[3].as_ptr(),
        ];
        let [mut o0, mut o1, mut o2, mut o3] = {
            let [a, b, c, d] = outs;
            [
                a.as_mut_ptr(),
                b.as_mut_ptr(),
                c.as_mut_ptr(),
                d.as_mut_ptr(),
            ]
        };
        let last_x = dst_w.saturating_sub(1);
        for x in 0..dst_w {
            let ibase = x * kx;
            let mut a0 = round_v;
            let mut a1 = round_v;
            let mut a2 = round_v;
            let mut a3 = round_v;
            for t in 0..kx {
                let sx = (*xsrc.get_unchecked(ibase + t)).into() as usize;
                let w = *xw.get_unchecked(ibase + t);
                let safe = sx < last_sx_safe;
                let off = sx * 3;
                let p0 = if safe {
                    load_px(s0p.add(off))
                } else {
                    load_px_edge(s0p.add(off))
                };
                let p1 = if safe {
                    load_px(s1p.add(off))
                } else {
                    load_px_edge(s1p.add(off))
                };
                let p2 = if safe {
                    load_px(s2p.add(off))
                } else {
                    load_px_edge(s2p.add(off))
                };
                let p3 = if safe {
                    load_px(s3p.add(off))
                } else {
                    load_px_edge(s3p.add(off))
                };
                a0 = vmlal_n_s16(a0, p0, w);
                a1 = vmlal_n_s16(a1, p1, w);
                a2 = vmlal_n_s16(a2, p2, w);
                a3 = vmlal_n_s16(a3, p3, w);
            }
            let s0 = vqmovn_s32(vshrq_n_s32::<14>(a0));
            let s1 = vqmovn_s32(vshrq_n_s32::<14>(a1));
            let s2 = vqmovn_s32(vshrq_n_s32::<14>(a2));
            let s3 = vqmovn_s32(vshrq_n_s32::<14>(a3));
            if x < last_x {
                // Interior: store 8 bytes (4 × i16). Lane 3's garbage lands on
                // the next pixel's R slot and is overwritten by its lane 0 on
                // the next iteration, so it's benign.
                vst1_s16(o0, s0);
                vst1_s16(o1, s1);
                vst1_s16(o2, s2);
                vst1_s16(o3, s3);
            } else {
                // Last pixel: scalar stores (no room for overflow).
                *o0 = vget_lane_s16::<0>(s0);
                *o0.add(1) = vget_lane_s16::<1>(s0);
                *o0.add(2) = vget_lane_s16::<2>(s0);
                *o1 = vget_lane_s16::<0>(s1);
                *o1.add(1) = vget_lane_s16::<1>(s1);
                *o1.add(2) = vget_lane_s16::<2>(s1);
                *o2 = vget_lane_s16::<0>(s2);
                *o2.add(1) = vget_lane_s16::<1>(s2);
                *o2.add(2) = vget_lane_s16::<2>(s2);
                *o3 = vget_lane_s16::<0>(s3);
                *o3.add(1) = vget_lane_s16::<1>(s3);
                *o3.add(2) = vget_lane_s16::<2>(s3);
            }
            o0 = o0.add(3);
            o1 = o1.add(3);
            o2 = o2.add(3);
            o3 = o3.add(3);
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// Q14 separable: vertical row.
// ──────────────────────────────────────────────────────────────────────────

/// Q14 separable vertical pass for one destination row.
///
/// Consumes `rows.len()` i16 source rows (from the horizontal pass) weighted by
/// `w`, produces `n` u8 destination bytes.
#[inline(always)]
pub(super) fn vertical_row(rows: &[&[i16]], w: &[i16], dst_row: &mut [u8], n: usize, round2: i32) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is architectural on aarch64; kernel reads `rows`/`w` and writes `dst_row`
    // within the bounds enforced by `n` and the calling `resize_separable_u8`.
    unsafe {
        vertical_row_neon(rows, w, dst_row, n, round2);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::cpu_features().has_avx2 {
        unsafe { vertical_row_avx2(rows, w, dst_row, n, round2) };
        return;
    }
    #[allow(unreachable_code)]
    vertical_row_scalar(rows, w, dst_row, n, round2);
}

#[inline]
#[allow(dead_code)]
fn vertical_row_scalar(rows: &[&[i16]], w: &[i16], dst_row: &mut [u8], n: usize, round2: i32) {
    let ky = rows.len();
    for i in 0..n {
        let mut acc: i32 = 0;
        for k in 0..ky {
            acc += rows[k][i] as i32 * w[k] as i32;
        }
        dst_row[i] = (((acc + round2) >> 14).clamp(0, 255)) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vertical_row_neon(rows: &[&[i16]], w: &[i16], dst_row: &mut [u8], n: usize, round2: i32) {
    unsafe {
        use std::arch::aarch64::*;
        let ky = rows.len();
        let round_v = vdupq_n_s32(round2);
        let zero = vdupq_n_s32(0);
        let mut i = 0usize;
        // 16-lane path: two parallel 8-lane halves (L=left, R=right), each with
        // its own 4-chain rolling accumulator set. Doubles MAC throughput per
        // outer-iter and hides loop overhead; register file is 32 v-regs so
        // 16 accumulators + scratch fits comfortably.
        while i + 16 <= n {
            let mut a0ll = round_v;
            let mut a1ll = zero;
            let mut a2ll = zero;
            let mut a3ll = zero;
            let mut a0lh = round_v;
            let mut a1lh = zero;
            let mut a2lh = zero;
            let mut a3lh = zero;
            let mut a0rl = round_v;
            let mut a1rl = zero;
            let mut a2rl = zero;
            let mut a3rl = zero;
            let mut a0rh = round_v;
            let mut a1rh = zero;
            let mut a2rh = zero;
            let mut a3rh = zero;

            let mut k = 0;
            while k + 4 <= ky {
                let p0 = rows.get_unchecked(k).as_ptr().add(i);
                let p1 = rows.get_unchecked(k + 1).as_ptr().add(i);
                let p2 = rows.get_unchecked(k + 2).as_ptr().add(i);
                let p3 = rows.get_unchecked(k + 3).as_ptr().add(i);
                let v0l = vld1q_s16(p0);
                let v1l = vld1q_s16(p1);
                let v2l = vld1q_s16(p2);
                let v3l = vld1q_s16(p3);
                let v0r = vld1q_s16(p0.add(8));
                let v1r = vld1q_s16(p1.add(8));
                let v2r = vld1q_s16(p2.add(8));
                let v3r = vld1q_s16(p3.add(8));
                let w0 = vdup_n_s16(*w.get_unchecked(k));
                let w1 = vdup_n_s16(*w.get_unchecked(k + 1));
                let w2 = vdup_n_s16(*w.get_unchecked(k + 2));
                let w3 = vdup_n_s16(*w.get_unchecked(k + 3));
                a0ll = vmlal_s16(a0ll, vget_low_s16(v0l), w0);
                a1ll = vmlal_s16(a1ll, vget_low_s16(v1l), w1);
                a2ll = vmlal_s16(a2ll, vget_low_s16(v2l), w2);
                a3ll = vmlal_s16(a3ll, vget_low_s16(v3l), w3);
                a0lh = vmlal_s16(a0lh, vget_high_s16(v0l), w0);
                a1lh = vmlal_s16(a1lh, vget_high_s16(v1l), w1);
                a2lh = vmlal_s16(a2lh, vget_high_s16(v2l), w2);
                a3lh = vmlal_s16(a3lh, vget_high_s16(v3l), w3);
                a0rl = vmlal_s16(a0rl, vget_low_s16(v0r), w0);
                a1rl = vmlal_s16(a1rl, vget_low_s16(v1r), w1);
                a2rl = vmlal_s16(a2rl, vget_low_s16(v2r), w2);
                a3rl = vmlal_s16(a3rl, vget_low_s16(v3r), w3);
                a0rh = vmlal_s16(a0rh, vget_high_s16(v0r), w0);
                a1rh = vmlal_s16(a1rh, vget_high_s16(v1r), w1);
                a2rh = vmlal_s16(a2rh, vget_high_s16(v2r), w2);
                a3rh = vmlal_s16(a3rh, vget_high_s16(v3r), w3);
                k += 4;
            }
            while k < ky {
                let p = rows.get_unchecked(k).as_ptr().add(i);
                let vl = vld1q_s16(p);
                let vr = vld1q_s16(p.add(8));
                let wk = vdup_n_s16(*w.get_unchecked(k));
                let vll = vget_low_s16(vl);
                let vlh = vget_high_s16(vl);
                let vrl = vget_low_s16(vr);
                let vrh = vget_high_s16(vr);
                match k & 3 {
                    0 => {
                        a0ll = vmlal_s16(a0ll, vll, wk);
                        a0lh = vmlal_s16(a0lh, vlh, wk);
                        a0rl = vmlal_s16(a0rl, vrl, wk);
                        a0rh = vmlal_s16(a0rh, vrh, wk);
                    }
                    1 => {
                        a1ll = vmlal_s16(a1ll, vll, wk);
                        a1lh = vmlal_s16(a1lh, vlh, wk);
                        a1rl = vmlal_s16(a1rl, vrl, wk);
                        a1rh = vmlal_s16(a1rh, vrh, wk);
                    }
                    _ => {
                        a2ll = vmlal_s16(a2ll, vll, wk);
                        a2lh = vmlal_s16(a2lh, vlh, wk);
                        a2rl = vmlal_s16(a2rl, vrl, wk);
                        a2rh = vmlal_s16(a2rh, vrh, wk);
                    }
                }
                k += 1;
            }

            let acc_ll = vaddq_s32(vaddq_s32(a0ll, a1ll), vaddq_s32(a2ll, a3ll));
            let acc_lh = vaddq_s32(vaddq_s32(a0lh, a1lh), vaddq_s32(a2lh, a3lh));
            let acc_rl = vaddq_s32(vaddq_s32(a0rl, a1rl), vaddq_s32(a2rl, a3rl));
            let acc_rh = vaddq_s32(vaddq_s32(a0rh, a1rh), vaddq_s32(a2rh, a3rh));
            let packed_l = vcombine_s16(
                vqmovn_s32(vshrq_n_s32::<14>(acc_ll)),
                vqmovn_s32(vshrq_n_s32::<14>(acc_lh)),
            );
            let packed_r = vcombine_s16(
                vqmovn_s32(vshrq_n_s32::<14>(acc_rl)),
                vqmovn_s32(vshrq_n_s32::<14>(acc_rh)),
            );
            // Saturate both halves to u8, pack into one q-reg, store 16 bytes.
            let out = vcombine_u8(vqmovun_s16(packed_l), vqmovun_s16(packed_r));
            vst1q_u8(dst_row.as_mut_ptr().add(i), out);
            i += 16;
        }
        // 8-lane fallback for a remaining half-vector.
        if i + 8 <= n {
            let mut a0l = round_v;
            let mut a1l = zero;
            let mut a2l = zero;
            let mut a3l = zero;
            let mut a0h = round_v;
            let mut a1h = zero;
            let mut a2h = zero;
            let mut a3h = zero;
            let mut k = 0;
            while k + 4 <= ky {
                let v0 = vld1q_s16(rows.get_unchecked(k).as_ptr().add(i));
                let v1 = vld1q_s16(rows.get_unchecked(k + 1).as_ptr().add(i));
                let v2 = vld1q_s16(rows.get_unchecked(k + 2).as_ptr().add(i));
                let v3 = vld1q_s16(rows.get_unchecked(k + 3).as_ptr().add(i));
                let w0 = vdup_n_s16(*w.get_unchecked(k));
                let w1 = vdup_n_s16(*w.get_unchecked(k + 1));
                let w2 = vdup_n_s16(*w.get_unchecked(k + 2));
                let w3 = vdup_n_s16(*w.get_unchecked(k + 3));
                a0l = vmlal_s16(a0l, vget_low_s16(v0), w0);
                a1l = vmlal_s16(a1l, vget_low_s16(v1), w1);
                a2l = vmlal_s16(a2l, vget_low_s16(v2), w2);
                a3l = vmlal_s16(a3l, vget_low_s16(v3), w3);
                a0h = vmlal_s16(a0h, vget_high_s16(v0), w0);
                a1h = vmlal_s16(a1h, vget_high_s16(v1), w1);
                a2h = vmlal_s16(a2h, vget_high_s16(v2), w2);
                a3h = vmlal_s16(a3h, vget_high_s16(v3), w3);
                k += 4;
            }
            while k < ky {
                let v = vld1q_s16(rows.get_unchecked(k).as_ptr().add(i));
                let wk = vdup_n_s16(*w.get_unchecked(k));
                let vl = vget_low_s16(v);
                let vh = vget_high_s16(v);
                match k & 3 {
                    0 => {
                        a0l = vmlal_s16(a0l, vl, wk);
                        a0h = vmlal_s16(a0h, vh, wk);
                    }
                    1 => {
                        a1l = vmlal_s16(a1l, vl, wk);
                        a1h = vmlal_s16(a1h, vh, wk);
                    }
                    _ => {
                        a2l = vmlal_s16(a2l, vl, wk);
                        a2h = vmlal_s16(a2h, vh, wk);
                    }
                }
                k += 1;
            }
            let acc_lo = vaddq_s32(vaddq_s32(a0l, a1l), vaddq_s32(a2l, a3l));
            let acc_hi = vaddq_s32(vaddq_s32(a0h, a1h), vaddq_s32(a2h, a3h));
            let packed = vcombine_s16(
                vqmovn_s32(vshrq_n_s32::<14>(acc_lo)),
                vqmovn_s32(vshrq_n_s32::<14>(acc_hi)),
            );
            vst1_u8(dst_row.as_mut_ptr().add(i), vqmovun_s16(packed));
            i += 8;
        }
        // Scalar tail.
        while i < n {
            let mut acc: i32 = 0;
            for k in 0..ky {
                acc += rows[k][i] as i32 * w[k] as i32;
            }
            dst_row[i] = (((acc + round2) >> 14).clamp(0, 255)) as u8;
            i += 1;
        }
    }
}

// =============================================================================
// AVX2 ports: vertical_row + horizontal_row_c3.
//
// `vmlal_n_s16(acc, vec_i16x4, scalar_i16) → i32x4` (NEON multiply-accumulate
// widening) translates to `_mm_mullo_epi32(_mm_cvtepi16_epi32(...), broadcast)`
// + `_mm_add_epi32`. We widen u8/i16 directly to i32 with `_mm_cvtepu8_epi32`
// or `_mm_cvtepi16_epi32` (SSE4.1, available inside AVX2-feature funcs) so the
// multiply stays in i32 lanes throughout — simpler than NEON's i16-widen path,
// and AVX2's `mullo_epi32` covers it in one op.
//
// Saturating narrow chain: `vqmovn_s32 + vqmovun_s16` (NEON) → `_mm_packs_epi32
// + _mm_packus_epi16` (AVX2/SSE2). Both saturate signed-i32→i16 then unsigned
// i16→u8.
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn horizontal_row_c3_avx2<I: Copy + Into<u32>>(
    src_row: &[u8],
    out: &mut [i16],
    dst_w: usize,
    kx: usize,
    xsrc: &[I],
    xw: &[i16],
    last_sx_safe: usize,
    round1: i32,
) {
    use std::arch::x86_64::*;

    // Load 4 bytes from `p`; safe variant when `p+3` is in-bounds. Returns an
    // i32x4 vector with R, G, B in lanes 0..2 and 0 in lane 3 (the 4th byte
    // padding is masked-off during the cvtepu8_epi32 widen below).
    #[inline(always)]
    unsafe fn load_px_avx2(p: *const u8) -> __m128i {
        let v = std::ptr::read_unaligned(p as *const i32);
        let v_masked = v & 0x00FF_FFFF; // zero out the 4th byte we just over-read
        _mm_cvtepu8_epi32(_mm_cvtsi32_si128(v_masked))
    }

    // Edge variant: byte-by-byte build to avoid touching `p+3` (potentially OOB).
    #[inline(always)]
    unsafe fn load_px_edge_avx2(p: *const u8) -> __m128i {
        let v32 = (*p as i32) | ((*p.add(1) as i32) << 8) | ((*p.add(2) as i32) << 16);
        _mm_cvtepu8_epi32(_mm_cvtsi32_si128(v32))
    }

    let round_v = _mm_set1_epi32(round1);
    let mut x = 0;
    // 4-wide unroll matching the NEON path: 4 independent accumulators hide
    // the ~4-cycle mullo_epi32 latency.
    while x + 4 <= dst_w {
        let b0 = x * kx;
        let b1 = (x + 1) * kx;
        let b2 = (x + 2) * kx;
        let b3 = (x + 3) * kx;
        let mut a0 = round_v;
        let mut a1 = round_v;
        let mut a2 = round_v;
        let mut a3 = round_v;
        for t in 0..kx {
            let sx0 = (*xsrc.get_unchecked(b0 + t)).into() as usize;
            let sx1 = (*xsrc.get_unchecked(b1 + t)).into() as usize;
            let sx2 = (*xsrc.get_unchecked(b2 + t)).into() as usize;
            let sx3 = (*xsrc.get_unchecked(b3 + t)).into() as usize;
            let w0 = _mm_set1_epi32(*xw.get_unchecked(b0 + t) as i32);
            let w1 = _mm_set1_epi32(*xw.get_unchecked(b1 + t) as i32);
            let w2 = _mm_set1_epi32(*xw.get_unchecked(b2 + t) as i32);
            let w3 = _mm_set1_epi32(*xw.get_unchecked(b3 + t) as i32);
            let base = src_row.as_ptr();
            let p0 = if sx0 < last_sx_safe {
                load_px_avx2(base.add(sx0 * 3))
            } else {
                load_px_edge_avx2(base.add(sx0 * 3))
            };
            let p1 = if sx1 < last_sx_safe {
                load_px_avx2(base.add(sx1 * 3))
            } else {
                load_px_edge_avx2(base.add(sx1 * 3))
            };
            let p2 = if sx2 < last_sx_safe {
                load_px_avx2(base.add(sx2 * 3))
            } else {
                load_px_edge_avx2(base.add(sx2 * 3))
            };
            let p3 = if sx3 < last_sx_safe {
                load_px_avx2(base.add(sx3 * 3))
            } else {
                load_px_edge_avx2(base.add(sx3 * 3))
            };
            a0 = _mm_add_epi32(a0, _mm_mullo_epi32(p0, w0));
            a1 = _mm_add_epi32(a1, _mm_mullo_epi32(p1, w1));
            a2 = _mm_add_epi32(a2, _mm_mullo_epi32(p2, w2));
            a3 = _mm_add_epi32(a3, _mm_mullo_epi32(p3, w3));
        }
        let s0 = _mm_packs_epi32(_mm_srai_epi32::<14>(a0), _mm_setzero_si128());
        let s1 = _mm_packs_epi32(_mm_srai_epi32::<14>(a1), _mm_setzero_si128());
        let s2 = _mm_packs_epi32(_mm_srai_epi32::<14>(a2), _mm_setzero_si128());
        let s3 = _mm_packs_epi32(_mm_srai_epi32::<14>(a3), _mm_setzero_si128());
        let o = out.as_mut_ptr().add(x * 3);
        *o = _mm_extract_epi16::<0>(s0) as i16;
        *o.add(1) = _mm_extract_epi16::<1>(s0) as i16;
        *o.add(2) = _mm_extract_epi16::<2>(s0) as i16;
        *o.add(3) = _mm_extract_epi16::<0>(s1) as i16;
        *o.add(4) = _mm_extract_epi16::<1>(s1) as i16;
        *o.add(5) = _mm_extract_epi16::<2>(s1) as i16;
        *o.add(6) = _mm_extract_epi16::<0>(s2) as i16;
        *o.add(7) = _mm_extract_epi16::<1>(s2) as i16;
        *o.add(8) = _mm_extract_epi16::<2>(s2) as i16;
        *o.add(9) = _mm_extract_epi16::<0>(s3) as i16;
        *o.add(10) = _mm_extract_epi16::<1>(s3) as i16;
        *o.add(11) = _mm_extract_epi16::<2>(s3) as i16;
        x += 4;
    }
    while x < dst_w {
        let ibase = x * kx;
        let mut acc = round_v;
        for t in 0..kx {
            let sx = (*xsrc.get_unchecked(ibase + t)).into() as usize;
            let w = _mm_set1_epi32(*xw.get_unchecked(ibase + t) as i32);
            let p = src_row.as_ptr().add(sx * 3);
            let px = if sx < last_sx_safe {
                load_px_avx2(p)
            } else {
                load_px_edge_avx2(p)
            };
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(px, w));
        }
        let sat = _mm_packs_epi32(_mm_srai_epi32::<14>(acc), _mm_setzero_si128());
        let o = out.as_mut_ptr().add(x * 3);
        *o = _mm_extract_epi16::<0>(sat) as i16;
        *o.add(1) = _mm_extract_epi16::<1>(sat) as i16;
        *o.add(2) = _mm_extract_epi16::<2>(sat) as i16;
        x += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vertical_row_avx2(rows: &[&[i16]], w: &[i16], dst_row: &mut [u8], n: usize, round2: i32) {
    use std::arch::x86_64::*;
    let ky = rows.len();
    let round_v = _mm256_set1_epi32(round2);
    let mut i = 0usize;

    // 16-lane bulk path: process 16 dst lanes per iter as two i32x8 accumulators.
    while i + 16 <= n {
        let mut acc_lo = round_v;
        let mut acc_hi = round_v;
        for k in 0..ky {
            let p = rows.get_unchecked(k).as_ptr().add(i);
            let v = _mm256_loadu_si256(p as *const __m256i); // 16 i16 lanes
            let v_lo128 = _mm256_castsi256_si128(v);
            let v_hi128 = _mm256_extracti128_si256::<1>(v);
            let v_lo = _mm256_cvtepi16_epi32(v_lo128); // 8 i32
            let v_hi = _mm256_cvtepi16_epi32(v_hi128); // 8 i32
            let wv = _mm256_set1_epi32(*w.get_unchecked(k) as i32);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_mullo_epi32(v_lo, wv));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_mullo_epi32(v_hi, wv));
        }
        let acc_lo_s = _mm256_srai_epi32::<14>(acc_lo);
        let acc_hi_s = _mm256_srai_epi32::<14>(acc_hi);
        // Saturating pack i32→i16; AVX2 packs operates per-128-bit-lane, so the
        // resulting i16 lanes are interleaved [lo_0..3, hi_0..3, lo_4..7, hi_4..7].
        // Permute 64-bit chunks via [0,2,1,3] (0xd8) to restore linear order.
        let packed_i16 = _mm256_packs_epi32(acc_lo_s, acc_hi_s);
        let packed_perm = _mm256_permute4x64_epi64::<0xd8>(packed_i16);
        let lo128 = _mm256_castsi256_si128(packed_perm);
        let hi128 = _mm256_extracti128_si256::<1>(packed_perm);
        let packed_u8 = _mm_packus_epi16(lo128, hi128);
        _mm_storeu_si128(dst_row.as_mut_ptr().add(i) as *mut __m128i, packed_u8);
        i += 16;
    }

    // 8-lane half-vector path.
    if i + 8 <= n {
        let mut acc = _mm256_set1_epi32(round2);
        for k in 0..ky {
            let p = rows.get_unchecked(k).as_ptr().add(i);
            let v = _mm_loadu_si128(p as *const __m128i); // 8 i16
            let v32 = _mm256_cvtepi16_epi32(v);
            let wv = _mm256_set1_epi32(*w.get_unchecked(k) as i32);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v32, wv));
        }
        let acc_s = _mm256_srai_epi32::<14>(acc);
        // Pack 8 i32 → 8 i16 (packs cross-input collapses to 16 i16; we need only 8).
        // Do it as: pack(acc_s, acc_s) yields [lo_0..3, lo_0..3, hi_0..3, hi_0..3];
        // permute64 [0, 2, 1, 3] → [lo_0..3, hi_0..3, dup_lo, dup_hi]; take low 128.
        let packed = _mm256_packs_epi32(acc_s, acc_s);
        let packed_perm = _mm256_permute4x64_epi64::<0xd8>(packed);
        let lo128 = _mm256_castsi256_si128(packed_perm);
        let packed_u8 = _mm_packus_epi16(lo128, _mm_setzero_si128());
        // Store 8 bytes (low half of packed_u8).
        let out64 = _mm_cvtsi128_si64(packed_u8);
        std::ptr::copy_nonoverlapping(
            &out64 as *const i64 as *const u8,
            dst_row.as_mut_ptr().add(i),
            8,
        );
        i += 8;
    }

    // Scalar tail.
    while i < n {
        let mut acc: i32 = 0;
        for k in 0..ky {
            acc += rows[k][i] as i32 * w[k] as i32;
        }
        dst_row[i] = (((acc + round2) >> 14).clamp(0, 255)) as u8;
        i += 1;
    }
}

// ──────────────────────────────────────────────────────────────────────────
// Q14 generic bilinear: one destination row.
// ──────────────────────────────────────────────────────────────────────────

/// Precomputed per-destination-column x taps for [`bilinear_row_u8`]:
/// `ofs[x]` = left source pixel index (ascending), `fx`/`fx1` = Q14 fraction and its
/// complement (`fx + fx1 == 1 << 14`).
pub(super) struct BilinearXTaps<'a> {
    pub ofs: &'a [u32],
    pub fx: &'a [u32],
    pub fx1: &'a [u32],
}

/// Q14 two-row bilinear blend for one destination row (any `C`).
///
/// `out = (((p00·fx1 + p01·fx)·fy1 + (p10·fx1 + p11·fx)·fy) + round) >> 28`.
#[inline(always)]
pub(super) fn bilinear_row_u8<const C: usize>(
    row0: &[u8],
    row1: &[u8],
    x: &BilinearXTaps<'_>,
    fy: u32,
    fy1: u32,
    dst_row: &mut [u8],
) {
    let start = if C == 1 {
        bilinear_row_c1_simd(row0, row1, x, fy, fy1, dst_row)
    } else {
        0
    };
    let x_tail = BilinearXTaps {
        ofs: &x.ofs[start..],
        fx: &x.fx[start..],
        fx1: &x.fx1[start..],
    };
    bilinear_row_u8_scalar::<C>(row0, row1, &x_tail, fy, fy1, &mut dst_row[start * C..]);
}

/// Single-channel outputs done with SIMD; returns the first one left.
#[inline(always)]
fn bilinear_row_c1_simd(
    row0: &[u8],
    row1: &[u8],
    x: &BilinearXTaps<'_>,
    fy: u32,
    fy1: u32,
    dst_row: &mut [u8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let mut done = 0;
        if crate::simd::cpu_features().has_avx2 {
            // SAFETY: `has_avx2` checked above.
            done = unsafe { bilinear_row_c1_avx2(row0, row1, x, fy, fy1, dst_row) };
        }
        let x_rem = BilinearXTaps {
            ofs: &x.ofs[done..],
            fx: &x.fx[done..],
            fx1: &x.fx1[done..],
        };
        // SAFETY: SSE2 is part of x86_64; every access is bounds-checked.
        return done
            + unsafe { bilinear_row_c1_sse2(row0, row1, &x_rem, fy, fy1, &mut dst_row[done..]) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { bilinear_row_c1_neon(row0, row1, x, fy, fy1, dst_row) };
    }
    #[allow(unreachable_code)]
    {
        let _ = (row0, row1, x, fy, fy1, dst_row);
        0
    }
}

/// Eight outputs per step, the same integers as [`bilinear_row_u8_scalar`].
/// `pmaddwd` gives `top = p00·fx1 + p01·fx < 2^22` (and `bot`) exactly; the
/// vertical blend would overflow i32, so it splits `top = th·2^14 + tl`:
/// `(top·fy1 + bot·fy + 2^27) >> 28 == (H + ((L + 2^27) >> 14)) >> 14` with
/// `H = th·fy1 + bh·fy < 2^23` and `L = tl·fy1 + bl·fy < 2^28` (floor of a
/// floor quotient), both one more `pmaddwd`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn bilinear_row_c1_sse2(
    row0: &[u8],
    row1: &[u8],
    x: &BilinearXTaps<'_>,
    fy: u32,
    fy1: u32,
    dst_row: &mut [u8],
) -> usize {
    use std::arch::x86_64::*;
    const STEP: usize = 8;
    let n = dst_row
        .len()
        .min(x.ofs.len())
        .min(x.fx.len())
        .min(x.fx1.len());
    let low14 = _mm_set1_epi32((1 << 14) - 1);
    let round = _mm_set1_epi32(1 << 27);
    // (fy1, fy) as i16 pairs; both <= 2^14.
    let wy = _mm_set1_epi32((fy1 | (fy << 16)) as i32);
    let zero = _mm_setzero_si128();
    let pairs = |row: &[u8], ofs: &[u32]| -> __m128i {
        let mut buf = [0u16; STEP];
        for (b, &o) in buf.iter_mut().zip(ofs) {
            let o = o as usize;
            *b = u16::from_le_bytes([row[o], row[o + 1]]);
        }
        _mm_loadu_si128(buf.as_ptr() as *const __m128i)
    };
    let mut i = 0;
    while i + STEP <= n {
        let ofs = &x.ofs[i..i + STEP];
        // (fx1, fx) i16 pairs per output.
        let fx1 = _mm_packs_epi32(
            _mm_loadu_si128(x.fx1.as_ptr().add(i) as *const __m128i),
            _mm_loadu_si128(x.fx1.as_ptr().add(i + 4) as *const __m128i),
        );
        let fx = _mm_packs_epi32(
            _mm_loadu_si128(x.fx.as_ptr().add(i) as *const __m128i),
            _mm_loadu_si128(x.fx.as_ptr().add(i + 4) as *const __m128i),
        );
        let (wx_lo, wx_hi) = (_mm_unpacklo_epi16(fx1, fx), _mm_unpackhi_epi16(fx1, fx));
        let (a, b) = (pairs(row0, ofs), pairs(row1, ofs));
        let mut out = [zero; 2];
        for (half, wx) in [(0, wx_lo), (1, wx_hi)] {
            let (pa, pb) = if half == 0 {
                (_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero))
            } else {
                (_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero))
            };
            let top = _mm_madd_epi16(pa, wx);
            let bot = _mm_madd_epi16(pb, wx);
            let hi = _mm_or_si128(
                _mm_srli_epi32::<14>(top),
                _mm_slli_epi32::<16>(_mm_srli_epi32::<14>(bot)),
            );
            let lo = _mm_or_si128(
                _mm_and_si128(top, low14),
                _mm_slli_epi32::<16>(_mm_and_si128(bot, low14)),
            );
            let h = _mm_madd_epi16(hi, wy);
            let l = _mm_srli_epi32::<14>(_mm_add_epi32(_mm_madd_epi16(lo, wy), round));
            out[half] = _mm_srli_epi32::<14>(_mm_add_epi32(h, l));
        }
        let v = _mm_packus_epi16(_mm_packs_epi32(out[0], out[1]), zero);
        _mm_storel_epi64(dst_row.as_mut_ptr().add(i) as *mut __m128i, v);
        i += STEP;
    }
    i
}

/// Sixteen outputs per step using the same Q14 `pmaddwd` split as
/// [`bilinear_row_c1_sse2`]. Each 8-output half whose taps fit a 32-column
/// window gathers in registers via `vpshufb`; wider-span or edge chunks
/// delegate to [`bilinear_row_c1_sse2`]. Returns how many outputs are done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bilinear_row_c1_avx2(
    row0: &[u8],
    row1: &[u8],
    x: &BilinearXTaps<'_>,
    fy: u32,
    fy1: u32,
    dst_row: &mut [u8],
) -> usize {
    use std::arch::x86_64::*;
    let low14 = _mm256_set1_epi32((1 << 14) - 1);
    let round = _mm256_set1_epi32(1 << 27);
    let wy = _mm256_set1_epi32((fy1 | (fy << 16)) as i32);
    let zero = _mm256_setzero_si256();
    let (ones16, bit16) = (_mm256_set1_epi16(1), _mm256_set1_epi8(0x10));
    let sixteen = _mm256_set1_epi8(16);
    let pack16 = |s: &[u32; 16]| {
        let p = s.as_ptr();
        // SAFETY: `s` holds 16 `u32`s.
        let ab = unsafe {
            _mm256_packs_epi32(
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(8).cast()),
            )
        };
        _mm256_permute4x64_epi64::<0xD8>(ab)
    };
    let fits = |o: &[u32]| {
        let b = o[0] as usize;
        o[7] >= o[0]
            && o[7] - o[0] <= 30
            && b.checked_add(32)
                .is_some_and(|e| e <= row0.len().min(row1.len()))
    };
    let taps = x
        .ofs
        .as_chunks::<16>()
        .0
        .iter()
        .zip(x.fx.as_chunks::<16>().0);
    let taps = taps.zip(x.fx1.as_chunks::<16>().0);
    let mut done = 0;
    for (d, ((ofs, fx), fx1)) in dst_row.as_chunks_mut::<16>().0.iter_mut().zip(taps) {
        done += 16;
        if !(fits(&ofs[..8]) && fits(&ofs[8..])) {
            let chunk = BilinearXTaps { ofs, fx, fx1 };
            // SAFETY: SSE2 is implied by AVX2; `d` and `chunk` have length 16.
            unsafe { bilinear_row_c1_sse2(row0, row1, &chunk, fy, fy1, d) };
            continue;
        }
        let (b0, b1) = (ofs[0] as usize, ofs[8] as usize);
        // SAFETY: `ofs` holds 16 `u32`s.
        let (o0, o1) = unsafe {
            (
                _mm256_loadu_si256(ofs.as_ptr().cast()),
                _mm256_loadu_si256(ofs.as_ptr().add(8).cast()),
            )
        };
        let o0 = _mm256_sub_epi32(o0, _mm256_set1_epi32(b0 as i32));
        let o1 = _mm256_sub_epi32(o1, _mm256_set1_epi32(b1 as i32));
        let o16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(o0, o1));
        let idx = _mm256_or_si256(o16, _mm256_slli_epi16::<8>(_mm256_add_epi16(o16, ones16)));
        let idx_lo = _mm256_or_si256(idx, _mm256_slli_epi16::<3>(_mm256_and_si256(idx, bit16)));
        let idx_hi = _mm256_sub_epi8(idx, sixteen);
        let load16 = |p: *const u8, off: usize| {
            // SAFETY: `fits` verified `b0 + 32 <= row.len()` and `b1 + 32 <= row.len()`.
            unsafe {
                _mm256_set_m128i(
                    _mm_loadu_si128(p.add(b1 + off).cast()),
                    _mm_loadu_si128(p.add(b0 + off).cast()),
                )
            }
        };
        let lookup = |row: &[u8]| {
            let p = row.as_ptr();
            _mm256_or_si256(
                _mm256_shuffle_epi8(load16(p, 0), idx_lo),
                _mm256_shuffle_epi8(load16(p, 16), idx_hi),
            )
        };
        let (a, b) = (lookup(row0), lookup(row1));
        let (fx1_v, fx_v) = (pack16(fx1), pack16(fx));
        let blend = |pa, pb, wx| {
            let (top, bot) = (_mm256_madd_epi16(pa, wx), _mm256_madd_epi16(pb, wx));
            let pair = |x, y| _mm256_or_si256(x, _mm256_slli_epi32::<16>(y));
            let hi = pair(_mm256_srli_epi32::<14>(top), _mm256_srli_epi32::<14>(bot));
            let lo = pair(_mm256_and_si256(top, low14), _mm256_and_si256(bot, low14));
            let h = _mm256_madd_epi16(hi, wy);
            let l = _mm256_srli_epi32::<14>(_mm256_add_epi32(_mm256_madd_epi16(lo, wy), round));
            _mm256_srli_epi32::<14>(_mm256_add_epi32(h, l))
        };
        let out0 = blend(
            _mm256_unpacklo_epi8(a, zero),
            _mm256_unpacklo_epi8(b, zero),
            _mm256_unpacklo_epi16(fx1_v, fx_v),
        );
        let out1 = blend(
            _mm256_unpackhi_epi8(a, zero),
            _mm256_unpackhi_epi8(b, zero),
            _mm256_unpackhi_epi16(fx1_v, fx_v),
        );
        let p16 = _mm256_packs_epi32(out0, out1);
        let p8 = _mm_packus_epi16(
            _mm256_castsi256_si128(p16),
            _mm256_extracti128_si256::<1>(p16),
        );
        // SAFETY: `d` holds 16 `u8`s.
        unsafe { _mm_storeu_si128(d.as_mut_ptr().cast(), p8) };
    }
    done
}

/// Eight outputs per step, the same integers as [`bilinear_row_u8_scalar`]: the
/// horizontal sums fit `u32`, the vertical blend is widened to `u64`. Eight taps
/// spanning at most 32 columns are picked from one table lookup; other groups
/// take the scalar row. Returns how many outputs are done.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn bilinear_row_c1_neon(
    row0: &[u8],
    row1: &[u8],
    x: &BilinearXTaps<'_>,
    fy: u32,
    fy1: u32,
    dst_row: &mut [u8],
) -> usize {
    use std::arch::aarch64::*;
    let narrow = |w: &[u32; 8]| {
        // SAFETY: `w` holds eight `u32`s.
        let w = unsafe { vld1q_u32_x2(w.as_ptr()) };
        vmovn_high_u32(vmovn_u32(w.0), w.1)
    };
    let blend = |top: uint32x4_t, bot: uint32x4_t| {
        let low = vmull_n_u32(vget_low_u32(top), fy1);
        let low = vmlal_n_u32(low, vget_low_u32(bot), fy);
        let high = vmlal_high_n_u32(vmull_high_n_u32(top, fy1), bot, fy);
        vmovn_u32(vrshrn_high_n_u64::<28>(vrshrn_n_u64::<28>(low), high))
    };
    let taps = x.ofs.as_chunks::<8>().0.iter();
    let taps = taps
        .zip(x.fx.as_chunks::<8>().0)
        .zip(x.fx1.as_chunks::<8>().0);
    let mut done = 0;
    for (d, ((ofs, fx), fx1)) in dst_row.as_chunks_mut::<8>().0.iter_mut().zip(taps) {
        done += 8;
        let columns = ofs[0] as usize..ofs[0] as usize + 32;
        let (Some(row0), Some(row1), true) = (
            row0.get(columns.clone()),
            row1.get(columns),
            ofs[7] <= ofs[0] + 30,
        ) else {
            let x = BilinearXTaps { ofs, fx, fx1 };
            bilinear_row_u8_scalar::<1>(row0, row1, &x, fy, fy1, d);
            continue;
        };
        let left = vmovn_u16(vsubq_u16(narrow(ofs), vdupq_n_u16(ofs[0] as u16)));
        let right = vadd_u8(left, vdup_n_u8(1));
        let (fx, fx1) = (narrow(fx), narrow(fx1));
        let horizontal = |row: &[u8]| {
            // SAFETY: `row` holds the 32 bytes of `columns`.
            let row = unsafe { vld1q_u8_x2(row.as_ptr()) };
            let left = vmovl_u8(vqtbl2_u8(row, left));
            let right = vmovl_u8(vqtbl2_u8(row, right));
            let low = vmull_u16(vget_low_u16(left), vget_low_u16(fx1));
            let low = vmlal_u16(low, vget_low_u16(right), vget_low_u16(fx));
            (low, vmlal_high_u16(vmull_high_u16(left, fx1), right, fx))
        };
        let (top, bot) = (horizontal(row0), horizontal(row1));
        let out = vcombine_u16(blend(top.0, bot.0), blend(top.1, bot.1));
        // SAFETY: `d` holds eight `u8`s.
        unsafe { vst1_u8(d.as_mut_ptr(), vmovn_u16(out)) };
    }
    done
}

#[inline]
fn bilinear_row_u8_scalar<const C: usize>(
    row0: &[u8],
    row1: &[u8],
    x: &BilinearXTaps<'_>,
    fy: u32,
    fy1: u32,
    dst_row: &mut [u8],
) {
    let round = 1u64 << 27;
    let dst_w = dst_row.len() / C;
    for xi_dst in 0..dst_w {
        let xi = x.ofs[xi_dst] as usize;
        let fx = x.fx[xi_dst] as u64;
        let fx1 = x.fx1[xi_dst] as u64;
        let off = xi * C;
        for ch in 0..C {
            let p00 = row0[off + ch] as u64;
            let p01 = row0[off + C + ch] as u64;
            let p10 = row1[off + ch] as u64;
            let p11 = row1[off + C + ch] as u64;
            let top = p00 * fx1 + p01 * fx;
            let bot = p10 * fx1 + p11 * fx;
            dst_row[xi_dst * C + ch] = ((top * fy1 as u64 + bot * fy as u64 + round) >> 28) as u8;
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// Nearest: one destination row.
// ──────────────────────────────────────────────────────────────────────────

/// Nearest-neighbour column map whose entries are all `< src_w` — the
/// invariant the unchecked row copies below rely on. Only constructible via
/// [`NearestXMap::new`], which clamps every entry into range.
pub(super) struct NearestXMap {
    xmap: Vec<usize>,
    src_w: usize,
    /// Length of the leading run of entries `< src_w - 1` (not the last
    /// source pixel): their 3-byte pixel can be moved with a 4-byte load.
    /// The map is monotonic, so this is every entry but the trailing
    /// last-pixel ones; it is computed by scanning, so it holds for any map.
    word_prefix: usize,
}

impl NearestXMap {
    /// Wrap a column map, clamping entries to `src_w - 1`. `src_w == 0`
    /// yields an empty map (nothing can be sampled).
    pub(super) fn new(mut xmap: Vec<usize>, src_w: usize) -> Self {
        if src_w == 0 {
            xmap.clear();
        } else {
            for x in xmap.iter_mut() {
                *x = (*x).min(src_w - 1);
            }
        }
        let word_prefix = xmap.iter().take_while(|&&xi| xi + 1 < src_w).count();
        Self {
            xmap,
            src_w,
            word_prefix,
        }
    }
}

/// LUT-gather nearest-neighbour copy for one destination row (any `C`).
/// `xmap[x]` = source pixel index for destination column `x`.
///
/// Rows with `src_row.len() < src_w * C` or `dst_row.len() != xmap.len() * C`
/// are left untouched (never produced by the callers).
#[inline(always)]
pub(super) fn nearest_row_u8<const C: usize>(
    src_row: &[u8],
    xmap: &NearestXMap,
    dst_row: &mut [u8],
) {
    // O(1) per row: with every entry `< src_w` (type invariant) and the row
    // holding `src_w` pixels, each `C`-byte source read is in bounds.
    if src_row.len() < xmap.src_w * C || dst_row.len() != xmap.xmap.len() * C {
        return;
    }
    // Irregular gather — SIMD gathers don't beat wide scalar moves here, so the
    // fast path is word-sized loads/stores instead of per-byte copies:
    // 3-channel pixels move as one overlapping u32 (write 4, next pixel
    // overwrites the spare byte), 4-channel as an exact u32.
    match C {
        // SAFETY (both arms): every entry is `< src_w` (`NearestXMap`
        // invariant), the first `word_prefix` entries are `< src_w - 1`
        // (computed by `NearestXMap::new`), `src_row.len() >= src_w * C` and
        // `dst_row.len() == xmap.len() * C` (both checked above).
        3 => unsafe { nearest_row_u8_w4_c3(src_row, &xmap.xmap, xmap.word_prefix, dst_row) },
        4 => unsafe { nearest_row_u8_w4_c4(src_row, &xmap.xmap, dst_row) },
        _ => nearest_row_u8_scalar::<C>(src_row, &xmap.xmap, dst_row),
    }
}

#[inline]
fn nearest_row_u8_scalar<const C: usize>(src_row: &[u8], xmap: &[usize], dst_row: &mut [u8]) {
    for (x, xi) in xmap.iter().enumerate() {
        let so = xi * C;
        let d_o = x * C;
        dst_row[d_o..d_o + C].copy_from_slice(&src_row[so..so + C]);
    }
}

/// RGB pixels via overlapping 4-byte moves: load u32 / store u32 per pixel (the
/// spare byte is overwritten by the next, strictly-left-to-right pixel). The
/// last destination pixel, and source pixels whose 4-byte read would spill
/// past the row (the last source pixel), move exactly 3 bytes. The split is
/// decided once per row, so both loops are branch-free.
///
/// # Safety
///
/// - `dst_row.len() == xmap.len() * 3`;
/// - the first `word_prefix` entries of `xmap` satisfy
///   `xi * 3 + 4 <= src_row.len()` (e.g. `xi + 1 < src_w` with
///   `src_row.len() >= src_w * 3`);
/// - the remaining entries are valid pixels of `src_row` (checked copies).
#[inline]
unsafe fn nearest_row_u8_w4_c3(
    src_row: &[u8],
    xmap: &[usize],
    word_prefix: usize,
    dst_row: &mut [u8],
) {
    debug_assert_eq!(dst_row.len(), xmap.len() * 3);
    let Some(last) = xmap.len().checked_sub(1) else {
        return;
    };
    // The last destination pixel always takes the exact 3-byte path, so every
    // 4-byte store below ends at `x*3 + 4 <= (dst_w-1)*3 + 1 + 3 <= dst_row.len()`.
    let words = word_prefix.min(last);
    let sp = src_row.as_ptr();
    let dp = dst_row.as_mut_ptr();
    for (x, &xi) in xmap[..words].iter().enumerate() {
        debug_assert!(xi * 3 + 4 <= src_row.len());
        // SAFETY: `x < word_prefix` ⇒ `xi*3 + 4 <= src_row.len()` (contract),
        // and `x < dst_w - 1` ⇒ `x*3 + 4 <= dst_row.len()` (see above). The
        // buffers are distinct (`&` vs `&mut`), so they do not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(sp.add(xi * 3), dp.add(x * 3), 4);
        }
    }
    for (x, &xi) in xmap.iter().enumerate().skip(words) {
        dst_row[x * 3..x * 3 + 3].copy_from_slice(&src_row[xi * 3..xi * 3 + 3]);
    }
}

/// RGBA pixels as exact 4-byte moves.
///
/// # Safety
///
/// Every `xmap` entry must satisfy `xi * 4 + 4 <= src_row.len()`, and
/// `dst_row.len() >= xmap.len() * 4` (see `nearest_row_u8`, which guarantees
/// both via `NearestXMap` and its length checks).
#[inline]
unsafe fn nearest_row_u8_w4_c4(src_row: &[u8], xmap: &[usize], dst_row: &mut [u8]) {
    debug_assert!(xmap.iter().all(|&xi| xi * 4 + 4 <= src_row.len()));
    debug_assert!(dst_row.len() >= xmap.len() * 4);
    let sp = src_row.as_ptr();
    let dp = dst_row.as_mut_ptr();
    for (x, &xi) in xmap.iter().enumerate() {
        // SAFETY: `xi*4 + 4 <= src_row.len()` and
        // `x*4 + 4 <= xmap.len()*4 <= dst_row.len()` by this function's contract.
        unsafe {
            core::ptr::copy_nonoverlapping(sp.add(xi * 4), dp.add(x * 4), 4);
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────
// Packed UYVY rows.
// ──────────────────────────────────────────────────────────────────────────

/// Nearest-neighbour gather of one packed UYVY row. Each entry of `groups` holds
/// the source byte offsets `[u, y0, y1]` of one destination `U Y0 V Y1` group.
#[inline]
pub(super) fn nearest_row_uyvy(src_row: &[u8], groups: &[[usize; 3]], dst_row: &mut [u8]) {
    for (px, &[u, y0, y1]) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(groups) {
        *px = [src_row[u], src_row[y0], src_row[u + 2], src_row[y1]];
    }
}

/// Split one packed UYVY row into `planes`, which has the same length and holds
/// the row's Y samples, then U, then V (`w`, `w / 2` and `w / 2` bytes).
#[inline]
pub(super) fn planes_from_uyvy_row(src_row: &[u8], planes: &mut [u8]) {
    let (y, uv) = planes.split_at_mut(src_row.len() / 2);
    let (u, v) = uv.split_at_mut(src_row.len() / 4);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    let done = unsafe { planes_from_uyvy_row_neon(src_row, y, u, v) };
    #[cfg(target_arch = "x86_64")]
    let done = if crate::simd::cpu_features().has_avx2 {
        // SAFETY: `has_avx2` checked above.
        unsafe { planes_from_uyvy_row_avx2(src_row, y, u, v) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    let luma = y[done * 2..].as_chunks_mut::<2>().0.iter_mut();
    let groups = src_row[done * 4..].as_chunks::<4>().0.iter();
    let chroma = u[done..].iter_mut().zip(&mut v[done..]);
    for ((px, y), (u, v)) in groups.zip(luma).zip(chroma) {
        [*u, y[0], *v, y[1]] = *px;
    }
}

/// Sixteen `U Y0 V Y1` groups per step; returns how many groups are done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn planes_from_uyvy_row_avx2(src: &[u8], y: &mut [u8], u: &mut [u8], v: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        1, 3, 5, 7, 9, 11, 13, 15, 0, 4, 8, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 4, 8,
        12, 2, 6, 10, 14,
    );
    let uv_perm = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
    let luma = y.as_chunks_mut::<32>().0.iter_mut();
    let chroma = u
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(v.as_chunks_mut::<16>().0);
    let mut done = 0;
    for ((px, y), (u, v)) in src.as_chunks::<64>().0.iter().zip(luma).zip(chroma) {
        // SAFETY: `px` holds 64 bytes, `y` 32, `u` and `v` 16 each.
        unsafe {
            let a = _mm256_shuffle_epi8(_mm256_loadu_si256(px.as_ptr().cast()), shuf);
            let b = _mm256_shuffle_epi8(_mm256_loadu_si256(px.as_ptr().add(32).cast()), shuf);
            let y_vec = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(a, b));
            let uv = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a, b), uv_perm);
            _mm256_storeu_si256(y.as_mut_ptr().cast(), y_vec);
            _mm_storeu_si128(u.as_mut_ptr().cast(), _mm256_castsi256_si128(uv));
            _mm_storeu_si128(v.as_mut_ptr().cast(), _mm256_extracti128_si256::<1>(uv));
        }
        done += 16;
    }
    done
}

/// Sixteen `U Y0 V Y1` groups per step; returns how many groups are done.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn planes_from_uyvy_row_neon(src: &[u8], y: &mut [u8], u: &mut [u8], v: &mut [u8]) -> usize {
    use std::arch::aarch64::*;
    let luma = y.as_chunks_mut::<32>().0.iter_mut();
    let chroma = u.as_chunks_mut::<16>().0.iter_mut();
    let chroma = chroma.zip(v.as_chunks_mut::<16>().0);
    let mut done = 0;
    for ((px, y), (u, v)) in src.as_chunks::<64>().0.iter().zip(luma).zip(chroma) {
        // SAFETY: `px` holds 64 bytes, `y` 32, `u` and `v` 16 each.
        unsafe {
            let px = vld4q_u8(px.as_ptr());
            vst2q_u8(y.as_mut_ptr(), uint8x16x2_t(px.1, px.3));
            vst1q_u8(u.as_mut_ptr(), px.0);
            vst1q_u8(v.as_mut_ptr(), px.2);
        }
        done += 16;
    }
    done
}

/// Inverse of [`planes_from_uyvy_row`].
#[inline]
pub(super) fn uyvy_row_from_planes(planes: &[u8], dst_row: &mut [u8]) {
    let (y, uv) = planes.split_at(dst_row.len() / 2);
    let (u, v) = uv.split_at(dst_row.len() / 4);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    let done = unsafe { uyvy_row_from_planes_neon(y, u, v, dst_row) };
    #[cfg(target_arch = "x86_64")]
    let done = if crate::simd::cpu_features().has_avx2 {
        // SAFETY: `has_avx2` checked above.
        unsafe { uyvy_row_from_planes_avx2(y, u, v, dst_row) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    let luma = y[done * 2..].as_chunks::<2>().0.iter();
    let groups = dst_row[done * 4..].as_chunks_mut::<4>().0.iter_mut();
    let chroma = u[done..].iter().zip(&v[done..]);
    for ((px, y), (u, v)) in groups.zip(luma).zip(chroma) {
        *px = [*u, y[0], *v, y[1]];
    }
}

/// Sixteen `U Y0 V Y1` groups per step; returns how many groups are done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn uyvy_row_from_planes_avx2(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    let luma = y.as_chunks::<32>().0.iter();
    let chroma = u.as_chunks::<16>().0.iter().zip(v.as_chunks::<16>().0);
    let mut done = 0;
    for ((px, y), (u, v)) in dst.as_chunks_mut::<64>().0.iter_mut().zip(luma).zip(chroma) {
        // SAFETY: `px` holds 64 bytes, `y` 32, `u` and `v` 16 each.
        unsafe {
            let yv = _mm256_loadu_si256(y.as_ptr().cast());
            let (uv_u, uv_v) = (
                _mm_loadu_si128(u.as_ptr().cast()),
                _mm_loadu_si128(v.as_ptr().cast()),
            );
            let uv = _mm256_set_m128i(_mm_unpackhi_epi8(uv_u, uv_v), _mm_unpacklo_epi8(uv_u, uv_v));
            let (p_lo, p_hi) = (_mm256_unpacklo_epi8(uv, yv), _mm256_unpackhi_epi8(uv, yv));
            _mm256_storeu_si256(
                px.as_mut_ptr().cast(),
                _mm256_permute2x128_si256::<0x20>(p_lo, p_hi),
            );
            _mm256_storeu_si256(
                px.as_mut_ptr().add(32).cast(),
                _mm256_permute2x128_si256::<0x31>(p_lo, p_hi),
            );
        }
        done += 16;
    }
    done
}

/// Sixteen `U Y0 V Y1` groups per step; returns how many groups are done.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn uyvy_row_from_planes_neon(y: &[u8], u: &[u8], v: &[u8], dst: &mut [u8]) -> usize {
    use std::arch::aarch64::*;
    let luma = y.as_chunks::<32>().0.iter();
    let chroma = u.as_chunks::<16>().0.iter().zip(v.as_chunks::<16>().0);
    let mut done = 0;
    for ((px, y), (u, v)) in dst.as_chunks_mut::<64>().0.iter_mut().zip(luma).zip(chroma) {
        // SAFETY: `px` holds 64 bytes, `y` 32, `u` and `v` 16 each.
        unsafe {
            let (y, u, v) = (
                vld2q_u8(y.as_ptr()),
                vld1q_u8(u.as_ptr()),
                vld1q_u8(v.as_ptr()),
            );
            vst4q_u8(px.as_mut_ptr(), uint8x16x4_t(u, y.0, v, y.1));
        }
        done += 16;
    }
    done
}

/// Halve two packed UYVY rows into one: each output sample is the rounded mean
/// `(a + b + c + d + 2) >> 2` of a 2x2 block of its own component. This equals
/// [`bilinear_row_u8`] with every fraction at one half.
#[inline]
pub(super) fn pyrdown_row_uyvy(row0: &[u8], row1: &[u8], dst_row: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    let done = unsafe { pyrdown_row_uyvy_neon(row0, row1, dst_row) };
    #[cfg(target_arch = "x86_64")]
    let done = if crate::simd::cpu_features().has_avx2 {
        // SAFETY: `has_avx2` checked above.
        unsafe { pyrdown_row_uyvy_avx2(row0, row1, dst_row) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    let rows = row0[done * 8..].as_chunks::<8>().0.iter();
    let rows = rows.zip(row1[done * 8..].as_chunks::<8>().0);
    for (px, (a, b)) in dst_row[done * 4..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(rows)
    {
        let sum = |i: usize, j: usize| a[i] as u16 + a[j] as u16 + b[i] as u16 + b[j] as u16;
        *px = [sum(0, 4), sum(1, 3), sum(2, 6), sum(5, 7)].map(|s| ((s + 2) >> 2) as u8);
    }
}

/// Eight output `U Y0 V Y1` groups per step; returns how many groups are done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pyrdown_row_uyvy_avx2(row0: &[u8], row1: &[u8], dst_row: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    // Pair the horizontal neighbours of each output U, Y0, V, Y1 within every
    // 8-byte block so `maddubs` sums them straight into output order.
    let shuf = _mm256_setr_epi8(
        0, 4, 1, 3, 2, 6, 5, 7, 8, 12, 9, 11, 10, 14, 13, 15, 0, 4, 1, 3, 2, 6, 5, 7, 8, 12, 9, 11,
        10, 14, 13, 15,
    );
    let (ones, twos) = (_mm256_set1_epi8(1), _mm256_set1_epi16(2));
    let avg_half = |a, b| {
        let s0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(a, shuf), ones);
        let s1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(b, shuf), ones);
        _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(s0, s1), twos))
    };
    let rows = row0
        .as_chunks::<64>()
        .0
        .iter()
        .zip(row1.as_chunks::<64>().0);
    let mut done = 0;
    for (px, (a, b)) in dst_row.as_chunks_mut::<32>().0.iter_mut().zip(rows) {
        // SAFETY: `a` and `b` hold 64 bytes each; `px` holds 32 bytes.
        unsafe {
            let lo = avg_half(
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            );
            let hi = avg_half(
                _mm256_loadu_si256(a.as_ptr().add(32).cast()),
                _mm256_loadu_si256(b.as_ptr().add(32).cast()),
            );
            let out = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(lo, hi));
            _mm256_storeu_si256(px.as_mut_ptr().cast(), out);
        }
        done += 8;
    }
    done
}

/// Eight output `U Y0 V Y1` groups per step; returns how many groups are done.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn pyrdown_row_uyvy_neon(row0: &[u8], row1: &[u8], dst_row: &mut [u8]) -> usize {
    use std::arch::aarch64::*;
    // Neighbouring chroma samples are adjacent lanes; the two luma samples of a
    // group are the same lane of two registers.
    let chroma = |a, b| vrshrn_n_u16::<2>(vpadalq_u8(vpaddlq_u8(a), b));
    let rows = row0
        .as_chunks::<64>()
        .0
        .iter()
        .zip(row1.as_chunks::<64>().0);
    let mut done = 0;
    for (px, (a, b)) in dst_row.as_chunks_mut::<32>().0.iter_mut().zip(rows) {
        // SAFETY: `a` and `b` hold 64 bytes each.
        let (a, b) = unsafe { (vld4q_u8(a.as_ptr()), vld4q_u8(b.as_ptr())) };
        let low = |v| vget_low_u8(v);
        let y_low = vaddq_u16(vaddl_u8(low(a.1), low(a.3)), vaddl_u8(low(b.1), low(b.3)));
        let y_high = vaddq_u16(vaddl_high_u8(a.1, a.3), vaddl_high_u8(b.1, b.3));
        let (y_low, y_high) = (vrshrn_n_u16::<2>(y_low), vrshrn_n_u16::<2>(y_high));
        let (y0, y1) = (vuzp1_u8(y_low, y_high), vuzp2_u8(y_low, y_high));
        let out = uint8x8x4_t(chroma(a.0, b.0), y0, chroma(a.2, b.2), y1);
        // SAFETY: `px` holds 32 bytes.
        unsafe { vst4_u8(px.as_mut_ptr(), out) };
        done += 8;
    }
    done
}

#[cfg(test)]
mod bilinear_row_tests {
    use super::super::bilinear::{bilinear_axis_lut, bilinear_tap, Q14_SCALE};
    use super::*;

    /// The dispatched single-channel row (SIMD + scalar tail) equals the scalar
    /// row byte for byte on every ORB pyramid level size and on odd widths.
    #[test]
    fn simd_c1_row_equals_scalar() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut sizes = vec![(752usize, 480usize)];
        let (mut w, mut h) = (752f32, 480f32);
        for _ in 0..7 {
            let (pw, ph) = *sizes.last().unwrap();
            (w, h) = (w / 1.2, h / 1.2);
            sizes.push((
                (w.round() as usize).min(pw - 1),
                (h.round() as usize).min(ph - 1),
            ));
        }
        let pairs: Vec<_> = sizes.windows(2).map(|p| (p[0], p[1])).collect();
        let odd = [
            ((37, 9), (29, 7)),
            ((17, 5), (9, 3)),
            ((101, 4), (64, 3)),
            ((9, 3), (17, 5)),
            ((128, 4), (32, 3)),
            ((101, 4), (17, 3)),
        ];
        for ((sw, sh), (dw, dh)) in pairs.into_iter().chain(odd) {
            let src: Vec<u8> = (0..sw * sh)
                .map(|_| {
                    x = x
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (x >> 56) as u8
                })
                .collect();
            let (ofs, fx, fx1) = bilinear_axis_lut(sw, dw);
            let taps = BilinearXTaps {
                ofs: &ofs,
                fx: &fx,
                fx1: &fx1,
            };
            for y in 0..dh {
                let (yi, fy) = bilinear_tap(y, sh as f64 / dh as f64, sh);
                let yi = yi as usize;
                let (r0, r1) = (&src[yi * sw..][..sw], &src[(yi + 1) * sw..][..sw]);
                let (mut a, mut b) = (vec![0u8; dw], vec![0u8; dw]);
                bilinear_row_u8::<1>(r0, r1, &taps, fy, Q14_SCALE - fy, &mut a);
                bilinear_row_u8_scalar::<1>(r0, r1, &taps, fy, Q14_SCALE - fy, &mut b);
                assert_eq!(a, b, "{sw}x{sh} -> {dw}x{dh} row {y}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The C=3 SIMD kernels equal the scalar one, with either column table.
    fn check_c3<I: Copy + Into<u32>>(column: impl Fn(usize) -> I) {
        const SRC_W: usize = 37;
        let noise = |i: usize| ((i as u32).wrapping_mul(0x9E37_79B1) >> 24) as u8;
        let src: Vec<u8> = (0..4 * SRC_W * 3).map(noise).collect();
        let rows: [&[u8]; 4] = std::array::from_fn(|r| &src[r * SRC_W * 3..][..SRC_W * 3]);
        // Groups of four outputs and tails; the first and the last tap of each
        // table read the last source column.
        for (dst_w, kx) in (1..=13).flat_map(|w| [1, 2, 4, 7].map(|k| (w, k))) {
            let n = dst_w * kx;
            let col = |i| SRC_W - 1 - i * (n - 1 - i) % SRC_W;
            let xsrc: Vec<I> = (0..n).map(|i| column(col(i))).collect();
            let xw: Vec<i16> = (0..n).map(|i| (noise(i + 9) as i16 - 100) * 100).collect();
            let (safe, round) = (SRC_W - 1, 1 << 13);
            let mut want = rows.map(|_| vec![i16::MIN; dst_w * 3]);
            let mut got = want.clone();
            for (r, s) in rows.into_iter().enumerate() {
                let (w, g) = (&mut want[r], &mut got[r]);
                horizontal_row_scalar::<3, I>(s, w, dst_w, kx, &xsrc, &xw, safe, round);
                horizontal_row_rgb_u8::<3, I>(s, g, dst_w, kx, &xsrc, &xw, safe, round);
            }
            assert_eq!(got, want, "one row, dst_w {dst_w}, kx {kx}");
            #[cfg(target_arch = "aarch64")]
            {
                got.iter_mut().for_each(|g| g.fill(i16::MIN));
                let outs = got.each_mut().map(|g| g.as_mut_slice());
                // SAFETY: NEON is baseline; the columns are below `SRC_W`.
                unsafe {
                    horizontal_rows_rgb_u8_x4(rows, outs, dst_w, kx, &xsrc, &xw, safe, round)
                };
                assert_eq!(got, want, "four rows, dst_w {dst_w}, kx {kx}");
            }
        }
    }

    #[test]
    fn horizontal_c3_matches_scalar_with_u16_and_u32_columns() {
        check_c3(|column| column as u16);
        check_c3(|column| column as u32);
    }

    /// Window starts run from fully left-clamped to fully right-clamped.
    fn check_c1<X: Copy + Into<u32>>(column: impl Fn(i32) -> X) {
        let noise = |i: i32| ((i as u32).wrapping_mul(0x9E37_79B1) >> 24) as u8;
        let src: Vec<u8> = (0..67).map(noise).collect();
        for kx in [1, 2, 4, 7, 8, 12, 16, 18, 24, 25] {
            let windows = (1 - kx..67).flat_map(|x0| x0..x0 + kx);
            let xsrc: Vec<X> = windows.map(|x| column(x.clamp(0, 66))).collect();
            let weight = |i| (noise(i + 9) as i16 - 100) * 100;
            let xw: Vec<i16> = (0..xsrc.len() as i32).map(weight).collect();
            let (kx, mut want) = (kx as usize, vec![i16::MIN; xsrc.len() / kx as usize]);
            let (mut got, dst_w) = (want.clone(), want.len());
            horizontal_row_scalar::<1, X>(&src, &mut want, dst_w, kx, &xsrc, &xw, 66, 1 << 13);
            horizontal_row_c1(&src, &mut got, kx, &xsrc, &xw, 1 << 13);
            assert_eq!(got, want, "kx {kx}");
        }
    }

    #[test]
    fn horizontal_c1_matches_scalar_with_u16_and_u32_columns() {
        check_c1(|column| column as u16);
        check_c1(|column| column as u32);
    }

    /// Every tail length around the SIMD steps, against per-sample definitions.
    #[test]
    fn uyvy_rows_match_their_definition() {
        let noise = |i: usize| ((i as u32).wrapping_mul(0x9E37_79B1) >> 24) as u8;
        for w in [2, 4, 6, 14, 16, 18, 30, 32, 34, 66] {
            let packed: Vec<u8> = (0..w * 2).map(noise).collect();
            let luma = (0..w).map(|x| packed[2 * x + 1]);
            let chroma = |c: usize| (0..w / 2).map(move |x| 4 * x + c);
            let chroma = chroma(0).chain(chroma(2)).map(|i| packed[i]);
            let want: Vec<u8> = luma.chain(chroma).collect();
            let (mut planes, mut repacked) = (vec![0; w * 2], vec![0; w * 2]);
            planes_from_uyvy_row(&packed, &mut planes);
            assert_eq!(planes, want, "planes, width {w}");
            uyvy_row_from_planes(&planes, &mut repacked);
            assert_eq!(repacked, packed, "packed, width {w}");

            // Halving, against the bilinear row with both fractions at one half.
            let rows: [Vec<u8>; 2] = [5, 7].map(|k| (0..w * 4).map(|i| noise(i * k)).collect());
            let mut split = [vec![0; w * 4], vec![0; w * 4]];
            for (row, planes) in rows.iter().zip(&mut split) {
                planes_from_uyvy_row(row, planes);
            }
            let ofs: Vec<u32> = (0..w as u32).map(|x| 2 * x).collect();
            let half = vec![1 << 13; w];
            let taps = BilinearXTaps {
                ofs: &ofs,
                fx: &half,
                fx1: &half,
            };
            for (from, len) in [(0, w), (w, w / 2), (w + w / 2, w / 2)] {
                let [a, b] = [0, 1].map(|r| &split[r][2 * from..][..2 * len]);
                let out = &mut planes[from..][..len];
                bilinear_row_u8_scalar::<1>(a, b, &taps, 1 << 13, 1 << 13, out);
            }
            pyrdown_row_uyvy(&rows[0], &rows[1], &mut repacked);
            let mut got = vec![0; w * 2];
            planes_from_uyvy_row(&repacked, &mut got);
            assert_eq!(got, planes, "halved, width {w}");
        }
    }
}
