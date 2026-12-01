//! Separable Gaussian blur and scale-space construction for CPU SIFT, with
//! NEON and AVX2+FMA kernels.
//!
//! # Numerics
//!
//! Bit-exact against the reference, which means reproducing two *different*
//! accumulation shapes — this is not a symmetric filter applied twice:
//!
//! ```text
//! row:    acc = s[0] * k[0];              acc = fma(s[j],          k[j], acc)
//! column: acc = fma(s[0], k[0], 0);       acc = fma(s[j] + s[-j],  k[j], acc)
//! ```
//!
//! The column pass sums the symmetric pair *before* multiplying, the row pass
//! does not. Getting that backwards changes the last bit of most outputs.
//!
//! `vfmaq_f32` and `_mm256_fmadd_ps` are exact twins of `f32::mul_add` (one
//! rounding each), so the vector and scalar paths agree by construction rather
//! than by tolerance — the border columns fall out of the vector loop and must
//! produce identical bits to the interior.

use rayon::prelude::*;

use super::refl101;

/// Least work, in pixels, worth handing a rayon task of its own.
///
/// Rayon pays a thread wake-up only when it *splits* a range; a range it does
/// not split runs inline on the caller for free. Every parallel loop in the
/// pipeline therefore sets `with_min_len` from this, so a pass splits only as
/// far as each piece still carries this much work. Without it a frame issued
/// ~140 parallel regions, most of them on octaves a few thousand pixels big,
/// and each split cost ~100 us of wake-up latency on a 28-thread WSL2 host —
/// more than the work itself, so 28 threads ran slower than one.
pub(super) const MIN_TASK_PIXELS: usize = 1 << 16;

/// `with_min_len` for a parallel loop over rows `w` pixels wide.
#[inline]
pub(super) fn min_rows(w: usize) -> usize {
    (MIN_TASK_PIXELS / w.max(1)).max(1)
}

// Falsified 2026-07-26: tiling the vertical pass into column strips so its
// `ksize`-row window fits L1 (162 KB at the base octave, so it does not) made
// the blur *slower* — 74.4 -> 79.0 ms at a 128-column strip, even with the
// reflected row bases hoisted out of the strip loop. The full-width walk feeds
// the hardware prefetcher long sequential streams, and losing that costs more
// than L1 residency returns. Do not retry without addressing the prefetcher.
// The row strips of `blur_layer` keep full-width rows for exactly that reason.

/// Scratch for one [`blur_layer`] strip. The caller owns one per strip (the
/// SIFT workspace keeps them), so a steady-state pyramid allocates nothing
/// and the memory is released with the workspace.
#[derive(Default)]
pub(super) struct StripScratch {
    /// Row-filtered rows, `2 * (2 * n2 + 1)` of them, or only the image's own
    /// rows when it is no taller than the kernel; see [`blur_strip`].
    ring: Vec<f32>,
    /// One source row with its reflected edges; see [`blur_row`].
    ext: Vec<f32>,
    /// Column-pass row offsets into `ring` and their coefficients.
    pairs: Vec<(usize, usize, f32)>,
}

/// One scale-space layer: `dst = G * src` and `dog = dst - src`.
///
/// The row and column passes are fused per strip of output rows: each task
/// row-filters the rows its strip needs into a small ring and runs
/// the column pass straight out of it, so the row-filtered plane never exists.
/// The two-pass form wrote that plane and read it back, two full-plane trips
/// through the cache hierarchy per layer, and it needed a parallel region for
/// each pass. Here a layer is one region, and with a single strip (one thread)
/// every row is filtered exactly once.
///
/// `dst = None` computes only the difference — the top layer of an octave is
/// never read except through its DoG. `dog = None` stores only the blur (the
/// octave base, which has no layer below it).
///
/// The two passes keep the reference's two different accumulation shapes (see
/// the module docs); `symmetric` pairs the row pass too, which is not what the
/// reference computes — see [`blur_row`].
///
/// Strips change only which rows are filtered when, never an expression, so the
/// result does not depend on the strip height or the thread count.
///
/// `scratch` holds one ring per strip and is grown as needed; each ring is at
/// most `2 * ksize` rows of `w` floats.
///
/// `kernel` must have odd length (the column pass needs a centre tap), and
/// `src` and each present output must hold at least `w * h` values. Every
/// caller in the pipeline guarantees both. A violation panics on a checked
/// index (debug builds assert the kernel and `src` up front); it never reads
/// or writes out of bounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn blur_layer(
    src: &[f32],
    dst: Option<&mut [f32]>,
    dog: Option<&mut [f32]>,
    w: usize,
    h: usize,
    kernel: &[f32],
    symmetric: bool,
    scratch: &mut Vec<StripScratch>,
) {
    let strip = strip_rows(w, h, kernel.len() / 2);
    blur_layer_strips(src, dst, dog, w, h, kernel, symmetric, strip, scratch);
}

/// Output rows per [`blur_layer`] task.
///
/// Each strip re-filters `2 * n2` halo rows beyond its own, so strips are only
/// as many as there are threads to run them, and never so short that the halo
/// dominates. One thread gets one strip: no halo at all.
fn strip_rows(w: usize, h: usize, n2: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    if threads == 1 {
        return h.max(1);
    }
    h.div_ceil(threads)
        .max(8 * n2)
        .max(min_rows(w))
        .clamp(1, h.max(1))
}

/// [`blur_layer`] with an explicit strip height, so tests can pin it.
#[allow(clippy::too_many_arguments)]
fn blur_layer_strips(
    src: &[f32],
    dst: Option<&mut [f32]>,
    dog: Option<&mut [f32]>,
    w: usize,
    h: usize,
    kernel: &[f32],
    symmetric: bool,
    strip: usize,
    scratch: &mut Vec<StripScratch>,
) {
    let p = w * h;
    debug_assert!(src.len() >= p);
    debug_assert!(kernel.len() % 2 == 1, "the column pass needs a centre tap");
    if p == 0 {
        return;
    }
    let strip = strip.clamp(1, h);
    let n_strips = h.div_ceil(strip);
    if scratch.len() < n_strips {
        scratch.resize_with(n_strips, StripScratch::default);
    }
    let run = |k: usize, d: Option<&mut [f32]>, g: Option<&mut [f32]>, sc: &mut StripScratch| {
        let y0 = k * strip;
        let y1 = (y0 + strip).min(h);
        match (d, g) {
            (Some(d), Some(g)) => {
                blur_strip::<true, true>(src, d, g, w, h, y0, y1, kernel, symmetric, sc)
            }
            (Some(d), None) => {
                blur_strip::<true, false>(src, d, &mut [], w, h, y0, y1, kernel, symmetric, sc)
            }
            (None, Some(g)) => {
                blur_strip::<false, true>(src, &mut [], g, w, h, y0, y1, kernel, symmetric, sc)
            }
            (None, None) => {}
        }
    };
    if n_strips == 1 {
        // Inline: no rayon entry and no per-strip bookkeeping for one strip.
        run(
            0,
            dst.map(|d| &mut d[..p]),
            dog.map(|g| &mut g[..p]),
            &mut scratch[0],
        );
        return;
    }
    // Each present output is cut straight into its strips, zipped with the
    // rings: `ceil(h / strip)` chunks of `strip` rows, one per ring. Collecting
    // the chunks first cost two allocations per layer.
    let chunk = strip * w;
    let sc = scratch[..n_strips].par_iter_mut();
    match (dst, dog) {
        (Some(d), Some(g)) => d[..p]
            .par_chunks_mut(chunk)
            .zip(g[..p].par_chunks_mut(chunk))
            .zip(sc)
            .enumerate()
            .for_each(|(k, ((d, g), sc))| run(k, Some(d), Some(g), sc)),
        (Some(d), None) => d[..p]
            .par_chunks_mut(chunk)
            .zip(sc)
            .enumerate()
            .for_each(|(k, (d, sc))| run(k, Some(d), None, sc)),
        (None, Some(g)) => g[..p]
            .par_chunks_mut(chunk)
            .zip(sc)
            .enumerate()
            .for_each(|(k, (g, sc))| run(k, None, Some(g), sc)),
        (None, None) => {}
    }
}

/// Rows `y0..y1` of one layer; `out` and `dg` hold exactly those rows.
///
/// Row-filtered rows live in a ring of `R = 2 * n2 + 1` slots, each written
/// twice — at `r % R` and `r % R + R` — so the `R` rows about any output row
/// sit contiguously at `(y - n2) % R ..`, whatever the wrap. That keeps the
/// column pass's interior a fixed stride walk, as it was over a whole plane.
/// Rows are filtered in order as the strip advances, each once; the strip's
/// first `n2` rows of halo are the only rows filtered by two tasks.
///
/// Every row the column pass reads for output `y` lies in
/// `max(0, y - n2) ..= min(h - 1, y + n2)` even after reflection (a reflected
/// row is closer to the centre than the row it replaces), and those are the
/// most recent `<= R` rows filtered, so all of them are still in the ring.
///
/// An image with `h <= R` never wraps the ring: row `i` sits in slot `i`, and
/// its one possible interior row, `y = n2`, reads rows `0 ..= 2 * n2`
/// directly. Its ring is then just its `h` rows, with no mirror copy. A short,
/// wide frame under a large sigma would otherwise hold `2 * R` rows for an
/// image of two.
#[allow(clippy::too_many_arguments)]
fn blur_strip<const STORE: bool, const DOG: bool>(
    src: &[f32],
    out: &mut [f32],
    dg: &mut [f32],
    w: usize,
    h: usize,
    y0: usize,
    y1: usize,
    kernel: &[f32],
    symmetric: bool,
    sc: &mut StripScratch,
) {
    let n2 = kernel.len() / 2;
    let r = 2 * n2 + 1;
    let mirror = h > r;
    let ring_rows = if mirror { 2 * r } else { h };
    if sc.ring.len() < ring_rows * w {
        sc.ring.resize(ring_rows * w, 0.0);
    }
    let StripScratch { ring, ext, pairs } = sc;
    let ring = &mut ring[..ring_rows * w];
    let hh = h as i64;
    let mut next = y0.saturating_sub(n2);
    for y in y0..y1 {
        let need = (y + n2).min(h - 1);
        while next <= need {
            let slot = next % r;
            blur_row(
                &src[next * w..next * w + w],
                &mut ring[slot * w..slot * w + w],
                n2,
                kernel,
                symmetric,
                ext,
            );
            if mirror {
                ring.copy_within(slot * w..slot * w + w, (slot + r) * w);
            }
            next += 1;
        }

        let interior = y >= n2 && y + n2 < h;
        pairs.clear();
        let c0 = if interior {
            let c = (y - n2) % r + n2;
            for j in 1..=n2 {
                pairs.push(((c + j) * w, (c - j) * w, kernel[n2 + j]));
            }
            c * w
        } else {
            for j in 1..=n2 {
                let a = refl101(y as i64 + j as i64, hh) % r;
                let b = refl101(y as i64 - j as i64, hh) % r;
                pairs.push((a * w, b * w, kernel[n2 + j]));
            }
            (y % r) * w
        };
        let o = (y - y0) * w;
        let (orow, grow): (&mut [f32], &mut [f32]) = (
            if STORE { &mut out[o..o + w] } else { &mut [] },
            if DOG { &mut dg[o..o + w] } else { &mut [] },
        );
        // SAFETY: `c0` and every `pairs` offset are ring slots below
        // `ring_rows`, so each names a whole row of `ring` (`ring_rows * w`
        // long). With the mirror, slots are `< 2 * r`, and on the interior
        // path they are `c0 ± j*w` with `c0 = (base + n2) * w` and
        // `base + 2 * n2 < 2 * r`. Without it (`h <= r`) every slot is a row
        // index `< h`. `pairs` holds `n2` entries, and building it indexed
        // `kernel[n2 + j]` (checked) for each `j <= n2`, so
        // `kernel.len() > 2 * n2`. `orow`/`grow` are `w` long when their flag
        // is set, as is the `src` row.
        unsafe {
            column_row::<STORE, DOG>(
                ring,
                orow,
                &src[y * w..y * w + w],
                grow,
                w,
                c0,
                interior,
                n2,
                kernel,
                pairs,
            )
        };
    }
}

/// Row (horizontal) filter of one row, optionally exploiting the kernel's
/// symmetry.
///
/// The interior is vectorised with unaligned loads: the taps are consecutive,
/// so tap `j` for lanes `x..x+k` is just the source vector at `x - n2 + j`.
///
/// `symmetric` halves the multiply-adds by folding tap pairs before the
/// multiply — `(s[n2-j] + s[n2+j]) * k[n2+j]` — which is what a normal
/// implementation does and what the *column* pass already does. It is not the
/// default because the reference's row filter does **not** pair: it
/// accumulates all `ksize` taps individually, and reproducing that rounding is
/// what makes this bit-exact.
#[inline]
fn blur_row(
    s: &[f32],
    d: &mut [f32],
    n2: usize,
    kernel: &[f32],
    symmetric: bool,
    ext: &mut Vec<f32>,
) {
    let w = s.len();
    // The vector interiors read `kernel.len()` taps from `x - n2`, so they
    // need exactly `2 * n2 + 1`. Every caller passes `n2 = kernel.len() / 2`
    // of an odd kernel; anything else takes the checked border loop below.
    if w > 2 * n2 && kernel.len() == 2 * n2 + 1 {
        // Materialise the reflected edges once and run the vector interior
        // over the whole row (FilterEngine's shape). The old border loops paid
        // `ksize` scalar serial-latency FMAs and a `refl101` per TAP per border
        // pixel — ~872 scalar taps/row at the default config, a third of the
        // whole vector interior's cost, and the ratio doubles each octave.
        // `row_interior` over the extended row computes the identical
        // seed-then-ascending-FMA expression on the identical tap values, so
        // this is bit-exact.
        ext.resize(w + 2 * n2, 0.0);
        ext[n2..n2 + w].copy_from_slice(s);
        let wi = w as i64;
        for t in 0..n2 {
            ext[t] = s[refl101(t as i64 - n2 as i64, wi)];
            ext[n2 + w + t] = s[refl101((w + t) as i64, wi)];
        }
        if symmetric {
            // The borders keep `row_border`'s unpaired form, as they always
            // had in this mode, but read the reflected taps from `ext` through
            // the vector interior instead of a `refl101` per tap. Output `x`
            // centres on `ext[x + n2]`, hence the `x0` offsets.
            //
            // SAFETY: `ext` is `w + 2 * n2` long, `w > 2 * n2`, and
            // `kernel.len() == 2 * n2 + 1`. Each call's `x0 >= n2` and
            // `x0 + d.len() + n2` is `2*n2 + n2`, `w + n2` and `w + 2*n2` —
            // all within `ext`.
            unsafe {
                row_interior(ext, &mut d[..n2], n2, n2, kernel);
                row_interior_sym(ext, &mut d[n2..w - n2], 2 * n2, n2, kernel);
                row_interior(ext, &mut d[w - n2..], w, n2, kernel);
            }
        } else {
            // SAFETY: as above, `n2 + w + n2 == ext.len()` and
            // `kernel.len() == 2 * n2 + 1`.
            unsafe { row_interior(ext, d, n2, n2, kernel) };
        }
        return;
    }
    // Narrower than the kernel, or a kernel the vector interior cannot take:
    // every column goes through the checked border path.
    for (x, out) in d.iter_mut().enumerate() {
        *out = row_border(s, w, x, n2, kernel);
    }
}

#[inline]
fn row_border(s: &[f32], w: usize, x: usize, n2: usize, kernel: &[f32]) -> f32 {
    let n = w as i64;
    let mut acc = s[refl101(x as i64 - n2 as i64, n)] * kernel[0];
    for (j, &c) in kernel.iter().enumerate().skip(1) {
        acc = s[refl101(x as i64 - n2 as i64 + j as i64, n)].mul_add(c, acc);
    }
    acc
}

/// # Safety
///
/// `s` must hold `x0 - n2 .. x0 + d.len() + n2`: `x0 >= n2` and
/// `x0 + d.len() + n2 <= s.len()`, and `kernel.len() == 2 * n2 + 1` so the
/// taps stay inside that range. The vector body loads without bounds checks.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn row_interior(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    debug_assert!(x0 >= n2 && x0 + d.len() + n2 <= s.len() && kernel.len() == 2 * n2 + 1);
    use std::arch::aarch64::*;
    let len = d.len();
    let mut i = 0usize;
    // Four output vectors per iteration, each with its OWN accumulator.
    //
    // The tap order within any one output is untouched, so this stays bit-exact;
    // what it buys is four independent dependency chains. With a single
    // accumulator the loop is `acc = fma(acc, ...)` repeated `ksize` times, and
    // at ~4-cycle FMA latency that is latency-bound, not throughput-bound:
    // measured 0.98 vector ops/cycle against the ~2 this core can sustain.
    // SAFETY: the caller's interior bounds and `kernel.len() == 2 * n2 + 1`
    // keep every load inside the row.
    unsafe {
        while i + 16 <= len {
            let b = s.as_ptr().add(x0 + i - n2);
            let k0 = kernel[0];
            let mut a0 = vmulq_n_f32(vld1q_f32(b), k0);
            let mut a1 = vmulq_n_f32(vld1q_f32(b.add(4)), k0);
            let mut a2 = vmulq_n_f32(vld1q_f32(b.add(8)), k0);
            let mut a3 = vmulq_n_f32(vld1q_f32(b.add(12)), k0);
            for (j, &c) in kernel.iter().enumerate().skip(1) {
                let p = b.add(j);
                a0 = vfmaq_n_f32(a0, vld1q_f32(p), c);
                a1 = vfmaq_n_f32(a1, vld1q_f32(p.add(4)), c);
                a2 = vfmaq_n_f32(a2, vld1q_f32(p.add(8)), c);
                a3 = vfmaq_n_f32(a3, vld1q_f32(p.add(12)), c);
            }
            let o = d.as_mut_ptr().add(i);
            vst1q_f32(o, a0);
            vst1q_f32(o.add(4), a1);
            vst1q_f32(o.add(8), a2);
            vst1q_f32(o.add(12), a3);
            i += 16;
        }
        while i + 4 <= len {
            let b = s.as_ptr().add(x0 + i - n2);
            let mut acc = vmulq_n_f32(vld1q_f32(b), kernel[0]);
            for (j, &c) in kernel.iter().enumerate().skip(1) {
                acc = vfmaq_n_f32(acc, vld1q_f32(b.add(j)), c);
            }
            vst1q_f32(d.as_mut_ptr().add(i), acc);
            i += 4;
        }
    }
    // Scalar tail, identical arithmetic.
    while i < len {
        let base = x0 + i - n2;
        let mut acc = s[base] * kernel[0];
        for (j, &c) in kernel.iter().enumerate().skip(1) {
            acc = s[base + j].mul_add(c, acc);
        }
        d[i] = acc;
        i += 1;
    }
}

/// Symmetric row interior: half the taps, four independent accumulators.
///
/// # Safety
///
/// `s` must hold `x0 - n2 .. x0 + d.len() + n2`: `x0 >= n2` and
/// `x0 + d.len() + n2 <= s.len()`. The vector body loads without bounds checks.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn row_interior_sym(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    debug_assert!(x0 >= n2 && x0 + d.len() + n2 <= s.len());
    use std::arch::aarch64::*;
    let len = d.len();
    let mut i = 0usize;
    // SAFETY: the caller's interior bounds keep every load inside the row.
    unsafe {
        while i + 16 <= len {
            let ctr = s.as_ptr().add(x0 + i);
            let k0 = kernel[n2];
            let mut a0 = vmulq_n_f32(vld1q_f32(ctr), k0);
            let mut a1 = vmulq_n_f32(vld1q_f32(ctr.add(4)), k0);
            let mut a2 = vmulq_n_f32(vld1q_f32(ctr.add(8)), k0);
            let mut a3 = vmulq_n_f32(vld1q_f32(ctr.add(12)), k0);
            for j in 1..=n2 {
                let c = kernel[n2 + j];
                let p = ctr.add(j);
                let m = ctr.sub(j);
                a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(p), vld1q_f32(m)), c);
                a1 = vfmaq_n_f32(a1, vaddq_f32(vld1q_f32(p.add(4)), vld1q_f32(m.add(4))), c);
                a2 = vfmaq_n_f32(a2, vaddq_f32(vld1q_f32(p.add(8)), vld1q_f32(m.add(8))), c);
                a3 = vfmaq_n_f32(a3, vaddq_f32(vld1q_f32(p.add(12)), vld1q_f32(m.add(12))), c);
            }
            let o = d.as_mut_ptr().add(i);
            vst1q_f32(o, a0);
            vst1q_f32(o.add(4), a1);
            vst1q_f32(o.add(8), a2);
            vst1q_f32(o.add(12), a3);
            i += 16;
        }
    }
    while i < len {
        let ctr = x0 + i;
        let mut acc = s[ctr] * kernel[n2];
        for j in 1..=n2 {
            acc = (s[ctr + j] + s[ctr - j]).mul_add(kernel[n2 + j], acc);
        }
        d[i] = acc;
        i += 1;
    }
}

/// Symmetric row interior, dispatching to AVX2 or the scalar form.
///
/// # Safety
///
/// `s` must hold `x0 - n2 .. x0 + d.len() + n2`: `x0 >= n2` and
/// `x0 + d.len() + n2 <= s.len()`. The vector body loads without bounds checks.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn row_interior_sym(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    debug_assert!(x0 >= n2 && x0 + d.len() + n2 <= s.len());
    #[cfg(target_arch = "x86_64")]
    if super::hal::avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time; this function's own
        // contract is `row_interior_sym_avx2`'s bounds requirement.
        unsafe { row_interior_sym_avx2(s, d, x0, n2, kernel) };
        return;
    }
    row_interior_sym_scalar(s, d, x0, n2, kernel);
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn row_interior_sym_scalar(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    for (i, out) in d.iter_mut().enumerate() {
        let ctr = x0 + i;
        let mut acc = s[ctr] * kernel[n2];
        for j in 1..=n2 {
            acc = (s[ctr + j] + s[ctr - j]).mul_add(kernel[n2 + j], acc);
        }
        *out = acc;
    }
}

/// Row interior, dispatching to AVX2 or the scalar form.
///
/// # Safety
///
/// `s` must hold `x0 - n2 .. x0 + d.len() + n2`: `x0 >= n2` and
/// `x0 + d.len() + n2 <= s.len()`, and `kernel.len() == 2 * n2 + 1` so the
/// taps stay inside that range. The vector body loads without bounds checks.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn row_interior(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    debug_assert!(x0 >= n2 && x0 + d.len() + n2 <= s.len() && kernel.len() == 2 * n2 + 1);
    #[cfg(target_arch = "x86_64")]
    if super::hal::avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time; this function's own
        // contract is `row_interior_avx2`'s bounds requirement.
        unsafe { row_interior_avx2(s, d, x0, n2, kernel) };
        return;
    }
    row_interior_scalar(s, d, x0, n2, kernel);
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn row_interior_scalar(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    for (i, out) in d.iter_mut().enumerate() {
        let base = x0 + i - n2;
        let mut acc = s[base] * kernel[0];
        for (j, &c) in kernel.iter().enumerate().skip(1) {
            acc = s[base + j].mul_add(c, acc);
        }
        *out = acc;
    }
}

/// AVX2 twin of the NEON row interior: eight lanes, four independent chains.
///
/// `_mm256_fmadd_ps(s, c, acc)` is the same single-rounding `s * c + acc` as
/// `f32::mul_add` and `vfmaq_n_f32`, and the tap order per output is unchanged,
/// so this is bit-identical to the scalar form. The scalar tail is compiled
/// with `fma` enabled here, so its `mul_add` is the hardware instruction too.
///
/// # Safety
///
/// AVX2 and FMA must be available, `s` must hold `x0 - n2 .. x0 + d.len() +
/// n2` (the caller's interior bounds), and `kernel.len() == 2 * n2 + 1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_interior_avx2(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    use std::arch::x86_64::*;
    let len = d.len();
    debug_assert!(x0 >= n2 && x0 + len + n2 <= s.len() && kernel.len() == 2 * n2 + 1);
    let mut i = 0usize;
    let k0 = _mm256_set1_ps(kernel[0]);
    while i + 32 <= len {
        let b = s.as_ptr().add(x0 + i - n2);
        let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(b), k0);
        let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(b.add(8)), k0);
        let mut a2 = _mm256_mul_ps(_mm256_loadu_ps(b.add(16)), k0);
        let mut a3 = _mm256_mul_ps(_mm256_loadu_ps(b.add(24)), k0);
        for (j, &c) in kernel.iter().enumerate().skip(1) {
            let c = _mm256_set1_ps(c);
            let p = b.add(j);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p), c, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(8)), c, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(16)), c, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(24)), c, a3);
        }
        let o = d.as_mut_ptr().add(i);
        _mm256_storeu_ps(o, a0);
        _mm256_storeu_ps(o.add(8), a1);
        _mm256_storeu_ps(o.add(16), a2);
        _mm256_storeu_ps(o.add(24), a3);
        i += 32;
    }
    while i + 8 <= len {
        let b = s.as_ptr().add(x0 + i - n2);
        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(b), k0);
        for (j, &c) in kernel.iter().enumerate().skip(1) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(b.add(j)), _mm256_set1_ps(c), acc);
        }
        _mm256_storeu_ps(d.as_mut_ptr().add(i), acc);
        i += 8;
    }
    row_interior_scalar(s, &mut d[i..], x0 + i, n2, kernel);
}

/// AVX2 symmetric row interior: half the taps, four independent chains.
///
/// # Safety
///
/// As [`row_interior_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_interior_sym_avx2(s: &[f32], d: &mut [f32], x0: usize, n2: usize, kernel: &[f32]) {
    use std::arch::x86_64::*;
    let len = d.len();
    debug_assert!(x0 >= n2 && x0 + len + n2 <= s.len());
    let mut i = 0usize;
    let k0 = _mm256_set1_ps(kernel[n2]);
    while i + 32 <= len {
        let ctr = s.as_ptr().add(x0 + i);
        let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(ctr), k0);
        let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(ctr.add(8)), k0);
        let mut a2 = _mm256_mul_ps(_mm256_loadu_ps(ctr.add(16)), k0);
        let mut a3 = _mm256_mul_ps(_mm256_loadu_ps(ctr.add(24)), k0);
        for j in 1..=n2 {
            let c = _mm256_set1_ps(kernel[n2 + j]);
            let p = ctr.add(j);
            let m = ctr.sub(j);
            let pair =
                |o: usize| _mm256_add_ps(_mm256_loadu_ps(p.add(o)), _mm256_loadu_ps(m.add(o)));
            a0 = _mm256_fmadd_ps(pair(0), c, a0);
            a1 = _mm256_fmadd_ps(pair(8), c, a1);
            a2 = _mm256_fmadd_ps(pair(16), c, a2);
            a3 = _mm256_fmadd_ps(pair(24), c, a3);
        }
        let o = d.as_mut_ptr().add(i);
        _mm256_storeu_ps(o, a0);
        _mm256_storeu_ps(o.add(8), a1);
        _mm256_storeu_ps(o.add(16), a2);
        _mm256_storeu_ps(o.add(24), a3);
        i += 32;
    }
    row_interior_sym_scalar(s, &mut d[i..], x0 + i, n2, kernel);
}

/// Column (vertical) filter of one output row, optionally storing the layer
/// and optionally its DoG.
///
/// Whole rows are contiguous, so this vectorises over `x` with no unaligned
/// gathers at all — the natural shape for SIMD, and why the column pass is the
/// cheaper of the two despite the symmetric pairing.
///
/// `src` holds row-filtered rows; `c0` is the centre row's offset and `pairs`
/// the `(below, above, coefficient)` row offsets for taps `1..=n2`, already
/// reflected. `interior` says those offsets are `c0 ± j*w`, which the NEON
/// loop walks by pointer stepping instead of loading the tuple per tap.
///
/// When `DOG`, `dg` receives `blurred - lo` from the value already in
/// registers — the same saving the CUDA path takes — and when `STORE`, `out`
/// receives the blurred row. A slice whose flag is off is never touched.
///
/// # Safety
///
/// `c0 + w` and every `pairs` offset plus `w` must be at most `src.len()`;
/// when `interior`, `pairs.len() == n2` and the pair offsets must be exactly
/// `c0 ± j*w` for `j` in `1..=n2`. `kernel.len() > 2 * n2`, since the NEON
/// interior reads `kernel[n2 + j]` for those `j` unchecked. `out` must be `w`
/// long when `STORE`, `lo` and `dg` when `DOG`. The vector bodies load and
/// store without bounds checks.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn column_row<const STORE: bool, const DOG: bool>(
    src: &[f32],
    out: &mut [f32],
    lo: &[f32],
    dg: &mut [f32],
    w: usize,
    c0: usize,
    interior: bool,
    n2: usize,
    kernel: &[f32],
    pairs: &[(usize, usize, f32)],
) {
    debug_assert_eq!(pairs.len(), n2);
    debug_assert!(kernel.len() > 2 * n2);
    debug_assert!(c0 + w <= src.len());
    debug_assert!(pairs
        .iter()
        .all(|&(a, b, _)| a + w <= src.len() && b + w <= src.len()));
    debug_assert!(
        !interior
            || pairs
                .iter()
                .enumerate()
                .all(|(j, &(a, b, _))| a == c0 + (j + 1) * w && b + (j + 1) * w == c0)
    );
    debug_assert!(!STORE || out.len() >= w);
    debug_assert!(!DOG || (lo.len() >= w && dg.len() >= w));
    #[cfg(not(target_arch = "aarch64"))]
    let _ = interior;
    let k0 = kernel[n2];

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut x = 0usize;
        // Four independent chains, as in the row pass.
        // SAFETY: all offsets are row bases inside `src` plus `x < w`. On the
        // interior path the caller guarantees `pairs.len() == n2` and that the
        // pairs are exactly `c0 ± j*w` for `j` in `1..=n2`, so the `n2` steps
        // of `up`/`dn` stay on those row bases. `kernel.len() > 2 * n2`, so
        // `kernel.get_unchecked(n2 + j)` is in bounds for every such `j`
        // (see `blur_strip`).
        unsafe {
            while x + 16 <= w {
                let c = src.as_ptr().add(c0 + x);
                let mut a0 = vmulq_n_f32(vld1q_f32(c), k0);
                let mut a1 = vmulq_n_f32(vld1q_f32(c.add(4)), k0);
                let mut a2 = vmulq_n_f32(vld1q_f32(c.add(8)), k0);
                let mut a3 = vmulq_n_f32(vld1q_f32(c.add(12)), k0);
                macro_rules! tap {
                    ($pa:expr, $pb:expr, $kc:expr) => {{
                        let (pa, pb, kc): (*const f32, *const f32, f32) = ($pa, $pb, $kc);
                        a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(pa), vld1q_f32(pb)), kc);
                        a1 = vfmaq_n_f32(
                            a1,
                            vaddq_f32(vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4))),
                            kc,
                        );
                        a2 = vfmaq_n_f32(
                            a2,
                            vaddq_f32(vld1q_f32(pa.add(8)), vld1q_f32(pb.add(8))),
                            kc,
                        );
                        a3 = vfmaq_n_f32(
                            a3,
                            vaddq_f32(vld1q_f32(pa.add(12)), vld1q_f32(pb.add(12))),
                            kc,
                        );
                    }};
                }
                if interior {
                    let mut up = src.as_ptr().add(c0 + x);
                    let mut dn = src.as_ptr().add(c0 + x);
                    for j in 1..=n2 {
                        up = up.add(w);
                        dn = dn.sub(w);
                        tap!(up, dn, *kernel.get_unchecked(n2 + j));
                    }
                } else {
                    for &(pa, pb, kc) in pairs {
                        tap!(src.as_ptr().add(pa + x), src.as_ptr().add(pb + x), kc);
                    }
                }
                if STORE {
                    let o = out.as_mut_ptr().add(x);
                    vst1q_f32(o, a0);
                    vst1q_f32(o.add(4), a1);
                    vst1q_f32(o.add(8), a2);
                    vst1q_f32(o.add(12), a3);
                }
                // The DoG difference is taken from the accumulator that is
                // still in a register, not by reading `out` back: the layer and
                // its difference are produced by the same store pass.
                if DOG {
                    let l = lo.as_ptr().add(x);
                    let d = dg.as_mut_ptr().add(x);
                    vst1q_f32(d, vsubq_f32(a0, vld1q_f32(l)));
                    vst1q_f32(d.add(4), vsubq_f32(a1, vld1q_f32(l.add(4))));
                    vst1q_f32(d.add(8), vsubq_f32(a2, vld1q_f32(l.add(8))));
                    vst1q_f32(d.add(12), vsubq_f32(a3, vld1q_f32(l.add(12))));
                }
                x += 16;
            }
            while x + 4 <= w {
                let mut acc = vmulq_n_f32(vld1q_f32(src.as_ptr().add(c0 + x)), k0);
                for &(a, b, c) in pairs {
                    let sum = vaddq_f32(
                        vld1q_f32(src.as_ptr().add(a + x)),
                        vld1q_f32(src.as_ptr().add(b + x)),
                    );
                    acc = vfmaq_n_f32(acc, sum, c);
                }
                if STORE {
                    vst1q_f32(out.as_mut_ptr().add(x), acc);
                }
                if DOG {
                    vst1q_f32(
                        dg.as_mut_ptr().add(x),
                        vsubq_f32(acc, vld1q_f32(lo.as_ptr().add(x))),
                    );
                }
                x += 4;
            }
        }
        while x < w {
            let mut acc = src[c0 + x] * k0;
            for &(a, b, c) in pairs {
                acc = (src[a + x] + src[b + x]).mul_add(c, acc);
            }
            if STORE {
                out[x] = acc;
            }
            if DOG {
                dg[x] = acc - lo[x];
            }
            x += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if super::hal::avx2_fma() {
            // SAFETY: AVX2 and FMA were detected at run time; this function's
            // own contract is `column_row_avx2`'s.
            unsafe { column_row_avx2::<STORE, DOG>(src, out, lo, dg, w, c0, k0, pairs) };
            return;
        }
        column_cols_scalar::<STORE, DOG>(src, out, lo, dg, 0, w, c0, k0, pairs);
    }
}

/// Scalar column pass over `x0..x1`; the non-NEON body and every vector tail.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn column_cols_scalar<const STORE: bool, const DOG: bool>(
    src: &[f32],
    out: &mut [f32],
    lo: &[f32],
    dg: &mut [f32],
    x0: usize,
    x1: usize,
    c0: usize,
    k0: f32,
    pairs: &[(usize, usize, f32)],
) {
    for x in x0..x1 {
        let mut acc = src[c0 + x] * k0;
        for &(a, b, c) in pairs {
            acc = (src[a + x] + src[b + x]).mul_add(c, acc);
        }
        if STORE {
            out[x] = acc;
        }
        if DOG {
            dg[x] = acc - lo[x];
        }
    }
}

/// AVX2 twin of the NEON column pass: 32 columns per step in four independent
/// chains, then 8-wide, then scalar.
///
/// Same pair-sum-before-FMA, same tap order, so bit-identical to the scalar
/// form. `pairs` is used for every row: unlike the NEON loop there is no
/// separate inline-stepping interior branch, since the tuple loads it saves are
/// noise next to the eight data loads per tap at this width.
///
/// # Safety
///
/// AVX2 and FMA must be available; `pairs` and `c0` are row bases inside
/// `src`, `out` is `w` long when `STORE`, and `lo` and `dg` are when `DOG`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn column_row_avx2<const STORE: bool, const DOG: bool>(
    src: &[f32],
    out: &mut [f32],
    lo: &[f32],
    dg: &mut [f32],
    w: usize,
    c0: usize,
    k0: f32,
    pairs: &[(usize, usize, f32)],
) {
    use std::arch::x86_64::*;
    let vk0 = _mm256_set1_ps(k0);
    let sp = src.as_ptr();
    let mut x = 0usize;
    while x + 32 <= w {
        let c = sp.add(c0 + x);
        let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(c), vk0);
        let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(c.add(8)), vk0);
        let mut a2 = _mm256_mul_ps(_mm256_loadu_ps(c.add(16)), vk0);
        let mut a3 = _mm256_mul_ps(_mm256_loadu_ps(c.add(24)), vk0);
        for &(pa, pb, kc) in pairs {
            let (pa, pb, kc) = (sp.add(pa + x), sp.add(pb + x), _mm256_set1_ps(kc));
            let pair =
                |o: usize| _mm256_add_ps(_mm256_loadu_ps(pa.add(o)), _mm256_loadu_ps(pb.add(o)));
            a0 = _mm256_fmadd_ps(pair(0), kc, a0);
            a1 = _mm256_fmadd_ps(pair(8), kc, a1);
            a2 = _mm256_fmadd_ps(pair(16), kc, a2);
            a3 = _mm256_fmadd_ps(pair(24), kc, a3);
        }
        if STORE {
            let o = out.as_mut_ptr().add(x);
            _mm256_storeu_ps(o, a0);
            _mm256_storeu_ps(o.add(8), a1);
            _mm256_storeu_ps(o.add(16), a2);
            _mm256_storeu_ps(o.add(24), a3);
        }
        if DOG {
            let l = lo.as_ptr().add(x);
            let d = dg.as_mut_ptr().add(x);
            _mm256_storeu_ps(d, _mm256_sub_ps(a0, _mm256_loadu_ps(l)));
            _mm256_storeu_ps(d.add(8), _mm256_sub_ps(a1, _mm256_loadu_ps(l.add(8))));
            _mm256_storeu_ps(d.add(16), _mm256_sub_ps(a2, _mm256_loadu_ps(l.add(16))));
            _mm256_storeu_ps(d.add(24), _mm256_sub_ps(a3, _mm256_loadu_ps(l.add(24))));
        }
        x += 32;
    }
    while x + 8 <= w {
        let mut acc = _mm256_mul_ps(_mm256_loadu_ps(sp.add(c0 + x)), vk0);
        for &(pa, pb, kc) in pairs {
            let sum = _mm256_add_ps(
                _mm256_loadu_ps(sp.add(pa + x)),
                _mm256_loadu_ps(sp.add(pb + x)),
            );
            acc = _mm256_fmadd_ps(sum, _mm256_set1_ps(kc), acc);
        }
        if STORE {
            _mm256_storeu_ps(out.as_mut_ptr().add(x), acc);
        }
        if DOG {
            _mm256_storeu_ps(
                dg.as_mut_ptr().add(x),
                _mm256_sub_ps(acc, _mm256_loadu_ps(lo.as_ptr().add(x))),
            );
        }
        x += 8;
    }
    column_cols_scalar::<STORE, DOG>(src, out, lo, dg, x, w, c0, k0, pairs);
}

#[cfg(test)]
mod tests {
    use super::super::params::{gaussian_kernel_f32, gaussian_ksize};
    use super::*;

    fn load_dump(path: &str) -> Option<(usize, usize, Vec<f32>)> {
        let b = std::fs::read(path).ok()?;
        let rows = i32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let cols = i32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let data: Vec<f32> = b[8..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .take(rows * cols)
            .collect();
        Some((rows, cols, data))
    }

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 9) % 1000) as f32 * 0.25
            })
            .collect()
    }

    /// The obvious two-pass form, written independently of every kernel here:
    /// the reference's row shape (paired in the interior when `symmetric`),
    /// then its column shape, then the difference.
    fn two_pass(src: &[f32], w: usize, h: usize, k: &[f32], sym: bool) -> (Vec<f32>, Vec<f32>) {
        let n2 = k.len() / 2;
        let (wi, hi) = (w as i64, h as i64);
        let mut t = vec![0.0f32; w * h];
        for y in 0..h {
            let s = &src[y * w..y * w + w];
            for x in 0..w {
                t[y * w + x] = if sym && x >= n2 && x + n2 < w {
                    let mut acc = s[x] * k[n2];
                    for j in 1..=n2 {
                        acc = (s[x + j] + s[x - j]).mul_add(k[n2 + j], acc);
                    }
                    acc
                } else {
                    let at = |o: i64| s[refl101(x as i64 - n2 as i64 + o, wi)];
                    let mut acc = at(0) * k[0];
                    for (j, &c) in k.iter().enumerate().skip(1) {
                        acc = at(j as i64).mul_add(c, acc);
                    }
                    acc
                };
            }
        }
        let mut out = vec![0.0f32; w * h];
        let mut dog = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let at = |r: i64| t[refl101(r, hi) * w + x];
                let mut acc = at(y as i64) * k[n2];
                for j in 1..=n2 {
                    acc =
                        (at(y as i64 + j as i64) + at(y as i64 - j as i64)).mul_add(k[n2 + j], acc);
                }
                out[y * w + x] = acc;
                dog[y * w + x] = acc - src[y * w + x];
            }
        }
        (out, dog)
    }

    /// Strip fusion changes when a row is filtered, never how, so every strip
    /// height must reproduce the two-pass form bit for bit — including strips
    /// of one row (all halo), images narrower or shorter than the kernel, and
    /// the paired row mode. Runs on every architecture, so the vector kernels
    /// of whichever backend this host has are checked against plain scalar
    /// `mul_add` too.
    #[test]
    fn strips_match_the_two_pass_form() {
        let cfg = super::super::params::SiftConfig::default();
        let mut sigmas = cfg.layer_sigmas();
        sigmas.push(0.7);
        let mut sc = Vec::new();
        for (w, h) in [
            (37usize, 23usize),
            (130, 70),
            (5, 3),
            (64, 1),
            (1, 40),
            (9, 61),
        ] {
            let src = noise(w * h, (w * 31 + h) as u32);
            for &sigma in &sigmas {
                let k = gaussian_kernel_f32(gaussian_ksize(sigma), sigma);
                for sym in [false, true] {
                    let (want, want_dog) = two_pass(&src, w, h, &k, sym);
                    for strip in [1usize, 2, 3, 7, 16, h] {
                        let mut got = vec![0.0f32; w * h];
                        let mut dog = vec![0.0f32; w * h];
                        blur_layer_strips(
                            &src,
                            Some(&mut got),
                            Some(&mut dog),
                            w,
                            h,
                            &k,
                            sym,
                            strip,
                            &mut sc,
                        );
                        let ctx = format!("{w}x{h} sigma {sigma} sym {sym} strip {strip}");
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&got), bits(&want), "layer, {ctx}");
                        assert_eq!(bits(&dog), bits(&want_dog), "dog, {ctx}");
                    }
                }
            }
        }
    }

    /// The store and the difference come from one accumulator, so asking for
    /// either alone must give the same bits as asking for both.
    #[test]
    fn layer_and_dog_are_independent_outputs() {
        let (w, h) = (37usize, 23usize);
        let src = noise(w * h, 0x9E3779B9);
        let kernel = gaussian_kernel_f32(gaussian_ksize(1.6), 1.6);
        let mut sc = Vec::new();

        let mut layer = vec![0.0f32; w * h];
        let mut dog = vec![0.0f32; w * h];
        blur_layer(
            &src,
            Some(&mut layer),
            Some(&mut dog),
            w,
            h,
            &kernel,
            false,
            &mut sc,
        );

        let mut plain = vec![0.0f32; w * h];
        blur_layer(&src, Some(&mut plain), None, w, h, &kernel, false, &mut sc);
        let mut only_dog = vec![0.0f32; w * h];
        blur_layer(
            &src,
            None,
            Some(&mut only_dog),
            w,
            h,
            &kernel,
            false,
            &mut sc,
        );

        assert_eq!(layer, plain, "fusing the DoG changed the layer");
        assert_eq!(dog, only_dog, "skipping the store changed the DoG");
        for i in 0..w * h {
            assert_eq!(
                dog[i].to_bits(),
                (layer[i] - src[i]).to_bits(),
                "dog[{i}] disagrees with layer - src"
            );
        }
        assert!(dog.iter().any(|v| *v != 0.0), "dog was never written");
    }

    /// A frame no taller than the kernel keeps only its own rows in the ring
    /// and still matches the two-pass form bit for bit; one row taller takes
    /// the mirrored ring. Wide enough for every vector width, and `h == R`
    /// has the single interior row `y = n2` that reads the whole ring.
    #[test]
    fn short_frame_ring_holds_only_its_rows() {
        let w = 300usize;
        for (sigma, h) in [(8.0f64, 2usize), (2.0, 16), (2.0, 17), (2.0, 18)] {
            let k = gaussian_kernel_f32(gaussian_ksize(sigma), sigma);
            let r = k.len();
            let rows = if h > r { 2 * r } else { h };
            let src = noise(w * h, (h * 131 + r) as u32);
            let (want, want_dog) = two_pass(&src, w, h, &k, false);
            for strip in [1usize, h] {
                let mut sc = Vec::new();
                let mut got = vec![0.0f32; w * h];
                let mut dog = vec![0.0f32; w * h];
                blur_layer_strips(
                    &src,
                    Some(&mut got),
                    Some(&mut dog),
                    w,
                    h,
                    &k,
                    false,
                    strip,
                    &mut sc,
                );
                let ctx = format!("h {h} ksize {r} strip {strip}");
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "layer, {ctx}");
                assert_eq!(bits(&dog), bits(&want_dog), "dog, {ctx}");
                for s in &sc {
                    assert_eq!(s.ring.len(), rows * w, "ring, {ctx}");
                }
            }
        }
    }

    /// Bit-exact against the reference's own dumped layers, using the same
    /// oracle the CUDA path is held to.
    #[test]
    fn blur_matches_reference_bitwise() {
        let Some(dir) = std::env::var("KORNIA_SIFT_ORACLE")
            .ok()
            .and_then(|v| v.split(':').next().map(String::from))
        else {
            eprintln!("KORNIA_SIFT_ORACLE unset; skipping");
            return;
        };
        let Some((h, w, base)) = load_dump(&format!("{dir}/gauss_o0_l0.f32")) else {
            eprintln!("no gauss_o0_l0 dump; skipping");
            return;
        };
        let cfg = super::super::params::SiftConfig::default();
        let sigmas = cfg.layer_sigmas();

        let mut prev = base;
        let mut checked = 0usize;
        for (layer, &sigma) in sigmas
            .iter()
            .enumerate()
            .take(cfg.n_octave_layers + 3)
            .skip(1)
        {
            let Some((_, _, want)) = load_dump(&format!("{dir}/gauss_o0_l{layer}.f32")) else {
                break;
            };
            let k = gaussian_kernel_f32(gaussian_ksize(sigma), sigma);
            let mut got = vec![0.0f32; w * h];
            // `symmetric = false`: this compares against the reference dump, and
            // the reference's row filter does not pair its taps.
            blur_layer(
                &prev,
                Some(&mut got),
                None,
                w,
                h,
                &k,
                false,
                &mut Vec::new(),
            );

            let bad = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                bad,
                0,
                "layer {layer}: {bad} of {} pixels differ",
                got.len()
            );
            checked += 1;
            prev = want;
        }
        assert!(checked > 0, "no layers checked");
        eprintln!("  cpu blur: {checked} layers bit-exact");
    }
}
