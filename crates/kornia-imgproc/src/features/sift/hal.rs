//! The three scalar-math primitives the orientation and descriptor stages
//! depend on, reproduced bit for bit.
//!
//! On this platform the reference's `exp32f`, `fastAtan2` and `magnitude32f` are
//! overridden by an accelerated backend built on ARM's *estimate* instructions —
//! `FRECPE`/`FRECPS` and `FRSQRTE`/`FRSQRTS` — not on exact division or square
//! root. `atan2f`, `expf` and `sqrtf` do not reproduce them.
//!
//! The CUDA port had to emulate those instructions with baked lookup tables and
//! integer exponent assembly. Here they are simply *called*: this is aarch64, so
//! `vrecpeq_f32` and friends are the hardware, which also means the zero and
//! infinity special cases come free rather than needing to be hand-written (a
//! missing one of those was a real bug on the GPU side).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Whether the x86 AVX2+FMA kernels may run on this CPU.
///
/// Wheels and the default build target the plain `x86-64` baseline, so every
/// x86 vector path in this module tree is a `#[target_feature]` kernel picked
/// here at run time. Without them the portable fallback is not just narrower:
/// `f32::mul_add` without the `fma` feature is a call into libm's software
/// `fmaf`, which made every blur tap a function call.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn avx2_fma() -> bool {
    #[cfg(test)]
    if FORCE_SCALAR.with(|f| f.get()) {
        return false;
    }
    let c = crate::simd::cpu_features();
    c.has_avx2 && c.has_fma
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    /// Test-only: while set, [`avx2_fma`] reports `false` on this thread, so a
    /// test can run the scalar fallback on an AVX2 host and compare the two.
    /// Per thread, so run the pipeline on a one-thread rayon pool and set it
    /// on that pool's worker.
    pub(super) static FORCE_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Reciprocal: estimate plus exactly two Newton-Raphson steps.
///
/// Two, not three: measured against the reference, one step leaves 2540
/// mismatches per 4096, two leaves 0, and three leaves 262. More refinement is
/// *worse*, because the target is the backend's approximation, not `1/x`.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn recip(v: f32) -> f32 {
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let x = vdupq_n_f32(v);
        let mut r = vrecpeq_f32(x);
        r = vmulq_f32(vrecpsq_f32(x, r), r);
        r = vmulq_f32(vrecpsq_f32(x, r), r);
        vgetq_lane_f32(r, 0)
    }
}

/// Reciprocal square root: estimate plus exactly two refinement steps.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn rsqrt(v: f32) -> f32 {
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let x = vdupq_n_f32(v);
        let mut e = vrsqrteq_f32(x);
        e = vmulq_f32(vrsqrtsq_f32(vmulq_f32(e, e), x), e);
        e = vmulq_f32(vrsqrtsq_f32(vmulq_f32(e, e), x), e);
        vgetq_lane_f32(e, 0)
    }
}

/// Magnitude, as the backend computes it: `recip(rsqrt(x*x + y*y))`.
///
/// It never issues a square root. The sum must be a single fused
/// multiply-add — computing it with two roundings disagrees on ~7% of inputs.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn magnitude(x: f32, y: f32) -> f32 {
    recip(rsqrt(x.mul_add(x, y * y)))
}

/// Magnitude, portable fallback.
///
/// **Not** bit-exact against the reference: off aarch64 the estimate
/// instructions the backend composes are unavailable, so this issues a real
/// square root. The bit-exactness contract holds on aarch64 only, and the
/// oracle tests that assert it are skipped elsewhere.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn magnitude(x: f32, y: f32) -> f32 {
    x.mul_add(x, y * y).sqrt()
}

/// Angle in degrees, clockwise from +x, in `[0, 360)`.
///
/// The polynomial must be a **fused Horner chain**. The backend's own source
/// spells it as separate multiplies and adds, but only the fused form reproduces
/// the reference's bits — they differ by one ULP, which was a long-standing
/// residual on the CUDA side. Constants are products evaluated in `f64` then
/// narrowed; computing them from `f32` literals changes `p1`'s last bit.
#[inline]
pub fn atan2_deg(y: f32, x: f32) -> f32 {
    let AtanConsts {
        p1,
        p3,
        p5,
        p7,
        eps,
    } = *ATAN_C;

    let (ax, ay) = (x.abs(), y.abs());
    let (tmin, tmax) = (ax.min(ay), ax.max(ay));
    #[cfg(target_arch = "aarch64")]
    let c = tmin * recip(tmax + eps);
    #[cfg(not(target_arch = "aarch64"))]
    let c = tmin / (tmax + eps);
    let c2 = c * c;

    let mut a = c2.mul_add(p7, p5);
    a = a.mul_add(c2, p3);
    a = a.mul_add(c2, p1);
    a *= c;

    // Deliberately the negated form, not `ax < ay`: the reference spells it this
    // way and the two differ when either operand is NaN, which decides the
    // quadrant fixup. Not a readability wart.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(ax >= ay) {
        a = 90.0 - a;
    }
    if x < 0.0 {
        a = 180.0 - a;
    }
    if y < 0.0 {
        a = 360.0 - a;
    }
    a
}

/// `2^(i/64) * A0`, where `A0` is the constant the polynomial's coefficients are
/// divided by. The factor cancels algebraically, but the intermediate rounding
/// does not, so it has to be kept.
///
/// Built **once**. Rebuilding it per call means 64 `powf` evaluations for every
/// exponential, and this is called once per patch sample — tens of millions of
/// times an image. That is the same mistake, in a different guise, as the baked
/// tables that ended up in per-thread local memory on the CUDA side.
pub(crate) static EXP_TAB: std::sync::LazyLock<[f32; 64]> = std::sync::LazyLock::new(|| {
    const A0: f64 = 0.009_670_371_139_572_338;
    let mut t = [0.0f32; 64];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = (2f64.powf(i as f64 / 64.0) * A0) as f32;
    }
    t
});

/// The exponential's polynomial coefficients and range, also built once.
pub(crate) struct ExpConsts {
    pub(crate) a1: f32,
    pub(crate) a2: f32,
    pub(crate) a3: f32,
    pub(crate) a4: f32,
    pub(crate) prescale: f32,
    pub(crate) postscale: f32,
    pub(crate) minval: f32,
    pub(crate) maxval: f32,
}

pub(crate) static EXP_C: std::sync::LazyLock<ExpConsts> = std::sync::LazyLock::new(|| {
    const A0: f64 = 0.009_670_371_139_572_338;
    let pre = std::f64::consts::LOG2_E * 64.0;
    let exp_max = 3000.0f64 * 64.0;
    ExpConsts {
        a1: (0.055_503_393_667_531_25 / A0) as f32,
        a2: (0.240_226_510_951_330_15 / A0) as f32,
        a3: (0.693_147_180_552_144_8 / A0) as f32,
        a4: (1.0f64 / A0) as f32,
        prescale: pre as f32,
        postscale: (1.0f64 / 64.0) as f32,
        minval: (-exp_max / pre) as f32,
        maxval: (exp_max / pre) as f32,
    }
});

/// The angle polynomial's constants: products evaluated in `f64` then narrowed.
pub(crate) struct AtanConsts {
    pub(crate) p1: f32,
    pub(crate) p3: f32,
    pub(crate) p5: f32,
    pub(crate) p7: f32,
    pub(crate) eps: f32,
}

pub(crate) static ATAN_C: std::sync::LazyLock<AtanConsts> = std::sync::LazyLock::new(|| {
    const D: f64 = 180.0 / std::f64::consts::PI;
    AtanConsts {
        p1: (0.999_787_841_279_480_7 * D) as f32,
        p3: (-0.325_808_397_464_097_5 * D) as f32,
        p5: (0.155_578_651_846_328_1 * D) as f32,
        p7: (-0.044_326_555_547_921_28 * D) as f32,
        eps: f64::EPSILON as f32,
    }
});

/// The reference's exponential: 64-entry table, exponent injection, and a
/// four-term FMA polynomial. Not `expf`.
#[inline]
pub fn exp(x: f32) -> f32 {
    let c = &*EXP_C;
    let (a1, a2, a3, a4) = (c.a1, c.a2, c.a3, c.a4);
    let tab = &*EXP_TAB;
    let mut x = x.clamp(c.minval, c.maxval);
    x *= c.prescale;
    let xi = x.round_ties_even() as i32;
    let xf = (x - xi as f32) * c.postscale;
    let mut yf = tab[(xi & 63) as usize];
    let t = ((xi >> 6) + 127).clamp(0, 255) as u32;
    yf *= f32::from_bits(t << 23);

    let mut z = xf + a1;
    z = z.mul_add(xf, a2);
    z = z.mul_add(xf, a3);
    z = z.mul_add(xf, a4);
    z * yf
}

/// `exp` in place over a whole buffer, four lanes at a time with a scalar tail.
///
/// The reference runs each of its primitives as one long pass over the sample
/// set rather than a few samples at a time between consumers, and that is worth
/// a lot here: interleaved, the transcendental emulations and the caller's
/// scatter compete for the same registers. The lane-wise and scalar forms are
/// bit-identical, so where the tail begins does not affect the result.
#[inline]
pub(super) fn exp_batch(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time.
        unsafe { x8::exp_batch(v) };
        return;
    }
    let mut k = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: `k + 4 <= v.len()` on every iteration.
        unsafe {
            let (c, tab) = (&*EXP_C, &*EXP_TAB);
            while k + 4 <= v.len() {
                let p = v.as_mut_ptr().add(k);
                vst1q_f32(p, x4::exp(vld1q_f32(p), c, tab));
                k += 4;
            }
        }
    }
    while k < v.len() {
        v[k] = exp(v[k]);
        k += 1;
    }
}

/// `magnitude` and `atan2` over a whole buffer, four lanes at a time.
///
/// Callers pass all four slices at one length; `mag` and `ang` are then fully
/// overwritten, so they can be scratch that is sized but not zeroed.
#[inline]
pub(super) fn mag_ang_batch(dx: &[f32], dy: &[f32], mag: &mut [f32], ang: &mut [f32]) {
    debug_assert!(dy.len() == dx.len() && mag.len() == dx.len() && ang.len() == dx.len());
    // The vector bodies below read and write `len` elements of all four
    // unchecked, and this function is safe, so the equal lengths must hold in
    // a release build too. Cutting to the shortest rather than asserting keeps
    // library code panic-free; a mismatched caller only loses the tail.
    let len = dx.len().min(dy.len()).min(mag.len()).min(ang.len());
    let (dx, dy, mag, ang) = (&dx[..len], &dy[..len], &mut mag[..len], &mut ang[..len]);
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time; all four slices are
        // `len` long.
        unsafe { x8::mag_ang_batch(dx, dy, mag, ang) };
        return;
    }
    let mut k = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: `k + 4 <= len` and all four buffers are `len` long.
        unsafe {
            let c = &*ATAN_C;
            while k + 4 <= len {
                let vdx = vld1q_f32(dx.as_ptr().add(k));
                let vdy = vld1q_f32(dy.as_ptr().add(k));
                vst1q_f32(mag.as_mut_ptr().add(k), x4::magnitude(vdx, vdy));
                vst1q_f32(ang.as_mut_ptr().add(k), x4::atan2_deg(vdy, vdx, c));
                k += 4;
            }
        }
    }
    while k < len {
        mag[k] = magnitude(dx[k], dy[k]);
        ang[k] = atan2_deg(dy[k], dx[k]);
        k += 1;
    }
}

/// Make `v` at least `len` long, leaving it alone when it already is.
///
/// The buffers these back are fully overwritten before they are read, so
/// neither the old contents nor the fill value survive: a short buffer is
/// replaced rather than resized, which copies nothing and keeps the capacity
/// at exactly `len` instead of `Vec`'s amortised doubling. `Vec::clear` +
/// `resize` would zero every element once per keypoint for nothing.
#[inline]
pub(super) fn grow_to(v: &mut Vec<f32>, len: usize) {
    if v.len() < len {
        *v = vec![0.0; len];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compared against vectors dumped from the reference's own entry points —
    /// never against a language binding, which may resolve to a different
    /// accelerated backend and give different bits.
    #[test]
    fn hal_matches_reference_bitwise() {
        let Ok(path) = std::env::var("KORNIA_SIFT_HALREF") else {
            eprintln!("KORNIA_SIFT_HALREF unset; skipping");
            return;
        };
        let b = std::fs::read(&path).expect("halref");
        let n = i32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        let f = |off: usize, i: usize| {
            let o = off + i * 4;
            f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
        };
        let (xo, yo, eo, ao) = (4, 4 + 4 * n, 4 + 8 * n, 4 + 12 * n);

        let mut bad_exp = 0;
        let mut bad_atan = 0;
        for i in 0..n {
            let (x, y) = (f(xo, i), f(yo, i));
            if exp(x).to_bits() != f(eo, i).to_bits() {
                bad_exp += 1;
            }
            if atan2_deg(y, x).to_bits() != f(ao, i).to_bits() {
                bad_atan += 1;
            }
        }
        eprintln!("  cpu hal: exp {bad_exp}/{n} atan2 {bad_atan}/{n} mismatched");
        assert_eq!(bad_exp, 0, "exp differs from the reference");
        assert_eq!(bad_atan, 0, "atan2 differs from the reference");
    }

    /// Mismatched lengths must not let the unchecked vector bodies run past
    /// the shortest slice. Debug builds reject the call up front. Release
    /// builds (CI's `rust-test-release`) fill the common prefix and leave
    /// every element past it untouched. `mag` is a whole 8-lane block shorter
    /// than the inputs, so a body that trusted `dx.len()` would write the
    /// sentinels in `mag_buf`'s tail.
    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "mag.len() == dx.len()"))]
    fn mag_ang_batch_stays_within_the_shortest_slice() {
        const N: usize = 64;
        const SHORT: usize = N - 8;
        const SENTINEL: f32 = -12345.0;
        let dx: Vec<f32> = (0..N).map(|i| i as f32 - 20.0).collect();
        let dy: Vec<f32> = (0..N).map(|i| 7.0 - 0.5 * i as f32).collect();
        let mut mag_buf = vec![SENTINEL; N];
        let mut ang = vec![SENTINEL; N];
        mag_ang_batch(&dx, &dy, &mut mag_buf[..SHORT], &mut ang);
        for k in 0..SHORT {
            assert_eq!(
                mag_buf[k].to_bits(),
                magnitude(dx[k], dy[k]).to_bits(),
                "mag[{k}]"
            );
            assert_eq!(
                ang[k].to_bits(),
                atan2_deg(dy[k], dx[k]).to_bits(),
                "ang[{k}]"
            );
        }
        for k in SHORT..N {
            assert_eq!(mag_buf[k].to_bits(), SENTINEL.to_bits(), "mag tail [{k}]");
            assert_eq!(ang[k].to_bits(), SENTINEL.to_bits(), "ang tail [{k}]");
        }
    }
}

/// Four-lane forms of the three primitives.
///
/// Lane-wise identical to the scalar versions — the same instructions, four at a
/// time — so a caller can vectorise the *evaluation* of a patch while still
/// scattering the results sequentially, and stay bit-exact. That split is what
/// makes the descriptor and orientation loops vectorisable at all: their
/// accumulation order is fixed, but the work feeding it is not.
///
/// Keep this `cfg` attached to `x4` and nothing else: the batch helpers above
/// are portable (each has its own inner `cfg` around the NEON body) and are
/// imported unconditionally, so an item inserted between this attribute and the
/// module steals the gate and breaks every non-aarch64 build.
#[cfg(target_arch = "aarch64")]
pub mod x4 {
    use super::{AtanConsts, ExpConsts};
    use std::arch::aarch64::*;

    #[inline]
    unsafe fn recip(x: float32x4_t) -> float32x4_t {
        let mut r = vrecpeq_f32(x);
        r = vmulq_f32(vrecpsq_f32(x, r), r);
        r = vmulq_f32(vrecpsq_f32(x, r), r);
        r
    }

    #[inline]
    unsafe fn rsqrt(x: float32x4_t) -> float32x4_t {
        let mut e = vrsqrteq_f32(x);
        e = vmulq_f32(vrsqrtsq_f32(vmulq_f32(e, e), x), e);
        e = vmulq_f32(vrsqrtsq_f32(vmulq_f32(e, e), x), e);
        e
    }

    /// `recip(rsqrt(x*x + y*y))`, with the sum as one fused multiply-add.
    ///
    /// # Safety
    /// Requires NEON, which is baseline on aarch64.
    #[inline]
    pub unsafe fn magnitude(x: float32x4_t, y: float32x4_t) -> float32x4_t {
        recip(rsqrt(vfmaq_f32(vmulq_f32(y, y), x, x)))
    }

    /// Angle in degrees, clockwise from +x, in `[0, 360)`.
    ///
    /// # Safety
    /// Requires NEON, which is baseline on aarch64.
    #[inline]
    pub(crate) unsafe fn atan2_deg(y: float32x4_t, x: float32x4_t, c: &AtanConsts) -> float32x4_t {
        let ax = vabsq_f32(x);
        let ay = vabsq_f32(y);
        let tmin = vminq_f32(ax, ay);
        let tmax = vmaxq_f32(ax, ay);
        let cc = vmulq_f32(tmin, recip(vaddq_f32(tmax, vdupq_n_f32(c.eps))));
        let c2 = vmulq_f32(cc, cc);

        let mut a = vfmaq_n_f32(vdupq_n_f32(c.p5), c2, c.p7);
        a = vfmaq_f32(vdupq_n_f32(c.p3), a, c2);
        a = vfmaq_f32(vdupq_n_f32(c.p1), a, c2);
        a = vmulq_f32(a, cc);

        // `!(ax >= ay)` — the negated form, matching the reference, which
        // differs from `ax < ay` when an operand is NaN.
        let swap = vmvnq_u32(vcgeq_f32(ax, ay));
        a = vbslq_f32(swap, vsubq_f32(vdupq_n_f32(90.0), a), a);
        let negx = vcltq_f32(x, vdupq_n_f32(0.0));
        a = vbslq_f32(negx, vsubq_f32(vdupq_n_f32(180.0), a), a);
        let negy = vcltq_f32(y, vdupq_n_f32(0.0));
        vbslq_f32(negy, vsubq_f32(vdupq_n_f32(360.0), a), a)
    }

    /// Table-and-polynomial exponential.
    ///
    /// The table index is data-dependent, so those four lookups stay scalar;
    /// everything around them is vector.
    ///
    /// # Safety
    /// Requires NEON, which is baseline on aarch64.
    #[inline]
    pub(crate) unsafe fn exp(x: float32x4_t, c: &ExpConsts, tab: &[f32; 64]) -> float32x4_t {
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(c.minval)), vdupq_n_f32(c.maxval));
        let x = vmulq_f32(x, vdupq_n_f32(c.prescale));
        let xi = vcvtnq_s32_f32(x); // round to nearest, ties to even
        let xf = vmulq_n_f32(vsubq_f32(x, vcvtq_f32_s32(xi)), c.postscale);

        let index = vandq_s32(xi, vdupq_n_s32(63));
        let table_values = [
            tab[vgetq_lane_s32::<0>(index) as usize],
            tab[vgetq_lane_s32::<1>(index) as usize],
            tab[vgetq_lane_s32::<2>(index) as usize],
            tab[vgetq_lane_s32::<3>(index) as usize],
        ];
        let exponent = vaddq_s32(vshrq_n_s32::<6>(xi), vdupq_n_s32(127));
        let exponent = vminq_s32(vmaxq_s32(exponent, vdupq_n_s32(0)), vdupq_n_s32(255));
        let power = vreinterpretq_f32_s32(vshlq_n_s32::<23>(exponent));
        let yf = vmulq_f32(vld1q_f32(table_values.as_ptr()), power);

        let mut z = vaddq_f32(xf, vdupq_n_f32(c.a1));
        z = vfmaq_f32(vdupq_n_f32(c.a2), z, xf);
        z = vfmaq_f32(vdupq_n_f32(c.a3), z, xf);
        z = vfmaq_f32(vdupq_n_f32(c.a4), z, xf);
        vmulq_f32(z, yf)
    }
}

/// Eight-lane AVX2+FMA forms of the portable primitives, as whole-buffer
/// passes.
///
/// Lane-wise identical to the **portable** scalar forms — `sqrt` and a true
/// division, as on every non-aarch64 target — because each step is the same
/// correctly-rounded IEEE operation: `vsqrtps`, `vdivps`, `vfmadd`, and the
/// same table entry and exponent bits for `exp`. So switching a buffer between
/// this and the scalar tail cannot change a result.
///
/// That includes non-finite input: the public entry accepts any `f32` image, so
/// a NaN or infinite pixel reaches these as a NaN gradient. `minps`/`maxps`
/// return their *second* operand when either is NaN, while `f32::min`/`max`
/// return the non-NaN one and `f32::clamp` keeps a NaN, so the operand order
/// and the NaN blends below are what keep the two forms in step there.
#[cfg(target_arch = "x86_64")]
mod x8 {
    use super::{atan2_deg, exp, magnitude, ATAN_C, EXP_C, EXP_TAB};
    use std::arch::x86_64::*;

    /// # Safety
    /// AVX2 and FMA must be available.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp8(x: __m256, c: &super::ExpConsts, tab: &[f32; 64]) -> __m256 {
        // `x.clamp(minval, maxval)`: with the bound first, a NaN `x` is the
        // operand returned, so it survives as it does in `f32::clamp`.
        let x = _mm256_min_ps(
            _mm256_set1_ps(c.maxval),
            _mm256_max_ps(_mm256_set1_ps(c.minval), x),
        );
        let x = _mm256_mul_ps(x, _mm256_set1_ps(c.prescale));
        // Explicit rounding mode rather than MXCSR's, so this is
        // `round_ties_even` whatever the caller's FP environment.
        let xr = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let xi = _mm256_cvttps_epi32(xr);
        let xf = _mm256_mul_ps(_mm256_sub_ps(x, xr), _mm256_set1_ps(c.postscale));

        let t = gather_table8(tab, _mm256_and_si256(xi, _mm256_set1_epi32(63)));
        let e = _mm256_add_epi32(_mm256_srai_epi32(xi, 6), _mm256_set1_epi32(127));
        let e = _mm256_min_epi32(
            _mm256_max_epi32(e, _mm256_setzero_si256()),
            _mm256_set1_epi32(255),
        );
        let yf = _mm256_mul_ps(t, _mm256_castsi256_ps(_mm256_slli_epi32(e, 23)));

        let mut z = _mm256_add_ps(xf, _mm256_set1_ps(c.a1));
        z = _mm256_fmadd_ps(z, xf, _mm256_set1_ps(c.a2));
        z = _mm256_fmadd_ps(z, xf, _mm256_set1_ps(c.a3));
        z = _mm256_fmadd_ps(z, xf, _mm256_set1_ps(c.a4));
        _mm256_mul_ps(z, yf)
    }

    /// `tab[idx]` for eight indices.
    ///
    /// # Safety
    ///
    /// AVX2 must be available, and every lane of `idx` must be in `0..64`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gather_table8(tab: &[f32; 64], idx: __m256i) -> __m256 {
        // SAFETY: every lane of `idx` is in 0..64 (masked by the caller), so
        // each gathered address is inside `tab`.
        _mm256_i32gather_ps::<4>(tab.as_ptr(), idx)
    }

    /// `exp` in place over `v`.
    ///
    /// # Safety
    /// AVX2 and FMA must be available.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exp_batch(v: &mut [f32]) {
        let c = &*EXP_C;
        let tab = &*EXP_TAB;
        let mut k = 0usize;
        while k + 8 <= v.len() {
            let p = v.as_mut_ptr().add(k);
            _mm256_storeu_ps(p, exp8(_mm256_loadu_ps(p), c, tab));
            k += 8;
        }
        for x in &mut v[k..] {
            *x = exp(*x);
        }
    }

    /// `magnitude` and `atan2_deg` over whole buffers of equal length.
    ///
    /// # Safety
    /// AVX2 and FMA must be available, and all four slices the same length.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mag_ang_batch(dx: &[f32], dy: &[f32], mag: &mut [f32], ang: &mut [f32]) {
        let len = dx.len();
        let c = &*ATAN_C;
        let sign = _mm256_set1_ps(-0.0);
        let zero = _mm256_setzero_ps();
        let (p1, p3, p5, p7) = (
            _mm256_set1_ps(c.p1),
            _mm256_set1_ps(c.p3),
            _mm256_set1_ps(c.p5),
            _mm256_set1_ps(c.p7),
        );
        let eps = _mm256_set1_ps(c.eps);
        let (d90, d180, d360) = (
            _mm256_set1_ps(90.0),
            _mm256_set1_ps(180.0),
            _mm256_set1_ps(360.0),
        );
        let mut k = 0usize;
        while k + 8 <= len {
            let x = _mm256_loadu_ps(dx.as_ptr().add(k));
            let y = _mm256_loadu_ps(dy.as_ptr().add(k));
            // magnitude: sqrt(fma(x, x, y*y)).
            let m = _mm256_sqrt_ps(_mm256_fmadd_ps(x, x, _mm256_mul_ps(y, y)));
            _mm256_storeu_ps(mag.as_mut_ptr().add(k), m);

            // atan2_deg, portable form: a true division.
            let ax = _mm256_andnot_ps(sign, x);
            let ay = _mm256_andnot_ps(sign, y);
            // `ax.min(ay)` / `ax.max(ay)`: the intrinsics return `ay` when
            // either is NaN, `f32` returns the non-NaN operand — so where
            // only `ay` is NaN, take `ax`.
            let ay_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(ay, ay);
            let tmin = _mm256_blendv_ps(_mm256_min_ps(ax, ay), ax, ay_nan);
            let tmax = _mm256_blendv_ps(_mm256_max_ps(ax, ay), ax, ay_nan);
            let cc = _mm256_div_ps(tmin, _mm256_add_ps(tmax, eps));
            let c2 = _mm256_mul_ps(cc, cc);
            let mut a = _mm256_fmadd_ps(c2, p7, p5);
            a = _mm256_fmadd_ps(a, c2, p3);
            a = _mm256_fmadd_ps(a, c2, p1);
            a = _mm256_mul_ps(a, cc);
            // `!(ax >= ay)`: NGE_UQ is true when unordered, as the negation is.
            let swap = _mm256_cmp_ps::<_CMP_NGE_UQ>(ax, ay);
            a = _mm256_blendv_ps(a, _mm256_sub_ps(d90, a), swap);
            let negx = _mm256_cmp_ps::<_CMP_LT_OQ>(x, zero);
            a = _mm256_blendv_ps(a, _mm256_sub_ps(d180, a), negx);
            let negy = _mm256_cmp_ps::<_CMP_LT_OQ>(y, zero);
            a = _mm256_blendv_ps(a, _mm256_sub_ps(d360, a), negy);
            _mm256_storeu_ps(ang.as_mut_ptr().add(k), a);
            k += 8;
        }
        while k < len {
            mag[k] = magnitude(dx[k], dy[k]);
            ang[k] = atan2_deg(dy[k], dx[k]);
            k += 1;
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod x8_tests {
    use super::*;

    /// The AVX2 batches must be lane-wise identical to the portable scalar
    /// forms, so where a buffer's vector body ends cannot change a result.
    #[test]
    fn x8_matches_scalar_bitwise() {
        if !avx2_fma() {
            eprintln!("no AVX2+FMA; skipping");
            return;
        }
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 33) as f32 / (1u32 << 31) as f32 - 0.5) * 400.0
        };
        let n = 4096 + 5;
        let xs: Vec<f32> = (0..n).map(|_| next()).collect();
        let mut ys: Vec<f32> = (0..n).map(|_| next()).collect();
        // Axis-aligned and zero gradients exercise the quadrant fixups.
        for (i, y) in ys.iter_mut().enumerate().take(64) {
            *y = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        // Non-finite gradients reach these from a NaN or infinite pixel; put
        // every pairing of them in either operand, in lanes the vector body
        // covers.
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 3.5];
        let mut xs = xs;
        let mut k = 64;
        for &x in &odd {
            for &y in &odd {
                xs[k] = x;
                ys[k] = y;
                k += 1;
            }
        }
        let (mut m, mut a) = (vec![0.0f32; n], vec![0.0f32; n]);
        // SAFETY: AVX2 and FMA were detected above; all buffers are `n` long.
        unsafe { x8::mag_ang_batch(&xs, &ys, &mut m, &mut a) };
        let mut e: Vec<f32> = xs.iter().map(|x| x * 0.05).collect();
        // SAFETY: as above.
        unsafe { x8::exp_batch(&mut e) };
        // Bit for bit, except that two NaNs agree whatever their payload.
        let same = |p: f32, q: f32| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan());
        for i in 0..n {
            let (x, y) = (xs[i], ys[i]);
            let ctx = format!("{i}: x {x} y {y}");
            assert!(same(m[i], magnitude(x, y)), "magnitude {ctx}");
            assert!(same(a[i], atan2_deg(y, x)), "atan2 {ctx}");
            assert!(same(e[i], exp(x * 0.05)), "exp {ctx}");
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod x4_tests {
    use super::*;
    use std::arch::aarch64::{vld1q_f32, vmulq_n_f32, vst1q_f32};

    #[test]
    fn exp_batch_matches_scalar_at_exponent_limits() {
        let mut batch = [
            f32::NEG_INFINITY,
            -4096.0,
            -89.0,
            -88.0,
            -87.0,
            0.0,
            87.0,
            88.0,
            89.0,
            4096.0,
            f32::INFINITY,
            -0.5,
            0.5,
        ];
        let expected = batch.map(|x| exp(x).to_bits());
        exp_batch(&mut batch);
        assert_eq!(batch.map(f32::to_bits), expected);
    }

    /// The four-lane forms must be lane-wise identical to the scalar ones —
    /// that identity is what lets the descriptor vectorise its evaluation while
    /// keeping the reference's scatter order.
    #[test]
    fn x4_matches_scalar_bitwise() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 33) as f32 / (1u32 << 31) as f32 - 0.5) * 400.0
        };
        for _ in 0..4096 {
            let xs = [next(), next(), next(), next()];
            let ys = [next(), next(), next(), next()];
            // SAFETY: NEON is baseline on aarch64.
            unsafe {
                let vx = vld1q_f32(xs.as_ptr());
                let vy = vld1q_f32(ys.as_ptr());
                let mut m = [0.0f32; 4];
                let mut a = [0.0f32; 4];
                let mut e = [0.0f32; 4];
                vst1q_f32(m.as_mut_ptr(), x4::magnitude(vx, vy));
                vst1q_f32(a.as_mut_ptr(), x4::atan2_deg(vy, vx, &ATAN_C));
                vst1q_f32(
                    e.as_mut_ptr(),
                    x4::exp(vmulq_n_f32(vx, 0.01), &EXP_C, &EXP_TAB),
                );
                for l in 0..4 {
                    assert_eq!(
                        m[l].to_bits(),
                        magnitude(xs[l], ys[l]).to_bits(),
                        "magnitude"
                    );
                    assert_eq!(a[l].to_bits(), atan2_deg(ys[l], xs[l]).to_bits(), "atan2");
                    assert_eq!(e[l].to_bits(), exp(xs[l] * 0.01).to_bits(), "exp");
                }
            }
        }
    }
}
