//! One fused multiply-add for the code whose output is defined bit for bit.
//!
//! `f32::mul_add` is a single `vfmadd` where the build, or the enclosing
//! `#[target_feature]` function, enables `fma`. Elsewhere it calls the C
//! library's `fmaf`. On x86 the `fmaf` in the mingw-w64 runtime that
//! `windows-gnu` links rounds a split product before the add, so it often
//! differs from a correctly rounded FMA (#1969). The ORB
//! blur, SIFT, the bilateral filter and CLAHE compare their bits with FMA
//! kernels or stored references, so there they use [`mul_add`], which is
//! `libm::fmaf` on that target and `f32::mul_add` on every other.
//!
//! Scalar code that the `avx2,fma` kernels also inline is generic over
//! [`MulAdd`]: those kernels pass [`Native`], the hardware instruction, and
//! the paths that run without them pass [`Exact`]. On every target but
//! `windows-gnu` x86 both are `f32::mul_add`.

/// `a * b + c` with one rounding, on every target.
#[inline(always)]
pub(crate) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        windows,
        target_env = "gnu",
        not(target_feature = "fma")
    ))]
    {
        libm::fmaf(a, b, c)
    }
    #[cfg(not(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        windows,
        target_env = "gnu",
        not(target_feature = "fma")
    )))]
    {
        a.mul_add(b, c)
    }
}

/// How shared scalar code computes a fused multiply-add.
pub(crate) trait MulAdd {
    /// `a * b + c` with one rounding.
    fn mul_add(a: f32, b: f32, c: f32) -> f32;
}

/// [`mul_add`]: for paths that may run without the `fma` target feature.
pub(crate) struct Exact;

/// The hardware FMA: only for code that runs inside a
/// `#[target_feature(enable = "...fma")]` function.
///
/// `f32::mul_add` is the instruction there once optimised, but in a debug
/// build it stays a call to the C library's `fmaf`. So on `windows-gnu` x86
/// this is `_mm_fmadd_ss`, which is fused at every opt level; elsewhere it is
/// `f32::mul_add`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct Native;

impl MulAdd for Exact {
    #[inline(always)]
    fn mul_add(a: f32, b: f32, c: f32) -> f32 {
        mul_add(a, b, c)
    }
}

impl MulAdd for Native {
    #[inline(always)]
    fn mul_add(a: f32, b: f32, c: f32) -> f32 {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            windows,
            target_env = "gnu",
            not(target_feature = "fma")
        ))]
        {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::{_mm_cvtss_f32, _mm_fmadd_ss, _mm_set_ss};
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::{_mm_cvtss_f32, _mm_fmadd_ss, _mm_set_ss};
            // SAFETY: `Native` is only used inside functions that enable `fma`,
            // which their callers check at run time.
            unsafe { _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))) }
        }
        #[cfg(not(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            windows,
            target_env = "gnu",
            not(target_feature = "fma")
        )))]
        {
            a.mul_add(b, c)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`mul_add`] equals `libm::fmaf` bit for bit, on every target.
    #[test]
    fn mul_add_matches_libm_fmaf() {
        // The #1969 example: -210.10194, where windows-gnu's fmaf gave -210.10196.
        let (a, b, c) = (243.708_18_f32, 0.347_473_14_f32, -294.784_f32);
        assert_eq!(mul_add(a, b, c), -210.101_94);
        let cases = [
            (a, b, c),
            (1.0 + f32::EPSILON, 1.0 - f32::EPSILON, -1.0),
            (f32::MAX, 2.0, -f32::MAX),
            (f32::MIN_POSITIVE, 0.5, 0.0),
            (0.0, f32::INFINITY, 1.0),
            (-0.0, 0.0, -0.0),
            (f32::NAN, 1.0, 1.0),
        ];
        for (a, b, c) in cases {
            let (got, want) = (mul_add(a, b, c), libm::fmaf(a, b, c));
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "mul_add({a:e}, {b:e}, {c:e}) = {got:e}, fmaf = {want:e}"
            );
        }
        // Pixel-sized inputs, a range where windows-gnu's fmaf is often wrong.
        let mut s = 0x9e37_79b9_u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 24) as f32 * 512.0 - 256.0
        };
        for _ in 0..100_000 {
            let (a, b, c) = (next(), next(), next());
            assert_eq!(
                mul_add(a, b, c).to_bits(),
                libm::fmaf(a, b, c).to_bits(),
                "mul_add({a:e}, {b:e}, {c:e})"
            );
        }
        assert_eq!(
            <Exact as MulAdd>::mul_add(a, b, c).to_bits(),
            libm::fmaf(a, b, c).to_bits()
        );
    }

    /// [`Native`], inside an `fma` function as the kernels use it, equals
    /// `libm::fmaf` bit for bit, at every opt level.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn native_matches_libm_fmaf_inside_an_fma_function() {
        #[target_feature(enable = "fma")]
        fn native(a: f32, b: f32, c: f32) -> f32 {
            <Native as MulAdd>::mul_add(a, b, c)
        }
        if !std::arch::is_x86_feature_detected!("fma") {
            eprintln!("no FMA; skipping");
            return;
        }
        let mut s = 0x2545_f491_u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 24) as f32 * 512.0 - 256.0
        };
        for _ in 0..100_000 {
            let (a, b, c) = (next(), next(), next());
            // SAFETY: FMA was detected above.
            let got = unsafe { native(a, b, c) };
            assert_eq!(
                got.to_bits(),
                libm::fmaf(a, b, c).to_bits(),
                "native({a:e}, {b:e}, {c:e})"
            );
        }
    }
}
