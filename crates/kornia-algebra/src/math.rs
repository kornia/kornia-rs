//! Crate-internal scalar float math abstraction for `std` / `no_std` parity.
//!
//! Dispatches to inherent `f32`/`f64` methods when `feature = "std"` is enabled
//! and falls back to `libm` in `no_std` builds.

pub(crate) trait FloatMath: Copy {
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn atan2(self, other: Self) -> Self;
    fn sqrt(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn exp(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn abs(self) -> Self;
}

macro_rules! impl_float_math {
    (
        $ty:ty,
        $sin:path,
        $cos:path,
        $sin_cos:path,
        $atan2:path,
        $sqrt:path,
        $hypot:path,
        $exp:path,
        $exp_m1:path,
        $ln:path,
        $abs:path
    ) => {
        impl FloatMath for $ty {
            #[inline(always)]
            fn sin(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::sin(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $sin(self)
                }
            }

            #[inline(always)]
            fn cos(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::cos(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $cos(self)
                }
            }

            #[inline(always)]
            fn sin_cos(self) -> (Self, Self) {
                #[cfg(feature = "std")]
                {
                    <$ty>::sin_cos(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $sin_cos(self)
                }
            }

            #[inline(always)]
            fn atan2(self, other: Self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::atan2(self, other)
                }
                #[cfg(not(feature = "std"))]
                {
                    $atan2(self, other)
                }
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::sqrt(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $sqrt(self)
                }
            }

            #[inline(always)]
            fn hypot(self, other: Self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::hypot(self, other)
                }
                #[cfg(not(feature = "std"))]
                {
                    $hypot(self, other)
                }
            }

            #[inline(always)]
            fn exp(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::exp(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $exp(self)
                }
            }

            #[inline(always)]
            fn exp_m1(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::exp_m1(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $exp_m1(self)
                }
            }

            #[inline(always)]
            fn ln(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::ln(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $ln(self)
                }
            }

            #[inline(always)]
            fn abs(self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::abs(self)
                }
                #[cfg(not(feature = "std"))]
                {
                    $abs(self)
                }
            }
        }
    };
}

impl_float_math!(
    f32,
    libm::sinf,
    libm::cosf,
    libm::sincosf,
    libm::atan2f,
    libm::sqrtf,
    libm::hypotf,
    libm::expf,
    libm::expm1f,
    libm::logf,
    libm::fabsf
);

impl_float_math!(
    f64,
    libm::sin,
    libm::cos,
    libm::sincos,
    libm::atan2,
    libm::sqrt,
    libm::hypot,
    libm::exp,
    libm::expm1,
    libm::log,
    libm::fabs
);

#[inline(always)]
pub(crate) fn sin<T: FloatMath>(x: T) -> T {
    FloatMath::sin(x)
}

#[inline(always)]
pub(crate) fn cos<T: FloatMath>(x: T) -> T {
    FloatMath::cos(x)
}

#[inline(always)]
pub(crate) fn sin_cos<T: FloatMath>(x: T) -> (T, T) {
    FloatMath::sin_cos(x)
}

#[inline(always)]
pub(crate) fn atan2<T: FloatMath>(y: T, x: T) -> T {
    FloatMath::atan2(y, x)
}

#[inline(always)]
pub(crate) fn sqrt<T: FloatMath>(x: T) -> T {
    FloatMath::sqrt(x)
}

#[inline(always)]
pub(crate) fn hypot<T: FloatMath>(x: T, y: T) -> T {
    FloatMath::hypot(x, y)
}

#[inline(always)]
pub(crate) fn exp<T: FloatMath>(x: T) -> T {
    FloatMath::exp(x)
}

#[inline(always)]
pub(crate) fn exp_m1<T: FloatMath>(x: T) -> T {
    FloatMath::exp_m1(x)
}

#[inline(always)]
pub(crate) fn ln<T: FloatMath>(x: T) -> T {
    FloatMath::ln(x)
}

#[inline(always)]
pub(crate) fn abs<T: FloatMath>(x: T) -> T {
    FloatMath::abs(x)
}
