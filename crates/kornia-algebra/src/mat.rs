//! Macro to define a matrix type.
//!
//! we provide a small `macro_rules!` helper so we can easily support multiple backends and
//! precisions without copy-pasting boilerplate.
//!
//! The generated types are thin `#[repr(transparent)]` newtypes over the
//! corresponding `glam` matrix type and delegate arithmetic to `glam`.
//!
//! # Arguments
//!
//! * `name`        - The name of the matrix type.
//! * `glam_type`   - The underlying `glam` matrix type.
//! * `scalar`      - The scalar type (e.g. `f32` or `f64`).
//! * `array`       - The column-major array type (e.g. `[f32; 4]` for 2x2).
//! * `vec_type`    - The public vector type used for columns and mat-vec mul.
//! * `glam_vec`    - The underlying `glam` vector type.
//! * `cols`        - The column parameters (e.g. `[x_axis, y_axis]`).
//!

use crate::{QuatF32, QuatF64, Vec2F32, Vec2F64, Vec3AF32, Vec3F32, Vec3F64, Vec4F32, Vec4F64};
// `dev-dependencies` link `std` during `--tests`, exposing inherent `f32`/`f64` float methods.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use thiserror::Error;

/// Error from checking that a 3x3 matrix is a proper rotation (an element of `SO(3)`).
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[non_exhaustive]
pub enum RotationError {
    /// The tolerance is negative, NaN or infinite.
    #[error("rotation tolerance must be finite and non-negative, got {tol}")]
    InvalidTolerance {
        /// The rejected tolerance.
        tol: f64,
    },
    /// `max |RᵀR - I|` exceeds the tolerance, or `RᵀR` has a non-finite entry.
    #[error("matrix is not orthonormal: max |R^T R - I| = {max_error}")]
    NotOrthonormal {
        /// Largest absolute entry of `RᵀR - I`; `f64::INFINITY` when an entry is not finite.
        max_error: f64,
    },
    /// The matrix is orthonormal within the tolerance, but `det R` is non-finite, `det R <= 0`
    /// (at any tolerance, e.g. a reflection or singular matrix), or `|det R - 1| > tol`.
    #[error("matrix is not a proper rotation: det R = {det}")]
    NotProper {
        /// Determinant of the matrix.
        det: f64,
    },
    /// The matrix passed the tolerance check, but SVD projection onto `SO(3)` did not converge.
    #[error("failed to project matrix onto SO(3)")]
    ProjectionFailed,
}

/// SVD iteration cap for [`Mat3F64::nearest_rotation`]; 3x3 SVDs converge in far fewer.
const NEAREST_ROTATION_MAX_SVD_ITERATIONS: usize = 1000;

macro_rules! define_matrix_type {
    (
        $(#[$meta:meta])*
        $name:ident,
        $glam_type:ty,
        $scalar:ty,
        $array:ty,
        $vec_type:ty,
        $glam_vec:ty,
        [$($col:ident),+]
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq)]
        #[repr(transparent)]
        pub struct $name(pub $glam_type);

        impl $name {
            /// Create a new matrix from column vectors.
            #[inline]
            pub fn from_cols($($col: $vec_type),+) -> Self {
                Self(<$glam_type>::from_cols(
                    $(<$glam_vec>::from($col)),+
                ))
            }

            /// Create a new matrix from a column-major array.
            #[inline]
            pub fn from_cols_array(arr: &$array) -> Self {
                Self(<$glam_type>::from_cols_array(arr))
            }

            /// Identity matrix.
            pub const IDENTITY: Self = Self(<$glam_type>::IDENTITY);

            /// Zero matrix.
            pub const ZERO: Self = Self(<$glam_type>::ZERO);

            /// Transpose the matrix.
            #[inline]
            pub fn transpose(self) -> Self {
                Self::from(self.0.transpose())
            }

            /// Get the inverse of the matrix.
            #[inline]
            pub fn inverse(self) -> Self {
                Self::from(self.0.inverse())
            }

            /// Get the determinant of the matrix.
            #[inline]
            pub fn determinant(self) -> $scalar {
                self.0.determinant()
            }

            /// Check if all elements are finite.
            #[inline]
            pub fn is_finite(self) -> bool {
                self.0.is_finite()
            }

            /// Create a diagonal matrix from a vector.
            #[inline]
            pub fn from_diagonal(diagonal: $vec_type) -> Self {
                Self(<$glam_type>::from_diagonal(<$glam_vec>::from(diagonal).into()))
            }

            $(
            /// Get the $col column vector.
            #[inline]
            pub fn $col(&self) -> $vec_type {
                <$vec_type>::from(self.0.$col)
            }
            )+
        }

        impl core::ops::Deref for $name {
            type Target = $glam_type;

            #[inline]
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl core::ops::DerefMut for $name {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.0
            }
        }

        // Conversions to and from the underlying glam type.
        impl From<$glam_type> for $name {
            #[inline]
            fn from(m: $glam_type) -> Self {
                Self(m)
            }
        }

        impl From<$name> for $glam_type {
            #[inline]
            fn from(m: $name) -> Self {
                m.0
            }
        }

        // Conversions to and from column-major arrays.
        impl From<$array> for $name {
            #[inline]
            fn from(arr: $array) -> Self {
                Self(<$glam_type>::from_cols_array(&arr))
            }
        }

        impl From<$name> for $array {
            #[inline]
            fn from(m: $name) -> Self {
                m.to_cols_array()
            }
        }

        #[cfg(feature = "approx")]
        impl approx::AbsDiffEq for $name {
            type Epsilon = <$scalar as approx::AbsDiffEq>::Epsilon;

            #[inline]
            fn default_epsilon() -> Self::Epsilon {
                <$scalar as approx::AbsDiffEq>::default_epsilon()
            }

            #[inline]
            fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
                let a: $array = (*self).into();
                let b: $array = (*other).into();
                a.iter()
                    .zip(b.iter())
                    .all(|(ai, bi)| <$scalar as approx::AbsDiffEq>::abs_diff_eq(ai, bi, epsilon))
            }
        }

        #[cfg(feature = "approx")]
        impl approx::RelativeEq for $name {
            #[inline]
            fn default_max_relative() -> Self::Epsilon {
                <$scalar as approx::RelativeEq>::default_max_relative()
            }

            #[inline]
            fn relative_eq(
                &self,
                other: &Self,
                epsilon: Self::Epsilon,
                max_relative: Self::Epsilon,
            ) -> bool {
                let a: $array = (*self).into();
                let b: $array = (*other).into();
                a.iter().zip(b.iter()).all(|(ai, bi)| {
                    <$scalar as approx::RelativeEq>::relative_eq(ai, bi, epsilon, max_relative)
                })
            }
        }

        // Matrix-matrix multiplication.
        impl core::ops::Mul<$name> for $name {
            type Output = $name;

            #[inline]
            fn mul(self, rhs: $name) -> Self::Output {
                $name::from(self.0 * rhs.0)
            }
        }

        // Matrix-vector multiplication.
        impl core::ops::Mul<$vec_type> for $name {
            type Output = $vec_type;

            #[inline]
            fn mul(self, rhs: $vec_type) -> Self::Output {
                <$vec_type>::from(self.0 * <$glam_vec>::from(rhs))
            }
        }

        // Matrix addition
        impl core::ops::Add<$name> for $name {
            type Output = $name;

            #[inline]
            fn add(self, rhs: $name) -> Self::Output {
                $name::from(self.0 + rhs.0)
            }
        }

        // Matrix subtraction
        impl core::ops::Sub<$name> for $name {
            type Output = $name;

            #[inline]
            fn sub(self, rhs: $name) -> Self::Output {
                $name::from(self.0 - rhs.0)
            }
        }

        // Scalar multiplication
        impl core::ops::Mul<$scalar> for $name {
            type Output = $name;

            #[inline]
            fn mul(self, rhs: $scalar) -> Self::Output {
                $name::from(self.0 * rhs)
            }
        }

        // Scalar multiplication (reverse)
        impl core::ops::Mul<$name> for $scalar {
            type Output = $name;

            #[inline]
            fn mul(self, rhs: $name) -> Self::Output {
                $name::from(self * rhs.0)
            }
        }

        // Matrix addition assignment
        impl core::ops::AddAssign<$name> for $name {
            #[inline]
            fn add_assign(&mut self, rhs: $name) {
                self.0 += rhs.0;
            }
        }

        // Matrix subtraction assignment
        impl core::ops::SubAssign<$name> for $name {
            #[inline]
            fn sub_assign(&mut self, rhs: $name) {
                self.0 -= rhs.0;
            }
        }

        // Matrix multiplication assignment
        impl core::ops::MulAssign<$name> for $name {
            #[inline]
            fn mul_assign(&mut self, rhs: $name) {
                self.0 *= rhs.0;
            }
        }

        // Scalar multiplication assignment
        impl core::ops::MulAssign<$scalar> for $name {
            #[inline]
            fn mul_assign(&mut self, rhs: $scalar) {
                self.0 *= rhs;
            }
        }
    };
}

// 2x2 matrix (single and double precision).
define_matrix_type!(
    Mat2F32,
    glam::Mat2,
    f32,
    [f32; 4],
    Vec2F32,
    glam::Vec2,
    [x_axis, y_axis]
);

define_matrix_type!(
    Mat2F64,
    glam::DMat2,
    f64,
    [f64; 4],
    Vec2F64,
    glam::DVec2,
    [x_axis, y_axis]
);

// 3x3 matrix (single and double precision).
define_matrix_type!(
    Mat3F32,
    glam::Mat3,
    f32,
    [f32; 9],
    Vec3F32,
    glam::Vec3,
    [x_axis, y_axis, z_axis]
);

define_matrix_type!(
    Mat3F64,
    glam::DMat3,
    f64,
    [f64; 9],
    Vec3F64,
    glam::DVec3,
    [x_axis, y_axis, z_axis]
);

impl Mat3F64 {
    /// Create a matrix from a row-major array.
    ///
    /// The order is `[r00, r01, r02, r10, r11, r12, r20, r21, r22]`, the transpose of
    /// [`Mat3F64::from_cols_array`].
    ///
    /// # Arguments
    ///
    /// * `m` - The nine elements, row by row.
    ///
    /// # Returns
    ///
    /// The matrix whose row `i` is `m[3 * i..3 * i + 3]`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// let m = Mat3F64::from_rows_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    /// assert_eq!(m.x_axis(), Vec3F64::new(1.0, 4.0, 7.0));
    /// assert_eq!(m * Vec3F64::new(1.0, 0.0, 0.0), Vec3F64::new(1.0, 4.0, 7.0));
    /// ```
    #[inline]
    pub fn from_rows_array(m: &[f64; 9]) -> Self {
        Self(glam::DMat3::from_rows_array(m))
    }

    /// Check that the matrix is a proper rotation within `tol`; on success return
    /// `max |RᵀR - I|`.
    pub(crate) fn validate_rotation(self, tol: f64) -> Result<f64, RotationError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(RotationError::InvalidTolerance { tol });
        }
        // A non-finite entry of the matrix, or an overflow in RᵀR, gives a non-finite residual.
        let max_error = (self.transpose() * self - Self::IDENTITY)
            .to_cols_array()
            .iter()
            .fold(0.0_f64, |acc, v| {
                if v.is_finite() {
                    acc.max(v.abs())
                } else {
                    f64::INFINITY
                }
            });
        if max_error > tol {
            return Err(RotationError::NotOrthonormal { max_error });
        }
        // `det <= 0` is checked on its own so that a reflection fails even when `tol >= 2`.
        let det = self.determinant();
        if !det.is_finite() || det <= 0.0 || (det - 1.0).abs() > tol {
            return Err(RotationError::NotProper { det });
        }
        Ok(max_error)
    }

    /// Return `true` if the matrix is a proper rotation within `tol`.
    ///
    /// Checks `max |RᵀR - I| <= tol` (largest absolute entry), `det R > 0` and
    /// `|det R - 1| <= tol`. Reflections and singular matrices fail at any tolerance;
    /// non-finite entries and invalid tolerances fail too.
    ///
    /// `tol` is meant to be much smaller than 1, e.g. `1e-9` for a matrix built with `f64`
    /// arithmetic. A large tolerance accepts matrices far from any rotation:
    /// `diag(2, 2, 0.25)` has `det = 1` and passes at `tol = 3.0`.
    ///
    /// # Arguments
    ///
    /// * `tol` - Finite, non-negative bound on both `max |RᵀR - I|` and `|det R - 1|`.
    ///
    /// # Returns
    ///
    /// `true` when all the checks pass, `false` otherwise.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// assert!(Mat3F64::IDENTITY.is_rotation(1e-12));
    /// let reflection = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
    /// assert!(!reflection.is_rotation(1e-6));
    /// ```
    #[inline]
    pub fn is_rotation(&self, tol: f64) -> bool {
        self.validate_rotation(tol).is_ok()
    }

    /// Create a 3x3 rotation matrix from a quaternion.
    #[inline]
    pub fn from_quat(quat: QuatF64) -> Self {
        Self(glam::DMat3::from_quat(quat.0))
    }

    /// Round each element to `f32`.
    ///
    /// Not a `From` impl on purpose: it rounds like `as f32`, so it keeps glam's `as_*` name;
    /// `From` is kept for lossless conversions such as `f32` to `f64`.
    ///
    /// # Arguments
    ///
    /// * `self` - The `f64` matrix.
    ///
    /// # Returns
    ///
    /// The `f32` matrix; values outside the `f32` range become `±inf`.
    ///
    /// # Errors
    ///
    /// This method is infallible.
    #[inline]
    pub fn as_mat3af32(self) -> Mat3AF32 {
        Mat3AF32(glam::Mat3A::from(self.0.as_mat3()))
    }

    /// Project the matrix onto the nearest rotation in the Frobenius norm.
    ///
    /// For the SVD `M = U·Σ·Vᵀ` this is `U·diag(1, 1, det(U·Vᵀ))·Vᵀ`. When `U·Vᵀ` is a
    /// reflection, negating a column of `U·Vᵀ` instead gives a rotation that is in general not the
    /// nearest. This is the polar decomposition (Kabsch) step, as in Eigen's `umeyama`.
    ///
    /// nalgebra's 3x3 SVD works on `MᵀM`, so accuracy drops as the second singular value shrinks
    /// next to the largest, e.g. for the covariance of nearly collinear points. On
    /// `A·diag(1, s, 0)·B` with random rotations `A`, `B`, the largest entry error was up to about
    /// `2e-8` at `s = 1e-4`, `2e-4` at `s = 1e-6` and `2e-2` at `s = 1e-7`.
    ///
    /// # Arguments
    ///
    /// * `self` - Any 3x3 matrix, e.g. a noisy rotation.
    ///
    /// # Returns
    ///
    /// The nearest rotation, or `None` if the matrix has a non-finite entry or its SVD does not
    /// converge. The zero matrix, to which every rotation is equally near, gives the identity.
    /// The answer is not unique either below rank 2, or when `det(M) < 0` and the two smallest
    /// singular values are equal.
    ///
    /// # Errors
    ///
    /// This method is infallible; the cases without a result return `None` (see `# Returns`).
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::Mat3F64;
    ///
    /// // A rotation with a little noise on one entry.
    /// let noisy = Mat3F64::from_cols_array(&[1.0, 0.0, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0]);
    /// let r = noisy.nearest_rotation().ok_or("no rotation")?;
    /// assert!((r.determinant() - 1.0).abs() < 1e-12);
    /// # Ok::<(), &str>(())
    /// ```
    pub fn nearest_rotation(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        // nalgebra's SVD, which is more accurate here than `svd3_f64`.
        let m = nalgebra::Matrix3::<f64>::from(self);
        // The 3x3 SVD works on MᵀM; rescaling keeps it from overflowing or underflowing.
        let scale = m.amax();
        if scale == 0.0 {
            return Some(Self::IDENTITY);
        }
        let svd = (m / scale).try_svd(
            true,
            true,
            f64::EPSILON,
            NEAREST_ROTATION_MAX_SVD_ITERATIONS,
        )?;
        let (mut u, v_t) = (svd.u?, svd.v_t?);
        // Singular values come in decreasing order: column 2 of U belongs to the smallest.
        if u.determinant() * v_t.determinant() < 0.0 {
            u.column_mut(2).neg_mut();
        }
        Some(Self::from(u * v_t))
    }
}

impl From<Mat3F64> for nalgebra::Matrix3<f64> {
    /// Converts to a `nalgebra::Matrix3<f64>` with the same rows and columns.
    #[inline]
    fn from(m: Mat3F64) -> Self {
        Self::from_column_slice(&m.to_cols_array())
    }
}

impl From<nalgebra::Matrix3<f64>> for Mat3F64 {
    /// Converts from a `nalgebra::Matrix3<f64>` with the same rows and columns.
    #[inline]
    fn from(m: nalgebra::Matrix3<f64>) -> Self {
        Self(glam::DMat3::from_cols_array_2d(&m.data.0))
    }
}

// 3x3 matrix (aligned, single precision).
define_matrix_type!(
    Mat3AF32,
    glam::Mat3A,
    f32,
    [f32; 9],
    Vec3AF32,
    glam::Vec3A,
    [x_axis, y_axis, z_axis]
);

impl Mat3AF32 {
    /// Create a 3x3 rotation matrix from a quaternion.
    #[inline]
    pub fn from_quat(quat: QuatF32) -> Self {
        Self(glam::Mat3A::from_quat(quat.0))
    }

    /// Project the matrix onto the nearest rotation in the Frobenius norm.
    ///
    /// Computed as [`Mat3F64::nearest_rotation`] on the exact `f64` copy, then rounded to `f32`,
    /// so `f32` and `f64` callers share one SVD path. The rounded result is a rotation to `f32`
    /// precision: `det` and `RᵀR` are off by a few `f32` ulps.
    ///
    /// # Arguments
    ///
    /// * `self` - Any 3x3 matrix, e.g. a noisy rotation.
    ///
    /// # Returns
    ///
    /// The nearest rotation, or `None` in the cases where [`Mat3F64::nearest_rotation`] returns
    /// `None` (a non-finite entry, or an SVD that does not converge).
    ///
    /// # Errors
    ///
    /// This method is infallible; the cases without a result return `None` (see `# Returns`).
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::Mat3AF32;
    ///
    /// // A rotation with a little noise on one entry.
    /// let noisy = Mat3AF32::from_cols_array(&[1.0, 0.0, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0]);
    /// let r = noisy.nearest_rotation().ok_or("no rotation")?;
    /// assert!((r.determinant() - 1.0).abs() < 1e-6);
    /// # Ok::<(), &str>(())
    /// ```
    pub fn nearest_rotation(self) -> Option<Self> {
        Mat3F64::from(self)
            .nearest_rotation()
            .map(Mat3F64::as_mat3af32)
    }
}

impl From<Mat3AF32> for Mat3F64 {
    /// Converts each element to `f64` exactly.
    #[inline]
    fn from(m: Mat3AF32) -> Self {
        Self(m.0.as_dmat3())
    }
}

// 4x4 matrix (single and double precision).
define_matrix_type!(
    Mat4F32,
    glam::Mat4,
    f32,
    [f32; 16],
    Vec4F32,
    glam::Vec4,
    [x_axis, y_axis, z_axis, w_axis]
);

define_matrix_type!(
    Mat4F64,
    glam::DMat4,
    f64,
    [f64; 16],
    Vec4F64,
    glam::DVec4,
    [x_axis, y_axis, z_axis, w_axis]
);

// Dynamic-sized matrices from nalgebra (for optimization and large-scale operations)
/// Dynamic-sized matrix with f32 elements.
#[cfg(feature = "std")]
pub type DMatF32 = nalgebra::DMatrix<f32>;

/// Dynamic-sized matrix with f64 elements.
#[cfg(feature = "std")]
pub type DMatF64 = nalgebra::DMatrix<f64>;

// Fixed 6x6 from nalgebra: glam stops at 4x4. Six is the tangent size of SE(3) and of a
// rotation-plus-translation pose, so normal equations of a pose solve live here.
/// 6x6 matrix with f64 elements, e.g. the `J^T W J` normal matrix of a 6-DoF pose solve.
///
/// A stack value (no allocation). Factorisations are nalgebra's: `cholesky()`,
/// `symmetric_eigen()`.
pub type Mat6F64 = nalgebra::Matrix6<f64>;

/// `R`x`C` matrix with f64 elements, for fixed sizes past glam's 4x4.
///
/// A stack value (no allocation); [`Mat6F64`], [`Mat9F64`] and [`Mat15F64`] are instances.
pub type SMatF64<const R: usize, const C: usize> = nalgebra::SMatrix<f64, R, C>;

/// 9x9 matrix with f64 elements, e.g. the covariance of an IMU navigation state
/// (rotation, velocity, position).
///
/// A stack value (no allocation).
pub type Mat9F64 = SMatF64<9, 9>;

/// 15x15 matrix with f64 elements, e.g. the covariance of an IMU navigation state plus
/// gyroscope and accelerometer biases.
///
/// A stack value (no allocation).
pub type Mat15F64 = SMatF64<15, 15>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SVecF64, Vec15F64, Vec6F64, Vec9F64, SO3F64};

    #[test]
    fn named_fixed_sizes_are_smat_aliases() {
        let _: SMatF64<6, 6> = Mat6F64::identity();
        let _: SVecF64<6> = Vec6F64::zeros();
        let _: SMatF64<9, 9> = Mat9F64::identity();
        let _: SVecF64<9> = Vec9F64::zeros();
        let _: SMatF64<15, 15> = Mat15F64::identity();
        let _: SVecF64<15> = Vec15F64::zeros();
    }

    #[test]
    fn mat3f64_nalgebra_roundtrip_keeps_rows_and_columns() {
        let m = Mat3F64::from_cols_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let n = nalgebra::Matrix3::from(m);
        let rows = nalgebra::Matrix3::new(1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0);
        assert_eq!(n, rows);
        assert_eq!(Mat3F64::from(n), m);

        let v = Vec3F64::new(-1.0, 0.5, 2.0);
        assert_eq!(Vec3F64::from(n * nalgebra::Vector3::from(v)), m * v);
    }

    #[test]
    fn mat6_cholesky_solves_spd_system() {
        // A = M^T M + I is symmetric positive definite
        let m = Mat6F64::from_fn(|i, k| ((i * 7 + k * 3) % 5) as f64 - 2.0);
        let a = m.transpose() * m + Mat6F64::identity();
        let x = Vec6F64::new(1.0, -2.0, 0.5, 3.0, -0.25, 4.0);
        let b = a * x;
        let solved = a.cholesky().map(|c| c.solve(&b)).unwrap();
        assert!((solved - x).amax() < 1e-12);
    }

    // Mat2 tests
    #[test]
    fn test_mat2f32_from_cols() {
        let col1 = Vec2F32::new(1.0, 2.0);
        let col2 = Vec2F32::new(3.0, 4.0);
        let m = Mat2F32::from_cols(col1, col2);
        assert_eq!(m.x_axis(), Vec2F32::new(1.0, 2.0));
        assert_eq!(m.y_axis(), Vec2F32::new(3.0, 4.0));
    }

    #[test]
    fn test_mat2f32_from_cols_array() {
        let arr = [1.0, 2.0, 3.0, 4.0];
        let m = Mat2F32::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec2F32::new(1.0, 2.0));
        assert_eq!(m.y_axis(), Vec2F32::new(3.0, 4.0));
    }

    #[test]
    fn test_mat2f32_identity() {
        let m = Mat2F32::IDENTITY;
        assert_eq!(m.x_axis(), Vec2F32::new(1.0, 0.0));
        assert_eq!(m.y_axis(), Vec2F32::new(0.0, 1.0));
    }

    #[test]
    fn test_mat2f32_transpose() {
        let m = Mat2F32::from_cols_array(&[1.0, 2.0, 3.0, 4.0]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec2F32::new(1.0, 3.0));
        assert_eq!(mt.y_axis(), Vec2F32::new(2.0, 4.0));
    }

    #[test]
    fn test_mat2f32_inverse() {
        let m = Mat2F32::from_cols_array(&[1.0, 0.0, 0.0, 2.0]); // diagonal matrix
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec2F32::new(1.0, 0.0));
        assert_eq!(inv.y_axis(), Vec2F32::new(0.0, 0.5));
    }

    #[test]
    fn test_mat2f32_determinant() {
        let m = Mat2F32::from_cols_array(&[1.0, 2.0, 3.0, 4.0]);
        // det = 1*4 - 3*2 = 4 - 6 = -2
        assert_eq!(m.determinant(), -2.0);
    }

    #[test]
    fn test_mat2f32_conversions() {
        let arr = [1.0, 2.0, 3.0, 4.0];
        let m: Mat2F32 = arr.into();
        assert_eq!(m.x_axis(), Vec2F32::new(1.0, 2.0));
        assert_eq!(m.y_axis(), Vec2F32::new(3.0, 4.0));

        let m_glam: glam::Mat2 = m.into();
        assert_eq!(m_glam.x_axis, glam::Vec2::new(1.0, 2.0));
        assert_eq!(m_glam.y_axis, glam::Vec2::new(3.0, 4.0));

        let m_back: Mat2F32 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f32; 4] = m.into();
        assert_eq!(arr_back, arr);
    }

    #[test]
    fn test_mat2f32_mul_vec2() {
        let m = Mat2F32::IDENTITY;
        let v = Vec2F32::new(1.0, 2.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_mat2f64_mul_vec2() {
        let m = Mat2F64::IDENTITY;
        let v = Vec2F64::new(1.0, 2.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_mat2f64_from_cols() {
        let col1 = Vec2F64::new(1.0, 2.0);
        let col2 = Vec2F64::new(3.0, 4.0);
        let m = Mat2F64::from_cols(col1, col2);
        assert_eq!(m.x_axis(), Vec2F64::new(1.0, 2.0));
        assert_eq!(m.y_axis(), Vec2F64::new(3.0, 4.0));
    }

    #[test]
    fn test_mat2f64_from_cols_array() {
        let arr = [1.0, 2.0, 3.0, 4.0];
        let m = Mat2F64::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec2F64::new(1.0, 2.0));
        assert_eq!(m.y_axis(), Vec2F64::new(3.0, 4.0));
    }

    #[test]
    fn test_mat2f64_identity() {
        let m = Mat2F64::IDENTITY;
        assert_eq!(m.x_axis(), Vec2F64::new(1.0, 0.0));
        assert_eq!(m.y_axis(), Vec2F64::new(0.0, 1.0));
    }

    #[test]
    fn test_mat2f64_transpose() {
        let m = Mat2F64::from_cols_array(&[1.0, 2.0, 3.0, 4.0]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec2F64::new(1.0, 3.0));
        assert_eq!(mt.y_axis(), Vec2F64::new(2.0, 4.0));
    }

    #[test]
    fn test_mat2f64_inverse() {
        let m = Mat2F64::from_cols_array(&[1.0, 0.0, 0.0, 2.0]); // diagonal matrix
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec2F64::new(1.0, 0.0));
        assert_eq!(inv.y_axis(), Vec2F64::new(0.0, 0.5));
    }

    #[test]
    fn test_mat2f64_determinant() {
        let m = Mat2F64::from_cols_array(&[1.0, 2.0, 3.0, 4.0]);
        // det = 1*4 - 3*2 = 4 - 6 = -2
        assert_eq!(m.determinant(), -2.0);
    }

    #[test]
    fn test_mat2f64_conversions() {
        let arr = [1.0, 2.0, 3.0, 4.0];
        let m: Mat2F64 = arr.into();
        assert_eq!(m.x_axis(), Vec2F64::new(1.0, 2.0));
        assert_eq!(m.y_axis(), Vec2F64::new(3.0, 4.0));

        let m_glam: glam::DMat2 = m.into();
        assert_eq!(m_glam.x_axis, glam::DVec2::new(1.0, 2.0));
        assert_eq!(m_glam.y_axis, glam::DVec2::new(3.0, 4.0));

        let m_back: Mat2F64 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f64; 4] = m.into();
        assert_eq!(arr_back, arr);
    }

    // Mat3 tests
    #[test]
    fn test_mat3f32_from_cols() {
        let col1 = Vec3F32::new(1.0, 2.0, 3.0);
        let col2 = Vec3F32::new(4.0, 5.0, 6.0);
        let col3 = Vec3F32::new(7.0, 8.0, 9.0);
        let m = Mat3F32::from_cols(col1, col2, col3);
        assert_eq!(m.x_axis(), Vec3F32::new(1.0, 2.0, 3.0));
        assert_eq!(m.y_axis(), Vec3F32::new(4.0, 5.0, 6.0));
        assert_eq!(m.z_axis(), Vec3F32::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn test_mat3f32_from_cols_array() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m = Mat3F32::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec3F32::new(1.0, 2.0, 3.0));
        assert_eq!(m.y_axis(), Vec3F32::new(4.0, 5.0, 6.0));
        assert_eq!(m.z_axis(), Vec3F32::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn test_mat3f32_identity() {
        let m = Mat3F32::IDENTITY;
        assert_eq!(m.x_axis(), Vec3F32::new(1.0, 0.0, 0.0));
        assert_eq!(m.y_axis(), Vec3F32::new(0.0, 1.0, 0.0));
        assert_eq!(m.z_axis(), Vec3F32::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn test_mat3f32_transpose() {
        let m = Mat3F32::from_cols_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec3F32::new(1.0, 4.0, 7.0));
        assert_eq!(mt.y_axis(), Vec3F32::new(2.0, 5.0, 8.0));
        assert_eq!(mt.z_axis(), Vec3F32::new(3.0, 6.0, 9.0));
    }

    #[test]
    fn test_mat3f32_inverse() {
        let m = Mat3F32::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5]);
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec3F32::new(1.0, 0.0, 0.0));
        assert_eq!(inv.y_axis(), Vec3F32::new(0.0, 0.5, 0.0));
        assert_eq!(inv.z_axis(), Vec3F32::new(0.0, 0.0, 2.0));
    }

    #[test]
    fn test_mat3f32_determinant() {
        let m = Mat3F32::from_cols_array(&[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        assert_eq!(m.determinant(), 24.0);
    }

    #[test]
    fn test_mat3f32_conversions() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m: Mat3F32 = arr.into();
        assert_eq!(m.x_axis(), Vec3F32::new(1.0, 2.0, 3.0));

        let m_glam: glam::Mat3 = m.into();
        assert_eq!(m_glam.x_axis, glam::Vec3::new(1.0, 2.0, 3.0));

        let m_back: Mat3F32 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f32; 9] = m.into();
        assert_eq!(arr_back, arr);
    }

    #[test]
    fn test_mat3f32_mul_vec3() {
        let m = Mat3F32::IDENTITY;
        let v = Vec3F32::new(1.0, 2.0, 3.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_mat3f64_from_cols() {
        let col1 = Vec3F64::new(1.0, 2.0, 3.0);
        let col2 = Vec3F64::new(4.0, 5.0, 6.0);
        let col3 = Vec3F64::new(7.0, 8.0, 9.0);
        let m = Mat3F64::from_cols(col1, col2, col3);
        assert_eq!(m.x_axis(), Vec3F64::new(1.0, 2.0, 3.0));
        assert_eq!(m.y_axis(), Vec3F64::new(4.0, 5.0, 6.0));
        assert_eq!(m.z_axis(), Vec3F64::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn test_mat3f64_from_cols_array() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m = Mat3F64::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec3F64::new(1.0, 2.0, 3.0));
        assert_eq!(m.y_axis(), Vec3F64::new(4.0, 5.0, 6.0));
        assert_eq!(m.z_axis(), Vec3F64::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn test_mat3f64_identity() {
        let m = Mat3F64::IDENTITY;
        assert_eq!(m.x_axis(), Vec3F64::new(1.0, 0.0, 0.0));
        assert_eq!(m.y_axis(), Vec3F64::new(0.0, 1.0, 0.0));
        assert_eq!(m.z_axis(), Vec3F64::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn test_mat3f64_transpose() {
        let m = Mat3F64::from_cols_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec3F64::new(1.0, 4.0, 7.0));
        assert_eq!(mt.y_axis(), Vec3F64::new(2.0, 5.0, 8.0));
        assert_eq!(mt.z_axis(), Vec3F64::new(3.0, 6.0, 9.0));
    }

    #[test]
    fn test_mat3f64_inverse() {
        let m = Mat3F64::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5]);
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec3F64::new(1.0, 0.0, 0.0));
        assert_eq!(inv.y_axis(), Vec3F64::new(0.0, 0.5, 0.0));
        assert_eq!(inv.z_axis(), Vec3F64::new(0.0, 0.0, 2.0));
    }

    #[test]
    fn test_mat3f64_determinant() {
        let m = Mat3F64::from_cols_array(&[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        assert_eq!(m.determinant(), 24.0);
    }

    #[test]
    fn test_mat3f64_conversions() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m: Mat3F64 = arr.into();
        assert_eq!(m.x_axis(), Vec3F64::new(1.0, 2.0, 3.0));

        let m_glam: glam::DMat3 = m.into();
        assert_eq!(m_glam.x_axis, glam::DVec3::new(1.0, 2.0, 3.0));

        let m_back: Mat3F64 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f64; 9] = m.into();
        assert_eq!(arr_back, arr);
    }

    #[test]
    fn test_mat3f64_mul_vec3() {
        let m = Mat3F64::IDENTITY;
        let v = Vec3F64::new(1.0, 2.0, 3.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_inner_field_access() {
        let m = Mat3F32::IDENTITY;
        // This confirms the inner field .0 is accessible
        let _inner = m.0;
        assert_eq!(m.0, glam::Mat3::IDENTITY);
    }

    // Mat3A tests
    #[test]
    fn test_mat3af32_from_cols() {
        let col1 = Vec3AF32::new(1.0, 2.0, 3.0);
        let col2 = Vec3AF32::new(4.0, 5.0, 6.0);
        let col3 = Vec3AF32::new(7.0, 8.0, 9.0);
        let m = Mat3AF32::from_cols(col1, col2, col3);
        assert_eq!(m.x_axis(), Vec3AF32::new(1.0, 2.0, 3.0));
        assert_eq!(m.y_axis(), Vec3AF32::new(4.0, 5.0, 6.0));
        assert_eq!(m.z_axis(), Vec3AF32::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn test_mat3af32_from_cols_array() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m = Mat3AF32::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec3AF32::new(1.0, 2.0, 3.0));
        assert_eq!(m.y_axis(), Vec3AF32::new(4.0, 5.0, 6.0));
        assert_eq!(m.z_axis(), Vec3AF32::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn test_mat3af32_identity() {
        let m = Mat3AF32::IDENTITY;
        assert_eq!(m.x_axis(), Vec3AF32::new(1.0, 0.0, 0.0));
        assert_eq!(m.y_axis(), Vec3AF32::new(0.0, 1.0, 0.0));
        assert_eq!(m.z_axis(), Vec3AF32::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn test_mat3af32_transpose() {
        let m = Mat3AF32::from_cols_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec3AF32::new(1.0, 4.0, 7.0));
        assert_eq!(mt.y_axis(), Vec3AF32::new(2.0, 5.0, 8.0));
        assert_eq!(mt.z_axis(), Vec3AF32::new(3.0, 6.0, 9.0));
    }

    #[test]
    fn test_mat3af32_inverse() {
        let m = Mat3AF32::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5]);
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec3AF32::new(1.0, 0.0, 0.0));
        assert_eq!(inv.y_axis(), Vec3AF32::new(0.0, 0.5, 0.0));
        assert_eq!(inv.z_axis(), Vec3AF32::new(0.0, 0.0, 2.0));
    }

    #[test]
    fn test_mat3af32_determinant() {
        let m = Mat3AF32::from_cols_array(&[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        assert_eq!(m.determinant(), 24.0);
    }

    #[test]
    fn test_mat3af32_conversions() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m: Mat3AF32 = arr.into();
        assert_eq!(m.x_axis(), Vec3AF32::new(1.0, 2.0, 3.0));

        let m_glam: glam::Mat3A = m.into();
        assert_eq!(m_glam.x_axis, glam::Vec3A::new(1.0, 2.0, 3.0));

        let m_back: Mat3AF32 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f32; 9] = m.into();
        assert_eq!(arr_back, arr);
    }

    #[test]
    fn test_mat3af32_mul_vec3af32() {
        let m = Mat3AF32::IDENTITY;
        let v = Vec3AF32::new(1.0, 2.0, 3.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_mat3f64_from_mat3af32() {
        // Not symmetric; 0.1 is not exact in binary, so the f64 must be the f32 value itself.
        let m = Mat3AF32::from_cols_array(&[0.1, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]);
        let wide = Mat3F64::from(m);
        assert_eq!(wide.to_cols_array(), m.to_cols_array().map(f64::from));
        assert_eq!(wide.as_mat3af32(), m);
    }

    #[test]
    fn test_mat3f64_nearest_rotation_keeps_a_rotation() -> Result<(), &'static str> {
        let rotation = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
        let nearest = rotation.nearest_rotation().ok_or("no rotation")?;
        assert!(
            nearest.abs_diff_eq(rotation.0, 1e-12),
            "{nearest:?} != {rotation:?}"
        );
        assert!(
            Mat3F64::from_cols_array(&[f64::NAN; 9])
                .nearest_rotation()
                .is_none(),
            "a NaN matrix has no nearest rotation"
        );
        Ok(())
    }

    /// `M = A·diag(3, 2, −1)·B` (A, B rotations) has `U·Vᵀ = A·diag(1, 1, −1)·B`, a reflection.
    /// Its nearest rotation is `A·B`; negating the third column of `U·Vᵀ` gives a rotation that
    /// is farther from `M`.
    #[test]
    fn test_mat3f64_nearest_rotation_of_a_reflection() -> Result<(), &'static str> {
        let a = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
        let b = SO3F64::exp(Vec3F64::new(-0.6, 0.2, 0.4)).matrix();
        let diag = |x, y, z| Mat3F64::from_diagonal(Vec3F64::new(x, y, z));
        let m = a * diag(3.0, 2.0, -1.0) * b;
        let nearest = m.nearest_rotation().ok_or("no rotation")?;
        assert!(nearest.abs_diff_eq((a * b).0, 1e-9), "{nearest:?}");

        let mut negated = a * diag(1.0, 1.0, -1.0) * b;
        negated.z_axis = -negated.z_axis;
        assert!(
            (negated.determinant() - 1.0).abs() < 1e-9,
            "det {}",
            negated.determinant()
        );
        let distance_to_m = |x: Mat3F64| (x - m).to_cols_array().map(|v| v * v).iter().sum::<f64>();
        let (nearest_sq, negated_sq) = (distance_to_m(a * b), distance_to_m(negated));
        assert!(
            nearest_sq < negated_sq - 0.1,
            "{nearest_sq} vs {negated_sq}"
        );
        Ok(())
    }

    /// The `f32` version is the `f64` result rounded, so both share one SVD path; it rounds the
    /// reflection case to the same rotation and has no result for a NaN matrix.
    #[test]
    fn test_mat3af32_nearest_rotation_is_the_f64_one_rounded() -> Result<(), &'static str> {
        let a = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
        let b = SO3F64::exp(Vec3F64::new(-0.6, 0.2, 0.4)).matrix();
        let diag = |x, y, z| Mat3F64::from_diagonal(Vec3F64::new(x, y, z));
        let noisy = Mat3AF32::from_cols_array(&[1.0, 0.0, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let reflection = (a * diag(3.0, 2.0, -1.0) * b).as_mat3af32();
        for m in [noisy, reflection] {
            let got = m.nearest_rotation().ok_or("no rotation")?;
            let expected = Mat3F64::from(m).nearest_rotation().ok_or("no rotation")?;
            assert_eq!(got, expected.as_mat3af32());
            assert!((got.determinant() - 1.0).abs() < 1e-6, "{got:?}");
        }
        assert!(
            (reflection.nearest_rotation().ok_or("no rotation")? - (a * b).as_mat3af32())
                .to_cols_array()
                .iter()
                .all(|v| v.abs() < 1e-6),
            "the reflection's nearest rotation is A·B"
        );
        assert!(Mat3AF32::from_cols_array(&[f32::NAN; 9])
            .nearest_rotation()
            .is_none());
        Ok(())
    }

    /// Scaling does not change the nearest rotation, also far from 1, where `MᵀM` would overflow
    /// or underflow without the internal rescaling; the zero matrix gives the identity.
    #[test]
    fn test_mat3f64_nearest_rotation_is_scale_invariant() -> Result<(), &'static str> {
        let base = Mat3F64::from_cols_array(&[0.1, 1.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, -0.5]);
        let expected = base.nearest_rotation().ok_or("no rotation")?;
        for s in [1e155, 1e-170, 1e300, 1e-300] {
            let got = (base * s).nearest_rotation().ok_or("no rotation")?;
            assert!(got.abs_diff_eq(expected.0, 1e-12), "scale {s:e}");
        }
        assert_eq!(Mat3F64::ZERO.nearest_rotation(), Some(Mat3F64::IDENTITY));
        Ok(())
    }

    /// The nearest rotation `R` maximises `tr(Rᵀ·M)`: `Rᵀ·M` is symmetric (polar decomposition),
    /// and turning `R` a little in any direction lowers the trace.
    #[test]
    fn test_mat3f64_nearest_rotation_is_exact() -> Result<(), &'static str> {
        // Before #1284, `svd3_f64`'s projection left Rᵀ·M asymmetric by about 2e-5 on this matrix.
        let m = Mat3F64::from_cols_array(&[-0.2, 0.6, -0.6, -0.3, 0.6, -0.3, 0.0, 0.9, -0.8]);
        let r = m.nearest_rotation().ok_or("no rotation")?;
        let p = r.transpose() * m;
        assert!(
            p.abs_diff_eq(p.transpose().0, 1e-12),
            "Rᵀ·M not symmetric: {p:?}"
        );
        let trace = |q: Mat3F64| {
            let a = q.transpose() * m;
            a.x_axis.x + a.y_axis.y + a.z_axis.z
        };
        let axes = [
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        ];
        for axis in axes {
            for angle in [1e-3, -1e-3] {
                let turned = r * SO3F64::exp(axis * angle).matrix();
                assert!(trace(turned) < trace(r), "{axis:?} {angle}");
            }
        }
        Ok(())
    }

    // Mat4 tests
    #[test]
    fn test_mat4f32_from_cols() {
        let col1 = Vec4F32::new(1.0, 2.0, 3.0, 4.0);
        let col2 = Vec4F32::new(5.0, 6.0, 7.0, 8.0);
        let col3 = Vec4F32::new(9.0, 10.0, 11.0, 12.0);
        let col4 = Vec4F32::new(13.0, 14.0, 15.0, 16.0);
        let m = Mat4F32::from_cols(col1, col2, col3, col4);
        assert_eq!(m.x_axis(), Vec4F32::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(m.y_axis(), Vec4F32::new(5.0, 6.0, 7.0, 8.0));
        assert_eq!(m.z_axis(), Vec4F32::new(9.0, 10.0, 11.0, 12.0));
        assert_eq!(m.w_axis(), Vec4F32::new(13.0, 14.0, 15.0, 16.0));
    }

    #[test]
    fn test_mat4f32_from_cols_array() {
        let arr = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let m = Mat4F32::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec4F32::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(m.y_axis(), Vec4F32::new(5.0, 6.0, 7.0, 8.0));
        assert_eq!(m.z_axis(), Vec4F32::new(9.0, 10.0, 11.0, 12.0));
        assert_eq!(m.w_axis(), Vec4F32::new(13.0, 14.0, 15.0, 16.0));
    }

    #[test]
    fn test_mat4f32_identity() {
        let m = Mat4F32::IDENTITY;
        assert_eq!(m.x_axis(), Vec4F32::new(1.0, 0.0, 0.0, 0.0));
        assert_eq!(m.y_axis(), Vec4F32::new(0.0, 1.0, 0.0, 0.0));
        assert_eq!(m.z_axis(), Vec4F32::new(0.0, 0.0, 1.0, 0.0));
        assert_eq!(m.w_axis(), Vec4F32::new(0.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn test_mat4f32_transpose() {
        let m = Mat4F32::from_cols_array(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec4F32::new(1.0, 5.0, 9.0, 13.0));
        assert_eq!(mt.y_axis(), Vec4F32::new(2.0, 6.0, 10.0, 14.0));
        assert_eq!(mt.z_axis(), Vec4F32::new(3.0, 7.0, 11.0, 15.0));
        assert_eq!(mt.w_axis(), Vec4F32::new(4.0, 8.0, 12.0, 16.0));
    }

    #[test]
    fn test_mat4f32_inverse() {
        let m = Mat4F32::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.5,
        ]); // diagonal matrix
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec4F32::new(1.0, 0.0, 0.0, 0.0));
        assert_eq!(inv.y_axis(), Vec4F32::new(0.0, 0.5, 0.0, 0.0));
        assert_eq!(inv.z_axis(), Vec4F32::new(0.0, 0.0, 0.25, 0.0));
        assert_eq!(inv.w_axis(), Vec4F32::new(0.0, 0.0, 0.0, 2.0));
    }

    #[test]
    fn test_mat4f32_determinant() {
        let m = Mat4F32::from_cols_array(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0,
        ]);
        assert_eq!(m.determinant(), 120.0);
    }

    #[test]
    fn test_mat4f32_conversions() {
        let arr = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let m: Mat4F32 = arr.into();
        assert_eq!(m.x_axis(), Vec4F32::new(1.0, 2.0, 3.0, 4.0));

        let m_glam: glam::Mat4 = m.into();
        assert_eq!(m_glam.x_axis, glam::Vec4::new(1.0, 2.0, 3.0, 4.0));

        let m_back: Mat4F32 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f32; 16] = m.into();
        assert_eq!(arr_back, arr);
    }

    #[test]
    fn test_mat4f32_mul_vec4() {
        let m = Mat4F32::IDENTITY;
        let v = Vec4F32::new(1.0, 2.0, 3.0, 4.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_mat4f64_from_cols() {
        let col1 = Vec4F64::new(1.0, 2.0, 3.0, 4.0);
        let col2 = Vec4F64::new(5.0, 6.0, 7.0, 8.0);
        let col3 = Vec4F64::new(9.0, 10.0, 11.0, 12.0);
        let col4 = Vec4F64::new(13.0, 14.0, 15.0, 16.0);
        let m = Mat4F64::from_cols(col1, col2, col3, col4);
        assert_eq!(m.x_axis(), Vec4F64::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(m.y_axis(), Vec4F64::new(5.0, 6.0, 7.0, 8.0));
        assert_eq!(m.z_axis(), Vec4F64::new(9.0, 10.0, 11.0, 12.0));
        assert_eq!(m.w_axis(), Vec4F64::new(13.0, 14.0, 15.0, 16.0));
    }

    #[test]
    fn test_mat4f64_from_cols_array() {
        let arr = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let m = Mat4F64::from_cols_array(&arr);
        assert_eq!(m.x_axis(), Vec4F64::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(m.y_axis(), Vec4F64::new(5.0, 6.0, 7.0, 8.0));
        assert_eq!(m.z_axis(), Vec4F64::new(9.0, 10.0, 11.0, 12.0));
        assert_eq!(m.w_axis(), Vec4F64::new(13.0, 14.0, 15.0, 16.0));
    }

    #[test]
    fn test_mat4f64_identity() {
        let m = Mat4F64::IDENTITY;
        assert_eq!(m.x_axis(), Vec4F64::new(1.0, 0.0, 0.0, 0.0));
        assert_eq!(m.y_axis(), Vec4F64::new(0.0, 1.0, 0.0, 0.0));
        assert_eq!(m.z_axis(), Vec4F64::new(0.0, 0.0, 1.0, 0.0));
        assert_eq!(m.w_axis(), Vec4F64::new(0.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn test_mat4f64_transpose() {
        let m = Mat4F64::from_cols_array(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ]);
        let mt = m.transpose();
        assert_eq!(mt.x_axis(), Vec4F64::new(1.0, 5.0, 9.0, 13.0));
        assert_eq!(mt.y_axis(), Vec4F64::new(2.0, 6.0, 10.0, 14.0));
        assert_eq!(mt.z_axis(), Vec4F64::new(3.0, 7.0, 11.0, 15.0));
        assert_eq!(mt.w_axis(), Vec4F64::new(4.0, 8.0, 12.0, 16.0));
    }

    #[test]
    fn test_mat4f64_inverse() {
        let m = Mat4F64::from_cols_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.5,
        ]); // diagonal matrix
        let inv = m.inverse();
        assert_eq!(inv.x_axis(), Vec4F64::new(1.0, 0.0, 0.0, 0.0));
        assert_eq!(inv.y_axis(), Vec4F64::new(0.0, 0.5, 0.0, 0.0));
        assert_eq!(inv.z_axis(), Vec4F64::new(0.0, 0.0, 0.25, 0.0));
        assert_eq!(inv.w_axis(), Vec4F64::new(0.0, 0.0, 0.0, 2.0));
    }

    #[test]
    fn test_mat4f64_determinant() {
        let m = Mat4F64::from_cols_array(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0,
        ]);
        assert_eq!(m.determinant(), 120.0);
    }

    #[test]
    fn test_mat4f64_conversions() {
        let arr = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let m: Mat4F64 = arr.into();
        assert_eq!(m.x_axis(), Vec4F64::new(1.0, 2.0, 3.0, 4.0));

        let m_glam: glam::DMat4 = m.into();
        assert_eq!(m_glam.x_axis, glam::DVec4::new(1.0, 2.0, 3.0, 4.0));

        let m_back: Mat4F64 = m_glam.into();
        assert_eq!(m_back, m);

        let arr_back: [f64; 16] = m.into();
        assert_eq!(arr_back, arr);
    }

    #[test]
    fn test_mat4f64_mul_vec4() {
        let m = Mat4F64::IDENTITY;
        let v = Vec4F64::new(1.0, 2.0, 3.0, 4.0);
        let result = m * v;
        assert_eq!(result, v);
    }

    #[test]
    fn test_mat2f32_assign_ops() {
        let mut m = Mat2F32::IDENTITY;
        m += Mat2F32::IDENTITY;
        assert_eq!(m.x_axis(), Vec2F32::new(2.0, 0.0));

        m -= Mat2F32::IDENTITY;
        assert_eq!(m, Mat2F32::IDENTITY);

        m *= 2.0;
        assert_eq!(m.x_axis(), Vec2F32::new(2.0, 0.0));

        let mut m2 = Mat2F32::IDENTITY;
        m2 *= Mat2F32::IDENTITY;
        assert_eq!(m2, Mat2F32::IDENTITY);
    }

    #[test]
    fn test_mat3f32_from_diagonal() {
        let diag = Vec3F32::new(1.0, 2.0, 3.0);
        let m = Mat3F32::from_diagonal(diag);
        assert_eq!(m.x_axis(), Vec3F32::new(1.0, 0.0, 0.0));
        assert_eq!(m.y_axis(), Vec3F32::new(0.0, 2.0, 0.0));
        assert_eq!(m.z_axis(), Vec3F32::new(0.0, 0.0, 3.0));
    }

    #[test]
    fn test_mat3f64_from_rows_array() {
        let arr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let m = Mat3F64::from_rows_array(&arr);
        assert_eq!(m.x_axis(), Vec3F64::new(1.0, 4.0, 7.0));
        assert_eq!(m.y_axis(), Vec3F64::new(2.0, 5.0, 8.0));
        assert_eq!(m.z_axis(), Vec3F64::new(3.0, 6.0, 9.0));
        assert_eq!(m.transpose(), Mat3F64::from_cols_array(&arr));

        // +90 degrees about +Z, written row by row, maps +X to +Y.
        let rot_z90 = Mat3F64::from_rows_array(&[0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            rot_z90 * Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0)
        );
    }

    #[test]
    fn test_mat3f64_is_rotation() {
        assert!(Mat3F64::IDENTITY.is_rotation(0.0));
        assert!(SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8))
            .matrix()
            .is_rotation(1e-12));

        // Reflections are orthonormal with det = -1: rejected even at a large tolerance.
        let reflection = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
        assert!(!reflection.is_rotation(1e-3));
        assert!(!reflection.is_rotation(2.5));
        assert!(!(Mat3F64::IDENTITY * -1.0).is_rotation(1e-3));

        // Scale and shear pass only when the tolerance covers them.
        let scaled = Mat3F64::IDENTITY * 1.01; // max |RᵀR - I| = 0.0201, det = 1.030301
        assert!(!scaled.is_rotation(1e-3));
        assert!(!scaled.is_rotation(0.025));
        assert!(scaled.is_rotation(0.05));
        let sheared = Mat3F64::from_rows_array(&[1.0, 1e-3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(!sheared.is_rotation(1e-4));
        assert!(sheared.is_rotation(2e-3));
        assert!(!Mat3F64::ZERO.is_rotation(1e-3));
        assert!(!Mat3F64::ZERO.is_rotation(1.5));
        assert!(!(Mat3F64::IDENTITY * 1e110).is_rotation(1e250));

        // The documented large-tolerance case: RᵀR - I = diag(3, 3, -0.9375), det = 1.
        let far = Mat3F64::from_diagonal(Vec3F64::new(2.0, 2.0, 0.25));
        assert!(far.is_rotation(3.0));
        assert!(!far.is_rotation(2.9));

        // Non-finite entries, overflow in RᵀR, and invalid tolerances.
        let mut with_nan = Mat3F64::IDENTITY;
        with_nan.x_axis.y = f64::NAN;
        assert!(!with_nan.is_rotation(1e-3));
        let mut with_inf = Mat3F64::IDENTITY;
        with_inf.y_axis.z = f64::INFINITY;
        assert!(!with_inf.is_rotation(1e-3));
        assert!(!(Mat3F64::IDENTITY * 1e200).is_rotation(1e-3));
        assert!(!Mat3F64::IDENTITY.is_rotation(-1e-6));
        assert!(!Mat3F64::IDENTITY.is_rotation(f64::NAN));
        assert!(!Mat3F64::IDENTITY.is_rotation(f64::INFINITY));
    }
}
