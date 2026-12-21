//! # SO(3) — The Special Orthogonal Group in 3D
//!
//! SO(3) is the group of 3D rotations: 3×3 orthogonal matrices with determinant +1.
//! It has 3 degrees of freedom and is topologically **RP³** (real projective 3-space).
//!
//! ## Internal representation: unit quaternions (SU(2))
//!
//! [`SO3F32`] stores rotations as unit quaternions. Crucially, a unit quaternion is an
//! element of **SU(2)**, which is the **double cover** of SO(3) — not SO(3) itself.
//! The naming `SO3F32` reflects what the type *represents* (a 3D rotation), but the
//! internal storage carries strictly more structure than SO(3).
//!
//! The double cover means:
//! - Every rotation R ∈ SO(3) corresponds to **two** quaternions: `q` and `-q`.
//! - SU(2) is topologically S³ (the 3-sphere, simply connected).
//! - SO(3) is topologically RP³ = S³/{±1} (antipodal points identified, not simply connected).
//! - A 360° rotation takes `q → -q` in SU(2) (different point). A 720° rotation
//!   takes `q → -q → q` (back to start). Objects sensitive to this are **spinors**.
//!
//! ## The exp/log maps
//!
//! The Lie algebra **so(3)** is the space of 3×3 skew-symmetric matrices, isomorphic
//! to R³ via the hat operator. A vector `v ∈ R³` represents an axis-angle rotation:
//! the direction is the rotation axis, the magnitude is the angle in radians.
//!
//! - `exp(v)`: axis-angle vector → unit quaternion. This is `q = (cos(θ/2), sin(θ/2) · axis)`.
//! - `log()`: unit quaternion → axis-angle vector. Inverse of exp.
//!
//! Note the **half-angle**: this is the SU(2) → SO(3) covering map in action. A full
//! rotation of θ = 2π gives `q = (cos(π), sin(π) · axis) = (-1, 0, 0, 0) = -I`,
//! which is the antipode of the identity in SU(2), but maps to the identity in SO(3).
//!
//! ## Jacobians
//!
//! The left and right Jacobians describe how the exponential map distorts
//! infinitesimal tangent vectors. They are essential for optimization on the
//! rotation manifold (Levenberg-Marquardt, Gauss-Newton). They use Taylor series
//! approximations at small angles (θ² < 1e-2 in f32, θ < 1e-10 in f64) to maintain
//! numerical stability and prevent catastrophic cancellation.

use crate::{
    param::{Param, ParamError},
    Mat3AF32, Mat3F64, Mat4F32, Mat4F64, QuatF32, QuatF64, RotationError, Vec3AF32, Vec3F64,
};
// `dev-dependencies` link `std` during `--tests`, exposing inherent `f32`/`f64` float methods.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
#[cfg(feature = "rand")]
use rand::RngExt;
const SMALL_ANGLE_EPSILON: f32 = 1.0e-8;
const SMALL_ANGLE_EPSILON_F64: f64 = 1.0e-10;
/// Threshold on θ² below which Taylor expansion is used for f32 Jacobians.
/// In f32, `1.0 - cos(θ)` cancels to 0.0 for θ < 1e-4. Below θ² = 1e-2 (θ < 0.1 rad),
/// 4th-order Taylor series avoids cancellation with truncation error (< 1e-9) well below f32::EPSILON.
pub(crate) const JACOBIAN_TAYLOR_THRESHOLD_F32: f32 = 1.0e-2;

/// `max |RᵀR - I|` above which [`SO3F64::try_from_matrix`] projects onto `SO(3)` first.
/// Below it the quaternion extraction error is at most of the same order, so the SVD is skipped.
const TRY_FROM_MATRIX_PROJECT_THRESHOLD: f64 = 1.0e-12;

/// A 3D rotation, stored as a unit quaternion.
///
/// Internally an element of SU(2) ≅ S³, projected to SO(3) ≅ RP³ via the 2:1
/// covering map. See the [module-level documentation](self) for details.
///
/// # Important
///
/// - `q` and `-q` represent the **same rotation**. When comparing SO3F32 values,
///   both signs must be checked.
/// - [`from_matrix`](SO3F32::from_matrix) chooses one of the two possible quaternions.
///   There is no globally continuous way to make this choice — discontinuities
///   (quaternion sign flips) are unavoidable over the full rotation group.
/// - Composition (`*`) keeps `|q|` at 1 to second order (Sophus's rule); call
///   `q.normalize()` after building from a raw, non-unit quaternion.
///
/// Note regarding `PartialEq`:
///   Quaternions form a double cover for SO3, meaning `q` and `-q` represent the
///   same rotation. However, `PartialEq` performs an exact, member-wise comparison
///   and will return `false` for `q` and `-q`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SO3F32 {
    pub q: QuatF32,
}

impl SO3F32 {
    pub const IDENTITY: Self = Self {
        q: QuatF32::IDENTITY,
    };

    /// Create a new SO3F32 from a quaternion.
    /// NOTE: quaternion should be normalized
    #[inline]
    pub fn new(quat: QuatF32) -> Self {
        Self { q: quat }
    }

    pub fn from_array(arr: [f32; 4]) -> Self {
        Self {
            q: QuatF32::from_array(arr),
        }
    }

    pub fn to_array(&self) -> [f32; 4] {
        self.q.to_array()
    }

    /// Create a new SO3F32 from a quaternion.
    /// NOTE: quaternion should be normalized
    #[inline]
    pub fn from_quaternion(quat: QuatF32) -> Self {
        Self::new(quat)
    }

    pub fn from_matrix(mat: &Mat3AF32) -> Self {
        Self {
            q: QuatF32::from_mat3a(mat),
        }
    }

    pub fn from_matrix4(mat: &Mat4F32) -> Self {
        Self {
            q: QuatF32::from_mat4(mat),
        }
    }

    #[cfg(feature = "rand")]
    pub fn from_random() -> Self {
        let mut rng = rand::rng();

        let r1: f32 = rng.random();
        let r2: f32 = rng.random();
        let r3: f32 = rng.random();

        // Correct uniform random quaternion generation (Shoemake method)
        let one_minus_r1_sqrt = (1.0 - r1).sqrt();
        let r1_sqrt = r1.sqrt();

        let w = one_minus_r1_sqrt * (2.0 * core::f32::consts::PI * r2).cos();
        let x = one_minus_r1_sqrt * (2.0 * core::f32::consts::PI * r2).sin();
        let y = r1_sqrt * (2.0 * core::f32::consts::PI * r3).cos();
        let z = r1_sqrt * (2.0 * core::f32::consts::PI * r3).sin();

        Self {
            q: QuatF32::from_xyzw(x, y, z, w).normalize(),
        }
    }

    #[inline]
    pub fn rplus(&self, tau: Vec3AF32) -> Self {
        *self * SO3F32::exp(tau)
    }

    #[inline]
    pub fn rminus(&self, other: &Self) -> Vec3AF32 {
        (self.inverse() * *other).log()
    }

    /// Geodesic interpolation `self ∘ exp(t · log(self⁻¹ ∘ other))` (slerp)
    /// along the shortest arc; at exactly π the direction is arbitrary.
    /// `t = 0` gives `self`, `t = 1` gives `other` up to round-off, other
    /// values of `t` extrapolate at the same rate (Solà et al. 2018, "A micro
    /// Lie theory").
    #[inline]
    pub fn interpolate(&self, other: &Self, t: f32) -> Self {
        self.rplus(self.rminus(other) * t)
    }

    #[inline]
    pub fn lplus(tau: Vec3AF32, x: &Self) -> Self {
        SO3F32::exp(tau) * *x
    }

    #[inline]
    pub fn lminus(y: &Self, x: &Self) -> Vec3AF32 {
        (*y * x.inverse()).log()
    }

    pub fn matrix(&self) -> Mat3AF32 {
        Mat3AF32::from_quat(self.q)
    }

    pub fn adjoint(&self) -> Mat3AF32 {
        self.matrix()
    }

    pub fn inverse(&self) -> Self {
        Self {
            q: self.q.inverse(),
        }
    }

    /// Return the rotation angle in radians.
    ///
    /// Computes the shortest rotation angle corresponding to this rotation element.
    /// The returned angle is in radians and belongs to `[0, π]` for finite, non-zero quaternions.
    /// Zero or non-finite quaternions return `NaN`.
    ///
    /// For any finite, non-zero quaternion, the calculated angle is invariant under common non-zero
    /// rescaling, provided the scaled quaternion remains finite and non-zero. Components are
    /// scaled by their maximum magnitude to guard against intermediate overflow, and the vector
    /// norm is computed via `hypot` to avoid underflow caused by squaring small vector components.
    ///
    /// Uses the numerically stable quaternion-based formula:
    /// `2.0 * atan2(|v|, |w|)`, where `v` is the quaternion's vector part and `w` is its scalar part.
    /// This formulation naturally accounts for quaternion double-cover (`q` and `-q`).
    /// When comparing against the identity rotation, this directly matches the geodesic
    /// distance formula implemented in Eigen's [`QuaternionBase::angularDistance()`](https://gitlab.com/libeigen/eigen/-/blob/master/Eigen/src/Geometry/Quaternion.h)
    /// (`2 * atan2(d.vec().norm(), abs(d.w()))`).
    ///
    /// # Arguments
    ///
    /// * `self` - The rotation represented by a finite, non-zero quaternion.
    ///
    /// # Returns
    ///
    /// The shortest rotation angle in radians, in the range `[0, π]`, or `NaN` if the quaternion is zero or non-finite.
    ///
    /// # Errors
    ///
    /// This method does not return an error.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::{SO3F32, Vec3AF32};
    ///
    /// let rot = SO3F32::IDENTITY;
    /// assert_eq!(rot.angle(), 0.0);
    ///
    /// let rot_90 = SO3F32::exp(Vec3AF32::new(core::f32::consts::FRAC_PI_2, 0.0, 0.0));
    /// assert!((rot_90.angle() - core::f32::consts::FRAC_PI_2).abs() < 1e-6);
    /// ```
    #[inline]
    pub fn angle(&self) -> f32 {
        if !self.q.is_finite() {
            return f32::NAN;
        }

        let ax = self.q.x.abs();
        let ay = self.q.y.abs();
        let az = self.q.z.abs();
        let aw = self.q.w.abs();
        let m = ax.max(ay).max(az).max(aw);

        if m == 0.0 {
            return f32::NAN;
        }

        let xs = self.q.x / m;
        let ys = self.q.y / m;
        let zs = self.q.z / m;
        let ws = self.q.w / m;

        let v_norm = xs.hypot(ys).hypot(zs);
        2.0 * v_norm.atan2(ws.abs())
    }

    pub fn exp(v: Vec3AF32) -> Self {
        let theta_sq = v.dot(v);
        let theta = theta_sq.sqrt();
        let theta_half: f32 = 0.5 * theta;

        let (w, b) = if theta < SMALL_ANGLE_EPSILON {
            // using the taylor series expansion of cos(x/2) and sin(x/2)/x around 0
            (1.0 - theta_sq / 8.0, 0.5 - theta_sq / 48.0)
        } else {
            (theta_half.cos(), theta_half.sin() / theta)
        };

        let xyz = b * v;

        Self {
            q: QuatF32::from_xyzw(xyz.x, xyz.y, xyz.z, w),
        }
    }

    /// Lie group -> Lie algebra
    pub fn log(&self) -> Vec3AF32 {
        let mut w = self.q.w;
        let mut vec = Vec3AF32::new(self.q.x, self.q.y, self.q.z);

        if w < 0.0 {
            w = -w;
            vec = -vec;
        }

        let theta_sq = vec.dot(vec);
        let theta = theta_sq.sqrt();

        if theta > SMALL_ANGLE_EPSILON {
            // Use atan2 rather than acos(w): near identity w rounds to 1.0 and
            // acos(1.0) = 0 collapses the result, whereas atan2 stays accurate.
            let half_theta = theta.atan2(w);
            let scale = 2.0 * half_theta / theta;
            vec * scale
        } else {
            // Small-angle approximation (Taylor series)
            let scale = 2.0 / w;
            vec * scale
        }
    }

    /// Vector space -> Lie algebra
    pub fn hat(v: Vec3AF32) -> Mat3AF32 {
        let (a, b, c) = (v.x, v.y, v.z);
        Mat3AF32::from_cols_array(&[0.0, c, -b, -c, 0.0, a, b, -a, 0.0])
    }

    /// Lie algebra -> vector space
    pub fn vee(omega: Mat3AF32) -> Vec3AF32 {
        let a = omega.y_axis.z;
        let b = omega.z_axis.x;
        let c = omega.x_axis.y;
        Vec3AF32::new(a, b, c)
    }

    pub fn vee4(omega: Mat4F32) -> Vec3AF32 {
        let a = omega.y_axis.z;
        let b = omega.z_axis.x;
        let c = omega.x_axis.y;
        Vec3AF32::new(a, b, c)
    }

    /// Left Jacobian of SO(3) at `v`.
    pub fn left_jacobian(v: Vec3AF32) -> Mat3AF32 {
        let skew = Self::hat(v);
        let (a, b) = jacobian_coefficients_f32(v.dot(v));
        Mat3AF32::IDENTITY + a * skew + b * (skew * skew)
    }

    /// Right Jacobian of SO(3) at `v`.
    pub fn right_jacobian(v: Vec3AF32) -> Mat3AF32 {
        let skew = Self::hat(v);
        let (a, b) = jacobian_coefficients_f32(v.dot(v));
        Mat3AF32::IDENTITY - a * skew + b * (skew * skew)
    }
}

/// `(1 − cos θ)/θ²` and `(θ − sin θ)/θ³`, the coefficients of the SO(3)
/// Jacobians. Below 0.1 rad (theta2 < 1e-2) in f32, `1 − cos θ` cancels
/// drastically to 0.0, so their Taylor series is used there.
#[inline]
pub(crate) fn jacobian_coefficients_f32(theta2: f32) -> (f32, f32) {
    if theta2 < JACOBIAN_TAYLOR_THRESHOLD_F32 {
        let theta4 = theta2 * theta2;
        (
            0.5 - theta2 / 24.0 + theta4 / 720.0,
            (1.0 / 6.0) - theta2 / 120.0 + theta4 / 5040.0,
        )
    } else {
        let theta = theta2.sqrt();
        (
            (1.0 - theta.cos()) / theta2,
            (theta - theta.sin()) / (theta2 * theta),
        )
    }
}

impl core::ops::Mul<SO3F32> for SO3F32 {
    type Output = SO3F32;

    /// Quaternion product with Sophus's renormalization `q · 2 / (1 + |q|²)`,
    /// so composition chains stay on the group. Inputs are assumed unit: this
    /// corrects round-off drift, it does not project far-off quaternions.
    fn mul(self, rhs: Self) -> Self::Output {
        let q = self.q * rhs.q;
        let n2 = q.length_squared();
        // Fast path only (Sophus parity): `s` would be exactly 1.
        if n2 == 1.0 {
            return Self { q };
        }
        Self {
            q: QuatF32(q.0 * (2.0 / (1.0 + n2))),
        }
    }
}

impl Param for SO3F32 {
    const GLOBAL_SIZE: usize = 4;
    const LOCAL_SIZE: usize = 3;

    #[inline]
    fn plus(x: &[f32], delta: &[f32], out: &mut [f32]) -> Result<(), ParamError> {
        if x.len() < Self::GLOBAL_SIZE {
            return Err(ParamError::WrongGlobalSize {
                expected: Self::GLOBAL_SIZE,
                got: x.len(),
            });
        }
        if delta.len() < Self::LOCAL_SIZE {
            return Err(ParamError::WrongLocalSize {
                expected: Self::LOCAL_SIZE,
                got: delta.len(),
            });
        }
        if out.len() < Self::GLOBAL_SIZE {
            return Err(ParamError::WrongOutSize {
                expected: Self::GLOBAL_SIZE,
                got: out.len(),
            });
        }

        let q = QuatF32::from_array([x[0], x[1], x[2], x[3]]).normalize();
        let so3 = SO3F32::new(q);
        let tau = Vec3AF32::new(delta[0], delta[1], delta[2]);
        let so3_plus = so3.rplus(tau);
        out[..Self::GLOBAL_SIZE].copy_from_slice(&so3_plus.to_array());
        Ok(())
    }
}

impl core::ops::MulAssign<SO3F32> for SO3F32 {
    #[inline]
    fn mul_assign(&mut self, rhs: SO3F32) {
        *self = *self * rhs;
    }
}

impl core::ops::Mul<Vec3AF32> for SO3F32 {
    type Output = Vec3AF32;

    fn mul(self, rhs: Vec3AF32) -> Self::Output {
        let result = self.q.mul_vec3([rhs.x, rhs.y, rhs.z]);
        Vec3AF32::new(result[0], result[1], result[2])
    }
}

#[cfg(feature = "approx")]
impl approx::AbsDiffEq for SO3F32 {
    type Epsilon = <QuatF32 as approx::AbsDiffEq>::Epsilon;

    #[inline]
    fn default_epsilon() -> Self::Epsilon {
        <QuatF32 as approx::AbsDiffEq>::default_epsilon()
    }

    #[inline]
    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        self.q.abs_diff_eq(&other.q, epsilon)
    }
}

#[cfg(feature = "approx")]
impl approx::RelativeEq for SO3F32 {
    #[inline]
    fn default_max_relative() -> Self::Epsilon {
        <QuatF32 as approx::RelativeEq>::default_max_relative()
    }

    #[inline]
    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        self.q.relative_eq(&other.q, epsilon, max_relative)
    }
}

/// A 3D rotation in double precision, stored as a unit quaternion.
///
/// The `f64` counterpart of [`SO3F32`]: same SU(2) → SO(3) double-cover
/// semantics (`q` and `-q` are the same rotation), same exp/log/hat/vee and
/// Jacobian conventions, computed in double precision. See the
/// [module-level documentation](self) and [`SO3F32`] for the full discussion.
///
/// Unlike [`SO3F32`], this type does not implement [`Param`]: the optimizer's
/// parameter interface is currently `f32`-only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SO3F64 {
    /// The underlying unit quaternion.
    pub q: QuatF64,
}

impl SO3F64 {
    /// The identity rotation.
    pub const IDENTITY: Self = Self {
        q: QuatF64::IDENTITY,
    };

    /// Create a new SO3F64 from a quaternion.
    /// NOTE: quaternion should be normalized
    #[inline]
    pub fn new(quat: QuatF64) -> Self {
        Self { q: quat }
    }

    /// Create from a `[x, y, z, w]` quaternion array.
    pub fn from_array(arr: [f64; 4]) -> Self {
        Self {
            q: QuatF64::from_array(arr),
        }
    }

    /// Convert to a `[x, y, z, w]` quaternion array.
    pub fn to_array(&self) -> [f64; 4] {
        self.q.to_array()
    }

    /// Create a new SO3F64 from a quaternion.
    /// NOTE: quaternion should be normalized
    #[inline]
    pub fn from_quaternion(quat: QuatF64) -> Self {
        Self::new(quat)
    }

    /// Create from a 3x3 rotation matrix (chooses one of the two quaternions).
    pub fn from_matrix(mat: &Mat3F64) -> Self {
        Self {
            q: QuatF64::from_mat3(mat),
        }
    }

    /// Create from a 3x3 matrix after checking it is a proper rotation within `tol`.
    ///
    /// The checks are those of [`Mat3F64::is_rotation`]: `max |RᵀR - I| <= tol`, `det R > 0` and
    /// `|det R - 1| <= tol`. When `max |RᵀR - I|` is above `1e-12`, `mat` is first replaced by
    /// [`Mat3F64::nearest_rotation`] so that drift within `tol` does not bias the quaternion. Like
    /// [`SO3F64::from_matrix`], it chooses one of the two quaternions of the rotation.
    ///
    /// `tol` is meant to be much smaller than 1, e.g. `1e-9` for a matrix built with `f64`
    /// arithmetic. A large tolerance accepts matrices far from any rotation:
    /// `diag(2, 2, 0.25)` passes at `tol = 3.0`.
    ///
    /// # Arguments
    ///
    /// * `mat` - Candidate rotation matrix.
    /// * `tol` - Finite, non-negative bound on both `max |RᵀR - I|` and `|det R - 1|`.
    ///
    /// # Returns
    ///
    /// The rotation, with a unit quaternion.
    ///
    /// # Errors
    ///
    /// - [`RotationError::InvalidTolerance`] if `tol` is negative or not finite.
    /// - [`RotationError::NotOrthonormal`] if `max |RᵀR - I| > tol` or `mat` is not finite.
    /// - [`RotationError::NotProper`] if `det R` is non-finite, `det R <= 0` (at any `tol`, e.g.
    ///   a reflection or singular matrix), or `|det R - 1| > tol`.
    /// - [`RotationError::ProjectionFailed`] if `max |RᵀR - I| > 1e-12` and
    ///   [`Mat3F64::nearest_rotation`] does not converge.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::{Mat3F64, RotationError, SO3F64, Vec3F64};
    ///
    /// let r = SO3F64::try_from_matrix(&Mat3F64::IDENTITY, 1e-12)?;
    /// assert_eq!(r, SO3F64::IDENTITY);
    /// let reflection = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
    /// assert!(matches!(
    ///     SO3F64::try_from_matrix(&reflection, 1e-9),
    ///     Err(RotationError::NotProper { .. })
    /// ));
    /// # Ok::<(), RotationError>(())
    /// ```
    pub fn try_from_matrix(mat: &Mat3F64, tol: f64) -> Result<Self, RotationError> {
        let max_error = mat.validate_rotation(tol)?;
        let rot = if max_error > TRY_FROM_MATRIX_PROJECT_THRESHOLD {
            mat.nearest_rotation()
                .ok_or(RotationError::ProjectionFailed)?
        } else {
            *mat
        };
        Ok(Self {
            q: QuatF64::from_mat3(&rot).normalize(),
        })
    }

    /// Create from the rotation nearest to `mat` ([`Mat3F64::nearest_rotation`]).
    ///
    /// # Arguments
    ///
    /// * `mat` - Any 3x3 matrix, e.g. a noisy rotation.
    ///
    /// # Returns
    ///
    /// The rotation, or `None` if `mat` is not finite or its SVD does not converge.
    ///
    /// # Errors
    ///
    /// This function is infallible; the cases without a result return `None` (see `# Returns`).
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::{Mat3F64, SO3F64};
    ///
    /// // The identity with a little noise on one entry.
    /// let noisy = Mat3F64::from_cols_array(&[1.0, 0.0, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0, 1.0]);
    /// let r = SO3F64::from_matrix_nearest(&noisy).ok_or("no rotation")?;
    /// assert!((r.matrix().determinant() - 1.0).abs() < 1e-12);
    /// # Ok::<(), &str>(())
    /// ```
    pub fn from_matrix_nearest(mat: &Mat3F64) -> Option<Self> {
        mat.nearest_rotation().map(|r| Self::from_matrix(&r))
    }

    /// Create from the rotation block of a 4x4 homogeneous matrix.
    pub fn from_matrix4(mat: &Mat4F64) -> Self {
        Self {
            q: QuatF64::from_mat4(mat),
        }
    }

    /// Uniformly-random rotation (Shoemake's method).
    #[cfg(feature = "rand")]
    pub fn from_random() -> Self {
        let mut rng = rand::rng();

        let r1: f64 = rng.random();
        let r2: f64 = rng.random();
        let r3: f64 = rng.random();

        // Correct uniform random quaternion generation (Shoemake method)
        let one_minus_r1_sqrt = (1.0 - r1).sqrt();
        let r1_sqrt = r1.sqrt();

        let w = one_minus_r1_sqrt * (2.0 * core::f64::consts::PI * r2).cos();
        let x = one_minus_r1_sqrt * (2.0 * core::f64::consts::PI * r2).sin();
        let y = r1_sqrt * (2.0 * core::f64::consts::PI * r3).cos();
        let z = r1_sqrt * (2.0 * core::f64::consts::PI * r3).sin();

        Self {
            q: QuatF64::from_xyzw(x, y, z, w).normalize(),
        }
    }

    /// Right-plus retraction: `self ∘ exp(tau)`.
    #[inline]
    pub fn rplus(&self, tau: Vec3F64) -> Self {
        *self * SO3F64::exp(tau)
    }

    /// Right-minus: `log(self⁻¹ ∘ other)`.
    #[inline]
    pub fn rminus(&self, other: &Self) -> Vec3F64 {
        (self.inverse() * *other).log()
    }

    /// Geodesic interpolation `self ∘ exp(t · log(self⁻¹ ∘ other))` (slerp)
    /// along the shortest arc; at exactly π the direction is arbitrary.
    /// `t = 0` gives `self`, `t = 1` gives `other` up to round-off, other
    /// values of `t` extrapolate at the same rate (Solà et al. 2018, "A micro
    /// Lie theory").
    #[inline]
    pub fn interpolate(&self, other: &Self, t: f64) -> Self {
        self.rplus(self.rminus(other) * t)
    }

    /// Left-plus retraction: `exp(tau) ∘ x`.
    #[inline]
    pub fn lplus(tau: Vec3F64, x: &Self) -> Self {
        SO3F64::exp(tau) * *x
    }

    /// Left-minus: `log(y ∘ x⁻¹)`.
    #[inline]
    pub fn lminus(y: &Self, x: &Self) -> Vec3F64 {
        (*y * x.inverse()).log()
    }

    /// The 3x3 rotation matrix.
    pub fn matrix(&self) -> Mat3F64 {
        Mat3F64::from_quat(self.q)
    }

    /// Adjoint representation (equal to the rotation matrix for SO(3)).
    pub fn adjoint(&self) -> Mat3F64 {
        self.matrix()
    }

    /// Group inverse (quaternion conjugate of a unit quaternion).
    pub fn inverse(&self) -> Self {
        Self {
            q: self.q.inverse(),
        }
    }

    /// Return the rotation angle in radians.
    ///
    /// Computes the shortest rotation angle corresponding to this rotation element.
    /// The returned angle is in radians and belongs to `[0, π]` for finite, non-zero quaternions.
    /// Zero or non-finite quaternions return `NaN`.
    ///
    /// For any finite, non-zero quaternion, the calculated angle is invariant under common non-zero
    /// rescaling, provided the scaled quaternion remains finite and non-zero. Components are
    /// scaled by their maximum magnitude to guard against intermediate overflow, and the vector
    /// norm is computed via `hypot` to avoid underflow caused by squaring small vector components.
    ///
    /// Uses the numerically stable quaternion-based formula:
    /// `2.0 * atan2(|v|, |w|)`, where `v` is the quaternion's vector part and `w` is its scalar part.
    /// This formulation naturally accounts for quaternion double-cover (`q` and `-q`).
    /// When comparing against the identity rotation, this directly matches the geodesic
    /// distance formula implemented in Eigen's [`QuaternionBase::angularDistance()`](https://gitlab.com/libeigen/eigen/-/blob/master/Eigen/src/Geometry/Quaternion.h)
    /// (`2 * atan2(d.vec().norm(), abs(d.w()))`).
    ///
    /// # Arguments
    ///
    /// * `self` - The rotation represented by a finite, non-zero quaternion.
    ///
    /// # Returns
    ///
    /// The shortest rotation angle in radians, in the range `[0, π]`, or `NaN` if the quaternion is zero or non-finite.
    ///
    /// # Errors
    ///
    /// This method does not return an error.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_algebra::{SO3F64, Vec3F64};
    ///
    /// let rot = SO3F64::IDENTITY;
    /// assert_eq!(rot.angle(), 0.0);
    ///
    /// let rot_90 = SO3F64::exp(Vec3F64::new(core::f64::consts::FRAC_PI_2, 0.0, 0.0));
    /// assert!((rot_90.angle() - core::f64::consts::FRAC_PI_2).abs() < 1e-12);
    /// ```
    #[inline]
    pub fn angle(&self) -> f64 {
        if !self.q.is_finite() {
            return f64::NAN;
        }

        let ax = self.q.x.abs();
        let ay = self.q.y.abs();
        let az = self.q.z.abs();
        let aw = self.q.w.abs();
        let m = ax.max(ay).max(az).max(aw);

        if m == 0.0 {
            return f64::NAN;
        }

        let xs = self.q.x / m;
        let ys = self.q.y / m;
        let zs = self.q.z / m;
        let ws = self.q.w / m;

        let v_norm = xs.hypot(ys).hypot(zs);
        2.0 * v_norm.atan2(ws.abs())
    }

    /// Exponential map so(3) → SO(3): axis-angle vector → rotation.
    pub fn exp(v: Vec3F64) -> Self {
        let theta_sq = v.dot(v);
        let theta = theta_sq.sqrt();
        let theta_half: f64 = 0.5 * theta;

        let (w, b) = if theta < SMALL_ANGLE_EPSILON_F64 {
            // using the taylor series expansion of cos(x/2) and sin(x/2)/x around 0
            (1.0 - theta_sq / 8.0, 0.5 - theta_sq / 48.0)
        } else {
            (theta_half.cos(), theta_half.sin() / theta)
        };

        let xyz = b * v;

        Self {
            q: QuatF64::from_xyzw(xyz.x, xyz.y, xyz.z, w),
        }
    }

    /// Logarithmic map SO(3) → so(3): rotation → axis-angle vector.
    pub fn log(&self) -> Vec3F64 {
        let mut w = self.q.w;
        let mut vec = Vec3F64::new(self.q.x, self.q.y, self.q.z);

        if w < 0.0 {
            w = -w;
            vec = -vec;
        }

        let theta_sq = vec.dot(vec);
        let theta = theta_sq.sqrt();

        if theta > SMALL_ANGLE_EPSILON_F64 {
            // `vec = sin(θ/2)·axis` and `w = cos(θ/2)`, so the half-angle is
            // `atan2(|vec|, w)`. We use atan2 rather than `acos(w)`: near the
            // identity `w` rounds to 1.0 and `acos(1.0) = 0` collapses the
            // result, whereas atan2 stays accurate for small `|vec|`.
            let half_theta = theta.atan2(w);
            let scale = 2.0 * half_theta / theta;
            vec * scale
        } else {
            // Small-angle approximation (Taylor series)
            let scale = 2.0 / w;
            vec * scale
        }
    }

    /// Hat operator R³ → so(3): vector → skew-symmetric matrix.
    pub fn hat(v: Vec3F64) -> Mat3F64 {
        let (a, b, c) = (v.x, v.y, v.z);
        Mat3F64::from_cols_array(&[0.0, c, -b, -c, 0.0, a, b, -a, 0.0])
    }

    /// Vee operator so(3) → R³: skew-symmetric matrix → vector (inverse of [`hat`](Self::hat)).
    pub fn vee(omega: Mat3F64) -> Vec3F64 {
        let a = omega.y_axis().z;
        let b = omega.z_axis().x;
        let c = omega.x_axis().y;
        Vec3F64::new(a, b, c)
    }

    /// Vee operator reading the rotation block of a 4x4 matrix.
    pub fn vee4(omega: Mat4F64) -> Vec3F64 {
        let a = omega.y_axis().z;
        let b = omega.z_axis().x;
        let c = omega.x_axis().y;
        Vec3F64::new(a, b, c)
    }

    /// Left Jacobian of SO(3) at `v`.
    pub fn left_jacobian(v: Vec3F64) -> Mat3F64 {
        let skew = Self::hat(v);
        let (a, b) = jacobian_coefficients_f64(v.dot(v));
        Mat3F64::IDENTITY + a * skew + b * (skew * skew)
    }

    /// Right Jacobian of SO(3) at `v`.
    pub fn right_jacobian(v: Vec3F64) -> Mat3F64 {
        let skew = Self::hat(v);
        let (a, b) = jacobian_coefficients_f64(v.dot(v));
        Mat3F64::IDENTITY - a * skew + b * (skew * skew)
    }
}

/// `(1 − cos θ)/θ²` and `(θ − sin θ)/θ³`, the coefficients of the SO(3)
/// Jacobians. Below 0.01 rad `1 − cos θ` cancels (an absolute error of about
/// `1e-16/θ` in the Jacobian), so their Taylor series is used there.
fn jacobian_coefficients_f64(theta2: f64) -> (f64, f64) {
    if theta2 < 1.0e-4 {
        let theta4 = theta2 * theta2;
        (
            0.5 - theta2 / 24.0 + theta4 / 720.0,
            1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0,
        )
    } else {
        let theta = theta2.sqrt();
        (
            (1.0 - theta.cos()) / theta2,
            (theta - theta.sin()) / (theta2 * theta),
        )
    }
}

impl core::ops::Mul<SO3F64> for SO3F64 {
    type Output = SO3F64;

    /// Quaternion product with Sophus's renormalization `q · 2 / (1 + |q|²)`,
    /// so composition chains stay on the group. Inputs are assumed unit: this
    /// corrects round-off drift, it does not project far-off quaternions.
    fn mul(self, rhs: Self) -> Self::Output {
        let q = self.q * rhs.q;
        let n2 = q.length_squared();
        // Fast path only (Sophus parity): `s` would be exactly 1.
        if n2 == 1.0 {
            return Self { q };
        }
        Self {
            q: QuatF64(q.0 * (2.0 / (1.0 + n2))),
        }
    }
}

impl core::ops::MulAssign<SO3F64> for SO3F64 {
    #[inline]
    fn mul_assign(&mut self, rhs: SO3F64) {
        *self = *self * rhs;
    }
}

impl core::ops::Mul<Vec3F64> for SO3F64 {
    type Output = Vec3F64;

    fn mul(self, rhs: Vec3F64) -> Self::Output {
        let result = self.q.mul_vec3([rhs.x, rhs.y, rhs.z]);
        Vec3F64::new(result[0], result[1], result[2])
    }
}

#[cfg(feature = "approx")]
impl approx::AbsDiffEq for SO3F64 {
    type Epsilon = <QuatF64 as approx::AbsDiffEq>::Epsilon;

    #[inline]
    fn default_epsilon() -> Self::Epsilon {
        <QuatF64 as approx::AbsDiffEq>::default_epsilon()
    }

    #[inline]
    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        self.q.abs_diff_eq(&other.q, epsilon)
    }
}

#[cfg(feature = "approx")]
impl approx::RelativeEq for SO3F64 {
    #[inline]
    fn default_max_relative() -> Self::Epsilon {
        <QuatF64 as approx::RelativeEq>::default_max_relative()
    }

    #[inline]
    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        self.q.relative_eq(&other.q, epsilon, max_relative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// f32 twin of `tests_f64::long_composition_chain_stays_unit`.
    #[test]
    fn long_composition_chain_stays_unit_f32() {
        let step = SO3F32::exp(Vec3AF32::new(0.013, -0.021, 0.034));
        let (mut prev, mut cur) = (SO3F32::IDENTITY, step);
        for _ in 0..5000 {
            let delta = prev.inverse() * cur;
            prev = cur;
            cur = cur * delta * step * step.inverse();
        }
        assert!((cur.q.length_squared() - 1.0).abs() < 1e-5);
    }

    const EPSILON: f32 = 1e-6;
    // Roundtrip tests (rplus/rminus, lplus/lminus) compose exp + log on random inputs, which
    // accumulates ~1 ULP per cos/sin/atan2 call and can land right at EPSILON under --release
    // FMA fusion. Use a slightly looser tolerance for those to avoid intermittent f32 boundary flakes.
    #[cfg(feature = "rand")]
    const ROUNDTRIP_EPSILON: f32 = 5e-6;

    #[test]
    fn test_identity() {
        let s = SO3F32::IDENTITY;
        let q_expected = QuatF32::from_xyzw(0.0, 0.0, 0.0, 1.0);
        assert_relative_eq!(s.q.x, q_expected.x, epsilon = EPSILON);
        assert_relative_eq!(s.q.y, q_expected.y, epsilon = EPSILON);
        assert_relative_eq!(s.q.z, q_expected.z, epsilon = EPSILON);
        assert_relative_eq!(s.q.w, q_expected.w, epsilon = EPSILON);
    }

    #[test]
    fn test_from_quaternion() {
        let q = QuatF32::from_xyzw(4.0, -2.0, 1.0, 3.5).normalize();
        let s = SO3F32::from_quaternion(q);
        assert_relative_eq!(s.q.x, q.x, epsilon = EPSILON);
        assert_relative_eq!(s.q.y, q.y, epsilon = EPSILON);
        assert_relative_eq!(s.q.z, q.z, epsilon = EPSILON);
        assert_relative_eq!(s.q.w, q.w, epsilon = EPSILON);
    }

    #[test]
    fn test_from_matrix() {
        let mat = Mat3AF32::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, -0.8, 0.6]);
        let s = SO3F32::from_matrix(&mat);

        let q_expected = QuatF32::from_xyzw(0.5, 0.0, 0.0, 1.0).normalize();
        assert_relative_eq!(s.q.x, q_expected.x, epsilon = EPSILON);
        assert_relative_eq!(s.q.y, q_expected.y, epsilon = EPSILON);
        assert_relative_eq!(s.q.z, q_expected.z, epsilon = EPSILON);
        assert_relative_eq!(s.q.w, q_expected.w, epsilon = EPSILON);
    }

    #[test]
    fn test_unit_norm() {
        // Test that quaternions maintain unit norm
        let q1 = QuatF32::from_xyzw(1.0, 2.0, 3.0, 4.0).normalize();
        let q2 = QuatF32::from_xyzw(-1.0, 0.5, -2.0, 1.5).normalize();
        let s1 = SO3F32::from_quaternion(q1);
        let s2 = SO3F32::from_quaternion(q2);
        let s3 = s1 * s2;
        let s4 = s1.inverse();
        let s5 = s2.inverse();
        let s6 = s3.inverse();

        assert_relative_eq!(s1.q.length(), 1.0, epsilon = EPSILON);
        assert_relative_eq!(s2.q.length(), 1.0, epsilon = EPSILON);
        assert_relative_eq!(s3.q.length(), 1.0, epsilon = EPSILON);
        assert_relative_eq!(s4.q.length(), 1.0, epsilon = EPSILON);
        assert_relative_eq!(s5.q.length(), 1.0, epsilon = EPSILON);
        assert_relative_eq!(s6.q.length(), 1.0, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_so3_rplus_rminus_roundtrip() {
        let x = SO3F32::from_random();
        let tau = Vec3AF32::new(0.4, -0.2, 0.7);
        let y = x.rplus(tau); // X ⊕ τ → Y
        let diff = x.rminus(&y); // Y ⊖ X → τ
        assert_relative_eq!(diff.x, tau.x, epsilon = ROUNDTRIP_EPSILON);
        assert_relative_eq!(diff.y, tau.y, epsilon = ROUNDTRIP_EPSILON);
        assert_relative_eq!(diff.z, tau.z, epsilon = ROUNDTRIP_EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_so3_lplus_lminus_consistency() {
        let x = SO3F32::from_random();
        let tau = Vec3AF32::new(-0.3, 1.1, 0.2);
        let y = SO3F32::lplus(tau, &x); // τ ⊕ X → Y
        let diff = SO3F32::lminus(&y, &x); // Y ⊖ X → τ
        assert_relative_eq!(diff.x, tau.x, epsilon = ROUNDTRIP_EPSILON);
        assert_relative_eq!(diff.y, tau.y, epsilon = ROUNDTRIP_EPSILON);
        assert_relative_eq!(diff.z, tau.z, epsilon = ROUNDTRIP_EPSILON);
    }

    #[test]
    fn test_exp() {
        // Test exp of zero vector is identity
        let v = Vec3AF32::from_array([0.0, 0.0, 0.0]);
        let s = SO3F32::exp(v);

        let q_expected = QuatF32::from_xyzw(0.0, 0.0, 0.0, 1.0);
        assert_relative_eq!(s.q.x, q_expected.x, epsilon = EPSILON);
        assert_relative_eq!(s.q.y, q_expected.y, epsilon = EPSILON);
        assert_relative_eq!(s.q.z, q_expected.z, epsilon = EPSILON);
        assert_relative_eq!(s.q.w, q_expected.w, epsilon = EPSILON);
    }

    #[test]
    fn test_log() {
        // Test 1: log of identity quaternion should be zero vector
        {
            let so3 = SO3F32::IDENTITY;
            let log = so3.log();

            let log_expected = Vec3AF32::new(0.0, 0.0, 0.0);
            assert_relative_eq!(log.x, log_expected.x, epsilon = EPSILON);
            assert_relative_eq!(log.y, log_expected.y, epsilon = EPSILON);
            assert_relative_eq!(log.z, log_expected.z, epsilon = EPSILON);
        }

        // Test 2: exp-log consistency
        {
            let so3 = SO3F32::exp(Vec3AF32::new(1.0, 0.0, 0.0));
            let log = so3.log();

            let log_expected = Vec3AF32::new(1.0, 0.0, 0.0);
            assert_relative_eq!(log.x, log_expected.x, epsilon = EPSILON);
            assert_relative_eq!(log.y, log_expected.y, epsilon = EPSILON);
            assert_relative_eq!(log.z, log_expected.z, epsilon = EPSILON);
        }
    }

    #[test]
    fn test_exp_log() {
        // Test exp-log consistency for various vectors
        let test_vectors = [
            Vec3AF32::new(0.1, 0.2, 0.3),
            Vec3AF32::new(1.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 1.0, 0.0),
            Vec3AF32::new(0.0, 0.0, 1.0),
            Vec3AF32::new(-0.5, 0.3, -0.2),
        ];

        for v in test_vectors.iter() {
            let s = SO3F32::exp(*v);
            let log_result = s.log();
            assert_relative_eq!(log_result.x, v.x, epsilon = 1e-5);
            assert_relative_eq!(log_result.y, v.y, epsilon = 1e-5);
            assert_relative_eq!(log_result.z, v.z, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_hat() {
        let v = Vec3AF32::new(1.0, 2.0, 3.0);
        let hat_v = SO3F32::hat(v);

        // Check skew-symmetric matrix structure
        assert_relative_eq!(hat_v.x_axis.x, 0.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.x_axis.y, 3.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.x_axis.z, -2.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.y_axis.x, -3.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.y_axis.y, 0.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.y_axis.z, 1.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.z_axis.x, 2.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.z_axis.y, -1.0, epsilon = EPSILON);
        assert_relative_eq!(hat_v.z_axis.z, 0.0, epsilon = EPSILON);
    }

    #[test]
    fn test_vee() {
        // Test vee operation
        let omega = SO3F32::hat(Vec3AF32::new(1.0, 2.0, 3.0));
        let v = SO3F32::vee(omega);

        let v_expected = Vec3AF32::new(1.0, 2.0, 3.0);
        assert_relative_eq!(v.x, v_expected.x, epsilon = EPSILON);
        assert_relative_eq!(v.y, v_expected.y, epsilon = EPSILON);
        assert_relative_eq!(v.z, v_expected.z, epsilon = EPSILON);
    }

    #[test]
    fn test_hat_vee() {
        // Test hat-vee consistency
        let test_vectors = [
            Vec3AF32::new(1.0, 2.0, 3.0),
            Vec3AF32::new(-0.5, 0.0, 1.5),
            Vec3AF32::new(0.1, -0.2, 0.3),
        ];

        for v in test_vectors.iter() {
            let omega = SO3F32::hat(*v);
            let v_recovered = SO3F32::vee(omega);
            assert_relative_eq!(v_recovered.x, v.x, epsilon = EPSILON);
            assert_relative_eq!(v_recovered.y, v.y, epsilon = EPSILON);
            assert_relative_eq!(v_recovered.z, v.z, epsilon = EPSILON);
        }
    }

    #[test]
    fn test_matrix() {
        // Test rotation matrix properties
        let q = QuatF32::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
        let so3 = SO3F32::from_quaternion(q);
        let r = so3.matrix();

        // Test that it's orthogonal (R^T * R = I)
        let identity = r.transpose() * r;
        let identity_expected = Mat3AF32::IDENTITY;

        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(
                    identity.col(i)[j],
                    identity_expected.col(i)[j],
                    epsilon = 1e-5
                );
            }
        }

        // Test determinant is 1
        let det = r.determinant();
        assert_relative_eq!(det, 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_mul() {
        // Test multiplication with identity
        let q1 = QuatF32::IDENTITY;
        let q2 = QuatF32::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
        let s1 = SO3F32::from_quaternion(q1);
        let s2 = SO3F32::from_quaternion(q2);

        let result = s1 * s2;
        assert_relative_eq!(result.q.x, s2.q.x, epsilon = EPSILON);
        assert_relative_eq!(result.q.y, s2.q.y, epsilon = EPSILON);
        assert_relative_eq!(result.q.z, s2.q.z, epsilon = EPSILON);
        assert_relative_eq!(result.q.w, s2.q.w, epsilon = EPSILON);

        // Test inverse property: s * s^-1 = identity
        let s_inv = s2.inverse();
        let identity_result = s2 * s_inv;
        assert_relative_eq!(identity_result.q.x, s1.q.x, epsilon = 1e-5);
        assert_relative_eq!(identity_result.q.y, s1.q.y, epsilon = 1e-5);
        assert_relative_eq!(identity_result.q.z, s1.q.z, epsilon = 1e-5);
        assert_relative_eq!(identity_result.q.w.abs(), s1.q.w.abs(), epsilon = 1e-5);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_mul_assign() {
        let mut s = SO3F32::IDENTITY;
        let s2 = SO3F32::from_random();
        s *= s2;
        assert_relative_eq!(s.q.x, s2.q.x, epsilon = EPSILON);
        assert_relative_eq!(s.q.y, s2.q.y, epsilon = EPSILON);
        assert_relative_eq!(s.q.z, s2.q.z, epsilon = EPSILON);
        assert_relative_eq!(s.q.w, s2.q.w, epsilon = EPSILON);

        let mut s3 = SO3F32::from_random();
        let original_s3 = s3;
        let s4 = SO3F32::from_random();
        s3 *= s4;
        let expected = original_s3 * s4;
        assert_relative_eq!(s3.q.x, expected.q.x, epsilon = EPSILON);
        assert_relative_eq!(s3.q.y, expected.q.y, epsilon = EPSILON);
        assert_relative_eq!(s3.q.z, expected.q.z, epsilon = EPSILON);
        assert_relative_eq!(s3.q.w, expected.q.w, epsilon = EPSILON);
    }

    #[test]
    fn test_mul_vec() {
        // Test rotation of vectors
        let s1 = SO3F32::IDENTITY;
        let t = Vec3AF32::new(1.0, 2.0, 3.0);

        // Identity rotation should not change the vector
        let result = s1 * t;
        assert_relative_eq!(result.x, t.x, epsilon = EPSILON);
        assert_relative_eq!(result.y, t.y, epsilon = EPSILON);
        assert_relative_eq!(result.z, t.z, epsilon = EPSILON);

        // Test that rotation preserves vector length
        let q = QuatF32::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
        let s2 = SO3F32::from_quaternion(q);
        let rotated = s2 * t;
        assert_relative_eq!(rotated.length(), t.length(), epsilon = 1e-5);
    }

    #[test]
    fn test_inverse() {
        // Test inverse properties
        let q = QuatF32::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
        let so3 = SO3F32::from_quaternion(q);

        // Test double inverse
        let double_inv = so3.inverse().inverse();
        assert_relative_eq!(double_inv.q.x, so3.q.x, epsilon = 1e-5);
        assert_relative_eq!(double_inv.q.y, so3.q.y, epsilon = 1e-5);
        assert_relative_eq!(double_inv.q.z, so3.q.z, epsilon = 1e-5);
        assert_relative_eq!(double_inv.q.w.abs(), so3.q.w.abs(), epsilon = 1e-5);

        // Test matrix inverse
        let matrix_inv = so3.inverse().matrix();
        let matrix_expected = so3.matrix().transpose();

        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(
                    matrix_inv.col(i)[j],
                    matrix_expected.col(i)[j],
                    epsilon = 1e-5
                );
            }
        }
    }

    #[test]
    fn test_adjoint() {
        // Test adjoint properties
        let q1 = QuatF32::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
        let q2 = QuatF32::from_xyzw(-0.2, 0.1, 0.4, 0.8).normalize();
        let x = SO3F32::from_quaternion(q1);
        let y = SO3F32::from_quaternion(q2);

        // Test: x^-1.adjoint() = x.adjoint()^-1
        let left = x.inverse().adjoint();
        let right = x.adjoint().inverse();

        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(left.col(i)[j], right.col(i)[j], epsilon = 1e-5);
            }
        }

        // Test: (x * y).adjoint() = x.adjoint() * y.adjoint()
        let left_mult = (x * y).adjoint();
        let right_mult = x.adjoint() * y.adjoint();

        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(left_mult.col(i)[j], right_mult.col(i)[j], epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_left_jacobian() {
        let test_vectors = [
            Vec3AF32::new(0.1, 0.2, 0.3),
            Vec3AF32::new(0.01, 0.02, 0.03), // Small angles
            Vec3AF32::new(1.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 1.0, 0.0),
            Vec3AF32::new(0.0, 0.0, 1.0),
        ];

        for v in test_vectors.iter() {
            let jl = SO3F32::left_jacobian(*v);

            // Test that Jacobian is finite
            assert!(jl.is_finite());

            // Test basic property: Jl * v = v (approximately)
            let result = jl * *v;
            assert_relative_eq!(result.x, v.x, epsilon = 1e-4);
            assert_relative_eq!(result.y, v.y, epsilon = 1e-4);
            assert_relative_eq!(result.z, v.z, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_right_jacobian() {
        let test_vectors = [
            Vec3AF32::new(0.1, 0.2, 0.3),
            Vec3AF32::new(0.01, 0.02, 0.03), // Small angles
            Vec3AF32::new(-0.1, 0.3, 0.2),
        ];

        for v in test_vectors.iter() {
            let jr = SO3F32::right_jacobian(*v);

            // Test that Jacobian is finite
            assert!(jr.is_finite());

            // Test basic property: Jr * v = v (approximately)
            let result = jr * *v;
            assert_relative_eq!(result.x, v.x, epsilon = 1e-4);
            assert_relative_eq!(result.y, v.y, epsilon = 1e-4);
            assert_relative_eq!(result.z, v.z, epsilon = 1e-4);
        }
    }

    #[test]
    fn test_right_left_jacobian() {
        // Test relationship between left and right Jacobians
        let test_vectors = [
            Vec3AF32::new(0.1, 0.2, 0.3),
            Vec3AF32::new(-0.05, 0.15, -0.1),
        ];

        for v in test_vectors.iter() {
            let jr = SO3F32::right_jacobian(*v);
            let jl = SO3F32::left_jacobian(*v);

            // Jl = Jrᵀ holds exactly, at every angle.
            let jr_transpose = jr.transpose();

            for i in 0..3 {
                for j in 0..3 {
                    assert_relative_eq!(jl.col(i)[j], jr_transpose.col(i)[j], epsilon = 1e-6);
                }
            }
        }
    }

    /// Central differences of `exp`: `log(exp(ω)⁻¹ · exp(ω + h·eᵢ))` is
    /// `Jr(ω)·h·eᵢ` and `log(exp(ω + h·eᵢ) · exp(ω)⁻¹)` is `Jl(ω)·h·eᵢ`, up to
    /// O(h³). `J·ω = ω` holds whatever the coefficient of the `ω×²` term, so
    /// only a test like this one sees that term's sign.
    #[test]
    fn jacobians_match_central_differences() {
        const H: f32 = 1e-2;
        // Truncation (~h²/6 · |ω|) plus f32 rounding of `log` (~1e-7 / h);
        // flipping the sign of the `ω×²` term moves entries by up to 0.12.
        const TOL: f32 = 2e-4;
        let v = Vec3AF32::new(0.3, -0.2, 0.5);
        let r = SO3F32::exp(v);
        let jr = SO3F32::right_jacobian(v);
        let jl = SO3F32::left_jacobian(v);
        for i in 0..3 {
            let mut d = [0.0; 3];
            d[i] = H;
            let e = Vec3AF32::from_array(d);
            let (plus, minus) = (SO3F32::exp(v + e), SO3F32::exp(v - e));
            let right = ((r.inverse() * plus).log() - (r.inverse() * minus).log()) / (2.0 * H);
            let left = ((plus * r.inverse()).log() - (minus * r.inverse()).log()) / (2.0 * H);
            let (right, left) = (right.to_array(), left.to_array());
            for j in 0..3 {
                assert!(
                    (jr.col(i)[j] - right[j]).abs() < TOL,
                    "Jr col {i} row {j}: {} vs {}",
                    jr.col(i)[j],
                    right[j]
                );
                assert!(
                    (jl.col(i)[j] - left[j]).abs() < TOL,
                    "Jl col {i} row {j}: {} vs {}",
                    jl.col(i)[j],
                    left[j]
                );
            }
        }
    }

    /// The f32 Jacobians equal the f64 ones (which `tests_f64` checks by finite
    /// differences) to single precision, on both sides of the 0.1 rad switch
    /// to the Taylor series.
    #[test]
    fn jacobians_match_f64() {
        for v in [
            Vec3AF32::new(0.3, -0.2, 0.5),
            Vec3AF32::new(-1.2, 0.4, 0.9),
            Vec3AF32::new(0.03, -0.02, 0.05),
            Vec3AF32::new(0.06, 0.07, -0.02),
        ] {
            let v64 = Vec3F64::from(v);
            let pairs = [
                (SO3F32::right_jacobian(v), SO3F64::right_jacobian(v64)),
                (SO3F32::left_jacobian(v), SO3F64::left_jacobian(v64)),
            ];
            for (j32, j64) in pairs {
                for i in 0..3 {
                    for j in 0..3 {
                        assert_relative_eq!(j32.col(i)[j] as f64, j64.col(i)[j], epsilon = 1e-6);
                    }
                }
            }
        }
    }

    /// At small angles both Jacobians equal their series `I ± ½ω× + ⅙ω×²` to
    /// single precision; without the Taylor series, `(1 − cos θ)/θ²` cancelled
    /// completely to 0.0 in f32 between 1e-8 and 1e-4 rad.
    #[test]
    fn small_angle_jacobians_match_series() {
        for scale in [1e-7f32, 1e-5, 1e-4, 1e-3] {
            let v = Vec3AF32::new(0.6, -0.8, 0.3) * scale;
            let skew = SO3F32::hat(v);
            let quadratic = (1.0 / 6.0) * (skew * skew);
            let left_expected = Mat3AF32::IDENTITY + 0.5 * skew + quadratic;
            let right_expected = Mat3AF32::IDENTITY - 0.5 * skew + quadratic;
            let left_actual = SO3F32::left_jacobian(v);
            let right_actual = SO3F32::right_jacobian(v);

            for i in 0..3 {
                for j in 0..3 {
                    assert_relative_eq!(
                        left_actual.col(i)[j],
                        left_expected.col(i)[j],
                        epsilon = 1e-6
                    );
                    assert_relative_eq!(
                        right_actual.col(i)[j],
                        right_expected.col(i)[j],
                        epsilon = 1e-6
                    );
                }
            }
        }
    }

    /// Tests smooth continuity and branch selection of `jacobian_coefficients_f32`
    /// across the series threshold (theta² = 1e-2, theta ≈ 0.1 rad).
    #[test]
    fn jacobian_coefficients_continuity() {
        let theta2_below = JACOBIAN_TAYLOR_THRESHOLD_F32 * 0.99;
        let theta2_above = JACOBIAN_TAYLOR_THRESHOLD_F32 * 1.01;

        let (a_below, b_below) = jacobian_coefficients_f32(theta2_below);
        let (a_above, b_above) = jacobian_coefficients_f32(theta2_above);

        // Independent double-precision reference
        let ref_coef = |t2: f32| -> (f32, f32) {
            let t2_f64 = t2 as f64;
            let t_f64 = t2_f64.sqrt();
            (
                ((1.0 - t_f64.cos()) / t2_f64) as f32,
                ((t_f64 - t_f64.sin()) / (t2_f64 * t_f64)) as f32,
            )
        };

        let (a_ref_below, b_ref_below) = ref_coef(theta2_below);
        let (a_ref_above, b_ref_above) = ref_coef(theta2_above);

        // Verify series branch below threshold matches reference
        assert_relative_eq!(a_below, a_ref_below, epsilon = 1e-6);
        assert_relative_eq!(b_below, b_ref_below, epsilon = 1e-6);

        // Verify closed-form branch above threshold matches reference
        assert_relative_eq!(a_above, a_ref_above, epsilon = 5e-6);
        assert_relative_eq!(b_above, b_ref_above, epsilon = 5e-6);

        // Verify continuity across the threshold matches the reference step
        assert_relative_eq!(a_below - a_above, a_ref_below - a_ref_above, epsilon = 6e-6);
        assert_relative_eq!(b_below - b_above, b_ref_below - b_ref_above, epsilon = 6e-6);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_random() {
        // Test that random rotations are valid
        for _ in 0..10 {
            let so3 = SO3F32::from_random();

            // Test unit quaternion
            assert_relative_eq!(so3.q.length(), 1.0, epsilon = 1e-5);

            // Test that inverse works
            let identity = so3.inverse() * so3;
            assert_relative_eq!(identity.q.x, 0.0, epsilon = 1e-5);
            assert_relative_eq!(identity.q.y, 0.0, epsilon = 1e-5);
            assert_relative_eq!(identity.q.z, 0.0, epsilon = 1e-5);
            assert_relative_eq!(identity.q.w.abs(), 1.0, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_orthogonal_matrix() {
        // Test that rotation matrices are orthogonal
        let test_quaternions = [
            QuatF32::IDENTITY,
            QuatF32::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize(),
            QuatF32::from_xyzw(-0.5, 0.3, -0.2, 0.7).normalize(),
        ];

        for q in test_quaternions.iter() {
            let so3 = SO3F32::from_quaternion(*q);
            let r = so3.matrix();
            let r_inv = so3.inverse().matrix();

            // Test R * R^T = I
            let identity = r * r.transpose();
            let expected_identity = Mat3AF32::IDENTITY;

            for i in 0..3 {
                for j in 0..3 {
                    assert_relative_eq!(
                        identity.col(i)[j],
                        expected_identity.col(i)[j],
                        epsilon = 1e-5
                    );
                }
            }

            // Test R^-1 = R^T
            let r_transpose = r.transpose();
            for i in 0..3 {
                for j in 0..3 {
                    assert_relative_eq!(r_inv.col(i)[j], r_transpose.col(i)[j], epsilon = 1e-5);
                }
            }
        }
    }

    #[test]
    fn angle_identity_returns_zero() {
        let rot = SO3F32::IDENTITY;
        assert_eq!(rot.angle(), 0.0);
    }

    #[test]
    fn angle_general_rotation() {
        let angle_expected: f32 = 1.2345;
        let axis = Vec3AF32::new(1.0, -2.0, 3.0).normalize();
        let rot = SO3F32::exp(axis * angle_expected);
        assert!((rot.angle() - angle_expected).abs() < 1e-6);
    }

    #[test]
    fn angle_near_zero_rotation() {
        let angle_expected: f32 = 1e-6;
        let axis = Vec3AF32::new(0.0, 1.0, 0.0);
        let rot = SO3F32::exp(axis * angle_expected);
        assert!((rot.angle() - angle_expected).abs() < 1e-7);
    }

    #[test]
    fn angle_near_pi_rotation() {
        let angle_expected: f32 = std::f32::consts::PI - 1e-4;
        let axis = Vec3AF32::new(0.0, 0.0, 1.0);
        let rot = SO3F32::exp(axis * angle_expected);
        assert!((rot.angle() - angle_expected).abs() < 1e-5);
    }

    #[test]
    fn angle_quaternion_sign_invariance() {
        let axis = Vec3AF32::new(1.0, 2.0, -1.0).normalize();
        let rot = SO3F32::exp(axis * 0.75);
        let rot_neg = SO3F32 {
            q: QuatF32::from_xyzw(-rot.q.x, -rot.q.y, -rot.q.z, -rot.q.w),
        };
        assert!((rot.angle() - 0.75).abs() < 1e-6);
        assert_eq!(rot.angle(), rot_neg.angle());
    }

    #[test]
    fn angle_known_quaternion_returns_pi_over_two() {
        let half_sqrt_two = std::f32::consts::FRAC_1_SQRT_2;

        let rot = SO3F32 {
            q: QuatF32::from_xyzw(0.0, 0.0, half_sqrt_two, half_sqrt_two),
        };

        assert!((rot.angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    }

    #[test]
    fn angle_scale_invariance() {
        let axis = Vec3AF32::new(1.0, 2.0, -1.0).normalize();
        let rot_unit = SO3F32::exp(axis * 0.75);
        for scale in [0.1, 3.5, 1e15, 1e-25, -1.0, -2.5, -1e15, -1e-25] {
            let rot_scaled = SO3F32 {
                q: QuatF32::from_xyzw(
                    rot_unit.q.x * scale,
                    rot_unit.q.y * scale,
                    rot_unit.q.z * scale,
                    rot_unit.q.w * scale,
                ),
            };
            assert!(
                (rot_scaled.angle() - rot_unit.angle()).abs() < 1e-6,
                "failed for scale {scale}"
            );
            assert!(
                (rot_scaled.angle() - 0.75).abs() < 1e-6,
                "failed for scale {scale}"
            );
        }
    }

    #[test]
    fn angle_extreme_magnitudes() {
        // Very large quaternion components (would overflow naive norm calculation in f32)
        let rot_large = SO3F32 {
            q: QuatF32::from_xyzw(1e20, 0.0, 0.0, 1e20),
        };
        assert!((rot_large.angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-6);

        // Very small non-zero quaternion components (would underflow naive norm calculation in f32)
        let rot_small = SO3F32 {
            q: QuatF32::from_xyzw(1e-30, 0.0, 0.0, 1e-30),
        };
        assert!((rot_small.angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-6);

        // Subnormal components
        let rot_subnormal = SO3F32 {
            q: QuatF32::from_xyzw(1e-40, 0.0, 0.0, 1e-40),
        };
        assert!((rot_subnormal.angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    }

    #[test]
    fn angle_mixed_magnitudes() {
        // When vector components are tiny compared to the scalar component, squaring them
        // naively in f32 would underflow to zero (< 1e-38). Using hypot preserves the norm.
        let rot_tiny_x = SO3F32 {
            q: QuatF32::from_xyzw(1e-30, 0.0, 0.0, 1.0),
        };
        let expected_tiny_x: f32 = 2e-30;
        assert!(
            ((rot_tiny_x.angle() - expected_tiny_x) / expected_tiny_x).abs() < 1e-6,
            "failed for single tiny component"
        );

        let rot_tiny_xyz = SO3F32 {
            q: QuatF32::from_xyzw(1e-30, 2e-30, -2e-30, 1.0),
        };
        let expected_tiny_xyz: f32 = 6e-30;
        assert!(
            ((rot_tiny_xyz.angle() - expected_tiny_xyz) / expected_tiny_xyz).abs() < 1e-6,
            "failed for multiple tiny components"
        );
    }

    #[test]
    fn angle_non_finite_quaternion_returns_nan() {
        let rot_inf = SO3F32 {
            q: QuatF32::from_xyzw(f32::INFINITY, 0.0, 0.0, 1.0),
        };
        assert!(rot_inf.angle().is_nan());

        let rot_nan = SO3F32 {
            q: QuatF32::from_xyzw(f32::NAN, 0.0, 0.0, 1.0),
        };
        assert!(rot_nan.angle().is_nan());
    }

    #[test]
    fn angle_zero_quaternion_returns_nan() {
        let rot_zero = SO3F32 {
            q: QuatF32::from_xyzw(0.0, 0.0, 0.0, 0.0),
        };
        assert!(rot_zero.angle().is_nan());
    }
}

#[cfg(test)]
mod tests_f64 {
    use super::*;

    const EPS: f64 = 1e-12;

    /// `from_matrix_nearest` is `Mat3F64::nearest_rotation` as an `SO3F64`.
    #[test]
    fn from_matrix_nearest_is_the_nearest_rotation() -> Result<(), &'static str> {
        // `A·diag(3, 2, −1)·B` (A, B rotations) is nearest to the rotation `A·B`.
        let a = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
        let b = SO3F64::exp(Vec3F64::new(-0.6, 0.2, 0.4)).matrix();
        let m = a * Mat3F64::from_diagonal(Vec3F64::new(3.0, 2.0, -1.0)) * b;
        let nearest = SO3F64::from_matrix_nearest(&m).ok_or("no rotation")?;
        assert_mat_eq(&nearest.matrix(), &(a * b), 1e-9);
        let mut not_finite = Mat3F64::IDENTITY;
        not_finite.x_axis.y = f64::NAN;
        assert!(
            SO3F64::from_matrix_nearest(&not_finite).is_none(),
            "a NaN matrix has no nearest rotation"
        );
        Ok(())
    }

    fn assert_mat_eq(a: &Mat3F64, b: &Mat3F64, tol: f64) {
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (a.col(i)[j] - b.col(i)[j]).abs() < tol,
                    "mismatch at col {i} row {j}: {} vs {}",
                    a.col(i)[j],
                    b.col(i)[j]
                );
            }
        }
    }

    #[test]
    fn try_from_matrix_recovers_rotations() -> Result<(), RotationError> {
        assert_eq!(
            SO3F64::try_from_matrix(&Mat3F64::IDENTITY, 0.0)?,
            SO3F64::IDENTITY
        );
        let rot_z90 = Mat3F64::from_rows_array(&[0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let r = SO3F64::try_from_matrix(&rot_z90, 1e-12)?;
        assert_mat_eq(&r.matrix(), &rot_z90, EPS);
        // Generic, tiny and near-pi angles.
        for w in [
            Vec3F64::new(0.4, -0.1, 0.8),
            Vec3F64::new(1e-8, -2e-8, 3e-8),
            Vec3F64::new(0.0, core::f64::consts::PI - 1e-5, 0.0),
        ] {
            let expected = SO3F64::exp(w).matrix();
            let r = SO3F64::try_from_matrix(&expected, 1e-12)?;
            assert_mat_eq(&r.matrix(), &expected, EPS);
            assert!((r.q.length() - 1.0).abs() < 1e-14);
        }
        Ok(())
    }

    #[test]
    fn try_from_matrix_projects_drift_within_tolerance() -> Result<(), RotationError> {
        // Uniform scale: the nearest rotation is the unscaled one.
        let rot = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8)).matrix();
        let r = SO3F64::try_from_matrix(&(rot * 1.0002), 1e-3)?;
        assert_mat_eq(&r.matrix(), &rot, 1e-12);
        assert!((r.q.length() - 1.0).abs() < 1e-14);

        // Shear [[1, s], [0, 1]] in the xy-block: its nearest rotation is about +z by
        // -atan(s / 2) (the polar factor of a 2x2 shear).
        let s = 5e-4;
        let sheared = Mat3F64::from_rows_array(&[1.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let expected = SO3F64::exp(Vec3F64::new(0.0, 0.0, -(s / 2.0).atan())).matrix();
        let r = SO3F64::try_from_matrix(&sheared, 1e-3)?;
        assert_mat_eq(&r.matrix(), &expected, 1e-12);
        assert!((r.q.length() - 1.0).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn try_from_matrix_rejects_invalid_inputs() {
        // Reflections, at a small and at a large tolerance.
        let reflection = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
        for tol in [1e-9, 2.5] {
            assert_eq!(
                SO3F64::try_from_matrix(&reflection, tol),
                Err(RotationError::NotProper { det: -1.0 })
            );
        }
        assert_eq!(
            SO3F64::try_from_matrix(&(Mat3F64::IDENTITY * -1.0), 1e-9),
            Err(RotationError::NotProper { det: -1.0 })
        );
        // Positive |det - 1| > tol, singular det = 0, and det overflow past NotOrthonormal.
        assert!(matches!(
            SO3F64::try_from_matrix(&(Mat3F64::IDENTITY * 1.01), 0.025),
            Err(RotationError::NotProper { det }) if (det - 1.030301).abs() < 1e-12
        ));
        assert_eq!(
            SO3F64::try_from_matrix(&Mat3F64::ZERO, 1.5),
            Err(RotationError::NotProper { det: 0.0 })
        );
        assert_eq!(
            SO3F64::try_from_matrix(&(Mat3F64::IDENTITY * 1e110), 1e250),
            Err(RotationError::NotProper { det: f64::INFINITY })
        );

        // Scale, shear and the zero matrix, with max |RᵀR - I| pinned.
        let cases = [
            (Mat3F64::IDENTITY * 1.05, 0.1025),
            (
                Mat3F64::from_rows_array(&[1.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                0.1,
            ),
            (Mat3F64::ZERO, 1.0),
        ];
        for (m, expected) in cases {
            match SO3F64::try_from_matrix(&m, 1e-3) {
                Err(RotationError::NotOrthonormal { max_error }) => {
                    assert!((max_error - expected).abs() < 1e-12, "{max_error}")
                }
                other => panic!("expected NotOrthonormal, got {other:?}"),
            }
        }

        // Non-finite entries and overflow in RᵀR.
        let mut with_nan = Mat3F64::IDENTITY;
        with_nan.z_axis.x = f64::NAN;
        for m in [with_nan, Mat3F64::IDENTITY * 1e200] {
            assert_eq!(
                SO3F64::try_from_matrix(&m, 1e-3),
                Err(RotationError::NotOrthonormal {
                    max_error: f64::INFINITY
                })
            );
        }

        // Invalid tolerances.
        for tol in [-1e-6, f64::INFINITY] {
            assert_eq!(
                SO3F64::try_from_matrix(&Mat3F64::IDENTITY, tol),
                Err(RotationError::InvalidTolerance { tol })
            );
        }
        assert!(matches!(
            SO3F64::try_from_matrix(&Mat3F64::IDENTITY, f64::NAN),
            Err(RotationError::InvalidTolerance { tol }) if tol.is_nan()
        ));
    }

    #[test]
    fn exp_zero_is_identity() {
        let r = SO3F64::exp(Vec3F64::ZERO).matrix();
        assert_mat_eq(&r, &Mat3F64::IDENTITY, EPS);
    }

    #[test]
    fn exp_pi_around_z() {
        // 180° about z: x -> -x, y -> -y, z -> z.
        let r = SO3F64::exp(Vec3F64::new(0.0, 0.0, std::f64::consts::PI)).matrix();
        let expected = Mat3F64::from_cols_array(&[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_mat_eq(&r, &expected, 1e-12);
    }

    #[test]
    fn exp_log_roundtrip() {
        let test_vectors = [
            Vec3F64::new(0.1, 0.2, 0.3),
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
            Vec3F64::new(-0.5, 0.3, -0.2),
            Vec3F64::new(1e-9, -2e-9, 3e-9), // small-angle branch
        ];
        for v in test_vectors.iter() {
            let back = SO3F64::exp(*v).log();
            assert!((back - *v).length() < 1e-12, "got {back:?} from {v:?}");
        }
    }

    #[test]
    fn hat_is_skew_symmetric() {
        let v = Vec3F64::new(1.0, 2.0, 3.0);
        let h = SO3F64::hat(v);
        let sum = h + h.transpose();
        assert_mat_eq(&sum, &Mat3F64::from_cols_array(&[0.0; 9]), EPS);
        // vee undoes hat.
        let back = SO3F64::vee(h);
        assert!((back - v).length() < EPS);
    }

    #[test]
    fn matrix_is_orthogonal_with_unit_det() {
        let r = SO3F64::exp(Vec3F64::new(0.3, -0.7, 0.2)).matrix();
        assert_mat_eq(&(r.transpose() * r), &Mat3F64::IDENTITY, 1e-12);
        assert!((r.determinant() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn right_jacobian_finite_difference() {
        // exp(omega + delta) ≈ exp(omega) · exp(J_r(omega) · delta).
        let omega = Vec3F64::new(0.3, -0.2, 0.5);
        let jr = SO3F64::right_jacobian(omega);
        let r = SO3F64::exp(omega).matrix();
        let eps = 1e-6;

        for i in 0..3 {
            let mut d = [0.0; 3];
            d[i] = eps;
            let dv = Vec3F64::new(d[0], d[1], d[2]);

            let lhs = SO3F64::exp(omega + dv).matrix();
            let jr_delta = jr * dv;
            let rhs = r * SO3F64::exp(jr_delta).matrix();
            assert_mat_eq(&lhs, &rhs, 1e-9);
        }
    }

    /// At small angles both Jacobians equal their series `I ± ½ω× + ⅙ω×²` to
    /// the last digit; the closed form `(1 − cos θ)/θ²` was off by ~1e-16/θ.
    #[test]
    fn small_angle_jacobians_match_series() {
        for scale in [1e-9, 1e-7, 1e-5, 1e-3] {
            let v = Vec3F64::new(0.6, -0.8, 0.3) * scale;
            let skew = SO3F64::hat(v);
            let quadratic = (1.0 / 6.0) * (skew * skew);
            let left = Mat3F64::IDENTITY + 0.5 * skew + quadratic;
            let right = Mat3F64::IDENTITY - 0.5 * skew + quadratic;
            assert_mat_eq(&SO3F64::left_jacobian(v), &left, 1e-15 + scale.powi(3));
            assert_mat_eq(&SO3F64::right_jacobian(v), &right, 1e-15 + scale.powi(3));
        }
    }

    #[test]
    fn left_jacobian_is_right_jacobian_transpose() {
        let v = Vec3F64::new(0.1, 0.2, 0.3);
        let jl = SO3F64::left_jacobian(v);
        let jr = SO3F64::right_jacobian(v);
        assert_mat_eq(&jl, &jr.transpose(), 1e-12);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn mul_and_inverse() {
        let x = SO3F64::from_random();
        let identity = (x.inverse() * x).matrix();
        assert_mat_eq(&identity, &Mat3F64::IDENTITY, 1e-12);
    }

    #[test]
    fn from_matrix_roundtrip() {
        let r = SO3F64::exp(Vec3F64::new(0.4, -0.1, 0.8));
        let r2 = SO3F64::from_matrix(&r.matrix());
        assert_mat_eq(&r.matrix(), &r2.matrix(), 1e-12);
    }

    #[test]
    fn angle_identity_returns_zero() {
        let rot = SO3F64::IDENTITY;
        assert_eq!(rot.angle(), 0.0);
    }

    #[test]
    fn angle_general_rotation() {
        let angle_expected = 1.2345;
        let axis = Vec3F64::new(1.0, -2.0, 3.0).normalize();
        let rot = SO3F64::exp(axis * angle_expected);
        assert!((rot.angle() - angle_expected).abs() < 1e-12);
    }

    #[test]
    fn angle_near_zero_rotation() {
        let angle_expected = 1e-9;
        let axis = Vec3F64::new(0.0, 1.0, 0.0);
        let rot = SO3F64::exp(axis * angle_expected);
        assert!((rot.angle() - angle_expected).abs() < 1e-15);
    }

    #[test]
    fn angle_near_pi_rotation() {
        let angle_expected = std::f64::consts::PI - 1e-9;
        let axis = Vec3F64::new(0.0, 0.0, 1.0);
        let rot = SO3F64::exp(axis * angle_expected);
        assert!((rot.angle() - angle_expected).abs() < 1e-12);
    }

    #[test]
    fn angle_quaternion_sign_invariance() {
        let axis = Vec3F64::new(1.0, 2.0, -1.0).normalize();
        let rot = SO3F64::exp(axis * 0.75);
        let rot_neg = SO3F64 {
            q: QuatF64::from_xyzw(-rot.q.x, -rot.q.y, -rot.q.z, -rot.q.w),
        };
        assert!((rot.angle() - 0.75).abs() < 1e-12);
        assert_eq!(rot.angle(), rot_neg.angle());
    }

    #[test]
    fn angle_known_quaternion_returns_pi_over_two() {
        // Independent reference test: pins a 90-degree (pi/2) rotation around the Z axis.
        // A unit quaternion for angle theta about axis u has (u * sin(theta/2), cos(theta/2)).
        // For theta = pi/2 around Z (0, 0, 1), q = (0, 0, sin(pi/4), cos(pi/4)) = (0, 0, 1/sqrt(2), 1/sqrt(2)).
        // Directly constructed via QuatF64::from_xyzw rather than generated via SO3F64::exp.
        let half_sqrt_two = std::f64::consts::FRAC_1_SQRT_2;

        let rot = SO3F64 {
            q: QuatF64::from_xyzw(0.0, 0.0, half_sqrt_two, half_sqrt_two),
        };

        // For the identity comparison, Eigen's formula gives:
        // 2 * atan2(|d.vec()|, |d.w|) = 2 * atan2(1/sqrt(2), 1/sqrt(2)) = pi/2.
        assert!((rot.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn angle_scale_invariance() {
        let axis = Vec3F64::new(1.0, 2.0, -1.0).normalize();
        let rot_unit = SO3F64::exp(axis * 0.75);
        for scale in [0.1, 3.5, 1e150, 1e-150, -1.0, -3.5, -1e150, -1e-150] {
            let rot_scaled = SO3F64 {
                q: QuatF64::from_xyzw(
                    rot_unit.q.x * scale,
                    rot_unit.q.y * scale,
                    rot_unit.q.z * scale,
                    rot_unit.q.w * scale,
                ),
            };
            assert!(
                (rot_scaled.angle() - rot_unit.angle()).abs() < 1e-12,
                "failed for scale {scale}"
            );
            assert!(
                (rot_scaled.angle() - 0.75).abs() < 1e-12,
                "failed for scale {scale}"
            );
        }
    }

    #[test]
    fn angle_extreme_magnitudes() {
        // Very large quaternion components (would overflow naive norm calculation)
        let rot_large = SO3F64 {
            q: QuatF64::from_xyzw(1e200, 0.0, 0.0, 1e200),
        };
        assert!((rot_large.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);

        // Very small non-zero quaternion components (would underflow naive norm calculation)
        let rot_small = SO3F64 {
            q: QuatF64::from_xyzw(1e-200, 0.0, 0.0, 1e-200),
        };
        assert!((rot_small.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);

        // Subnormal components
        let rot_subnormal = SO3F64 {
            q: QuatF64::from_xyzw(1e-315, 0.0, 0.0, 1e-315),
        };
        assert!((rot_subnormal.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    }

    #[test]
    fn angle_mixed_magnitudes() {
        // When vector components are tiny compared to the scalar component, squaring them
        // naively in f64 would underflow to zero (< 1e-308). Using hypot preserves the norm.
        let rot_tiny_x = SO3F64 {
            q: QuatF64::from_xyzw(1e-200, 0.0, 0.0, 1.0),
        };
        let expected_tiny_x = 2e-200;
        assert!(
            ((rot_tiny_x.angle() - expected_tiny_x) / expected_tiny_x).abs() < 1e-12,
            "failed for single tiny component"
        );

        let rot_tiny_xyz = SO3F64 {
            q: QuatF64::from_xyzw(1e-200, 2e-200, -2e-200, 1.0),
        };
        let expected_tiny_xyz = 6e-200;
        assert!(
            ((rot_tiny_xyz.angle() - expected_tiny_xyz) / expected_tiny_xyz).abs() < 1e-12,
            "failed for multiple tiny components"
        );
    }

    #[test]
    fn angle_non_finite_quaternion_returns_nan() {
        let rot_inf = SO3F64 {
            q: QuatF64::from_xyzw(f64::INFINITY, 0.0, 0.0, 1.0),
        };
        assert!(rot_inf.angle().is_nan());

        let rot_nan = SO3F64 {
            q: QuatF64::from_xyzw(f64::NAN, 0.0, 0.0, 1.0),
        };
        assert!(rot_nan.angle().is_nan());
    }

    #[test]
    fn angle_zero_quaternion_returns_nan() {
        let rot_zero = SO3F64 {
            q: QuatF64::from_xyzw(0.0, 0.0, 0.0, 0.0),
        };
        assert!(rot_zero.angle().is_nan());
    }

    #[test]
    fn interpolate_endpoints_rate_and_shortest_arc() {
        let a = SO3F64::exp(Vec3F64::new(0.3, -0.5, 0.8));
        let b = SO3F64::exp(Vec3F64::new(-0.6, 0.2, 0.4));
        assert_mat_eq(&a.interpolate(&b, 0.0).matrix(), &a.matrix(), EPS);
        assert_mat_eq(&a.interpolate(&b, 1.0).matrix(), &b.matrix(), EPS);

        // Same axis: the angle is linear in t, extrapolation included.
        let z = |th: f64| SO3F64::exp(Vec3F64::new(0.0, 0.0, th));
        for (t, th) in [(0.25, 0.5), (-0.5, -0.4), (1.5, 2.0)] {
            assert_mat_eq(
                &z(0.2).interpolate(&z(1.4), t).matrix(),
                &z(th).matrix(),
                EPS,
            );
        }

        // Half the motion twice is the whole motion.
        let half = a.inverse() * a.interpolate(&b, 0.5);
        assert_mat_eq(&(a * half * half).matrix(), &b.matrix(), 1e-11);

        // `-q` is the same rotation and takes the same (shortest) arc.
        let b_neg = SO3F64::from_array(b.to_array().map(|c| -c));
        for t in [0.1, 0.5, 0.9] {
            assert_mat_eq(
                &a.interpolate(&b_neg, t).matrix(),
                &a.interpolate(&b, t).matrix(),
                EPS,
            );
        }
        // Near π the arc is still the short one: angle grows as t·θ.
        let far = z(3.1);
        let mid = SO3F64::IDENTITY.interpolate(&far, 0.5);
        assert!((mid.log().length() - 1.55).abs() < EPS);

        // Near identity (log's small-angle branch): still the scaled tangent.
        let tau = Vec3F64::new(3e-9, -1e-9, 2e-9);
        let near = a * SO3F64::exp(tau);
        assert_mat_eq(
            &a.interpolate(&near, 0.5).matrix(),
            &(a * SO3F64::exp(tau * 0.5)).matrix(),
            EPS,
        );
    }

    #[test]
    fn interpolate_f32_matches_f64() {
        let pairs = [
            ([0.3, -0.5, 0.8], [-0.6, 0.2, 0.4]),
            ([1.2, 0.1, -0.7], [0.0, -2.5, 0.3]),
            ([0.0, 0.0, 0.1], [0.0, 0.0, 3.0]),
        ];
        for (u, w) in pairs {
            let (a64, b64) = (
                SO3F64::exp(Vec3F64::from_array(u)),
                SO3F64::exp(Vec3F64::from_array(w)),
            );
            let f = |v: [f64; 3]| Vec3AF32::new(v[0] as f32, v[1] as f32, v[2] as f32);
            let (a32, b32) = (SO3F32::exp(f(u)), SO3F32::exp(f(w)));
            for t in [-0.5, 0.3, 0.5, 1.0] {
                let m64 = a64.interpolate(&b64, t).matrix().to_cols_array();
                let m32 = a32.interpolate(&b32, t as f32).matrix().to_cols_array();
                for (x, y) in m64.iter().zip(m32.iter()) {
                    assert!((x - *y as f64).abs() < 1e-5, "{x} vs {y}");
                }
            }
        }
    }

    /// Constant-velocity chain: `delta = prev⁻¹ · cur`, `cur ← cur · delta`
    /// (plus a `step · step⁻¹` round trip). Without renormalization `|q|`
    /// grows geometrically and the chain overflows to NaN.
    #[test]
    fn long_composition_chain_stays_unit() {
        let step = SO3F64::exp(Vec3F64::new(0.013, -0.021, 0.034));
        let (mut prev, mut cur) = (SO3F64::IDENTITY, step);
        let (mut prev_n, mut cur_n) = (SO3F64::IDENTITY, step);
        let normalized = |r: SO3F64| SO3F64::new(r.q.normalize());
        for _ in 0..5000 {
            let delta = prev.inverse() * cur;
            prev = cur;
            cur = cur * delta * step * step.inverse();
            // Reference: same chain, explicitly normalized each product.
            let delta_n = normalized(prev_n.inverse() * cur_n);
            prev_n = cur_n;
            cur_n = normalized(normalized(normalized(cur_n * delta_n) * step) * step.inverse());
        }
        assert!((cur.q.length_squared() - 1.0).abs() < 1e-12);
        let m = cur.matrix();
        assert_mat_eq(&(m.transpose() * m), &Mat3F64::IDENTITY, 1e-12);
        assert_mat_eq(&m, &cur_n.matrix(), 1e-9);
        // Same through SE3 composition.
        let s = crate::lie::se3::SE3F64::new(step, Vec3F64::new(0.1, 0.0, 0.02));
        let (mut p, mut c) = (crate::lie::se3::SE3F64::IDENTITY, s);
        for _ in 0..5000 {
            let d = p.inverse() * c;
            p = c;
            c *= d;
        }
        assert!((c.r.q.length_squared() - 1.0).abs() < 1e-12);
    }
}
