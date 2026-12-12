use super::so2::SO2F32;
use super::so3::{jacobian_coefficients_f32, JACOBIAN_TAYLOR_THRESHOLD_F32};
use crate::{
    param::{Param, ParamError},
    Mat2F32, Mat3AF32, Vec2F32, Vec3AF32,
};
// `dev-dependencies` link `std` during `--tests`, exposing inherent `f32`/`f64` float methods.
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
#[cfg(feature = "rand")]
use rand::RngExt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SE2F32 {
    pub r: SO2F32,
    pub t: Vec2F32,
}

impl SE2F32 {
    pub const IDENTITY: Self = Self {
        r: SO2F32::IDENTITY,
        t: Vec2F32::ZERO,
    };

    pub fn new(rotation: SO2F32, translation: Vec2F32) -> Self {
        Self {
            r: rotation,
            t: translation,
        }
    }

    pub fn from_array(arr: [f32; 4]) -> Self {
        Self {
            r: SO2F32::from_array([arr[0], arr[1]]),
            t: Vec2F32::from_array([arr[2], arr[3]]),
        }
    }

    pub fn to_array(&self) -> [f32; 4] {
        let r = self.r.to_array();
        let t = self.t.to_array();
        [r[0], r[1], t[0], t[1]]
    }

    pub fn from_matrix(mat: &Mat3AF32) -> Self {
        Self {
            r: SO2F32::from_matrix3a(mat),
            t: Vec2F32::new(mat.z_axis.x, mat.z_axis.y),
        }
    }

    /// Create an SE2F32 from an angle (in radians) and translation.
    /// This is a convenience method similar to SE3F32::from_qxyz.
    #[inline]
    pub fn from_angle_translation(angle: f32, translation: Vec2F32) -> Self {
        Self {
            r: SO2F32::exp(angle),
            t: translation,
        }
    }

    #[cfg(feature = "rand")]
    pub fn from_random() -> Self {
        let mut rng = rand::rng();

        let r1: f32 = rng.random();
        let r2: f32 = rng.random();

        Self {
            r: SO2F32::from_random(),
            t: Vec2F32::new(r1, r2),
        }
    }

    #[inline]
    pub fn rplus(&self, tau: Vec3AF32) -> Self {
        *self * SE2F32::exp(tau)
    }

    #[inline]
    pub fn rminus(&self, other: &Self) -> Vec3AF32 {
        (self.inverse() * *other).log()
    }

    #[inline]
    pub fn lplus(tau: Vec3AF32, x: &Self) -> Self {
        SE2F32::exp(tau) * *x
    }

    #[inline]
    pub fn lminus(y: &Self, x: &Self) -> Vec3AF32 {
        (*y * x.inverse()).log()
    }

    pub fn matrix(&self) -> Mat3AF32 {
        let r = self.r.matrix();
        Mat3AF32::from_cols_array(&[
            r.x_axis.x, r.x_axis.y, 0.0, //
            r.y_axis.x, r.y_axis.y, 0.0, //
            self.t.x, self.t.y, 1.0, //
        ])
    }

    pub fn inverse(&self) -> Self {
        let r_inv = self.r.inverse();
        Self {
            r: r_inv,
            t: r_inv * (-self.t),
        }
    }

    pub fn adjoint(&self) -> Mat3AF32 {
        let mut mat = self.matrix();
        mat.z_axis.x = self.t.y; // matrix[0, 2] = t.y
        mat.z_axis.y = -self.t.x; // matrix[1, 2] = -t.x
        mat
    }

    /// Exponential map: the pose for the tangent vector `v = (υ₁, υ₂, θ)`.
    ///
    /// The rotation is `θ` and the translation is `V(θ)·υ`, with
    /// `V(θ) = [[sin θ/θ, −(1 − cos θ)/θ], [(1 − cos θ)/θ, sin θ/θ]]`. Below
    /// `θ² = 1e-2` (`|θ| < 0.1` rad) the entries of `V(θ)` come from their
    /// Taylor series, because `1 − cos θ` cancels in f32 there. At `θ = 0`,
    /// `V` is the identity and the translation is `υ`.
    ///
    /// # Arguments
    ///
    /// * `v` - Tangent vector `(υ₁, υ₂, θ)`: the translation part, then the
    ///   rotation angle in radians.
    ///
    /// # Returns
    ///
    /// The pose `exp(v)`.
    ///
    /// # Errors
    ///
    /// None. This function cannot fail.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_algebra::{SE2F32, Vec3AF32};
    ///
    /// let pose = SE2F32::exp(Vec3AF32::new(1.0, 2.0, 1e-4));
    /// // V(θ) ≈ [[1, −θ/2], [θ/2, 1]] for small θ.
    /// assert!((pose.t.x - 0.9999).abs() < 1e-6);
    /// assert!((pose.t.y - 2.00005).abs() < 1e-6);
    /// ```
    pub fn exp(v: Vec3AF32) -> Self {
        let theta = v.z;
        let so2 = SO2F32::exp(theta);

        Self {
            r: so2,
            t: {
                // a = sin θ/θ, b = (1 − cos θ)/θ
                let (a, b) = match Self::small_angle_coefficients(theta) {
                    Some((a, b, _, _)) => (a, b),
                    None => (so2.z.y / theta, (1.0 - so2.z.x) / theta),
                };
                Vec2F32::new(a * v.x - b * v.y, b * v.x + a * v.y)
            },
        }
    }

    /// Logarithm map: the tangent vector `(υ₁, υ₂, θ)` of this pose, the
    /// inverse of [`SE2F32::exp`].
    ///
    /// `θ` is the rotation angle and `υ = V(θ)⁻¹·t`, with `V(θ)` as in
    /// [`SE2F32::exp`]. Below `θ² = 1e-2` (`|θ| < 0.1` rad) the entries of
    /// `V(θ)` come from their Taylor series. At `θ = 0`, `υ = t`.
    ///
    /// # Arguments
    ///
    /// * `self` - The pose.
    ///
    /// # Returns
    ///
    /// The tangent vector `(υ₁, υ₂, θ)`, with `θ` in radians in `(−π, π]`.
    ///
    /// # Errors
    ///
    /// None. This function cannot fail.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_algebra::{SE2F32, Vec3AF32};
    ///
    /// let v = Vec3AF32::new(1.0, 2.0, 0.5);
    /// let back = SE2F32::exp(v).log();
    /// assert!((back.x - v.x).abs() < 1e-6);
    /// assert!((back.y - v.y).abs() < 1e-6);
    /// assert!((back.z - v.z).abs() < 1e-6);
    /// ```
    pub fn log(&self) -> Vec3AF32 {
        let theta = self.r.log();

        // a = sin θ/θ, b = (1 − cos θ)/θ
        let (a, b) = match Self::small_angle_coefficients(theta) {
            Some((a, b, _, _)) => (a, b),
            None => {
                let sin_t = self.r.z.y; // sin θ
                let cos_t = self.r.z.x; // cos θ
                (sin_t / theta, (1.0 - cos_t) / theta)
            }
        };
        let denom = a * a + b * b; // det(V)

        // V⁻¹ = 1/det(V) * [[ a,  b],[-b,  a]]
        let v_inv = Mat2F32::from_cols_array(&[a / denom, -b / denom, b / denom, a / denom]);

        let upsilon = v_inv * self.t;
        Vec3AF32::new(upsilon.x, upsilon.y, theta)
    }

    pub fn hat(v: Vec3AF32) -> Mat3AF32 {
        let hat_theta = SO2F32::hat(/* theta = */ v.z);
        Mat3AF32::from_cols_array(&[
            hat_theta.x_axis.x,
            hat_theta.x_axis.y,
            0.0,
            hat_theta.y_axis.x,
            hat_theta.y_axis.y,
            0.0,
            v.x,
            v.y,
            0.0,
        ])
    }

    pub fn vee(omega: Mat3AF32) -> Vec3AF32 {
        Vec3AF32::new(
            omega.z_axis.x,
            omega.z_axis.y,
            SO2F32::vee(Mat2F32::from_cols_array(&[
                omega.x_axis.x,
                omega.x_axis.y,
                omega.y_axis.x,
                omega.y_axis.y,
            ])),
        )
    }

    /// Small-angle coefficients `(sin θ/θ, (1 − cos θ)/θ, u, w)`, with
    /// `u = (1 − cos θ)/θ²` and `w = (θ − sin θ)/θ²`, or `None` when `θ²` is
    /// at or above [`JACOBIAN_TAYLOR_THRESHOLD_F32`] (`|θ| ≥ 0.1` rad).
    ///
    /// Below that cutoff, `1 − cos θ` and the Jacobians' `θ²`-scale numerators
    /// cancel in f32, so all four are built from the Taylor series of
    /// [`jacobian_coefficients_f32`], `u` and `v = (θ − sin θ)/θ³`, as
    /// `1 − θ²·v`, `θ·u`, `u` and `θ·v`. Testing the same constant as that
    /// helper keeps these callers on its series wherever it uses one.
    #[inline]
    fn small_angle_coefficients(theta: f32) -> Option<(f32, f32, f32, f32)> {
        let theta2 = theta * theta;
        if theta2 < JACOBIAN_TAYLOR_THRESHOLD_F32 {
            let (u, v) = jacobian_coefficients_f32(theta2);
            Some((1.0 - theta2 * v, theta * u, u, theta * v))
        } else {
            None
        }
    }

    /// Right Jacobian of SE(2) at the tangent vector `v = (p₁, p₂, θ)`:
    ///
    /// JR(θ, v) =
    /// ┌                                              `                                      ┐
    /// │   sin(θ)/θ         (1 - cos(θ))/θ       (θ·p₁ - p₂ + p₂·cos(θ) - p₁·sin(θ))/θ²      │
    /// │  (cos(θ) - 1)/θ       sin(θ)/θ         (p₁ + θ·p₂ - p₁·cos(θ) - p₂·sin(θ))/θ²       │
    /// │       0                  0                                1                         │
    /// └                                                                                     ┘
    /// ref: <https://arxiv.org/pdf/1812.01537> (eq 163)
    ///
    /// Below `θ² = 1e-2` (`|θ| < 0.1` rad) every entry that depends on `θ` is
    /// built from Taylor series, because the closed forms cancel in f32 there.
    /// At `θ = 0` the third column is `[−p₂/2, p₁/2, 1]`.
    ///
    /// # Arguments
    ///
    /// * `v` - Tangent vector `(p₁, p₂, θ)`: the translation part, then the
    ///   rotation angle in radians.
    ///
    /// # Returns
    ///
    /// The 3x3 matrix `JR(v)`.
    ///
    /// # Errors
    ///
    /// None. This function cannot fail.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_algebra::{SE2F32, Vec3AF32};
    ///
    /// let jr = SE2F32::right_jacobian(Vec3AF32::new(1.0, 2.0, 0.0));
    /// let col = jr.col(2);
    /// assert_eq!((col.x, col.y, col.z), (-1.0, 0.5, 1.0));
    /// ```
    pub fn right_jacobian(v: Vec3AF32) -> Mat3AF32 {
        let theta = v.z;
        let p1 = v.x;
        let p2 = v.y;

        let (s, c, third_col_x, third_col_y) = match Self::small_angle_coefficients(theta) {
            // The third column tends to [-p2/2, p1/2] as theta -> 0.
            Some((s, c, u, w)) => (s, c, -p2 * u + p1 * w, p1 * u + p2 * w),
            None => {
                let theta_sq = theta * theta;
                let sin_t = theta.sin();
                let cos_t = theta.cos();
                (
                    sin_t / theta,
                    (1.0 - cos_t) / theta,
                    (theta * p1 - p2 + p2 * cos_t - p1 * sin_t) / theta_sq,
                    (p1 + theta * p2 - p1 * cos_t - p2 * sin_t) / theta_sq,
                )
            }
        };

        Mat3AF32::from_cols(
            Vec3AF32::new(s, -c, 0.0),
            Vec3AF32::new(c, s, 0.0),
            Vec3AF32::new(third_col_x, third_col_y, 1.0),
        )
    }

    /// Left Jacobian of SE(2) at the tangent vector `v = (p₁, p₂, θ)`:
    ///
    /// JL(θ, v) =
    /// ┌                                                                                    ┐
    /// │   sin(θ)/θ         (cos(θ) - 1)/θ       (θ·p₁ + p₂ - p₂·cos(θ) - p₁·sin(θ))/θ²     │
    /// │  (1 - cos(θ))/θ       sin(θ)/θ         (-p₁ + θ·p₂ + p₁·cos(θ) - p₂·sin(θ))/θ²     │
    /// │       0                  0                                1                        │
    /// └                                                                                    ┘
    /// ref: <https://arxiv.org/pdf/1812.01537> (eq 164)
    ///
    /// Below `θ² = 1e-2` (`|θ| < 0.1` rad) every entry that depends on `θ` is
    /// built from Taylor series, because the closed forms cancel in f32 there.
    /// At `θ = 0` the third column is `[p₂/2, −p₁/2, 1]`.
    ///
    /// # Arguments
    ///
    /// * `v` - Tangent vector `(p₁, p₂, θ)`: the translation part, then the
    ///   rotation angle in radians.
    ///
    /// # Returns
    ///
    /// The 3x3 matrix `JL(v)`.
    ///
    /// # Errors
    ///
    /// None. This function cannot fail.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_algebra::{SE2F32, Vec3AF32};
    ///
    /// let jl = SE2F32::left_jacobian(Vec3AF32::new(1.0, 2.0, 0.0));
    /// let col = jl.col(2);
    /// assert_eq!((col.x, col.y, col.z), (1.0, -0.5, 1.0));
    /// ```
    pub fn left_jacobian(v: Vec3AF32) -> Mat3AF32 {
        let theta = v.z;
        let p1 = v.x;
        let p2 = v.y;

        let (s, c, third_col_x, third_col_y) = match Self::small_angle_coefficients(theta) {
            // The third column tends to [p2/2, -p1/2] as theta -> 0.
            Some((s, c, u, w)) => (s, c, p2 * u + p1 * w, -p1 * u + p2 * w),
            None => {
                let theta_sq = theta * theta;
                let sin_t = theta.sin();
                let cos_t = theta.cos();
                (
                    sin_t / theta,
                    (1.0 - cos_t) / theta,
                    (theta * p1 + p2 - p2 * cos_t - p1 * sin_t) / theta_sq,
                    (-p1 + theta * p2 + p1 * cos_t - p2 * sin_t) / theta_sq,
                )
            }
        };
        Mat3AF32::from_cols(
            Vec3AF32::new(s, c, 0.0),
            Vec3AF32::new(-c, s, 0.0),
            Vec3AF32::new(third_col_x, third_col_y, 1.0),
        )
    }
}

impl core::ops::Mul<SE2F32> for SE2F32 {
    type Output = SE2F32;

    fn mul(self, other: SE2F32) -> SE2F32 {
        SE2F32::new(self.r * other.r, self.r * other.t + self.t)
    }
}

impl Param for SE2F32 {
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

        let se2 = SE2F32::from_array([x[0], x[1], x[2], x[3]]);
        let r = SO2F32::new(se2.r.z.normalize());
        let se2 = SE2F32::new(r, se2.t);
        let tau = Vec3AF32::new(delta[0], delta[1], delta[2]);
        let se2_plus = se2.rplus(tau);
        out[..Self::GLOBAL_SIZE].copy_from_slice(&se2_plus.to_array());
        Ok(())
    }
}

impl core::ops::MulAssign<SE2F32> for SE2F32 {
    #[inline]
    fn mul_assign(&mut self, rhs: SE2F32) {
        *self = *self * rhs;
    }
}

impl core::ops::Mul<Vec2F32> for SE2F32 {
    type Output = Vec2F32;

    fn mul(self, rhs: Vec2F32) -> Self::Output {
        self.r * rhs + self.t
    }
}

#[cfg(feature = "approx")]
impl approx::AbsDiffEq for SE2F32 {
    type Epsilon = <SO2F32 as approx::AbsDiffEq>::Epsilon;

    #[inline]
    fn default_epsilon() -> Self::Epsilon {
        <SO2F32 as approx::AbsDiffEq>::default_epsilon()
    }

    #[inline]
    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        self.r.abs_diff_eq(&other.r, epsilon) && self.t.abs_diff_eq(&other.t, epsilon)
    }
}

#[cfg(feature = "approx")]
impl approx::RelativeEq for SE2F32 {
    #[inline]
    fn default_max_relative() -> Self::Epsilon {
        <SO2F32 as approx::RelativeEq>::default_max_relative()
    }

    #[inline]
    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        self.r.relative_eq(&other.r, epsilon, max_relative)
            && self.t.relative_eq(&other.t, epsilon, max_relative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    const EPSILON: f32 = 1e-6;

    #[cfg(feature = "rand")]
    fn make_random_se2() -> SE2F32 {
        SE2F32::from_random()
    }

    #[cfg(feature = "rand")]
    fn make_random_vec2() -> Vec2F32 {
        let mut rng = rand::rng();
        Vec2F32::new(rng.random(), rng.random())
    }

    #[cfg(feature = "rand")]
    fn make_random_vec3() -> (Vec2F32, f32) {
        let mut rng = rand::rng();
        (Vec2F32::new(rng.random(), rng.random()), rng.random())
    }

    #[test]
    fn test_identity() {
        let identity = SE2F32::IDENTITY;
        assert_eq!(identity.r.z, SO2F32::IDENTITY.z);
        assert_eq!(identity.t, Vec2F32::ZERO);
    }

    #[test]
    fn test_new() {
        let rotation = SO2F32::exp(0.5);
        let translation = Vec2F32::new(1.0, 2.0);
        let se2 = SE2F32::new(rotation, translation);
        assert_eq!(se2.t, translation);
        assert_eq!(se2.r.z, rotation.z);
    }

    #[test]
    fn test_from_matrix() {
        // Test with identity matrix
        let mat = Mat3AF32::IDENTITY;
        let se2 = SE2F32::from_matrix(&mat);
        assert_eq!(se2.t, Vec2F32::new(0.0, 0.0));
        assert_eq!(se2.r.matrix(), SO2F32::IDENTITY.matrix());

        // Test with specific transformation matrix
        let theta = std::f32::consts::PI / 4.0;
        let so2 = SO2F32::exp(theta);
        let translation = Vec2F32::new(2.0, 3.0);
        let se2_original = SE2F32::new(so2, translation);
        let matrix = se2_original.matrix();
        let se2_reconstructed = SE2F32::from_matrix(&matrix);

        assert_relative_eq!(
            se2_original.r.z.x,
            se2_reconstructed.r.z.x,
            epsilon = EPSILON
        );
        assert_relative_eq!(
            se2_original.r.z.y,
            se2_reconstructed.r.z.y,
            epsilon = EPSILON
        );
        assert_relative_eq!(se2_original.t.x, se2_reconstructed.t.x, epsilon = EPSILON);
        assert_relative_eq!(se2_original.t.y, se2_reconstructed.t.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_se2_rplus_rminus_roundtrip() {
        let x = make_random_se2();
        let tau = Vec3AF32::new(0.4, -0.2, 0.7); // some increment
        let y = x.rplus(tau); // X ⊕ τ → Y
        let diff = x.rminus(&y); // Y ⊖ X → τ
        assert_relative_eq!(diff.x, tau.x, epsilon = EPSILON);
        assert_relative_eq!(diff.y, tau.y, epsilon = EPSILON);
        assert_relative_eq!(diff.z, tau.z, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_se2_lplus_lminus_consistency() {
        let x = make_random_se2();
        let tau = Vec3AF32::new(-1.0, 0.3, -0.5);
        let y = SE2F32::lplus(tau, &x); // τ ⊕ X → Y
        let diff = SE2F32::lminus(&y, &x); // Y ⊖ X → τ
        assert_relative_eq!(diff.x, tau.x, epsilon = EPSILON);
        assert_relative_eq!(diff.y, tau.y, epsilon = EPSILON);
        assert_relative_eq!(diff.z, tau.z, epsilon = EPSILON);
    }

    #[test]
    fn test_matrix() {
        let se2 = SE2F32::new(SO2F32::exp(0.5), Vec2F32::new(1.0, 2.0));
        let mat = se2.matrix();

        // Check translation components
        assert_eq!(mat.z_axis.x, 1.0);
        assert_eq!(mat.z_axis.y, 2.0);
        assert_eq!(mat.z_axis.z, 1.0);

        // Check rotation part
        let rotation_part =
            Mat2F32::from_cols_array(&[mat.x_axis.x, mat.x_axis.y, mat.y_axis.x, mat.y_axis.y]);
        let expected_rotation = se2.r.matrix();

        for i in 0..2 {
            for j in 0..2 {
                assert_relative_eq!(
                    rotation_part.col(i)[j],
                    expected_rotation.col(i)[j],
                    epsilon = EPSILON
                );
            }
        }

        // Check bottom row (z-components should be [0, 0, 1])
        assert_eq!(mat.x_axis.z, 0.0);
        assert_eq!(mat.y_axis.z, 0.0);
        assert_eq!(mat.z_axis.z, 1.0);
    }

    #[test]
    fn test_inverse() {
        let se2 = SE2F32::new(SO2F32::exp(0.5), Vec2F32::new(1.0, 2.0));
        let inv = se2.inverse();

        // Test inverse properties
        let ri = se2.r.inverse();
        let expected_t = ri * (-se2.t);
        assert_relative_eq!(inv.t.x, expected_t.x, epsilon = EPSILON);
        assert_relative_eq!(inv.t.y, expected_t.y, epsilon = EPSILON);
        assert_eq!(inv.r.z, se2.r.inverse().z);

        // Test that se2 * se2.inverse() = identity
        let result = se2 * inv;
        assert_relative_eq!(result.r.z.x, SE2F32::IDENTITY.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(result.r.z.y, SE2F32::IDENTITY.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(result.t.x, SE2F32::IDENTITY.t.x, epsilon = EPSILON);
        assert_relative_eq!(result.t.y, SE2F32::IDENTITY.t.y, epsilon = EPSILON);

        // Test inverse of inverse
        let inv_inv = inv.inverse();
        assert_relative_eq!(inv_inv.r.z.x, se2.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(inv_inv.r.z.y, se2.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(inv_inv.t.x, se2.t.x, epsilon = EPSILON);
        assert_relative_eq!(inv_inv.t.y, se2.t.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_mul_se2() {
        // Test identity multiplication
        let s1 = SE2F32::IDENTITY;
        let s2 = make_random_se2();
        let s1_pose_s2 = s1 * s2;
        assert_relative_eq!(s1_pose_s2.r.z.x, s2.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(s1_pose_s2.r.z.y, s2.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(s1_pose_s2.t.x, s2.t.x, epsilon = EPSILON);
        assert_relative_eq!(s1_pose_s2.t.y, s2.t.y, epsilon = EPSILON);

        // Test inverse multiplication
        let s2_pose_s2_inv = s2 * s2.inverse();
        assert_relative_eq!(
            s2_pose_s2_inv.r.z.x,
            SE2F32::IDENTITY.r.z.x,
            epsilon = EPSILON
        );
        assert_relative_eq!(
            s2_pose_s2_inv.r.z.y,
            SE2F32::IDENTITY.r.z.y,
            epsilon = EPSILON
        );
        assert_relative_eq!(s2_pose_s2_inv.t.x, SE2F32::IDENTITY.t.x, epsilon = EPSILON);
        assert_relative_eq!(s2_pose_s2_inv.t.y, SE2F32::IDENTITY.t.y, epsilon = EPSILON);

        // Test composition formula: (R1, t1) * (R2, t2) = (R1*R2, R1*t2 + t1)
        let s3 = make_random_se2();
        let s4 = make_random_se2();
        let composed = s3 * s4;
        let expected_r = s3.r * s4.r;
        let expected_t = s3.r * s4.t + s3.t;

        assert_relative_eq!(composed.r.z.x, expected_r.z.x, epsilon = EPSILON);
        assert_relative_eq!(composed.r.z.y, expected_r.z.y, epsilon = EPSILON);
        assert_relative_eq!(composed.t.x, expected_t.x, epsilon = EPSILON);
        assert_relative_eq!(composed.t.y, expected_t.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_mul_assign() {
        let mut s = SE2F32::IDENTITY;
        let s2 = make_random_se2();
        s *= s2;
        assert_relative_eq!(s.r.z.x, s2.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(s.r.z.y, s2.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(s.t.x, s2.t.x, epsilon = EPSILON);
        assert_relative_eq!(s.t.y, s2.t.y, epsilon = EPSILON);

        let mut s3 = make_random_se2();
        let original_s3 = s3;
        let s4 = make_random_se2();
        s3 *= s4;
        let expected = original_s3 * s4;
        assert_relative_eq!(s3.r.z.x, expected.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(s3.r.z.y, expected.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(s3.t.x, expected.t.x, epsilon = EPSILON);
        assert_relative_eq!(s3.t.y, expected.t.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_mul_vec2() {
        // Test identity transformation
        let s1 = SE2F32::IDENTITY;
        let v = Vec2F32::new(1.0, 2.0);
        let result = s1 * v;
        assert_relative_eq!(result.x, v.x, epsilon = EPSILON);
        assert_relative_eq!(result.y, v.y, epsilon = EPSILON);

        // Test transformation formula: SE2F32 * v = R * v + t
        let s2 = make_random_se2();
        let v2 = make_random_vec2();
        let result2 = s2 * v2;
        let expected = s2.r * v2 + s2.t;

        assert_relative_eq!(result2.x, expected.x, epsilon = EPSILON);
        assert_relative_eq!(result2.y, expected.y, epsilon = EPSILON);
    }

    #[test]
    fn test_exp() {
        // Test with specific values
        let upsilon = Vec2F32::new(1.0, 1.0);
        let theta = 1.0;
        let se2 = SE2F32::exp(Vec3AF32::new(upsilon.x, upsilon.y, theta));

        assert_relative_eq!(se2.r.z.x, 0.5403, epsilon = 1e-3);
        assert_relative_eq!(se2.r.z.y, 0.8415, epsilon = 1e-3);
        assert_relative_eq!(se2.t.x, 0.3818, epsilon = 1e-3);
        assert_relative_eq!(se2.t.y, 1.3012, epsilon = 1e-3);

        // Test with zero rotation
        let upsilon_zero = Vec2F32::new(2.0, 3.0);
        let theta_zero = 0.0;
        let se2_zero = SE2F32::exp(Vec3AF32::new(upsilon_zero.x, upsilon_zero.y, theta_zero));

        assert_relative_eq!(se2_zero.r.z.x, 1.0, epsilon = EPSILON);
        assert_relative_eq!(se2_zero.r.z.y, 0.0, epsilon = EPSILON);
        assert_relative_eq!(se2_zero.t.x, 2.0, epsilon = EPSILON);
        assert_relative_eq!(se2_zero.t.y, 3.0, epsilon = EPSILON);

        // Test exp(0) = identity
        let se2_identity = SE2F32::exp(Vec3AF32::ZERO);
        assert_relative_eq!(
            se2_identity.r.z.x,
            SE2F32::IDENTITY.r.z.x,
            epsilon = EPSILON
        );
        assert_relative_eq!(
            se2_identity.r.z.y,
            SE2F32::IDENTITY.r.z.y,
            epsilon = EPSILON
        );
        assert_relative_eq!(se2_identity.t.x, SE2F32::IDENTITY.t.x, epsilon = EPSILON);
        assert_relative_eq!(se2_identity.t.y, SE2F32::IDENTITY.t.y, epsilon = EPSILON);
    }

    #[test]
    fn test_log() {
        // Test with specific values
        let upsilon = Vec2F32::new(1.0, 1.0);
        let theta = 1.0;
        let se2 = SE2F32::exp(Vec3AF32::new(upsilon.x, upsilon.y, theta));
        let log_t = se2.log();

        assert_relative_eq!(log_t.x, upsilon.x, epsilon = 1e-3);
        assert_relative_eq!(log_t.y, upsilon.y, epsilon = 1e-3);
        assert_relative_eq!(log_t.z, theta, epsilon = 1e-3);

        // Test with another set of values
        let upsilon2 = Vec2F32::new(0.5 / 0.707_106_77, -0.5 / 0.707_106_77);
        let theta2 = 0.3;
        let se2_2 = SE2F32::exp(Vec3AF32::new(upsilon2.x, upsilon2.y, theta2));
        let log_t2 = se2_2.log();

        assert_relative_eq!(log_t2.x, upsilon2.x, epsilon = 1e-5);
        assert_relative_eq!(log_t2.y, upsilon2.y, epsilon = 1e-5);
        assert_relative_eq!(log_t2.z, theta2, epsilon = 1e-5);

        // Test log(identity) = 0
        let log_identity_t = SE2F32::IDENTITY.log();
        assert_relative_eq!(log_identity_t.x, 0.0, epsilon = EPSILON);
        assert_relative_eq!(log_identity_t.y, 0.0, epsilon = EPSILON);
        assert_relative_eq!(log_identity_t.z, 0.0, epsilon = EPSILON);
    }

    #[test]
    fn test_exp_log_roundtrip() {
        // Test multiple random values
        #[cfg(feature = "rand")]
        for _ in 0..10 {
            let se2 = make_random_se2();

            let log_t = se2.log();
            let se2_exp = SE2F32::exp(log_t);
            let log_t_exp = se2_exp.log();

            assert_relative_eq!(log_t.x, log_t_exp.x, epsilon = EPSILON);
            assert_relative_eq!(log_t.y, log_t_exp.y, epsilon = EPSILON);
            assert_relative_eq!(log_t.z, log_t_exp.z, epsilon = EPSILON);
        }

        // Test specific values
        let test_cases = [
            (Vec2F32::new(0.0, 0.0), 0.0),
            (Vec2F32::new(1.0, 0.0), 0.5),
            (Vec2F32::new(0.0, 1.0), -0.3),
            (Vec2F32::new(2.0, -1.5), 1.2),
        ];

        for (upsilon, theta) in test_cases {
            let se2 = SE2F32::exp(Vec3AF32::new(upsilon.x, upsilon.y, theta));
            let log_t = se2.log();

            assert_relative_eq!(log_t.x, upsilon.x, epsilon = EPSILON);
            assert_relative_eq!(log_t.y, upsilon.y, epsilon = EPSILON);
            assert_relative_eq!(log_t.z, theta, epsilon = EPSILON);
        }
    }

    #[test]
    fn test_hat() {
        let upsilon = Vec2F32::new(1.0, 2.0);
        let theta = 0.5;
        let hat_matrix = SE2F32::hat(Vec3AF32::new(upsilon.x, upsilon.y, theta));

        // Check structure: should be 3x3 matrix with specific form
        // [hat(theta)  upsilon]
        // [0     0     0     ]
        let so2_hat = SO2F32::hat(theta);

        // Check rotation part (top-left 2x2)
        assert_relative_eq!(hat_matrix.x_axis.x, so2_hat.x_axis.x, epsilon = EPSILON);
        assert_relative_eq!(hat_matrix.x_axis.y, so2_hat.x_axis.y, epsilon = EPSILON);
        assert_relative_eq!(hat_matrix.y_axis.x, so2_hat.y_axis.x, epsilon = EPSILON);
        assert_relative_eq!(hat_matrix.y_axis.y, so2_hat.y_axis.y, epsilon = EPSILON);

        // Check translation part (third column)
        assert_relative_eq!(hat_matrix.z_axis.x, upsilon.x, epsilon = EPSILON);
        assert_relative_eq!(hat_matrix.z_axis.y, upsilon.y, epsilon = EPSILON);

        // Check bottom row (should be [0, 0, 0] for the z components)
        assert_relative_eq!(hat_matrix.x_axis.z, 0.0, epsilon = EPSILON);
        assert_relative_eq!(hat_matrix.y_axis.z, 0.0, epsilon = EPSILON);
        assert_relative_eq!(hat_matrix.z_axis.z, 0.0, epsilon = EPSILON);
    }

    #[test]
    fn test_vee() {
        // Create a test matrix in the correct form
        let upsilon = Vec2F32::new(1.5, -2.3);
        let theta = 0.7;
        let omega = SE2F32::hat(Vec3AF32::new(upsilon.x, upsilon.y, theta));
        let vee_t = SE2F32::vee(omega);

        assert_relative_eq!(vee_t.x, upsilon.x, epsilon = EPSILON);
        assert_relative_eq!(vee_t.y, upsilon.y, epsilon = EPSILON);
        assert_relative_eq!(vee_t.z, theta, epsilon = EPSILON);
    }

    #[test]
    fn test_hat_vee_roundtrip() {
        // Test with specific values
        let upsilon = Vec2F32::new(1.0 / 2.236_068, 2.0 / 2.236_068);
        let theta = 0.3;
        let hat_matrix = SE2F32::hat(Vec3AF32::new(upsilon.x, upsilon.y, theta));
        let vee_t = SE2F32::vee(hat_matrix);

        assert_relative_eq!(vee_t.x, upsilon.x, epsilon = 1e-5);
        assert_relative_eq!(vee_t.y, upsilon.y, epsilon = 1e-5);
        assert_relative_eq!(vee_t.z, theta, epsilon = 1e-5);

        // Test with multiple random values
        #[cfg(feature = "rand")]
        for _ in 0..10 {
            let (rand_upsilon, rand_theta) = make_random_vec3();
            let hat = SE2F32::hat(Vec3AF32::new(rand_upsilon.x, rand_upsilon.y, rand_theta));
            let vee_t = SE2F32::vee(hat);

            assert_relative_eq!(vee_t.x, rand_upsilon.x, epsilon = EPSILON);
            assert_relative_eq!(vee_t.y, rand_upsilon.y, epsilon = EPSILON);
            assert_relative_eq!(vee_t.z, rand_theta, epsilon = EPSILON);
        }
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_from_random() {
        let se2 = SE2F32::from_random();

        // Test that the rotation part is properly normalized
        let norm = se2.r.z.length();
        assert_relative_eq!(norm, 1.0, epsilon = EPSILON);

        // Test that inverse property holds
        let inv = se2.inverse();
        let result = se2 * inv;
        assert_relative_eq!(result.r.z.x, SE2F32::IDENTITY.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(result.r.z.y, SE2F32::IDENTITY.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(result.t.x, SE2F32::IDENTITY.t.x, epsilon = EPSILON);
        assert_relative_eq!(result.t.y, SE2F32::IDENTITY.t.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_adjoint() {
        // Test adjoint properties
        let x = make_random_se2();

        // Check that the adjoint has the correct structure
        let adj = x.adjoint();
        let matrix = x.matrix();

        // The adjoint should have the same rotation part as the matrix
        assert_relative_eq!(adj.x_axis.x, matrix.x_axis.x, epsilon = EPSILON);
        assert_relative_eq!(adj.x_axis.y, matrix.x_axis.y, epsilon = EPSILON);
        assert_relative_eq!(adj.y_axis.x, matrix.y_axis.x, epsilon = EPSILON);
        assert_relative_eq!(adj.y_axis.y, matrix.y_axis.y, epsilon = EPSILON);

        // But different translation part: [t.y, -t.x] instead of [t.x, t.y]
        assert_relative_eq!(adj.z_axis.x, x.t.y, epsilon = EPSILON);
        assert_relative_eq!(adj.z_axis.y, -x.t.x, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_matrix_vector_consistency() {
        let se2 = make_random_se2();
        let v = make_random_vec2();

        // Test that SE2F32 * v equals matrix multiplication
        let result1 = se2 * v;
        let matrix = se2.matrix();
        let v_homogeneous = Vec3AF32::new(v.x, v.y, 1.0);
        let result2_homogeneous = matrix * v_homogeneous;
        let result2 = Vec2F32::new(result2_homogeneous.x, result2_homogeneous.y);

        assert_relative_eq!(result1.x, result2.x, epsilon = EPSILON);
        assert_relative_eq!(result1.y, result2.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_composition_associativity() {
        let s1 = make_random_se2();
        let s2 = make_random_se2();
        let s3 = make_random_se2();

        // Test (s1 * s2) * s3 = s1 * (s2 * s3)
        let left_assoc = (s1 * s2) * s3;
        let right_assoc = s1 * (s2 * s3);

        assert_relative_eq!(left_assoc.r.z.x, right_assoc.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(left_assoc.r.z.y, right_assoc.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(left_assoc.t.x, right_assoc.t.x, epsilon = EPSILON);
        assert_relative_eq!(left_assoc.t.y, right_assoc.t.y, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_from_matrix_matrix_roundtrip() {
        let se2 = make_random_se2();
        let matrix = se2.matrix();
        let se2_reconstructed = SE2F32::from_matrix(&matrix);

        // Check that we get back the same transformation
        assert_relative_eq!(se2.r.z.x, se2_reconstructed.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(se2.r.z.y, se2_reconstructed.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(se2.t.x, se2_reconstructed.t.x, epsilon = EPSILON);
        assert_relative_eq!(se2.t.y, se2_reconstructed.t.y, epsilon = EPSILON);
    }

    #[test]
    fn test_specific_transformations() {
        // Test pure translation
        let translation_only = SE2F32::new(SO2F32::IDENTITY, Vec2F32::new(3.0, 4.0));
        let point = Vec2F32::new(1.0, 2.0);
        let transformed = translation_only * point;
        assert_relative_eq!(transformed.x, 4.0, epsilon = EPSILON);
        assert_relative_eq!(transformed.y, 6.0, epsilon = EPSILON);

        // Test pure rotation (90 degrees)
        let rotation_only = SE2F32::new(SO2F32::exp(std::f32::consts::PI / 2.0), Vec2F32::ZERO);
        let point2 = Vec2F32::new(1.0, 0.0);
        let rotated = rotation_only * point2;
        assert_relative_eq!(rotated.x, 0.0, epsilon = EPSILON);
        assert_relative_eq!(rotated.y, 1.0, epsilon = EPSILON);

        // Test combined transformation
        let combined = SE2F32::new(
            SO2F32::exp(std::f32::consts::PI / 2.0),
            Vec2F32::new(1.0, 1.0),
        );
        let transformed_combined = combined * point2;
        assert_relative_eq!(transformed_combined.x, 1.0, epsilon = EPSILON);
        assert_relative_eq!(transformed_combined.y, 2.0, epsilon = EPSILON);
    }

    #[cfg(feature = "rand")]
    #[test]
    fn test_identity_properties() {
        let se2 = make_random_se2();

        // Test left identity
        let left_result = SE2F32::IDENTITY * se2;
        assert_relative_eq!(left_result.r.z.x, se2.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(left_result.r.z.y, se2.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(left_result.t.x, se2.t.x, epsilon = EPSILON);
        assert_relative_eq!(left_result.t.y, se2.t.y, epsilon = EPSILON);

        // Test right identity
        let right_result = se2 * SE2F32::IDENTITY;
        assert_relative_eq!(right_result.r.z.x, se2.r.z.x, epsilon = EPSILON);
        assert_relative_eq!(right_result.r.z.y, se2.r.z.y, epsilon = EPSILON);
        assert_relative_eq!(right_result.t.x, se2.t.x, epsilon = EPSILON);
        assert_relative_eq!(right_result.t.y, se2.t.y, epsilon = EPSILON);
    }

    #[test]
    fn test_right_jacobian() {
        use approx::assert_relative_eq;

        // Test case 1: θ = 0.5
        let v = Vec3AF32::new(1.0, 2.0, 0.5);
        let p1 = v.x;
        let p2 = v.y;

        let jr = SE2F32::right_jacobian(v);

        let theta = v.z;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let theta_sq = theta * theta;

        let s = sin_t / theta;
        let c = (1.0 - cos_t) / theta;

        let third_col_x = (theta * p1 - p2 + p2 * cos_t - p1 * sin_t) / theta_sq;
        let third_col_y = (p1 + theta * p2 - p1 * cos_t - p2 * sin_t) / theta_sq;

        let expected_jr = Mat3AF32::from_cols(
            Vec3AF32::new(s, -c, 0.0),
            Vec3AF32::new(c, s, 0.0),
            Vec3AF32::new(third_col_x, third_col_y, 1.0),
        );

        for col in 0..3 {
            for row in 0..3 {
                assert_relative_eq!(jr.col(col)[row], expected_jr.col(col)[row], epsilon = 1e-5);
            }
        }

        // Test case 2: θ = 0.0 (small-angle limit)
        let v = Vec3AF32::new(1.0, 2.0, 0.0);
        let jr = SE2F32::right_jacobian(v);

        let expected_jr = Mat3AF32::from_cols(
            Vec3AF32::new(1.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 1.0, 0.0),
            Vec3AF32::new(-p2 / 2.0, p1 / 2.0, 1.0),
        );

        for col in 0..3 {
            for row in 0..3 {
                assert_relative_eq!(jr.col(col)[row], expected_jr.col(col)[row], epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_left_jacobian() {
        use approx::assert_relative_eq;

        // Test case 1: θ = 0.5
        let v = Vec3AF32::new(1.0, 2.0, 0.5);
        let p1 = v.x;
        let p2 = v.y;

        let jl = SE2F32::left_jacobian(v);

        let theta = v.z;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let theta_sq = theta * theta;

        let s = sin_t / theta;
        let c = (1.0 - cos_t) / theta;

        let third_col_x = (theta * p1 + p2 - p2 * cos_t - p1 * sin_t) / theta_sq;
        let third_col_y = (-p1 + theta * p2 + p1 * cos_t - p2 * sin_t) / theta_sq;

        let expected_jl = Mat3AF32::from_cols(
            Vec3AF32::new(s, c, 0.0),
            Vec3AF32::new(-c, s, 0.0),
            Vec3AF32::new(third_col_x, third_col_y, 1.0),
        );

        for col in 0..3 {
            for row in 0..3 {
                assert_relative_eq!(jl.col(col)[row], expected_jl.col(col)[row], epsilon = 1e-5);
            }
        }

        // Test case 2: θ = 0.0 (small-angle limit)
        let v = Vec3AF32::new(1.0, 2.0, 0.0);
        let jl = SE2F32::left_jacobian(v);

        let expected_jl = Mat3AF32::from_cols(
            Vec3AF32::new(1.0, 0.0, 0.0),
            Vec3AF32::new(0.0, 1.0, 0.0),
            Vec3AF32::new(p2 / 2.0, -p1 / 2.0, 1.0),
        );

        for col in 0..3 {
            for row in 0..3 {
                assert_relative_eq!(jl.col(col)[row], expected_jl.col(col)[row], epsilon = 1e-5);
            }
        }
    }

    /// f64 reference for `V(θ)·(p1, p2)` (the `exp` translation), the
    /// `V(θ)` entries `(sin θ/θ, (1 − cos θ)/θ)` and the Jacobians' third
    /// column: Taylor series below 1e-2 (truncation < 1e-14), closed form above.
    fn small_angle_reference(t: f64, p1: f64, p2: f64) -> ((f64, f64), (f64, f64), [f64; 4]) {
        let (s, c, u, w) = if t.abs() < 1e-2 {
            let t2 = t * t;
            (
                1.0 - t2 / 6.0 + t2 * t2 / 120.0,
                t * (0.5 - t2 / 24.0 + t2 * t2 / 720.0),
                0.5 - t2 / 24.0 + t2 * t2 / 720.0,
                t * (1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0),
            )
        } else {
            let t2 = t * t;
            (
                t.sin() / t,
                (1.0 - t.cos()) / t,
                (1.0 - t.cos()) / t2,
                (t - t.sin()) / t2,
            )
        };
        (
            (s * p1 - c * p2, c * p1 + s * p2),
            (s, c),
            [
                -p2 * u + p1 * w, // right Jacobian, third column
                p1 * u + p2 * w,
                p2 * u + p1 * w, // left Jacobian, third column
                -p1 * u + p2 * w,
            ],
        )
    }

    /// In f32, `1 − cos θ` cancels to 0 below ~3e-4 rad, so `exp` and `log`
    /// lost the `(1 − cos θ)/θ` entry of `V(θ)` (so did the Jacobians' 2x2
    /// block, from the old `sc` below 1e-6 and cancellation above), and their third
    /// column (θ²-scale numerators over θ²) blew up just above their old 1e-6
    /// limit branch, which itself returned [p2, -p1] instead of [∓p2/2, ±p1/2].
    #[test]
    fn test_small_angles_match_f64_reference() {
        let (p1, p2) = (1.0f64, 2.0f64);
        for theta in [
            0.0f64, 1e-7, -1e-7, 1e-6, 1e-5, -1e-5, 1e-4, 3e-4, 1e-3, -1e-3, 1e-2, 5e-2, 0.099,
        ] {
            let ((tx, ty), (s, c), jac) = small_angle_reference(theta, p1, p2);
            let v = Vec3AF32::new(p1 as f32, p2 as f32, theta as f32);

            let t = SE2F32::exp(v).t;
            assert!(
                (t.x as f64 - tx).abs() < 1e-6 && (t.y as f64 - ty).abs() < 1e-6,
                "exp, theta = {theta:e}: {t:?} vs ({tx}, {ty})"
            );

            // log of a pose whose translation is exact to f32 rounding.
            let pose = SE2F32::new(
                SO2F32::exp(theta as f32),
                Vec2F32::new(tx as f32, ty as f32),
            );
            let l = pose.log();
            assert!(
                (l.x as f64 - p1).abs() < 1e-6 && (l.y as f64 - p2).abs() < 1e-6,
                "log, theta = {theta:e}: {l:?}"
            );

            let jr = SE2F32::right_jacobian(v);
            let jl = SE2F32::left_jacobian(v);
            for (got, want, name) in [
                // 2x2 block: right [[s, c], [-c, s]], left [[s, -c], [c, s]]
                (jr.col(0).x, s, "right [0,0]"),
                (jr.col(0).y, -c, "right [1,0]"),
                (jr.col(1).x, c, "right [0,1]"),
                (jr.col(1).y, s, "right [1,1]"),
                (jl.col(0).x, s, "left [0,0]"),
                (jl.col(0).y, c, "left [1,0]"),
                (jl.col(1).x, -c, "left [0,1]"),
                (jl.col(1).y, s, "left [1,1]"),
                // third column
                (jr.col(2).x, jac[0], "right x"),
                (jr.col(2).y, jac[1], "right y"),
                (jl.col(2).x, jac[2], "left x"),
                (jl.col(2).y, jac[3], "left y"),
            ] {
                assert!(
                    (got as f64 - want).abs() < 1e-6,
                    "{name} Jacobian, theta = {theta:e}: {got} vs {want}"
                );
            }
        }
    }
}
