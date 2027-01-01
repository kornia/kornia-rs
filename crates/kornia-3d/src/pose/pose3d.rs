//! Pose representation utilities.
//!
//! [`Pose3d::yaw`] returns the camera/body heading about world `+Z`, and
//! [`Pose3d::planar`] projects a pose onto the horizontal ground plane (`z = 0`).

use kornia_algebra::{Mat3F64, Mat4F64, QuatF64, Vec3F64, Vec4F64, SE3F64, SO3F64};

// Minimum horizontal X-axis projection before falling back to local +Y at pitch ±pi/2.
const YAW_GIMBAL_LOCK_TOL: f64 = 1e-12;

/// Errors when constructing a [`Pose3d`] from a quaternion and translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Pose3dError {
    /// All four quaternion components are zero.
    #[error("a zero quaternion cannot represent a rotation")]
    ZeroQuaternion,
    /// At least one quaternion component is NaN or infinite.
    #[error("quaternion components must be finite")]
    NonFiniteQuaternion,
    /// At least one translation component is NaN or infinite.
    #[error("translation components must be finite")]
    NonFiniteTranslation,
}

/// A rigid 3D pose that maps points from world frame to camera frame.
///
/// The transform follows:
/// `p_cam = R_cw * p_world + t_cw`.
///
/// # Serialization
///
/// With the `serde` feature, a pose is stored as `translation`, `[x, y, z]`,
/// and `rotation`, a unit quaternion `[x, y, z, w]`, both world to camera:
///
/// ```json
/// {"translation": [1.0, 2.0, 3.0], "rotation": [0.0, 0.0, 0.0, 1.0]}
/// ```
///
/// - Saving returns an error when `rotation` is not a rotation, i.e. when
///   `max |RᵀR - I|` or `|det R - 1|` exceeds `1e-6`, and when a component is
///   not finite. Call [`Pose3d::orthonormalized`] first on a drifted pose.
/// - Loading returns an error when the quaternion norm differs from 1 by more
///   than `1e-3`, and when a component is not finite. A quaternion within that
///   tolerance, e.g. `[0, 0, 0.7071, 0.7071]`, is normalized.
///
/// A round trip is not bit for bit, because the rotation matrix is converted to
/// a quaternion and back. A rigid rotation comes back equal up to `f64`
/// rounding, and one that drifted within the saving tolerance comes back as the
/// nearest rotation. The translation is stored as is, but a text format may
/// parse a number one rounding step off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose3d {
    /// Rotation from world frame to camera frame.
    pub rotation: Mat3F64,
    /// Translation from world frame to camera frame.
    pub translation: Vec3F64,
}

impl Pose3d {
    /// Identity world-to-camera transform.
    pub const IDENTITY: Self = Self {
        rotation: Mat3F64::IDENTITY,
        translation: Vec3F64::ZERO,
    };

    /// Create a pose from rotation and translation.
    pub const fn new(rotation: Mat3F64, translation: Vec3F64) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// Alias constructor from `(R, t)`.
    pub const fn from_rt(rotation: Mat3F64, translation: Vec3F64) -> Self {
        Self::new(rotation, translation)
    }

    /// Convert to `(R, t)`.
    pub fn to_rt(&self) -> (Mat3F64, Vec3F64) {
        (self.rotation, self.translation)
    }

    /// Create a world-to-camera pose from a quaternion and translation.
    ///
    /// # Arguments
    ///
    /// * `q` - World-to-camera rotation in `(x, y, z, w)` order, with scalar part `w`.
    /// * `t` - Translation in the same length units as the world points.
    ///
    /// # Returns
    ///
    /// A pose that rotates points by the normalized `q` and then adds `t` unchanged.
    ///
    /// # Errors
    ///
    /// * [`Pose3dError::ZeroQuaternion`] if all four components of `q` are zero.
    /// * [`Pose3dError::NonFiniteQuaternion`] if any component of `q` is NaN or infinite.
    /// * [`Pose3dError::NonFiniteTranslation`] if any component of `t` is NaN or infinite.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{QuatF64, Vec3F64};
    ///
    /// // A quarter turn about +Z, then a translation.
    /// let q = QuatF64::from_xyzw(0.0, 0.0, 2.0, 2.0);
    /// let pose = Pose3d::from_quat_translation(q, Vec3F64::new(1.0, 2.0, 3.0))?;
    /// let camera = pose.transform_point(&Vec3F64::new(1.0, 0.0, 0.0));
    /// assert!((camera - Vec3F64::new(1.0, 3.0, 3.0)).length() < 1e-12);
    /// # Ok::<(), kornia_3d::pose::Pose3dError>(())
    /// ```
    pub fn from_quat_translation(q: QuatF64, t: Vec3F64) -> Result<Self, Pose3dError> {
        if !q.is_finite() {
            return Err(Pose3dError::NonFiniteQuaternion);
        }
        // Scale before squaring to keep the norm from overflowing or underflowing.
        let components = q.to_array();
        let scale = components.map(f64::abs).into_iter().fold(0.0, f64::max);
        if scale == 0.0 {
            return Err(Pose3dError::ZeroQuaternion);
        }
        if !t.to_array().into_iter().all(f64::is_finite) {
            return Err(Pose3dError::NonFiniteTranslation);
        }
        let unit = QuatF64::from_array(components.map(|v| v / scale)).normalize();
        Ok(Self::from(SE3F64::from_qxyz(unit, t)))
    }

    /// Return a unit quaternion and the unchanged world-to-camera translation.
    ///
    /// # Arguments
    ///
    /// * `self` - World-to-camera pose. [`Self::to_se3`] projects a drifted
    ///   rotation onto the nearest proper rotation.
    ///
    /// # Returns
    ///
    /// `Some((q, t))` with a unit quaternion in `(x, y, z, w)` order and the
    /// original translation in the same length units as the world points.
    /// Either sign of `q` represents the same rotation.
    ///
    /// # Errors
    ///
    /// Returns `None` if the rotation or translation has a non-finite component
    /// or if the rotation projection fails to converge.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// let t = Vec3F64::new(1.0, -2.0, 3.0);
    /// let pose = Pose3d::new(Mat3F64::IDENTITY * 1.001, t);
    /// let (q, translation) = pose.to_quat_translation().ok_or("invalid pose")?;
    /// assert!((q.length() - 1.0).abs() < 1e-12);
    /// assert_eq!(translation, t);
    /// # Ok::<(), &str>(())
    /// ```
    pub fn to_quat_translation(&self) -> Option<(QuatF64, Vec3F64)> {
        self.to_se3().map(|se3| (se3.r.q, se3.t))
    }

    /// Row-major `f32` rotation and `f32` translation, each entry rounded
    /// once; `None` if any is not finite.
    pub(crate) fn rows_f32(&self) -> Option<([f32; 9], [f32; 3])> {
        // column-major [c0.x, c0.y, c0.z, c1.x, ...]; r[3 * i + j] = R[i][j]
        let m = self.rotation.to_cols_array();
        let mut r = [0.0f32; 9];
        for i in 0..3 {
            for j in 0..3 {
                r[3 * i + j] = m[3 * j + i] as f32;
            }
        }
        let tr = self.translation;
        let t = [tr.x as f32, tr.y as f32, tr.z as f32];
        r.iter()
            .chain(t.iter())
            .all(|v| v.is_finite())
            .then_some((r, t))
    }

    /// Inverse transform (camera-to-world).
    ///
    /// Assumes a rigid pose: the rotation is inverted by its transpose, which
    /// equals the inverse only when `RᵀR = I`. A rotation with scale `s`
    /// comes back with scale `s` instead of `1/s`, so a drifted pose composed
    /// with its inverse is not the identity. Call [`Pose3d::orthonormalized`]
    /// first on a pose whose [`Pose3d::rotation_defect`] is not negligible.
    pub fn inverse(&self) -> Self {
        let r_inv = self.rotation.transpose();
        Self {
            rotation: r_inv,
            translation: -(r_inv * self.translation),
        }
    }

    /// Camera centre in the world frame, `C = -Rᵀ t`.
    ///
    /// Equals `self.inverse().translation` bit for bit, so it carries the same
    /// rigid-pose assumption as [`Pose3d::inverse`].
    ///
    /// # Arguments
    ///
    /// None; reads `self`, a world-to-camera pose.
    ///
    /// # Returns
    ///
    /// The position of the camera origin in world coordinates, in the same
    /// units as the pose translation.
    ///
    /// # Errors
    ///
    /// This method is infallible.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// // A camera at world (1, 2, 3) looking along +z.
    /// let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-1.0, -2.0, -3.0));
    /// assert_eq!(pose.camera_centre(), Vec3F64::new(1.0, 2.0, 3.0));
    /// ```
    pub fn camera_centre(&self) -> Vec3F64 {
        self.inverse().translation
    }

    /// Compose two world-to-camera transforms.
    ///
    /// Returns `self ∘ rhs`:
    /// applying `rhs` first, then `self`.
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            rotation: self.rotation * rhs.rotation,
            translation: self.rotation * rhs.translation + self.translation,
        }
    }

    /// Relative transform from `from` to `to`.
    pub fn between(from: &Self, to: &Self) -> Self {
        to.compose(&from.inverse())
    }

    /// Largest absolute entry of `RᵀR - I`, a measure of how far the rotation
    /// is from orthonormal.
    ///
    /// Repeated composition in floating point lets a rotation drift off
    /// `SO(3)`; this reports by how much. It does not check the sign of
    /// `det R`: a reflection is orthonormal and reports `0.0`.
    ///
    /// # Returns
    ///
    /// `0.0` for an exact rotation, about `2ε` for a rotation scaled by
    /// `1 + ε`, and `f64::INFINITY` when the rotation has a non-finite entry.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// let pose = Pose3d::new(Mat3F64::IDENTITY * 1.001, Vec3F64::ZERO);
    /// assert!((pose.rotation_defect() - 2.001e-3).abs() < 1e-12);
    /// ```
    pub fn rotation_defect(&self) -> f64 {
        let residual =
            (self.rotation.transpose() * self.rotation - Mat3F64::IDENTITY).to_cols_array();
        if !residual.iter().all(|v| v.is_finite()) {
            return f64::INFINITY;
        }
        residual.iter().fold(0.0, |acc, v| acc.max(v.abs()))
    }

    /// The pose with its rotation projected back onto `SO(3)`; the
    /// translation is kept.
    ///
    /// The rotation is replaced by the nearest proper rotation in the
    /// Frobenius norm, `U·diag(1, 1, det(U·Vᵀ))·Vᵀ` from the SVD `R = U·Σ·Vᵀ`
    /// (polar projection, [`Mat3F64::nearest_rotation`]). A rigid pose comes
    /// back unchanged up to rounding, `s·R` comes back as `R` for any `s > 0`
    /// that keeps its entries normal (not subnormal), and a reflection comes
    /// back as the nearest rotation.
    ///
    /// # Arguments
    ///
    /// * `self` - The pose to project.
    ///
    /// # Returns
    ///
    /// For a finite rotation, a pose whose [`Pose3d::rotation_defect`] is at
    /// rounding level. A non-finite rotation, or one whose SVD does not
    /// converge, is returned unchanged.
    ///
    /// # Errors
    ///
    /// This method is infallible.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{Vec3F64, SO3F64};
    ///
    /// let r = SO3F64::exp(Vec3F64::new(0.3, -0.2, 0.9)).matrix();
    /// let drifted = Pose3d::new(r * 1.001, Vec3F64::new(1.0, 2.0, 3.0));
    /// let rigid = drifted.orthonormalized();
    /// assert!(rigid.rotation_defect() < 1e-12);
    /// assert_eq!(rigid.translation, drifted.translation);
    /// ```
    pub fn orthonormalized(&self) -> Self {
        match self.rotation.nearest_rotation() {
            Some(rotation) => Self::new(rotation, self.translation),
            None => *self,
        }
    }

    /// Transform a world-frame point into camera frame.
    pub fn transform_point(&self, point_world: &Vec3F64) -> Vec3F64 {
        self.rotation * *point_world + self.translation
    }

    /// Transform a camera-frame point into world frame.
    pub fn untransform_point(&self, point_cam: &Vec3F64) -> Vec3F64 {
        self.inverse().transform_point(point_cam)
    }

    /// Create a pose from a 4x4 homogeneous transformation matrix.
    ///
    /// Extracts the upper-left 3x3 rotation block and upper-right 3x1
    /// translation vector, ignoring the homogeneous bottom row.
    ///
    /// This sits alongside [`SE3F64::from_matrix`]: whereas [`SE3F64`] stores a
    /// unit quaternion rotation through `SO3F64`, [`Pose3d`] copies
    /// `(rotation, translation)` verbatim without quaternion conversion or
    /// orthonormalization.
    ///
    /// # Arguments
    ///
    /// * `m` - 4x4 homogeneous matrix mapping world points into camera frame.
    ///
    /// # Returns
    ///
    /// A [`Pose3d`] with `rotation` and `translation` extracted from `m`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::Mat4F64;
    ///
    /// assert_eq!(Pose3d::from_matrix(&Mat4F64::IDENTITY), Pose3d::IDENTITY);
    /// ```
    pub fn from_matrix(m: &Mat4F64) -> Self {
        let (cx, cy, cz, ct) = (m.x_axis(), m.y_axis(), m.z_axis(), m.w_axis());
        let rotation = Mat3F64::from_cols(
            Vec3F64::new(cx.x, cx.y, cx.z),
            Vec3F64::new(cy.x, cy.y, cy.z),
            Vec3F64::new(cz.x, cz.y, cz.z),
        );
        let translation = Vec3F64::new(ct.x, ct.y, ct.z);
        Self::new(rotation, translation)
    }

    /// Convert to a 4x4 homogeneous transformation matrix.
    ///
    /// Upper-left 3x3 is `self.rotation`, upper-right 3x1 is `self.translation`,
    /// and the bottom row is `[0.0, 0.0, 0.0, 1.0]`. Unlike [`SE3F64::matrix`],
    /// this assembles `self.rotation` directly without quaternion conversion.
    ///
    /// # Returns
    ///
    /// The 4x4 homogeneous matrix representation of `self`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::Mat4F64;
    ///
    /// assert_eq!(Pose3d::IDENTITY.to_matrix(), Mat4F64::IDENTITY);
    /// ```
    pub fn to_matrix(&self) -> Mat4F64 {
        let (rx, ry, rz) = (
            self.rotation.x_axis(),
            self.rotation.y_axis(),
            self.rotation.z_axis(),
        );
        let t = self.translation;
        Mat4F64::from_cols(
            Vec4F64::new(rx.x, rx.y, rx.z, 0.0),
            Vec4F64::new(ry.x, ry.y, ry.z, 0.0),
            Vec4F64::new(rz.x, rz.y, rz.z, 0.0),
            Vec4F64::new(t.x, t.y, t.z, 1.0),
        )
    }

    /// Convert this pose into a rigid [`SE3F64`].
    ///
    /// Projects `self.rotation` onto the nearest proper rotation in `SO(3)` via
    /// [`SO3F64::from_matrix_nearest`] so scaled or drifted matrices still
    /// yield a unit quaternion.
    ///
    /// # Returns
    ///
    /// `Some(se3)` with nearest proper `SO(3)` rotation and `self.translation`, or
    /// `None` if `self.rotation` or `self.translation` has a non-finite entry, or if
    /// the polar-projection SVD does not converge.
    ///
    /// Because projection delegates to [`SO3F64::from_matrix_nearest`] (backed by
    /// `Mat3F64::nearest_rotation`):
    /// - An all-zero `self.rotation` yields `Some(SE3F64::new(SO3F64::IDENTITY, self.translation))`.
    /// - A reflected matrix (`det < 0`) is projected to `Some` of a nearest proper (`det = +1`) rotation (not unique for an exact reflection).
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// let drifted = Pose3d::new(Mat3F64::IDENTITY * 1.05, Vec3F64::new(1.0, 2.0, 3.0));
    /// let se3 = drifted.to_se3().ok_or("non-finite pose")?;
    /// assert!((se3.r.q.length() - 1.0).abs() < 1e-12);
    /// assert_eq!(se3.t, Vec3F64::new(1.0, 2.0, 3.0));
    /// # Ok::<(), &str>(())
    /// ```
    pub fn to_se3(&self) -> Option<SE3F64> {
        if !self.translation.to_array().iter().all(|v| v.is_finite()) {
            return None;
        }
        SO3F64::from_matrix_nearest(&self.rotation).map(|r| SE3F64::new(r, self.translation))
    }

    /// Horizontal `(hx, hy)` heading vector in the world X-Y plane from `r_wc`.
    ///
    /// Falls back to local `+Y` (`(r_wc.y_axis.y, -r_wc.y_axis.x)`) when the
    /// horizontal projection norm of local `+X` falls below `YAW_GIMBAL_LOCK_TOL`
    /// (pitch `±π/2`), fixing roll to zero. For intrinsic ZYX `R_wc = Rz(yaw) * Ry(pitch) * Rx(roll)`
    /// with `roll != 0`, this fallback returns angle `yaw - roll` at pitch `+π/2`
    /// and `yaw + roll` at pitch `-π/2`, jumping by `roll` across `YAW_GIMBAL_LOCK_TOL`.
    /// Returns unnormalized horizontal components `(cos_like, sin_like)`.
    fn planar_heading_xy(r_wc: &Mat3F64) -> (f64, f64) {
        let x_hx = r_wc.x_axis.x;
        let x_hy = r_wc.x_axis.y;
        if x_hx.hypot(x_hy) < YAW_GIMBAL_LOCK_TOL {
            (r_wc.y_axis.y, -r_wc.y_axis.x)
        } else {
            (x_hx, x_hy)
        }
    }

    /// Heading (yaw) angle of the camera/body frame in the world about `+Z`, in `[-π, π]` radians.
    ///
    /// Because `Pose3d` stores the world-to-camera rotation `R_cw`, this extracts the
    /// heading from the camera-to-world rotation `R_wc = R_cwᵀ` via
    /// `atan2(R_wc[1][0], R_wc[0][0])` (= `atan2(R_cw[0][1], R_cw[0][0])`).
    /// For example, a camera rotated `+30°` about world `+Z` (`R_wc = Rz(30°)`) reports `+30°`.
    ///
    /// # Frame Convention
    ///
    /// Treats the local `+X` axis mapped into the world X-Y plane (with world `+Z` up) as
    /// forward heading, matching a REP 103 / ISO 8855 body frame (`+X` forward, `+Z` up).
    /// When using a camera optical frame (`+Z` forward, `+Y` down), convert to a body frame
    /// first if forward camera pointing direction is intended.
    ///
    /// At gimbal lock (pitch `±π/2`, where local `+X` aligns with world `±Z` and horizontal
    /// norm `< YAW_GIMBAL_LOCK_TOL`), roll and yaw share the horizontal plane; falls back to the
    /// local `+Y` axis `atan2(-R_wc[0][1], R_wc[1][1])` (canonicalizing roll to `0`).
    /// For intrinsic ZYX `R_wc = Rz(yaw) * Ry(pitch) * Rx(roll)` with `roll != 0`, this
    /// returns `yaw - roll` at pitch `+π/2` and `yaw + roll` at pitch `-π/2` (wrapped to `[-π, π]`),
    /// jumping by `roll` across `YAW_GIMBAL_LOCK_TOL`. A `NaN` in the active horizontal heading
    /// entries produces `f64::NAN`.
    /// `f64::atan2` returns `-π` when `R_wc[1][0] == -0.0` and `R_wc[0][0] < 0.0`.
    ///
    /// # Returns
    ///
    /// Heading angle in radians about world `+Z` in the closed interval `[-π, π]`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use std::f64::consts::FRAC_PI_2;
    /// use kornia_algebra::{Mat3F64, Vec3F64};
    ///
    /// // Camera turned +90 degrees about world +Z: R_wc = Rz(+pi/2), stored as R_cw = R_wc^T
    /// let r_wc = Mat3F64::from_cols(
    ///     Vec3F64::new(0.0, 1.0, 0.0),
    ///     Vec3F64::new(-1.0, 0.0, 0.0),
    ///     Vec3F64::new(0.0, 0.0, 1.0),
    /// );
    /// let pose = Pose3d::new(r_wc.transpose(), Vec3F64::ZERO);
    /// assert!((pose.yaw() - FRAC_PI_2).abs() < 1e-12);
    /// ```
    pub fn yaw(&self) -> f64 {
        let r_wc = self.rotation.transpose();
        let (hx, hy) = Self::planar_heading_xy(&r_wc);
        hy.atan2(hx)
    }

    /// Project the pose onto the horizontal world ground plane (X-Y plane, `z = 0`).
    ///
    /// Projects in the camera-to-world representation `(R_wc, c)` obtained from
    /// [`Pose3d::inverse`], where `c = -R_cwᵀ t_cw` is the camera center in world coordinates:
    /// sets `c.z = 0.0`, constructs the planar camera-to-world rotation `Rz(yaw)` directly from
    /// the normalized horizontal heading vector (falling back to local `+Y` at pitch `±π/2`),
    /// and inverts back to world-to-camera `(R_cw, t_cw)`.
    ///
    /// This preserves the horizontal camera center `(c.x, c.y)` even when the input pose
    /// has non-zero roll or pitch. This operation is idempotent up to floating-point rounding.
    ///
    /// # Frame Convention
    ///
    /// Like [`Pose3d::yaw`], this treats the local `+X` axis mapped into the world X-Y
    /// plane (with world `+Z` up) as forward heading, matching a REP 103 / ISO 8855
    /// body frame (`+X` forward, `+Z` up). When using a camera optical frame (`+Z`
    /// forward, `+Y` down), convert to a body frame first if keeping the horizontal
    /// camera pointing direction is intended.
    ///
    /// # Preconditions
    ///
    /// Assumes `self` is a rigid pose (`RᵀR = I`, `det R = 1`) so that `c = -Rᵀt` holds;
    /// call [`Pose3d::orthonormalized`] first if the rotation has drifted.
    /// Non-finite active horizontal heading components or camera center `(c.x, c.y)` yield
    /// a non-finite result (whereas `c.z` and `R_wc`'s `z` column are overwritten); a
    /// degenerate zero rotation matrix falls back to identity rotation with `t_cw = 0`. At
    /// gimbal lock with `roll != 0`, the planar heading follows [`Pose3d::yaw`] (`yaw - roll`
    /// at pitch `+π/2`, `yaw + roll` at `-π/2`).
    ///
    /// # Returns
    ///
    /// A new projected [`Pose3d`] with zero roll/pitch and world camera height `c.z = 0.0`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::pose::Pose3d;
    /// use kornia_algebra::{Vec3F64, SO3F64};
    ///
    /// // Camera at world center (1, 2, 5) with roll = 0.3 rad
    /// let r_cw = SO3F64::exp(Vec3F64::new(0.3, 0.0, 0.0)).matrix();
    /// let center_world = Vec3F64::new(1.0, 2.0, 5.0);
    /// let pose = Pose3d::new(r_cw, -(r_cw * center_world));
    ///
    /// let planar = pose.planar();
    /// let c_planar = planar.inverse().translation;
    /// assert!((c_planar - Vec3F64::new(1.0, 2.0, 0.0)).length() < 1e-14);
    /// assert!((planar.yaw() - pose.yaw()).abs() < 1e-14);
    /// ```
    pub fn planar(&self) -> Self {
        let wc = self.inverse();
        let c_planar = Vec3F64::new(wc.translation.x, wc.translation.y, 0.0);
        let (hx, hy) = Self::planar_heading_xy(&wc.rotation);
        let norm = hx.hypot(hy);
        let (cos_y, sin_y) = if norm == 0.0 {
            (1.0, 0.0)
        } else {
            (hx / norm, hy / norm)
        };
        let r_wc_planar = Mat3F64::from_cols(
            Vec3F64::new(cos_y, sin_y, 0.0),
            Vec3F64::new(-sin_y, cos_y, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        );
        Self::new(r_wc_planar, c_planar).inverse()
    }
}

impl From<SE3F64> for Pose3d {
    /// Convert from [`SE3F64`] to [`Pose3d`].
    #[inline]
    fn from(se3: SE3F64) -> Self {
        Self::new(se3.r.matrix(), se3.t)
    }
}

impl From<Pose3d> for Mat4F64 {
    /// Convert from [`Pose3d`] to a homogeneous 4x4 [`Mat4F64`].
    #[inline]
    fn from(pose: Pose3d) -> Self {
        pose.to_matrix()
    }
}

impl Default for Pose3d {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl std::ops::Mul<Vec3F64> for Pose3d {
    type Output = Vec3F64;

    fn mul(self, rhs: Vec3F64) -> Self::Output {
        self.transform_point(&rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::{Pose3d, Pose3dError};
    use kornia_algebra::{Mat3F64, QuatF64, Vec3F64, SO3F64};
    use std::f64::consts::{FRAC_PI_2, PI};

    #[test]
    fn test_identity() {
        let pose = Pose3d::IDENTITY;
        let point = Vec3F64::new(1.0, 2.0, 3.0);
        assert_eq!(pose.transform_point(&point), point);
    }

    #[test]
    fn camera_centre_inverts_the_world_to_camera_translation() {
        let rotation = SO3F64::exp(Vec3F64::new(0.3, -0.2, 0.9)).matrix();
        let centre = Vec3F64::new(4.0, -1.5, 12.0);
        let pose = Pose3d::new(rotation, -(rotation * centre));
        assert!((pose.camera_centre() - centre).length() < 1e-12);
    }

    #[test]
    fn test_inverse_roundtrip() {
        let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1.0, -2.0, 0.5));
        let inv = pose.inverse();
        let point = Vec3F64::new(0.5, 0.25, 5.0);
        let cam = pose.transform_point(&point);
        let world = inv.transform_point(&cam);
        assert!((world - point).length() < 1e-10);
    }

    fn rotation() -> Mat3F64 {
        SO3F64::exp(Vec3F64::new(0.3, -0.2, 0.9)).matrix()
    }

    #[test]
    fn test_rotation_defect() {
        assert_eq!(Pose3d::IDENTITY.rotation_defect(), 0.0);
        let pose = Pose3d::new(rotation(), Vec3F64::ZERO);
        assert!(pose.rotation_defect() < 1e-14);
        // A reflection is orthonormal: the defect does not see `det R = -1`.
        let mirror = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
        assert_eq!(Pose3d::new(mirror, Vec3F64::ZERO).rotation_defect(), 0.0);
        // (1.001)^2 - 1 on the diagonal of RᵀR.
        let scaled = Pose3d::new(rotation() * 1.001, Vec3F64::ZERO).rotation_defect();
        assert!((scaled - 2.001e-3).abs() < 1e-9, "{scaled}");
        let mut broken = pose;
        broken.rotation.x_axis.x = f64::NAN;
        assert_eq!(broken.rotation_defect(), f64::INFINITY);
    }

    #[test]
    fn test_orthonormalized_restores_a_scaled_rotation() {
        let t = Vec3F64::new(4.0, -1.5, 12.0);
        for scale in [0.999, 1.001, 1.0 + 1e-7, 1e100, 1e300, 1e-300] {
            let pose = Pose3d::new(rotation() * scale, t).orthonormalized();
            assert!(pose.rotation_defect() < 1e-12, "scale {scale}");
            assert_eq!(pose.translation, t);
            let angle = SO3F64::from_matrix(&(rotation().transpose() * pose.rotation))
                .log()
                .length();
            assert!(angle < 1e-12, "scale {scale}: {angle}");
        }
    }

    #[test]
    fn test_orthonormalized_maps_a_reflection_to_a_rotation() {
        let mirror = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
        let pose = Pose3d::new(rotation() * mirror, Vec3F64::ZERO).orthonormalized();
        assert!(pose.rotation_defect() < 1e-12);
        assert!((pose.rotation.determinant() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_orthonormalized_passes_a_non_finite_rotation_through() {
        let mut pose = Pose3d::new(rotation(), Vec3F64::ZERO);
        pose.rotation.x_axis.x = f64::NAN;
        assert_eq!(pose.orthonormalized().rotation_defect(), f64::INFINITY);
    }

    /// The result is the nearest rotation, so `Rᵀ·M` is symmetric. Before #1284,
    /// `svd3_f64` left it asymmetric by about 2e-5 on this matrix.
    #[test]
    fn test_orthonormalized_is_the_nearest_rotation() {
        let m = Mat3F64::from_cols_array(&[-0.2, 0.6, -0.6, -0.3, 0.6, -0.3, 0.0, 0.9, -0.8]);
        let rotation = Pose3d::new(m, Vec3F64::ZERO).orthonormalized().rotation;
        let p = rotation.transpose() * m;
        assert!(
            p.abs_diff_eq(p.transpose().0, 1e-12),
            "Rᵀ·M not symmetric: {p:?}"
        );
    }

    #[test]
    fn test_orthonormalized_keeps_a_rigid_pose() {
        let pose = Pose3d::new(rotation(), Vec3F64::new(4.0, -1.5, 12.0));
        let rigid = pose.orthonormalized();
        assert_eq!(rigid.translation, pose.translation);
        for (a, b) in rigid
            .rotation
            .to_cols_array()
            .iter()
            .zip(pose.rotation.to_cols_array())
        {
            assert!((a - b).abs() <= 1e-14, "{a} vs {b}");
        }
    }

    #[test]
    fn test_inverse_of_a_scaled_pose_is_not_its_inverse() {
        // Documents the rigid assumption of `inverse`: the scale survives the
        // transpose, so pose ∘ pose⁻¹ carries scale² until orthonormalized.
        let pose = Pose3d::new(rotation() * 1.001, Vec3F64::new(1.0, 2.0, 3.0));
        assert!(pose.compose(&pose.inverse()).rotation_defect() > 1e-3);
        let rigid = pose.orthonormalized();
        assert!(rigid.compose(&rigid.inverse()).rotation_defect() < 1e-12);
    }

    #[test]
    fn test_between_matches_delta_formula() {
        let prev = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1.0, 0.0, 0.0));
        let next = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1.5, -0.5, 0.2));
        let delta = Pose3d::between(&prev, &next);
        let recomposed = delta.compose(&prev);
        assert!((recomposed.translation - next.translation).length() < 1e-10);
        assert_eq!(recomposed.rotation, next.rotation);
    }

    #[test]
    fn test_matrix_roundtrip_and_bottom_row() {
        let pose = Pose3d::new(rotation(), Vec3F64::new(1.5, -2.25, 4.0));
        let m: super::Mat4F64 = pose.into();
        assert_eq!(m, pose.to_matrix());
        assert_eq!(Pose3d::from_matrix(&m), pose);

        // Bottom row must be ignored when reading from a Mat4F64.
        let (cx, cy, cz, ct) = (m.x_axis(), m.y_axis(), m.z_axis(), m.w_axis());
        let dirty = super::Mat4F64::from_cols(
            super::Vec4F64::new(cx.x, cx.y, cx.z, 0.1),
            super::Vec4F64::new(cy.x, cy.y, cy.z, -0.2),
            super::Vec4F64::new(cz.x, cz.y, cz.z, 0.3),
            super::Vec4F64::new(ct.x, ct.y, ct.z, 2.5),
        );
        assert_eq!(Pose3d::from_matrix(&dirty), pose);

        // Non-orthonormal / scaled rotations survive verbatim unlike SE3F64::from_matrix.
        let scaled = Pose3d::new(rotation() * 1.5, Vec3F64::new(-0.5, 2.0, 3.5));
        assert_eq!(Pose3d::from_matrix(&scaled.to_matrix()), scaled);
    }

    #[test]
    fn quat_translation_preserves_world_to_camera_for_both_signs_and_scales(
    ) -> Result<(), Pose3dError> {
        let t = Vec3F64::new(1.0, -2.0, 3.0);
        let world = Vec3F64::new(2.0, 3.0, 5.0);
        // (1, 1, 1, 1) normalized cycles the axes: (x, y, z) -> (z, x, y).
        for scale in [0.5, -0.5, 3.0, -3.0, f64::from_bits(1), f64::MAX] {
            let pose = Pose3d::from_quat_translation(QuatF64::from_array([scale; 4]), t)?;
            assert!((pose.transform_point(&world) - Vec3F64::new(6.0, 0.0, 6.0)).length() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn quat_translation_roundtrip_projects_drift() -> Result<(), Pose3dError> {
        let t = Vec3F64::new(-2.0, 0.5, 7.25);
        for scale in [1.0, 1.001] {
            let pose = Pose3d::new(rotation() * scale, t);
            let (q, translation) = pose.to_quat_translation().unwrap();
            assert!((q.length() - 1.0).abs() < 1e-12);
            let back = Pose3d::from_quat_translation(q, translation)?;
            assert!(back.rotation.abs_diff_eq(rotation().0, 1e-12));
            assert_eq!(back.translation, t);
        }
        Ok(())
    }

    #[test]
    fn from_quat_translation_rejects_invalid_inputs() {
        let zero = QuatF64::from_array([0.0; 4]);
        assert_eq!(
            Pose3d::from_quat_translation(zero, Vec3F64::ZERO),
            Err(Pose3dError::ZeroQuaternion)
        );
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let q = QuatF64::from_xyzw(bad, 0.0, 0.0, 1.0);
            assert_eq!(
                Pose3d::from_quat_translation(q, Vec3F64::ZERO),
                Err(Pose3dError::NonFiniteQuaternion)
            );
            let t = Vec3F64::new(0.0, bad, 0.0);
            assert_eq!(
                Pose3d::from_quat_translation(QuatF64::IDENTITY, t),
                Err(Pose3dError::NonFiniteTranslation)
            );
        }
    }

    #[test]
    fn to_quat_translation_rejects_non_finite_poses() {
        let pose = Pose3d::new(Mat3F64::from_cols_array(&[f64::NAN; 9]), Vec3F64::ZERO);
        assert!(pose.to_quat_translation().is_none());
        let pose = Pose3d::new(rotation(), Vec3F64::new(0.0, f64::INFINITY, 0.0));
        assert!(pose.to_quat_translation().is_none());
    }

    #[test]
    fn test_se3_roundtrip_projection_and_non_finite() {
        let t = Vec3F64::new(-2.0, 0.5, 7.25);
        let pose = Pose3d::new(rotation(), t);
        let se3 = pose.to_se3().unwrap();
        assert!((se3.r.q.length() - 1.0).abs() < 1e-12);
        assert_eq!(se3.t, t);
        let back = Pose3d::from(se3);
        assert!(back.rotation.abs_diff_eq(pose.rotation.0, 1e-12));
        assert_eq!(back.translation, t);

        // Drifted scale, reflection, and the matrix `svd3_f64` projected asymmetrically before #1284 all project via #1411.
        let scaled_proj = Pose3d::new(rotation() * 1.05, t).to_se3().unwrap();
        assert!((scaled_proj.r.q.length() - 1.0).abs() < 1e-12);
        assert!((scaled_proj.r.matrix().determinant() - 1.0).abs() < 1e-12);
        assert!(scaled_proj.r.matrix().abs_diff_eq(rotation().0, 1e-12));
        assert_eq!(scaled_proj.t, t);

        let mirror = Mat3F64::from_diagonal(Vec3F64::new(1.0, 1.0, -1.0));
        let asym = Mat3F64::from_cols_array(&[-0.2, 0.6, -0.6, -0.3, 0.6, -0.3, 0.0, 0.9, -0.8]);
        for m in [rotation() * mirror, asym] {
            let proj = Pose3d::new(m, t).to_se3().unwrap();
            assert!((proj.r.q.length() - 1.0).abs() < 1e-12);
            assert!((proj.r.matrix().determinant() - 1.0).abs() < 1e-12);
            assert_eq!(proj.t, t);
        }

        // Zero rotation inherits `Mat3F64::nearest_rotation` fallback to `IDENTITY`.
        let zero_proj = Pose3d::new(Mat3F64::ZERO, t).to_se3().unwrap();
        assert_eq!(zero_proj.r.matrix(), Mat3F64::IDENTITY);
        assert_eq!(zero_proj.t, t);

        // Non-finite rotation or translation must return None instead of silent NaN.
        let mut bad_r = pose;
        bad_r.rotation.x_axis.x = f64::NAN;
        assert!(bad_r.to_se3().is_none());

        let mut bad_t = pose;
        bad_t.translation.z = f64::INFINITY;
        assert!(bad_t.to_se3().is_none());
    }

    #[test]
    fn test_yaw_ground_truth() {
        // Identity has zero yaw
        assert_eq!(Pose3d::IDENTITY.yaw(), 0.0);

        // Camera turned +30 degrees in world (R_wc = Rz(30°)) stores R_cw = R_wc^T
        let yaw_30 = PI / 6.0;
        let r_wc_30 = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw_30)).matrix();
        let p_30 = Pose3d::new(r_wc_30.transpose(), Vec3F64::ZERO);
        assert!((p_30.yaw() - yaw_30).abs() < 1e-14);

        // Camera turned +90 degrees in world
        let r_wc_90 = SO3F64::exp(Vec3F64::new(0.0, 0.0, FRAC_PI_2)).matrix();
        let p_90 = Pose3d::new(r_wc_90.transpose(), Vec3F64::ZERO);
        assert!((p_90.yaw() - FRAC_PI_2).abs() < 1e-14);

        // Camera turned -90 degrees in world
        let r_wc_neg_90 = SO3F64::exp(Vec3F64::new(0.0, 0.0, -FRAC_PI_2)).matrix();
        let p_neg_90 = Pose3d::new(r_wc_neg_90.transpose(), Vec3F64::ZERO);
        assert!((p_neg_90.yaw() - (-FRAC_PI_2)).abs() < 1e-14);

        // Yaw +/-180 degrees (including -0.0 boundary yielding -pi in [-pi, pi])
        let r_wc_180 = SO3F64::exp(Vec3F64::new(0.0, 0.0, PI)).matrix();
        let p_180 = Pose3d::new(r_wc_180.transpose(), Vec3F64::ZERO);
        assert!((p_180.yaw().abs() - PI).abs() < 1e-14);

        let r_wc_neg_pi = Mat3F64::from_cols(
            Vec3F64::new(-1.0, -0.0, 0.0),
            Vec3F64::new(0.0, -1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        );
        let p_neg_pi = Pose3d::new(r_wc_neg_pi.transpose(), Vec3F64::ZERO);
        assert_eq!(p_neg_pi.yaw(), -PI);
    }

    #[test]
    fn test_yaw_with_roll_and_pitch() {
        let yaw_expected = 0.75;
        let r_z = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw_expected)).matrix();
        let r_y = SO3F64::exp(Vec3F64::new(0.0, 0.2, 0.0)).matrix();
        let r_x = SO3F64::exp(Vec3F64::new(-0.3, 0.0, 0.0)).matrix();
        let r_wc = r_z * r_y * r_x;

        let pose = Pose3d::new(r_wc.transpose(), Vec3F64::ZERO);
        assert!((pose.yaw() - yaw_expected).abs() < 1e-14);
    }

    #[test]
    fn test_yaw_gimbal_lock() {
        let yaw_expected = 0.75;
        let r_z = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw_expected)).matrix();

        for pitch in [FRAC_PI_2, -FRAC_PI_2] {
            let r_y = SO3F64::exp(Vec3F64::new(0.0, pitch, 0.0)).matrix();
            let mut r_wc = r_z * r_y;
            r_wc.x_axis.x = 1e-17;
            r_wc.x_axis.y = -2e-17;
            let pose = Pose3d::new(r_wc.transpose(), Vec3F64::ZERO);
            assert!((pose.yaw() - yaw_expected).abs() < 1e-12);
        }

        // Non-zero roll at gimbal lock canonicalizes roll to 0: yaw - roll at +pi/2, yaw + roll at -pi/2.
        let roll = 0.4;
        let r_x = SO3F64::exp(Vec3F64::new(roll, 0.0, 0.0)).matrix();
        for (pitch, expected) in [
            (FRAC_PI_2, yaw_expected - roll),
            (-FRAC_PI_2, yaw_expected + roll),
        ] {
            let r_y = SO3F64::exp(Vec3F64::new(0.0, pitch, 0.0)).matrix();
            let r_wc = r_z * r_y * r_x;
            let pose = Pose3d::new(r_wc.transpose(), Vec3F64::ZERO);
            assert!((pose.yaw() - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_planar_projection() {
        let r_cw_roll = SO3F64::exp(Vec3F64::new(0.3, 0.0, 0.0)).matrix();
        let center_roll = Vec3F64::new(1.0, 2.0, 5.0);
        let pose_roll = Pose3d::new(r_cw_roll, -(r_cw_roll * center_roll));
        let planar_roll = pose_roll.planar();
        let c_roll_planar = planar_roll.inverse().translation;
        assert!((c_roll_planar - Vec3F64::new(1.0, 2.0, 0.0)).length() < 1e-14);
        assert!((planar_roll.rotation.determinant() - 1.0).abs() < 1e-14);

        for yaw in [0.9, -2.1, 0.7, FRAC_PI_2] {
            let r_z = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw)).matrix();
            let r_y = SO3F64::exp(Vec3F64::new(0.0, 0.25, 0.0)).matrix();
            let r_x = SO3F64::exp(Vec3F64::new(-0.35, 0.0, 0.0)).matrix();
            let r_wc = r_z * r_y * r_x;
            let center = Vec3F64::new(10.0, -20.0, 30.0);
            let pose = Pose3d::new(r_wc, center).inverse();
            let planar = pose.planar();

            let c_planar = planar.inverse().translation;
            assert!((c_planar.x - center.x).abs() < 1e-13);
            assert!((c_planar.y - center.y).abs() < 1e-13);
            assert!(c_planar.z.abs() < 1e-14);

            assert!((planar.yaw() - pose.yaw()).abs() < 1e-14);

            let r = planar.rotation;
            assert_eq!(r.x_axis.z, 0.0);
            assert_eq!(r.y_axis.z, 0.0);
            assert_eq!(r.z_axis.x, 0.0);
            assert_eq!(r.z_axis.y, 0.0);
            assert_eq!(r.z_axis.z, 1.0);
            assert!(planar.rotation_defect() < 1e-14);

            let idempotent = planar.planar();
            assert!((idempotent.translation - planar.translation).length() < 1e-14);
            for (a, b) in idempotent
                .rotation
                .to_cols_array()
                .iter()
                .zip(planar.rotation.to_cols_array())
            {
                assert!((a - b).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn test_planar_gimbal_lock() {
        let yaw_expected = 0.75;
        let center = Vec3F64::new(1.0, 2.0, 5.0);
        for pitch in [FRAC_PI_2, -FRAC_PI_2] {
            let r_wc = SO3F64::exp(Vec3F64::new(0.0, 0.0, yaw_expected)).matrix()
                * SO3F64::exp(Vec3F64::new(0.0, pitch, 0.0)).matrix();
            let pose = Pose3d::new(r_wc, center).inverse();

            let planar = pose.planar();
            assert!((planar.yaw() - yaw_expected).abs() < 1e-12);
            assert!((planar.inverse().translation - Vec3F64::new(1.0, 2.0, 0.0)).length() < 1e-12);
        }

        let zero_rot = Pose3d::new(Mat3F64::ZERO, Vec3F64::new(1.0, 2.0, 5.0)).planar();
        assert_eq!(zero_rot.rotation, Mat3F64::IDENTITY);
        assert_eq!(zero_rot.translation, Vec3F64::ZERO);
    }
}
