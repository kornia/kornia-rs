//! Upright two-point solver (UP2P): the absolute pose from two 2D-3D
//! correspondences when the vertical direction is known in both frames, e.g.
//! from an accelerometer.
//!
//! Method: Kukelova, Bujnak and Pajdla, "Closed-form solutions to minimal
//! absolute pose problems with known vertical direction", ACCV 2010.
//!
//! With unit bearings `x_i`, the depths `d_i` satisfy `d_i x_i = R X_i + t`.
//! Subtracting the two equations removes `t`:
//!
//! ```text
//! d_0 x_0 - d_1 x_1 = R (X_0 - X_1)
//! ```
//!
//! `R` keeps vertical components and horizontal lengths, so the vertical part
//! of this equation is linear in the depths and the horizontal part fixes one
//! length. Together they leave one quadratic, hence at most two poses. Each
//! root gives the horizontal direction of `X_0 - X_1` in the camera frame. The
//! rotation maps the frame spanned by the vertical and that direction from
//! world to camera, so it is a rotation for every yaw and takes one vertical
//! exactly onto the other.
//!
//! An error in the measured vertical goes straight into the pose. Treat the
//! result as a hypothesis to score and to refine over all six degrees of
//! freedom, not as a final pose.
//! [`PnPMethod::UP2P`](crate::pnp::PnPMethod::UP2P) does both inside RANSAC,
//! but skips the final refinement with `refit: false` or with fewer than four
//! matches near the best pose.

use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32, Vec3F64, SO3F32};

use super::ops::{
    minimal_pose, orthonormal_frame, pixel_to_bearing, vec2_is_finite, vec3_is_finite,
};
use super::{PnPError, PnPResult};
use crate::pose::{quadratic_roots, ROOT_EPS};

/// Number of correspondences the solver takes.
pub(super) const UP2P_POINTS: usize = 2;
/// Most poses one call returns: the roots of one quadratic.
pub(super) const MAX_UP2P_SOLUTIONS: usize = 2;
/// World points whose connecting line has `sin²` of its angle to the vertical
/// below this lie above each other, which leaves the yaw free.
const VERTICAL_SIN2_TOL: f64 = 1e-12;
/// Two rays whose `sin²` to the horizontal plane add up to less than this are
/// both horizontal up to the `f32` rounding of the pixels and the vertical.
const HORIZONTAL_SIN2_TOL: f64 = 1e-12;

/// The vertical direction that [`solve_up2p_multi`] takes as known.
///
/// Both vectors describe the same physical direction: both up or both down.
/// Only their directions are used, so an accelerometer reading can be passed in
/// m/s², but first rotate it from the IMU frame into the camera frame. At rest it
/// points up, so pair it with the world's up vector: with opposite signs the
/// solver returns no pose or a wrong one, without an error.
#[derive(Debug, Clone, Copy)]
pub struct UP2PParams {
    /// The vertical in the world frame, e.g. `(0, 0, 1)` for a z-up map.
    pub gravity_world: Vec3AF32,
    /// The same direction in the camera frame (x right, y down, z forward).
    pub gravity_camera: Vec3AF32,
}

impl UP2PParams {
    /// Both verticals at unit length, or an error naming the one that has no direction.
    pub(super) fn unit_verticals(&self) -> Result<UnitVerticals, PnPError> {
        Ok(UnitVerticals {
            world: unit_vertical(self.gravity_world, "gravity_world")?,
            camera: unit_vertical(self.gravity_camera, "gravity_camera")?,
        })
    }
}

/// The checked verticals of [`UP2PParams`], at unit length.
#[derive(Debug, Clone, Copy)]
pub(super) struct UnitVerticals {
    world: Vec3F64,
    camera: Vec3F64,
}

/// Solve the upright two-point problem and return every pose with positive
/// depths (at most two).
///
/// The rotation maps **world → camera** and takes `gravity_world` onto
/// `gravity_camera`.
///
/// # Arguments
///
/// * `points_world` - Two points in the world frame.
/// * `points_image` - Their undistorted pixel coordinates.
/// * `k` - Pinhole intrinsics (`fx`, `fy`, `cx`, `cy` are read; skew is ignored).
/// * `params` - The vertical direction in both frames.
///
/// # Returns
///
/// All poses that place the two points in front of the camera. The list is
/// empty when no such pose exists (noisy or mismatched correspondences, or a
/// wrong vertical) and when the two rays do not fix one: they are equal, or both
/// lie within about `1e-6` rad of the horizontal plane through the camera. Pairs
/// slightly off that plane give a pose, but an inaccurate one. So do points
/// almost above each other, whose yaw is poorly fixed; far from the world origin
/// `f32` rounding alone can turn stacked points into such a pair.
///
/// # Errors
///
/// * [`PnPError::MismatchedArrayLengths`] - The slices differ in length.
/// * [`PnPError::InsufficientCorrespondences`] - They do not hold exactly two points.
/// * [`PnPError::InvalidInput`] - A coordinate or `k` is not finite, a focal
///   length is zero, a vertical is zero or not finite, or the world points
///   coincide or lie above each other: the squared sine of the angle between
///   their line and the vertical is at most `1e-12`.
///
/// # Example
///
/// ```
/// use kornia_3d::pnp::up2p::{solve_up2p_multi, UP2PParams};
/// use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
///
/// let k = Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 800.0, 0.0, 640.0, 480.0, 1.0]);
/// // Identity pose: pixels are the pinhole projections of the world points.
/// let world = [Vec3AF32::new(0.0, 0.5, 4.0), Vec3AF32::new(1.0, 0.0, 5.0)];
/// let image = world.map(|p| Vec2F32::new(800.0 * p.x / p.z + 640.0, 800.0 * p.y / p.z + 480.0));
/// let down = Vec3AF32::new(0.0, 1.0, 0.0);
/// let params = UP2PParams { gravity_world: down, gravity_camera: down };
/// let poses = solve_up2p_multi(&world, &image, &k, &params)?;
/// assert!(poses.iter().any(|pose| pose.translation.length() < 1e-4));
/// # Ok::<(), kornia_3d::pnp::PnPError>(())
/// ```
pub fn solve_up2p_multi(
    points_world: &[Vec3AF32],
    points_image: &[Vec2F32],
    k: &Mat3AF32,
    params: &UP2PParams,
) -> Result<Vec<PnPResult>, PnPError> {
    if points_world.len() != points_image.len() {
        return Err(PnPError::MismatchedArrayLengths {
            left_name: "world points",
            left_len: points_world.len(),
            right_name: "image points",
            right_len: points_image.len(),
        });
    }
    let (&[world0, world1], &[image0, image1]) = (points_world, points_image) else {
        return Err(PnPError::InsufficientCorrespondences {
            required: UP2P_POINTS,
            actual: points_world.len(),
        });
    };
    if !(vec3_is_finite(world0)
        && vec3_is_finite(world1)
        && vec2_is_finite(image0)
        && vec2_is_finite(image1))
    {
        return Err(PnPError::InvalidInput(
            "UP2P: the correspondences are not finite".to_string(),
        ));
    }
    if !k.is_finite() || k.x_axis().x == 0.0 || k.y_axis().y == 0.0 {
        return Err(PnPError::InvalidInput(
            "UP2P: the intrinsics are not finite or have a zero focal length".to_string(),
        ));
    }
    let verticals = params.unit_verticals()?;

    let mut poses = Vec::with_capacity(MAX_UP2P_SOLUTIONS);
    up2p_from_bearings(
        [image0, image1].map(pixel_to_bearing(k)),
        [world0, world1].map(Vec3F64::from),
        verticals,
        &mut poses,
    )?;
    for pose in &mut poses {
        pose.rvec = SO3F32::from_matrix(&pose.rotation).log();
    }
    Ok(poses)
}

/// `v` scaled to unit length, or an error naming it when it has no direction.
fn unit_vertical(v: Vec3AF32, name: &str) -> Result<Vec3F64, PnPError> {
    let v = Vec3F64::from(v);
    let length = v.length();
    if length > 0.0 && length.is_finite() {
        Ok(v / length)
    } else {
        Err(PnPError::InvalidInput(format!(
            "UP2P: {name} is zero or not finite"
        )))
    }
}

/// Push onto `out` every pose with `d_i x_i = R X_i + t`, `d_i > 0` and
/// `R up_world = up_camera`, for unit bearings `x` and unit verticals.
///
/// The `rvec` of the poses stays zero: RANSAC needs it only for the pose it returns.
pub(super) fn up2p_from_bearings(
    x: [Vec3F64; 2],
    big_x: [Vec3F64; 2],
    verticals: UnitVerticals,
    out: &mut Vec<PnPResult>,
) -> Result<(), PnPError> {
    let UnitVerticals {
        world: up_world,
        camera: up_camera,
    } = verticals;
    let edge = big_x[0] - big_x[1];
    let rise = edge.dot(up_world);
    let run = edge - rise * up_world;
    let run_sq = run.dot(run);
    let has_yaw = run_sq > VERTICAL_SIN2_TOL * edge.dot(edge);
    if !has_yaw {
        return Err(PnPError::InvalidInput(
            "UP2P: the world points coincide or lie above each other".to_string(),
        ));
    }

    // Vertical part: d0 v0 - d1 v1 = rise, a line of depths (d0, d1). Walk it
    // as `foot + s * dir` from its point closest to the origin. Two horizontal
    // rays (v0 = v1 = 0) leave no such line, and rounding alone would pick one.
    let [v0, v1] = x.map(|ray| ray.dot(up_camera));
    let norm_sq = v0 * v0 + v1 * v1;
    if norm_sq <= HORIZONTAL_SIN2_TOL {
        return Ok(());
    }
    let foot = [rise * v0 / norm_sq, -rise * v1 / norm_sq];
    let norm = norm_sq.sqrt();
    let dir = [v1 / norm, v0 / norm];

    // Horizontal part: |d0 h0 - d1 h1|² = run², a quadratic in s.
    let h0 = x[0] - v0 * up_camera;
    let h1 = x[1] - v1 * up_camera;
    let offset = foot[0] * h0 - foot[1] * h1;
    let slope = dir[0] * h0 - dir[1] * h1;
    let slope_sq = slope.dot(slope);
    if slope_sq <= ROOT_EPS * ROOT_EPS {
        // Equal rays: moving along the line changes no direction.
        return Ok(());
    }
    let inv = 1.0 / slope_sq;
    let (roots, count) = quadratic_roots(
        1.0,
        2.0 * offset.dot(slope) * inv,
        (offset.dot(offset) - run_sq) * inv,
        ROOT_EPS,
    );

    let world_frame_t = orthonormal_frame(up_world, up_world.cross(run)).transpose();
    let centroid = (big_x[0] + big_x[1]) * 0.5;
    for &s in &roots[..count] {
        let d0 = foot[0] + s * dir[0];
        let d1 = foot[1] + s * dir[1];
        // Also false for NaN.
        if !(d0 > 0.0 && d1 > 0.0) {
            continue;
        }
        let normal = up_camera.cross(offset + s * slope);
        let r = orthonormal_frame(up_camera, normal) * world_frame_t;
        let t = (d0 * x[0] + d1 * x[1]) * 0.5 - r * centroid;
        out.extend(minimal_pose(r, t));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
