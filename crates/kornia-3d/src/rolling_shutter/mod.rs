//! Rolling-shutter cameras: when each image row was captured, and pose from
//! images whose rows were captured at different times.
//!
//! A rolling shutter reads the image one row at a time, so on a moving camera
//! every row has its own pose. At 1 rad/s and 30 ms of readout, the middle and
//! the edge rows are 0.86° apart.
//!
//! [`Readout`] gives the time of a row. The motion comes from the caller as a
//! function of time: the camera's orientation in any fixed frame, from a gyro
//! or odometry. From a pose source, such as
//! [`constant_velocity`](crate::lidar::constant_velocity), pass its rotation:
//! `|t| pose_at(t).r`. It is the convention of
//! [`Scan::deskew`](crate::lidar::Scan::deskew). IMU
//! samples, their bias and the IMU-to-camera rotation stay with the caller.
//! All times are seconds from one origin; keep it near the data, since an
//! `f64` counted from 1970 resolves 0.2 µs.
//!
//! With the rotation known, [`derotate_normalized`] moves the matches of a
//! frame to one time, and any global-shutter solver takes them from there:
//!
//! ```
//! use kornia_3d::camera::{CameraModel, PinholeCamera};
//! use kornia_3d::pnp::{solve_pnp_ransac_normalized, PnPMethod, RansacParams};
//! use kornia_3d::rolling_shutter::{derotate_normalized, Readout};
//! use kornia_algebra::{SO3F64, Vec2F32, Vec2F64, Vec3AF32, Vec3F64};
//!
//! let camera = PinholeCamera { fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0, ..PinholeCamera::IDENTITY };
//! // 480 rows in 24 ms, stamped at the first row; solve for the middle row.
//! let readout = Readout::new(50e-6);
//! let t_stamp = 1.0;
//! let t_ref = readout.time_at(t_stamp, 239.5);
//! // The camera pans at 1 rad/s.
//! let rotation_at = |t: f64| SO3F64::exp(Vec3F64::new(0.0, 1.0, 0.0) * t);
//!
//! // Points of a map, and the pixels the moving camera saw them at.
//! let world = [
//!     [-1.0, -0.8, 4.0], [0.9, -0.7, 5.0], [0.1, 0.9, 4.5],
//!     [-0.8, 0.6, 6.0], [1.0, 0.2, 4.2], [-0.2, -0.3, 5.5],
//! ];
//! # let pixels = world.map(|p| {
//! #     let mut row = 239.5;
//! #     for _ in 0..30 {
//! #         let turn = rotation_at(readout.time_at(t_stamp, row)).inverse() * rotation_at(t_ref);
//! #         row = camera.project(&(turn * Vec3F64::from_array(p))).unwrap().y;
//! #     }
//! #     let turn = rotation_at(readout.time_at(t_stamp, row)).inverse() * rotation_at(t_ref);
//! #     camera.project(&(turn * Vec3F64::from_array(p))).unwrap()
//! # });
//! let mut points = Vec::new();
//! let mut times = Vec::new();
//! for pixel in &pixels {
//!     let ray = camera.unproject(pixel).filter(|ray| ray.z > 0.0).ok_or("no ray ahead")?;
//!     points.push(Vec2F32::new((ray.x / ray.z) as f32, (ray.y / ray.z) as f32));
//!     times.push(readout.time_at(t_stamp, pixel.y)); // the raw image row
//! }
//! let mut derotated = vec![Vec2F32::ZERO; points.len()];
//! derotate_normalized(&points, &times, t_ref, rotation_at, &mut derotated)?;
//!
//! let world = world.map(|p| Vec3AF32::from_array(p.map(|x| x as f32)));
//! let fit = solve_pnp_ransac_normalized(
//!     &world, &derotated, PnPMethod::P3P, &RansacParams::DEFAULT_NORMALIZED,
//! )?;
//! assert!(fit.pose.translation.length() < 1e-4); // the world is the camera frame at `t_ref`
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use kornia_algebra::{Vec2F32, Vec3F64, SE3F64, SO3F64};

use crate::lidar::motion_to;

#[cfg(test)]
mod tests;
mod velocity;

pub use velocity::{refine_pose_velocity, PoseVelocity};

/// Errors of the rolling-shutter functions.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum RollingShutterError {
    /// A slice does not have one entry per match.
    #[error("{name} has {got} entries for {expected} matches")]
    LengthMismatch {
        /// Name of the slice.
        name: &'static str,
        /// Number of matches.
        expected: usize,
        /// Number of entries given.
        got: usize,
    },
}

/// `Err` unless the slice `name` has one entry per match.
fn check_len(name: &'static str, got: usize, expected: usize) -> Result<(), RollingShutterError> {
    if got == expected {
        Ok(())
    } else {
        Err(RollingShutterError::LengthMismatch {
            name,
            expected,
            got,
        })
    }
}

/// Row timing of a rolling-shutter camera:
/// `t(row) = t_stamp + clock_offset + (row − stamp_row) · line_delay`.
///
/// `row` is a row of the raw image, as the sensor delivered it: neither
/// undistorted nor rectified. Rows are captured at the middle of their
/// exposure if the stamp refers to the middle of an exposure, which is the time
/// geometry needs.
///
/// If the image was changed after the readout, change the readout with it:
///
/// | change of the image | `line_delay` | `stamp_row` |
/// |---|---|---|
/// | flip of its rows, or rotation by 180° | negated | `height - 1 - stamp_row` |
/// | height scaled by `s` | divided by `s` | `s * (stamp_row + 0.5) - 0.5` |
/// | crop of the first `n` rows | the same | `stamp_row - n` |
///
/// In an image rotated by 90° the rows of the sensor are columns, so pass the
/// column as `row`. Rotated clockwise, the first row is the last column: change
/// the readout as for a flip. Rotated counterclockwise, it stays as it is.
///
/// The model of the row times is that of Oth et al., "Rolling Shutter Camera
/// Calibration", CVPR 2013, which also estimates `line_delay` from images.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Readout {
    /// Time from one row to the next, seconds: the readout time of the frame
    /// over its rows. 0 for a global shutter, negative if the last row is read
    /// first.
    pub line_delay: f64,
    /// Row the image stamp refers to: 0 if the driver stamps the first row,
    /// `(height − 1) / 2` if it stamps the middle one. May lie outside the image.
    pub stamp_row: f64,
    /// Added to the image stamp to get the time on the clock of the motion,
    /// seconds.
    pub clock_offset: f64,
}

impl Readout {
    /// A camera that takes `line_delay` seconds per row and stamps its images
    /// at row 0, on the clock of the motion.
    ///
    /// # Arguments
    ///
    /// * `line_delay` - Time from one row to the next, seconds.
    ///
    /// # Returns
    ///
    /// The readout, with `stamp_row` and `clock_offset` 0.
    pub const fn new(line_delay: f64) -> Self {
        Self {
            line_delay,
            stamp_row: 0.0,
            clock_offset: 0.0,
        }
    }

    /// Sets the row the image stamp refers to.
    pub const fn with_stamp_row(self, stamp_row: f64) -> Self {
        Self { stamp_row, ..self }
    }

    /// Sets the offset from the image clock to the clock of the motion, seconds.
    pub const fn with_clock_offset(self, clock_offset: f64) -> Self {
        Self {
            clock_offset,
            ..self
        }
    }

    /// Capture time of a row, on the clock of the motion.
    ///
    /// # Arguments
    ///
    /// * `t_stamp` - Stamp of the image, seconds.
    /// * `row` - Row of the raw image, usually the sub-pixel `y` of a feature.
    ///   Rows outside the image extrapolate.
    ///
    /// # Returns
    ///
    /// The time of the row, seconds.
    ///
    /// ```
    /// use kornia_3d::rolling_shutter::Readout;
    ///
    /// // 1024 rows of 30 µs, stamped at the middle row.
    /// let readout = Readout::new(30e-6).with_stamp_row(511.5);
    /// assert_eq!(readout.time_at(2.0, 511.5), 2.0);
    /// assert!((readout.time_at(2.0, 0.0) - 1.984655).abs() < 1e-12);
    /// ```
    pub fn time_at(&self, t_stamp: f64, row: f64) -> f64 {
        t_stamp + self.clock_offset + (row - self.stamp_row) * self.line_delay
    }
}

/// Moves image points captured at different times to where the camera would
/// have seen them at `t_ref`, for a camera that only rotates.
///
/// The bearing `b = (x, y, 1)` of point `i` becomes
/// `rotation_at(t_ref)⁻¹ · rotation_at(times[i]) · b`, scaled back to `z = 1`:
/// [`Scan::deskew`](crate::lidar::Scan::deskew) for directions. Rotation moves
/// a point by the same angle at any depth, so no 3D points are needed. What the
/// translation of the camera during the readout adds stays in the points.
///
/// The output is what
/// [`solve_pnp_ransac_normalized`](crate::pnp::solve_pnp_ransac_normalized)
/// takes; the pose it returns is the pose at `t_ref`. A point captured at
/// `t_ref` is copied bit for bit, so for a global shutter (`line_delay` 0) and
/// `t_ref` the time of the frame, the output is the input.
///
/// # Arguments
///
/// * `normalized_image` - Undistorted points on the `z = 1` plane,
///   `(x/z, y/z)` of the ray [`CameraModel::unproject`] returns. Leave out rays
///   with `z <= 0`, which fisheye models return past 90° from the optical axis:
///   that quotient is the point opposite to them.
/// * `times` - Capture time of each point, from the row it was seen at in the
///   raw image ([`Readout::time_at`]).
/// * `t_ref` - Time to move the points to, usually the time of the middle row.
/// * `rotation_at` - Orientation of the camera at a time, in any fixed frame
///   (it maps camera to fixed frame). Called once for `t_ref` and at most once
///   per point.
/// * `derotated` - Output, one entry per point. An entry is NaN if its point
///   turns out of the half space ahead of the camera, or if a time or a
///   rotation is not finite and the point was not captured at `t_ref`; the PnP
///   RANSACs skip such points.
///
/// # Errors
///
/// [`RollingShutterError::LengthMismatch`] if `times` or `derotated` does not
/// have one entry per point. `derotated` is then left as it was.
///
/// # Example
///
/// ```
/// use kornia_3d::rolling_shutter::derotate_normalized;
/// use kornia_algebra::{SO3F64, Vec2F32, Vec3F64};
/// use std::f64::consts::FRAC_PI_2;
///
/// // Between t = 0 and t = 1 the camera rolls by −90°, so what was to the
/// // right at t = 0 is below at t = 1.
/// let rotation_at = |t: f64| SO3F64::exp(Vec3F64::new(0.0, 0.0, -FRAC_PI_2 * t));
/// let mut at_ref = [Vec2F32::ZERO];
/// derotate_normalized(&[Vec2F32::new(1.0, 0.0)], &[0.0], 1.0, rotation_at, &mut at_ref)?;
/// assert!(at_ref[0].x.abs() < 1e-6 && (at_ref[0].y - 1.0).abs() < 1e-6);
/// # Ok::<(), kornia_3d::rolling_shutter::RollingShutterError>(())
/// ```
///
/// [`CameraModel::unproject`]: crate::camera::CameraModel::unproject
pub fn derotate_normalized<F>(
    normalized_image: &[Vec2F32],
    times: &[f64],
    t_ref: f64,
    rotation_at: F,
    derotated: &mut [Vec2F32],
) -> Result<(), RollingShutterError>
where
    F: Fn(f64) -> SO3F64,
{
    check_len("times", times.len(), normalized_image.len())?;
    check_len("derotated", derotated.len(), normalized_image.len())?;
    let to_ref = motion_to(t_ref, |t| SE3F64::new(rotation_at(t), Vec3F64::ZERO));
    let nan = Vec2F32::new(f32::NAN, f32::NAN);
    for ((p, &t), out) in normalized_image.iter().zip(times).zip(derotated) {
        *out = if t == t_ref {
            *p
        } else if !t.is_finite() || !t_ref.is_finite() {
            // `rotation_at` need not pass a bad time on.
            nan
        } else {
            let b = to_ref(t).r * Vec3F64::new(p.x.into(), p.y.into(), 1.0);
            if b.z > 0.0 {
                Vec2F32::new((b.x / b.z) as f32, (b.y / b.z) as f32)
            } else {
                nan
            }
        };
    }
    Ok(())
}
