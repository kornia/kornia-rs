//! LiDAR scan representation, motion compensation (deskew), multi-LiDAR merging,
//! and 2D [`LaserScan`] conversion.
//!
//! # Coordinate frames and units
//!
//! - Points in a [`Scan`] are expressed in a 3D Cartesian sensor (or common base)
//!   frame in **metres** (`f64`).
//! - Per-point capture timestamps are expressed in **seconds** (`f64`).
//! - Angles in [`LaserScan`] are in **radians** (`f64`), with beams lying in the
//!   horizontal `z = 0` plane (`[r * cos(θ), r * sin(θ), 0.0]`).
//! - Poses passed to [`Scan::deskew`] represent sensor-to-world (or sensor-to-odometry)
//!   rigid transforms `T(t) ∈ SE(3)` mapping points from the sensor frame at time `t`
//!   into the reference/world frame: `p_world = T(t) · p_sensor`.
//!
//! Under that convention, compensating point `p_i` captured at time `t_i` into the
//! sensor frame at reference time `t_ref` applies:
//!
//! ```text
//! p_ref = T(t_ref)⁻¹ · T(t_i) · p_i
//! ```

use kornia_algebra::{Vec3F64, SE3F64};
use rayon::prelude::*;

use crate::linalg::transform_points3d_slice;
use crate::pointcloud::PointCloud;

/// Minimum point count before parallelizing per-point transforms across Rayon threads.
const PAR_MIN_POINTS: usize = 2048;

/// Chunk length per Rayon task (`PAR_MIN_POINTS / 2`), allowing Rayon to split scans
/// into at least two tasks as soon as `len >= PAR_MIN_POINTS`.
const PAR_CHUNK_LEN: usize = PAR_MIN_POINTS / 2;

/// Errors returned by [`crate::lidar`] constructors and conversions.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum LidarError {
    /// A per-point attribute vector has a different length from the point array.
    #[error("{field} length ({got}) does not match expected length ({expected})")]
    LengthMismatch {
        /// Name of the mismatched field (`"times"` or `"intensities"`).
        field: &'static str,
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements provided.
        got: usize,
    },

    /// A time interval `[t0, t1]` is non-finite, degenerate (`t0 == t1`), or so small
    /// that `1.0 / (t1 - t0)` overflows `f64`.
    #[error(
        "invalid time window [{t0}, {t1}]: endpoints must be finite with representable 1/(t1-t0)"
    )]
    InvalidTimeWindow {
        /// Start timestamp in seconds.
        t0: f64,
        /// End timestamp in seconds.
        t1: f64,
    },

    /// Range bounds `[range_min, range_max]` are non-finite, negative, or inverted.
    #[error("invalid range bounds [{min}, {max}]: expected finite 0 <= range_min <= range_max")]
    InvalidRangeBounds {
        /// Minimum valid range in metres.
        min: f64,
        /// Maximum valid range in metres.
        max: f64,
    },

    /// A scalar scan parameter (or affine sweep endpoint) is `NaN` or infinite.
    #[error("parameter `{field}` must be finite, got {value}")]
    NonFiniteParameter {
        /// Parameter name.
        field: &'static str,
        /// Non-finite value provided or computed.
        value: f64,
    },

    /// A pose supplied to [`constant_velocity`] is non-finite or has a degenerate rotation.
    #[error(
        "invalid SE(3) pose: rotation and translation must be finite with non-zero quaternion"
    )]
    InvalidPose,
}

/// Transform `src` points by rigid `extrinsic` directly into `dst` (which must have
/// `dst.len() == src.len()`), delegating the per-slice rigid point action to
/// [`transform_points3d_slice`].
///
/// Dispatches disjoint [`PAR_CHUNK_LEN`]-point chunks across Rayon when
/// `src.len() >= PAR_MIN_POINTS`.
fn transform_points_into(src: &[[f64; 3]], extrinsic: SE3F64, dst: &mut [[f64; 3]]) {
    debug_assert_eq!(dst.len(), src.len());
    let rot_rows = extrinsic.r.matrix().transpose().to_cols_array_2d();
    let trans = extrinsic.t.to_array();
    if src.len() >= PAR_MIN_POINTS {
        src.par_chunks(PAR_CHUNK_LEN)
            .zip(dst.par_chunks_mut(PAR_CHUNK_LEN))
            .for_each(|(src_chunk, dst_chunk)| {
                transform_points3d_slice(src_chunk, &rot_rows, &trans, dst_chunk);
            });
    } else {
        transform_points3d_slice(src, &rot_rows, &trans, dst);
    }
}

/// A 3D LiDAR scan with per-point capture timestamps and optional intensities.
///
/// Points are stored in the sensor (or merged base) frame in metres, with one
/// capture timestamp (seconds) per point.
#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    points: Vec<[f64; 3]>,
    times: Vec<f64>,
    intensities: Option<Vec<f32>>,
}

impl Scan {
    /// Create a validated [`Scan`] from points, per-point timestamps, and optional intensities.
    ///
    /// Only vector lengths are validated (O(1)); callers are responsible for filtering
    /// non-finite coordinates or timestamps if needed (see [`LaserScan::to_scan`] for
    /// 2D range filtering).
    ///
    /// # Arguments
    ///
    /// * `points` - 3D point coordinates `[x, y, z]` in metres.
    /// * `times` - Capture timestamps in seconds, one per point.
    /// * `intensities` - Optional per-point return intensities, one per point if present.
    ///
    /// # Returns
    ///
    /// A validated [`Scan`] owning `points`, `times`, and `intensities`.
    ///
    /// # Errors
    ///
    /// * [`LidarError::LengthMismatch`] if `times.len() != points.len()` or if
    ///   `intensities` is `Some` with a length different from `points.len()`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::lidar::Scan;
    ///
    /// let scan = Scan::new(
    ///     vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
    ///     vec![0.0, 0.05],
    ///     Some(vec![100.0, 120.0]),
    /// )?;
    /// assert_eq!(scan.len(), 2);
    /// # Ok::<(), kornia_3d::lidar::LidarError>(())
    /// ```
    pub fn new(
        points: Vec<[f64; 3]>,
        times: Vec<f64>,
        intensities: Option<Vec<f32>>,
    ) -> Result<Self, LidarError> {
        let expected = points.len();
        if times.len() != expected {
            return Err(LidarError::LengthMismatch {
                field: "times",
                expected,
                got: times.len(),
            });
        }
        if let Some(ref ints) = intensities
            && ints.len() != expected
        {
            return Err(LidarError::LengthMismatch {
                field: "intensities",
                expected,
                got: ints.len(),
            });
        }
        Ok(Self {
            points,
            times,
            intensities,
        })
    }

    /// Return the number of points in the scan.
    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Return `true` if the scan contains no points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Return the 3D point coordinates `[x, y, z]` in metres.
    #[inline]
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Return the per-point capture timestamps in seconds.
    #[inline]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Return the optional per-point intensities.
    #[inline]
    pub fn intensities(&self) -> Option<&[f32]> {
        self.intensities.as_deref()
    }

    /// Convert the scan's points into a [`PointCloud`] (without colors or normals).
    #[inline]
    pub fn to_point_cloud(&self) -> PointCloud {
        PointCloud::new(self.points.clone(), None, None)
    }

    /// Compensate for sensor motion during capture (deskew) to reference time `t_ref`.
    ///
    /// Each point `p_i` captured at timestamp `t_i` is mapped into the sensor frame at
    /// `t_ref` via:
    ///
    /// ```text
    /// p_ref = pose_at(t_ref)⁻¹ · pose_at(t_i) · p_i
    /// ```
    ///
    /// where `pose_at(t)` returns the sensor-to-world (or sensor-to-odometry) pose
    /// `T(t) ∈ SE(3)` at time `t` (for example from an IMU, wheel odometry, or
    /// [`constant_velocity`]). All timestamps in the returned scan are set to `t_ref`,
    /// making repeated deskewing composable and idempotent. If the scan is empty,
    /// `pose_at` is not invoked.
    ///
    /// # Trajectory consistency
    ///
    /// `pose_at` must evaluate one consistent, stable trajectory for every lookup in a
    /// `deskew` call, including `t_ref` and all per-point capture times `t_i`. If the
    /// pose source is backed by live odometry or a SLAM backend that updates world-frame
    /// poses concurrently (for example on loop closure), take a trajectory snapshot
    /// before calling `deskew`; mixing poses from different trajectory revisions inside
    /// `pose_at(t_ref)⁻¹ · pose_at(t_i)` introduces spurious frame jumps even for
    /// stationary points.
    ///
    /// Runs in parallel via Rayon when the scan has at least `2048` points (splitting
    /// into chunks of at least `1024` points).
    ///
    /// # Arguments
    ///
    /// * `t_ref` - Reference timestamp in seconds (must be finite for finite outputs).
    /// * `pose_at` - Pose evaluator returning `T(t) ∈ SE(3)` from one stable trajectory
    ///   for any capture time `t` in seconds.
    ///
    /// # Returns
    ///
    /// A new [`Scan`] with all points expressed in the sensor frame at `t_ref` (metres),
    /// all timestamps set to `t_ref` (seconds), and intensities cloned from `self`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::lidar::{constant_velocity, Scan};
    /// use kornia_algebra::{SE3F64, SO3F64, Vec3F64};
    ///
    /// // Sensor translates +1 m along +X over [0.0, 0.1] s while observing a point at world (5, 0, 0).
    /// let delta = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(1.0, 0.0, 0.0));
    /// let pose_at = constant_velocity(delta, 0.0, 0.1)?;
    /// let scan = Scan::new(
    ///     vec![[5.0, 0.0, 0.0], [4.5, 0.0, 0.0], [4.0, 0.0, 0.0]],
    ///     vec![0.0, 0.05, 0.1],
    ///     None,
    /// )?;
    /// let deskewed = scan.deskew(0.0, pose_at);
    /// for p in deskewed.points() {
    ///     assert!((p[0] - 5.0).abs() < 1e-12);
    /// }
    /// # Ok::<(), kornia_3d::lidar::LidarError>(())
    /// ```
    pub fn deskew<F>(&self, t_ref: f64, pose_at: F) -> Self
    where
        F: Fn(f64) -> SE3F64 + Sync,
    {
        if self.is_empty() {
            return Self {
                points: Vec::new(),
                times: Vec::new(),
                intensities: self.intensities.as_ref().map(|_| Vec::new()),
            };
        }

        let pose_ref_inv = pose_at(t_ref).inverse();
        let transform_one = |(&p, &t_i): (&[f64; 3], &f64)| -> [f64; 3] {
            let rel = pose_ref_inv * pose_at(t_i);
            (rel * Vec3F64::from_array(p)).to_array()
        };

        let points = if self.points.len() >= PAR_MIN_POINTS {
            self.points
                .par_iter()
                .zip(self.times.par_iter())
                .with_min_len(PAR_CHUNK_LEN)
                .map(transform_one)
                .collect()
        } else {
            self.points
                .iter()
                .zip(self.times.iter())
                .map(transform_one)
                .collect()
        };

        Self {
            points,
            times: vec![t_ref; self.points.len()],
            intensities: self.intensities.clone(),
        }
    }

    /// Transform all points by rigid `extrinsic` (`p_out = extrinsic · p_in`),
    /// preserving per-point capture timestamps and intensities.
    ///
    /// Points are in metres and timestamps remain unchanged in seconds. Runs in parallel
    /// via Rayon across disjoint `1024`-point chunks when `self.len() >= 2048`.
    ///
    /// # Arguments
    ///
    /// * `extrinsic` - Rigid transform `T_target_sensor ∈ SE(3)` mapping points from this
    ///   scan's frame into the target frame.
    ///
    /// # Returns
    ///
    /// A new [`Scan`] in the target frame (metres) with cloned timestamps (seconds) and
    /// intensities.
    pub fn transformed(&self, extrinsic: SE3F64) -> Self {
        let mut points = vec![[0.0; 3]; self.points.len()];
        transform_points_into(&self.points, extrinsic, &mut points);
        Self {
            points,
            times: self.times.clone(),
            intensities: self.intensities.clone(),
        }
    }

    /// Merge multiple sensor scans into one common base frame using their extrinsics,
    /// preserving every point's original capture timestamp.
    ///
    /// # Coordinate convention and units
    ///
    /// Each input `scan` holds 3D points in its own sensor frame (metres) and per-point
    /// timestamps in seconds. Each `extrinsic` (`T_base_sensor ∈ SE(3)`) maps points from
    /// that sensor frame into the common base frame (`p_base = extrinsic · p_sensor`).
    ///
    /// Each entry `(scan, extrinsic)` writes transformed points directly into the output
    /// buffer (no intermediate per-scan allocations) and concatenates timestamps in input
    /// order. Intensities are preserved if and only if `scans` is non-empty and every
    /// input scan provides intensities (`Some`); otherwise intensities are `None`.
    ///
    /// # Clock synchronization and deskewing
    ///
    /// `merge` copies timestamps verbatim and does **not** perform clock synchronization
    /// between sensors. If the merged scan will be passed to [`Scan::deskew`], callers
    /// must synchronize all input scan timestamps to the pose source's time base before
    /// merging, and the `pose_at` evaluator passed to [`Scan::deskew`] must map the
    /// merged **base** frame to the world/odometry frame
    /// (`p_world = pose_at(t) · p_base`).
    ///
    /// # Arguments
    ///
    /// * `scans` - Slice of `(scan, T_base_sensor)` pairs to merge into the common base frame.
    ///
    /// # Returns
    ///
    /// A merged [`Scan`] in the base frame (metres) with concatenated timestamps (seconds).
    pub fn merge(scans: &[(&Scan, SE3F64)]) -> Self {
        let keep_intensities =
            !scans.is_empty() && scans.iter().all(|(s, _)| s.intensities.is_some());
        let total_points: usize = scans.iter().map(|(s, _)| s.len()).sum();

        let mut points = vec![[0.0; 3]; total_points];
        let mut times = Vec::with_capacity(total_points);
        let mut intensities = keep_intensities.then(|| Vec::with_capacity(total_points));

        let mut offset = 0usize;
        for &(scan, extrinsic) in scans {
            if scan.is_empty() {
                continue;
            }
            let end = offset + scan.len();
            transform_points_into(&scan.points, extrinsic, &mut points[offset..end]);
            times.extend_from_slice(&scan.times);
            if let (Some(dst), Some(src)) = (&mut intensities, &scan.intensities) {
                dst.extend_from_slice(src);
            }
            offset = end;
        }

        Self {
            points,
            times,
            intensities,
        }
    }
}

/// Build a constant-velocity (constant-twist) `SE(3)` pose interpolator over `[t0, t1]`.
///
/// Given the relative rigid motion `delta = T(t0)⁻¹ · T(t1)` across `[t0, t1]`, this
/// computes the Lie-algebra twist `(υ, ω) = Log(delta)` once and returns a closure
/// evaluating the `SE(3)` geodesic interpolation:
///
/// ```text
/// pose_at(t) = Exp(((t - t0) / (t1 - t0)) · (υ, ω))
/// ```
///
/// This matches the matrix exponential/logarithm formulation `expm(α · logm(delta))` on
/// 4×4 homogeneous transforms in Barfoot, *State Estimation for Robotics* (Cambridge
/// University Press, 2017), §7.1.3, and Solà, Deray, and Atchuthan, *A micro Lie theory
/// for state estimation in robotics* (arXiv:1812.01537), §2.8.
///
/// At `t = t0` the pose is [`SE3F64::IDENTITY`]; at `t = t1` it equals `delta`.
/// Both forward (`t1 > t0`) and reversed (`t1 < t0`) time windows are supported as long
/// as `1.0 / (t1 - t0)` is finite.
///
/// # Arguments
///
/// * `delta` - Relative sensor motion over `[t0, t1]` (must be finite with a non-zero quaternion).
/// * `t0` - Start timestamp in seconds.
/// * `t1` - End timestamp in seconds (must be finite and distinct from `t0`).
///
/// # Returns
///
/// A thread-safe closure mapping a timestamp `t` (seconds) to the interpolated relative
/// pose `SE3F64` from `t0` to `t`.
///
/// # Errors
///
/// * [`LidarError::InvalidTimeWindow`] if `t0` or `t1` is non-finite, `t0 == t1`, or
///   `1.0 / (t1 - t0)` overflows `f64`.
/// * [`LidarError::InvalidPose`] if `delta` contains non-finite values or its quaternion
///   is zero/degenerate such that `delta.log()` is non-finite.
pub fn constant_velocity(
    delta: SE3F64,
    t0: f64,
    t1: f64,
) -> Result<impl Fn(f64) -> SE3F64 + Send + Sync + Clone, LidarError> {
    let dt = t1 - t0;
    let inv_dt = 1.0 / dt;
    if !t0.is_finite() || !t1.is_finite() || !dt.is_finite() || !inv_dt.is_finite() {
        return Err(LidarError::InvalidTimeWindow { t0, t1 });
    }
    if !delta.to_array().iter().all(|v| v.is_finite()) {
        return Err(LidarError::InvalidPose);
    }
    let (upsilon, omega) = delta.log();
    if !upsilon
        .to_array()
        .iter()
        .chain(omega.to_array().iter())
        .all(|v| v.is_finite())
    {
        return Err(LidarError::InvalidPose);
    }
    Ok(move |t: f64| {
        let alpha = (t - t0) * inv_dt;
        SE3F64::exp(upsilon * alpha, omega * alpha)
    })
}

/// 2D planar laser scan mirroring the ROS `sensor_msgs/LaserScan` layout without
/// depending on ROS types.
///
/// Beam `i` has azimuth `angle_min + i * angle_increment` (radians) in the sensor `XY`
/// plane (`z = 0`) and capture time `stamp + i * time_increment` (seconds).
#[derive(Debug, Clone, PartialEq)]
pub struct LaserScan {
    /// Start angle of the first beam in radians.
    pub angle_min: f64,
    /// Angular distance between consecutive beams in radians.
    pub angle_increment: f64,
    /// Time elapsed between consecutive beams in seconds.
    pub time_increment: f64,
    /// Minimum valid range in metres (inclusive).
    pub range_min: f64,
    /// Maximum valid range in metres (inclusive).
    pub range_max: f64,
    /// Capture timestamp of beam `0` in seconds.
    pub stamp: f64,
    /// Measured beam ranges in metres.
    pub ranges: Vec<f64>,
    /// Optional per-beam intensities (if `Some`, length must equal `ranges.len()`).
    pub intensities: Option<Vec<f32>>,
}

impl LaserScan {
    /// Convert this 2D [`LaserScan`] into a 3D [`Scan`] lying in the `z = 0` plane.
    ///
    /// Beams whose range is `NaN`, infinite, `< range_min`, or `> range_max` are dropped,
    /// while surviving beams keep their exact per-beam azimuth, timestamp, and intensity.
    ///
    /// # Returns
    ///
    /// A 3D [`Scan`] containing all valid beams projected onto `z = 0` (metres) with their
    /// capture timestamps (seconds) and optional intensities.
    ///
    /// # Errors
    ///
    /// * [`LidarError::NonFiniteParameter`] if `angle_min`, `angle_increment`,
    ///   `time_increment`, `stamp`, or the final beam's angle/timestamp is non-finite.
    /// * [`LidarError::InvalidRangeBounds`] if `range_min` or `range_max` is non-finite,
    ///   negative, or `range_min > range_max`.
    /// * [`LidarError::LengthMismatch`] if `intensities` is `Some` and its length differs
    ///   from `ranges.len()`.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::lidar::LaserScan;
    ///
    /// let laser = LaserScan {
    ///     angle_min: 0.0,
    ///     angle_increment: std::f64::consts::FRAC_PI_2,
    ///     time_increment: 0.01,
    ///     range_min: 0.1,
    ///     range_max: 10.0,
    ///     stamp: 1.0,
    ///     ranges: vec![2.0, f64::NAN, 3.0],
    ///     intensities: Some(vec![10.0, 20.0, 30.0]),
    /// };
    /// let scan = laser.to_scan()?;
    /// assert_eq!(scan.len(), 2);
    /// assert_eq!(scan.times(), &[1.0, 1.02]);
    /// # Ok::<(), kornia_3d::lidar::LidarError>(())
    /// ```
    pub fn to_scan(&self) -> Result<Scan, LidarError> {
        for (field, value) in [
            ("angle_min", self.angle_min),
            ("angle_increment", self.angle_increment),
            ("time_increment", self.time_increment),
            ("stamp", self.stamp),
        ] {
            if !value.is_finite() {
                return Err(LidarError::NonFiniteParameter { field, value });
            }
        }
        if !self.range_min.is_finite()
            || !self.range_max.is_finite()
            || self.range_min < 0.0
            || self.range_min > self.range_max
        {
            return Err(LidarError::InvalidRangeBounds {
                min: self.range_min,
                max: self.range_max,
            });
        }
        if let Some(ref ints) = self.intensities
            && ints.len() != self.ranges.len()
        {
            return Err(LidarError::LengthMismatch {
                field: "intensities",
                expected: self.ranges.len(),
                got: ints.len(),
            });
        }

        // Affine angle/time sweeps attain extrema at indices 0 and len - 1; check the
        // far endpoint once up front so finite increments cannot overflow mid-sweep.
        if let Some(last_idx) = self.ranges.len().checked_sub(1) {
            let last_f64 = last_idx as f64;
            let last_angle = self.angle_min + last_f64 * self.angle_increment;
            if !last_angle.is_finite() {
                return Err(LidarError::NonFiniteParameter {
                    field: "angle_increment",
                    value: last_angle,
                });
            }
            let last_time = self.stamp + last_f64 * self.time_increment;
            if !last_time.is_finite() {
                return Err(LidarError::NonFiniteParameter {
                    field: "time_increment",
                    value: last_time,
                });
            }
        }

        let mut points = Vec::with_capacity(self.ranges.len());
        let mut times = Vec::with_capacity(self.ranges.len());
        let mut intensities = self
            .intensities
            .as_ref()
            .map(|_| Vec::with_capacity(self.ranges.len()));

        for (idx, &range) in self.ranges.iter().enumerate() {
            if !range.is_finite() || range < self.range_min || range > self.range_max {
                continue;
            }
            let i_f64 = idx as f64;
            let angle = self.angle_min + i_f64 * self.angle_increment;
            let (sin_a, cos_a) = angle.sin_cos();
            points.push([range * cos_a, range * sin_a, 0.0]);
            times.push(self.stamp + i_f64 * self.time_increment);
            if let (Some(dst), Some(src)) = (&mut intensities, &self.intensities) {
                dst.push(src[idx]);
            }
        }

        Ok(Scan {
            points,
            times,
            intensities,
        })
    }
}

impl TryFrom<&LaserScan> for Scan {
    type Error = LidarError;

    #[inline]
    fn try_from(laser: &LaserScan) -> Result<Self, Self::Error> {
        laser.to_scan()
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, PI};

    use kornia_algebra::{Mat4F64, Vec3F64, SO3F64};

    use super::*;

    /// NaN-rejecting max coordinate-wise error (never swallows NaN via `f64::max`).
    fn max_point_error(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut max_err = 0.0_f64;
        for (pa, pb) in a.iter().zip(b.iter()) {
            for k in 0..3 {
                assert!(
                    pa[k].is_finite() && pb[k].is_finite(),
                    "non-finite point coordinate: a={pa:?}, b={pb:?}"
                );
                let diff = (pa[k] - pb[k]).abs();
                if diff > max_err {
                    max_err = diff;
                }
            }
        }
        max_err
    }

    #[test]
    fn scan_new_checks_lengths_and_empty() -> Result<(), Box<dyn std::error::Error>> {
        let err = Scan::new(vec![[1.0, 2.0, 3.0]], vec![], None).unwrap_err();
        assert_eq!(
            err,
            LidarError::LengthMismatch {
                field: "times",
                expected: 1,
                got: 0,
            }
        );

        let err = Scan::new(vec![[1.0, 2.0, 3.0]], vec![0.0], Some(vec![1.0, 2.0])).unwrap_err();
        assert_eq!(
            err,
            LidarError::LengthMismatch {
                field: "intensities",
                expected: 1,
                got: 2,
            }
        );

        let empty_none = Scan::new(vec![], vec![], None)?;
        assert!(empty_none.is_empty());
        assert_eq!(empty_none.intensities(), None);
        let empty_some = Scan::new(vec![], vec![], Some(vec![]))?;
        assert!(empty_some.is_empty());
        assert_eq!(empty_some.intensities(), Some(&[][..]));

        let scan = Scan::new(vec![[1.0, 2.0, 3.0]], vec![0.1], Some(vec![42.0]))?;
        assert_eq!(scan.len(), 1);
        assert!(!scan.is_empty());
        let pc = scan.to_point_cloud();
        assert_eq!(pc.points().as_slice(), scan.points());
        assert!(pc.colors().is_none());
        assert!(pc.normals().is_none());
        Ok(())
    }

    #[test]
    fn constant_velocity_matches_independent_se3_screw_and_extrapolates(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let t0 = 10.0;
        let t1 = 10.2;

        // Pinned external reference values generated independently with scipy 1.18.1
        // (matching Barfoot, State Estimation for Robotics, §7.1.3 and Solà et al., §2.8):
        //   xi = [1.2, -0.45, 0.3, 0.12, -0.18, 0.35]  # [upsilon; omega]
        //   T1 = scipy.linalg.expm(hat(xi))
        //   T_alpha = scipy.linalg.expm(alpha * scipy.linalg.logm(T1))  for alpha in {0.25, 0.5}
        // Constructing `delta` directly from the 4x4 matrix avoids sharing `SE3F64::exp`
        // between input generation and expected outputs.
        #[rustfmt::skip]
        let t1_cols: [f64; 16] = [
            0.9236365426077895,   0.329558942123693,   0.19566921276951427, 0.0,
            -0.3508559166836897,  0.9325102820077882,  0.08558445932412753, 0.0,
            -0.15425842890285393, -0.147700635124118,  0.9769282775600036,  0.0,
            1.223993829467767,    -0.2579196450719773, 0.3905577267168915,  1.0,
        ];
        #[rustfmt::skip]
        let expected_half_cols: [f64; 16] = [
            0.9807056968735752,   0.17107764036834247, 0.09459797611849316,  0.0,
            -0.1764586209691269,  0.9829477721239019,  0.051730381424564625, 0.0,
            -0.08413495828363393, -0.06742490817685341, 0.9941706043491498,  0.0,
            0.6094916365486027,   -0.17682011310721582, 0.1715239521567679,  1.0,
        ];
        #[rustfmt::skip]
        let expected_quarter_cols: [f64; 16] = [
            0.9951636418167518,   0.08667136670860294,  0.0462320256843952,  0.0,
            -0.08802017673775923, 0.9957256459955668,   0.02798010710780899, 0.0,
            -0.04360933951659106, -0.03191413635951517, 0.9985387891350805,  0.0,
            0.30280581181898125,  -0.1004668897011025,  0.08022646410149657, 1.0,
        ];
        let delta = SE3F64::from_matrix(&Mat4F64::from_cols_array(&t1_cols));
        let pose_at = constant_velocity(delta, t0, t1)?;

        for (alpha, expected_cols) in [(0.25, expected_quarter_cols), (0.5, expected_half_cols)] {
            let actual_cols = pose_at(t0 + alpha * (t1 - t0)).matrix().to_cols_array();
            for (idx, (&got, &want)) in actual_cols.iter().zip(&expected_cols).enumerate() {
                assert!(
                    (got - want).abs() < 1e-13,
                    "alpha={alpha}, entry={idx}: got={got}, want={want}"
                );
            }
        }
        // Check action of the pinned midpoint pose on a probe point against scipy's (T_half @ p)[:3].
        let p_probe = Vec3F64::new(3.0, -2.0, 1.5);
        let p_half = (pose_at(10.1) * p_probe).to_array();
        assert!(
            max_point_error(
                &[p_half],
                &[[3.7783235316821315, -1.7306200985152724, 1.8431130241868428]]
            ) < 1e-13
        );

        // Check t0 (identity), endpoints, and genuine extrapolation before t0 / after t1.
        let upsilon = Vec3F64::new(1.2, -0.45, 0.3);
        let omega = Vec3F64::new(0.12, -0.18, 0.35);
        for alpha in [-0.25, 0.0, 0.25, 0.5, 1.0, 1.25] {
            let t = t0 + alpha * (t1 - t0);
            let actual = pose_at(t);
            let expected = SE3F64::exp(upsilon * alpha, omega * alpha);
            let err = ((actual * p_probe) - (expected * p_probe)).length();
            assert!(err < 1e-12, "alpha={alpha}: err={err:e}");
        }

        // Reversed time window (t1 < t0) interpolates consistently between t0 and t1.
        let rev = constant_velocity(delta, 10.2, 10.0)?;
        let p_rev = Vec3F64::new(1.0, 2.0, -1.0);
        assert!(((rev(10.2) * p_rev) - p_rev).length() < 1e-12);
        assert!(((rev(10.0) * p_rev) - (delta * p_rev)).length() < 1e-12);
        let rev_mid_cols = rev(10.1).matrix().to_cols_array();
        for (idx, (&got, &want)) in rev_mid_cols.iter().zip(&expected_half_cols).enumerate() {
            assert!(
                (got - want).abs() < 1e-13,
                "reversed alpha=0.5, entry={idx}: got={got}, want={want}"
            );
        }

        // Large rotation near pi remains accurate without singularity.
        let near_pi = SE3F64::exp(
            Vec3F64::new(0.5, -0.2, 0.1),
            Vec3F64::new(0.0, 0.0, PI - 1e-4),
        );
        let cv_pi = constant_velocity(near_pi, 0.0, 1.0)?;
        assert!(((cv_pi(1.0) * p_rev) - (near_pi * p_rev)).length() < 1e-10);
        Ok(())
    }

    #[test]
    fn deskew_non_commuting_constant_twist_recovers_rigid_scan_serial_and_parallel(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let t0 = 10.0;
        let t1 = 10.1;

        // Non-commuting initial world pose T_init so swapping T_ref^-1 * T_i fails immediately.
        let t_init = SE3F64::new(
            SO3F64::exp(Vec3F64::new(-0.5, 0.8, 0.2)),
            Vec3F64::new(4.0, -3.0, 2.5),
        );
        let upsilon = Vec3F64::new(1.2, -0.45, 0.3);
        let omega = Vec3F64::new(0.12, -0.18, 0.35);
        let delta = SE3F64::exp(upsilon, omega);
        let cv = constant_velocity(delta, t0, t1)?;

        // Ground-truth pose generator computed independently from (t_init, upsilon, omega).
        let gt_pose = |t: f64| {
            let alpha = (t - t0) / (t1 - t0);
            t_init * SE3F64::exp(upsilon * alpha, omega * alpha)
        };
        // Pose source passed to deskew composes T_init with constant_velocity.
        let pose_at = |t: f64| t_init * cv(t);

        // Exercise serial (< PAR_MIN_POINTS), boundary (2047 vs 2048 = 2 Rayon chunks),
        // and multi-chunk parallel (5000 = 4 Rayon chunks of 1250 points).
        for n in [64usize, PAR_MIN_POINTS - 1, PAR_MIN_POINTS, 5000] {
            let mut world_pts = Vec::with_capacity(n);
            let mut distorted_pts = Vec::with_capacity(n);
            let mut times = Vec::with_capacity(n);
            let mut intensities = Vec::with_capacity(n);

            for i in 0..n {
                let frac = i as f64 / (n - 1) as f64;
                let t_i = t0 + frac * (t1 - t0);
                let angle = frac * 2.0 * PI;
                let p_world = Vec3F64::new(
                    8.0 * angle.cos() + 2.0,
                    8.0 * angle.sin() - 1.5,
                    2.5 * (3.0 * angle).sin(),
                );
                let p_sensor = gt_pose(t_i).inverse() * p_world;
                world_pts.push(p_world);
                distorted_pts.push(p_sensor.to_array());
                times.push(t_i);
                intensities.push(i as f32);
            }

            let skewed = Scan::new(distorted_pts, times, Some(intensities.clone()))?;

            // Start, midpoint, end, AND genuine extrapolation before t0 and after t1.
            for t_ref in [t0 - 0.025, t0, 0.5 * (t0 + t1), t1, t1 + 0.025] {
                let deskewed = skewed.deskew(t_ref, pose_at);
                let gt_ref_inv = gt_pose(t_ref).inverse();
                let expected: Vec<[f64; 3]> = world_pts
                    .iter()
                    .map(|&pw| (gt_ref_inv * pw).to_array())
                    .collect();

                let err = max_point_error(deskewed.points(), &expected);
                assert!(
                    err < 1e-9,
                    "n={n}, t_ref={t_ref}: deskew error {err:e} exceeded 1e-9"
                );
                assert_eq!(deskewed.times(), vec![t_ref; n].as_slice());
                assert_eq!(deskewed.intensities(), Some(intensities.as_slice()));

                // For parallel scans (>= PAR_MIN_POINTS), confirm multi-chunk Rayon execution
                // matches serial sub-threshold deskew bit-for-bit.
                if n >= PAR_MIN_POINTS && t_ref == 0.5 * (t0 + t1) {
                    let mut serial_points = Vec::with_capacity(n);
                    for (p_chunk, t_chunk) in skewed
                        .points()
                        .chunks(PAR_MIN_POINTS - 1)
                        .zip(skewed.times().chunks(PAR_MIN_POINTS - 1))
                    {
                        let sub = Scan::new(p_chunk.to_vec(), t_chunk.to_vec(), None)?;
                        serial_points.extend_from_slice(sub.deskew(t_ref, pose_at).points());
                    }
                    assert_eq!(deskewed.points(), serial_points.as_slice());
                }
            }

            // Idempotence and two-step composability.
            let once = skewed.deskew(0.5 * (t0 + t1), pose_at);
            let twice = once.deskew(0.5 * (t0 + t1), pose_at);
            assert!(max_point_error(once.points(), twice.points()) < 1e-12);
            let two_step = once.deskew(t1, pose_at);
            let direct = skewed.deskew(t1, pose_at);
            assert!(max_point_error(two_step.points(), direct.points()) < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn deskew_non_constant_velocity_imu_trajectory() -> Result<(), Box<dyn std::error::Error>> {
        // Curved non-constant-velocity pose source (time-varying angular + linear velocity).
        let traj = |t: f64| {
            SE3F64::new(
                SO3F64::exp(Vec3F64::new(0.1 * (2.0 * t).sin(), 0.05 * t, 0.4 * t * t)),
                Vec3F64::new(2.0 * t, 0.5 * (3.0 * t).cos(), 0.2 * t),
            )
        };
        let world_pts = [
            Vec3F64::new(5.0, 1.0, 0.5),
            Vec3F64::new(-3.0, 4.0, -1.0),
            Vec3F64::new(2.0, -6.0, 2.0),
        ];
        let times = vec![0.0, 0.05, 0.12];
        let distorted: Vec<[f64; 3]> = world_pts
            .iter()
            .zip(&times)
            .map(|(&pw, &t)| (traj(t).inverse() * pw).to_array())
            .collect();
        let scan = Scan::new(distorted, times, None)?;

        let t_ref = 0.07;
        let deskewed = scan.deskew(t_ref, traj);
        let expected: Vec<[f64; 3]> = world_pts
            .iter()
            .map(|&pw| (traj(t_ref).inverse() * pw).to_array())
            .collect();
        assert!(max_point_error(deskewed.points(), &expected) < 1e-12);
        Ok(())
    }

    #[test]
    fn deskew_static_sensor_and_empty_scan() -> Result<(), Box<dyn std::error::Error>> {
        let pts = vec![[1.0, 2.0, 3.0], [-4.0, 0.5, 1.25], [0.0, 0.0, 5.0]];
        let times = vec![0.0, 0.05, 0.1];
        let scan = Scan::new(pts.clone(), times, None)?;

        let fixed_pose = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.4, -0.2, 0.7)),
            Vec3F64::new(3.0, -2.0, 1.0),
        );
        let deskewed = scan.deskew(0.05, |_| fixed_pose);
        assert!(max_point_error(deskewed.points(), &pts) < 1e-12);
        assert_eq!(deskewed.times(), &[0.05, 0.05, 0.05]);
        assert_eq!(deskewed.intensities(), None);

        let cv_zero = constant_velocity(SE3F64::IDENTITY, 0.0, 0.1)?;
        let deskewed_cv = scan.deskew(0.0, cv_zero);
        assert!(max_point_error(deskewed_cv.points(), &pts) < 1e-12);
        assert_eq!(deskewed_cv.times(), &[0.0, 0.0, 0.0]);

        // Empty scans return empty without invoking pose_at, preserving Some([]) vs None.
        let empty_none = Scan::new(vec![], vec![], None)?;
        let d_none = empty_none.deskew(1.0, |_| panic!("pose_at must not be called on empty scan"));
        assert!(d_none.is_empty());
        assert!(d_none.times().is_empty());
        assert_eq!(d_none.intensities(), None);

        let empty_some = Scan::new(vec![], vec![], Some(vec![]))?;
        let d_some = empty_some.deskew(1.0, |_| panic!("pose_at must not be called on empty scan"));
        assert!(d_some.is_empty());
        assert_eq!(d_some.intensities(), Some(&[][..]));
        Ok(())
    }

    #[test]
    fn constant_velocity_rejects_invalid_window_and_pose() {
        assert!(matches!(
            constant_velocity(SE3F64::IDENTITY, 1.0, 1.0),
            Err(LidarError::InvalidTimeWindow { .. })
        ));
        assert!(matches!(
            constant_velocity(SE3F64::IDENTITY, f64::NAN, 1.0),
            Err(LidarError::InvalidTimeWindow { .. })
        ));
        assert!(matches!(
            constant_velocity(SE3F64::IDENTITY, 0.0, f64::INFINITY),
            Err(LidarError::InvalidTimeWindow { .. })
        ));
        // dt overflow and subnormal reciprocal overflow.
        assert!(matches!(
            constant_velocity(SE3F64::IDENTITY, -1e308, 1e308),
            Err(LidarError::InvalidTimeWindow { .. })
        ));
        assert!(matches!(
            constant_velocity(SE3F64::IDENTITY, 0.0, 1e-315),
            Err(LidarError::InvalidTimeWindow { .. })
        ));

        // Non-finite translation or zero quaternion rejected.
        let nan_pose = SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(f64::NAN, 0.0, 0.0));
        assert_eq!(
            constant_velocity(nan_pose, 0.0, 1.0).err(),
            Some(LidarError::InvalidPose)
        );
        let zero_quat = SE3F64::from_array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            constant_velocity(zero_quat, 0.0, 1.0).err(),
            Some(LidarError::InvalidPose)
        );
    }

    #[test]
    fn transformed_matches_independent_rigid_action_serial_and_parallel(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // 90 deg rotation around +Z: (x, y, z) -> (-y, x, z), then + (10, -2, 3).
        let ext = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, FRAC_PI_2)),
            Vec3F64::new(10.0, -2.0, 3.0),
        );

        // Serial small scan against hand-calculated exact values.
        let small = Scan::new(
            vec![[1.0, 0.0, 0.5], [0.0, 2.0, -1.0]],
            vec![0.1, 0.2],
            Some(vec![5.0, 6.0]),
        )?;
        let out_small = small.transformed(ext);
        let expected_small = [[10.0, -1.0, 3.5], [8.0, -2.0, 2.0]];
        assert!(max_point_error(out_small.points(), &expected_small) < 1e-12);
        assert_eq!(out_small.times(), &[0.1, 0.2]);
        assert_eq!(out_small.intensities(), Some(&[5.0, 6.0][..]));

        // Serial boundary (2047) and multi-chunk parallel paths (2048 = 2 chunks,
        // 5000 = 4 full chunks of 1024 + 904-point tail) verified against both the
        // analytical rigid action and serial `linalg::transform_points3d`.
        let rot_rows = ext.r.matrix().transpose().to_cols_array_2d();
        let trans = ext.t.to_array();
        for n in [PAR_MIN_POINTS - 1, PAR_MIN_POINTS, 5000] {
            let pts: Vec<[f64; 3]> = (0..n)
                .map(|i| [i as f64 * 0.01, -(i as f64) * 0.02, 0.5])
                .collect();
            let expected_analytical: Vec<[f64; 3]> = pts
                .iter()
                .map(|&[x, y, z]| [-y + 10.0, x - 2.0, z + 3.0])
                .collect();
            let mut serial_dst = vec![[0.0; 3]; n];
            crate::linalg::transform_points3d(&pts, &rot_rows, &trans, &mut serial_dst)?;

            let scan = Scan::new(pts, vec![0.0; n], None)?;
            let out = scan.transformed(ext);
            assert!(max_point_error(out.points(), &expected_analytical) < 1e-12);
            assert_eq!(out.points(), serial_dst.as_slice());
        }
        Ok(())
    }

    #[test]
    fn merge_equals_transform_plus_concat_with_times_kept_and_deskews(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let s1 = Scan::new(
            vec![[1.0, 0.0, 0.5], [2.0, -1.0, 0.2]],
            vec![0.01, 0.03],
            Some(vec![10.0, 20.0]),
        )?;
        let s2 = Scan::new(
            vec![[0.0, 3.0, -0.5], [-1.5, 0.5, 1.0], [4.0, 2.0, 0.0]],
            vec![0.02, 0.04, 0.06],
            Some(vec![30.0, 40.0, 50.0]),
        )?;

        let ext1 = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, FRAC_PI_2)),
            Vec3F64::new(0.5, 0.2, 1.0),
        );
        let ext2 = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.1, -0.2, -0.4)),
            Vec3F64::new(-0.3, 0.4, 0.8),
        );

        let merged = Scan::merge(&[(&s1, ext1), (&s2, ext2)]);

        let t1 = s1.transformed(ext1);
        let t2 = s2.transformed(ext2);
        let mut expected_pts = t1.points().to_vec();
        expected_pts.extend_from_slice(t2.points());
        let mut expected_times = t1.times().to_vec();
        expected_times.extend_from_slice(t2.times());

        assert!(max_point_error(merged.points(), &expected_pts) < 1e-12);
        assert_eq!(merged.times(), expected_times.as_slice());
        assert_eq!(
            merged.intensities(),
            Some(&[10.0, 20.0, 30.0, 40.0, 50.0][..])
        );

        // Mixed intensities (including empty scans without intensities) consistently yield None.
        let s_no_int = Scan::new(vec![[1.0, 1.0, 1.0]], vec![0.05], None)?;
        let merged_mixed = Scan::merge(&[(&s1, ext1), (&s_no_int, ext2)]);
        assert_eq!(merged_mixed.len(), 3);
        assert_eq!(merged_mixed.intensities(), None);
        assert_eq!(merged_mixed.times(), &[0.01, 0.03, 0.05]);

        let empty_none = Scan::new(vec![], vec![], None)?;
        let empty_some = Scan::new(vec![], vec![], Some(vec![]))?;
        assert_eq!(
            Scan::merge(&[(&empty_none, ext1), (&s1, ext2)]).intensities(),
            None
        );
        assert_eq!(
            Scan::merge(&[(&empty_some, ext1), (&s1, ext2)]).intensities(),
            Some(&[10.0, 20.0][..])
        );
        assert_eq!(
            Scan::merge(&[(&empty_some, ext1)]).intensities(),
            Some(&[][..])
        );
        assert_eq!(Scan::merge(&[(&empty_none, ext1)]).intensities(), None);
        assert_eq!(
            Scan::merge(&[(&empty_some, ext1), (&empty_none, ext2)]).intensities(),
            None
        );

        let empty = Scan::merge(&[]);
        assert!(empty.is_empty());
        assert_eq!(empty.intensities(), None);

        // End-to-end multi-LiDAR workflow: merge two extrinsically mounted lidars, then deskew in base frame.
        let delta = SE3F64::exp(Vec3F64::new(0.8, 0.2, 0.0), Vec3F64::new(0.0, 0.0, 0.25));
        let pose_at = constant_velocity(delta, 0.0, 0.1)?;
        let pw_a = Vec3F64::new(6.0, 1.0, 1.0);
        let pw_b = Vec3F64::new(-4.0, 5.0, 0.5);
        let obs_a = (ext1.inverse() * pose_at(0.02).inverse() * pw_a).to_array();
        let obs_b = (ext2.inverse() * pose_at(0.08).inverse() * pw_b).to_array();
        let scan_a = Scan::new(vec![obs_a], vec![0.02], None)?;
        let scan_b = Scan::new(vec![obs_b], vec![0.08], None)?;
        let base_deskewed = Scan::merge(&[(&scan_a, ext1), (&scan_b, ext2)]).deskew(0.0, pose_at);
        assert!(
            max_point_error(base_deskewed.points(), &[pw_a.to_array(), pw_b.to_array()]) < 1e-12
        );

        // Multi-chunk parallel merge into a non-zero output slice offset matches serial linalg.
        let big_n = 5000usize;
        let big_pts: Vec<[f64; 3]> = (0..big_n)
            .map(|i| [i as f64 * 0.005, (i as f64 * 0.1).sin(), -0.25])
            .collect();
        let big_scan = Scan::new(big_pts.clone(), vec![0.05; big_n], None)?;
        let merged_large = Scan::merge(&[(&s1, ext1), (&big_scan, ext2)]);
        let mut expected_large = vec![[0.0; 3]; s1.len() + big_n];
        let r1 = ext1.r.matrix().transpose().to_cols_array_2d();
        let r2 = ext2.r.matrix().transpose().to_cols_array_2d();
        crate::linalg::transform_points3d(
            s1.points(),
            &r1,
            &ext1.t.to_array(),
            &mut expected_large[..s1.len()],
        )?;
        crate::linalg::transform_points3d(
            &big_pts,
            &r2,
            &ext2.t.to_array(),
            &mut expected_large[s1.len()..],
        )?;
        assert_eq!(merged_large.points(), expected_large.as_slice());
        Ok(())
    }

    #[test]
    fn laser_scan_converts_angles_times_filters_invalid_and_checks_boundaries(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let laser = LaserScan {
            angle_min: -FRAC_PI_2,
            angle_increment: FRAC_PI_2,
            time_increment: 0.005,
            range_min: 0.2,
            range_max: 10.0,
            stamp: 100.0,
            ranges: vec![
                0.2,               // i=0: exact range_min (kept) -> (0, -0.2, 0), t=100.000
                f64::NAN,          // i=1: dropped
                10.0,              // i=2: exact range_max (kept) -> (0, +10, 0), t=100.010
                f64::INFINITY,     // i=3: dropped
                0.199,             // i=4: < range_min, dropped
                10.001,            // i=5: > range_max, dropped
                f64::NEG_INFINITY, // i=6: dropped
                4.0,               // i=7: 3*pi -> (-4, 0, 0), t=100.035
            ],
            intensities: Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        };

        let scan = Scan::try_from(&laser)?;
        assert_eq!(scan.len(), 3);
        assert_eq!(scan.times(), &[100.0, 100.010, 100.035]);
        assert_eq!(scan.intensities(), Some(&[1.0, 3.0, 8.0][..]));
        let expected = [[0.0, -0.2, 0.0], [0.0, 10.0, 0.0], [-4.0, 0.0, 0.0]];
        assert!(max_point_error(scan.points(), &expected) < 1e-12);
        assert!(scan.points().iter().all(|p| p[2] == 0.0));

        // None intensities + clockwise negative angle_increment + zero range_min boundary.
        let cw = LaserScan {
            angle_min: FRAC_PI_2,
            angle_increment: -FRAC_PI_2,
            time_increment: 0.0,
            range_min: 0.0,
            range_max: 5.0,
            stamp: 2.0,
            ranges: vec![0.0, -0.01, 2.0, f64::NAN],
            intensities: None,
        };
        let cw_scan = cw.to_scan()?;
        assert_eq!(cw_scan.len(), 2);
        assert_eq!(cw_scan.intensities(), None);
        assert_eq!(cw_scan.times(), &[2.0, 2.0]);
        assert!(max_point_error(cw_scan.points(), &[[0.0, 0.0, 0.0], [0.0, -2.0, 0.0]]) < 1e-12);

        // Empty and all-invalid ranges produce empty scans.
        let mut empty_laser = cw.clone();
        empty_laser.ranges = vec![];
        assert!(empty_laser.to_scan()?.is_empty());
        let mut all_nan = cw.clone();
        all_nan.ranges = vec![f64::NAN, f64::INFINITY];
        assert!(all_nan.to_scan()?.is_empty());

        // Mismatched intensities length is rejected.
        let mut bad_int = laser.clone();
        bad_int.intensities = Some(vec![1.0, 2.0]);
        assert_eq!(
            bad_int.to_scan().unwrap_err(),
            LidarError::LengthMismatch {
                field: "intensities",
                expected: 8,
                got: 2,
            }
        );

        // Range bound validation: inverted, negative, NaN, inf.
        for (rmin, rmax) in [
            (5.0, 2.0),
            (-0.1, 5.0),
            (f64::NAN, 5.0),
            (0.1, f64::INFINITY),
        ] {
            let mut bad = laser.clone();
            bad.range_min = rmin;
            bad.range_max = rmax;
            assert!(matches!(
                bad.to_scan(),
                Err(LidarError::InvalidRangeBounds { .. })
            ));
        }

        // Scalar parameter finiteness & sweep endpoint overflow.
        for (mutate, expected_field) in [
            (
                (|l: &mut LaserScan| l.angle_min = f64::NAN) as fn(&mut LaserScan),
                "angle_min",
            ),
            (
                |l: &mut LaserScan| l.angle_increment = f64::INFINITY,
                "angle_increment",
            ),
            (
                |l: &mut LaserScan| l.time_increment = f64::NEG_INFINITY,
                "time_increment",
            ),
            (|l: &mut LaserScan| l.stamp = f64::NAN, "stamp"),
            (
                |l: &mut LaserScan| l.angle_increment = 1e308,
                "angle_increment",
            ),
            (
                |l: &mut LaserScan| l.time_increment = 1e308,
                "time_increment",
            ),
        ] {
            let mut bad = laser.clone();
            mutate(&mut bad);
            assert!(matches!(
                bad.to_scan(),
                Err(LidarError::NonFiniteParameter { field, .. }) if field == expected_field
            ));
        }
        Ok(())
    }

    #[test]
    fn planar_motion_keeps_planar_scan_planar_and_recovers_xy(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let t0 = 0.0;
        let t1 = 0.1;
        let n = 360usize;

        // Pure planar SE(2) motion: yaw about +Z and translation in XY only.
        let planar_delta = SE3F64::new(
            SO3F64::exp(Vec3F64::new(0.0, 0.0, 0.35)),
            Vec3F64::new(0.8, -0.3, 0.0),
        );
        let (u_gt, w_gt) = planar_delta.log();
        let gt_pose = |t: f64| SE3F64::exp(u_gt * (t / t1), w_gt * (t / t1));

        // Construct a rigid planar wall in world z = 0, observe each beam at its capture time.
        let mut world_pts = Vec::with_capacity(n);
        let mut sensor_pts = Vec::with_capacity(n);
        let mut times = Vec::with_capacity(n);
        for i in 0..n {
            let theta = i as f64 * (2.0 * PI / n as f64);
            let r = 5.0 + (i as f64 * 0.05).sin();
            let pw = Vec3F64::new(r * theta.cos(), r * theta.sin(), 0.0);
            let t_i = t0 + i as f64 * (t1 / n as f64);
            world_pts.push(pw);
            sensor_pts.push((gt_pose(t_i).inverse() * pw).to_array());
            times.push(t_i);
        }

        let scan = Scan::new(sensor_pts, times, None)?;
        let pose_at = constant_velocity(planar_delta, t0, t1)?;
        let t_ref = 0.05;
        let deskewed = scan.deskew(t_ref, pose_at);

        assert_eq!(deskewed.len(), n);
        assert_eq!(deskewed.intensities(), None);
        let expected: Vec<[f64; 3]> = world_pts
            .iter()
            .map(|&pw| (gt_pose(t_ref).inverse() * pw).to_array())
            .collect();
        assert!(max_point_error(deskewed.points(), &expected) < 1e-9);

        let mut max_z = 0.0_f64;
        for p in deskewed.points() {
            assert!(p[2].is_finite());
            if p[2].abs() > max_z {
                max_z = p[2].abs();
            }
        }
        assert!(
            max_z < 1e-15,
            "planar motion moved scan off z = 0 plane: max |z| = {max_z:e}"
        );
        Ok(())
    }
}
