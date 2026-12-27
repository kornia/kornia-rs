//! LiDAR sweeps: points with per-point time, planar laser scans, motion
//! compensation (deskew) and merging several sensors into one frame.
//!
//! A [`Scan`] is the common currency: a 3D lidar fills it directly, a 2D
//! lidar through [`LaserScan::to_scan`] (points at `z = 0`). Registration and
//! maps then treat both the same way.

use std::ops::RangeInclusive;

use crate::parallel::prelude::*;
use kornia_algebra::{Vec3F64, SE3F64};
use kornia_oxide_kernels::tsdf_core as tc;

use crate::pointcloud::PointCloud;

#[cfg(test)]
mod tests;

/// Below this `θ²` the deskew uses the series of its coefficients.
const SERIES_THETA2: f64 = 1.0 / 16.0;
/// Points per parallel task.
const PAR_CHUNK: usize = 4096;

/// [`Scan::deskew_first_per_voxel`] replays only the taken slots when the
/// table has at least this many slots per candidate. KITTI 07 at 0.5 m has
/// 13-29 (median 21), and there the replay is 2.7 ms faster per scan (#1682).
const SPARSE_RATIO: usize = 16;

/// Constant-velocity motion over a sweep: `exp(tau · [u; w])` at
/// `tau = (t − t_ref) / duration`.
struct ConstantVelocity {
    u: Vec3F64,
    w: Vec3F64,
    inv_dt: f64,
    t_ref: f64,
}

impl ConstantVelocity {
    fn new(delta: SE3F64, duration: f64, t_ref: f64) -> Self {
        let (u, w) = delta.log();
        let inv_dt = if duration.is_finite() && duration > 0.0 {
            1.0 / duration
        } else {
            0.0
        };
        Self {
            u,
            w,
            inv_dt,
            t_ref,
        }
    }

    /// `p`, measured at time `t`, moved to `t_ref`.
    #[inline(always)]
    fn apply(&self, p: &[f64; 3], t: f64) -> [f64; 3] {
        let (u, w) = (&self.u, &self.w);
        let tau = (t - self.t_ref) * self.inv_dt;
        let (wx, wy, wz) = (w.x * tau, w.y * tau, w.z * tau);
        let uu = [u.x * tau, u.y * tau, u.z * tau];
        let th2 = wx * wx + wy * wy + wz * wz;
        // a = sin θ / θ, b = (1 − cos θ) / θ², c = (θ − sin θ) / θ³.
        let (a, b, c) = if th2 < SERIES_THETA2 {
            series_abc(th2)
        } else {
            let th = th2.sqrt();
            let (s, co) = th.sin_cos();
            (s / th, (1.0 - co) / th2, (th - s) / (th2 * th))
        };
        let cross = |x: [f64; 3]| {
            [
                wy * x[2] - wz * x[1],
                wz * x[0] - wx * x[2],
                wx * x[1] - wy * x[0],
            ]
        };
        // R p = p + a (w × p) + b w × (w × p); V u = u + b (w × u) + c w × (w × u).
        let wp = cross(*p);
        let wwp = cross(wp);
        let wu = cross(uu);
        let wwu = cross(wu);
        std::array::from_fn(|k| p[k] + a * wp[k] + b * wwp[k] + uu[k] + b * wu[k] + c * wwu[k])
    }
}

/// A voxel key and a point.
type KeyedPoint = (u64, [f64; 3]);

/// [`Scan::deskew_first_per_voxel`]'s per-chunk state: the chunk's key
/// table, points the crop kept, first (key, point) per voxel, last key.
struct ChunkFirsts {
    seen: Vec<u64>,
    log2: u32,
    mask: usize,
    kept: usize,
    firsts: Vec<KeyedPoint>,
    last: u64,
}

/// Squared range bounds. A negative lower bound is no bound; `None` (keep
/// nothing) for a NaN bound or an end below the start (or below 0).
fn squared_bounds(range: &RangeInclusive<f64>) -> Option<(f64, f64)> {
    let lo = range.start().max(0.0);
    let hi = *range.end();
    if range.start().is_nan() || hi.is_nan() || hi < lo {
        return None;
    }
    Some((lo * lo, hi * hi))
}

/// Errors of scan construction.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum LidarError {
    /// A per-point attribute does not have one value per point.
    #[error("{name} has {got} values for {expected} points")]
    LengthMismatch {
        /// Attribute name.
        name: &'static str,
        /// Number of points.
        expected: usize,
        /// Number of values given.
        got: usize,
    },
    /// A point time is NaN or infinite.
    #[error("time of point {index} is not finite")]
    NonFiniteTime {
        /// Index of the first such point.
        index: usize,
    },
    /// A laser scan angle parameter is NaN or infinite.
    #[error("{field} is not finite")]
    NonFiniteAngle {
        /// Name of the invalid angle field.
        field: &'static str,
    },
}

/// One lidar sweep: points with a capture time each.
///
/// Points are in the sensor frame unless the scan came from
/// [`Scan::transformed`] or [`Scan::merge`]. `times[i]` is the capture time of
/// `points[i]` in seconds, relative to any fixed reference the caller picks
/// (usually the sweep start).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scan {
    points: Vec<[f64; 3]>,
    times: Vec<f64>,
    intensities: Option<Vec<f32>>,
}

impl Scan {
    /// A scan from points, their times and optional intensities.
    ///
    /// # Arguments
    ///
    /// * `points` - Points, metres.
    /// * `times` - Capture time of each point, seconds, finite.
    /// * `intensities` - One intensity per point, if the sensor gives them.
    ///
    /// # Errors
    ///
    /// [`LidarError::LengthMismatch`] if `times` or `intensities` does not
    /// have one value per point; [`LidarError::NonFiniteTime`] for a NaN or
    /// infinite time.
    pub fn new(
        points: Vec<[f64; 3]>,
        times: Vec<f64>,
        intensities: Option<Vec<f32>>,
    ) -> Result<Self, LidarError> {
        let check = |name, got| {
            if got == points.len() {
                Ok(())
            } else {
                Err(LidarError::LengthMismatch {
                    name,
                    expected: points.len(),
                    got,
                })
            }
        };
        check("times", times.len())?;
        if let Some(i) = &intensities {
            check("intensities", i.len())?;
        }
        if let Some(index) = times.iter().position(|t| !t.is_finite()) {
            return Err(LidarError::NonFiniteTime { index });
        }
        Ok(Self {
            points,
            times,
            intensities,
        })
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// `true` without points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The points.
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Per-point capture times, seconds.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Per-point intensities, if the sensor gives them.
    pub fn intensities(&self) -> Option<&[f32]> {
        self.intensities.as_deref()
    }

    /// Earliest and latest point time, `None` when empty.
    pub fn time_span(&self) -> Option<(f64, f64)> {
        let mut it = self.times.iter().copied();
        let first = it.next()?;
        Some(it.fold((first, first), |(lo, hi), t| (lo.min(t), hi.max(t))))
    }

    /// The points as a [`PointCloud`] (no colours or normals), for the
    /// voxel and filter ops.
    pub fn to_pointcloud(&self) -> PointCloud {
        PointCloud::new(self.points.clone(), None, None)
    }

    /// [`Self::to_pointcloud`] without copying: the point buffer moves.
    pub fn into_pointcloud(self) -> PointCloud {
        PointCloud::new(self.points, None, None)
    }

    /// The scan moved to the pose at `t_ref`: point `i` becomes
    /// `pose_at(t_ref)⁻¹ · pose_at(times[i]) · points[i]`, i.e. where the
    /// sensor would have seen it had the whole sweep been taken at `t_ref`.
    /// Times and intensities are kept.
    ///
    /// # Arguments
    ///
    /// * `t_ref` - Reference time, seconds, finite (a NaN one gives NaN
    ///   points).
    /// * `pose_at` - Sensor pose at a time, in any fixed frame (from IMU or
    ///   wheel odometry, or [`constant_velocity`]). Called once for `t_ref`
    ///   and once per point, in parallel.
    ///
    /// # Returns
    ///
    /// The deskewed scan, one point per input point.
    pub fn deskew<F>(&self, t_ref: f64, pose_at: F) -> Self
    where
        F: Fn(f64) -> SE3F64 + Sync,
    {
        let mut out = Self::default();
        self.deskew_into(t_ref, pose_at, &mut out);
        out
    }

    /// [`Self::deskew`] into `dst`, reusing its buffers: no allocation once
    /// `dst` has held a scan this large, with the same intensity presence.
    pub fn deskew_into<F>(&self, t_ref: f64, pose_at: F, dst: &mut Scan)
    where
        F: Fn(f64) -> SE3F64 + Sync,
    {
        self.reset_like(dst);
        let to_ref = motion_to(t_ref, pose_at);
        dst.points.par_extend(
            self.points
                .par_iter()
                .zip(self.times.par_iter())
                .with_min_len(PAR_CHUNK)
                .map(|(p, &t)| (to_ref(t) * Vec3F64::from_array(*p)).to_array()),
        );
        dst.times.extend_from_slice(&self.times);
        if let (Some(d), Some(src)) = (&mut dst.intensities, &self.intensities) {
            d.extend_from_slice(src);
        }
    }

    /// Empties `dst` (capacity kept), with intensities iff `self` has them.
    fn reset_like(&self, dst: &mut Scan) {
        dst.points.clear();
        dst.times.clear();
        match &self.intensities {
            Some(_) => dst.intensities.get_or_insert_with(Vec::new).clear(),
            None => dst.intensities = None,
        }
    }

    /// [`Self::deskew`] for a constant twist, fused with a range crop: the
    /// sensor moves by `delta` (pose at the end of a span of `duration`
    /// seconds in the frame of its start, as [`constant_velocity`]), and
    /// a point is kept when its deskewed range is in `range`. Kept points
    /// keep their times and intensities, in input order.
    ///
    /// Closed form: the SE(3) exponential of `τ · Log(delta)` is applied to
    /// each point directly (a series for its coefficients at small angles),
    /// with no pose built per point. This follows KISS-ICP's deskew and
    /// range crop (Vizzo et al., RA-L 2023; `DeSkewScan` then `Preprocess`)
    /// with two departures: the crop keeps both bounds (KISS-ICP drops a
    /// point exactly on either), and times are taken as given with an
    /// explicit `duration` and `t_ref` (KISS-ICP normalises them by the
    /// sweep's own min and max and always deskews to the end).
    ///
    /// # Arguments
    ///
    /// * `delta` - Sensor motion over `duration`: the pose at the end in the
    ///   frame of the start.
    /// * `duration` - Seconds `delta` spans. Not finite and positive means no
    ///   motion (a scan without per-beam times).
    /// * `t_ref` - Reference time, seconds, finite (a NaN one keeps
    ///   nothing).
    /// * `range` - Kept deskewed ranges, metres. A negative start is no lower
    ///   bound; a NaN bound, or an end below the start or below 0, keeps
    ///   nothing.
    ///
    /// # Returns
    ///
    /// The kept points, deskewed, with their times and intensities.
    ///
    /// ```
    /// use kornia_3d::lidar::Scan;
    /// use kornia_algebra::{Vec3F64, SE3F64};
    ///
    /// let scan = Scan::new(vec![[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]], vec![0.0, 0.1], None)?;
    /// // 1 m forward over the 0.1 s sweep; deskew to the sweep end.
    /// let delta = SE3F64::exp(Vec3F64::new(1.0, 0.0, 0.0), Vec3F64::ZERO);
    /// let out = scan.deskew_constant_velocity(delta, 0.1, 0.1, 0.5..=100.0);
    /// // The first point was seen 1 m earlier: it is now 1 m closer.
    /// assert!((out.points()[0][0] - 1.0).abs() < 1e-12);
    /// assert_eq!(out.points()[1], [0.0, 3.0, 0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn deskew_constant_velocity(
        &self,
        delta: SE3F64,
        duration: f64,
        t_ref: f64,
        range: RangeInclusive<f64>,
    ) -> Self {
        let mut out = Self::default();
        self.deskew_constant_velocity_into(delta, duration, t_ref, range, &mut out);
        out
    }

    /// [`Self::deskew_constant_velocity`] into `dst`, reusing its buffers:
    /// once `dst` has held a scan this large (with the same intensity
    /// presence), the only allocations are two scratch vectors per 4096-point
    /// chunk and their list.
    pub fn deskew_constant_velocity_into(
        &self,
        delta: SE3F64,
        duration: f64,
        t_ref: f64,
        range: RangeInclusive<f64>,
        dst: &mut Scan,
    ) {
        self.reset_like(dst);
        let motion = ConstantVelocity::new(delta, duration, t_ref);
        let Some((lo2, hi2)) = squared_bounds(&range) else {
            return;
        };
        let parts = self.par_deskew_crop(
            &motion,
            (lo2, hi2),
            |len| (Vec::with_capacity(len), Vec::with_capacity(len)),
            |(pts, kept): &mut (Vec<[f64; 3]>, Vec<usize>), i, q| {
                pts.push(q);
                kept.push(i);
            },
            |part| part,
        );
        let total = parts.iter().map(|(p, _)| p.len()).sum();
        dst.points.reserve(total);
        dst.times.reserve(total);
        for (pts, kept) in parts {
            dst.points.extend_from_slice(&pts);
            dst.times.extend(kept.iter().map(|&i| self.times[i]));
            if let (Some(d), Some(src)) = (&mut dst.intensities, &self.intensities) {
                d.extend(kept.iter().map(|&i| src[i]));
            }
        }
    }

    /// [`first_per_voxel`](crate::voxel::first_per_voxel) of
    /// [`Self::deskew_constant_velocity`]'s points, in one parallel pass:
    /// each chunk deskews, crops and keeps the first point of each voxel it
    /// meets, so only those reach the serial table. Same points, same order.
    ///
    /// # Arguments
    ///
    /// * `delta`, `duration`, `t_ref`, `range` - as in
    ///   [`Self::deskew_constant_velocity`].
    /// * `voxel_size` - edge of the cubic voxels, as in `first_per_voxel`.
    ///
    /// # Returns
    ///
    /// The deskewed, cropped points, one per occupied voxel.
    ///
    /// # Example
    ///
    /// ```
    /// use kornia_3d::lidar::Scan;
    /// use kornia_3d::voxel::first_per_voxel;
    /// use kornia_algebra::SE3F64;
    ///
    /// let scan = Scan::new(vec![[1.0, 0.0, 0.0], [1.1, 0.0, 0.0], [3.0, 0.0, 0.0]], vec![0.0, 0.5, 1.0], None)?;
    /// let fused = scan.deskew_first_per_voxel(SE3F64::IDENTITY, 1.0, 1.0, 0.0..=10.0, 1.0)?;
    /// let frame = scan.deskew_constant_velocity(SE3F64::IDENTITY, 1.0, 1.0, 0.0..=10.0);
    /// assert_eq!(fused, first_per_voxel(frame.points(), 1.0)?);
    /// assert_eq!(fused.len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`VoxelError::InvalidVoxelSize`](crate::voxel::VoxelError) if
    /// `voxel_size` is not finite and positive.
    pub fn deskew_first_per_voxel(
        &self,
        delta: SE3F64,
        duration: f64,
        t_ref: f64,
        range: RangeInclusive<f64>,
        voxel_size: f64,
    ) -> Result<Vec<[f64; 3]>, crate::voxel::VoxelError> {
        let layout = crate::voxel::VoxelLayout::new(voxel_size, [0.0; 3])?;
        let motion = ConstantVelocity::new(delta, duration, t_ref);
        let Some((lo2, hi2)) = squared_bounds(&range) else {
            return Ok(Vec::new());
        };
        // Per chunk: the number of points the crop keeps, and the first
        // (key, point) of each voxel, in input order.
        let parts = self.par_deskew_crop(
            &motion,
            (lo2, hi2),
            |len| {
                let slots = (2 * len).next_power_of_two();
                ChunkFirsts {
                    seen: vec![tc::EMPTY_KEY; slots],
                    log2: slots.trailing_zeros(),
                    mask: slots - 1,
                    kept: 0,
                    firsts: Vec::new(),
                    last: tc::EMPTY_KEY,
                }
            },
            |c: &mut ChunkFirsts, _, q| {
                c.kept += 1;
                let Some(key) = crate::voxel::voxel_key(&layout, &q) else {
                    return;
                };
                if key == c.last {
                    return;
                }
                c.last = key;
                if crate::voxel::claim_slot(&mut c.seen, c.log2, c.mask, key).is_some() {
                    c.firsts.push((key, q));
                }
            },
            |c| (c.kept, c.firsts),
        );
        let kept: usize = parts.iter().map(|(k, _)| k).sum();
        let cands: Vec<KeyedPoint> = parts.into_iter().flat_map(|(_, f)| f).collect();
        let keyed = cands.iter().enumerate().map(|(j, &(k, _))| (k, j));
        // Few candidates against the table: replay only the taken slots.
        if SPARSE_RATIO * cands.len() <= (2 * kept).next_power_of_two() {
            let keyed: Vec<(u64, usize)> = keyed.collect();
            return Ok(crate::voxel::first_slots_sparse(kept, &keyed)
                .into_iter()
                .map(|j| cands[j].1)
                .collect());
        }
        Ok(crate::voxel::first_slots(kept, keyed)
            .map(|j| cands[j].1)
            .collect())
    }

    /// Deskews and range-crops the points in parallel chunks of
    /// [`PAR_CHUNK`]: per chunk, `init(len)`, then `keep(state, i, q)` for
    /// each kept point `i` (deskewed to `q`) in input order, then `finish`.
    /// Results in chunk order.
    fn par_deskew_crop<S, U: Send>(
        &self,
        motion: &ConstantVelocity,
        (lo2, hi2): (f64, f64),
        init: impl Fn(usize) -> S + Sync + Send,
        keep: impl Fn(&mut S, usize, [f64; 3]) + Sync + Send,
        finish: impl Fn(S) -> U + Sync + Send,
    ) -> Vec<U> {
        let n = self.len();
        (0..n)
            .into_par_iter()
            .step_by(PAR_CHUNK)
            .map(|start| {
                let end = (start + PAR_CHUNK).min(n);
                let mut state = init(end - start);
                for i in start..end {
                    let q = motion.apply(&self.points[i], self.times[i]);
                    let r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                    if r2 >= lo2 && r2 <= hi2 {
                        keep(&mut state, i, q);
                    }
                }
                finish(state)
            })
            .collect()
    }

    /// This scan expressed in another frame, times and intensities kept.
    ///
    /// # Arguments
    ///
    /// * `base_t_sensor` - Pose of the scan's frame in the target frame.
    ///
    /// # Returns
    ///
    /// The scan with every point mapped by `base_t_sensor`.
    pub fn transformed(&self, base_t_sensor: SE3F64) -> Self {
        Self {
            points: {
                let mut v = Vec::with_capacity(self.len());
                transform_into(&mut v, &self.points, base_t_sensor);
                v
            },
            times: self.times.clone(),
            intensities: self.intensities.clone(),
        }
    }

    /// Several sensors' scans in one frame: each scan is mapped by its
    /// `base_t_sensor` extrinsic and appended in order. All times must share
    /// one clock. Intensities are kept when every non-empty scan has them.
    ///
    /// # Arguments
    ///
    /// * `scans` - Each scan with its `base_t_sensor` extrinsic.
    ///
    /// # Returns
    ///
    /// One scan in the base frame, inputs in order.
    ///
    /// ```
    /// use kornia_3d::lidar::Scan;
    /// use kornia_algebra::{Vec3F64, SE3F64, SO3F64};
    ///
    /// let front = Scan::new(vec![[1.0, 0.0, 0.0]], vec![0.0], None)?;
    /// let rear = Scan::new(vec![[1.0, 0.0, 0.0]], vec![0.05], None)?;
    /// let yaw_pi = SO3F64::exp(Vec3F64::new(0.0, 0.0, std::f64::consts::PI));
    /// let both = Scan::merge(&[
    ///     (&front, SE3F64::new(SO3F64::IDENTITY, Vec3F64::new(0.5, 0.0, 0.0))),
    ///     (&rear, SE3F64::new(yaw_pi, Vec3F64::new(-0.5, 0.0, 0.0))),
    /// ]);
    /// assert_eq!(both.len(), 2);
    /// assert!((both.points()[1][0] + 1.5).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn merge(scans: &[(&Scan, SE3F64)]) -> Self {
        let n = scans.iter().map(|(s, _)| s.len()).sum();
        let keep_i = n > 0
            && scans
                .iter()
                .all(|(s, _)| s.is_empty() || s.intensities.is_some());
        let mut out = Self {
            points: Vec::with_capacity(n),
            times: Vec::with_capacity(n),
            intensities: keep_i.then(|| Vec::with_capacity(n)),
        };
        for (scan, base_t_sensor) in scans {
            transform_into(&mut out.points, &scan.points, *base_t_sensor);
            out.times.extend_from_slice(&scan.times);
            if let (Some(dst), Some(src)) = (&mut out.intensities, &scan.intensities) {
                dst.extend_from_slice(src);
            }
        }
        out
    }
}

/// Appends `pose · p` for every point, in order. Not `linalg::transform_points3d`:
/// that one is serial and needs a pre-sized output.
fn transform_into(dst: &mut Vec<[f64; 3]>, points: &[[f64; 3]], pose: SE3F64) {
    dst.par_extend(
        points
            .par_iter()
            .with_min_len(PAR_CHUNK)
            .map(|p| (pose * Vec3F64::from_array(*p)).to_array()),
    );
}

/// The rigid motion `t ↦ pose_at(t_ref)⁻¹ · pose_at(t)`: it takes what a moving
/// sensor saw at time `t` to where the sensor would have seen it at `t_ref`.
/// The convention of [`Scan::deskew`] and of [`crate::rolling_shutter`].
pub(crate) fn motion_to<F>(t_ref: f64, pose_at: F) -> impl Fn(f64) -> SE3F64
where
    F: Fn(f64) -> SE3F64,
{
    let ref_inv = pose_at(t_ref).inverse();
    move |t| ref_inv * pose_at(t)
}

/// Pose at time `t` for a constant twist that moves the sensor from the
/// identity at `t0` to `delta` at `t1`: `Exp(s · Log(delta))` with
/// `s = (t − t0) / (t1 − t0)`. `delta` is the pose at `t1` in the frame of
/// the pose at `t0` (`pose(t0)⁻¹ · pose(t1)`); with no IMU the usual choice
/// is the previous sweep's motion. Unless `t1 > t0` (both finite) there is
/// no motion (`s = 0`), the same rule as the `duration` of
/// [`Scan::deskew_constant_velocity`].
///
/// The same pose as `SE3F64::interpolate(&SE3F64::IDENTITY, &delta, s)`,
/// with `Log(delta)` computed once instead of per call.
///
/// # Arguments
///
/// * `delta` - Pose at `t1` in the frame of the pose at `t0`.
/// * `t0`, `t1` - Start and end times of `delta`, seconds.
///
/// # Returns
///
/// The pose at a time, relative to the pose at `t0`.
pub fn constant_velocity(delta: SE3F64, t0: f64, t1: f64) -> impl Fn(f64) -> SE3F64 + Sync {
    let (upsilon, omega) = delta.log();
    let dt = t1 - t0;
    let valid_span = dt.is_finite() && dt > 0.0;
    let inv_dt = 1.0 / dt;
    let finite_inv_dt = (valid_span && inv_dt.is_finite()).then_some(inv_dt);
    move |t| {
        let s = match finite_inv_dt {
            Some(inv_dt) => (t - t0) * inv_dt,
            // A tiny positive duration can have an infinite reciprocal.
            None if valid_span => (t - t0) / dt,
            None => return SE3F64::IDENTITY,
        };
        SE3F64::exp(upsilon * s, omega * s)
    }
}

/// A planar laser scan: the fields of ROS `sensor_msgs/LaserScan` that
/// geometry needs (no ROS types).
///
/// Beam `i` points at `angle_min + i · angle_increment` (counter-clockwise
/// from +x, in the sensor's xy plane) and is taken at `i · time_increment`
/// seconds after the scan start.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaserScan {
    /// Angle of the first beam, radians.
    pub angle_min: f32,
    /// Angle between beams, radians.
    pub angle_increment: f32,
    /// Time between beams, seconds.
    pub time_increment: f32,
    /// Shortest valid range, metres.
    pub range_min: f32,
    /// Longest valid range, metres.
    pub range_max: f32,
    /// One range per beam, metres.
    pub ranges: Vec<f32>,
    /// One intensity per beam, or empty.
    pub intensities: Vec<f32>,
}

impl LaserScan {
    /// The valid beams as a [`Scan`] at `z = 0`, beam order kept.
    ///
    /// A beam is valid when its range is finite and in
    /// `[range_min, range_max]`.
    ///
    /// # Returns
    ///
    /// One point per valid beam, timed from the scan start, with its
    /// intensity if the scan has them.
    ///
    /// ```
    /// use kornia_3d::lidar::LaserScan;
    ///
    /// let laser = LaserScan {
    ///     angle_min: 0.0,
    ///     angle_increment: std::f32::consts::FRAC_PI_2,
    ///     time_increment: 0.001,
    ///     range_min: 0.1,
    ///     range_max: 10.0,
    ///     ranges: vec![1.0, f32::NAN, 2.0],
    ///     intensities: vec![],
    /// };
    /// let scan = laser.to_scan()?;
    /// assert_eq!(scan.len(), 2); // the NaN beam is dropped
    /// assert!((scan.points()[1][0] + 2.0).abs() < 1e-6); // beam 2 at 180°
    /// assert_eq!(scan.times()[1], 2.0 * 0.001f32 as f64);
    /// # Ok::<(), kornia_3d::lidar::LidarError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`LidarError::LengthMismatch`] if `intensities` is neither empty nor
    /// one per beam; [`LidarError::NonFiniteTime`] if the scan has beams and
    /// `time_increment` is not finite; [`LidarError::NonFiniteAngle`] if
    /// `angle_min` or `angle_increment` is not finite, even for an empty scan.
    pub fn to_scan(&self) -> Result<Scan, LidarError> {
        let n = self.ranges.len();
        let with_i = !self.intensities.is_empty();
        if with_i && self.intensities.len() != n {
            return Err(LidarError::LengthMismatch {
                name: "intensities",
                expected: n,
                got: self.intensities.len(),
            });
        }
        if !self.time_increment.is_finite() && n > 0 {
            return Err(LidarError::NonFiniteTime { index: 0 });
        }
        if !self.angle_min.is_finite() {
            return Err(LidarError::NonFiniteAngle { field: "angle_min" });
        }
        if !self.angle_increment.is_finite() {
            return Err(LidarError::NonFiniteAngle {
                field: "angle_increment",
            });
        }
        let mut points = Vec::with_capacity(n);
        let mut times = Vec::with_capacity(n);
        let mut intensities = with_i.then(|| Vec::with_capacity(n));
        for (i, &r) in self.ranges.iter().enumerate() {
            if !(r.is_finite() && r >= self.range_min && r <= self.range_max) {
                continue;
            }
            let a = self.angle_min as f64 + i as f64 * self.angle_increment as f64;
            let (s, c) = a.sin_cos();
            points.push([r as f64 * c, r as f64 * s, 0.0]);
            times.push(i as f64 * self.time_increment as f64);
            if let Some(v) = &mut intensities {
                v.push(self.intensities[i]);
            }
        }
        Ok(Scan {
            points,
            times,
            intensities,
        })
    }
}

/// Taylor series of `sin θ / θ`, `(1 − cos θ) / θ²`, `(θ − sin θ) / θ³` in
/// `θ²` to `θ¹⁰`: below `θ² = 1/16` the truncation is under 1e-17, and it
/// costs no `sin_cos` or division. kornia-algebra's SO3 Jacobian
/// coefficients switch to a series only below `θ² = 1e-4` and call `sin`/`cos`
/// above it; for a sweep rotating under 0.25 rad every point takes the series
/// unless `t_ref` lies far outside the sweep.
#[inline(always)]
fn series_abc(th2: f64) -> (f64, f64, f64) {
    // 1/n! for n = 1..=13.
    const F: [f64; 13] = [
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    // Σ_k (−θ²)^k / (2k + n)!, k = 0..=5, Horner.
    let h = |n: usize| {
        let x = -th2;
        F[n - 1] + x * (F[n + 1] + x * (F[n + 3] + x * (F[n + 5] + x * (F[n + 7] + x * F[n + 9]))))
    };
    (h(1), h(2), h(3))
}
