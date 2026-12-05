//! LiDAR sweeps: points with per-point time, planar laser scans, motion
//! compensation (deskew) and merging several sensors into one frame.
//!
//! A [`Scan`] is the common currency: a 3D lidar fills it directly, a 2D
//! lidar through [`LaserScan::to_scan`] (points at `z = 0`). Registration and
//! maps then treat both the same way.

use kornia_algebra::{Vec3F64, SE3F64};
use rayon::prelude::*;

#[cfg(test)]
mod tests;

/// Errors of scan construction.
#[derive(Debug, thiserror::Error, PartialEq)]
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
}

/// One lidar sweep in the sensor frame.
///
/// `times[i]` is the capture time of `points[i]` in seconds, relative to any
/// fixed reference the caller picks (usually the sweep start).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scan {
    points: Vec<[f64; 3]>,
    times: Vec<f64>,
    intensities: Option<Vec<f32>>,
}

impl Scan {
    /// A scan from points, their times and optional intensities.
    ///
    /// # Errors
    ///
    /// [`LidarError::LengthMismatch`] if `times` or `intensities` does not
    /// have one value per point.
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

    /// The points, sensor frame.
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

    /// The points moved to the pose at `t_ref`: point `i` becomes
    /// `pose_at(t_ref)⁻¹ · pose_at(times[i]) · points[i]`, i.e. where the
    /// sensor would have seen it had the whole sweep been taken at `t_ref`.
    ///
    /// `pose_at` maps a time to the sensor pose in any fixed frame (from IMU
    /// or wheel odometry, or [`constant_velocity`]). It is called once per
    /// point, in parallel.
    pub fn deskew<F>(&self, t_ref: f64, pose_at: F) -> Vec<[f64; 3]>
    where
        F: Fn(f64) -> SE3F64 + Sync,
    {
        let ref_inv = pose_at(t_ref).inverse();
        self.points
            .par_iter()
            .zip(self.times.par_iter())
            .with_min_len(1024)
            .map(|(p, &t)| {
                let q = (ref_inv * pose_at(t)) * Vec3F64::from_array(*p);
                [q.x, q.y, q.z]
            })
            .collect()
    }

    /// [`Self::deskew`] with [`constant_velocity`]`(delta, t0, t1)` (`t0 != t1`),
    /// in closed form, fused with a range crop: a point is kept when its
    /// deskewed range `r` has `min_range < r < max_range`, input order kept.
    /// No pose exponential per point: the SE(3) exponential is applied to the
    /// point directly, with a series for its coefficients at small angles.
    pub fn deskew_constant_velocity(
        &self,
        delta: &SE3F64,
        t0: f64,
        t1: f64,
        t_ref: f64,
        min_range: f64,
        max_range: f64,
    ) -> Vec<[f64; 3]> {
        let (u, w) = delta.log();
        let inv_dt = 1.0 / (t1 - t0);
        let (lo2, hi2) = (min_range * min_range, max_range * max_range);
        const CHUNK: usize = 8192;
        let parts: Vec<Vec<[f64; 3]>> = self
            .points
            .par_chunks(CHUNK)
            .zip(self.times.par_chunks(CHUNK))
            .map(|(ps, ts)| {
                let mut out = Vec::with_capacity(ps.len());
                for (p, &t) in ps.iter().zip(ts) {
                    // exp(tau * [u; w]) applied to p, tau = (t - t_ref) / (t1 - t0).
                    let tau = (t - t_ref) * inv_dt;
                    let (wx, wy, wz) = (w.x * tau, w.y * tau, w.z * tau);
                    let (ux, uy, uz) = (u.x * tau, u.y * tau, u.z * tau);
                    let th2 = wx * wx + wy * wy + wz * wz;
                    // a = sin θ / θ, b = (1 − cos θ) / θ², c = (θ − sin θ) / θ³.
                    let (a, b, c) = if th2 < 0.0625 {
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
                    let uu = [ux, uy, uz];
                    let wu = cross(uu);
                    let wwu = cross(wu);
                    let q = [
                        p[0] + a * wp[0] + b * wwp[0] + uu[0] + b * wu[0] + c * wwu[0],
                        p[1] + a * wp[1] + b * wwp[1] + uu[1] + b * wu[1] + c * wwu[1],
                        p[2] + a * wp[2] + b * wwp[2] + uu[2] + b * wu[2] + c * wwu[2],
                    ];
                    let r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
                    if r2 > lo2 && r2 < hi2 {
                        out.push(q);
                    }
                }
                out
            })
            .collect();
        parts.concat()
    }

    /// This scan expressed in another frame: points mapped by `base_t_sensor`,
    /// times and intensities kept.
    pub fn transformed(&self, base_t_sensor: &SE3F64) -> Self {
        let points = self
            .points
            .par_iter()
            .with_min_len(4096)
            .map(|p| {
                let q = *base_t_sensor * Vec3F64::from_array(*p);
                [q.x, q.y, q.z]
            })
            .collect();
        Self {
            points,
            times: self.times.clone(),
            intensities: self.intensities.clone(),
        }
    }

    /// Several sensors' scans in one frame: each scan is mapped by its
    /// `base_t_sensor` extrinsic and appended in order. Intensities are kept
    /// only if every scan has them. All times must share one clock.
    pub fn merge(scans: &[(&Scan, SE3F64)]) -> Self {
        let n = scans.iter().map(|(s, _)| s.len()).sum();
        let keep_i = scans.iter().all(|(s, _)| s.intensities.is_some());
        let mut out = Self {
            points: Vec::with_capacity(n),
            times: Vec::with_capacity(n),
            intensities: keep_i.then(|| Vec::with_capacity(n)),
        };
        for (scan, base_t_sensor) in scans {
            let moved = scan.transformed(base_t_sensor);
            out.points.extend_from_slice(&moved.points);
            out.times.extend_from_slice(&moved.times);
            if let (Some(dst), Some(src)) = (&mut out.intensities, &moved.intensities) {
                dst.extend_from_slice(src);
            }
        }
        out
    }
}

/// Pose at time `t` for a constant twist that moves the sensor from the
/// identity at `t0` to `delta` at `t1` (`t0 != t1`): `Exp(s · Log(delta))`
/// with `s = (t − t0) / (t1 − t0)`. The usual deskew model when no IMU is
/// available: `delta` is the previous sweep's motion.
pub fn constant_velocity(delta: &SE3F64, t0: f64, t1: f64) -> impl Fn(f64) -> SE3F64 + Sync {
    let (upsilon, omega) = delta.log();
    let inv_dt = 1.0 / (t1 - t0);
    move |t| {
        let s = (t - t0) * inv_dt;
        SE3F64::exp(upsilon * s, omega * s)
    }
}

/// A planar laser scan, ROS `sensor_msgs/LaserScan` layout.
///
/// Beam `i` points at `angle_min + i · angle_increment` (counter-clockwise
/// from +x, in the sensor's xy plane) and is taken at `i · time_increment`
/// seconds after the scan start.
#[derive(Debug, Clone, PartialEq)]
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
    /// # Errors
    ///
    /// [`LidarError::LengthMismatch`] if `intensities` is neither empty nor
    /// one per beam.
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
/// costs no `sin_cos` or division.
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
