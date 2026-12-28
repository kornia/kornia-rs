//! What the paths take: the frames of a TUM-RSVI recording and its gyro.

use kornia_3d::camera::FisheyeCamera;
use kornia_algebra::{Vec2F64, Vec3AF32, Vec3F64, SE3F64, SO3F64};
use std::error::Error;

/// The rolling-shutter camera of TUM-RSVI (`cam1`, 1280 × 1024 pixels).
pub const CAMERA: FisheyeCamera = FisheyeCamera {
    fx: 739.1654756101043,
    fy: 739.1438452683457,
    cx: 625.826167006398,
    cy: 517.3370973594253,
    k1: 0.019327620961435945,
    k2: 0.006784242994724914,
    k3: -0.008658628531456217,
    k4: 0.0051893686731546585,
};
/// Its line delay, seconds.
pub const LINE_DELAY: f64 = 29.4737e-6;
/// The row its reference poses are given at.
pub const MIDDLE_ROW: f64 = 511.5;

/// One image: its matches to the map and its reference pose.
pub struct Frame {
    /// Capture time of row 0, seconds.
    pub t_stamp: f64,
    /// Reference pose of the camera in the map, at the middle row.
    pub world_from_camera: SE3F64,
    /// Raw pixels, one per entry of `world`.
    pub pixels: Vec<Vec2F64>,
    /// Map points.
    pub world: Vec<Vec3AF32>,
}

/// The frames of one recording and its gyro.
pub struct Recording {
    pub frames: Vec<Frame>,
    pub gyro: GyroTrack,
}

/// The camera's orientation over time, integrated from gyro samples.
pub struct GyroTrack {
    times: Vec<f64>,
    rates: Vec<Vec3F64>,
    /// Orientation at each sample, in the frame of the first one.
    orientations: Vec<SO3F64>,
}

impl GyroTrack {
    /// Integrates `[t, wx, wy, wz]` samples, in order of time.
    pub fn new(samples: &[[f64; 4]]) -> Result<Self, Box<dyn Error>> {
        let times: Vec<f64> = samples.iter().map(|s| s[0]).collect();
        if times.is_empty() || !times.windows(2).all(|w| w[0] < w[1]) {
            return Err("gyro samples must be in strictly increasing order of time".into());
        }
        let rates: Vec<Vec3F64> = samples
            .iter()
            .map(|s| Vec3F64::new(s[1], s[2], s[3]))
            .collect();
        let mut orientations = vec![SO3F64::IDENTITY];
        for i in 1..times.len() {
            let mean_rate = (rates[i - 1] + rates[i]) * 0.5;
            let step = SO3F64::exp(mean_rate * (times[i] - times[i - 1]));
            orientations.push(orientations[i - 1] * step);
        }
        Ok(Self {
            times,
            rates,
            orientations,
        })
    }

    /// Orientation at time `t`, the rate being linear between two samples and
    /// constant outside them.
    pub fn rotation_at(&self, t: f64) -> SO3F64 {
        let i = self.times.partition_point(|&s| s <= t).saturating_sub(1);
        let dt = t - self.times[i];
        let mean_rate = match self.times.get(i + 1) {
            Some(next) if dt > 0.0 => {
                let slope = (self.rates[i + 1] - self.rates[i]) / (next - self.times[i]);
                self.rates[i] + slope * (0.5 * dt)
            }
            _ => self.rates[i],
        };
        self.orientations[i] * SO3F64::exp(mean_rate * dt)
    }
}
