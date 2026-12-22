//! Pinhole depth cameras, their host constants, and observations.

use kornia_image::{Image, ImageSize};
use kornia_oxide_kernels::tsdf_core as tc;

use super::{DepthRange, TsdfError};
use crate::camera::PinholeCamera;
use crate::depth::kernels::Intrinsics32;
use crate::depth::{check_host, DepthImage};
use crate::pose::Pose3d;

/// Largest image side: pixel coordinates stay exact in `f32`.
const MAX_SIDE: usize = 1 << 24;
/// Largest pixel count: pixel indices and counts are `u32` and stay below
/// `2^31` (stricter than the depth module's `2^32`), so the device's `w * h`
/// and grid-stride loops never wrap.
const MAX_PIXELS: u64 = (u32::MAX / 2) as u64;

/// Rejects sizes whose pixel coordinates or indices would not be exact.
pub(crate) fn check_image_size(size: ImageSize) -> Result<(), TsdfError> {
    let ok = size.width >= 1
        && size.height >= 1
        && size.width <= MAX_SIDE
        && size.height <= MAX_SIDE
        && (size.width as u64) * (size.height as u64) <= MAX_PIXELS;
    if ok {
        Ok(())
    } else {
        Err(TsdfError::InvalidParameter {
            field: "size",
            value: (size.width as f64) * (size.height as f64),
        })
    }
}

/// `f32` pinhole constants of an undistorted camera: the depth module's
/// rule ([`Intrinsics32`]) plus positive focal lengths, which the TSDF
/// projection needs.
pub(crate) fn pinhole_constants(camera: &PinholeCamera) -> Result<Intrinsics32, TsdfError> {
    let (fx, fy, cx, cy) = (camera.fx, camera.fy, camera.cx, camera.cy);
    let bad = TsdfError::InvalidIntrinsics { fx, fy, cx, cy };
    // NaN-false
    if !(fx > 0.0 && fy > 0.0) {
        return Err(bad);
    }
    let k = Intrinsics32::new(camera).map_err(|_| bad)?;
    if [camera.k1, camera.k2, camera.p1, camera.p2]
        .iter()
        .any(|&d| d != 0.0)
    {
        return Err(TsdfError::DistortedCamera);
    }
    Ok(k)
}

/// A pinhole depth camera: intrinsics (no distortion), image size and the
/// kept depth range.
#[derive(Debug, Clone)]
pub struct PinholeSensor {
    camera: PinholeCamera,
    size: ImageSize,
    range: DepthRange,
    k: Intrinsics32,
}

impl PinholeSensor {
    /// Validates a pinhole sensor.
    ///
    /// # Arguments
    ///
    /// * `camera` - Intrinsics; distortion must be zero.
    /// * `size` - Depth (and colour) image size, sides in `[1, 2^24]` and
    ///   fewer than `2^31` pixels.
    /// * `range` - Kept depth interval (camera z, metres).
    ///
    /// # Returns
    ///
    /// The sensor.
    ///
    /// # Errors
    ///
    /// [`TsdfError::InvalidIntrinsics`], [`TsdfError::DistortedCamera`] or
    /// [`TsdfError::InvalidParameter`] (size, range).
    pub fn new(
        camera: &PinholeCamera,
        size: ImageSize,
        range: DepthRange,
    ) -> Result<Self, TsdfError> {
        let k = pinhole_constants(camera)?;
        check_image_size(size)?;
        range.validate()?;
        Ok(Self {
            camera: camera.clone(),
            size,
            range,
            k,
        })
    }

    /// Image size.
    pub fn size(&self) -> ImageSize {
        self.size
    }

    /// Intrinsics.
    pub fn camera(&self) -> &PinholeCamera {
        &self.camera
    }

    /// Kept depth interval.
    pub fn range(&self) -> DepthRange {
        self.range
    }

    pub(crate) fn params(
        &self,
        sensor_from_volume: tc::Rigid,
        volume_from_sensor: tc::Rigid,
        mpu: f32,
    ) -> tc::PinholeParams {
        let k = self.k;
        tc::PinholeParams {
            sensor_from_volume,
            volume_from_sensor,
            fx: k.fx,
            fy: k.fy,
            cx: k.cx,
            cy: k.cy,
            inv_fx: k.inv_fx,
            inv_fy: k.inv_fy,
            width: self.size.width as u32,
            height: self.size.height as u32,
            width_f: self.size.width as f32,
            height_f: self.size.height as f32,
            mpu,
            range_min: self.range.min,
            range_max: self.range.max,
        }
    }
}

/// A borrowed depth image of either sample type.
#[derive(Clone, Copy)]
pub enum DepthRef<'a> {
    /// Integer units (`meter` per metre), `0` = missing.
    U16(&'a DepthImage<u16>),
    /// Floating point, non-finite or `<= 0` = missing.
    F32(&'a DepthImage<f32>),
}

/// Evaluates `$body` with `$d` bound to the depth samples of a
/// [`DepthRef`] (`&[u16]` or `&[f32]`). Not a closure: `?` and `return` in
/// `$body` leave the enclosing function.
macro_rules! with_depth {
    ($depth:expr, |$d:ident| $body:expr) => {
        match $depth {
            $crate::tsdf::DepthRef::U16(x) => {
                let $d = x.image().as_slice();
                $body
            }
            $crate::tsdf::DepthRef::F32(x) => {
                let $d = x.image().as_slice();
                $body
            }
        }
    };
}
pub(crate) use with_depth;

impl<'a> From<&'a DepthImage<u16>> for DepthRef<'a> {
    fn from(d: &'a DepthImage<u16>) -> Self {
        Self::U16(d)
    }
}

impl<'a> From<&'a DepthImage<f32>> for DepthRef<'a> {
    fn from(d: &'a DepthImage<f32>) -> Self {
        Self::F32(d)
    }
}

impl DepthRef<'_> {
    /// Image size.
    pub fn size(&self) -> ImageSize {
        match self {
            Self::U16(d) => d.size(),
            Self::F32(d) => d.size(),
        }
    }

    pub(crate) fn metres_per_unit(&self) -> f32 {
        match self {
            Self::U16(d) => d.metres_per_unit(),
            Self::F32(d) => d.metres_per_unit(),
        }
    }

    pub(crate) fn check_host(&self) -> Result<(), TsdfError> {
        match self {
            Self::U16(d) => Ok(check_host(d.image())?),
            Self::F32(d) => Ok(check_host(d.image())?),
        }
    }
}

/// One sensor's measurement in a [`super::TsdfVolume`] step.
#[derive(Clone, Copy)]
pub struct SensorObservation<'a> {
    /// The sensor.
    pub sensor: &'a PinholeSensor,
    /// Sensor pose in the volume frame.
    pub volume_from_sensor: Pose3d,
    /// Depth image (camera z) of the sensor's size.
    pub depth: DepthRef<'a>,
    /// Registered colour of the depth's size.
    pub color: Option<&'a Image<u8, 3>>,
}

/// Rejects a sensor's image of the wrong size and device images.
pub(crate) fn check_observation(
    sensor: &PinholeSensor,
    depth: &DepthRef<'_>,
    color: Option<&Image<u8, 3>>,
) -> Result<(), TsdfError> {
    let expected = sensor.size();
    if depth.size() != expected {
        return Err(TsdfError::SizeMismatch {
            expected,
            got: depth.size(),
        });
    }
    depth.check_host()?;
    if let Some(c) = color {
        if c.size() != expected {
            return Err(TsdfError::SizeMismatch {
                expected,
                got: c.size(),
            });
        }
        check_host(c)?;
    }
    Ok(())
}
