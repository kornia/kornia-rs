//! `Pose3d` is stored as a translation `[x, y, z]` and a rotation quaternion `[x, y, z, w]`.

use kornia_algebra::{Mat3F64, QuatF64, Vec3F64, SO3F64};
use serde::{de, ser, Deserialize, Deserializer, Serialize, Serializer};

use crate::pose::Pose3d;

/// Allowed error in a stored quaternion's length.
const QUAT_TOL: f64 = 1e-3;
/// Allowed drift of an in-memory matrix from a true rotation.
const MATRIX_TOL: f64 = 1e-6;

#[derive(Serialize, Deserialize)]
#[serde(rename = "Pose3d")]
struct PoseRepr {
    translation: [f64; 3],
    rotation: [f64; 4],
}

impl Serialize for Pose3d {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.rotation.is_rotation(MATRIX_TOL) {
            return Err(ser::Error::custom("rotation is not a rotation matrix"));
        }
        let t = self.translation;
        if ![t.x, t.y, t.z].iter().all(|v| v.is_finite()) {
            return Err(ser::Error::custom("translation is not finite"));
        }

        PoseRepr {
            translation: [t.x, t.y, t.z],
            rotation: SO3F64::from_matrix(&self.rotation).to_array(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Pose3d {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let repr = PoseRepr::deserialize(deserializer)?;
        let [x, y, z, w] = repr.rotation;
        let norm = (x * x + y * y + z * z + w * w).sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > QUAT_TOL {
            return Err(de::Error::custom("rotation is not a unit quaternion"));
        }
        let [tx, ty, tz] = repr.translation;
        if ![tx, ty, tz].iter().all(|v| v.is_finite()) {
            return Err(de::Error::custom("translation is not finite"));
        }
        let quat = QuatF64::from_xyzw(x / norm, y / norm, z / norm, w / norm);
        Ok(Pose3d::new(
            Mat3F64::from_quat(quat),
            Vec3F64::new(tx, ty, tz),
        ))
    }
}
