//! Serialized form of [`Pose3d`]; the format is documented on the type.

use super::{Pose3d, Pose3dError};
use kornia_algebra::{QuatF64, Vec3F64, SO3F64};
use serde::{de, ser, Deserialize, Deserializer, Serialize, Serializer};

/// Largest `max |RᵀR - I|` and `|det R - 1|` accepted when saving. Loose enough
/// for a rotation rounded through `f32`.
const SAVE_ROTATION_TOL: f64 = 1e-6;

/// Largest `| |q| - 1 |` accepted when loading. Loose enough for a quaternion
/// written with four decimals, e.g. `[0, 0, 0.7071, 0.7071]`.
const LOAD_QUATERNION_NORM_TOL: f64 = 1e-3;

/// The fields of a [`Pose3d`] as they are stored.
#[derive(Serialize, Deserialize)]
#[serde(rename = "Pose3d")]
struct Pose3dFields {
    /// `[x, y, z]`.
    translation: [f64; 3],
    /// Quaternion `[x, y, z, w]`.
    rotation: [f64; 4],
}

impl Serialize for Pose3d {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Not `to_quat_translation`: it projects any finite matrix to a rotation.
        let rotation = SO3F64::try_from_matrix(&self.rotation, SAVE_ROTATION_TOL)
            .map_err(ser::Error::custom)?;
        let translation = self.translation.to_array();
        if !translation.iter().all(|v| v.is_finite()) {
            return Err(ser::Error::custom(Pose3dError::NonFiniteTranslation));
        }
        Pose3dFields {
            translation,
            rotation: rotation.q.to_array(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Pose3d {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = Pose3dFields::deserialize(deserializer)?;
        let q = QuatF64::from_array(fields.rotation);
        let pose = Self::from_quat_translation(q, Vec3F64::from_array(fields.translation))
            .map_err(de::Error::custom)?;
        // `from_quat_translation` normalizes any nonzero quaternion.
        let norm = q.length();
        if (norm - 1.0).abs() > LOAD_QUATERNION_NORM_TOL {
            return Err(de::Error::custom(format_args!(
                "rotation quaternion must have unit norm within {LOAD_QUATERNION_NORM_TOL}, got norm {norm}"
            )));
        }
        Ok(pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Mat3F64;

    #[test]
    fn save_rejects_a_scaled_rotation() {
        // The second scale gives `max |RᵀR - I|` = 2e-6, just over the tolerance.
        for scale in [1.001, 1.000001] {
            let pose = Pose3d::new(Mat3F64::IDENTITY * scale, Vec3F64::ZERO);
            assert!(serde_json::to_string(&pose).is_err(), "scale {scale}");
        }
    }

    #[test]
    fn rotation_rounded_through_f32_loads_as_the_nearest_rotation() {
        let exact = SO3F64::exp(Vec3F64::new(0.3, -0.2, 0.9)).matrix();
        let rounded = Mat3F64::from_cols_array(&exact.to_cols_array().map(|v| f64::from(v as f32)));
        let pose = Pose3d::new(rounded, Vec3F64::new(1.0, -2.0, 3.0));
        // Off a rotation by far more than `f64` rounding.
        assert!(pose.rotation_defect() > 1e-9);

        let back: Pose3d = serde_json::from_str(&serde_json::to_string(&pose).unwrap()).unwrap();
        let nearest = pose.orthonormalized();
        let difference = (back.rotation - nearest.rotation).to_cols_array();
        assert!(difference.iter().all(|v| v.abs() < 1e-14), "{difference:?}");
        assert_eq!(back.translation, pose.translation);
    }
}
