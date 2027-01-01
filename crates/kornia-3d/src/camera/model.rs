//! The interface shared by all camera models.

use super::{Fisheye624Camera, FisheyeCamera, PinholeCamera};
use crate::pose::Pose3d;
use kornia_algebra::{Vec2F64, Vec3F64};

/// Maps between camera-frame points and pixels of the raw, distorted image.
///
/// The camera frame is x right, y down, z forward; pixels are `(column, row)`.
pub trait CameraModel {
    /// Projects a camera-frame point to a pixel, applying the model's distortion.
    ///
    /// # Arguments
    ///
    /// * `p_cam` - Point in the camera frame.
    ///
    /// # Returns
    ///
    /// The pixel, or `None` when the model cannot image the point: for a
    /// pinhole, `z <= 1e-8`; for a fisheye, a point on the optical axis at or
    /// behind the camera.
    ///
    /// # Errors
    ///
    /// This method is infallible; points the model cannot image return `None`.
    fn project(&self, p_cam: &Vec3F64) -> Option<Vec2F64>;

    /// Like [`CameraModel::project`], also returning the 2×3 Jacobian.
    ///
    /// # Arguments
    ///
    /// * `p_cam` - Point in the camera frame.
    ///
    /// # Returns
    ///
    /// The pixel and the Jacobian rows `[∂u/∂p_cam, ∂v/∂p_cam]`, in pixels per
    /// camera-frame unit; `None` exactly when [`CameraModel::project`] is.
    ///
    /// # Errors
    ///
    /// This method is infallible; points the model cannot image return `None`.
    fn project_with_jacobian(&self, p_cam: &Vec3F64) -> Option<(Vec2F64, [Vec3F64; 2])>;

    /// Unprojects a pixel to the ray it images.
    ///
    /// # Arguments
    ///
    /// * `pixel` - Pixel of the raw image.
    ///
    /// # Returns
    ///
    /// The unit bearing of the ray, in the camera frame, or `None` when no ray
    /// in the model's valid range images the pixel: it lies past the fold, where
    /// the distortion turns back on itself, or the inversion did not converge.
    ///
    /// # Errors
    ///
    /// This method is infallible; pixels without a valid ray return `None`.
    fn unproject(&self, pixel: &Vec2F64) -> Option<Vec3F64>;
}

/// A ray in 3D: an origin and a unit direction, in one frame.
///
/// A camera ray in a multi-camera rig is the camera centre and the bearing
/// [`CameraModel::unproject`] returns, both expressed in the rig frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Origin of the ray.
    pub origin: Vec3F64,
    /// Unit direction of the ray.
    pub direction: Vec3F64,
}

/// A camera whose model is chosen at runtime.
///
/// # Serialization
///
/// With the `serde` feature, a camera is stored as its variant name and the
/// fields of its model, e.g. `{"Pinhole": {"fx": 500.0, ...}}` in JSON. A text
/// format may parse a number one rounding step off. JSON has no non-finite
/// numbers: a writer may save a NaN or infinite parameter as `null` without an
/// error, and loading that `null` fails.
///
/// Parameters are not validated on load, here or in the model types: a zero or
/// negative focal length, or a non-finite value where the format can hold one,
/// is accepted. Check the parameters of a camera read from an untrusted source.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Camera {
    /// Pinhole with Brown-Conrady distortion.
    Pinhole(PinholeCamera),
    /// Kannala-Brandt fisheye.
    Fisheye(FisheyeCamera),
    /// Aria radial-tangential thin-prism fisheye.
    Fisheye624(Fisheye624Camera),
}

impl From<PinholeCamera> for Camera {
    fn from(camera: PinholeCamera) -> Self {
        Self::Pinhole(camera)
    }
}

impl From<FisheyeCamera> for Camera {
    fn from(camera: FisheyeCamera) -> Self {
        Self::Fisheye(camera)
    }
}

impl From<Fisheye624Camera> for Camera {
    fn from(camera: Fisheye624Camera) -> Self {
        Self::Fisheye624(camera)
    }
}

impl CameraModel for Camera {
    fn project(&self, p_cam: &Vec3F64) -> Option<Vec2F64> {
        match self {
            Self::Pinhole(camera) => camera.project(p_cam),
            Self::Fisheye(camera) => camera.project(p_cam),
            Self::Fisheye624(camera) => camera.project(p_cam),
        }
    }

    fn project_with_jacobian(&self, p_cam: &Vec3F64) -> Option<(Vec2F64, [Vec3F64; 2])> {
        match self {
            Self::Pinhole(camera) => camera.project_with_jacobian(p_cam),
            Self::Fisheye(camera) => camera.project_with_jacobian(p_cam),
            Self::Fisheye624(camera) => camera.project_with_jacobian(p_cam),
        }
    }

    fn unproject(&self, pixel: &Vec2F64) -> Option<Vec3F64> {
        match self {
            Self::Pinhole(camera) => camera.unproject(pixel),
            Self::Fisheye(camera) => camera.unproject(pixel),
            Self::Fisheye624(camera) => camera.unproject(pixel),
        }
    }
}

/// Errors returned by batch camera projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProjectPointsError {
    /// Input points and output pixel slices have different lengths.
    #[error("Mismatched slice lengths: points has {points_len} elements, dst has {dst_len}")]
    LengthMismatch {
        /// Number of input 3D world points.
        points_len: usize,
        /// Length of the caller-supplied output slice.
        dst_len: usize,
    },
}

/// Projects a slice of world-frame 3D points into raw image pixels.
///
/// Each point is transformed into the camera frame via `pose`
/// (`p_cam = R_cw * p_world + t_cw`) and projected with [`CameraModel::project`].
/// Points that the camera model cannot image are written as `None`.
///
/// # Arguments
///
/// * `camera` - Camera model implementing [`CameraModel`].
/// * `pose` - World-to-camera rigid pose.
/// * `points` - Input points in the world frame.
/// * `dst` - Caller-supplied output slice receiving one `Option<Vec2F64>` per point.
///
/// # Returns
///
/// `Ok(())` once every entry of `dst` has been written.
///
/// # Errors
///
/// Returns [`ProjectPointsError::LengthMismatch`] if `points.len() != dst.len()`.
///
/// # Example
///
/// ```rust
/// use kornia_3d::camera::{project_points, PinholeCamera};
/// use kornia_3d::pose::Pose3d;
/// use kornia_algebra::Vec3F64;
///
/// let camera = PinholeCamera {
///     fx: 500.0,
///     fy: 500.0,
///     cx: 320.0,
///     cy: 240.0,
///     k1: 0.0,
///     k2: 0.0,
///     p1: 0.0,
///     p2: 0.0,
/// };
/// let points = [Vec3F64::new(0.0, 0.0, 2.0), Vec3F64::new(0.0, 0.0, -1.0)];
/// let mut pixels = [None; 2];
/// project_points(&camera, &Pose3d::IDENTITY, &points, &mut pixels).unwrap();
///
/// let center = pixels[0].unwrap();
/// assert!((center.x - 320.0).abs() < 1e-12);
/// assert!((center.y - 240.0).abs() < 1e-12);
/// assert!(pixels[1].is_none());
/// ```
pub fn project_points<C: CameraModel + ?Sized>(
    camera: &C,
    pose: &Pose3d,
    points: &[Vec3F64],
    dst: &mut [Option<Vec2F64>],
) -> Result<(), ProjectPointsError> {
    if points.len() != dst.len() {
        return Err(ProjectPointsError::LengthMismatch {
            points_len: points.len(),
            dst_len: dst.len(),
        });
    }
    for (point, out) in points.iter().zip(dst.iter_mut()) {
        let p_cam = pose.transform_point(point);
        *out = camera.project(&p_cam);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// EuRoC `cam0`.
    fn radtan() -> PinholeCamera {
        PinholeCamera {
            fx: 458.654,
            fy: 457.296,
            cx: 367.215,
            cy: 248.375,
            k1: -0.28340811,
            k2: 0.07395907,
            p1: 0.00019359,
            p2: 1.76187114e-05,
        }
    }

    /// Hilti 2026 `cam0`.
    fn kannala_brandt() -> FisheyeCamera {
        FisheyeCamera {
            fx: 461.64,
            fy: 459.72,
            cx: 732.95,
            cy: 720.54,
            k1: 0.0344,
            k2: -0.0216,
            k3: 0.0031,
            k4: -0.0005,
        }
    }

    fn assert_jacobian_matches_finite_differences(camera: &impl CameraModel, p: Vec3F64) {
        let (pixel, rows) = camera.project_with_jacobian(&p).unwrap();
        assert_eq!(pixel, camera.project(&p).unwrap());

        let h = 1e-6;
        let axes = [
            Vec3F64::new(1.0, 0.0, 0.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(0.0, 0.0, 1.0),
        ];
        for (col, axis) in axes.into_iter().enumerate() {
            let plus = camera.project(&(p + axis * h)).unwrap();
            let minus = camera.project(&(p - axis * h)).unwrap();
            let numeric = (plus - minus) / (2.0 * h);
            let analytic = Vec2F64::new(rows[0].to_array()[col], rows[1].to_array()[col]);
            let tolerance = 1e-5 * analytic.length().max(1.0);
            assert!(
                (numeric - analytic).length() < tolerance,
                "∂/∂p[{col}] at {p:?}: analytic {analytic:?}, numeric {numeric:?}"
            );
        }
    }

    fn assert_round_trips(camera: &impl CameraModel, p: Vec3F64, tolerance: f64) {
        let bearing = camera.unproject(&camera.project(&p).unwrap()).unwrap();
        assert!((bearing.length() - 1.0).abs() < 1e-12);
        assert!(
            (bearing - p.normalize()).length() < tolerance,
            "{p:?} came back as {bearing:?}"
        );
    }

    #[test]
    fn pinhole_jacobian_matches_finite_differences() {
        for p in [
            Vec3F64::new(0.0, 0.0, 2.0),
            Vec3F64::new(0.4, -0.3, 1.5),
            Vec3F64::new(-0.6, 0.35, 1.0),
        ] {
            assert_jacobian_matches_finite_differences(&radtan(), p);
        }
    }

    #[test]
    fn fisheye_jacobian_matches_finite_differences() {
        for p in [
            Vec3F64::new(0.0, 0.0, 2.0),
            Vec3F64::new(1e-9, -1e-9, 2.0),
            Vec3F64::new(0.4, -0.3, 1.5),
            Vec3F64::new(3.0, 1.0, 0.5),
            Vec3F64::new(1.0, 0.5, -0.2),
        ] {
            assert_jacobian_matches_finite_differences(&kannala_brandt(), p);
        }
    }

    #[test]
    fn pinhole_unproject_inverts_project() {
        for p in [
            Vec3F64::new(0.0, 0.0, 2.0),
            Vec3F64::new(0.2, -0.15, 1.5),
            Vec3F64::new(-0.3, 0.2, 1.0),
        ] {
            assert_round_trips(&radtan(), p, 1e-9);
        }
    }

    #[test]
    fn pinhole_unproject_round_trips_image_corners() {
        let camera = radtan();
        for (u, v) in [(0.0, 0.0), (751.0, 0.0), (0.0, 479.0), (751.0, 479.0)] {
            let pixel = Vec2F64::new(u, v);
            let back = camera.project(&camera.unproject(&pixel).unwrap()).unwrap();
            assert!(
                (back - pixel).length() < 1e-6,
                "{pixel:?} came back as {back:?}"
            );
        }
    }

    #[test]
    fn fisheye_unproject_inverts_project_beyond_ninety_degrees() {
        for p in [
            Vec3F64::new(0.4, -0.3, 1.5),
            Vec3F64::new(3.0, 1.0, 0.5),
            Vec3F64::new(1.0, 0.5, -0.2),
        ] {
            assert_round_trips(&kannala_brandt(), p, 1e-9);
        }
    }

    #[test]
    fn pinhole_without_distortion_projects_like_the_ideal_pinhole() {
        let camera = PinholeCamera {
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            ..radtan()
        };
        let p = Vec3F64::new(0.4, -0.3, 1.5);
        let ideal = camera.project_to_pixel(&p, 0.0).unwrap();
        assert!((CameraModel::project(&camera, &p).unwrap() - ideal).length() < 1e-9);
    }

    #[test]
    fn pinhole_project_rejects_points_behind_the_camera() {
        assert!(CameraModel::project(&radtan(), &Vec3F64::new(0.1, 0.0, -1.0)).is_none());
        assert!(radtan()
            .project_with_jacobian(&Vec3F64::new(0.1, 0.0, 0.0))
            .is_none());
    }

    /// LaMAria `R_11_5cp` `camera-slam-left`.
    fn fisheye624() -> Fisheye624Camera {
        Fisheye624Camera {
            f: 241.6048925567284,
            cx: 322.895555771704,
            cy: 240.4445599560633,
            k: [
                -0.02484243376501498,
                0.09628938752134535,
                -0.063325466945624,
                0.006200726341569274,
                0.003488761399963396,
                -0.0007297520056856479,
            ],
            p: [0.00089532032215904, 0.000361066580790014],
            s: [
                -0.00136879244387001,
                -0.0001054083415853531,
                -0.0004635611298488213,
                -0.0001049856461262643,
            ],
        }
    }

    #[test]
    fn camera_dispatches_to_fisheye624() {
        let p = Vec3F64::new(0.4, -0.3, 1.5);
        let pixel = Vec2F64::new(400.0, 200.0);
        let camera = Camera::from(fisheye624());
        assert_eq!(camera.project(&p), fisheye624().project(&p));
        assert_eq!(camera.unproject(&pixel), fisheye624().unproject(&pixel));
        assert_eq!(
            camera.project_with_jacobian(&p),
            fisheye624().project_with_jacobian(&p)
        );
    }

    #[test]
    fn camera_dispatches_to_its_model() {
        let p = Vec3F64::new(0.4, -0.3, 1.5);
        let pixel = Vec2F64::new(500.0, 300.0);
        for (camera, model) in [
            (Camera::from(radtan()), &radtan() as &dyn CameraModel),
            (Camera::from(kannala_brandt()), &kannala_brandt()),
        ] {
            assert_eq!(camera.project(&p), model.project(&p));
            assert_eq!(camera.unproject(&pixel), model.unproject(&pixel));
            assert_eq!(
                camera.project_with_jacobian(&p),
                model.project_with_jacobian(&p)
            );
        }
    }

    #[test]
    fn project_points_matches_formula_for_undistorted_pinhole() {
        let camera = PinholeCamera {
            fx: 500.0,
            fy: 400.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        // 90-degree rotation about +Z: (x, y, z) -> (-y, x, z), then translate by (0.5, -0.25, 1.0).
        let rot = kornia_algebra::Mat3F64::from_cols_array(&[
            0.0, 1.0, 0.0, // col 0
            -1.0, 0.0, 0.0, // col 1
            0.0, 0.0, 1.0, // col 2
        ]);
        let pose = Pose3d::new(rot, Vec3F64::new(0.5, -0.25, 1.0));
        let points = [
            // p_cam = (-0.5 + 0.5, 0.25 - 0.25, 1.0 + 1.0) = (0.0, 0.0, 2.0) -> (cx, cy) = (320, 240)
            Vec3F64::new(0.25, 0.5, 1.0),
            // p_cam = (-(-0.5) + 0.5, -0.25 - 0.25, 1.0 + 1.0) = (1.0, -0.5, 2.0) -> (500 * 0.5 + 320, 400 * -0.25 + 240) = (570, 140)
            Vec3F64::new(-0.25, -0.5, 1.0),
            // p_cam = (0.5, -0.25, -1.0) -> behind camera (z <= 0)
            Vec3F64::new(0.0, 0.0, -2.0),
        ];
        let mut dst = [None; 3];
        project_points(&camera, &pose, &points, &mut dst).unwrap();

        let p0 = dst[0].unwrap();
        assert!((p0.x - 320.0).abs() < 1e-12);
        assert!((p0.y - 240.0).abs() < 1e-12);
        let p1 = dst[1].unwrap();
        assert!((p1.x - 570.0).abs() < 1e-12);
        assert!((p1.y - 140.0).abs() < 1e-12);
        assert!(dst[2].is_none());
    }

    #[test]
    fn project_points_matches_single_point_across_camera_models() {
        let pose = Pose3d::new(
            kornia_algebra::Mat3F64::IDENTITY,
            Vec3F64::new(0.1, -0.2, 0.5),
        );
        let points = [
            Vec3F64::new(0.0, 0.0, 1.5),
            Vec3F64::new(0.4, -0.3, 1.0),
            Vec3F64::new(-0.5, 0.2, -1.0),
        ];
        let pinhole = radtan();
        let fisheye = kannala_brandt();
        let f624 = fisheye624();
        let camera = Camera::from(pinhole.clone());
        let models: [&dyn CameraModel; 4] = [&pinhole, &fisheye, &f624, &camera];

        for model in models {
            let mut dst = vec![None; points.len()];
            project_points(model, &pose, &points, &mut dst).unwrap();
            for (point, got) in points.iter().zip(dst.iter()) {
                let expected = model.project(&pose.transform_point(point));
                assert_eq!(*got, expected);
            }
        }
    }

    #[test]
    fn project_points_handles_empty_slices_and_overwrites_dst() {
        let camera = radtan();
        let pose = Pose3d::IDENTITY;

        let mut empty = [];
        assert_eq!(project_points(&camera, &pose, &[], &mut empty), Ok(()));

        let points = [Vec3F64::new(0.0, 0.0, -1.0)];
        let mut dst = [Some(Vec2F64::new(123.0, 456.0))];
        project_points(&camera, &pose, &points, &mut dst).unwrap();
        assert_eq!(dst, [None]);
    }

    #[test]
    fn project_points_length_mismatch_returns_error() {
        let camera = radtan();
        let pose = Pose3d::IDENTITY;
        let points = [Vec3F64::new(0.0, 0.0, 1.0), Vec3F64::new(0.1, 0.2, 2.0)];
        let sentinel = Vec2F64::new(9.0, 9.0);
        let mut dst = [Some(sentinel)];
        let err = project_points(&camera, &pose, &points, &mut dst).unwrap_err();
        assert_eq!(
            err,
            ProjectPointsError::LengthMismatch {
                points_len: 2,
                dst_len: 1,
            }
        );
        assert_eq!(dst, [Some(sentinel)]);
    }

    /// Literal JSON, so that renaming a stored variant or field fails.
    #[cfg(feature = "serde")]
    #[test]
    fn camera_loads_from_literal_json() {
        let cases = [
            (
                r#"{"Pinhole": {"fx": 458.654, "fy": 457.296, "cx": 367.215, "cy": 248.375,
                    "k1": -0.28340811, "k2": 0.07395907, "p1": 0.00019359, "p2": 1.76187114e-05}}"#,
                Camera::Pinhole(radtan()),
            ),
            (
                r#"{"Fisheye": {"fx": 461.64, "fy": 459.72, "cx": 732.95, "cy": 720.54,
                    "k1": 0.0344, "k2": -0.0216, "k3": 0.0031, "k4": -0.0005}}"#,
                Camera::Fisheye(kannala_brandt()),
            ),
            (
                r#"{"Fisheye624": {"f": 610.0, "cx": 704.0, "cy": 705.0,
                    "k": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6], "p": [0.001, -0.002],
                    "s": [0.01, 0.02, 0.03, 0.04]}}"#,
                Camera::Fisheye624(Fisheye624Camera {
                    f: 610.0,
                    cx: 704.0,
                    cy: 705.0,
                    k: [0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
                    p: [0.001, -0.002],
                    s: [0.01, 0.02, 0.03, 0.04],
                }),
            ),
        ];
        for (json, expected) in cases {
            let camera: Camera = serde_json::from_str(json).unwrap();
            // `Camera` has no `PartialEq`; `Debug` prints every field exactly.
            assert_eq!(format!("{camera:?}"), format!("{expected:?}"));
        }
    }
}
