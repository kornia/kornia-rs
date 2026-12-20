use argh::FromArgs;
use std::path::PathBuf;

use kornia::k3d::{
    self,
    io::colmap::{CameraModelId, ColmapCamera},
};

#[derive(FromArgs)]
/// Read a COLMAP database and log it to Rerun
struct Args {
    /// path to the COLMAP database
    #[argh(option)]
    colmap_path: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Args = argh::from_env();

    // read the cameras
    let cameras = k3d::io::colmap::read_cameras_txt(args.colmap_path.join("cameras.txt"))?;

    // read the 3D points
    let colmap_points3d =
        k3d::io::colmap::read_points3d_txt(args.colmap_path.join("points3D.txt"))?;

    // read the images
    let colmap_images = k3d::io::colmap::read_images_txt(args.colmap_path.join("images.txt"))?;

    // create a Rerun recording stream
    let rec = rerun::RecordingStreamBuilder::new("Ply Visualizer").spawn()?;

    rec.log("/", &rerun::ViewCoordinates::RIGHT_HAND_Y_DOWN())?;

    let (points, colors) = colmap_points3d
        .iter()
        .map(|point| {
            (
                [
                    point.xyz[0] as f32,
                    point.xyz[1] as f32,
                    point.xyz[2] as f32,
                ],
                rerun::Color::from_rgb(point.rgb[0], point.rgb[1], point.rgb[2]),
            )
        })
        .collect::<(Vec<_>, Vec<_>)>();

    rec.log("points", &rerun::Points3D::new(points).with_colors(colors))?;

    // log the image camera poses
    for (i, image) in colmap_images.iter().enumerate() {
        rec.log(
            format!("camera_{i}"),
            &rerun::Transform3D::from_translation_rotation(
                image.translation.map(|x| x as f32),
                rerun::Quaternion::from_wxyz(image.rotation.map(|x| x as f32)),
            )
            .with_relation(rerun::TransformRelation::ChildFromParent),
        )?;

        rec.log(format!("camera_{i}"), &rerun::ViewCoordinates::RDF())?;

        let camera = cameras
            .iter()
            .find(|c| c.camera_id == image.camera_id)
            .unwrap_or_else(|| {
                panic!("Camera with id {0} not found", image.camera_id);
            });

        let [fx, fy, cx, cy] = intrinsics(camera)?.map(|v| v as f32);
        rec.log(
            format!("camera_{i}/image"),
            &rerun::Pinhole::from_focal_length_and_resolution(
                [fx, fy],
                [camera.width as f32, camera.height as f32],
            )
            .with_principal_point([cx, cy]),
        )?;
    }

    Ok(())
}

/// `[fx, fy, cx, cy]` of a camera. Rerun draws a pinhole, so the distortion is left out.
///
/// Models with one focal length store it once: `f, cx, cy, ...`.
/// See <https://colmap.github.io/cameras.html>.
fn intrinsics(camera: &ColmapCamera) -> Result<[f64; 4], String> {
    use CameraModelId::*;
    match (&camera.model_id, camera.params.as_slice()) {
        (
            CameraModelSimplePinhole
            | CameraModelSimplifiedRadial
            | CameraModelRadial
            | CameraModelSimpleRadialFisheye
            | CameraModelRadialFisheye,
            &[f, cx, cy, ..],
        ) => Ok([f, f, cx, cy]),
        (
            CameraModelPinhole
            | CameraModelOpenCV
            | CameraModelOpenCVFisheye
            | CameraModelFullOpenCV
            | CameraModelFOV
            | CameraModelThinPrismFisheye,
            &[fx, fy, cx, cy, ..],
        ) => Ok([fx, fy, cx, cy]),
        _ => Err(format!("no pinhole intrinsics in {camera:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CameraModelId::*;

    fn camera(model_id: CameraModelId, params: &[f64]) -> ColmapCamera {
        ColmapCamera {
            camera_id: 1,
            model_id,
            width: 1036,
            height: 790,
            params: params.to_vec(),
        }
    }

    // Parameter orders from src/colmap/sensor/models.h in COLMAP 3.11.0.
    #[test]
    fn reads_the_focal_lengths_and_principal_point_of_every_model() {
        let one_focal = [829.0, 518.0, 395.0, 0.01, 0.02];
        for (model, n) in [
            (CameraModelSimplePinhole, 3),
            (CameraModelSimplifiedRadial, 4),
            (CameraModelRadial, 5),
            (CameraModelSimpleRadialFisheye, 4),
            (CameraModelRadialFisheye, 5),
        ] {
            let camera = camera(model, &one_focal[..n]);
            assert_eq!(intrinsics(&camera), Ok([829.0, 829.0, 518.0, 395.0]));
        }
        let mut two_focals = [0.01; 12];
        two_focals[..4].copy_from_slice(&[829.0, 831.0, 518.0, 395.0]);
        for (model, n) in [
            (CameraModelPinhole, 4),
            (CameraModelOpenCV, 8),
            (CameraModelOpenCVFisheye, 8),
            (CameraModelFullOpenCV, 12),
            (CameraModelFOV, 5),
            (CameraModelThinPrismFisheye, 12),
        ] {
            let camera = camera(model, &two_focals[..n]);
            assert_eq!(intrinsics(&camera), Ok([829.0, 831.0, 518.0, 395.0]));
        }
    }

    #[test]
    fn a_camera_without_enough_parameters_is_an_error() {
        assert!(intrinsics(&camera(CameraModelSimplePinhole, &[829.0, 518.0])).is_err());
        assert!(intrinsics(&camera(CameraModelPinhole, &[829.0, 518.0, 395.0])).is_err());
        assert!(intrinsics(&camera(CameraModelInvalid, &[829.0; 4])).is_err());
    }
}
