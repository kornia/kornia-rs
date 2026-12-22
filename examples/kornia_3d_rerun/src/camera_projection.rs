#[path = "../../../crates/kornia-3d/examples/camera_projection.rs"]
#[expect(dead_code, reason = "the standalone main is unused in the viewer")]
mod example;

use kornia_algebra::Vec3F64;

pub(super) fn run(rec: &rerun::RecordingStream) -> super::Result<()> {
    example::run(|label, focal, points, pixels| log_camera(rec, label, focal, points, pixels))
}

// The frustum shows nominal intrinsics. Kornia computes the distorted pixels.
fn log_camera(
    rec: &rerun::RecordingStream,
    label: &str,
    focal: f64,
    points: &[Vec3F64],
    pixels: &[[f64; 2]],
) -> super::Result<()> {
    // The wide-angle sample at x = 690.68 needs extra canvas on the right.
    let width = if pixels
        .iter()
        .any(|p| p[0] >= example::IMAGE_SIZE.width as f64)
    {
        704
    } else {
        example::IMAGE_SIZE.width
    };
    let height = example::IMAGE_SIZE.height;
    let image = format!("{label}/image");
    // Show the camera and its points obliquely, keeping the optical axis in the horizontal plane.
    rec.log(
        label,
        &rerun::Transform3D::from_translation_mat3x3(
            [0.; 3],
            rerun::Mat3x3([-0.6, 0.8, 0., 0., 0., 1., 0.8, 0.6, 0.]),
        ),
    )?;
    rec.log(label, &rerun::ViewCoordinates::RDF())?;
    rec.log(
        format!("{label}/points"),
        &rerun::Points3D::new(points.iter().map(|p| p.to_array().map(|v| v as f32)))
            .with_radii([rerun::Radius::new_ui_points(6.0)])
            .with_colors([[255u8, 180, 30]]),
    )?;
    rec.log(
        format!("{label}/frustum"),
        &rerun::Pinhole::from_focal_length_and_resolution(
            [focal as f32; 2],
            [width as f32, height as f32],
        )
        .with_principal_point([320.0, 240.0])
        .with_image_plane_distance(focal as f32 / 900.0)
        .with_color([70u8, 170, 255]),
    )?;
    rec.log(
        image.as_str(),
        &rerun::Image::from_elements(
            &vec![0u8; width * height],
            [width as u32, height as u32],
            rerun::ColorModel::L,
        ),
    )?;
    rec.log(
        format!("{image}/pixels"),
        &rerun::Points2D::new(pixels.iter().map(|p| p.map(|x| x as f32)))
            .with_colors([[255u8, 180, 30]])
            .with_radii([5.0]),
    )?;
    Ok(())
}
