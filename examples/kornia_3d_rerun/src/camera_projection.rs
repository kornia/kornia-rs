use kornia_3d::camera::{CameraModel, FisheyeCamera, PinholeCamera, ProjectionReject};
use kornia_algebra::Vec3F64;
use kornia_image::ImageSize;

const IMAGE_SIZE: ImageSize = ImageSize {
    width: 640,
    height: 480,
};
const MIN_DEPTH: f64 = 1e-6;
const ROUND_TRIP_TOL: f64 = 1e-6;

// The frustum shows nominal intrinsics. Kornia computes the distorted pixels.
fn log_camera(
    rec: &rerun::RecordingStream,
    focal: f64,
    label: &str,
    camera: &impl CameraModel,
    points: &[Vec3F64],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut pixels = Vec::with_capacity(points.len());
    for p in points {
        let pixel = camera
            .project(p)
            .ok_or_else(|| format!("{label}: failed to project {p:?}"))?;
        pixels.push([pixel.x as f32, pixel.y as f32]);
        let (jac_pixel, _) = camera
            .project_with_jacobian(p)
            .ok_or_else(|| format!("{label}: failed to compute Jacobian for {p:?}"))?;
        assert!((pixel - jac_pixel).length() < 1e-12);

        let ray = camera
            .unproject(&pixel)
            .ok_or_else(|| format!("{label}: failed to unproject {pixel:?}"))?;
        let dir = p.normalize();
        let err = (ray - dir).length();
        assert!(err < ROUND_TRIP_TOL, "{label}: round-trip error {err}");
    }
    // The wide-angle sample at x = 690.68 needs extra canvas on the right.
    let width = if pixels.iter().any(|p| p[0] >= IMAGE_SIZE.width as f32) {
        704
    } else {
        IMAGE_SIZE.width
    };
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
        &rerun::Pinhole::from_focal_length_and_resolution([focal as f32; 2], [width as f32, 480.0])
            .with_principal_point([320.0, 240.0])
            .with_image_plane_distance(focal as f32 / 900.0)
            .with_color([70u8, 170, 255]),
    )?;
    rec.log(
        image.as_str(),
        &rerun::Image::from_elements(
            &vec![0u8; width * 480],
            [width as u32, 480],
            rerun::ColorModel::L,
        ),
    )?;
    rec.log(
        format!("{image}/pixels"),
        &rerun::Points2D::new(pixels)
            .with_colors([[255u8, 180, 30]])
            .with_radii([5.0]),
    )?;
    Ok(())
}

pub(super) fn run(rec: &rerun::RecordingStream) -> super::Result<()> {
    let pinhole = PinholeCamera {
        fx: 500.0,
        fy: 500.0,
        cx: 320.0,
        cy: 240.0,
        k1: -0.15,
        k2: 0.03,
        p1: 0.001,
        p2: -0.001,
    };
    let pinhole_points = [
        Vec3F64::new(0.0, 0.0, 2.0),
        Vec3F64::new(0.4, -0.3, 2.0),
        Vec3F64::new(-0.6, 0.5, 2.5),
    ];
    log_camera(rec, pinhole.fx, "pinhole", &pinhole, &pinhole_points)?;

    // Demonstrate image-bounds and minimum-depth checks.
    assert_eq!(
        pinhole.project_to_image(&Vec3F64::new(0.0, 0.0, -1.0), MIN_DEPTH, IMAGE_SIZE),
        Err(ProjectionReject::BelowMinDepth),
    );
    assert_eq!(
        pinhole.project_to_image(&Vec3F64::new(5.0, 0.0, 1.0), MIN_DEPTH, IMAGE_SIZE),
        Err(ProjectionReject::OutOfImage),
    );
    pinhole
        .project_to_image(&pinhole_points[1], MIN_DEPTH, IMAGE_SIZE)
        .map_err(|err| format!("pinhole projection rejected: {err:?}"))?;

    // Kannala-Brandt equidistant fisheye supports wide fields of view, including z <= 0.
    let fisheye = FisheyeCamera {
        fx: 220.0,
        fy: 220.0,
        cx: 320.0,
        cy: 240.0,
        k1: 0.02,
        k2: -0.005,
        k3: 0.001,
        k4: -0.0001,
    };
    let fisheye_points = [
        Vec3F64::new(0.0, 0.0, 2.0),
        Vec3F64::new(1.5, 0.5, 0.4),
        Vec3F64::new(1.0, -0.4, -0.2),
    ];
    log_camera(rec, fisheye.fx, "fisheye", &fisheye, &fisheye_points)?;

    Ok(())
}
