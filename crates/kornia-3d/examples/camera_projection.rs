//! Project and unproject synthetic 3D points with the pinhole and fisheye camera models.
//!
//! Camera-frame points use x right, y down, and z forward in consistent linear units
//! (matching `MIN_DEPTH`); intrinsics (`fx`, `fy`, `cx`, `cy`) and projected pixels are
//! in pixels.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p kornia-3d --example camera_projection
//! ```

use kornia_3d::camera::{CameraModel, FisheyeCamera, PinholeCamera, ProjectionReject};
use kornia_algebra::Vec3F64;
use kornia_image::ImageSize;

pub(crate) const IMAGE_SIZE: ImageSize = ImageSize {
    width: 640,
    height: 480,
};
const MIN_DEPTH: f64 = 1e-6;
const ROUND_TRIP_TOL: f64 = 1e-6;

fn check_round_trip<const N: usize>(
    label: &str,
    camera: &impl CameraModel,
    points: &[Vec3F64; N],
) -> Result<[[f64; 2]; N], Box<dyn std::error::Error>> {
    let mut pixels = [[0.0; 2]; N];
    println!("=== {label} ===");
    for (p, uv) in points.iter().zip(&mut pixels) {
        let pixel = camera
            .project(p)
            .ok_or_else(|| format!("{label}: failed to project {p:?}"))?;
        *uv = pixel.to_array();
        let (jac_pixel, jacobian) = camera
            .project_with_jacobian(p)
            .ok_or_else(|| format!("{label}: failed to compute Jacobian for {p:?}"))?;
        assert!((pixel - jac_pixel).length() < 1e-12);

        let ray = camera
            .unproject(&pixel)
            .ok_or_else(|| format!("{label}: failed to unproject {pixel:?}"))?;
        let dir = p.normalize();
        let err = (ray - dir).length();
        assert!(err < ROUND_TRIP_TOL, "{label}: round-trip error {err}");

        println!(
            "  p=({:5.2}, {:5.2}, {:5.2}) -> uv=({:6.2}, {:6.2}) | |J_u|={:6.1} | ray err={err:.2e}",
            p.x,
            p.y,
            p.z,
            pixel.x,
            pixel.y,
            jacobian[0].length(),
        );
    }
    Ok(pixels)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run(|_, _, _, _| Ok(()))
}

// The standalone example and Rerun viewer share the same computations and checks.
pub(crate) fn run(
    mut show: impl FnMut(&str, f64, &[Vec3F64], &[[f64; 2]]) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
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
    let pixels = check_round_trip("Pinhole (Brown-Conrady)", &pinhole, &pinhole_points)?;
    show("pinhole", pinhole.fx, &pinhole_points, &pixels)?;

    // Demonstrate image-bounds and minimum-depth checks.
    assert_eq!(
        pinhole.project_to_image(&Vec3F64::new(0.0, 0.0, -1.0), MIN_DEPTH, IMAGE_SIZE),
        Err(ProjectionReject::BelowMinDepth),
    );
    assert_eq!(
        pinhole.project_to_image(&Vec3F64::new(5.0, 0.0, 1.0), MIN_DEPTH, IMAGE_SIZE),
        Err(ProjectionReject::OutOfImage),
    );
    let in_bounds = pinhole
        .project_to_image(&pinhole_points[1], MIN_DEPTH, IMAGE_SIZE)
        .map_err(|err| format!("pinhole projection rejected: {err:?}"))?;
    println!(
        "  ideal pinhole bounds check passed at ({:.2}, {:.2})",
        in_bounds.x, in_bounds.y
    );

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
    let pixels = check_round_trip("Fisheye (Kannala-Brandt)", &fisheye, &fisheye_points)?;
    show("fisheye", fisheye.fx, &fisheye_points, &pixels)?;

    Ok(())
}
