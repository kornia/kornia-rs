//! Estimate camera pose from synthetic 2D-3D correspondences with EPnP and AP3P+RANSAC.
//!
//! Uses `p_camera = R * p_world + t` with camera axes x right, y down, and z forward.
//! World points and translation `t` share consistent linear units (metres here), while
//! intrinsics (`FX`, `FY`, `CX`, `CY`), image observations, RANSAC `threshold`, and
//! `RMSE_TOL` are in pixels. `POSE_TOL` bounds the maximum entrywise error on `R`
//! (dimensionless) and `t` (metres), not an angular error.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p kornia-3d --example pnp_pose
//! ```

use kornia_3d::pnp::{solve_pnp, solve_pnp_ransac, PnPMethod, PnPResult, RansacParams};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};

pub(crate) const FX: f32 = 800.0;
pub(crate) const FY: f32 = 800.0;
pub(crate) const CX: f32 = 640.0;
pub(crate) const CY: f32 = 480.0;
const POSE_TOL: f32 = 1e-3;
const RMSE_TOL: f32 = 1e-2;

/// Build a world-to-camera rotation matrix R = R_y(yaw) * R_x(pitch).
fn rotation_yx(yaw_deg: f32, pitch_deg: f32) -> Mat3AF32 {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sx, cx) = pitch_deg.to_radians().sin_cos();
    let r_y = Mat3AF32::from_cols(
        Vec3AF32::new(cy, 0.0, -sy),
        Vec3AF32::new(0.0, 1.0, 0.0),
        Vec3AF32::new(sy, 0.0, cy),
    );
    let r_x = Mat3AF32::from_cols(
        Vec3AF32::new(1.0, 0.0, 0.0),
        Vec3AF32::new(0.0, cx, sx),
        Vec3AF32::new(0.0, -sx, cx),
    );
    r_y * r_x
}

fn project_points(world: &[Vec3AF32], r: &Mat3AF32, t: Vec3AF32) -> Vec<Vec2F32> {
    world
        .iter()
        .map(|&p| {
            let pc = *r * p + t;
            Vec2F32::new(FX * pc.x / pc.z + CX, FY * pc.y / pc.z + CY)
        })
        .collect()
}

fn max_pose_error(pose: &PnPResult, r_gt: &Mat3AF32, t_gt: Vec3AF32) -> (f32, f32) {
    let rot_err = pose
        .rotation
        .to_cols_array()
        .into_iter()
        .zip(r_gt.to_cols_array())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dt = pose.translation - t_gt;
    let trans_err = dt.x.abs().max(dt.y.abs()).max(dt.z.abs());
    (rot_err, trans_err)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run(|_, _, _, _| Ok(()))
}

// The standalone example and Rerun viewer share the same computations and checks.
pub(crate) fn run(
    show: impl FnOnce(
        &[Vec3AF32],
        Mat3AF32,
        Vec3AF32,
        &kornia_3d::pnp::PnPRansacResult,
    ) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Column-major intrinsics matrix K.
    let k = Mat3AF32::from_cols_array(&[FX, 0.0, 0.0, 0.0, FY, 0.0, CX, CY, 1.0]);
    let r_gt = rotation_yx(12.0, -6.0);
    let t_gt = Vec3AF32::new(0.25, -0.15, 3.5);

    // Non-planar 3D points across two depth layers.
    let mut world = Vec::with_capacity(16);
    for layer in 0..2 {
        let z = if layer == 0 { -0.25 } else { 0.3 };
        for row in 0..2 {
            for col in 0..3 {
                world.push(Vec3AF32::new(
                    -0.6 + col as f32 * 0.6,
                    -0.3 + row as f32 * 0.6,
                    z,
                ));
            }
        }
    }
    let mut image = project_points(&world, &r_gt, t_gt);
    let num_inliers = world.len();

    // 1. Direct EPnP on clean correspondences.
    let epnp = solve_pnp(&world, &image, &k, None, PnPMethod::EPnPDefault)?;
    let (epnp_rot_err, epnp_trans_err) = max_pose_error(&epnp, &r_gt, t_gt);
    let epnp_rmse = epnp.reproj_rmse.ok_or("EPnP did not report RMSE")?;
    assert!(epnp_rot_err < POSE_TOL && epnp_trans_err < POSE_TOL);
    assert!(epnp_rmse < RMSE_TOL);
    println!(
        "EPnP (clean, {num_inliers} pts): rot_err={epnp_rot_err:.2e}, trans_err={epnp_trans_err:.2e}, rmse={epnp_rmse:.4} px"
    );

    // 2. Append gross outliers and recover the pose robustly with AP3P + RANSAC.
    let outliers = [
        (Vec3AF32::new(0.4, 0.2, 0.1), Vec2F32::new(40.0, 60.0)),
        (Vec3AF32::new(-0.5, -0.1, -0.2), Vec2F32::new(1210.0, 90.0)),
        (Vec3AF32::new(0.1, -0.4, 0.25), Vec2F32::new(90.0, 910.0)),
        (Vec3AF32::new(-0.2, 0.5, -0.1), Vec2F32::new(1180.0, 880.0)),
    ];
    for (p_world, uv_bad) in outliers {
        world.push(p_world);
        image.push(uv_bad);
    }

    let params = RansacParams {
        max_iterations: 200,
        threshold: 4.0,
        confidence: 0.999,
        random_seed: Some(42),
        ..RansacParams::DEFAULT
    };
    let ransac = solve_pnp_ransac(&world, &image, &k, None, PnPMethod::AP3PDefault, &params)?;
    let (ransac_rot_err, ransac_trans_err) = max_pose_error(&ransac.pose, &r_gt, t_gt);
    let ransac_rmse = ransac
        .pose
        .reproj_rmse
        .ok_or("RANSAC PnP did not report RMSE")?;

    assert_eq!(ransac.inliers.len(), num_inliers);
    assert!(ransac.inlier_mask[..num_inliers].iter().all(|&b| b));
    assert!(ransac.inlier_mask[num_inliers..].iter().all(|&b| !b));
    assert!(ransac_rot_err < POSE_TOL && ransac_trans_err < POSE_TOL);
    assert!(ransac_rmse < RMSE_TOL);

    println!(
        "AP3P+RANSAC ({} pts, {} outliers): inliers={}/{}, iters={}, rot_err={ransac_rot_err:.2e}, trans_err={ransac_trans_err:.2e}, rmse={ransac_rmse:.4} px",
        world.len(),
        outliers.len(),
        ransac.inliers.len(),
        world.len(),
        ransac.num_iterations,
    );

    show(&world, r_gt, t_gt, &ransac)
}
