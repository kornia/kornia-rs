use kornia_3d::pnp::{solve_pnp, solve_pnp_ransac, PnPMethod, PnPResult, RansacParams};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};

const FX: f32 = 800.0;
const FY: f32 = 800.0;
const CX: f32 = 640.0;
const CY: f32 = 480.0;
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

pub(super) fn run(rec: &rerun::RecordingStream) -> super::Result<()> {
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

    // Rotate the whole scene for display. Both camera poses remain relative to world.
    rec.log(
        "world",
        &rerun::Transform3D::from_translation_mat3x3(
            [0.; 3],
            rerun::Mat3x3([0.6, -0.8, 0., 0., 0., 1., -0.8, -0.6, 0.]),
        ),
    )?;
    let colors = ransac
        .inlier_mask
        .iter()
        .map(|&ok| if ok { [40u8, 200, 130] } else { [255, 80, 40] });
    rec.log(
        "world/points",
        &rerun::Points3D::new(world.iter().map(|p| p.to_array()))
            .with_colors(colors)
            .with_radii([rerun::Radius::new_ui_points(6.0)]),
    )?;

    // Both poses map world coordinates to the camera frame (right, down, forward).
    for (name, rotation, translation, distance, color) in [
        ("ground_truth", r_gt, t_gt, 1.0, [70u8, 170, 255]),
        (
            "estimated",
            ransac.pose.rotation,
            ransac.pose.translation,
            0.7,
            [255, 195, 45],
        ),
    ] {
        let path = format!("world/{name}");
        rec.log(
            path.as_str(),
            &rerun::Transform3D::from_translation_mat3x3(
                translation.to_array(),
                rerun::Mat3x3(rotation.to_cols_array()),
            )
            .with_relation(rerun::TransformRelation::ChildFromParent),
        )?;
        rec.log(
            format!("{path}/image"),
            &rerun::Pinhole::from_focal_length_and_resolution([FX, FY], [2.0 * CX, 2.0 * CY])
                .with_image_plane_distance(distance)
                .with_color(color)
                .with_line_width(rerun::Radius::new_ui_points(1.5)),
        )?;
    }
    Ok(())
}
