#[path = "../../../crates/kornia-3d/examples/pnp_pose.rs"]
#[expect(dead_code, reason = "the standalone main is unused in the viewer")]
mod example;

use example::{CX, CY, FX, FY};

pub(super) fn run(rec: &rerun::RecordingStream) -> super::Result<()> {
    example::run(|world, r_gt, t_gt, ransac| {
        // Rotate the whole scene for display. Both camera poses remain relative to world.
        rec.log(
            "world",
            &rerun::Transform3D::from_translation_mat3x3(
                [0.; 3],
                rerun::Mat3x3([0.6, -0.8, 0., 0., 0., 1., -0.8, -0.6, 0.]),
            ),
        )?;
        let colors =
            ransac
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
    })
}
