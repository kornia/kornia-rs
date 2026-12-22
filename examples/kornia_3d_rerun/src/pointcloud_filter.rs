#[path = "../../../crates/kornia-3d/examples/pointcloud_filter.rs"]
#[expect(dead_code, reason = "the standalone main is unused in the viewer")]
mod example;

pub(super) fn run(rec: &rerun::RecordingStream) -> super::Result<()> {
    example::run(|view, downsampled, indices| {
        let layout = view.layout();
        // Tilt the grid so the three isolated cells on the coordinate axes are all visible.
        rec.log(
            "world",
            &rerun::Transform3D::from_rotation(rerun::RotationAxisAngle::new(
                [1.0, 0.0, 0.0],
                rerun::Angle::from_degrees(-55.0),
            )),
        )?;
        let xyz = |p: &[f64; 3]| p.map(|v| v as f32);
        rec.log(
            "world/input",
            &rerun::Points3D::new(view.cloud().points().iter().map(xyz))
                .with_colors([[215u8; 3]])
                .with_radii([rerun::Radius::new_ui_points(2.5)]),
        )?;
        let centers = view.keys().map(|key| xyz(&layout.centre_from_key(&key)));
        rec.log(
            "world/grid",
            &rerun::Boxes3D::from_centers_and_half_sizes(
                centers,
                [[layout.voxel_size() as f32 / 2.0; 3]],
            )
            .with_fill_mode(rerun::FillMode::MajorWireframe)
            .with_colors([[110u8, 155, 210, 140]]),
        )?;
        let mut kept = vec![false; downsampled.len()];
        for &index in indices {
            kept[index as usize] = true;
        }
        for (name, keep, color) in [
            ("kept", true, [40u8, 200, 130]),
            ("removed", false, [255, 80, 40]),
        ] {
            let points = downsampled
                .points()
                .iter()
                .zip(&kept)
                .filter(|(_, flag)| **flag == keep)
                .map(|(p, _)| xyz(p));
            rec.log(
                format!("world/{name}"),
                &rerun::Points3D::new(points)
                    .with_colors([color])
                    .with_radii([rerun::Radius::new_ui_points(if keep { 4.0 } else { 7.0 })]),
            )?;
        }
        Ok(())
    })
}
