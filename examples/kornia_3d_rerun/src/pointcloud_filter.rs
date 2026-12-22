use kornia_3d::pointcloud::PointCloud;
use kornia_3d::voxel::{
    remove_sparse_voxels, voxel_downsample, DownsampleMode, VoxelConnectivity, VoxelLayout,
    VoxelView,
};

const VOXEL_SIZE_M: f64 = 0.1;
const GRID_DIM: usize = 3;
const POINTS_PER_VOXEL: usize = 4;
const MIN_NEIGHBOURS: usize = 3;

fn build_synthetic_cloud() -> PointCloud {
    let mut points = Vec::new();
    let mut colors = Vec::new();
    let mut normals = Vec::new();

    // Dense 3x3x3 block of occupied voxels in [0.0, 0.3)^3, four points per voxel.
    let sub_offsets = [
        [0.02, 0.02, 0.02],
        [0.07, 0.03, 0.04],
        [0.03, 0.08, 0.06],
        [0.08, 0.07, 0.08],
    ];
    for ix in 0..GRID_DIM {
        for iy in 0..GRID_DIM {
            for iz in 0..GRID_DIM {
                let base = [
                    ix as f64 * VOXEL_SIZE_M,
                    iy as f64 * VOXEL_SIZE_M,
                    iz as f64 * VOXEL_SIZE_M,
                ];
                let color = [
                    (ix * 100 + 30) as u8,
                    (iy * 100 + 30) as u8,
                    (iz * 100 + 30) as u8,
                ];
                for offset in sub_offsets {
                    points.push([
                        base[0] + offset[0],
                        base[1] + offset[1],
                        base[2] + offset[2],
                    ]);
                    colors.push(color);
                    normals.push([0.0, 0.0, 1.0]);
                }
            }
        }
    }

    // Three isolated outlier points far from the dense block (zero occupied 26-neighbours).
    for outlier in [[2.05, 0.05, 0.05], [0.05, 2.05, 0.05], [0.05, 0.05, 2.05]] {
        points.push(outlier);
        colors.push([255, 0, 0]);
        normals.push([0.0, 1.0, 0.0]);
    }

    PointCloud::new(points, Some(colors), Some(normals))
}

pub(super) fn run(rec: &rerun::RecordingStream) -> super::Result<()> {
    let cloud = build_synthetic_cloud();
    let dense_voxels = GRID_DIM * GRID_DIM * GRID_DIM;
    let expected_raw = dense_voxels * POINTS_PER_VOXEL + 3;
    let expected_voxels = dense_voxels + 3;
    assert_eq!(cloud.len(), expected_raw);

    let layout = VoxelLayout::new(VOXEL_SIZE_M, [0.0; 3])?;

    // 1. Owned centroid downsampling (averages coordinates, colors, and normals per voxel).
    let downsampled = voxel_downsample(&cloud, &layout, DownsampleMode::Centroid)?;
    assert_eq!(downsampled.len(), expected_voxels);
    assert!(downsampled.colors().is_some());

    // 2. Zero-copy voxel grouping via VoxelView.
    let view = VoxelView::new(&cloud, &layout)?;
    let first_view = view.first();
    let nearest_view = view.nearest();
    assert_eq!(view.len(), expected_voxels);
    assert_eq!(first_view.len(), expected_voxels);
    assert_eq!(nearest_view.len(), expected_voxels);

    // 3. Remove isolated voxels with fewer than MIN_NEIGHBOURS occupied 26-neighbours.
    let filtered_view = remove_sparse_voxels(
        &downsampled,
        &layout,
        VoxelConnectivity::TwentySix,
        MIN_NEIGHBOURS,
    )?;
    let filtered = filtered_view.to_point_cloud();
    assert_eq!(filtered.len(), dense_voxels);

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
        &rerun::Points3D::new(cloud.points().iter().map(xyz))
            .with_colors([[215u8; 3]])
            .with_radii([rerun::Radius::new_ui_points(2.5)]),
    )?;
    let centers = view.keys().map(|key| xyz(&layout.centre_from_key(&key)));
    rec.log(
        "world/grid",
        &rerun::Boxes3D::from_centers_and_half_sizes(centers, [[VOXEL_SIZE_M as f32 / 2.0; 3]])
            .with_fill_mode(rerun::FillMode::MajorWireframe)
            .with_colors([[110u8, 155, 210, 140]]),
    )?;
    let mut kept = vec![false; downsampled.len()];
    for &index in filtered_view.indices() {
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
}
