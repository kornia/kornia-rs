//! Build the PLY export of an SfM reconstruction.
//!
//! Colours are sampled (before reconstruction) from each track's raw
//! observations; each point then takes the colour of whichever observation
//! survived into the solve. Normals are estimated from the k nearest neighbours
//! via PCA and oriented toward the point's own observing cameras.
//!
//! The resulting [`PointCloud`] is written with
//! `kornia_3d::io::ply::write_ply_binary` (`PlyType::XYZRgbNormals`).

use std::num::NonZeroUsize;

use kiddo::immutable::float::kdtree::ImmutableKdTree;
use kornia_3d::pointcloud::PointCloud;
use kornia_3d::pose::Pose3d;
use kornia_algebra::linalg::svd::svd3_f64;
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use kornia_calib::{FeatureTrack, Reconstruction};
use kornia_image::Image;

/// Number of neighbours used for PCA normal estimation.
const NORMAL_K: usize = 20;

/// Assemble a coloured, normal-estimated point cloud from an SfM
/// reconstruction.
///
/// # Arguments
///
/// * `reconstruction` - Output of `kornia_calib::reconstruct`.
/// * `observation_colors` - Per-track raw-observation colours, from
///   [`sample_observation_colors`]. Sampled before reconstruction so the source
///   frames can be dropped; each point then picks the colour of a *surviving*
///   observation (not necessarily the first raw one).
///
/// # Returns
///
/// A cloud with one point per finite reconstructed point, all colored and with
/// unit normals.
pub(crate) fn build_point_cloud(
    reconstruction: &Reconstruction,
    observation_colors: &[Vec<(usize, [u8; 3])>],
) -> PointCloud {
    let is_finite =
        |point: Vec3F64| point.x.is_finite() && point.y.is_finite() && point.z.is_finite();
    let finite_indices: Vec<usize> = reconstruction
        .points
        .iter()
        .enumerate()
        .filter_map(|(index, point)| is_finite(point.position).then_some(index))
        .collect();
    let dropped = reconstruction.points.len() - finite_indices.len();
    if dropped > 0 {
        eprintln!("[6/6] dropped {dropped} non-finite reconstructed points");
    }
    let points: Vec<Vec3F64> = finite_indices
        .iter()
        .map(|&index| reconstruction.points[index].position)
        .collect();
    let axes = pca_normals_axis(&points);

    // Group surviving observations by the point they belong to.
    let mut obs_by_point: Vec<Vec<usize>> = vec![Vec::new(); reconstruction.points.len()];
    for (oi, obs) in reconstruction.observations.iter().enumerate() {
        if let Some(list) = obs_by_point.get_mut(obs.point) {
            list.push(oi);
        }
    }

    // One scratch buffer reused across points instead of one Vec per point.
    let mut observers: Vec<(Vec3F64, Option<[u8; 3]>)> = Vec::new();
    let mut positions = Vec::with_capacity(finite_indices.len());
    let mut colors = Vec::with_capacity(finite_indices.len());
    let mut normals = Vec::with_capacity(finite_indices.len());

    for (axis_index, &pi) in finite_indices.iter().enumerate() {
        let pt = &reconstruction.points[pi];
        let p = points[axis_index];
        let axis = axes[axis_index];
        let track_id = pt.track_id;

        // Observers that actually saw this point (surviving observations).
        observers.clear();
        observers.extend(obs_by_point[pi].iter().filter_map(|&oi| {
            let view = reconstruction.observations[oi].view;
            let center = view_centre(&reconstruction.views, view)?;
            Some((center, colour_for_view(observation_colors, track_id, view)))
        }));
        // Fallback: the track's raw observations (a filtered point may have
        // no surviving observation).
        if observers.is_empty()
            && let Some(raw) = observation_colors.get(track_id)
        {
            observers.extend(raw.iter().filter_map(|&(view, color)| {
                view_centre(&reconstruction.views, view).map(|c| (c, Some(color)))
            }));
        }

        let (normal, color) = orient_normal_and_pick_color(p, axis, &observers);
        positions.push(p.to_array());
        colors.push(color);
        normals.push(normal.to_array());
    }

    PointCloud::new(positions, Some(colors), Some(normals))
}

/// Drop points with a non-finite coordinate, keeping colors and normals aligned.
pub(crate) fn retain_finite(cloud: PointCloud) -> PointCloud {
    let colors = cloud.colors();
    let normals = cloud.normals();
    let mut points = Vec::with_capacity(cloud.len());
    let mut kept_colors = colors.map(|_| Vec::with_capacity(cloud.len()));
    let mut kept_normals = normals.map(|_| Vec::with_capacity(cloud.len()));
    for (index, point) in cloud.points().iter().enumerate() {
        if point.iter().all(|coordinate| coordinate.is_finite()) {
            points.push(*point);
            if let (Some(colors), Some(kept)) = (colors, kept_colors.as_mut()) {
                kept.push(colors[index]);
            }
            if let (Some(normals), Some(kept)) = (normals, kept_normals.as_mut()) {
                kept.push(normals[index]);
            }
        }
    }
    let dropped = cloud.len() - points.len();
    if dropped > 0 {
        eprintln!("[6/6] dropped {dropped} non-finite reconstructed points");
    }
    PointCloud::new(points, kept_colors, kept_normals)
}

/// Sample the RGB colour at a (sub-pixel) observation in a video frame.
fn sample_color(rgb_frames: &[Image<u8, 3>], cam_idx: usize, pixel: Vec2F64) -> [u8; 3] {
    let Some(frame) = rgb_frames.get(cam_idx) else {
        return [0; 3];
    };
    let (w, h) = (frame.width(), frame.height());
    if w == 0 || h == 0 {
        return [0; 3];
    }
    let col = (pixel.x.round() as isize).clamp(0, w as isize - 1) as usize;
    let row = (pixel.y.round() as isize).clamp(0, h as isize - 1) as usize;
    let s = &frame.as_slice()[(row * w + col) * 3..][..3];
    [s[0], s[1], s[2]]
}

/// Sample every raw observation's colour from the source RGB frames, indexed by
/// track. Computed before reconstruction so the RGB frames can be dropped; a
/// point then looks up the colour for whichever of its observations survived.
///
/// # Arguments
///
/// * `tracks` - Feature tracks from `kornia_calib::build_tracks`.
/// * `rgb_frames` - Decoded RGB frames, indexed by camera.
///
/// # Returns
///
/// Per track, `(camera, colour)` for each raw observation.
///
/// # Errors
///
/// Never fails; out-of-bounds samples clamp to the frame edge.
pub(crate) fn sample_observation_colors(
    tracks: &[FeatureTrack],
    rgb_frames: &[Image<u8, 3>],
) -> Vec<Vec<(usize, [u8; 3])>> {
    tracks
        .iter()
        .map(|track| {
            track
                .obs
                .iter()
                .map(|&(cam_idx, pixel)| (cam_idx, sample_color(rgb_frames, cam_idx, pixel)))
                .collect()
        })
        .collect()
}

/// World-frame centre of `view`, or `None` if it is unregistered.
///
/// `views` are camera→world (`T_world_cam`), so a camera's centre is simply its
/// translation — no inversion (inverting would give the world→camera term
/// `-Rᵀ·C`, not the centre).
fn view_centre(views: &[Option<Pose3d>], view: usize) -> Option<Vec3F64> {
    let pose = views.get(view)?.as_ref()?;
    Some(pose.translation)
}

/// Colour recorded for `track_id` at `view`, if that observation exists.
fn colour_for_view(
    observation_colors: &[Vec<(usize, [u8; 3])>],
    track_id: usize,
    view: usize,
) -> Option<[u8; 3]> {
    observation_colors
        .get(track_id)?
        .iter()
        .find(|(v, _)| *v == view)
        .map(|(_, c)| *c)
}

/// Orient a PCA normal axis toward the observer that sees the point most
/// head-on, and return that observer's colour.
///
/// `axis` is a unit normal with an arbitrary sign. Observers are
/// `(camera_centre, colour)`. Choosing the observer whose viewing direction is
/// most aligned with the axis (`max |dot|`) rejects grazing views, and using a
/// point's own observers (not a global mean) keeps surround captures correct.
fn orient_normal_and_pick_color(
    p: Vec3F64,
    axis: Vec3F64,
    observers: &[(Vec3F64, Option<[u8; 3]>)],
) -> (Vec3F64, [u8; 3]) {
    let first_color = observers.iter().find_map(|(_, c)| *c).unwrap_or([0, 0, 0]);
    if observers.is_empty() {
        return (axis, first_color);
    }
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_dir = Vec3F64::new(0.0, 0.0, 1.0);
    for (i, (c, _)) in observers.iter().enumerate() {
        let dir = (*c - p).normalize();
        let score = axis.dot(dir).abs();
        if score > best_score {
            best_score = score;
            best_idx = i;
            best_dir = dir;
        }
    }
    let normal = if axis.dot(best_dir) < 0.0 {
        -axis
    } else {
        axis
    };
    let color = observers[best_idx].1.unwrap_or(first_color);
    (normal, color)
}

/// Smallest-singular-value (PCA) normal axis for every point; the sign is
/// arbitrary and is fixed later by [`orient_normal_and_pick_color`].
fn pca_normals_axis(points: &[Vec3F64]) -> Vec<Vec3F64> {
    if points.is_empty() {
        return Vec::new();
    }
    let arrays: Vec<[f64; 3]> = points.iter().map(|p| p.to_array()).collect();
    let kdtree: ImmutableKdTree<f64, u32, 3, 32> = ImmutableKdTree::new_from_slice(&arrays);
    // Floor at 2: a lone point has no covariance, so it keeps an arbitrary
    // (but finite) axis rather than dropping out of the map.
    let k = NonZeroUsize::new(NORMAL_K.min(points.len()).max(2)).unwrap();

    // One scratch buffer reused across points: a 100k-point export would
    // otherwise make 100k+ small allocations.
    let mut neighbours: Vec<Vec3F64> = Vec::with_capacity(k.get());
    points
        .iter()
        .map(|p| {
            neighbours.clear();
            neighbours.extend(
                kdtree
                    .nearest_n::<kiddo::SquaredEuclidean>(&p.to_array(), k)
                    .iter()
                    .map(|nb| points[nb.item as usize]),
            );
            pca_normal(&neighbours)
        })
        .collect()
}

/// Smallest-singular-value vector of the neighbour covariance via PCA.
///
/// The covariance is symmetric PSD, so its eigenvectors are its singular
/// vectors; the right singular vector of the smallest singular value is the
/// plane normal. Uses kornia-algebra's SVD instead of a local Jacobi solver.
fn pca_normal(neighbours: &[Vec3F64]) -> Vec3F64 {
    let m = mean(neighbours);
    let mut cov = [[0.0f64; 3]; 3];
    for p in neighbours {
        let d = (*p - m).to_array();
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let cov = Mat3F64::from_cols(
        Vec3F64::new(cov[0][0], cov[1][0], cov[2][0]),
        Vec3F64::new(cov[0][1], cov[1][1], cov[2][1]),
        Vec3F64::new(cov[0][2], cov[1][2], cov[2][2]),
    );

    let svd = svd3_f64(&cov);
    let s = svd.s();
    let v = svd.v();
    let diag = [s.x_axis.x, s.y_axis.y, s.z_axis.z];
    let cols = [
        Vec3F64::from(v.x_axis),
        Vec3F64::from(v.y_axis),
        Vec3F64::from(v.z_axis),
    ];
    let mut min_i = 0;
    for i in 1..3 {
        if diag[i].total_cmp(&diag[min_i]).is_lt() {
            min_i = i;
        }
    }
    finite_normal(cols[min_i].normalize())
}

/// Return `normal` when every component is finite, otherwise a fixed axis.
fn finite_normal(normal: Vec3F64) -> Vec3F64 {
    if normal.x.is_finite() && normal.y.is_finite() && normal.z.is_finite() {
        normal
    } else {
        Vec3F64::new(0.0, 0.0, 1.0)
    }
}

fn mean(pts: &[Vec3F64]) -> Vec3F64 {
    let n = pts.len() as f64;
    if n == 0.0 {
        return Vec3F64::ZERO;
    }
    pts.iter().fold(Vec3F64::ZERO, |acc, p| acc + *p) / n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reconstruction::run_sfm;
    use crate::test_util;
    use kornia_3d::io::ply::{read_ply, write_ply_binary};
    use kornia_image::ImageSize;
    use tempfile::tempdir;

    /// Distinct solid colour per camera, so a vertex's colour identifies its view.
    const PALETTE: [[u8; 3]; 3] = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];

    fn palette_frames() -> Vec<Image<u8, 3>> {
        (0..test_util::N_FRAMES)
            .map(|i| {
                let mut frame = Image::<u8, 3>::from_size_val(
                    ImageSize {
                        width: 640,
                        height: 480,
                    },
                    0,
                )
                .unwrap();
                for px in frame.as_slice_mut().chunks_exact_mut(3) {
                    px.copy_from_slice(&PALETTE[i]);
                }
                frame
            })
            .collect()
    }

    #[test]
    fn sample_color_reads_pixel() {
        let mut frame = Image::<u8, 3>::from_size_val(
            ImageSize {
                width: 2,
                height: 1,
            },
            0,
        )
        .unwrap();
        frame.as_slice_mut().copy_from_slice(&[1, 2, 3, 4, 5, 6]);

        assert_eq!(
            sample_color(&[frame.clone()], 0, Vec2F64::new(0.0, 0.0)),
            [1, 2, 3]
        );
        assert_eq!(
            sample_color(&[frame.clone()], 0, Vec2F64::new(1.0, 0.0)),
            [4, 5, 6]
        );
        // Out-of-image pixels clamp to the border.
        assert_eq!(
            sample_color(&[frame.clone()], 0, Vec2F64::new(100.0, 100.0)),
            [4, 5, 6]
        );
        // Unknown camera index falls back to black.
        assert_eq!(sample_color(&[frame], 7, Vec2F64::new(0.0, 0.0)), [0, 0, 0]);
    }

    #[test]
    fn retain_finite_keeps_attributes_aligned() {
        let cloud = PointCloud::new(
            vec![[0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0], [1.0, 2.0, 3.0]],
            Some(vec![[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
            Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        );

        let kept = retain_finite(cloud);
        assert_eq!(kept.points(), &vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]);
        assert_eq!(kept.colors().unwrap(), &vec![[1, 2, 3], [7, 8, 9]]);
        assert_eq!(
            kept.normals().unwrap(),
            &vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        );
    }

    #[test]
    fn finite_normal_rejects_a_non_finite_axis() {
        assert_eq!(
            finite_normal(Vec3F64::new(f64::NAN, 0.0, 0.0)),
            Vec3F64::new(0.0, 0.0, 1.0)
        );
    }

    #[test]
    fn pca_normals_axis_is_finite_for_degenerate_input() {
        for points in [vec![Vec3F64::ZERO], vec![Vec3F64::ZERO, Vec3F64::ZERO]] {
            let normals = pca_normals_axis(&points);
            assert_eq!(normals.len(), points.len());
            assert!(normals
                .iter()
                .all(|n| n.x.is_finite() && n.y.is_finite() && n.z.is_finite()));
        }
    }

    #[test]
    fn pca_normals_axis_on_plane() {
        let mut points = Vec::new();
        for x in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            for y in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                points.push(Vec3F64::new(x, y, 0.0));
            }
        }
        let normals = pca_normals_axis(&points);
        assert_eq!(normals.len(), points.len());
        for n in &normals {
            // Axis is ±z (sign is fixed later by the orientation step).
            assert!(n.z.abs() > 0.99, "plane axis should be ±z, got {n:?}");
            assert!(
                (n.length() - 1.0).abs() < 1e-6,
                "normal should be unit length"
            );
        }
    }

    #[test]
    fn built_cloud_round_trips_through_the_ply_writer() {
        let tracks = test_util::synthetic_tracks();
        let recon = run_sfm(
            &tracks,
            test_util::FX,
            test_util::FY,
            test_util::CX,
            test_util::CY,
            test_util::N_FRAMES,
            None,
            crate::reconstruction::ReconstructionOverrides::default(),
        )
        .expect("synthetic scene must reconstruct");

        // No frames: every sampled colour is black, which is enough to check
        // that the export path wires the cloud through the library writer.
        let cloud = build_point_cloud(&recon, &sample_observation_colors(&tracks, &[]));
        let dir = tempdir().unwrap();
        let path = dir.path().join("out.ply");
        write_ply_binary(&path, &cloud).unwrap();

        let read_back = read_ply(&path).unwrap();
        assert_eq!(read_back.len(), cloud.len());
        assert_eq!(read_back.colors(), cloud.colors());
    }

    #[test]
    fn build_point_cloud_matches_reconstruction_point_count() {
        let tracks = test_util::synthetic_tracks();
        let recon = run_sfm(
            &tracks,
            test_util::FX,
            test_util::FY,
            test_util::CX,
            test_util::CY,
            test_util::N_FRAMES,
            None,
            crate::reconstruction::ReconstructionOverrides::default(),
        )
        .expect("synthetic scene must reconstruct");

        // One distinct solid colour per camera, so the colour picked for a
        // vertex identifies which observation (and therefore which track id /
        // surviving-observation lookup) it came from. Uniform frames would let
        // a broken mapping pass.
        let frames = palette_frames();

        let observation_colors = sample_observation_colors(&tracks, &frames);
        let cloud = build_point_cloud(&recon, &observation_colors);
        assert_eq!(cloud.len(), recon.points.len());
        let colors = cloud.colors().expect("SfM clouds are coloured");
        let normals = cloud.normals().expect("SfM clouds have normals");
        assert!(normals.iter().all(|n| n.iter().all(|c| c.is_finite())));
        // Each vertex must take the colour of its head-on observer: the
        // observer whose direction has the largest |dot| with the normal,
        // matching `orient_normal_and_pick_color`.
        for pi in 0..cloud.len() {
            let p = recon.points[pi].position;
            let normal = Vec3F64::new(normals[pi][0], normals[pi][1], normals[pi][2]);
            let mut best: Option<usize> = None;
            let mut best_score = f64::NEG_INFINITY;
            for obs in recon.observations.iter().filter(|o| o.point == pi) {
                let Some(centre) = view_centre(&recon.views, obs.view) else {
                    continue;
                };
                let score = normal.dot((centre - p).normalize()).abs();
                if score > best_score {
                    best_score = score;
                    best = Some(obs.view);
                }
            }
            if let Some(view) = best {
                assert_eq!(
                    colors[pi], PALETTE[view],
                    "vertex {pi} must take its head-on observer's colour"
                );
            }
        }
    }

    #[test]
    fn build_point_cloud_skips_non_finite_positions() {
        let tracks = test_util::synthetic_tracks();
        let mut recon = run_sfm(
            &tracks,
            test_util::FX,
            test_util::FY,
            test_util::CX,
            test_util::CY,
            test_util::N_FRAMES,
            None,
            crate::reconstruction::ReconstructionOverrides::default(),
        )
        .expect("synthetic scene must reconstruct");
        let expected = recon.points.len() - 1;
        recon.points[0].position = Vec3F64::new(f64::NAN, 0.0, 0.0);

        let frames = palette_frames();
        let observation_colors = sample_observation_colors(&tracks, &frames);
        let cloud = build_point_cloud(&recon, &observation_colors);
        assert_eq!(cloud.len(), expected);
        let colors = cloud.colors().expect("SfM clouds are coloured");
        let normals = cloud.normals().expect("SfM clouds have normals");
        assert!(cloud
            .points()
            .iter()
            .all(|p| p.iter().all(|c| c.is_finite())));
        for (index, point) in cloud.points().iter().enumerate() {
            assert_eq!(*point, recon.points[index + 1].position.to_array());
        }
        assert!(normals.iter().all(|n| n.iter().all(|c| c.is_finite())));

        // The drop must keep colours aligned: each surviving vertex still takes
        // the colour of its head-on observer in the original reconstruction.
        for ci in 0..cloud.len() {
            let pi = ci + 1;
            let p = recon.points[pi].position;
            let normal = Vec3F64::new(normals[ci][0], normals[ci][1], normals[ci][2]);
            let mut best: Option<usize> = None;
            let mut best_score = f64::NEG_INFINITY;
            for obs in recon.observations.iter().filter(|o| o.point == pi) {
                let Some(centre) = view_centre(&recon.views, obs.view) else {
                    continue;
                };
                let score = normal.dot((centre - p).normalize()).abs();
                if score > best_score {
                    best_score = score;
                    best = Some(obs.view);
                }
            }
            if let Some(view) = best {
                assert_eq!(
                    colors[ci], PALETTE[view],
                    "vertex {ci} must keep its head-on observer's colour after the drop"
                );
            }
        }
    }

    #[test]
    fn view_centre_is_pose_translation() {
        use kornia_algebra::{Mat3F64, Vec3F64};
        // Views are camera→world (`T_world_cam`), so the centre IS the
        // translation; inverting first (the old bug) returns -Rᵀ·C.
        let rot = Mat3F64::from_cols(
            Vec3F64::new(0.0, 0.0, -1.0),
            Vec3F64::new(0.0, 1.0, 0.0),
            Vec3F64::new(1.0, 0.0, 0.0),
        );
        let pose = Pose3d::new(rot, Vec3F64::new(1.0, 2.0, 3.0));
        let views = [Some(pose), None];
        assert_eq!(view_centre(&views, 0), Some(Vec3F64::new(1.0, 2.0, 3.0)));
        assert_eq!(
            view_centre(&views, 1),
            None,
            "unregistered view has no centre"
        );
        assert_eq!(
            view_centre(&views, 9),
            None,
            "out-of-range view has no centre"
        );
    }

    #[test]
    fn orient_normal_picks_head_on_observer_and_color() {
        let p = Vec3F64::new(0.0, 0.0, 0.0);
        let axis = Vec3F64::new(0.0, 0.0, 1.0);
        // A grazing observer to the side, a head-on observer on +z. The
        // head-on one must win even though it is second in the list, and its
        // colour is the one returned.
        let grazing = (Vec3F64::new(1.0, 0.0, 0.1), Some([9, 9, 9]));
        let head_on = (Vec3F64::new(0.0, 0.0, 5.0), Some([1, 2, 3]));
        let (normal, color) = orient_normal_and_pick_color(p, axis, &[grazing, head_on]);
        assert!(normal.z > 0.99, "normal should point at the head-on camera");
        assert_eq!(color, [1, 2, 3]);

        // An observer on −z flips the axis.
        let (flipped, _) =
            orient_normal_and_pick_color(p, axis, &[(Vec3F64::new(0.0, 0.0, -5.0), None)]);
        assert!(flipped.z < -0.99, "normal must flip toward a −z observer");

        // No observers: axis unchanged, colour defaults to black.
        let (unchanged, color) = orient_normal_and_pick_color(p, axis, &[]);
        assert_eq!(unchanged, axis);
        assert_eq!(color, [0, 0, 0]);
    }

    #[test]
    fn sample_observation_colors_reads_each_observation() {
        // Two frames of distinct colours; a track observed in both must carry a
        // colour per view (not just the first).
        let mut f0 = Image::<u8, 3>::from_size_val(
            ImageSize {
                width: 1,
                height: 1,
            },
            0,
        )
        .unwrap();
        f0.as_slice_mut().copy_from_slice(&[10, 20, 30]);
        let mut f1 = Image::<u8, 3>::from_size_val(
            ImageSize {
                width: 1,
                height: 1,
            },
            0,
        )
        .unwrap();
        f1.as_slice_mut().copy_from_slice(&[40, 50, 60]);
        let tracks = vec![FeatureTrack {
            obs: vec![(0, Vec2F64::new(0.0, 0.0)), (1, Vec2F64::new(0.0, 0.0))],
        }];
        let colors = sample_observation_colors(&tracks, &[f0, f1]);
        assert_eq!(colors.len(), 1);
        assert_eq!(colors[0], vec![(0, [10, 20, 30]), (1, [40, 50, 60])]);
    }
}
