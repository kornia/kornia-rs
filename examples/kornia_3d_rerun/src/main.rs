//! Rerun visualization for synthetic `kornia-3d` camera, PnP, and point-cloud examples.
//!
//! Camera frames use RDF (x right, y down, z forward). World points, translations,
//! `MIN_DEPTH`, and `VOXEL_M` are in metres; intrinsics, pixels, RANSAC `threshold`,
//! and `RMSE_TOL` are in pixels. `POSE_TOL` bounds max entrywise error on `R` and `t`.
//! Run with: `cargo run -p kornia_3d_rerun -- --scene all`

use std::path::PathBuf;
use std::str::FromStr;

use argh::FromArgs;
use kornia_3d::camera::{CameraModel, FisheyeCamera, PinholeCamera, ProjectionReject};
use kornia_3d::pnp::{solve_pnp, solve_pnp_ransac, PnPMethod, PnPResult, RansacParams};
use kornia_3d::pointcloud::PointCloud;
use kornia_3d::voxel::{
    remove_sparse_voxels, voxel_downsample, DownsampleMode, VoxelConnectivity, VoxelLayout,
    VoxelView,
};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32, Vec3F64};
use kornia_image::ImageSize;
use rerun as rr;

type Res = Result<(), Box<dyn std::error::Error>>;

const GREEN: [[u8; 3]; 1] = [[40, 220, 80]];
const RED: [[u8; 3]; 1] = [[235, 64, 52]];
const VOXEL_M: f64 = 0.1;

#[derive(Clone, Copy)]
enum Scene {
    CameraProjection,
    PnpPose,
    PointcloudFilter,
    All,
}

impl FromStr for Scene {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "camera-projection" => Ok(Self::CameraProjection),
            "pnp-pose" => Ok(Self::PnpPose),
            "pointcloud-filter" => Ok(Self::PointcloudFilter),
            "all" => Ok(Self::All),
            o => Err(format!("unknown scene '{o}'")),
        }
    }
}

#[derive(FromArgs)]
/// Visualize synthetic kornia-3d camera, PnP, and point-cloud scenes in Rerun.
struct Args {
    /// scene: camera-projection, pnp-pose, pointcloud-filter, or all
    #[argh(option, default = "Scene::All")]
    scene: Scene,
    /// save recording to an .rrd file instead of spawning the Rerun viewer
    #[argh(option)]
    save: Option<PathBuf>,
}

fn pts3(rec: &rr::RecordingStream, path: &str, pts: Vec<[f32; 3]>, c: [[u8; 3]; 1]) -> Res {
    rec.log(path, &rr::Points3D::new(pts).with_colors(c))?;
    Ok(())
}

fn pts2(rec: &rr::RecordingStream, path: &str, pts: Vec<[f32; 2]>, c: [[u8; 3]; 1]) -> Res {
    rec.log(path, &rr::Points2D::new(pts).with_colors(c))?;
    Ok(())
}

fn f32_pts(pts: &[[f64; 3]]) -> Vec<[f32; 3]> {
    pts.iter().map(|p| p.map(|v| v as f32)).collect()
}

fn log_cam(
    rec: &rr::RecordingStream,
    cfg: (&str, f32, f32, [u8; 3]),
    cam: &impl CameraModel,
    pts: &[[f64; 3]],
) -> Res {
    let (root, ox, f, rgb) = cfg;
    let (mut p3d, mut p2d) = (Vec::with_capacity(pts.len()), Vec::with_capacity(pts.len()));
    println!("=== {root} ===");
    for &[x, y, z] in pts {
        let p = Vec3F64::new(x, y, z);
        let px = cam.project(&p).ok_or("project failed")?;
        let (jpx, jac) = cam.project_with_jacobian(&p).ok_or("jacobian failed")?;
        assert!((px - jpx).length() < 1e-12);
        let ray = cam.unproject(&px).ok_or("unproject failed")?;
        let err = (ray - p.normalize()).length();
        assert!(err < 1e-6, "{root}: round-trip error {err}");
        let (jn, u, v) = (jac[0].length(), px.x, px.y);
        println!("  ({x:.2},{y:.2},{z:.2}) -> ({u:.2},{v:.2}) |J_u|={jn:.1} err={err:.2e}");
        p3d.push([x as f32, y as f32, z as f32]);
        p2d.push([u as f32, v as f32]);
    }

    let blank = vec![0u8; 640 * 480 * 3];
    let cam_p = format!("{root}/camera");
    rec.log(root, &rr::Transform3D::from_translation([ox, 0.0, 0.0]))?;
    rec.log(root, &rr::ViewCoordinates::RDF())?;
    pts3(rec, &format!("{root}/points"), p3d, [rgb])?;
    let pin = rr::Pinhole::from_focal_length_and_resolution([f, f], [640.0, 480.0])
        .with_principal_point([320.0, 240.0])
        .with_image_plane_distance(0.5);
    let img = rr::Image::from_elements(blank.as_slice(), [640, 480], rr::ColorModel::RGB);
    rec.log(cam_p.as_str(), &pin)?;
    rec.log(cam_p.as_str(), &img)?;
    pts2(rec, &format!("{cam_p}/projected"), p2d, [rgb])
}

fn run_camera_projection(rec: &rr::RecordingStream) -> Res {
    let size = ImageSize {
        width: 640,
        height: 480,
    };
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
    let p_pts = [[0.0, 0.0, 2.0], [0.4, -0.3, 2.0], [-0.6, 0.5, 2.5]];
    let cfg = ("camera_projection/pinhole", 0.0, 500.0, [60, 200, 255]);
    log_cam(rec, cfg, &pinhole, &p_pts)?;

    let proj = |p: Vec3F64| pinhole.project_to_image(&p, 1e-6, size);
    let neg = Vec3F64::new(0.0, 0.0, -1.0);
    let far = Vec3F64::new(5.0, 0.0, 1.0);
    assert_eq!(proj(neg), Err(ProjectionReject::BelowMinDepth));
    assert_eq!(proj(far), Err(ProjectionReject::OutOfImage));
    let ok = proj(Vec3F64::new(0.4, -0.3, 2.0)).map_err(|e| format!("rejected: {e:?}"))?;
    println!("  pinhole bounds check ok at ({:.2}, {:.2})", ok.x, ok.y);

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
    let f_pts = [[0.0, 0.0, 2.0], [1.5, 0.5, 0.4], [1.0, -0.4, -0.2]];
    let cfg = ("camera_projection/fisheye", 4.0, 220.0, [255, 180, 60]);
    log_cam(rec, cfg, &fisheye, &f_pts)
}

fn run_pnp_pose(rec: &rr::RecordingStream) -> Res {
    let (fx, fy, cx, cy) = (800.0_f32, 800.0_f32, 640.0_f32, 480.0_f32);
    let k = Mat3AF32::from_cols_array(&[fx, 0.0, 0.0, 0.0, fy, 0.0, cx, cy, 1.0]);
    let (sy, cy_r) = 12.0_f32.to_radians().sin_cos();
    let (sx, cx_r) = (-6.0_f32).to_radians().sin_cos();
    let r_y = Mat3AF32::from_cols_array(&[cy_r, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy_r]);
    let r_x = Mat3AF32::from_cols_array(&[1.0, 0.0, 0.0, 0.0, cx_r, sx, 0.0, -sx, cx_r]);
    let (r_gt, t_gt) = (r_y * r_x, Vec3AF32::new(0.25, -0.15, 3.5));

    let pose_err = |pose: &PnPResult| {
        let (a, b) = (pose.rotation.to_cols_array(), r_gt.to_cols_array());
        let r_e = (0..9).fold(0.0_f32, |m, i| m.max((a[i] - b[i]).abs()));
        let dt = pose.translation - t_gt;
        (r_e, dt.x.abs().max(dt.y.abs()).max(dt.z.abs()))
    };

    let mut world = Vec::with_capacity(16);
    for z in [-0.25_f32, 0.3] {
        for i in 0..6 {
            let x = -0.6 + (i % 3) as f32 * 0.6;
            let y = -0.3 + (i / 3) as f32 * 0.6;
            world.push(Vec3AF32::new(x, y, z));
        }
    }
    let proj = |&p: &Vec3AF32| {
        let pc = r_gt * p + t_gt;
        Vec2F32::new(fx * pc.x / pc.z + cx, fy * pc.y / pc.z + cy)
    };
    let mut img: Vec<_> = world.iter().map(proj).collect();
    let n_in = world.len();

    let epnp = solve_pnp(&world, &img, &k, None, PnPMethod::EPnPDefault)?;
    let (er, et) = pose_err(&epnp);
    let e_rmse = epnp.reproj_rmse.ok_or("EPnP did not report RMSE")?;
    assert!(er < 1e-3 && et < 1e-3 && e_rmse < 1e-2);
    println!("EPnP ({n_in} pts): rot={er:.2e}, trans={et:.2e}, rmse={e_rmse:.4} px");

    for (p, uv) in [
        ([0.4, 0.2, 0.1], [40.0, 60.0]),
        ([-0.5, -0.1, -0.2], [1210.0, 90.0]),
        ([0.1, -0.4, 0.25], [90.0, 910.0]),
        ([-0.2, 0.5, -0.1], [1180.0, 880.0]),
    ] {
        world.push(Vec3AF32::new(p[0], p[1], p[2]));
        img.push(Vec2F32::new(uv[0], uv[1]));
    }

    let params = RansacParams {
        max_iterations: 200,
        threshold: 4.0,
        confidence: 0.999,
        random_seed: Some(42),
        ..RansacParams::DEFAULT
    };
    let rsc = solve_pnp_ransac(&world, &img, &k, None, PnPMethod::AP3PDefault, &params)?;
    let (re, te) = pose_err(&rsc.pose);
    let rmse = rsc
        .pose
        .reproj_rmse
        .ok_or("RANSAC PnP did not report RMSE")?;
    assert_eq!(rsc.inliers.len(), n_in);
    assert!(rsc.inlier_mask[..n_in].iter().all(|&b| b));
    assert!(rsc.inlier_mask[n_in..].iter().all(|&b| !b));
    assert!(re < 1e-3 && te < 1e-3 && rmse < 1e-2);
    let (n_tot, it) = (world.len(), rsc.num_iterations);
    println!("AP3P+RANSAC ({n_tot}): in={n_in} it={it} r={re:.2e} t={te:.2e} rmse={rmse:.4}");

    let (mut in3, mut out3, mut in2, mut out2) = (vec![], vec![], vec![], vec![]);
    for ((p, uv), &ok) in world.iter().zip(&img).zip(&rsc.inlier_mask) {
        let (p3, p2) = if ok {
            (&mut in3, &mut in2)
        } else {
            (&mut out3, &mut out2)
        };
        p3.push([p.x, p.y, p.z]);
        p2.push([uv.x, uv.y]);
    }

    rec.log("pnp_pose", &rr::ViewCoordinates::RDF())?;
    pts3(rec, "pnp_pose/world/inliers", in3, GREEN)?;
    pts3(rec, "pnp_pose/world/outliers", out3, RED)?;
    // p_camera = R * p_world + t is a ChildFromParent transform in Rerun.
    let cams = [
        ("pnp_pose/camera_gt", r_gt, t_gt, 0.65_f32),
        (
            "pnp_pose/camera_epnp",
            epnp.rotation,
            epnp.translation,
            0.58,
        ),
        (
            "pnp_pose/camera_ransac",
            rsc.pose.rotation,
            rsc.pose.translation,
            0.50,
        ),
    ];
    for (path, r, t, dist) in cams {
        let c = r.to_cols_array();
        let mat = [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]];
        let tf = rr::Transform3D::from_translation_mat3x3([t.x, t.y, t.z], mat)
            .with_relation(rr::TransformRelation::ChildFromParent);
        let pin = rr::Pinhole::from_focal_length_and_resolution([fx, fy], [1280.0, 960.0])
            .with_principal_point([cx, cy])
            .with_image_plane_distance(dist);
        rec.log(path, &tf)?;
        rec.log(path, &pin)?;
    }
    pts2(rec, "pnp_pose/camera_ransac/inliers_2d", in2, GREEN)?;
    pts2(rec, "pnp_pose/camera_ransac/outliers_2d", out2, RED)
}

fn run_pointcloud_filter(rec: &rr::RecordingStream) -> Res {
    let (mut pts, mut cols, mut norms) = (vec![], vec![], vec![]);
    let offs = [
        [0.02, 0.02, 0.02],
        [0.07, 0.03, 0.04],
        [0.03, 0.08, 0.06],
        [0.08, 0.07, 0.08],
    ];
    for idx in 0..27_usize {
        let g = [idx / 9, (idx / 3) % 3, idx % 3];
        let b = g.map(|i| i as f64 * VOXEL_M);
        let col = g.map(|i| (i * 100 + 30) as u8);
        for o in offs {
            pts.push([b[0] + o[0], b[1] + o[1], b[2] + o[2]]);
            cols.push(col);
            norms.push([0.0, 0.0, 1.0]);
        }
    }
    for out in [[2.05, 0.05, 0.05], [0.05, 2.05, 0.05], [0.05, 0.05, 2.05]] {
        pts.push(out);
        cols.push([255, 0, 0]);
        norms.push([0.0, 1.0, 0.0]);
    }
    let cloud = PointCloud::new(pts, Some(cols), Some(norms));
    assert_eq!(cloud.len(), 111);

    let layout = VoxelLayout::new(VOXEL_M, [0.0; 3])?;
    let ds = voxel_downsample(&cloud, &layout, DownsampleMode::Centroid)?;
    assert_eq!(ds.len(), 30);
    assert!(ds.colors().is_some());

    let view = VoxelView::new(&cloud, &layout)?;
    let (l0, l1, l2) = (view.len(), view.first().len(), view.nearest().len());
    assert_eq!((l0, l1, l2), (30, 30, 30));

    let filt_v = remove_sparse_voxels(&ds, &layout, VoxelConnectivity::TwentySix, 3)?;
    let filt = filt_v.to_point_cloud();
    assert_eq!(filt.len(), 27);
    println!(
        "raw={} voxels={} ds={} filt={}",
        cloud.len(),
        l0,
        ds.len(),
        filt.len()
    );

    let raw_cols = cloud.colors().into_iter().flatten().copied();
    let snap = |v: f64| (((v / VOXEL_M).floor() + 0.5) * VOXEL_M) as f32;
    let vox_c: Vec<_> = ds.points().iter().map(|p| p.map(snap)).collect();
    let kept = filt.points();
    let near = |a: &[f64; 3], b: &[f64; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-12);
    let rem: Vec<_> = ds
        .points()
        .iter()
        .filter(|p| !kept.iter().any(|k| near(p, k)))
        .map(|p| p.map(|v| v as f32))
        .collect();
    assert_eq!(rem.len(), 3);

    let sizes = vec![[VOXEL_M as f32; 3]; 30];
    let boxes = rr::Boxes3D::from_centers_and_sizes(vox_c, sizes).with_colors([[110, 170, 230]]);
    let raw = rr::Points3D::new(f32_pts(cloud.points())).with_colors(raw_cols);
    rec.log("pointcloud_filter/input_cloud", &raw)?;
    rec.log("pointcloud_filter/voxel_grid", &boxes)?;
    pts3(rec, "pointcloud_filter/kept_points", f32_pts(kept), GREEN)?;
    pts3(rec, "pointcloud_filter/removed_points", rem, RED)
}

fn main() -> Res {
    let args: Args = argh::from_env();
    let builder = rr::RecordingStreamBuilder::new("kornia_3d_rerun");
    let rec = match &args.save {
        Some(path) => builder.save(path)?,
        None => builder.spawn()?,
    };
    match args.scene {
        Scene::CameraProjection => run_camera_projection(&rec),
        Scene::PnpPose => run_pnp_pose(&rec),
        Scene::PointcloudFilter => run_pointcloud_filter(&rec),
        Scene::All => {
            run_camera_projection(&rec)?;
            run_pnp_pose(&rec)?;
            run_pointcloud_filter(&rec)
        }
    }
}
