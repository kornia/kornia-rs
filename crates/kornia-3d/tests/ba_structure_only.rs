//! Schur bundle adjustment when every camera pose is fixed.

use kornia_3d::ba::{bundle_adjust, BaObservation, BaParams};
use kornia_3d::ba_schur::{bundle_adjust_schur, SchurBaError};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec3F64};

const CAMERA: PinholeCamera = PinholeCamera {
    fx: 500.0,
    fy: 500.0,
    cx: 320.0,
    cy: 240.0,
    k1: 0.0,
    k2: 0.0,
    p1: 0.0,
    p2: 0.0,
};

fn truth() -> [Vec3F64; 5] {
    [
        Vec3F64::new(0.0, 0.0, 5.0),
        Vec3F64::new(-1.2, 0.8, 4.0),
        Vec3F64::new(1.5, -0.9, 6.0),
        Vec3F64::new(0.4, 1.1, 7.0),
        Vec3F64::new(-0.7, -1.3, 4.5),
    ]
}

/// The cameras also differ in depth: focal length and depth are ambiguous for sideways motion alone.
fn poses() -> Vec<Pose3d> {
    [(0.0, 0.0, 0.0), (-1.0, 0.0, 1.0), (0.3, -0.8, -1.0)]
        .map(|(x, y, z)| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, y, z)))
        .to_vec()
}

/// Every pose sees every point, with all poses fixed.
fn observations(poses: &[Pose3d], fixed_point: bool) -> Vec<BaObservation> {
    let mut out = Vec::new();
    for (pose_idx, pose) in poses.iter().enumerate() {
        for (point_idx, point) in truth().iter().enumerate() {
            let p = pose.transform_point(point);
            out.push(BaObservation {
                pose_idx,
                point_idx,
                pixel: [
                    (CAMERA.fx * p.x / p.z + CAMERA.cx) as f32,
                    (CAMERA.fy * p.y / p.z + CAMERA.cy) as f32,
                ],
                fixed_pose: true,
                fixed_point,
                ..Default::default()
            });
        }
    }
    out
}

fn perturbed() -> Vec<Vec3F64> {
    truth().map(|p| p + Vec3F64::new(0.2, -0.2, 0.5)).to_vec()
}

fn params(sparse: bool) -> BaParams {
    BaParams {
        max_iterations: 50,
        sparse_reduced_system: sparse,
        ..Default::default()
    }
}

fn assert_near_truth(points: &[Vec3F64], tol: f64, case: &str) {
    assert_eq!(points.len(), truth().len());
    for (i, (p, t)) in points.iter().zip(&truth()).enumerate() {
        let err = (*p - *t).length();
        assert!(err < tol, "{case}: point {i} is {err} m off");
    }
}

#[test]
fn fixed_poses_refine_the_points() {
    let poses = poses();
    let obs = observations(&poses, false);
    let joint = bundle_adjust(&poses, &perturbed(), &obs, &CAMERA, &params(false)).unwrap();
    assert_near_truth(&joint.points, 1e-3, "bundle_adjust");
    for sparse in [false, true] {
        let case = format!("sparse={sparse}");
        let result =
            bundle_adjust_schur(&poses, &perturbed(), &obs, &CAMERA, &params(sparse)).unwrap();
        assert_near_truth(&result.points, 1e-3, &case);
        for (out, input) in result.poses.iter().zip(&poses) {
            assert_eq!(out.rotation, input.rotation, "{case}");
            assert_eq!(out.translation, input.translation, "{case}");
        }
    }
}

#[test]
fn fixed_poses_refine_the_focal_length() {
    let poses = poses();
    let seed = PinholeCamera {
        fx: 450.0,
        fy: 450.0,
        ..CAMERA
    };
    for fixed_point in [false, true] {
        let obs = observations(&poses, fixed_point);
        let start = if fixed_point {
            truth().to_vec()
        } else {
            perturbed()
        };
        for sparse in [false, true] {
            let case = format!("fixed_point={fixed_point} sparse={sparse}");
            let params = BaParams {
                refine_focal: true,
                ..params(sparse)
            };
            let result = bundle_adjust_schur(&poses, &start, &obs, &seed, &params).unwrap();
            let fx = result.camera.expect("a free focal is reported").fx;
            assert!((fx - CAMERA.fx).abs() < 0.1, "{case}: fx {fx}");
            assert_near_truth(&result.points, 2e-3, &case);
        }
    }
}

#[test]
fn nothing_free_is_an_error() {
    let poses = poses();
    let fixed = observations(&poses, true);
    let out_of_range = [BaObservation {
        pose_idx: poses.len(),
        ..Default::default()
    }];
    for (case, obs, refine_focal) in [
        ("all fixed", &fixed[..], false),
        ("no observations", &[], false),
        ("focal without observations", &[], true),
        ("focal, index out of range", &out_of_range, true),
    ] {
        let params = BaParams {
            refine_focal,
            ..params(false)
        };
        let err = bundle_adjust_schur(&poses, &truth(), obs, &CAMERA, &params).err();
        assert!(
            matches!(err, Some(SchurBaError::NoFreeVariables)),
            "{case}: {err:?}"
        );
    }
}

/// One free observation frees the pose or point, and its other observations still count.
#[test]
fn a_pose_or_point_freed_once_uses_all_its_observations() {
    let poses = poses();
    let mut obs = observations(&poses, true);
    for o in &mut obs {
        // Point 0 is free in the first view only: one view alone cannot give its depth.
        o.fixed_point = !(o.point_idx == 0 && o.pose_idx == 0);
        // Pose 2 is free for point 1 only: one point alone cannot give a pose.
        o.fixed_pose = !(o.pose_idx == 2 && o.point_idx == 1);
    }
    let mut start_poses = poses.clone();
    start_poses[2].translation += Vec3F64::new(0.05, -0.04, 0.03);
    let mut points = truth().to_vec();
    points[0] += Vec3F64::new(0.2, -0.2, 0.5);
    let result = bundle_adjust_schur(&start_poses, &points, &obs, &CAMERA, &params(false)).unwrap();
    assert_near_truth(&result.points, 1e-3, "mixed flags");
    let err = (result.poses[2].translation - poses[2].translation).length();
    assert!(err < 1e-3, "pose 2 is {err} m off");
}
