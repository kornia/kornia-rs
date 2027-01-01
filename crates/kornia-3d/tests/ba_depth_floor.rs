use kornia_3d::ba::{bundle_adjust, BaObservation, BaParams, BaResult};
use kornia_3d::ba_schur::bundle_adjust_schur;
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_3d::ransac::RobustKernelKind;
use kornia_algebra::{Mat3F64, Vec3F64};

#[test]
fn reprojection_floor_preserves_exact_scene_at_two_scales() {
    let camera = PinholeCamera::IDENTITY;
    let poses =
        [0.0, -0.00012, 0.00008].map(|x| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0)));
    let points: [_; 30] = std::array::from_fn(|i| {
        Vec3F64::new(
            (i % 6) as f64 * 0.00005 - 0.00013,
            (i / 6) as f64 * 0.00005 - 0.0001,
            0.0004 + (i % 7) as f64 * 0.00005,
        )
    });
    let mut observations = Vec::new();
    let mut exact = Vec::new();
    for (point_idx, point) in points.iter().enumerate() {
        for (pose_idx, pose) in poses.iter().enumerate() {
            let uv = camera
                .project_to_pixel(&pose.transform_point(point), 0.0)
                .unwrap();
            exact.push(uv);
            observations.push(BaObservation {
                pose_idx,
                point_idx,
                pixel: [uv.x as f32, uv.y as f32],
                fixed_pose: pose_idx < 2,
                ..Default::default()
            });
        }
    }
    let params = BaParams {
        max_iterations: 100,
        robust: RobustKernelKind::Huber,
        robust_scale_sq: 0.01_f32.powi(2),
        ..Default::default()
    };

    // All 90 depths cross the old floor. Score without the solver's clamp at 500 px focal length.
    let [small, large] = [1.0, 16.0].map(|scale| {
        let poses = poses.map(|p| Pose3d::new(p.rotation, p.translation * scale));
        let points = points.map(|p| p * scale);
        let rms_px = |result: BaResult| {
            let mut sum = 0.0;
            for (o, uv) in observations.iter().zip(&exact) {
                let pc = result.poses[o.pose_idx].transform_point(&result.points[o.point_idx]);
                let Some(projected) = camera.project_to_pixel(&pc, 0.0) else {
                    return f64::INFINITY;
                };
                let error = projected - *uv;
                sum += error.dot(error);
            }
            500.0 * (sum / observations.len() as f64).sqrt()
        };
        [
            rms_px(bundle_adjust(&poses, &points, &observations, &camera, &params).unwrap()),
            rms_px(bundle_adjust_schur(&poses, &points, &observations, &camera, &params).unwrap()),
        ]
    });
    for (a, b) in small.into_iter().zip(large) {
        assert!(
            a < 0.01 && b < 0.01 && (a - b).abs() < 1e-4,
            "RMS px at 1× {small:?}, 16× {large:?}"
        );
    }
}

#[test]
fn reprojection_floor_keeps_legacy_cost_at_median_depth_two() {
    let camera = PinholeCamera::IDENTITY;
    let poses = [Pose3d::IDENTITY];
    let points = [
        Vec3F64::new(0.0005, 0.0, 0.0005),
        Vec3F64::new(0.0, 0.0, 2.0),
        Vec3F64::new(0.0, 0.0, 3.0),
    ];
    let mut obs = [0, 1, 2].map(|point_idx| BaObservation {
        point_idx,
        fixed_pose: true,
        ..Default::default()
    });
    obs[0].pixel = [1.0, 0.0];

    // Only the shallow point contributes a residual of −0.5. Dense BA skips
    // fully fixed pairs, so score its initial state before allowing the point to move.
    let params = BaParams {
        max_iterations: 0,
        ..Default::default()
    };
    let dense = bundle_adjust(&poses, &points, &obs, &camera, &params).unwrap();
    obs[0].fixed_point = true;
    let schur = bundle_adjust_schur(&poses, &points, &obs, &camera, &BaParams::default()).unwrap();
    // Dense BA sums squared residuals, Schur sums half their squares.
    assert_eq!(dense.final_cost.to_bits(), 0.25_f32.to_bits());
    assert_eq!(schur.final_cost.to_bits(), 0.125_f32.to_bits());
}

fn dense_cost_with_zero_depth_outlier(depth: f64, poses: &[Pose3d], max_iterations: usize) -> f32 {
    let camera = PinholeCamera {
        fx: 500.0,
        fy: 500.0,
        ..PinholeCamera::IDENTITY
    };
    let points = [
        Vec3F64::new(0.01 * depth, 0.0, depth),
        Vec3F64::new(0.0, 0.0, depth),
        Vec3F64::new(1.0, 0.0, 0.0),
    ];
    let mut obs = Vec::new();
    for (pose_idx, pose) in poses.iter().enumerate() {
        let pixel = camera
            .project_to_pixel(&pose.transform_point(&points[1]), 0.0)
            .unwrap();
        obs.extend([0, 1, 2].map(|point_idx| BaObservation {
            pose_idx,
            point_idx,
            pixel: [pixel.x as f32, pixel.y as f32],
            fixed_pose: true,
            ..Default::default()
        }));
    }
    let params = BaParams {
        max_iterations,
        ..Default::default()
    };
    bundle_adjust(poses, &points, &obs, &camera, &params)
        .unwrap()
        .final_cost
}

#[test]
fn dense_initial_cost_is_finite_with_zero_depth_outlier() {
    let cost = dense_cost_with_zero_depth_outlier(1e-20, &[Pose3d::IDENTITY], 0);
    assert!(cost.is_finite(), "initial cost {cost:e}");
}

#[test]
fn dense_normal_equations_reduce_cost_with_zero_depth_outlier() {
    // A second fixed view constrains the free points along the first camera's rays.
    let depth = 1e-6;
    let poses = [
        Pose3d::IDENTITY,
        Pose3d::new(
            Mat3F64::IDENTITY,
            Vec3F64::new(-0.1 * depth, 0.0, 0.5 * depth),
        ),
    ];
    let initial = dense_cost_with_zero_depth_outlier(depth, &poses, 0);
    let final_cost = dense_cost_with_zero_depth_outlier(depth, &poses, 10);
    assert!(
        initial.is_finite() && final_cost.is_finite() && final_cost < 0.99 * initial,
        "cost {initial:e} -> {final_cost:e}"
    );
}
