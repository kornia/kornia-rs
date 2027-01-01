use super::*;

#[test]
fn tukey_rejecting_a_pixel_still_allows_its_depth_to_move_the_point() {
    let obs = BaObservation {
        pixel: [420.0, 240.0],
        fixed_pose: true,
        ..Default::default()
    }
    .with_depth(5.0, 1.0);
    let params = BaParams {
        robust: RobustKernelKind::Tukey,
        robust_scale_sq: 0.25,
        depth_robust_scale_sq: 4.0,
        ..Default::default()
    };
    let result = bundle_adjust_schur(
        &[Pose3d::IDENTITY],
        &[Vec3F64::new(0.0, 0.0, 6.0)],
        &[obs],
        &test_camera(),
        &params,
    )
    .unwrap();
    assert!((result.points[0].z - 5.0).abs() < 1e-4);
    assert!(result.points[0].x.abs() < 1e-6);
    assert!((result.final_cost - 0.25 / 6.0).abs() < 1e-6);
}

#[test]
fn tukey_bundle_adjustment_recovers_clean_projections() {
    let (poses, points, obs, camera) = perturbed_two_view_problem();
    let params = BaParams {
        robust: RobustKernelKind::Tukey,
        robust_scale_sq: 20.0 * 20.0,
        ..Default::default()
    };
    for result in [
        crate::ba::bundle_adjust(&poses, &points, &obs, &camera, &params).unwrap(),
        bundle_adjust_schur(&poses, &points, &obs, &camera, &params).unwrap(),
    ] {
        assert!(result.final_cost < 1e-4, "cost={}", result.final_cost);
    }
}
