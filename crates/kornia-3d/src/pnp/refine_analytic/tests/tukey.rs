use super::*;

#[test]
fn tukey_refiners_recover_pose_with_and_without_an_outlier() {
    let params = LMRefineParams {
        robust: RobustKernelKind::Tukey,
        ..params()
    };
    assert!(refine_pose_lm_analytic_supports(&params));
    for outlier in [false, true] {
        let (world, image, k, truth) = scene(outlier);
        let r = truth.r.as_mat3af32();
        let t = truth.t.as_vec3af32() + Vec3AF32::new(0.004, -0.003, 0.002);
        for result in [
            refine_pose_lm(&world, &image, &k, &r, &t, None, &params),
            refine_pose_lm_analytic(&world, &image, &k, &r, &t, &params, true),
        ] {
            let pose = result.unwrap();
            assert!((pose.translation - truth.t.as_vec3af32()).length() < 1e-4);
            assert!((pose.rotation.x_axis() - r.x_axis()).length() < 1e-4);
            assert!((pose.rotation.y_axis() - r.y_axis()).length() < 1e-4);
        }
    }
}

#[test]
fn tukey_refiners_reject_residuals_exactly_at_the_cutoff() {
    // All projections are (0, 0), so the squared residual is exactly 2.
    let points = [Vec3AF32::new(0.0, 0.0, 4.0); 3];
    let image = [Vec2F32::new(1.0, 1.0); 3];
    let k = Mat3AF32::IDENTITY;
    let t = Vec3AF32::ZERO;
    for cutoff in [2.0, f32::from_bits(2.0_f32.to_bits() + 1)] {
        let params = LMRefineParams {
            robust: RobustKernelKind::Tukey,
            robust_scale_sq: cutoff,
            max_iterations: 0,
            ..params()
        };
        for result in [
            refine_pose_lm(&points, &image, &k, &k, &t, None, &params),
            refine_pose_lm_analytic(&points, &image, &k, &k, &t, &params, true),
        ] {
            if cutoff == 2.0 {
                assert!(
                    matches!(result, Err(PnPError::RefinementFailed(_))),
                    "{result:?}"
                );
            } else {
                assert!(result.is_ok(), "{result:?}");
            }
        }
    }
}

#[test]
fn tukey_support_matches_the_weights_at_a_rounding_boundary() {
    // (1/5)² + (7/5)² = 2. Division rounds below the cutoff, while
    // multiplying by the reciprocal in the normal equations rounds above.
    let points = [Vec3AF32::new(1.0, 7.0, 5.0); 3];
    let image = [Vec2F32::new(0.0, 0.0); 3];
    let params = LMRefineParams {
        robust: RobustKernelKind::Tukey,
        robust_scale_sq: 2.0,
        ..params()
    };
    let result = refine_pose_lm_analytic(
        &points,
        &image,
        &Mat3AF32::IDENTITY,
        &Mat3AF32::IDENTITY,
        &Vec3AF32::ZERO,
        &params,
        true,
    );
    assert!(
        matches!(result, Err(PnPError::RefinementFailed(_))),
        "{result:?}"
    );
}

#[test]
fn tukey_refiners_fail_when_every_observation_is_rejected() {
    let (world, mut image, k, truth) = scene(false);
    for uv in &mut image {
        uv.x += 50.0;
    }
    let r = truth.r.as_mat3af32();
    let t = truth.t.as_vec3af32();
    for max_iterations in [0, 10] {
        let params = LMRefineParams {
            robust: RobustKernelKind::Tukey,
            max_iterations,
            ..params()
        };
        for result in [
            refine_pose_lm(&world, &image, &k, &r, &t, None, &params),
            refine_pose_lm_analytic(&world, &image, &k, &r, &t, &params, false),
        ] {
            assert!(
                matches!(result, Err(PnPError::RefinementFailed(_))),
                "{result:?}"
            );
        }
    }
}

#[test]
fn tukey_preserves_cheirality_errors_for_an_infeasible_start() {
    let (mut world, image, k, _) = scene(false);
    world[0] = Vec3AF32::new(0.0, 0.0, -1.0);
    let params = LMRefineParams {
        robust: RobustKernelKind::Tukey,
        robust_scale_sq: 1e-6,
        ..params()
    };
    let result = refine_pose_lm_analytic(
        &world,
        &image,
        &k,
        &Mat3AF32::IDENTITY,
        &Vec3AF32::ZERO,
        &params,
        true,
    );
    assert!(matches!(result, Err(PnPError::CheiralityCheckFailed)));
}
