//! Moving the world origin must preserve the camera-frame geometry of a BA problem.

use kornia_3d::ba::{bundle_adjust, BaMotionPrior, BaObservation, BaParams, BaPosePrior, BaResult};
use kornia_3d::ba_schur::{
    bundle_adjust_schur, bundle_adjust_schur_with_all_priors, bundle_adjust_schur_with_priors,
};
use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec3F64, SO3F64};

const CAMERA: PinholeCamera = PinholeCamera {
    fx: 600.0,
    fy: 600.0,
    cx: 320.0,
    cy: 240.0,
    k1: 0.0,
    k2: 0.0,
    p1: 0.0,
    p2: 0.0,
};
const SHIFTS: &[f64] = &[87., 500., 1000., 5000., 10000., 50000.];

#[derive(Clone, Copy, Debug)]
enum Solver {
    Joint,
    PoseOnly,
    Schur,
    Depth,
    Priors,
    Motion,
}

impl Solver {
    fn has_depth(self) -> bool {
        matches!(self, Self::Depth | Self::Priors | Self::Motion)
    }
}

fn up(pose: &Pose3d) -> Vec3F64 {
    pose.rotation.transpose() * Vec3F64::new(0., -1., 0.)
}

fn pose_at(i: usize, scale: f64, shift: Vec3F64, perturb: bool) -> Pose3d {
    let i = i as f64;
    let mut centre = Vec3F64::new(0.501, -0.023, 0.017) * i;
    let mut r = SO3F64::exp(Vec3F64::new(0.007, -0.04, 0.003) * i).matrix();
    if perturb {
        centre += Vec3F64::new(0.04 * i, -0.03, 0.05);
        r *= SO3F64::exp(Vec3F64::new(0.03, -0.025, 0.02)).matrix();
    }
    Pose3d::new(r, -(r * (centre * scale + shift)))
}

fn landmarks(scale: f64, outlier: bool) -> Vec<Vec3F64> {
    let mut truth: Vec<_> = (0..30)
        .map(|k| {
            let k = f64::from(k);
            Vec3F64::new(
                1.6 * (0.43 * k).sin(),
                1.2 * (0.31 * k).cos(),
                4.5 + 1.5 * (0.57 * k).sin(),
            ) * scale
        })
        .collect();
    if outlier {
        truth.push(Vec3F64::new(1e5, -2e5, 1e6));
    }
    truth
}

fn measurements(solver: Solver, truth: &[Vec3F64], scale: f64, fixed: bool) -> Vec<BaObservation> {
    // Schur uses relative cost decrease. Bracket each pixel with two readings
    // to give a nonzero residual floor without moving the least-squares optimum.
    let offsets: &[f32] = match solver {
        Solver::Joint | Solver::PoseOnly => &[0.],
        _ => &[-0.01, 0.01],
    };
    let mut obs = Vec::new();
    for i in 0..5 {
        let gt = pose_at(i, scale, Vec3F64::ZERO, false);
        for (j, p) in truth.iter().enumerate() {
            let pc = gt.transform_point(p);
            let pixel = CAMERA.project_to_pixel(&pc, 0.).unwrap();
            for &dx in offsets {
                obs.push(BaObservation {
                    pose_idx: i,
                    point_idx: j,
                    pixel: [pixel.x as f32 + dx, pixel.y as f32],
                    fixed_pose: i < 2,
                    fixed_point: fixed,
                    depth_meas: solver.has_depth().then_some(pc.z as f32),
                    depth_sigma: 0.02,
                });
            }
        }
    }
    obs
}

fn solve(solver: Solver, scale: f64, metres: f64, outlier: bool) -> BaResult {
    let shift = Vec3F64::new(metres, -0.5 * metres, 0.25 * metres) * scale;
    let fixed = matches!(solver, Solver::PoseOnly) || outlier;
    let truth = landmarks(scale, outlier);
    let points: Vec<_> = truth
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            let k = k as f64;
            let noise = Vec3F64::new((0.7 * k).sin(), (0.9 * k).cos(), (0.5 * k).sin());
            p + shift + noise * if fixed { 0.0 } else { 0.04 * scale }
        })
        .collect();
    let poses: Vec<_> = (0..5).map(|i| pose_at(i, scale, shift, i >= 2)).collect();
    let readings = measurements(solver, &truth, scale, fixed);
    let mut params = BaParams {
        max_iterations: 50,
        ..Default::default()
    };
    if !matches!(solver, Solver::Joint | Solver::PoseOnly) {
        params.cost_tolerance = 1e-3;
    }
    let mut rounding = 0.0_f64;
    let priors: Vec<_> = (0..poses.len())
        .map(|i| {
            if i < 2 || !matches!(solver, Solver::Priors | Solver::Motion) {
                return None;
            }
            let gt = pose_at(i, scale, Vec3F64::ZERO, false);
            let c = gt.camera_centre() + shift;
            // At 50 km adjacent f32 centres are 3.90625 mm apart. Measure the
            // actual input rounding so near-origin cases retain tight bounds.
            let rounded = c.as_vec3af32();
            rounding = rounding.max((Vec3F64::from(rounded) - c).length() / scale);
            Some(
                BaPosePrior::new(rounded.to_array(), 0.01)
                    .with_up(up(&gt).as_vec3af32().to_array(), 0.005),
            )
        })
        .collect();
    let result = match solver {
        Solver::Joint | Solver::PoseOnly => {
            bundle_adjust(&poses, &points, &readings, &CAMERA, &params).unwrap()
        }
        Solver::Schur | Solver::Depth => {
            bundle_adjust_schur(&poses, &points, &readings, &CAMERA, &params).unwrap()
        }
        Solver::Priors => bundle_adjust_schur_with_priors(
            &poses,
            &points,
            &readings,
            &CAMERA,
            &params,
            Some(&priors),
        )
        .unwrap(),
        Solver::Motion => {
            let motion = BaMotionPrior {
                i0: 2,
                i1: 3,
                i2: 4,
                alpha: 0.5,
                position_sigma: 0.002,
                orientation_sigma: 0.002,
            };
            bundle_adjust_schur_with_all_priors(
                &poses,
                &points,
                &readings,
                &CAMERA,
                &params,
                Some(&priors),
                Some(&[motion]),
            )
            .unwrap()
        }
    };
    let case = format!("{solver:?} at {metres} m (scale {scale})");
    assert!(result.converged, "{case}: cost {}", result.final_cost);
    assert_eq!(result.poses.len(), poses.len());
    assert_eq!(result.points.len(), points.len());
    for (a, b) in result.poses[..2].iter().zip(&poses) {
        assert_pose_bits(a, b);
    }
    if fixed {
        for (&a, &b) in result.points.iter().zip(&points) {
            assert_eq!(bits(a), bits(b));
        }
    }
    check_geometry(&case, solver, scale, shift, rounding, &truth, result)
}

fn assert_pose_bits(a: &Pose3d, b: &Pose3d) {
    assert_eq!(bits(a.translation), bits(b.translation));
    assert_eq!(
        a.rotation.to_cols_array().map(f64::to_bits),
        b.rotation.to_cols_array().map(f64::to_bits)
    );
}

fn bits(v: Vec3F64) -> [u64; 3] {
    v.to_array().map(f64::to_bits)
}

fn check_geometry(
    case: &str,
    solver: Solver,
    scale: f64,
    shift: Vec3F64,
    rounding: f64,
    truth: &[Vec3F64],
    result: BaResult,
) -> BaResult {
    let mut local = result;
    let with_priors = matches!(solver, Solver::Priors | Solver::Motion);
    let gt_poses = (0..local.poses.len())
        .map(|i| pose_at(i, scale, Vec3F64::ZERO, false))
        .collect::<Vec<_>>();
    for (i, pose) in local.poses.iter_mut().enumerate() {
        let gt = gt_poses[i];
        let world_error = (pose.camera_centre() - shift - gt.camera_centre()).length();
        let tol = (2e-5 + rounding) * scale;
        assert!(world_error < tol, "{case}: world centre {i}: {world_error}");
        pose.translation += pose.rotation * shift;
        let centre_error = (pose.camera_centre() - gt.camera_centre()).length();
        let angle = SO3F64::from_matrix(&(pose.rotation * gt.rotation.transpose()))
            .log()
            .length();
        assert!(centre_error < tol, "{case}: centre {i}: {centre_error}");
        assert!(
            angle < 5e-6 + 0.2 * rounding,
            "{case}: rotation {i}: {angle}"
        );
        if with_priors {
            assert!((up(pose) - up(&gt)).length() < 3e-4, "{case}: up {i}");
        }
    }
    for (j, p) in local.points.iter_mut().enumerate() {
        *p -= shift;
        let err = (*p - truth[j]).length() / scale;
        assert!(err < 2e-5 + rounding, "{case}: point {j}: {err}");
        for (i, pose) in local.poses.iter().enumerate() {
            let pc = pose.transform_point(p);
            let gt = gt_poses[i].transform_point(&truth[j]);
            let pixel = CAMERA.project_to_pixel(&gt, 0.).unwrap();
            let err = CAMERA
                .reprojection_error_sq_cam(&pc, pixel.x, pixel.y)
                .unwrap()
                .sqrt();
            assert!(
                err < if with_priors { 0.1 } else { 0.001 },
                "{case}: {err} px"
            );
            if solver.has_depth() {
                assert!(
                    (pc.z - gt.z).abs() / scale < 3e-5 + rounding,
                    "{case}: depth"
                );
            }
        }
    }
    local
}

fn check_shifts(solver: Solver, scale: f64, shifts: &[f64], outlier: bool) {
    let base = solve(solver, scale, 0., outlier);
    for &m in shifts {
        let shifted = solve(solver, scale, m, outlier);
        assert!(
            (shifted.final_cost - base.final_cost).abs() < 1e-6,
            "{solver:?} at {m} m"
        );
        for (a, b) in shifted.poses.iter().zip(&base.poses) {
            assert!((a.translation - b.translation).length() / scale < 2e-6);
            for j in 0..3 {
                assert!((a.rotation.col(j) - b.rotation.col(j)).length() < 1e-6);
            }
        }
        for (a, b) in shifted.points.iter().zip(&base.points) {
            assert!((*a - *b).length() / scale < 2e-6);
        }
    }
}

#[test]
fn joint_ba_is_translation_invariant() {
    check_shifts(Solver::Joint, 1., SHIFTS, false);
    check_shifts(Solver::Joint, 1000., &[87.], false);
}

#[test]
fn pose_only_ba_is_translation_invariant() {
    check_shifts(Solver::PoseOnly, 1., SHIFTS, false);
    check_shifts(Solver::PoseOnly, 1000., &[87.], false);
}

#[test]
fn schur_is_translation_invariant() {
    check_shifts(Solver::Schur, 1., SHIFTS, false);
    check_shifts(Solver::Schur, 1000., &[87.], false);
}

#[test]
fn schur_depth_is_translation_invariant() {
    check_shifts(Solver::Depth, 1., SHIFTS, false);
}

#[test]
fn shifted_priors() {
    let ratio_error = |result: &BaResult| {
        let [a, b, c] = [2, 3, 4].map(|i| result.poses[i].camera_centre());
        ((b - a).length() / (c - a).length() - 0.5).abs()
    };
    for m in [0., 1000., 10000., 50000.] {
        let poses = solve(Solver::Priors, 1., m, false);
        let motion = solve(Solver::Motion, 1., m, false);
        assert!(ratio_error(&motion) < 1e-5, "motion ratio at {m} m");
        // At 50 km the rounded centres pull against constant velocity.
        if m == 50000. {
            assert!(ratio_error(&motion) < ratio_error(&poses));
        }
    }
}

#[test]
fn distant_landmark_does_not_displace_the_scene() {
    for solver in [Solver::PoseOnly, Solver::Schur] {
        check_shifts(solver, 1., &[50000.], true);
    }
}

fn distant_landmarks() -> impl Iterator<Item = Vec3F64> {
    (0..30).map(|k| {
        let k = f64::from(k);
        let z = 1000. + 300. * k;
        Vec3F64::new(0.3 * k.sin(), 0.2 * k.cos(), 1.) * z
    })
}

#[test]
fn near_points_keep_their_precision_next_to_far_ones() {
    let mut truth = landmarks(0.8, false);
    truth.truncate(12);
    let near = truth.len();
    truth.extend(distant_landmarks());
    for solver in [Solver::Joint, Solver::Schur] {
        let mut obs = measurements(solver, &truth, 1., false);
        // Refine the foreground against a fixed, distant map.
        for o in &mut obs {
            o.fixed_point = o.point_idx >= near;
        }
        let params = BaParams {
            max_iterations: 50,
            ..Default::default()
        };
        // In a partial calibration unregistered cameras can outnumber registered ones.
        for (metres, placeholders) in [(0., 0), (50_000., 0), (50_000., 6)] {
            let shift = Vec3F64::new(metres, -0.5 * metres, 0.25 * metres);
            let mut poses: Vec<_> = (0..5).map(|i| pose_at(i, 1., shift, i >= 2)).collect();
            poses.resize(5 + placeholders, Pose3d::IDENTITY);
            let mut points: Vec<_> = truth.iter().map(|&p| p + shift).collect();
            for p in &mut points[..near] {
                *p += Vec3F64::new(0.02, -0.01, 0.03);
            }
            let mut result = match solver {
                Solver::Joint => bundle_adjust(&poses, &points, &obs, &CAMERA, &params).unwrap(),
                _ => bundle_adjust_schur(&poses, &points, &obs, &CAMERA, &params).unwrap(),
            };
            let case = format!("{solver:?} mixed at {metres} m with {placeholders} placeholders");
            assert!(result.converged, "{case}: cost {}", result.final_cost);
            assert_eq!(result.poses.len(), poses.len());
            assert_eq!(result.points.len(), truth.len());
            for pose in result.poses.drain(5..) {
                assert_pose_bits(&pose, &Pose3d::IDENTITY);
            }
            check_geometry(&case, solver, 1., shift, 0., &truth, result);
        }
    }
}

#[test]
fn motion_prior_recovers_short_baseline_next_to_far_points() {
    let at = |z: f64| Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(0., 0., -z));
    let poses = [at(0.), at(0.06), at(0.274)];
    let mut points = vec![Vec3F64::new(0., 0., 2.), Vec3F64::new(0.5, -0.3, 3.)];
    points.extend(distant_landmarks());
    // The middle camera sees only one near point, on its optical axis. At
    // kilometre depths a subpixel bias favours the starting longitudinal position.
    let mut obs = Vec::new();
    for (i, pose) in poses.iter().enumerate() {
        for (j, p) in points.iter().enumerate() {
            if i == 1 && j == 1 {
                continue;
            }
            let pixel = CAMERA
                .project_to_pixel(&pose.transform_point(p), 0.)
                .unwrap();
            obs.push(BaObservation {
                pose_idx: i,
                point_idx: j,
                pixel: [pixel.x as f32, pixel.y as f32],
                fixed_pose: i != 1,
                fixed_point: true,
                ..Default::default()
            });
        }
    }
    let motion = [BaMotionPrior {
        i0: 0,
        i1: 1,
        i2: 2,
        alpha: 0.5,
        position_sigma: 0.002,
        orientation_sigma: 0.002,
    }];
    let error = |prior: Option<&[BaMotionPrior]>| {
        let result = bundle_adjust_schur_with_all_priors(
            &poses,
            &points,
            &obs,
            &CAMERA,
            &BaParams::default(),
            None,
            prior,
        )
        .unwrap();
        (result.poses[1].camera_centre() - at(0.137).camera_centre()).length()
    };
    let control = error(None);
    let recovered = error(Some(&motion));
    assert!(control > 0.05, "without motion prior: {control} m");
    assert!(recovered < 2e-5, "centre error {recovered} m");
}
