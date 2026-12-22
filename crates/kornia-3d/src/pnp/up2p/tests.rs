use super::*;
use kornia_algebra::QuatF32;
use rand::{rngs::StdRng, RngExt, SeedableRng};

const SCENES: usize = 1000;

/// fx = 800 px, fy = 760 px, principal point (640, 480).
fn k_default() -> Mat3AF32 {
    Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 760.0, 0.0, 640.0, 480.0, 1.0])
}

fn project(p: Vec3AF32) -> Vec2F32 {
    Vec2F32::new(800.0 * (p.x / p.z) + 640.0, 760.0 * (p.y / p.z) + 480.0)
}

fn random_direction(rng: &mut StdRng) -> Vec3AF32 {
    loop {
        let v = Vec3AF32::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        );
        if (0.1..1.0).contains(&v.length()) {
            return v / v.length();
        }
    }
}

struct Scene {
    r: Mat3AF32,
    t: Vec3AF32,
    world: [Vec3AF32; 2],
    image: [Vec2F32; 2],
    params: UP2PParams,
}

/// A random world → camera pose, a random vertical, and two points seen
/// anywhere in a 1280 × 960 image at depths 1–10. With `behind`, the second
/// point is mirrored through the camera centre: same pixel, negative depth.
fn random_scene(rng: &mut StdRng, behind: bool) -> Scene {
    let axis = random_direction(rng);
    let (s, c) = (0.5 * rng.random_range(0.0..std::f32::consts::TAU)).sin_cos();
    let r = Mat3AF32::from_quat(QuatF32::from_xyzw(axis.x * s, axis.y * s, axis.z * s, c));
    let t = random_direction(rng) * rng.random_range(0.0..2.0);
    let k_inv = k_default().inverse();
    let mut world = [Vec3AF32::ZERO; 2];
    let mut image = [Vec2F32::ZERO; 2];
    for (i, (w, uv)) in world.iter_mut().zip(&mut image).enumerate() {
        *uv = Vec2F32::new(rng.random_range(0.0..1280.0), rng.random_range(0.0..960.0));
        let depth: f32 = rng.random_range(1.0..10.0);
        let sign = if behind && i == 1 { -1.0 } else { 1.0 };
        *w = r.transpose() * (sign * depth * (k_inv * Vec3AF32::new(uv.x, uv.y, 1.0)) - t);
    }
    let gravity_world = random_direction(rng);
    let params = UP2PParams {
        gravity_world,
        gravity_camera: r * gravity_world,
    };
    Scene {
        r,
        t,
        world,
        image,
        params,
    }
}

fn largest_entry(m: Mat3AF32) -> f32 {
    m.to_cols_array().iter().fold(0.0, |a, v| a.max(v.abs()))
}

fn pose_distance(pose: &PnPResult, r: &Mat3AF32, t: &Vec3AF32) -> f32 {
    largest_entry(pose.rotation - *r).max((pose.translation - *t).length())
}

/// Smallest distance of a returned pose to `(r, t)`.
fn closest(poses: &[PnPResult], r: &Mat3AF32, t: &Vec3AF32) -> f32 {
    poses
        .iter()
        .map(|pose| pose_distance(pose, r, t))
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn recovers_the_true_pose_on_random_scenes() -> Result<(), PnPError> {
    let mut rng = StdRng::seed_from_u64(0);
    let mut two_pose_scenes = 0;
    for _ in 0..SCENES {
        let Scene {
            r,
            t,
            world,
            image,
            params,
        } = random_scene(&mut rng, false);
        let poses = solve_up2p_multi(&world, &image, &k_default(), &params)?;
        assert!(poses.len() <= MAX_UP2P_SOLUTIONS);
        two_pose_scenes += usize::from(poses.len() == MAX_UP2P_SOLUTIONS);
        for pose in &poses {
            let gram = pose.rotation.transpose() * pose.rotation;
            assert!(largest_entry(gram - Mat3AF32::IDENTITY) < 1e-5);
            let vertical = pose.rotation * params.gravity_world - params.gravity_camera;
            assert!(vertical.length() < 1e-5);
            assert_eq!(pose.rvec, SO3F32::from_matrix(&pose.rotation).log());
            for w in &world {
                assert!((pose.rotation * *w + pose.translation).z > 0.0);
            }
        }
        // f32 inputs: the worst of these scenes is off by 2.4e-4.
        let distance = closest(&poses, &r, &t);
        assert!(distance < 2e-3, "true pose missed by {distance}");
    }
    // Both roots of the quadratic were used.
    assert!(two_pose_scenes > 0);
    Ok(())
}

#[test]
fn never_places_a_point_behind_the_camera() -> Result<(), PnPError> {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..SCENES {
        let scene = random_scene(&mut rng, true);
        let poses = solve_up2p_multi(&scene.world, &scene.image, &k_default(), &scene.params)?;
        // The pose that generated the pixels has a negative depth.
        assert!(closest(&poses, &scene.r, &scene.t) > 1e-2);
        for (pose, w) in poses.iter().flat_map(|p| scene.world.map(|w| (p, w))) {
            assert!((pose.rotation * w + pose.translation).z > 0.0);
        }
    }
    Ok(())
}

/// Poses computed in `f64` by an independent implementation of the solver
/// (rows of `R`, then `t`), without those that put a point behind the camera.
#[test]
fn matches_reference_poses() -> Result<(), PnPError> {
    type Reference = (
        [[f32; 3]; 2],
        [[f32; 2]; 2],
        [[f32; 3]; 2],
        &'static [[f32; 12]],
    );
    let cases: [Reference; 3] = [
        (
            [[2.281, -6.916, -3.955], [0.609, -2.018, -0.424]],
            [[454.05, 620.04], [386.79, 725.49]],
            [[0.6988, 0.6279, -0.3426], [0.029, -0.9989, 0.0349]],
            &[[
                0.5637927, -0.1368522, 0.8144994, -0.6661081, -0.6583938, 0.3504536, 0.488301,
                -0.7401278, -0.462356, -0.8344617, -0.2025871, -0.2167874,
            ]],
        ),
        (
            [[-3.549, -1.858, -2.384], [-5.974, 0.468, -6.548]],
            [[763.11, 708.07], [448.72, 527.85]],
            [[0.5104, -0.1905, 0.8386], [0.3307, 0.1883, -0.9248]],
            &[
                [
                    0.0381709, -0.988464, 0.1465668, -0.7264373, 0.0732679, 0.6833159, -0.6861718,
                    -0.1325543, -0.7152605, -0.5819158, 0.6881337, 0.6154501,
                ],
                [
                    -0.5467565, 0.2771784, 0.7900819, 0.5437399, 0.835109, 0.0833067, -0.6367137,
                    0.4751475, -0.6073142, 0.4899189, 3.74199, -2.618035,
                ],
            ],
        ),
        (
            [[-1.566, -1.133, -3.784], [-3.754, -6.494, -8.657]],
            [[302.28, 779.35], [130.6, 660.03]],
            [[-0.4324, -0.6818, 0.59], [-0.4401, -0.8958, 0.0617]],
            &[
                [
                    0.8488568, -0.2805626, -0.4480254, 0.1014013, 0.9182146, -0.3828834, 0.5188062,
                    0.2795829, 0.8078821, -5.31443, 4.07076, 15.155176,
                ],
                [
                    -0.3461016, 0.9347289, 0.0805946, 0.6032509, 0.2875086, -0.7439269, -0.7185416,
                    -0.2088556, -0.6633832, -0.8974953, 0.0597925, 0.2011275,
                ],
            ],
        ),
    ];
    for (world, image, [gravity_world, gravity_camera], expected) in cases {
        let params = UP2PParams {
            gravity_world: Vec3AF32::from_array(gravity_world),
            gravity_camera: Vec3AF32::from_array(gravity_camera),
        };
        let poses = solve_up2p_multi(
            &world.map(Vec3AF32::from_array),
            &image.map(Vec2F32::from_array),
            &k_default(),
            &params,
        )?;
        assert_eq!(poses.len(), expected.len());
        for e in expected {
            let r =
                Mat3AF32::from_cols_array(&[e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8]])
                    .transpose();
            let t = Vec3AF32::new(e[9], e[10], e[11]);
            let distance = closest(&poses, &r, &t);
            assert!(distance < 5e-5, "reference pose missed by {distance}");
        }
    }
    Ok(())
}

/// The tangent of the half angle, a common yaw parameter, is infinite here.
#[test]
fn recovers_a_half_turn_about_the_vertical() -> Result<(), PnPError> {
    let r = Mat3AF32::from_cols_array(&[-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0]);
    let t = Vec3AF32::new(0.25, -0.5, 4.0);
    let world = [
        Vec3AF32::new(0.5, 0.25, 1.0),
        Vec3AF32::new(-1.0, 1.0, -1.0),
    ];
    let image = world.map(|w| project(r * w + t));
    let down = Vec3AF32::new(0.0, 1.0, 0.0);
    let params = UP2PParams {
        gravity_world: down,
        gravity_camera: down,
    };
    let poses = solve_up2p_multi(&world, &image, &k_default(), &params)?;
    assert!(closest(&poses, &r, &t) < 1e-5);
    Ok(())
}

#[test]
fn only_the_direction_of_the_vertical_matters() -> Result<(), PnPError> {
    let mut rng = StdRng::seed_from_u64(2);
    let scene = random_scene(&mut rng, false);
    let unit = solve_up2p_multi(&scene.world, &scene.image, &k_default(), &scene.params)?;
    assert!(!unit.is_empty());
    for (world_scale, camera_scale) in [(1.0, 9.81), (-1.0, -9.81)] {
        let params = UP2PParams {
            gravity_world: scene.params.gravity_world * world_scale,
            gravity_camera: scene.params.gravity_camera * camera_scale,
        };
        let poses = solve_up2p_multi(&scene.world, &scene.image, &k_default(), &params)?;
        assert_eq!(poses.len(), unit.len());
        for pose in &unit {
            assert!(closest(&poses, &pose.rotation, &pose.translation) < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn degenerate_inputs_give_an_error_or_no_pose() -> Result<(), PnPError> {
    let k = k_default();
    let down = Vec3AF32::new(0.0, 1.0, 0.0);
    let params = UP2PParams {
        gravity_world: down,
        gravity_camera: down,
    };
    let image = [Vec2F32::new(600.0, 400.0), Vec2F32::new(700.0, 550.0)];
    let world = [Vec3AF32::new(0.0, 0.0, 4.0), Vec3AF32::new(1.0, 0.5, 5.0)];
    let above = [world[0], world[0] + 2.0 * down];
    let coincident = [world[0]; 2];
    let non_finite = [world[0], Vec3AF32::new(f32::NAN, 0.0, 1.0)];
    // sin² of the angle to the vertical: 2.5e-13, below the limit of 1e-12.
    let nearly_above = [world[0], world[0] + Vec3AF32::new(5e-7, 1.0, 0.0)];
    for points in [above, nearly_above, coincident, non_finite] {
        assert!(matches!(
            solve_up2p_multi(&points, &image, &k, &params),
            Err(PnPError::InvalidInput(_))
        ));
    }
    // 4e-12, above the limit.
    let off_vertical = [world[0], world[0] + Vec3AF32::new(2e-6, 1.0, 0.0)];
    assert!(solve_up2p_multi(&off_vertical, &image, &k, &params).is_ok());
    let non_finite = [image[0], Vec2F32::new(f32::NAN, 0.0)];
    assert!(matches!(
        solve_up2p_multi(&world, &non_finite, &k, &params),
        Err(PnPError::InvalidInput(_))
    ));
    for (fx, fy) in [(0.0, 760.0), (800.0, 0.0), (f32::NAN, 760.0)] {
        let k = Mat3AF32::from_cols_array(&[fx, 0.0, 0.0, 0.0, fy, 0.0, 640.0, 480.0, 1.0]);
        assert!(matches!(
            solve_up2p_multi(&world, &image, &k, &params),
            Err(PnPError::InvalidInput(_))
        ));
    }
    for bad in [Vec3AF32::ZERO, Vec3AF32::new(0.0, f32::INFINITY, 0.0)] {
        for params in [
            UP2PParams {
                gravity_world: bad,
                ..params
            },
            UP2PParams {
                gravity_camera: bad,
                ..params
            },
        ] {
            assert!(matches!(
                solve_up2p_multi(&world, &image, &k, &params),
                Err(PnPError::InvalidInput(_))
            ));
        }
    }
    assert!(matches!(
        solve_up2p_multi(&world, &image[..1], &k, &params),
        Err(PnPError::MismatchedArrayLengths { .. })
    ));
    assert!(matches!(
        solve_up2p_multi(&world[..1], &image[..1], &k, &params),
        Err(PnPError::InsufficientCorrespondences {
            required: 2,
            actual: 1
        })
    ));
    // Equal rays, then two rays at the camera's height (v = cy).
    let level = [Vec2F32::new(600.0, 480.0), Vec2F32::new(700.0, 480.0)];
    for pixels in [[image[0]; 2], level] {
        assert!(solve_up2p_multi(&world, &pixels, &k, &params)?.is_empty());
    }
    Ok(())
}

/// Two points at the camera's height fit a whole range of yaws, and with a
/// tilted camera rounding makes the two rays not exactly horizontal. Rays
/// 1e-2 rad off that plane fix the pose again.
#[test]
fn only_horizontal_rays_give_no_pose_with_a_tilted_camera() -> Result<(), PnPError> {
    let mut rng = StdRng::seed_from_u64(3);
    let mut scenes = 0;
    while scenes < SCENES {
        let Scene { r, t, params, .. } = random_scene(&mut rng, false);
        let up = params.gravity_camera;
        let level = [(); 2].map(|()| up.cross(random_direction(&mut rng)).normalize());
        if level.iter().any(|ray| ray.z < 0.2) {
            continue;
        }
        // Points equally far away would make the two roots coincide.
        let near = rng.random_range(2.0f32..4.0);
        let far = rng.random_range(6.0f32..10.0);
        let solve = |lift: f32| {
            let camera = [(level[0] + up * lift) * near, (level[1] - up * lift) * far];
            let world = camera.map(|p| r.transpose() * (p - t));
            solve_up2p_multi(&world, &camera.map(project), &k_default(), &params)
        };
        assert!(solve(0.0)?.is_empty());
        let distance = closest(&solve(1e-2)?, &r, &t);
        // The worst of these scenes is off by 4.9e-4.
        assert!(distance < 5e-3, "true pose missed by {distance}");
        scenes += 1;
    }
    Ok(())
}

/// A quarter of a half turn takes a point at (2.7e38, 0, 2.7e38) out of `f32`.
#[test]
fn a_translation_that_overflows_f32_is_dropped() -> Result<(), PnPError> {
    let c = std::f32::consts::FRAC_1_SQRT_2;
    let r = Mat3AF32::from_cols_array(&[c, 0.0, -c, 0.0, 1.0, 0.0, c, 0.0, c]);
    let camera = [
        Vec3AF32::new(-1e37, 2e36, 5e37),
        Vec3AF32::new(1e37, -3e36, 6e37),
    ];
    let far = Vec3AF32::new(2.7e38, 0.0, 2.7e38);
    let down = Vec3AF32::new(0.0, 1.0, 0.0);
    let params = UP2PParams {
        gravity_world: down,
        gravity_camera: down,
    };
    let solve = |offset: Vec3AF32| {
        let world = camera.map(|p| r.transpose() * p + offset);
        solve_up2p_multi(&world, &camera.map(project), &k_default(), &params)
    };
    let near = solve(Vec3AF32::ZERO)?;
    let kept = solve(far)?;
    assert!(kept.len() < near.len());
    assert!(kept.iter().all(|pose| vec3_is_finite(pose.translation)));
    Ok(())
}
