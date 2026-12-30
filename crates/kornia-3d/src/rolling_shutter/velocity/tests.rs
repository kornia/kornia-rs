use super::*;

const T: f64 = 2.0;
const NOISE: f64 = 0.5 / 800.0;

// A camera with nonzero world pose. Pick a bearing and a depth at each row,
// then move the centre by v dt in the reference camera frame to get the map.
fn scene(v: Vec3F64, flat: bool) -> (Vec<Vec3AF32>, Vec<Vec2F32>, Vec<f64>, SE3F64) {
    let pose = SE3F64::new(
        SO3F64::exp(Vec3F64::new(0.2, -0.3, 0.4)),
        Vec3F64::new(0.3, -0.6, 1.1),
    );
    let (mut world, mut image, mut times) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..60 {
        let x = f64::from((i * 23) % 61 - 30) / 40.0;
        let y = f64::from(i - 30) / 50.0;
        let dt = y * 0.025;
        let z = if flat {
            3.0
        } else {
            1.5 + f64::from((i * 7) % 13) / 2.0
        };
        let ray = Vec3F64::new(x, y, 1.0);
        world.push((pose.inverse() * (ray * z + v * dt)).as_vec3af32());
        image.push(Vec2F32::new(x as f32, y as f32));
        times.push(T + dt);
    }
    (world, image, times, pose)
}

fn fit(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    times: &[f64],
    pose: SE3F64,
) -> Result<PoseVelocity, PnPError> {
    let r = SO3F64::exp(Vec3F64::new(0.002, 0.003, -0.001)) * pose.r;
    let t = pose.t + Vec3F64::new(0.01, -0.01, 0.005);
    refine_pose_velocity(
        world,
        image,
        times,
        T,
        &r.matrix().as_mat3af32(),
        &t.as_vec3af32(),
        NOISE,
    )
}

#[test]
fn moving_camera_with_outliers() -> Result<(), PnPError> {
    let v = Vec3F64::new(0.8, -0.5, 0.3);
    let (world, mut image, times, truth) = scene(v, false);
    for p in image.iter_mut().step_by(10) {
        *p = Vec2F32::new(-0.9, 0.8);
    }
    let result = fit(&world, &image, &times, truth)?;
    let pose = result.pose_at(T, |_| SO3F64::IDENTITY);
    assert!((pose.r * truth.r).angle() < 5e-4, "{pose:?}");
    assert!((pose.t - truth.inverse().t).length() < 1e-3, "{pose:?}");
    assert!((result.velocity - v).length() < 0.04, "{result:?}");
    assert_eq!(result.t_ref, T);
    Ok(())
}

#[test]
fn unobservable_velocity_stays_zero() -> Result<(), PnPError> {
    let (world, image, _, truth) = scene(Vec3F64::ZERO, false);
    let result = fit(&world, &image, &vec![T; world.len()], truth)?;
    assert_eq!(result.velocity, Vec3F64::ZERO);
    let pose = result.pose_at(T, |_| SO3F64::IDENTITY);
    assert!((pose.r * truth.r).angle() < 1e-6);
    assert!((pose.t - truth.inverse().t).length() < 1e-5);
    Ok(())
}

#[test]
fn rounded_pose_must_keep_visible_support() -> Result<(), PnPError> {
    // A plane at depth 0.25 faces a camera that moves along its axis. The camera sees four
    // points at T + DT and two of them again at T - DT.
    const DT: f64 = 1.0 / 64.0;
    let seen = [
        (1.0, 0.0, DT),
        (-1.0, 0.0, DT),
        (0.0, 1.0, DT),
        (0.0, -1.0, DT),
        (1.0, 0.0, -DT),
        (-1.0, 0.0, -DT),
    ];
    let run = |z: f32, speed: f64| {
        let image = seen.map(|(x, y, dt)| {
            let scale = (1.0 / 16.0 / (0.25 - speed * dt)) as f32;
            Vec2F32::new(scale * x, scale * y)
        });
        refine_pose_velocity(
            &seen.map(|(x, y, _)| Vec3AF32::new(x / 16.0, y / 16.0, z)),
            &image,
            &seen.map(|(_, _, dt)| T + dt),
            T,
            &Mat3AF32::IDENTITY,
            &Vec3AF32::new(0.0, 0.0, 1.0 - z),
            1.0 / 64.0,
        )
    };
    // The far map differs only in its origin. There f32 steps by 1, so the returned
    // translation puts the plane at depth 0. The points seen at T + DT are then behind the
    // moving camera, but the two seen at T - DT are still in front.
    for (speed, usable) in [(0.0, 0), (9.6, 2)] {
        let near = run(0.0, speed)?;
        assert!((near.pose.translation.z - 0.25).abs() < 0.01, "{near:?}");
        assert!((near.velocity.z - speed).abs() < 0.5, "{near:?}");
        let far = run(-16_777_215.0, speed);
        assert!(
            matches!(
                far,
                Err(PnPError::InsufficientCorrespondences { actual, .. }) if actual == usable
            ),
            "speed {speed}: {far:?}"
        );
    }
    Ok(())
}

#[test]
fn little_depth_variation_weakens_forward_velocity() -> Result<(), PnPError> {
    // With a single depth, a change of pitch and centre explains almost all
    // the image motion. Keep the same bearings, times and speed in both scenes.
    let estimate = |flat| {
        let (world, image, times, pose) = scene(Vec3F64::new(0.0, 0.0, 1.0), flat);
        fit(&world, &image, &times, pose)
    };
    let deep = estimate(false)?;
    let flat = estimate(true)?;
    assert!((deep.velocity.z - 1.0).abs() < 0.02, "{deep:?}");
    assert!(flat.velocity.length() < 0.01, "{flat:?}");
    Ok(())
}

#[test]
fn duplicating_matches_does_not_dilute_the_prior() -> Result<(), PnPError> {
    let v = Vec3F64::new(0.7, -0.4, 0.6);
    let (world, image, times, pose) = scene(v, false);
    let once = fit(&world, &image, &times, pose)?;
    let many = fit(&world.repeat(8), &image.repeat(8), &times.repeat(8), pose)?;
    // Independent least-squares fit of the 60 two-component errors with squared norms
    // log1p(||e||² / NOISE²), plus 60 ||0.04 * 0.015 * v / (depth * NOISE)||².
    let reference = Vec3F64::new(0.6977476, -0.39856818, 0.59519072);
    assert!((once.velocity - reference).length() < 1e-4, "{once:?}");
    assert!((many.velocity - once.velocity).length() < 1e-5);
    Ok(())
}

#[test]
fn pose_at_composes_the_turn_in_the_reference_frame() {
    use std::f64::consts::FRAC_PI_2;
    let x = Vec3F64::new(1.0, 0.0, 0.0);
    let y = Vec3F64::new(0.0, 1.0, 0.0);
    let z = Vec3F64::new(0.0, 0.0, 1.0);
    // World to camera is a quarter turn around z. The centre (1, 2, 3)
    // moves along camera x, i.e. world -y, as the camera pitches about x.
    let fit = PoseVelocity {
        pose: PnPResult {
            rotation: Mat3F64::from_cols(y, -x, z).as_mat3af32(),
            translation: Vec3AF32::new(2.0, -1.0, -3.0),
            rvec: (z * FRAC_PI_2).as_vec3af32(),
            reproj_rmse: None,
            num_iterations: None,
            converged: None,
        },
        t_ref: T,
        velocity: x * 2.0,
    };
    let gyro = |t: f64| SO3F64::exp(y * 0.7) * SO3F64::exp(x * (2.0 * FRAC_PI_2 * (t - T)));
    let pose = fit.pose_at(T + 0.5, gyro);
    assert!((pose.t - Vec3F64::new(1.0, 1.0, 3.0)).length() < 1e-12);
    assert!((pose.r * y - z).length() < 1e-12);
    assert!((pose.r * z + x).length() < 1e-12);
}

#[test]
fn normal_equations_follow_the_robust_cost() {
    let problem = Problem {
        matches: std::iter::once_with(|| Match {
            world: Vec3F64::new(0.3, -0.8, 2.5),
            image: [0.18, -0.25],
            tau: -0.7,
        }),
        weight: 35.0,
        still: 4.0,
    };
    let state = (
        SE3F64::new(
            SO3F64::exp(Vec3F64::new(-0.16, 0.1, 0.2)),
            Vec3F64::new(0.1, -0.2, 0.3),
        ),
        Vec3F64::new(0.02, 0.03, -0.01),
    );
    let (_, gradient) = problem.normal_equations(&state);
    for i in 0..9 {
        let cost = |h: f64| {
            let mut delta = [[0.0; 3]; 3];
            delta[i / 3][i % 3] = h;
            let [dt, dr, dv] = delta.map(Vec3F64::from_array);
            problem.cost(&(SE3F64::lplus(dt, dr, &state.0), state.1 + dv))
        };
        let numeric = (cost(1e-6) - cost(-1e-6)) / 2e-6;
        assert!((gradient[i] - numeric).abs() < 1e-7, "column {i}");
    }
}

#[test]
fn rejects_bad_inputs_and_skips_unusable_matches() -> Result<(), PnPError> {
    let (mut world, mut image, mut times, pose) = scene(Vec3F64::ZERO, false);
    let run = |x: &[Vec3AF32], y: &[Vec2F32], ts: &[f64], t, sigma| {
        refine_pose_velocity(x, y, ts, t, &Mat3AF32::IDENTITY, &Vec3AF32::ZERO, sigma)
    };
    for (y, ts) in [(&image[1..], &times[..]), (&image[..], &times[1..])] {
        assert!(matches!(
            run(&world, y, ts, T, NOISE),
            Err(PnPError::MismatchedArrayLengths { .. })
        ));
    }
    for (t, sigma) in [(T, 0.0), (T, -1.0), (T, f64::NAN), (f64::INFINITY, NOISE)] {
        assert!(matches!(
            run(&world, &image, &times, t, sigma),
            Err(PnPError::InvalidInput(_))
        ));
    }
    times[0] = f64::NAN;
    image[1].x = f32::INFINITY;
    world[2] = Vec3AF32::new(0.0, 0.0, -10.0);
    world[3].z = f32::NAN;
    let filtered = fit(&world, &image, &times, pose)?;
    let clean = fit(&world[4..], &image[4..], &times[4..], pose)?;
    assert_eq!(filtered.velocity, clean.velocity);
    assert!(matches!(
        fit(&world[..6], &image[..6], &times[..6], pose),
        Err(PnPError::InsufficientCorrespondences { actual: 2, .. })
    ));
    // The wrong match is in front of the camera, but much too close.
    let mut points = [Vec3AF32::new(0.0, 0.0, 3.0); 3];
    points[0] = Vec3AF32::new(1e-5, 0.0, 1e-3);
    assert!(matches!(
        run(&points, &[Vec2F32::ZERO; 3], &[T; 3], T, NOISE),
        Err(PnPError::InsufficientCorrespondences { actual: 2, .. })
    ));
    Ok(())
}
