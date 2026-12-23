//! EPnP on flat and nearly flat targets, direct and in RANSAC.

use super::epnp::is_flat;
use super::{
    solve_pnp, solve_pnp_ransac, EPnPParams, LMRefineParams, PnPError, PnPMethod, PnPRansacError,
    PnPResult, RansacParams,
};
use crate::ransac::test_rng::XorShift;
use kornia_algebra::{Mat3AF32, Mat3F64, Vec2F32, Vec3AF32, Vec3F64, SO3F64};
use kornia_imgproc::calibration::{
    distortion::{distort_point_polynomial, PolynomialDistortion},
    CameraIntrinsic,
};
use rand::RngExt;
use std::f64::consts::TAU;

const CAMERA: CameraIntrinsic = CameraIntrinsic {
    fx: 800.0,
    fy: 780.0,
    cx: 640.0,
    cy: 480.0,
};
const VIEWS: u64 = 40;

fn k() -> Mat3AF32 {
    Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0])
}

fn epnp_lm() -> PnPMethod {
    PnPMethod::EPnP(EPnPParams {
        refine_lm: Some(LMRefineParams::default()),
        ..Default::default()
    })
}

/// A 9x6 board with 0.25 m squares.
fn board() -> Vec<Vec3F64> {
    (0..54)
        .map(|i| Vec3F64::new(f64::from(i % 9) * 0.25, f64::from(i / 9) * 0.25, 0.0))
        .collect()
}

/// The corners of a 2 m tag.
fn tag() -> Vec<Vec3F64> {
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, y)| Vec3F64::new(x, y, 0.0))
        .to_vec()
}

fn rotation(axis: Vec3F64, angle: f64) -> Mat3F64 {
    SO3F64::exp(axis.normalize() * angle).matrix()
}

fn gaussian(rng: &mut XorShift) -> f64 {
    (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt() * (TAU * rng.random::<f64>()).cos()
}

struct View {
    world: Vec<Vec3AF32>,
    image: Vec<Vec2F32>,
    rotation: Mat3F64,
}

impl View {
    /// See `points` from 6 m, tilted by 15° to 60°. With `turn` they also lie on a tilted plane of
    /// the world, where `f32` rounding gives them some thickness.
    fn new(points: &[Vec3F64], turn: bool, noise_px: f64, rng: &mut XorShift) -> Self {
        let direction = TAU * rng.random::<f64>();
        let tilt = rng.random_range(15f64..60.0).to_radians();
        let camera = rotation(Vec3F64::new(direction.cos(), direction.sin(), 0.0), tilt)
            * rotation(Vec3F64::new(0.0, 0.0, 1.0), TAU * rng.random::<f64>());
        let turn = if turn {
            rng.random_range(0.5..2.5)
        } else {
            0.0
        };
        let world = rotation(Vec3F64::new(1.0, -0.7, 0.4), turn);
        let image = points.iter().map(|&p| {
            let q = camera * p + Vec3F64::new(0.2, -0.1, 6.0);
            Vec2F32::new(
                (CAMERA.fx * q.x / q.z + CAMERA.cx + noise_px * gaussian(rng)) as f32,
                (CAMERA.fy * q.y / q.z + CAMERA.cy + noise_px * gaussian(rng)) as f32,
            )
        });
        Self {
            image: image.collect(),
            world: points.iter().map(|&p| (world * p).as_vec3af32()).collect(),
            rotation: camera * world.transpose(),
        }
    }

    fn error_deg(&self, pose: &PnPResult) -> f64 {
        let error = Mat3F64::from(pose.rotation) * self.rotation.transpose();
        SO3F64::from_matrix(&error).log().length().to_degrees()
    }
}

/// Largest rotation error in degrees of `solve_pnp` over random views.
fn worst_error(
    points: &[Vec3F64],
    turn: bool,
    noise_px: f64,
    method: &PnPMethod,
) -> Result<f64, PnPError> {
    let mut worst = 0.0f64;
    for seed in 1..=VIEWS {
        let view = View::new(points, turn, noise_px, &mut XorShift(seed));
        let pose = solve_pnp(&view.world, &view.image, &k(), None, method.clone())?;
        let error = view.error_deg(&pose);
        // `max` ignores NaN.
        assert!(error.is_finite(), "seed {seed}: {error}° off");
        worst = worst.max(error);
    }
    Ok(worst)
}

#[test]
fn a_flat_board_gives_the_right_pose() -> Result<(), PnPError> {
    for method in [PnPMethod::EPnPDefault, epnp_lm()] {
        for (turn, noise_px, limit) in [(false, 0.0, 0.01), (true, 0.0, 0.01), (true, 0.3, 1.0)] {
            let worst = worst_error(&board(), turn, noise_px, &method)?;
            assert!(worst < limit, "{turn}, {noise_px} px: {worst}° off");
        }
    }
    Ok(())
}

#[test]
fn the_four_corners_of_a_tag_give_the_right_pose() -> Result<(), PnPError> {
    for method in [PnPMethod::EPnPDefault, epnp_lm()] {
        for (turn, noise_px, limit) in [(false, 0.0, 0.01), (true, 0.0, 0.01), (true, 0.3, 2.0)] {
            let worst = worst_error(&tag(), turn, noise_px, &method)?;
            assert!(worst < limit, "{turn}, {noise_px} px: {worst}° off");
        }
    }
    Ok(())
}

/// Four points 0.1 mm off a 2 m square: `f32` resolves the thickness, but not well enough to fix a
/// fourth control point.
#[test]
fn nearly_flat_points_on_a_tilted_plane_give_the_right_pose() -> Result<(), PnPError> {
    let mut points = tag();
    for (p, z) in points.iter_mut().zip([1e-4, -1e-4, 0.5e-4, -0.2e-4]) {
        p.z = z;
    }
    let worst = worst_error(&points, true, 0.0, &PnPMethod::EPnPDefault)?;
    assert!(worst < 0.05, "{worst}° off");
    Ok(())
}

/// The two short sides of a long target barely show its plane in `f32`.
#[test]
fn long_targets_on_a_tilted_plane_give_the_right_pose() -> Result<(), PnPError> {
    for aspect in [10.0, 50.0, 100.0] {
        for mut points in [tag(), board()] {
            for p in &mut points {
                p.y /= aspect;
            }
            let worst = worst_error(&points, true, 0.0, &PnPMethod::EPnPDefault)?;
            assert!(
                worst < 0.2,
                "{aspect}:1, {} points: {worst}° off",
                points.len()
            );
        }
    }
    Ok(())
}

/// 1 km from the origin `f32` moves the points of a 10 cm target by up to 0.03 mm.
#[test]
fn a_small_target_far_from_the_origin_gives_the_right_pose() -> Result<(), PnPError> {
    let offset = Vec3AF32::new(1000.0, -600.0, 300.0);
    for points in [tag(), board()] {
        for seed in 1..=VIEWS {
            let view = View::new(&points, true, 0.0, &mut XorShift(seed));
            // Shrinking the scene leaves the image as it is.
            let world: Vec<_> = view.world.iter().map(|&p| p * 0.05 + offset).collect();
            let pose = solve_pnp(&world, &view.image, &k(), None, PnPMethod::EPnPDefault)?;
            let error = view.error_deg(&pose);
            assert!(
                error < 1.0,
                "{} points, seed {seed}: {error}° off",
                points.len()
            );
        }
    }
    Ok(())
}

/// The corners of a unit cube. The first four are not flat.
fn cube() -> Vec<Vec3F64> {
    [0, 1, 2, 4, 3, 5, 6, 7]
        .map(|i| Vec3F64::new(f64::from(i & 1), f64::from(i >> 1 & 1), f64::from(i >> 2)))
        .to_vec()
}

#[test]
fn values_that_are_not_finite_are_an_error() {
    for points in [cube()[..4].to_vec(), cube(), board()] {
        let good = View::new(&points, true, 0.0, &mut XorShift(1));
        let solve = |world: &[Vec3AF32], image: &[Vec2F32], skew: f32| {
            let k =
                Mat3AF32::from_cols_array(&[800.0, 0.0, 0.0, skew, 780.0, 0.0, 640.0, 480.0, 1.0]);
            solve_pnp(world, image, &k, None, PnPMethod::EPnPDefault)
        };
        for bad in [f32::NAN, f32::INFINITY] {
            let (mut world, mut image) = (good.world.clone(), good.image.clone());
            world[1].x = bad;
            image[2].y = bad;
            for result in [
                solve(&world, &good.image, 0.0),
                solve(&good.world, &image, 0.0),
                solve(&good.world, &good.image, bad),
            ] {
                assert!(matches!(result, Err(PnPError::InvalidInput(_))), "{bad}");
            }
        }
    }
}

#[test]
fn values_too_large_for_f32_are_an_error() {
    let view = View::new(&cube(), true, 0.0, &mut XorShift(1));
    for n in [4, 8] {
        for (world, image, fx) in [
            (1e15, 1.0, 800.0),
            (1e25, 1.0, 800.0),
            (1.0, 1e20, 800.0),
            (1.0, 1.0, 3e38),
        ] {
            let points: Vec<_> = view.world[..n].iter().map(|&p| p * world).collect();
            let pixels: Vec<_> = view.image[..n].iter().map(|&p| p * image).collect();
            let k = Mat3AF32::from_cols_array(&[fx, 0.0, 0.0, 0.0, 780.0, 0.0, 640.0, 480.0, 1.0]);
            let result = solve_pnp(&points, &pixels, &k, None, PnPMethod::EPnPDefault);
            assert!(
                matches!(result, Err(PnPError::InvalidInput(_))),
                "{n} points, world x {world}, pixels x {image}, fx {fx}"
            );
        }
    }
}

#[test]
fn a_flat_board_behind_a_distorting_lens_gives_the_right_pose() -> Result<(), PnPError> {
    let lens = PolynomialDistortion {
        k1: -0.2,
        k2: 0.05,
        p1: 1e-3,
        p2: -5e-4,
        ..Default::default()
    };
    let mut view = View::new(&board(), false, 0.0, &mut XorShift(1));
    for p in &mut view.image {
        let (u, v) = distort_point_polynomial(p.x.into(), p.y.into(), &CAMERA, &lens);
        *p = Vec2F32::new(u as f32, v as f32);
    }
    let method = PnPMethod::EPnPDefault;
    let pose = solve_pnp(&view.world, &view.image, &k(), Some(&lens), method)?;
    let error = view.error_deg(&pose);
    assert!(error < 0.1, "{error}° off");
    Ok(())
}

#[test]
fn points_on_a_line_are_an_error() {
    let line: Vec<_> = (0..6)
        .map(|i| Vec3F64::new(f64::from(i), 0.0, 0.0))
        .collect();
    let view = View::new(&line, false, 0.0, &mut XorShift(1));
    let result = solve_pnp(&view.world, &view.image, &k(), None, PnPMethod::EPnPDefault);
    assert!(matches!(result, Err(PnPError::InvalidInput(_))));
}

#[test]
fn ransac_solves_a_tag_and_a_board_with_outliers() -> Result<(), PnPRansacError> {
    for (points, outliers, limit) in [(tag(), 0, 2.0), (board(), 0, 1.0), (board(), 27, 1.5)] {
        for seed in 1..=VIEWS {
            let mut rng = XorShift(seed);
            let mut view = View::new(&points, seed % 2 == 0, 0.3, &mut rng);
            for p in &mut view.image[..outliers] {
                *p = Vec2F32::new(rng.random_range(0.0..1280.0), rng.random_range(0.0..960.0));
            }
            let (method, params) = (PnPMethod::EPnPDefault, RansacParams::default());
            let result = solve_pnp_ransac(&view.world, &view.image, &k(), None, method, &params)?;
            let error = view.error_deg(&result.pose);
            assert!(
                error < limit && result.inliers.len() >= points.len() - outliers,
                "{} points, {outliers} outliers, seed {seed}: {error}° off",
                points.len()
            );
        }
    }
    Ok(())
}

/// With four usable matches RANSAC has one sample to try, so noise must not make it skip that one.
#[test]
fn ransac_solves_a_noisy_tag_from_its_four_corners() -> Result<(), PnPRansacError> {
    // Close up, the noise can put every P3P pose of three corners far off the fourth.
    let points: Vec<_> = tag().iter().map(|&p| p * 1.8).collect();
    for seed in 1..=200 {
        let mut view = View::new(&points, true, 1.0, &mut XorShift(seed));
        if seed % 2 == 0 {
            view.world.push(Vec3AF32::ZERO);
            view.image.push(Vec2F32::new(f32::NAN, 0.0));
        }
        let (method, params) = (PnPMethod::EPnPDefault, RansacParams::default());
        let result = solve_pnp_ransac(&view.world, &view.image, &k(), None, method, &params);
        assert_eq!(result?.inliers, [0, 1, 2, 3], "seed {seed}");
    }
    Ok(())
}

/// The limit is 0.3 % of the largest standard deviation: 1.9 mm for the board.
#[test]
fn only_points_thinner_than_the_limit_are_flat() {
    let rough = |z: f64| -> Vec<_> {
        (0u8..)
            .zip(board())
            .map(|(i, p)| p + Vec3F64::new(0.0, 0.0, if i % 2 == 0 { z } else { -z }))
            .collect()
    };
    // Rounding in the `f32` covariance grows with the number of points.
    let dense = (0..5000)
        .map(|i| Vec3F64::new(f64::from(i % 71) * 0.03, f64::from(i / 71) * 0.03, 0.0))
        .collect();
    for (points, expected) in [
        (board(), true),
        (tag(), true),
        (dense, true),
        (rough(1.7e-3), true),
        (rough(2.2e-3), false),
    ] {
        for seed in 1..=VIEWS {
            for offset in [0.0, 20.0, 1000.0] {
                let offset = Vec3AF32::new(offset, -offset, 0.5 * offset);
                let view = View::new(&points, true, 0.0, &mut XorShift(seed));
                let world: Vec<_> = view.world.iter().map(|&p| p + offset).collect();
                assert_eq!(is_flat(&world), expected);
            }
        }
    }
}

#[test]
fn a_wrong_number_of_points_is_not_called_a_minimum() {
    let view = View::new(&tag(), false, 0.0, &mut XorShift(1));
    let result = solve_pnp(&view.world, &view.image, &k(), None, PnPMethod::P3P);
    assert!(result.is_err_and(|e| !e.to_string().contains("at least")));
}
