//! `refine_pose_lm` against reference derivatives and on noisy scenes.

use super::refine::{refine_pose_lm, LMRefineParams, ReprojectionFactor};
use super::PnPError;
use crate::ransac::test_rng::XorShift;
use kornia_algebra::optim::Factor;
use kornia_algebra::{
    Mat3AF32, QuatF32, QuatF64, Vec2F32, Vec3AF32, Vec3F64, SE3F32, SE3F64, SO3F32,
};
use kornia_imgproc::calibration::{
    distortion::{distort_point_polynomial, PolynomialDistortion},
    CameraIntrinsic,
};
use rand::RngExt;

fn camera(fx: f32, fy: f32) -> Mat3AF32 {
    Mat3AF32::from_cols(
        Vec3AF32::new(fx, 0.0, 0.0),
        Vec3AF32::new(0.0, fy, 0.0),
        Vec3AF32::new(320.0, 240.0, 1.0),
    )
}

/// Residual and Jacobian against an independent `f64` projection and its central differences, with
/// and without distortion, down to a point 1 mm from the camera. The residual tolerance is below
/// the rounding of an `f32` pixel coordinate (3e-5 px at 500 px).
#[test]
fn the_reprojection_factor_matches_an_f64_reference() {
    let k = camera(800.0, 700.0);
    let intrinsic = CameraIntrinsic {
        fx: 800.0,
        fy: 700.0,
        cx: 320.0,
        cy: 240.0,
    };
    let lens = PolynomialDistortion {
        k1: -0.2,
        k2: 0.05,
        k3: 0.02,
        k4: 0.03,
        k5: -0.01,
        k6: 0.004,
        p1: 0.003,
        p2: -0.002,
    };
    let q = QuatF32::from_xyzw(0.1, -0.2, 0.3, 0.9).normalize();
    let t = Vec3AF32::new(0.2, -0.1, 0.5);
    let params = SE3F32::from_qxyz(q, t).to_params();
    let [qw, qx, qy, qz, tx, ty, tz] = params.map(f64::from);
    let pose = SE3F64::from_qxyz(
        QuatF64::from_xyzw(qx, qy, qz, qw).normalize(),
        Vec3F64::new(tx, ty, tz),
    );
    for depth in [1e-3, 1.0, 100.0] {
        let point_cam = Vec3F64::new(0.3, -0.4, 1.0) * depth;
        let point = (pose.inverse() * point_cam).as_vec3af32();
        for distortion in [None, Some(&lens)] {
            let pixel = |step: [f64; 6]| {
                let [vx, vy, vz, wx, wy, wz] = step;
                let step = SE3F64::exp(Vec3F64::new(vx, vy, vz), Vec3F64::new(wx, wy, wz));
                let pc = pose * step * Vec3F64::from(point);
                let (u, v) = (800.0 * pc.x / pc.z + 320.0, 700.0 * pc.y / pc.z + 240.0);
                distortion.map_or((u, v), |d| distort_point_polynomial(u, v, &intrinsic, d))
            };
            let (u, v) = pixel([0.0; 6]);
            let observed = Vec2F32::new(u as f32 + 0.5, v as f32 - 0.25);
            let factor = ReprojectionFactor::new(point, observed, &k, distortion);
            let residual = factor.linearize(&[&params[..]], false).unwrap().residual;
            for (got, want) in [
                (residual[0], u - f64::from(observed.x)),
                (residual[1], v - f64::from(observed.y)),
            ] {
                assert!(
                    (f64::from(got) - want).abs() < 1e-6,
                    "depth {depth}: residual {got} vs {want}"
                );
            }
            let linearized = factor.linearize(&[&params[..]], true).unwrap();
            let jacobian = linearized.jacobian.unwrap();
            let h = 1e-5 * depth.min(1.0);
            let (du, dv) = jacobian.split_at(6);
            for (i, (&du, &dv)) in du.iter().zip(dv).enumerate() {
                let at = |s| pixel(std::array::from_fn(|j| if i == j { s } else { 0.0 }));
                let (plus, minus) = (at(h), at(-h));
                for (got, want) in [
                    (du, (plus.0 - minus.0) / (2.0 * h)),
                    (dv, (plus.1 - minus.1) / (2.0 * h)),
                ] {
                    assert!(
                        (f64::from(got) - want).abs() < 1e-5 * 800.0 / depth,
                        "depth {depth}, column {i}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

/// Many noisy points, and a few with one more point 1/500 as far from the camera: a solved pose
/// must report convergence, not run out of damping. For a point closer than that, the `f32`
/// resolution of the pose itself is a visible part of a pixel.
#[test]
fn noisy_scenes_converge() -> Result<(), PnPError> {
    let k = camera(800.0, 800.0);
    for (n, sigma, near) in [
        (500, 3.0, false),
        (1000, 1.0, false),
        (1000, 3.0, false),
        (50, 1.0, true),
    ] {
        let mut unconverged = Vec::new();
        for seed in 0..50 {
            let mut rng = XorShift(seed * 7919 + n);
            let mut uniform = || rng.random::<f32>();
            let gaussian = |uniform: &mut dyn FnMut() -> f32| {
                (-2.0 * (1.0 - uniform()).ln()).sqrt() * (std::f32::consts::TAU * uniform()).cos()
            };
            let (mut world, mut image) = (Vec::new(), Vec::new());
            for _ in 0..n {
                let (x, y) = ((uniform() - 0.5) * 0.8, (uniform() - 0.5) * 0.6);
                world.push(Vec3AF32::new(x, y, 1.0) * (3.0 + 7.0 * uniform()));
                image.push(Vec2F32::new(
                    800.0 * x + 320.0 + sigma * gaussian(&mut uniform),
                    800.0 * y + 240.0 + sigma * gaussian(&mut uniform),
                ));
            }
            // The true pose is the identity.
            let mut turn = 0.02 * gaussian(&mut uniform);
            let mut shift = 0.05
                * Vec3AF32::new(
                    gaussian(&mut uniform),
                    gaussian(&mut uniform),
                    gaussian(&mut uniform),
                );
            if near {
                world.push(Vec3AF32::new(0.001, -0.0006, 0.006));
                image.push(Vec2F32::new(800.0 / 6.0 + 320.0, 240.0 - 80.0));
                // The near point allows only a small start error.
                (turn, shift) = (0.0, shift * 2e-3);
            }
            let rotation = SO3F32::exp(Vec3AF32::new(0.0, 0.0, turn)).matrix();
            let params = LMRefineParams::default();
            let result = refine_pose_lm(&world, &image, &k, &rotation, &shift, None, &params)?;
            if result.converged != Some(true) {
                unconverged.push(seed);
            }
        }
        assert!(
            unconverged.is_empty(),
            "{n} points, {sigma} px, near point {near}: seeds {unconverged:?} did not converge"
        );
    }
    Ok(())
}
