use super::*;
use crate::lidar::Scan;
use crate::pnp::{solve_pnp_ransac_normalized, PnPMethod, RansacParams};
use std::f64::consts::FRAC_PI_2;

fn rotation(w: [f64; 3]) -> SO3F64 {
    SO3F64::exp(Vec3F64::from_array(w))
}

/// A camera that turns about its y axis at 2 rad/s, from a generic orientation.
fn turning(t: f64) -> SO3F64 {
    rotation([0.4, -0.2, 1.3]) * rotation([0.0, 2.0 * t, 0.0])
}

/// `n` points spread over the normalized image and over 30 ms.
fn points_and_times(n: usize) -> (Vec<Vec2F32>, Vec<f64>) {
    (0..n)
        .map(|i| {
            let x = ((i * 37) % 101) as f32 / 101.0 * 1.6 - 0.8;
            let y = ((i * 53) % 97) as f32 / 97.0 * 1.4 - 0.7;
            (Vec2F32::new(x, y), 0.03 * f64::from(y + 0.7) / 1.4)
        })
        .unzip()
}

#[test]
fn row_times_follow_the_readout() {
    let readout = Readout::new(30e-6);
    assert_eq!((readout.stamp_row, readout.clock_offset), (0.0, 0.0));
    // 100 rows of 30 µs after the stamp.
    assert!((readout.time_at(10.0, 100.0) - 10.003).abs() < 1e-14);

    // 512 rows before the stamped one: 10 + 0.002 − 512 · 30e-6 = 9.98664.
    let readout = readout.with_stamp_row(512.0).with_clock_offset(0.002);
    assert!((readout.time_at(10.0, 0.0) - 9.98664).abs() < 1e-14);
    assert_eq!(readout.time_at(10.0, 512.0), 10.002);

    // Last row first: row 0 is captured after the stamped row.
    let flipped = Readout::new(-30e-6).with_stamp_row(511.5);
    assert!((flipped.time_at(0.0, 0.0) - 0.015345).abs() < 1e-16);
}

/// The rules in the docs of `Readout`: a row of the changed image has the time
/// of the row of the raw image it shows.
#[test]
fn a_changed_image_keeps_its_row_times() {
    let (height, delay, stamp_row) = (1024.0, 30e-6, 100.0);
    let raw = Readout::new(delay).with_stamp_row(stamp_row);
    let flipped = Readout::new(-delay).with_stamp_row(height - 1.0 - stamp_row);
    let cropped = Readout::new(delay).with_stamp_row(stamp_row - 40.0);
    // Row centres at half integers: row 0 of the half-size image shows rows 0 and 1.
    let halved = Readout::new(delay / 0.5).with_stamp_row(0.5 * (stamp_row + 0.5) - 0.5);
    for row in [0.0, 100.0, 511.5, 1023.0] {
        let time = raw.time_at(2.0, row);
        for (readout, row) in [
            (flipped, 1023.0 - row),
            (cropped, row - 40.0),
            (halved, (row + 0.5) / 2.0 - 0.5),
        ] {
            let got = readout.time_at(2.0, row);
            assert!((got - time).abs() < 1e-14, "{readout:?}: {got}, {time}");
        }
    }
}

/// By hand: with x right, y down and z forward, a roll of −90° puts the new y
/// axis on the old x axis, so the bearing (1, 0, 1) becomes (0, 1, 1).
#[test]
fn quarter_roll_moves_right_to_below() -> Result<(), RollingShutterError> {
    let rotation_at = |t: f64| rotation([0.0, 0.0, -FRAC_PI_2 * t]);
    let mut out = [Vec2F32::ZERO; 2];
    derotate_normalized(
        &[Vec2F32::new(1.0, 0.0), Vec2F32::new(0.0, 1.0)],
        &[0.0, 0.0],
        1.0,
        rotation_at,
        &mut out,
    )?;
    for (got, want) in out.iter().zip([[0.0, 1.0], [-1.0, 0.0]]) {
        assert!((got.x - want[0]).abs() < 1e-7 && (got.y - want[1]).abs() < 1e-7);
    }
    Ok(())
}

/// A camera panning right by θ sees the point straight ahead move left, to
/// `x = −tan θ`.
#[test]
fn a_pan_to_the_right_moves_points_left() -> Result<(), RollingShutterError> {
    let mut out = [Vec2F32::ZERO];
    derotate_normalized(
        &[Vec2F32::ZERO],
        &[0.0],
        0.1,
        |t| rotation([0.0, 2.0 * t, 0.0]),
        &mut out,
    )?;
    assert!((f64::from(out[0].x) + 0.2f64.tan()).abs() < 1e-7);
    assert_eq!(out[0].y, 0.0);
    Ok(())
}

/// Expected values computed independently in double precision: with
/// `P(t) = exp([0.4, -0.2, 1.3]) · exp([0.3, -1.1, 0.7] · t)`, the vector
/// `P(0.1)⁻¹ · P(t) · (x, y, 1)` divided by its z.
#[test]
fn derotation_matches_reference_values() -> Result<(), RollingShutterError> {
    let points = [[0.61, -0.42], [-0.35, 0.18], [0.02, 0.55], [-0.7, -0.66]];
    let expected = [
        [0.6271986186340665, -0.4255056264461259],
        [-0.3392863321992667, 0.1838576826109914],
        [0.01940455079700261, 0.5498444596216506],
        [-0.7199158693654667, -0.6818384156944343],
    ];
    let mut out = [Vec2F32::ZERO; 4];
    derotate_normalized(
        &points.map(Vec2F32::from_array),
        &[0.085, 0.092, 0.1004, 0.115],
        0.1,
        |t| rotation([0.4, -0.2, 1.3]) * rotation([0.3 * t, -1.1 * t, 0.7 * t]),
        &mut out,
    )?;
    for (got, want) in out.iter().zip(expected) {
        assert!(
            (f64::from(got.x) - want[0]).abs() < 1e-7 && (f64::from(got.y) - want[1]).abs() < 1e-7,
            "{got:?}, expected {want:?}"
        );
    }
    Ok(())
}

/// A global shutter captures every row at `t_ref`: nothing may change, not
/// even by rounding, whatever the camera does.
#[test]
fn zero_line_delay_returns_the_input_bit_for_bit() -> Result<(), RollingShutterError> {
    let readout = Readout::new(0.0)
        .with_stamp_row(17.0)
        .with_clock_offset(0.0123);
    let (mut points, _) = points_and_times(500);
    points.extend([
        Vec2F32::new(-0.0, f32::MIN_POSITIVE / 8.0),
        Vec2F32::new(1e30, -1e-30),
    ]);
    let t_stamp = 1234.567;
    let times: Vec<f64> = (0..points.len())
        .map(|row| readout.time_at(t_stamp, row as f64 * 1.7))
        .collect();
    let mut out = vec![Vec2F32::ZERO; points.len()];
    let t_ref = readout.time_at(t_stamp, 239.5);
    derotate_normalized(&points, &times, t_ref, turning, &mut out)?;
    let bits = |v: &[Vec2F32]| -> Vec<[u32; 2]> {
        v.iter().map(|p| p.to_array().map(f32::to_bits)).collect()
    };
    assert_eq!(bits(&out), bits(&points));
    Ok(())
}

/// The bearings `(x, y, 1)`, deskewed as a scan by the same motion.
#[test]
fn derotation_is_the_lidar_deskew_of_the_bearings() -> Result<(), Box<dyn std::error::Error>> {
    let (points, times) = points_and_times(300);
    let bearings = points
        .iter()
        .map(|p| [f64::from(p.x), f64::from(p.y), 1.0])
        .collect();
    let scan = Scan::new(bearings, times.clone(), None)?;
    let deskewed = scan.deskew(0.015, |t| SE3F64::new(turning(t), Vec3F64::ZERO));
    let mut out = vec![Vec2F32::ZERO; points.len()];
    derotate_normalized(&points, &times, 0.015, turning, &mut out)?;
    let mut moved = 0;
    for ((got, b), p) in out.iter().zip(deskewed.points()).zip(&points) {
        let want = [(b[0] / b[2]) as f32, (b[1] / b[2]) as f32];
        assert_eq!(got.to_array(), want);
        moved += usize::from(got != p);
    }
    assert!(moved > 290, "only {moved} points moved");
    Ok(())
}

/// Points of a rotating camera, one of them turned out of view: the pose from
/// the derotated points is the pose at `t_ref`; from the raw points it is off.
#[test]
fn ransac_takes_the_output_and_skips_nan_points() -> Result<(), Box<dyn std::error::Error>> {
    let t_ref = 0.015;
    let centre = Vec3F64::new(0.3, -0.2, 0.5);
    let (rays, mut times) = points_and_times(80);
    let mut world = Vec::new();
    let mut seen = Vec::new();
    for (i, (ray, &t)) in rays.iter().zip(&times).enumerate() {
        let depth = 2.0 + (i % 7) as f64 * 0.5;
        let p = Vec3F64::new(ray.x.into(), ray.y.into(), 1.0) * depth;
        world.push((turning(t_ref) * p + centre).as_vec3af32());
        // What the camera at time `t` sees of it.
        let p = turning(t).inverse() * (turning(t_ref) * p);
        seen.push(Vec2F32::new((p.x / p.z) as f32, (p.y / p.z) as f32));
    }
    // Half a turn before `t_ref`: behind the camera by then.
    times[5] = t_ref - FRAC_PI_2;

    let mut derotated = vec![Vec2F32::ZERO; seen.len()];
    derotate_normalized(&seen, &times, t_ref, turning, &mut derotated)?;
    assert!(derotated[5].x.is_nan() && derotated[5].y.is_nan());

    let error = |points: &[Vec2F32]| -> Result<(f64, usize), Box<dyn std::error::Error>> {
        let params = RansacParams {
            threshold: 0.03,
            ..RansacParams::DEFAULT_NORMALIZED
        };
        let fit = solve_pnp_ransac_normalized(&world, points, PnPMethod::P3P, &params)?;
        let r = SO3F64::from_matrix(&fit.pose.rotation.into());
        Ok(((r * turning(t_ref)).angle(), fit.inliers.len()))
    };
    let (derotated_error, inliers) = error(&derotated)?;
    assert_eq!(inliers, 79);
    assert!(derotated_error < 1e-5, "{derotated_error} rad");
    assert!(error(&seen)?.0 > 1e-3);
    Ok(())
}

#[test]
fn non_finite_times_and_rotations_give_nan() -> Result<(), RollingShutterError> {
    let points = [Vec2F32::new(0.1, 0.2); 3];
    let mut out = [Vec2F32::ZERO; 3];
    let times = [f64::NAN, f64::INFINITY, 0.0];
    derotate_normalized(&points, &times, 0.0, turning, &mut out)?;
    assert!(out[0].x.is_nan() && out[1].x.is_nan());
    assert_eq!(out[2], points[2]);

    derotate_normalized(&points, &[0.1; 3], f64::NAN, turning, &mut out)?;
    assert!(out.iter().all(|p| p.x.is_nan() && p.y.is_nan()));
    Ok(())
}

#[test]
fn non_finite_times_give_nan_for_a_constant_rotation() -> Result<(), RollingShutterError> {
    let still = |_| SO3F64::IDENTITY;
    let points = [Vec2F32::new(0.1, 0.2); 4];
    let mut out = [Vec2F32::ZERO; 4];
    let times = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0];
    derotate_normalized(&points, &times, 0.0, still, &mut out)?;
    assert!(out[..3].iter().all(|p| p.x.is_nan() && p.y.is_nan()));
    assert_eq!(out[3], points[3]);

    for t_ref in [f64::NAN, f64::INFINITY] {
        derotate_normalized(&points, &[0.1; 4], t_ref, still, &mut out)?;
        assert!(out.iter().all(|p| p.x.is_nan() && p.y.is_nan()));
    }
    Ok(())
}

#[test]
fn lengths_are_checked_before_writing() {
    let points = [Vec2F32::new(0.1, 0.2); 3];
    let mut out = [Vec2F32::ZERO; 3];
    let mismatch = |name, got| {
        Err(RollingShutterError::LengthMismatch {
            name,
            expected: 3,
            got,
        })
    };
    assert_eq!(
        derotate_normalized(&points, &[0.1; 2], 0.0, turning, &mut out),
        mismatch("times", 2)
    );
    assert_eq!(out, [Vec2F32::ZERO; 3]);
    assert_eq!(
        derotate_normalized(&points, &[0.1; 3], 0.0, turning, &mut out[..1]),
        mismatch("derotated", 1)
    );
    assert_eq!(out, [Vec2F32::ZERO; 3]);
    assert_eq!(derotate_normalized(&[], &[], 0.0, turning, &mut []), Ok(()));
}
