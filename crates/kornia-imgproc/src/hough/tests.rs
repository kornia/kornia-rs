use super::*;
use kornia_image::ImageSize;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

const DEG: f32 = PI / 180.0;
const PI64: f64 = std::f64::consts::PI;

fn edge_map(w: usize, h: usize, on: impl Fn(usize, usize) -> bool) -> Image<u8, 1> {
    let data = (0..w * h)
        .map(|i| if on(i % w, i / w) { 255 } else { 0 })
        .collect();
    Image::new(
        ImageSize {
            width: w,
            height: h,
        },
        data,
    )
    .unwrap()
}

fn lines_of(
    src: &Image<u8, 1>,
    rho_step: f32,
    theta_step: f32,
    threshold: u32,
) -> Result<Vec<HoughLine>, HoughError> {
    let mut lines = Vec::new();
    hough_lines(src, rho_step, theta_step, threshold, 0.0, PI64, &mut lines)?;
    Ok(lines)
}

#[test]
fn no_edges_no_lines() -> Result<(), HoughError> {
    let zeros = edge_map(40, 30, |_, _| false);
    assert!(lines_of(&zeros, 1.0, DEG, 0)?.is_empty());
    Ok(())
}

#[test]
fn empty_image_no_lines() -> Result<(), HoughError> {
    for (w, h) in [(0, 0), (0, 5), (5, 0)] {
        let empty = edge_map(w, h, |_, _| true);
        assert!(lines_of(&empty, 1.0, DEG, 0)?.is_empty());
    }
    Ok(())
}

#[test]
fn horizontal_line() -> Result<(), HoughError> {
    let src = edge_map(64, 48, |_, y| y == 10);
    let lines = lines_of(&src, 1.0, DEG, 32)?;
    assert_eq!(lines[0].rho, 10.0);
    assert!((lines[0].theta - FRAC_PI_2).abs() < 1e-6);
    assert_eq!(lines[0].votes, 64);
    Ok(())
}

#[test]
fn vertical_line() -> Result<(), HoughError> {
    let src = edge_map(64, 48, |x, _| x == 20);
    let lines = lines_of(&src, 1.0, DEG, 32)?;
    assert_eq!(lines[0].rho, 20.0);
    assert_eq!(lines[0].theta, 0.0);
    assert_eq!(lines[0].votes, 48);
    Ok(())
}

#[test]
fn diagonal_line() -> Result<(), HoughError> {
    // x + y = 40: normal at 45 degrees, rho = 40 / sqrt(2) = 28.28.
    let src = edge_map(64, 48, |x, y| x + y == 40);
    let lines = lines_of(&src, 1.0, DEG, 20)?;
    assert!((lines[0].theta - FRAC_PI_4).abs() < 1e-6);
    assert_eq!(lines[0].rho, 28.0);
    assert_eq!(lines[0].votes, 41);
    Ok(())
}

#[test]
fn line_on_the_negative_side() -> Result<(), HoughError> {
    // x - y = 20, i.e. y = x - 20: normal at 135 degrees, rho = -20 / sqrt(2).
    let src = edge_map(64, 48, |x, y| x == y + 20);
    let lines = lines_of(&src, 1.0, DEG, 20)?;
    assert!((lines[0].theta - 3.0 * FRAC_PI_4).abs() < 1e-5);
    assert_eq!(lines[0].rho, -14.0);
    Ok(())
}

#[test]
fn threshold_is_exclusive() -> Result<(), HoughError> {
    let src = edge_map(30, 20, |_, y| y == 5);
    assert!(lines_of(&src, 1.0, DEG, 30)?.is_empty());
    let lines = lines_of(&src, 1.0, DEG, 29)?;
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].votes, 30);
    Ok(())
}

#[test]
fn sorted_by_votes() -> Result<(), HoughError> {
    let src = edge_map(80, 60, |x, y| y == 7 || (x == 50 && y < 40) || x + y == 70);
    let lines = lines_of(&src, 1.0, DEG, 10)?;
    assert!(lines.len() >= 3);
    assert!(lines.windows(2).all(|p| p[0].votes >= p[1].votes));
    Ok(())
}

#[test]
fn angle_range_limits_theta() -> Result<(), HoughError> {
    let src = edge_map(64, 48, |x, y| y == 10 || x == 20);
    let mut lines = Vec::new();
    // Only angles near horizontal lines: the vertical one is not reported.
    let (lo, hi) = (f64::from(FRAC_PI_4), f64::from(3.0 * FRAC_PI_4));
    hough_lines(&src, 1.0, DEG, 30, lo, hi, &mut lines)?;
    assert!(!lines.is_empty());
    for l in &lines {
        assert!(l.theta >= FRAC_PI_4 && l.theta <= 3.0 * FRAC_PI_4 + 1e-6);
    }
    assert!((lines[0].theta - FRAC_PI_2).abs() < 1e-5);
    Ok(())
}

#[test]
fn rho_step_scales_distance() -> Result<(), HoughError> {
    let src = edge_map(64, 48, |_, y| y == 22);
    let half = lines_of(&src, 0.5, DEG, 32)?;
    assert_eq!(half[0].rho, 22.0);
    let two = lines_of(&src, 2.0, DEG, 32)?;
    assert_eq!(two[0].rho, 22.0);
    // Row 21 at a step of 2 is bin 10.5, which rounds half to even.
    let src = edge_map(64, 48, |_, y| y == 21);
    assert_eq!(lines_of(&src, 2.0, DEG, 32)?[0].rho, 20.0);
    Ok(())
}

#[test]
fn last_angle_dropped_near_pi() {
    // 180 one-degree steps reach pi, which repeats theta = 0.
    let g = Grid::new(10, 10, 1.0, DEG, 0.0, PI64).unwrap();
    assert_eq!(g.num_theta, 180);
    // A range that stops short of pi keeps every angle.
    let g = Grid::new(10, 10, 1.0, DEG, 0.0, PI64 / 2.0).unwrap();
    assert_eq!(g.num_theta, 91);
}

#[test]
fn output_is_cleared() -> Result<(), HoughError> {
    let src = edge_map(30, 20, |_, y| y == 5);
    let mut lines = vec![
        HoughLine {
            rho: 1.0,
            theta: 1.0,
            votes: 1,
        };
        3
    ];
    hough_lines(&src, 1.0, DEG, 1000, 0.0, PI64, &mut lines)?;
    assert!(lines.is_empty());
    lines.push(HoughLine {
        rho: 1.0,
        theta: 1.0,
        votes: 1,
    });
    assert!(hough_lines(&src, 0.0, DEG, 0, 0.0, PI64, &mut lines).is_err());
    assert!(lines.is_empty());
    Ok(())
}

#[test]
fn invalid_steps_rejected() {
    let src = edge_map(8, 8, |x, _| x == 3);
    let mut lines = Vec::new();
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let err = hough_lines(&src, bad, DEG, 0, 0.0, PI64, &mut lines);
        assert!(matches!(
            err,
            Err(HoughError::InvalidStep {
                name: "rho_step",
                ..
            })
        ));
        let err = hough_lines(&src, 1.0, bad, 0, 0.0, PI64, &mut lines);
        assert!(matches!(
            err,
            Err(HoughError::InvalidStep {
                name: "theta_step",
                ..
            })
        ));
    }
}

#[test]
fn invalid_angle_range_rejected() {
    let src = edge_map(8, 8, |x, _| x == 3);
    let mut lines = Vec::new();
    for (lo, hi) in [
        (1.0, 0.5),
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, 0.0),
        // Finite in `f64`, but not in the `f32` the angles are computed in.
        (1e300, 1e300),
        (-1e300, -1e300),
    ] {
        let err = hough_lines(&src, 1.0, DEG, 0, lo, hi, &mut lines);
        assert!(matches!(err, Err(HoughError::InvalidAngleRange { .. })));
    }
    // Finite bounds whose distance is not finite in `f32`.
    let err = hough_lines(&src, 1.0, 3e38, 0, -3.4e38, 3.4e38, &mut lines);
    assert!(matches!(err, Err(HoughError::InvalidAngleRange { .. })));
    assert!(err.unwrap_err().to_string().contains("[-3.4e38, 3.4e38]"));
    // An empty range is fine: one angle.
    assert!(hough_lines(&src, 1.0, DEG, 0, 0.3, 0.3, &mut lines).is_ok());
}

#[test]
fn accumulated_angle_overflow_rejected() -> Result<(), HoughError> {
    // Bounds, distance and the returned `min_theta + n·theta_step` are finite in
    // `f32`, but rounding takes the last accumulated angle past `f32::MAX`.
    let src = edge_map(3, 3, |_, _| true);
    let mut lines = Vec::new();
    let step = 2f32.powi(103) + 2f32.powi(80);
    let lo = f64::from(f32::MAX) - 4.0 * 2f64.powi(104);
    let hi = lo + 5.0 * f64::from(step);
    let err = hough_lines(&src, 1.0, step, 0, lo, hi, &mut lines);
    assert!(matches!(err, Err(HoughError::InvalidAngleRange { .. })));
    assert!(lines.is_empty());
    // One step less stays finite.
    hough_lines(
        &src,
        1.0,
        step,
        0,
        lo,
        lo + 4.0 * f64::from(step),
        &mut lines,
    )?;
    assert!(!lines.is_empty() && lines.iter().all(|l| l.theta.is_finite()));
    Ok(())
}

#[test]
fn huge_grid_rejected() {
    let src = edge_map(8, 8, |x, _| x == 3);
    let mut lines = Vec::new();
    let err = hough_lines(&src, f32::MIN_POSITIVE, DEG, 0, 0.0, PI64, &mut lines);
    assert!(matches!(err, Err(HoughError::AccumulatorTooLarge { .. })));
    let err = hough_lines(&src, 1.0, 1e-30, 0, 0.0, PI64, &mut lines);
    assert!(matches!(err, Err(HoughError::AccumulatorTooLarge { .. })));
}

#[test]
fn step_larger_than_image_no_lines() -> Result<(), HoughError> {
    let src = edge_map(4, 4, |_, _| true);
    assert!(lines_of(&src, 1000.0, DEG, 0)?.is_empty());
    Ok(())
}

#[test]
fn same_lines_for_any_thread_count() -> Result<(), HoughError> {
    // A noisy map with many equal vote counts, so the order of ties matters.
    let src = edge_map(97, 61, |x, y| {
        (x * 7 + y * 13) % 11 == 0 || y == 30 || x == 2 * y
    });
    let reference = {
        let pool = crate::parallel::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| lines_of(&src, 1.0, DEG / 2.0, 5))?
    };
    assert!(reference.len() > 50);
    for threads in [2, 4, 7] {
        let pool = crate::parallel::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let lines = pool.install(|| lines_of(&src, 1.0, DEG / 2.0, 5))?;
        assert_eq!(lines, reference, "{threads} threads");
    }
    Ok(())
}

#[test]
fn round_small_is_round_ties_even() {
    // Equal values: only the sign of a zero result may differ, and votes
    // convert the result to an integer.
    let check = |v: f32| assert_eq!(round_small(v), v.round_ties_even(), "{v}");
    // Every tie and its neighbours near zero, then near both limits.
    for k in -200_000i32..=200_000 {
        let tie = k as f32 + 0.5;
        for v in [k as f32, tie, tie.next_up(), tie.next_down()] {
            check(v);
        }
    }
    for k in 0..200_000u32 {
        let v = ROUND_SMALL_MAX - k as f32 * 0.5;
        for v in [v, -v, v.next_down(), -v.next_down()] {
            check(v);
        }
    }
    // Scattered values of every magnitude up to the limit.
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..1_000_000 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let v = f32::from_bits((s >> 32) as u32);
        if v.abs() <= ROUND_SMALL_MAX {
            check(v);
        }
    }
}

#[test]
fn wide_grid_rounds_with_round_ties_even() -> Result<(), HoughError> {
    // A single angle and a step so fine that the grid has more distance
    // bins than `round_small` covers.
    let src = edge_map(8, 8, |x, _| x == 3);
    let rho_step = 7e-6;
    let grid = Grid::new(8, 8, rho_step, DEG, 0.0, 0.0)?;
    assert!(grid.num_rho > ROUND_SMALL_MAX as usize);
    let mut lines = Vec::new();
    hough_lines(&src, rho_step, DEG, 0, 0.0, 0.0, &mut lines)?;
    assert_eq!(lines.len(), 1);
    assert_eq!((lines[0].theta, lines[0].votes), (0.0, 8));
    assert!((lines[0].rho - 3.0).abs() < 1e-4, "{}", lines[0].rho);
    Ok(())
}

#[test]
fn executor_reuse_matches_fresh_calls() -> Result<(), HoughError> {
    // Shrinking and growing grids: stale counts must not leak into a call.
    let big = edge_map(97, 61, |x, y| (x * 7 + y * 13) % 11 == 0 || y == 30);
    let small = edge_map(20, 15, |x, y| x == 4 || y == 9);
    let mut executor = HoughLinesExecutor::new();
    let mut lines = Vec::new();
    for (src, rho_step, theta_step) in [
        (&big, 1.0, DEG),
        (&small, 0.5, 2.0 * DEG),
        (&big, 2.0, DEG / 2.0),
        (&small, 1.0, DEG),
    ] {
        executor.hough_lines(src, rho_step, theta_step, 5, 0.0, PI64, &mut lines)?;
        assert!(!lines.is_empty());
        assert_eq!(lines, lines_of(src, rho_step, theta_step, 5)?);
    }
    Ok(())
}
