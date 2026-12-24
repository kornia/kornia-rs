//! `hough_lines` against pinned reference lines.
//!
//! Each case builds an edge map from the seeded LCG of `tests/common` plus a few straight
//! lines drawn with integer arithmetic, runs the transform and compares every line
//! (distance, angle and vote count) bit for bit, in order. The cases cover distance steps
//! of 0.5, 1, 1.5 and 2, angle steps that do and do not divide pi, restricted and
//! negative angle ranges, a zero threshold and dense noise with many equal vote counts.
//!
//! `tests/data/hough_lines/generate.py` builds the same edge maps and prints the `CASES`
//! table below.

mod common;

use common::lcg;
use kornia_image::{Image, ImageSize};
use kornia_imgproc::hough::{hough_lines, HoughLine};
use std::f64::consts::PI;

struct Case {
    name: &'static str,
    seed: u64,
    width: usize,
    height: usize,
    /// Edge pixels per thousand drawn from the LCG.
    density: u32,
    /// Whether four straight lines are drawn over the noise.
    lines: bool,
    rho: f32,
    theta: f32,
    threshold: u32,
    min_theta: f64,
    max_theta: f64,
    /// `(rho, theta, votes)`, strongest first.
    expected: &'static [(f32, f32, u32)],
}

/// The edge map of a case; `edge_map` in the generator script builds the same one.
fn edge_map(case: &Case) -> Image<u8, 1> {
    let (w, h) = (case.width, case.height);
    let mut data: Vec<u8> = lcg(case.seed, w * h)
        .into_iter()
        .map(|r| if r % 1000 < case.density { 255 } else { 0 })
        .collect();
    if case.lines {
        for x in 0..w {
            data[(h / 3) * w + x] = 255;
        }
        for y in 0..h {
            data[y * w + w / 4] = 255;
        }
        for x in 0..w {
            let y = 2 * x / 3;
            if y < h {
                data[y * w + x] = 255;
            }
            data[(h - 1 - x / 4) * w + x] = 255;
        }
    }
    Image::new(
        ImageSize {
            width: w,
            height: h,
        },
        data,
    )
    .unwrap()
}

#[test]
fn matches_reference_lines() {
    for case in CASES {
        let src = edge_map(case);
        let mut lines = Vec::new();
        hough_lines(
            &src,
            case.rho,
            case.theta,
            case.threshold,
            case.min_theta,
            case.max_theta,
            &mut lines,
        )
        .unwrap();
        let expected: Vec<HoughLine> = case
            .expected
            .iter()
            .map(|&(rho, theta, votes)| HoughLine { rho, theta, votes })
            .collect();
        assert_eq!(lines.len(), expected.len(), "{}: line count", case.name);
        for (i, (got, want)) in lines.iter().zip(&expected).enumerate() {
            assert!(
                got.rho.to_bits() == want.rho.to_bits()
                    && got.theta.to_bits() == want.theta.to_bits()
                    && got.votes == want.votes,
                "{}: line {i}: got {got:?}, expected {want:?}",
                case.name
            );
        }
    }
}

// The expected angles are `f32` outputs pinned bit for bit; some of them lie
// next to fractions of pi without being those constants.
#[allow(clippy::approx_constant)]
#[rustfmt::skip]
const CASES: &[Case] = &[
    Case { name: "lines_rho1", seed: 21, width: 48, height: 40, density: 30, lines: true, rho: 1.0, theta: 0.017453292, threshold: 18, min_theta: 0.0, max_theta: PI, expected: &[(13.0, 1.5707964, 48), (0.0, 2.146755, 44), (12.0, 0.0, 40), (38.0, 1.3439035, 40), (-1.0, 2.1816616, 36), (14.0, 1.5358897, 32), (-12.0, 3.1241393, 31), (12.0, 1.6057029, 30), (39.0, 1.2915436, 29), (1.0, 2.1293018, 29), (13.0, 0.034906585, 27), (-11.0, 3.106686, 27), (15.0, 1.5184364, 24), (11.0, 1.6231562, 23), (14.0, 0.06981317, 19), (-10.0, 3.0717795, 19)] },
    Case { name: "lines_rho2", seed: 21, width: 48, height: 40, density: 30, lines: true, rho: 2.0, theta: 0.034906585, threshold: 22, min_theta: 0.0, max_theta: PI, expected: &[(38.0, 1.3264502, 57), (0.0, 2.1642082, 56), (12.0, 1.5707964, 53), (14.0, 1.5358897, 52), (12.0, 0.0, 47), (-2.0, 2.1991148, 41), (2.0, 2.0943952, 38), (-12.0, 3.106686, 35), (40.0, 1.2566371, 34), (-10.0, 3.0717795, 33), (14.0, 0.06981317, 31), (4.0, 2.0594885, 30), (10.0, 1.6755161, 28), (16.0, 1.4660766, 27), (34.0, 1.4660766, 25), (-8.0, 3.0019662, 25), (-4.0, 2.8972466, 24), (6.0, 2.024582, 23)] },
    Case { name: "lines_rho_half", seed: 21, width: 48, height: 40, density: 30, lines: true, rho: 0.5, theta: 0.017453292, threshold: 14, min_theta: 0.0, max_theta: PI, expected: &[(13.0, 1.5707964, 48), (12.0, 0.0, 40), (13.5, 1.553343, 29), (-0.5, 2.1642082, 29), (12.5, 1.5882496, 28), (0.0, 2.146755, 26), (12.5, 0.017453292, 25), (38.0, 1.3439035, 25), (-11.5, 3.1241393, 25), (-1.0, 2.1816616, 20), (0.5, 2.1293018, 17), (37.5, 1.3613569, 16), (14.0, 1.5358897, 16), (11.5, 1.6057029, 16)] },
    Case { name: "lines_band", seed: 21, width: 48, height: 40, density: 30, lines: true, rho: 1.0, theta: 0.017453292, threshold: 13, min_theta: PI / 4.0, max_theta: 3.0 * PI / 4.0, expected: &[(13.0, 1.5707964, 48), (0.0, 2.146755, 44), (38.0, 1.3439035, 40), (-1.0, 2.1816616, 36), (14.0, 1.5358897, 32), (12.0, 1.6057029, 30), (39.0, 1.2915437, 29), (1.0, 2.1293018, 29), (15.0, 1.5184364, 24), (11.0, 1.6231563, 23), (40.0, 1.2391838, 18), (36.0, 1.3962634, 18), (-1.0, 2.2514749, 18), (16.0, 1.4835298, 17), (3.0, 2.0594885, 16), (35.0, 1.4137168, 14), (5.0, 2.0420353, 14), (-8.0, 2.3561945, 14), (-6.0, 2.3561945, 14), (-1.0, 2.3561945, 14)] },
    Case { name: "lines_negative_angles", seed: 21, width: 48, height: 40, density: 30, lines: true, rho: 1.0, theta: 0.017453292, threshold: 10, min_theta: -PI / 6.0, max_theta: PI / 3.0, expected: &[(12.0, 0.0, 40), (11.0, -0.034906596, 27), (13.0, 0.034906566, 27), (10.0, -0.06981319, 19), (14.0, 0.06981313, 19), (2.0, -0.31415927, 14), (9.0, -0.10471976, 14), (7.0, -0.15707964, 13), (40.0, 0.7853981, 13), (39.0, 1.0471976, 13), (1.0, -0.5061455, 12), (4.0, -0.2792527, 12), (3.0, -0.2617994, 12), (4.0, -0.22689283, 12), (6.0, -0.19198623, 12), (40.0, 0.7504915, 12), (2.0, -0.43633235, 11), (1.0, -0.40142575, 11), (17.0, 0.15707964, 11), (40.0, 0.5061455, 11), (33.0, 0.7853981, 11), (36.0, 0.80285144, 11), (37.0, 0.8726646, 11), (35.0, 0.959931, 11), (34.0, 0.99483764, 11), (35.0, 1.012291, 11)] },
    Case { name: "noise_odd_step", seed: 22, width: 33, height: 26, density: 250, lines: false, rho: 1.0, theta: 0.03, threshold: 14, min_theta: 0.0, max_theta: PI, expected: &[(18.0, 0.78, 19), (21.0, 0.12, 17), (4.0, 2.19, 16), (19.0, 0.63, 15), (20.0, 0.75, 15), (21.0, 0.87, 15), (18.0, 0.98999995, 15), (16.0, 1.0799999, 15), (3.0, 2.25, 15), (-7.0, 2.3999999, 15), (-18.0, 3.09, 15)] },
    Case { name: "small_threshold_zero", seed: 23, width: 9, height: 7, density: 120, lines: true, rho: 1.0, theta: 0.06981317, threshold: 0, min_theta: 0.0, max_theta: PI, expected: &[(6.0, 1.3962634, 9), (2.0, 1.5358897, 9), (0.0, 2.0943952, 9), (6.0, 1.2566371, 8), (-1.0, 2.3038347, 8), (2.0, 0.0, 7), (6.0, 0.7679449, 7), (5.0, 0.9075712, 7), (4.0, 1.1170107, 7), (1.0, 1.7453293, 7), (4.0, 1.7453293, 7), (0.0, 1.8151424, 7), (2.0, 1.8151424, 7), (1.0, 1.9547688, 7), (-2.0, 3.0717795, 7), (3.0, 1.3962634, 6), (-2.0, 2.3736477, 6), (1.0, 2.3736477, 6), (-1.0, 2.5830872, 6), (-1.0, 2.86234, 6), (3.0, 0.20943952, 5), (2.0, 0.27925268, 5), (2.0, 0.41887903, 5), (7.0, 0.41887903, 5), (4.0, 0.4886922, 5), (6.0, 0.62831855, 5), (4.0, 0.7679449, 5), (8.0, 0.83775806, 5), (7.0, 0.9075712, 5), (4.0, 0.9773844, 5), (6.0, 0.9773844, 5), (2.0, 2.0943952, 5), (-3.0, 2.6529005, 5), (0.0, 2.6529005, 5), (0.0, 0.0, 4), (5.0, 0.0, 4), (8.0, 0.0, 4), (6.0, 0.13962634, 4), (8.0, 0.62831855, 4), (0.0, 1.5358897, 4), (3.0, 2.2340214, 4), (-4.0, 2.5132742, 4), (-4.0, 2.7925267, 4), (-4.0, 2.9321532, 4), (-5.0, 3.0019662, 4), (-8.0, 3.0717795, 4), (0.0, 3.0717795, 4), (1.0, 0.7679449, 3), (2.0, 0.9075712, 3), (0.0, 1.3264502, 3), (3.0, 2.3736477, 3), (-5.0, 2.6529005, 3), (-6.0, 2.7227137, 3), (2.0, 2.7227137, 3), (-7.0, 2.9321532, 3), (0.0, 1.0471976, 2), (-4.0, 2.3736477, 2), (-2.0, 1.8151424, 1), (-3.0, 1.9547688, 1), (-4.0, 2.024582, 1), (-5.0, 2.2340214, 1), (-6.0, 2.3736477, 1), (-7.0, 2.5830872, 1), (-8.0, 2.7925267, 1)] },
    Case { name: "fine_angles", seed: 24, width: 50, height: 30, density: 40, lines: true, rho: 1.5, theta: 0.008726646, threshold: 20, min_theta: 0.0, max_theta: PI, expected: &[(10.5, 1.5620697, 54), (28.5, 1.3177236, 52), (0.0, 2.146755, 48), (9.0, 1.6057029, 46), (-1.5, 2.1903882, 37), (12.0, 0.02617994, 34), (30.0, 1.2740903, 32), (1.5, 2.1118484, 32), (12.0, 1.5097098, 31), (-12.0, 3.1154127, 31), (12.0, 0.0, 30), (27.0, 1.3700835, 29), (7.5, 1.6406095, 28), (30.0, 1.2479104, 27), (3.0, 2.0769417, 26), (13.5, 1.4835298, 24), (9.0, 1.8151424, 24), (3.0, 2.0333085, 24), (3.0, 2.0594885, 24), (-10.5, 3.0717795, 24), (0.0, 2.050762, 23), (13.5, 0.07853982, 22), (19.5, 1.5707964, 22), (9.0, 1.7627826, 22), (9.0, 1.8413223, 22), (4.5, 2.0158553, 22), (-9.0, 3.0194197, 22), (13.5, 1.4660766, 21), (7.5, 1.8849555, 21), (6.0, 1.9198622, 21), (1.5, 1.9634954, 21), (4.5, 1.9634954, 21), (9.0, 1.9634954, 21), (6.0, 2.024582, 21), (-3.0, 2.2514746, 21)] },
];
