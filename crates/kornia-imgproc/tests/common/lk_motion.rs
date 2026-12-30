//! Shared 1080p fixture for the f32 optical flow tests and CUDA benchmark.

use kornia_image::Image;
use kornia_imgproc::optical_flow_pyr_lk::{build_lk_pyramid, LkPyramid, PyrLKResult};

const SHIFT: f32 = 1.5;
type Frame = Image<f32, 1>;

/// Sample a continuous texture at two offsets. The grid stays clear of the coarsest border.
pub fn fixture() -> ([Frame; 2], Vec<[f32; 2]>) {
    let pair = [0.0, SHIFT].map(|shift| {
        let pixels = (0..1920 * 1080)
            .map(|i| {
                let x = (i % 1920) as f32 - shift;
                let y = (i / 1920) as f32;
                0.5 + 0.2 * (0.17 * x).sin() + 0.2 * (0.19 * y).cos()
            })
            .collect();
        Image::new([1920, 1080].into(), pixels).unwrap()
    });
    let grid = |i| 100. + i as f32 * 17.;
    let pts = (0..5000).map(|i| [grid(i % 100), grid(i / 100)]).collect();
    (pair, pts)
}

/// Build both four-level pyramids and the reference frame's Scharr gradients.
pub fn pyramids(images: &[Frame; 2]) -> (LkPyramid, LkPyramid) {
    let [mut prev, next] = images
        .each_ref()
        .map(|img| build_lk_pyramid(img, 3).unwrap());
    prev.compute_gradients().unwrap();
    (prev, next)
}

/// Use the public tracker defaults for both the accuracy test and the timed runs.
pub fn track((p, q): &(LkPyramid, LkPyramid), points: &[[f32; 2]]) -> PyrLKResult {
    kornia_imgproc::optical_flow_pyr_lk::calc_optical_flow_pyr_lk_with_pyramids(
        p,
        q,
        points,
        None,
        &Default::default(),
    )
    .unwrap()
}

/// Reject lost tracks and endpoints more than 0.1 px from the translated grid.
pub fn check(points: &[[f32; 2]], result: &PyrLKResult) {
    assert_eq!(result.status, vec![1; points.len()]);
    assert_eq!(result.next_pts.len(), points.len());
    for ([x, y], [u, v]) in points.iter().zip(&result.next_pts) {
        let distance = (u - x - SHIFT).hypot(v - y);
        assert!(
            distance <= 0.1,
            "({x}, {y}) moved to ({u}, {v}), off by {distance} px"
        );
    }
}
