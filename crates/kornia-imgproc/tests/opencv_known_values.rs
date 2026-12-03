//! OpenCV values for ops whose other CPU tests pin no output values:
//! `equalize_hist`, `clahe`, `bilateral_filter`, `pyrup_f32` / `pyrup_u8` and
//! `rgb_from_bayer`. An identity, nearest-neighbour or pattern-swapped
//! implementation passes their smoke and CPU == GPU tests, but not these.
//!
//! The inputs come from the seeded LCG of `opencv_median.rs`: `scene` is a
//! gradient plus noise plus a step edge, so its histogram is skewed and the
//! bilateral filter has an edge to keep; `mosaic` is plain LCG bytes. The
//! outputs are `cv2` results, generated on aarch64 (macOS) with
//! opencv-python-headless 5.0.0 by this script, which mirrors the Rust
//! generators and prints the arrays below:
//!
//! ```text
//! import cv2, numpy as np
//! M = (1 << 64) - 1
//! def lcg(seed, n):
//!     s, out = seed, []
//!     for _ in range(n):
//!         s = (s * 6364136223846793005 + 1442695040888963407) & M
//!         out.append(s >> 33)
//!     return out
//! def scene(seed, w, h):
//!     # gradient + noise + a step edge at w/2: a skewed histogram and an edge
//!     r = lcg(seed, w * h)
//!     return np.array([[60 + (x * 7 + y * 3) % 50 + (r[y * w + x] >> 9) % 32 + (100 if 2 * x >= w else 0)
//!                       for x in range(w)] for y in range(h)], np.uint8)
//! def mosaic(seed, w, h):
//!     return np.array([(v >> 9) & 0xFF for v in lcg(seed, w * h)], np.uint8).reshape(h, w)
//! def arr(name, ty, a):
//!     a = a.reshape(-1)
//!     fmt = (lambda v: np.format_float_positional(np.float32(v), unique=True, trim="0")) if ty == "f32" else str
//!     print(f"const {name}: [{ty}; {a.size}] = [{', '.join(fmt(v) for v in a)}];")
//! print(f"// cv2 {cv2.__version__}, numpy {np.__version__}")
//! arr("EQUALIZE_16X12", "u8", cv2.equalizeHist(scene(31, 16, 12)))
//! arr("CLAHE_16X12_CLIP2_GRID2X2", "u8",
//!     cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2)).apply(scene(32, 16, 12)))
//! arr("CLAHE_17X11_CLIP40_GRID3X2", "u8",
//!     cv2.createCLAHE(clipLimit=40.0, tileGridSize=(3, 2)).apply(scene(33, 17, 11)))
//! arr("BILATERAL_16X12_D5", "u8", cv2.bilateralFilter(scene(34, 16, 12), 5, 30.0, 3.0))
//! arr("BILATERAL_16X12_D9", "u8", cv2.bilateralFilter(scene(34, 16, 12), 9, 75.0, 75.0))
//! arr("PYRUP_7X5", "f32", cv2.pyrUp(mosaic(35, 7, 5).astype(np.float32)))
//! for name, code in [("RGGB", cv2.COLOR_BayerBG2RGB), ("BGGR", cv2.COLOR_BayerRG2RGB),
//!                    ("GRBG", cv2.COLOR_BayerGB2RGB), ("GBRG", cv2.COLOR_BayerGR2RGB)]:
//!     arr(f"BAYER_6X6_{name}", "u8", cv2.cvtColor(mosaic(36, 6, 6), code))
//! ```
//!
//! OpenCV's x86_64 wheels give some of these pixels 1 level apart: the IPP
//! bilateral path for radius <= 2, and some CLAHE pixels (#1445, #1486). The
//! pins are the aarch64 values, which kornia matches exactly.

use kornia_image::{Image, ImageError, ImageSize};
use kornia_imgproc::clahe::clahe;
use kornia_imgproc::color::{rgb_from_bayer, BayerPattern};
use kornia_imgproc::filter::bilateral_filter;
use kornia_imgproc::histogram::equalize_hist;
use kornia_imgproc::pyramid::{pyrup_f32, pyrup_u8};

const EQUALIZE_16X12: [u8; 192] = [
    1, 48, 39, 59, 97, 107, 100, 127, 143, 143, 212, 203, 243, 230, 240, 140, 24, 48, 84, 93, 48,
    116, 100, 39, 171, 178, 178, 206, 196, 236, 164, 151, 11, 77, 63, 73, 59, 119, 107, 19, 167,
    151, 204, 200, 254, 218, 159, 202, 65, 39, 23, 65, 69, 77, 0, 4, 135, 184, 196, 200, 248, 138,
    178, 190, 11, 23, 80, 91, 104, 91, 48, 7, 151, 207, 190, 236, 210, 156, 180, 146, 15, 63, 109,
    93, 113, 3, 12, 32, 164, 171, 219, 232, 252, 178, 164, 226, 80, 31, 69, 108, 91, 39, 69, 20,
    196, 226, 218, 220, 135, 184, 151, 184, 73, 40, 117, 124, 120, 19, 31, 97, 156, 232, 250, 246,
    138, 196, 218, 156, 31, 48, 116, 121, 11, 63, 31, 59, 218, 244, 252, 131, 131, 196, 226, 178,
    91, 104, 112, 125, 39, 59, 84, 73, 228, 234, 243, 132, 159, 146, 190, 190, 53, 84, 123, 41, 5,
    19, 53, 91, 247, 255, 140, 167, 156, 210, 212, 228, 53, 97, 111, 15, 31, 75, 53, 101, 226, 240,
    128, 180, 164, 171, 200, 240,
];
const CLAHE_16X12_CLIP2_GRID2X2: [u8; 192] = [
    21, 32, 69, 165, 85, 163, 161, 150, 162, 152, 168, 184, 186, 218, 223, 117, 37, 69, 117, 175,
    159, 205, 157, 25, 154, 190, 210, 133, 197, 228, 69, 117, 74, 133, 122, 117, 138, 139, 149, 82,
    159, 197, 222, 137, 234, 244, 74, 138, 106, 133, 96, 143, 197, 210, 55, 40, 191, 152, 157, 240,
    170, 64, 122, 117, 85, 147, 183, 171, 142, 199, 67, 44, 182, 188, 215, 205, 254, 104, 93, 116,
    108, 90, 103, 205, 193, 35, 26, 102, 217, 195, 208, 223, 190, 62, 111, 126, 85, 109, 186, 138,
    168, 50, 103, 55, 228, 205, 177, 231, 98, 114, 117, 117, 97, 173, 204, 225, 165, 83, 113, 66,
    201, 239, 234, 248, 81, 87, 105, 181, 174, 138, 207, 214, 55, 61, 53, 79, 192, 212, 191, 93,
    83, 173, 167, 124, 74, 197, 154, 175, 32, 83, 110, 64, 239, 230, 234, 133, 170, 186, 165, 149,
    149, 143, 218, 48, 37, 97, 65, 115, 218, 246, 120, 95, 96, 133, 207, 223, 202, 181, 234, 27,
    117, 140, 101, 105, 212, 233, 139, 161, 181, 154, 186, 202,
];
const CLAHE_17X11_CLIP40_GRID3X2: [u8; 187] = [
    99, 14, 28, 120, 134, 187, 188, 146, 20, 135, 141, 220, 184, 236, 229, 42, 163, 7, 42, 42, 57,
    121, 198, 174, 50, 13, 163, 204, 229, 224, 255, 136, 28, 177, 85, 28, 113, 156, 170, 187, 192,
    28, 60, 220, 191, 184, 191, 250, 116, 64, 177, 78, 64, 205, 113, 158, 194, 74, 28, 99, 177,
    161, 246, 220, 47, 80, 85, 198, 123, 68, 186, 157, 224, 185, 6, 43, 104, 213, 149, 233, 210,
    51, 100, 93, 141, 75, 175, 130, 193, 227, 35, 65, 69, 71, 191, 166, 247, 244, 70, 150, 111,
    128, 170, 117, 180, 188, 228, 68, 89, 61, 101, 166, 173, 226, 110, 166, 123, 85, 170, 140, 205,
    97, 205, 230, 12, 55, 65, 68, 198, 225, 255, 103, 155, 55, 95, 144, 179, 222, 161, 222, 18, 5,
    36, 132, 87, 235, 245, 104, 146, 110, 129, 210, 156, 128, 156, 106, 234, 33, 54, 18, 154, 74,
    234, 208, 113, 78, 182, 171, 241, 255, 92, 205, 255, 42, 69, 139, 131, 113, 128, 248, 112, 99,
    124, 92, 104, 212, 156,
];
const BILATERAL_16X12_D5: [u8; 192] = [
    87, 89, 99, 106, 106, 117, 113, 136, 175, 187, 193, 201, 213, 220, 214, 186, 85, 92, 101, 104,
    112, 111, 123, 97, 175, 189, 195, 205, 212, 218, 186, 184, 89, 92, 102, 111, 114, 120, 113, 98,
    186, 196, 204, 211, 213, 217, 189, 186, 89, 94, 106, 112, 118, 119, 92, 88, 188, 198, 204, 211,
    216, 196, 184, 186, 93, 96, 107, 114, 114, 117, 89, 88, 194, 198, 210, 212, 214, 194, 191, 192,
    100, 103, 110, 113, 112, 92, 90, 88, 192, 201, 209, 218, 219, 191, 192, 195, 102, 106, 112,
    115, 110, 96, 92, 92, 197, 200, 210, 208, 185, 186, 195, 201, 106, 105, 117, 121, 116, 89, 93,
    92, 199, 206, 207, 213, 185, 192, 198, 202, 104, 112, 119, 119, 85, 89, 91, 93, 205, 207, 208,
    192, 188, 190, 195, 202, 108, 108, 115, 118, 87, 87, 92, 95, 209, 209, 204, 188, 193, 193, 199,
    199, 108, 109, 115, 98, 89, 90, 98, 103, 206, 209, 184, 193, 193, 197, 197, 201, 109, 111, 110,
    97, 89, 91, 99, 107, 211, 209, 193, 184, 196, 198, 200, 203,
];
const BILATERAL_16X12_D9: [u8; 192] = [
    97, 97, 101, 107, 109, 116, 121, 139, 165, 184, 196, 200, 204, 202, 203, 199, 96, 98, 102, 104,
    108, 114, 127, 124, 166, 184, 195, 201, 202, 202, 199, 200, 99, 100, 102, 104, 107, 115, 123,
    125, 169, 190, 199, 203, 201, 204, 200, 202, 101, 101, 103, 104, 107, 115, 115, 118, 171, 188,
    195, 201, 202, 200, 198, 200, 103, 103, 105, 105, 106, 115, 113, 120, 181, 187, 198, 200, 203,
    200, 198, 199, 106, 106, 106, 106, 105, 106, 112, 122, 176, 189, 198, 201, 203, 199, 197, 196,
    108, 107, 107, 105, 105, 107, 112, 118, 175, 189, 197, 200, 199, 198, 195, 195, 111, 107, 106,
    105, 106, 105, 112, 112, 178, 191, 195, 201, 199, 200, 195, 197, 110, 109, 107, 104, 100, 105,
    112, 113, 182, 189, 196, 197, 199, 197, 196, 194, 110, 108, 105, 105, 101, 102, 106, 115, 181,
    190, 196, 195, 199, 196, 197, 195, 108, 108, 107, 103, 102, 103, 110, 120, 178, 190, 188, 197,
    197, 195, 195, 199, 111, 108, 104, 102, 102, 101, 108, 124, 188, 192, 191, 197, 196, 196, 196,
    197,
];
const PYRUP_7X5: [f32; 140] = [
    136.125, 146.0, 151.03125, 126.625, 100.15625, 99.0, 112.21875, 128.875, 149.84375, 176.0,
    197.15625, 203.125, 201.90625, 201.5, 138.25, 143.0, 145.9375, 135.75, 126.6875, 133.0,
    145.8125, 156.25, 162.8125, 164.0, 167.4375, 180.75, 194.4375, 199.0, 133.21875, 130.3125,
    130.1875, 141.4375, 158.85938, 177.25, 188.17188, 183.1875, 164.54688, 134.5, 118.1875, 140.75,
    172.25, 182.75, 109.625, 104.25, 103.3125, 122.0, 149.25, 174.0, 180.875, 154.5, 117.875, 94.0,
    89.3125, 110.25, 135.5625, 144.0, 85.84375, 81.9375, 81.296875, 95.0, 116.765625, 140.3125,
    146.48438, 116.125, 82.390625, 78.4375, 88.84375, 98.1875, 104.796875, 107.0, 80.25, 80.5,
    80.125, 78.0, 80.3125, 93.25, 107.5625, 114.0, 117.6875, 123.75, 124.8125, 113.5, 100.375,
    96.0, 90.875, 97.625, 101.640625, 86.6875, 68.484375, 62.75, 77.84375, 122.125, 165.5625,
    178.125, 168.07812, 143.6875, 120.015625, 112.125, 115.75, 131.0, 147.6875, 136.75, 109.875,
    78.75, 71.0625, 114.5, 167.8125, 189.75, 189.5, 176.25, 161.4375, 156.5, 139.75, 162.125,
    191.42188, 189.8125, 160.875, 108.1875, 74.578125, 102.875, 152.39062, 182.4375, 197.375,
    201.5625, 200.67188, 200.375, 147.75, 172.5, 206.0, 207.5, 177.875, 118.0, 75.75, 99.0, 147.25,
    180.0, 200.0, 210.0, 213.75, 215.0,
];
const BAYER_6X6_RGGB: [u8; 108] = [
    159, 92, 11, 159, 92, 11, 164, 122, 35, 158, 148, 58, 153, 116, 70, 153, 116, 70, 159, 92, 11,
    159, 92, 11, 164, 122, 35, 158, 148, 58, 153, 116, 70, 153, 116, 70, 155, 8, 45, 155, 8, 45,
    244, 102, 74, 174, 201, 103, 103, 124, 98, 103, 124, 98, 145, 39, 79, 145, 39, 79, 194, 77,
    113, 157, 127, 147, 120, 141, 126, 120, 141, 126, 135, 29, 64, 135, 29, 64, 143, 106, 119, 140,
    87, 174, 137, 128, 126, 137, 128, 126, 135, 29, 64, 135, 29, 64, 143, 106, 119, 140, 87, 174,
    137, 128, 126, 137, 128, 126,
];
const BAYER_6X6_BGGR: [u8; 108] = [
    11, 92, 159, 11, 92, 159, 35, 122, 164, 58, 148, 158, 70, 116, 153, 70, 116, 153, 11, 92, 159,
    11, 92, 159, 35, 122, 164, 58, 148, 158, 70, 116, 153, 70, 116, 153, 45, 8, 155, 45, 8, 155,
    74, 102, 244, 103, 201, 174, 98, 124, 103, 98, 124, 103, 79, 39, 145, 79, 39, 145, 113, 77,
    194, 147, 127, 157, 126, 141, 120, 126, 141, 120, 64, 29, 135, 64, 29, 135, 119, 106, 143, 174,
    87, 140, 126, 128, 137, 126, 128, 137, 64, 29, 135, 64, 29, 135, 119, 106, 143, 174, 87, 140,
    126, 128, 137, 126, 128, 137,
];
const BAYER_6X6_GRBG: [u8; 108] = [
    81, 11, 103, 81, 11, 103, 129, 99, 122, 177, 58, 119, 112, 111, 116, 112, 111, 116, 81, 11,
    103, 81, 11, 103, 129, 99, 122, 177, 58, 119, 112, 111, 116, 112, 111, 116, 8, 100, 81, 8, 100,
    81, 105, 244, 100, 201, 138, 114, 120, 103, 129, 120, 103, 129, 19, 79, 60, 19, 79, 60, 81,
    153, 77, 144, 147, 109, 98, 123, 141, 98, 123, 141, 29, 100, 149, 29, 100, 149, 58, 143, 155,
    87, 157, 167, 77, 137, 179, 77, 137, 179, 29, 100, 149, 29, 100, 149, 58, 143, 155, 87, 157,
    167, 77, 137, 179, 77, 137, 179,
];
const BAYER_6X6_GBRG: [u8; 108] = [
    103, 11, 81, 103, 11, 81, 122, 99, 129, 119, 58, 177, 116, 111, 112, 116, 111, 112, 103, 11,
    81, 103, 11, 81, 122, 99, 129, 119, 58, 177, 116, 111, 112, 116, 111, 112, 81, 100, 8, 81, 100,
    8, 100, 244, 105, 114, 138, 201, 129, 103, 120, 129, 103, 120, 60, 79, 19, 60, 79, 19, 77, 153,
    81, 109, 147, 144, 141, 123, 98, 141, 123, 98, 149, 100, 29, 149, 100, 29, 155, 143, 58, 167,
    157, 87, 179, 137, 77, 179, 137, 77, 149, 100, 29, 149, 100, 29, 155, 143, 58, 167, 157, 87,
    179, 137, 77, 179, 137, 77,
];

/// Deterministic LCG, the same as `lcg` in the generator script.
fn lcg(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u32
        })
        .collect()
}

fn size(w: usize, h: usize) -> ImageSize {
    ImageSize {
        width: w,
        height: h,
    }
}

/// `scene` of the generator script.
fn scene(seed: u64, w: usize, h: usize) -> Result<Image<u8, 1>, ImageError> {
    let r = lcg(seed, w * h);
    let data = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
            let step = if 2 * x >= w { 100 } else { 0 };
            (60 + (x * 7 + y * 3) % 50 + (r[y * w + x] >> 9) as usize % 32 + step) as u8
        })
        .collect();
    Image::new(size(w, h), data)
}

/// `mosaic` of the generator script.
fn mosaic(seed: u64, w: usize, h: usize) -> Result<Image<u8, 1>, ImageError> {
    let data = lcg(seed, w * h).iter().map(|&r| (r >> 9) as u8).collect();
    Image::new(size(w, h), data)
}

#[test]
fn equalize_hist_matches_opencv() -> Result<(), ImageError> {
    let src = scene(31, 16, 12)?;
    let mut dst = Image::from_size_val(src.size(), 0)?;
    equalize_hist(&src, &mut dst)?;
    assert_eq!(dst.as_slice(), EQUALIZE_16X12);
    Ok(())
}

#[test]
fn clahe_matches_opencv() -> Result<(), ImageError> {
    // Tiles that divide the image, then tiles that need cv2's padding.
    let src = scene(32, 16, 12)?;
    let mut dst = Image::from_size_val(src.size(), 0)?;
    clahe(&src, &mut dst, 2.0, (2, 2))?;
    assert_eq!(dst.as_slice(), CLAHE_16X12_CLIP2_GRID2X2, "16x12 grid 2x2");

    let src = scene(33, 17, 11)?;
    let mut dst = Image::from_size_val(src.size(), 0)?;
    clahe(&src, &mut dst, 40.0, (3, 2))?;
    assert_eq!(dst.as_slice(), CLAHE_17X11_CLIP40_GRID3X2, "17x11 grid 3x2");
    Ok(())
}

#[test]
fn bilateral_filter_matches_opencv() -> Result<(), ImageError> {
    // d = 5 runs the radius-2 tap order; d = 9 a radius-4 window.
    let cases: [(i32, f64, f64, &[u8]); 2] = [
        (5, 30.0, 3.0, &BILATERAL_16X12_D5),
        (9, 75.0, 75.0, &BILATERAL_16X12_D9),
    ];
    let src = scene(34, 16, 12)?;
    for (d, sigma_color, sigma_space, want) in cases {
        let mut dst = Image::from_size_val(src.size(), 0)?;
        bilateral_filter(&src, &mut dst, d, sigma_color, sigma_space)?;
        assert_eq!(dst.as_slice(), want, "d {d}");
    }
    Ok(())
}

#[test]
fn pyrup_f32_matches_opencv() -> Result<(), ImageError> {
    // Integer input and dyadic weights (/64): exact in f32, compared with ==.
    let src = mosaic(35, 7, 5)?.cast::<f32>()?;
    let mut dst = Image::from_size_val(size(14, 10), 0.0)?;
    pyrup_f32(&src, &mut dst)?;
    assert_eq!(dst.as_slice(), PYRUP_7X5);
    Ok(())
}

/// `pyrup_u8` differs from `cv2.pyrUp` on its last output row and column
/// and by rounding (#1387), so it is held to `pyrup_f32` (pinned above)
/// within one level away from those, which no nearest-neighbour or
/// shifted upsampling meets.
#[test]
fn pyrup_u8_tracks_pyrup_f32_inside() -> Result<(), ImageError> {
    let src = mosaic(35, 7, 5)?;
    let mut dst = Image::from_size_val(size(14, 10), 0)?;
    pyrup_u8(&src, &mut dst)?;
    for y in 0..8 {
        for x in 0..12 {
            let got = dst.as_slice()[y * 14 + x];
            let want = PYRUP_7X5[y * 14 + x];
            assert!(
                (got as f32 - want).abs() <= 1.0,
                "({x}, {y}): pyrup_u8 {got}, pyrup_f32 {want}"
            );
        }
    }
    Ok(())
}

#[test]
fn rgb_from_bayer_matches_opencv() -> Result<(), ImageError> {
    // OpenCV names a pattern after the second row's second and third pixels:
    // kornia's RGGB (R at (0, 0)) is cv2.COLOR_BayerBG2RGB.
    let cases: [(BayerPattern, &[u8]); 4] = [
        (BayerPattern::Rggb, &BAYER_6X6_RGGB),
        (BayerPattern::Bggr, &BAYER_6X6_BGGR),
        (BayerPattern::Grbg, &BAYER_6X6_GRBG),
        (BayerPattern::Gbrg, &BAYER_6X6_GBRG),
    ];
    let src = mosaic(36, 6, 6)?;
    for (pattern, want) in cases {
        let mut dst = Image::<u8, 3>::from_size_val(src.size(), 0)?;
        rgb_from_bayer(&src, pattern, &mut dst)?;
        assert_eq!(dst.as_slice(), want, "{pattern:?}");
    }
    Ok(())
}
