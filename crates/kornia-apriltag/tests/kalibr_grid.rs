//! Detects a Kalibr AprilGrid drawn here from the rules of Kalibr's own target generator
//! (`kalibr_create_target_pdf`): its code table, its two-bit border and its corner squares.

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_apriltag::{board::AprilGridBoard, AprilTagDecoder, DecodeTagsConfig};
use kornia_image::{Image, ImageSize};
use rayon::prelude::*;

const SIZE: ImageSize = ImageSize {
    width: 360,
    height: 280,
};
const ROWS: usize = 2;
const COLS: usize = 3;
/// Gap between tags, in tag sides.
const SPACING: f64 = 0.3;
/// Ink spread: every black shape grows by this much per edge, in tag sides (0.3 px here).
const SPREAD: f64 = 0.005;

/// Codes of tags 0 to 5 from the generator's table; kornia stores its codes in another bit order.
const CODES: [u64; ROWS * COLS] = [
    0xd5d628584,
    0xd97f18b49,
    0xdd280910e,
    0xe479e9c98,
    0xebcbca822,
    0xf31dab3ac,
];

/// Whether the design is black at `(x, y)` in tag sides, from tag 0's bottom-left corner, y up.
fn is_black(x: f64, y: f64) -> bool {
    let pitch = 1.0 + SPACING;
    let (col, row) = ((x / pitch).floor(), (y / pitch).floor());
    let (u, v) = (x - col * pitch, y - row * pitch);
    let on_board = col < COLS as f64 && row < ROWS as f64;
    if u >= 1.0 && v >= 1.0 {
        return on_board && col >= -1.0 && row >= -1.0;
    }
    if u >= 1.0 || v >= 1.0 || !on_board || col < 0.0 || row < 0.0 {
        return false;
    }
    // Six by six bits inside the two-bit border, printed upside down; a zero bit is black.
    let (i, j) = ((v * 10.0) as usize, (u * 10.0) as usize);
    if !(2..8).contains(&i) || !(2..8).contains(&j) {
        return true;
    }
    let code = CODES[row as usize * COLS + col as usize];
    code >> (6 * (i - 2) + (7 - j)) & 1 == 0
}

/// The board's plane, in tag sides, to pixels: tags about 60 px wide, turned by `angle`, with a
/// slight perspective.
fn camera(angle: f64) -> Mat3F64 {
    let (sin, cos) = (60.0 * angle.sin(), 60.0 * angle.cos());
    // The board's centre lands on the image centre.
    let (cx, cy) = (1.8, 1.15);
    let (px, py) = (0.02, 0.03);
    let w = 1.0 - px * cx - py * cy;
    let (tx, ty) = (180.0 - cos * cx - sin * cy, 140.0 - sin * cx + cos * cy);
    Mat3F64::from_cols(
        Vec3F64::new(cos + 180.0 * px, sin + 140.0 * px, px),
        Vec3F64::new(sin + 180.0 * py, -cos + 140.0 * py, py),
        Vec3F64::new(tx + 180.0 * (w - 1.0), ty + 140.0 * (w - 1.0), w),
    )
}

/// Photographs the printed board: ink spread, 4x4 samples per pixel and a slight blur.
fn photograph(camera: &Mat3F64) -> Image<u8, 1> {
    const SAMPLES: usize = 4;
    let to_board = camera.inverse();
    let mut paper = vec![0.0; SIZE.width * SIZE.height];
    paper.par_iter_mut().enumerate().for_each(|(i, white)| {
        for s in 0..SAMPLES * SAMPLES {
            let offset = |k: usize| (k as f64 + 0.5) / SAMPLES as f64;
            let x = (i % SIZE.width) as f64 + offset(s % SAMPLES);
            let y = (i / SIZE.width) as f64 + offset(s / SAMPLES);
            let p = to_board * Vec3F64::new(x, y, 1.0);
            let (x, y) = (p.x / p.z, p.y / p.z);
            let ink = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .iter()
                .any(|(dx, dy)| is_black(x + dx * SPREAD, y + dy * SPREAD));
            *white += f64::from(u8::from(!ink)) / (SAMPLES * SAMPLES) as f64;
        }
    });
    let at =
        |x: usize, y: usize| paper[y.min(SIZE.height - 1) * SIZE.width + x.min(SIZE.width - 1)];
    let pixels = (0..paper.len())
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % SIZE.width, i / SIZE.width);
            let mut white = 0.0;
            for (dy, wy) in [(0, 0.25), (1, 0.5), (2, 0.25)] {
                for (dx, wx) in [(0, 0.25), (1, 0.5), (2, 0.25)] {
                    let (x, y) = ((x + dx).saturating_sub(1), (y + dy).saturating_sub(1));
                    white += wx * wy * at(x, y);
                }
            }
            (35.0 + 180.0 * white).round() as u8
        })
        .collect();
    Image::new(SIZE, pixels).unwrap()
}

/// Every tag is found at twelve turns of the board, with its corners in the order of
/// `AprilGridBoard::object_points`.
#[test]
fn finds_every_tag_with_corners_in_board_order() {
    let board = AprilGridBoard::from_kalibr(ROWS, COLS, 1.0, SPACING);
    for degrees in (0..360).step_by(30) {
        let camera = camera(f64::from(degrees).to_radians());
        let config = DecodeTagsConfig::kalibr_april_grid().unwrap();
        let mut decoder = AprilTagDecoder::new(config, SIZE).unwrap();
        let mut tags = decoder.decode(&photograph(&camera)).unwrap();
        tags.sort_by_key(|tag| tag.id);
        let ids: Vec<_> = tags.iter().map(|tag| usize::from(tag.id)).collect();
        assert_eq!(ids, [0, 1, 2, 3, 4, 5], "board turned by {degrees} degrees");

        for tag in &tags {
            let centre = board.tag_center(tag.id).unwrap();
            let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(x, y)| tag.quad.homography_project(x, y));
            for (corner, point) in corners.iter().zip(board.object_points(tag.id).unwrap()) {
                // The ink spreads outwards from the nominal corner.
                let printed = point + (point - centre) * (2.0 * SPREAD);
                let p = camera * Vec3F64::new(printed.x, printed.y, 1.0);
                let error =
                    (f64::from(corner.x) - p.x / p.z).hypot(f64::from(corner.y) - p.y / p.z);
                assert!(
                    error < 0.5,
                    "tag {} at {degrees} degrees: {error} px",
                    tag.id
                );
            }
        }
    }
}
