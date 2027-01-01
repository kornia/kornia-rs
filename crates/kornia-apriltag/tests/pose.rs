//! The estimated pose follows a tag that is turned in the image.

use kornia_3d::camera::PinholeCamera;
use kornia_algebra::{Mat3F64, Vec3F64, SO3F64};
use kornia_apriltag::{
    family::{TagFamily, TagFamilyKind},
    AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::{Image, ImageSize};
use rayon::prelude::*;

const IMAGE_SIZE: ImageSize = ImageSize {
    width: 240,
    height: 240,
};
const CAMERA: PinholeCamera = PinholeCamera {
    fx: 500.0,
    fy: 500.0,
    cx: 120.0,
    cy: 120.0,
    ..PinholeCamera::IDENTITY
};
const TAG_SIZE: f64 = 0.1;
const TAG_ID: u16 = 5;

/// Draws the tag as the camera sees it at the given pose, from the family's own bit layout.
fn draw_tag(family: &TagFamily, rotation: &Mat3F64, translation: Vec3F64) -> Image<u8, 1> {
    // Cells are counted from the top-left cell of the border; some families have bits outside it.
    const MARGIN: i64 = 4;
    let width = family.width_at_border as i64;
    let border = if family.reversed_border { 255 } else { 0 };
    let side = (width + 2 * MARGIN) as usize;
    let mut cells = vec![255 - border; side * side];
    let index = |x: i64, y: i64| (y + MARGIN) as usize * side + (x + MARGIN) as usize;
    for i in 0..width {
        for (x, y) in [(i, 0), (i, width - 1), (0, i), (width - 1, i)] {
            cells[index(x, y)] = border;
        }
    }
    let code = family.code_data[usize::from(TAG_ID)];
    for (i, (&x, &y)) in family.bit_x.iter().zip(&family.bit_y).enumerate() {
        let bit = code >> (family.nbits - 1 - i) & 1;
        cells[index(x.into(), y.into())] = 255 * bit as u32;
    }

    // Each pixel is the mean of 4x4 samples, and pixel `i` covers `i..i + 1`.
    const SAMPLES: usize = 4;
    let tag_from_ray =
        Mat3F64::from_cols(rotation.x_axis(), rotation.y_axis(), translation).inverse();
    let sample = |u: f64, v: f64| {
        let ray = Vec3F64::new(
            (u - CAMERA.cx) / CAMERA.fx,
            (v - CAMERA.cy) / CAMERA.fy,
            1.0,
        );
        let p = tag_from_ray * ray;
        let cell = |a: f64| ((a / p.z / TAG_SIZE + 0.5) * width as f64).floor() as i64;
        let (x, y) = (cell(p.x), cell(p.y));
        let drawn = -MARGIN..width + MARGIN;
        if drawn.contains(&x) && drawn.contains(&y) {
            cells[index(x, y)]
        } else {
            255 - border
        }
    };
    let pixels = (0..IMAGE_SIZE.width * IMAGE_SIZE.height)
        .into_par_iter()
        .map(|i| {
            let (col, row) = (i % IMAGE_SIZE.width, i / IMAGE_SIZE.width);
            let at = |pixel: usize, k: usize| pixel as f64 + (k as f64 + 0.5) / SAMPLES as f64;
            let sum: u32 = (0..SAMPLES * SAMPLES)
                .map(|k| sample(at(col, k % SAMPLES), at(row, k / SAMPLES)))
                .sum();
            (sum / (SAMPLES * SAMPLES) as u32) as u8
        })
        .collect();
    Image::new(IMAGE_SIZE, pixels).unwrap()
}

#[test]
fn estimated_pose_follows_a_turned_tag() -> Result<(), Box<dyn std::error::Error>> {
    let translation = Vec3F64::new(0.01, -0.02, 0.65);
    // The second family has a white border with bits outside it.
    for kind in [TagFamilyKind::Tag36H11, TagFamilyKind::TagStandard41H12] {
        let family = TagFamily::try_from(&kind)?;
        let config = DecodeTagsConfig::new(vec![kind.clone()])?;
        let mut decoder = AprilTagDecoder::new(config, IMAGE_SIZE)?;

        for tilt in [0.0f64, 40.0] {
            for turn in [0.0f64, 60.0, 90.0, 180.0, 270.0] {
                let case = format!("{kind:?}, tilt {tilt}, turn {turn}");
                let turned = SO3F64::exp(Vec3F64::new(0.0, 0.0, turn.to_radians())).matrix();
                let tilted = SO3F64::exp(Vec3F64::new(tilt.to_radians(), 0.0, 0.0)).matrix();
                let rotation = tilted * turned;

                let detections = decoder.decode(&draw_tag(&family, &rotation, translation))?;
                assert_eq!(detections.len(), 1, "{case}");
                assert_eq!(detections[0].id, TAG_ID, "{case}");
                let pose = detections[0]
                    .estimate_pose(&CAMERA, TAG_SIZE, 50)?
                    .best
                    .pose;

                let difference = pose.rotation.transpose() * rotation;
                let trace = difference.x_axis.x + difference.y_axis.y + difference.z_axis.z;
                let angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
                let shift = (pose.translation - translation).length();
                assert!(angle < 0.5, "{case}: rotation is {angle:.2} deg off");
                assert!(shift < 5e-4, "{case}: position is {shift} m off");
            }
        }
    }
    Ok(())
}
