//! Regression test: tags found in real photos, checked against annotated corners.
//!
//! The photos show cubes covered in small Tag36H11 tags, all with ID 0. Their source and licence
//! are in `tests/data/apriltag_photos_attribution.txt`.
//!
//! The annotations are not exhaustive: the photos hold more real tags than are listed. A detection
//! that matches no annotation fails the test but may be genuine, so inspect the photo before
//! treating it as a false detection. Add an annotation only if the tag is real and has none yet: a
//! second one for the same tag would hide an error in its detected corners.

use std::{collections::BTreeSet, path::PathBuf};

use kornia_apriltag::{
    decoder::Detection, family::TagFamilyKind, AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::Image;
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::read_image_jpeg_rgb8;

/// Photos in `tests/data`, each a `.jpg` with its annotations in a `.txt` of the same name.
const PHOTOS: [&str; 3] = [
    "33369213973_9d9bb4cc96_c",
    "34085369442_304b6bafd9_c",
    "apriltags_tag36h11",
];

/// Fewest annotated tags to find: `(downscale_factor, threshold_splits, tags per photo)`, with
/// the photos in the order of [`PHOTOS`].
///
/// Rows with two splits count the tags found with either one. The splits find different tags, so
/// a loss can show up in the merged count alone. Raise a count when the detector improves.
const MIN_TAGS_FOUND: [(usize, &[f32], [usize; 3]); 6] = [
    (1, &[0.33], [14, 24, 10]),
    (1, &[0.5], [12, 24, 11]),
    (1, &[0.33, 0.5], [15, 26, 14]),
    (2, &[0.33], [11, 9, 6]),
    (2, &[0.5], [11, 17, 7]),
    (2, &[0.33, 0.5], [13, 21, 8]),
];

/// Maximum distance in pixels between a detected corner and its annotation.
///
/// Different annotated tags are at least 17 px apart, so a detection matches at most one.
/// The worst distance observed is 4.76 px, for line 9 of `apriltags_tag36h11.txt` at
/// `downscale_factor` 1 and `threshold_split` 0.5.
const CORNER_TOLERANCE: f32 = 5.0;

struct Annotation {
    /// Line number in the annotation file, starting at 1.
    line: usize,
    id: u16,
    /// Counter-clockwise as seen in the photo.
    corners: [[f32; 2]; 4],
}

fn data_path(file_name: String) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data")
        .join(file_name)
}

fn load_gray(photo: &str) -> Image<u8, 1> {
    let path = data_path(format!("{photo}.jpg"));
    let rgb = read_image_jpeg_rgb8(&path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()));
    let mut gray = Image::from_size_val(rgb.size(), 0).unwrap();
    gray_from_rgb_u8(&rgb, &mut gray).unwrap();
    gray
}

/// Reads lines of the form `id, (x y), (x y), (x y), (x y)`, skipping `#` comments.
fn load_annotations(photo: &str) -> Vec<Annotation> {
    let path = data_path(format!("{photo}.txt"));
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()))
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.starts_with('#'))
        .map(|(index, line)| {
            let (id, corners) = line.split_once(',').unwrap();
            let xy: Vec<f32> = corners
                .split(|c: char| "(), ".contains(c))
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(xy.len(), 8, "{}: {line}", path.display());
            Annotation {
                line: index + 1,
                id: id.parse().unwrap(),
                corners: std::array::from_fn(|i| [xy[2 * i], xy[2 * i + 1]]),
            }
        })
        .collect()
}

/// Largest corner distance under the best of the four rotations.
///
/// Detected corners run clockwise and annotated ones counter-clockwise, hence the reversed index.
fn corner_distance(det: &Detection, annotated: &[[f32; 2]; 4]) -> f32 {
    (0..4)
        .map(|start| {
            (0..4)
                .map(|i| {
                    let [x, y] = annotated[(start + 4 - i) % 4];
                    let corner = det.quad.corners[i];
                    (corner.x - x).hypot(corner.y - y)
                })
                .fold(0.0, f32::max)
        })
        .fold(f32::INFINITY, f32::min)
}

/// Formats a detection as a line of the annotation file, with the corners counter-clockwise.
fn annotation_line(det: &Detection) -> String {
    let [a, b, c, d] = det.quad.corners;
    let corners = [a, d, c, b].map(|p| format!("({:.4} {:.4})", p.x, p.y));
    format!("{}, {}", det.id, corners.join(", "))
}

/// Explains what to check when `det` is not within tolerance of any annotation.
fn unmatched_message(photo: &str, det: &Detection, annotations: &[Annotation]) -> String {
    let nearest = annotations
        .iter()
        .filter(|a| a.id == det.id)
        .map(|a| (corner_distance(det, &a.corners), a.line))
        .min_by(|(a, _), (b, _)| a.total_cmp(b));
    let (id, line) = (det.id, annotation_line(det));
    let known_tag = match nearest {
        Some((distance, nearest_line)) => format!(
            "The nearest annotation with tag ID {id} is line {nearest_line}, with a corner \
             distance of {distance:.2} px (tolerance {CORNER_TOLERANCE} px). If it marks the same \
             tag, the detected corners are wrong: do not add a second annotation for it."
        ),
        None => format!("No annotation has tag ID {id}."),
    };
    format!(
        "detected tag matches no annotation in tests/data/{photo}.txt. {known_tag}\n\
         Inspect tests/data/{photo}.jpg at the corners below. If the tag is real and not annotated \
         yet, add this line to the .txt file:\n{line}"
    )
}

/// Returns the indices of the annotated tags found in `img`.
///
/// Panics if a detection matches no annotated tag, or one that was already found.
fn find_tags(
    photo: &str,
    img: &Image<u8, 1>,
    annotations: &[Annotation],
    downscale_factor: usize,
    threshold_split: f32,
) -> BTreeSet<usize> {
    let mut config = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11]).unwrap();
    config.downscale_factor = downscale_factor;
    config.threshold_split = threshold_split;
    let mut decoder = AprilTagDecoder::new(config, img.size()).unwrap();

    let mut found = BTreeSet::new();
    for det in decoder.decode(img).unwrap() {
        let context = format!(
            "{photo}, downscale_factor {downscale_factor}, threshold_split {threshold_split}"
        );
        let index = annotations
            .iter()
            .position(|a| a.id == det.id && corner_distance(&det, &a.corners) <= CORNER_TOLERANCE)
            .unwrap_or_else(|| {
                panic!("{context}: {}", unmatched_message(photo, &det, annotations))
            });
        assert!(
            found.insert(index),
            "{context}: the tag on line {} was detected twice, the second time at\n{}",
            annotations[index].line,
            annotation_line(&det)
        );
    }
    found
}

#[test]
fn finds_annotated_tags_in_real_photos() {
    let photos = PHOTOS.map(|photo| (photo, load_gray(photo), load_annotations(photo)));

    let mut regressed = false;
    for (downscale_factor, splits, min_found) in MIN_TAGS_FOUND {
        let found = photos.each_ref().map(|(photo, img, annotations)| {
            splits
                .iter()
                .flat_map(|&split| find_tags(photo, img, annotations, downscale_factor, split))
                .collect::<BTreeSet<_>>()
                .len()
        });
        println!(
            "downscale_factor {downscale_factor}, threshold_split {splits:?}: \
             found {found:?}, expected at least {min_found:?}"
        );
        regressed |= found.iter().zip(&min_found).any(|(n, min)| n < min);
    }
    assert!(
        !regressed,
        "found fewer tags than MIN_TAGS_FOUND, see above"
    );
}
