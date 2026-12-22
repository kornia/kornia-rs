//! The order of detections must depend on the image, not on the frames decoded before it.

use kornia_apriltag::{
    errors::AprilTagError, family::TagFamilyKind, AprilTagDecoder, DecodeTagsConfig,
};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::color::gray_from_rgb_u8;
use kornia_io::jpeg::read_image_jpeg_rgb8;
use std::path::PathBuf;

/// Dark squares on a light background: every square is a component with its own cluster,
/// so this frame grows the decoder's cluster maps far beyond what the photo needs.
fn squares(size: ImageSize) -> Result<Image<u8, 1>, Box<dyn std::error::Error>> {
    const PITCH: usize = 16;
    const SIDE: usize = 12;
    let data = (0..size.width * size.height)
        .map(|i| {
            let (x, y) = (i % size.width, i / size.width);
            if x % PITCH < SIDE && y % PITCH < SIDE {
                20
            } else {
                230
            }
        })
        .collect();
    Ok(Image::new(size, data)?)
}

#[test]
fn reused_decoder_returns_detections_in_the_order_of_a_fresh_one(
) -> Result<(), Box<dyn std::error::Error>> {
    let rgb = read_image_jpeg_rgb8(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/apriltags_tag36h11.jpg"),
    )?;
    let mut photo = Image::<u8, 1>::from_size_val(rgb.size(), 0)?;
    gray_from_rgb_u8(&rgb, &mut photo)?;
    let blank = Image::<u8, 1>::from_size_val(photo.size(), 128)?;
    let squares = squares(photo.size())?;
    let config = DecodeTagsConfig::new(vec![TagFamilyKind::Tag36H11])?;

    for num_threads in [1usize, 4, 6] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?;
        pool.install(|| -> Result<(), AprilTagError> {
            let expected = AprilTagDecoder::new(config.clone(), photo.size())?.decode(&photo)?;
            let expected_all =
                AprilTagDecoder::new(config.clone(), photo.size())?.decode_all(&photo)?;
            assert_eq!(expected.len(), 6);

            for (name, earlier) in [
                ("blank", vec![&blank]),
                ("photo", vec![&photo]),
                ("squares", vec![&squares]),
                ("squares, blank", vec![&squares, &blank]),
                ("photo, squares", vec![&photo, &squares]),
            ] {
                let mut reused = AprilTagDecoder::new(config.clone(), photo.size())?;
                for frame in earlier {
                    reused.decode(frame)?;
                }
                // Not sorted: the order itself is under test.
                assert_eq!(
                    reused.decode(&photo)?,
                    expected,
                    "decode after [{name}] at {num_threads}T"
                );
                assert_eq!(
                    reused.decode_all(&photo)?,
                    expected_all,
                    "decode_all after [{name}] at {num_threads}T"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}
