//! Tests of `compute_histogram` against per-pixel binning.

use crate::histogram::compute_histogram;
use kornia_image::{Image, ImageError, ImageSize};

/// Every bin count must match binning each pixel on its own, on the
/// single-threaded and the threaded path, and add to what `hist` holds.
#[test]
fn compute_histogram_matches_per_pixel_binning() -> Result<(), ImageError> {
    for (width, height) in [(1, 1), (3, 1), (67, 43), (1031, 1021)] {
        let data: Vec<u8> = (0..width * height)
            .map(|i| ((i % 256 * (i % 256) * 31 + i / width * 11) % 256) as u8)
            .collect();
        let mut levels = [0_usize; 256];
        for &pixel in &data {
            levels[usize::from(pixel)] += 1;
        }
        let image = Image::<u8, 1>::new(ImageSize { width, height }, data)?;

        // Every bin count on the small images, a few on the threaded one.
        let step = if width > 1000 { 51 } else { 1 };
        for num_bins in (1..=256).step_by(step) {
            let scale = 256.0 / num_bins as f32;
            let mut expected = vec![5; num_bins];
            for (level, count) in levels.iter().enumerate() {
                expected[(level as f32 / scale).floor() as usize] += count;
            }
            let mut histogram = vec![5; num_bins];
            compute_histogram(&image, &mut histogram, num_bins)?;
            assert_eq!(histogram, expected, "{width}x{height}, {num_bins} bins");
        }
    }

    Ok(())
}
