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
            let mut expected = vec![5; num_bins];
            for (level, count) in levels.iter().enumerate() {
                expected[(level * num_bins) / 256] += count;
            }
            let mut histogram = vec![5; num_bins];
            compute_histogram(&image, &mut histogram, num_bins)?;
            assert_eq!(histogram, expected, "{width}x{height}, {num_bins} bins");
        }
    }

    Ok(())
}

/// Every `(num_bins, level)` pair in `1..=256` x `0..=255` must place a
/// single pixel at `level` into the exact integer bin `(level * num_bins) / 256`.
#[test]
fn compute_histogram_exact_bin_for_all_bins_and_levels() -> Result<(), ImageError> {
    let single_px = ImageSize {
        width: 1,
        height: 1,
    };
    let images: Vec<Image<u8, 1>> = (0u8..=255)
        .map(|level| Image::<u8, 1>::new(single_px, vec![level]))
        .collect::<Result<_, _>>()?;

    for num_bins in 1..=256 {
        let mut histogram = vec![0usize; num_bins];
        for (level, image) in images.iter().enumerate() {
            histogram.fill(0);
            compute_histogram(image, &mut histogram, num_bins)?;
            let expected_bin = (level * num_bins) / 256;
            assert_eq!(
                histogram[expected_bin], 1,
                "level={level}, num_bins={num_bins}, expected_bin={expected_bin}"
            );
            assert_eq!(
                histogram.iter().sum::<usize>(),
                1,
                "level={level}, num_bins={num_bins}"
            );
        }
    }

    Ok(())
}

/// Regression test for exact bin-edge pixel values with `num_bins = 14`:
/// level `128` sits on the exact boundary `128 * 14 / 256 = 7` and must land
/// in bin `7` rather than bin `6`.
#[test]
fn compute_histogram_bin_edge_14_bins() -> Result<(), ImageError> {
    let mut data = vec![0u8; 6];
    data.extend(std::iter::repeat_n(128u8, 10));
    let image = Image::<u8, 1>::new(
        ImageSize {
            width: 4,
            height: 4,
        },
        data,
    )?;

    let mut histogram = vec![0usize; 14];
    compute_histogram(&image, &mut histogram, 14)?;

    let mut expected = vec![0usize; 14];
    expected[0] = 6;
    expected[7] = 10;
    assert_eq!(histogram, expected);

    Ok(())
}
