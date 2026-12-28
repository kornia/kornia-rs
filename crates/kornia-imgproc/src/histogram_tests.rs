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
                expected[level * num_bins / 256] += count;
            }
            let mut histogram = vec![5; num_bins];
            compute_histogram(&image, &mut histogram, num_bins)?;
            assert_eq!(histogram, expected, "{width}x{height}, {num_bins} bins");
        }
    }

    Ok(())
}

/// Every `num_bins` in `1..=256` and every 8-bit pixel intensity `0..=255` must
/// map to the exact bin `level * num_bins / 256` (satisfying
/// `bin * 256 <= level * num_bins < (bin + 1) * 256`).
#[test]
fn compute_histogram_exact_bin_for_all_bins_and_levels() -> Result<(), ImageError> {
    let single_pixel_images: Vec<Image<u8, 1>> = (0..=255u8)
        .map(|level| {
            Image::<u8, 1>::new(
                ImageSize {
                    width: 1,
                    height: 1,
                },
                vec![level],
            )
        })
        .collect::<Result<_, _>>()?;

    let mut hist = Vec::with_capacity(256);
    for num_bins in 1..=256 {
        hist.resize(num_bins, 0);
        for (level, image) in single_pixel_images.iter().enumerate() {
            hist.fill(0);
            compute_histogram(image, &mut hist, num_bins)?;

            assert_eq!(
                hist.iter().sum::<usize>(),
                1,
                "level={level}, num_bins={num_bins}"
            );
            let bin = hist
                .iter()
                .position(|&c| c == 1)
                .ok_or(ImageError::InvalidHistogramBins(num_bins))?;
            let expected_bin = level * num_bins / 256;
            assert_eq!(bin, expected_bin, "level={level}, num_bins={num_bins}");
            assert!(
                bin * 256 <= level * num_bins && level * num_bins < (bin + 1) * 256,
                "level={level}, num_bins={num_bins}, bin={bin}"
            );
        }
    }

    Ok(())
}

/// Regression test for exact bin edges: with `num_bins = 14`, intensity `128`
/// sits on the exact boundary `128 * 14 / 256 == 7`, whereas f32
/// `floor(128.0 / (256.0 / 14.0))` placed it in bin 6.
#[test]
fn compute_histogram_exact_bin_edge_num_bins_14() -> Result<(), ImageError> {
    let mut data = vec![128u8; 10];
    data.extend([0u8; 6]);
    let image = Image::<u8, 1>::new(
        ImageSize {
            width: 4,
            height: 4,
        },
        data,
    )?;

    let mut hist = vec![0usize; 14];
    compute_histogram(&image, &mut hist, 14)?;
    let mut expected = vec![0usize; 14];
    expected[0] = 6;
    expected[7] = 10;
    assert_eq!(hist, expected);

    Ok(())
}
