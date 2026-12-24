//! Tests of the Otsu threshold and of `threshold_binary` on a large image.

use crate::threshold::{compute_otsu_threshold, threshold_binary, threshold_otsu};
use kornia_image::{Image, ImageError};

/// One-row image with `count` pixels of each `(value, count)` pair.
fn row_from_runs(runs: &[(u8, usize)]) -> Result<Image<u8, 1>, ImageError> {
    let data: Vec<u8> = runs
        .iter()
        .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
        .collect();
    Image::new([data.len(), 1].into(), data)
}

#[test]
fn otsu_picks_reference_threshold() -> Result<(), ImageError> {
    let cases: &[(&[(u8, usize)], u8)] = &[
        // Equal splits at several levels.
        (&[(0, 1), (100, 1), (200, 1)], 100),
        (&[(0, 1), (50, 1), (100, 1), (150, 1), (200, 1)], 100),
        // Empty levels between the classes.
        (&[(50, 10), (200, 10)], 50),
        (&[(10, 90), (240, 10)], 10),
        // A class with very few pixels still gives a split.
        (&[(50, 4000), (200, 1)], 50),
        (&[(0, 8), (255, 8)], 0),
        (&[(127, 5), (128, 5)], 127),
        // Two groups of several levels.
        (
            &[(40, 10), (50, 30), (60, 10), (180, 5), (200, 20), (220, 5)],
            60,
        ),
        // One level, so no split.
        (&[(0, 16)], 0),
        (&[(77, 16)], 0),
        (&[(255, 16)], 0),
    ];
    for &(runs, expected) in cases {
        let src = row_from_runs(runs)?;
        assert_eq!(compute_otsu_threshold(&src)?, expected, "{runs:?}");

        let mut dst = Image::from_size_val(src.size(), 99)?;
        assert_eq!(threshold_otsu(&src, &mut dst, 200)?, expected);
        let binary: Vec<u8> = src
            .as_slice()
            .iter()
            .map(|&v| if v > expected { 200 } else { 0 })
            .collect();
        assert_eq!(dst.as_slice(), binary, "{runs:?}");
    }
    Ok(())
}

/// The incremental means must select a level whose variance, computed
/// directly from the class counts and sums, is the maximum.
#[test]
fn otsu_maximizes_between_class_variance() -> Result<(), ImageError> {
    for seed in 0..50_usize {
        let data: Vec<u8> = (0..64 * 48)
            .map(|i| {
                let noise = (i * i * 31 + i * (seed * 2 + 7)) % 61;
                let base = if i % (seed + 2) == 0 { 150 } else { seed };
                (base + noise) as u8
            })
            .collect();
        let variance = |level: u8| {
            let (mut n0, mut s0, mut n1, mut s1) = (0.0, 0.0, 0.0, 0.0);
            for &v in &data {
                if v <= level {
                    n0 += 1.0;
                    s0 += f64::from(v);
                } else {
                    n1 += 1.0;
                    s1 += f64::from(v);
                }
            }
            if n0 == 0.0 || n1 == 0.0 {
                return 0.0;
            }
            let distance: f64 = s0 / n0 - s1 / n1;
            n0 * n1 * distance * distance
        };
        let max = (0..=u8::MAX).map(variance).fold(0.0, f64::max);
        let src = Image::<u8, 1>::new([64, 48].into(), data.clone())?;
        let selected = variance(compute_otsu_threshold(&src)?);
        assert!(
            selected >= max * (1.0 - 1e-12),
            "seed {seed}: {selected} < {max}"
        );
    }
    Ok(())
}

/// More pixels than the threaded path needs, with three channels.
#[test]
fn threshold_binary_large_image_matches_per_value_rule() -> Result<(), ImageError> {
    let size = [2503, 2381].into();
    let data: Vec<u8> = (0..2503 * 2381 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let expected: Vec<u8> = data.iter().map(|&v| if v > 90 { 200 } else { 0 }).collect();
    let src = Image::<u8, 3>::new(size, data)?;
    let mut dst = Image::from_size_val(size, 99)?;
    threshold_binary(&src, &mut dst, 90, 200)?;
    assert!(dst.as_slice() == expected);
    Ok(())
}

/// NaN is not above any threshold, so it becomes 0. The sizes are below and
/// above `PAR_THRESHOLD`.
#[test]
fn threshold_binary_f32_maps_nan_to_zero() -> Result<(), ImageError> {
    for (width, height) in [(67, 43), (1031, 1021)] {
        let data: Vec<f32> = (0..width * height)
            .map(|i| match i % 5 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => (i * 7 % 251) as f32 / 251.0,
            })
            .collect();
        let expected: Vec<f32> = data
            .iter()
            .map(|&v| if !v.is_nan() && v > 0.5 { 2.0 } else { 0.0 })
            .collect();
        let src = Image::<f32, 1>::new([width, height].into(), data)?;
        let mut dst = Image::from_size_val(src.size(), 9.0)?;
        threshold_binary(&src, &mut dst, 0.5, 2.0)?;
        assert!(dst.as_slice() == expected, "{width}x{height}");
    }
    Ok(())
}

#[test]
fn otsu_accepts_empty_images() -> Result<(), ImageError> {
    for size in [[0, 5], [5, 0], [0, 0]] {
        let src = Image::<u8, 1>::new(size.into(), vec![])?;
        let mut dst = Image::new(size.into(), vec![])?;
        assert_eq!(threshold_otsu(&src, &mut dst, 255)?, 0);
    }
    Ok(())
}

#[test]
fn otsu_rejects_size_mismatch_without_writing() -> Result<(), ImageError> {
    let src = Image::<u8, 1>::from_size_val([3, 2].into(), 9)?;
    let mut dst = Image::from_size_val([2, 3].into(), 99)?;
    assert!(matches!(
        threshold_otsu(&src, &mut dst, 255),
        Err(ImageError::InvalidImageSize(3, 2, 2, 3))
    ));
    assert_eq!(dst.as_slice(), &[99; 6]);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn otsu_rejects_device_image_without_writing() -> Result<(), ImageError> {
    use kornia_tensor::{storage::TensorStorage, MemoryDomain, Tensor};
    use std::sync::Arc;

    let host = Image::<u8, 1>::from_size_val([2, 1].into(), 9)?;
    let pixels = Arc::new([1u8, 2]);
    // SAFETY: `pixels` holds 2 bytes and is kept alive by the storage, which host
    // code never reads because it claims device memory.
    let storage = unsafe {
        TensorStorage::from_borrowed(
            pixels.as_ptr(),
            2,
            host.storage.alloc().clone(),
            MemoryDomain::Device { id: 0 },
            pixels.clone(),
        )
    };
    let mut device = Image::<u8, 1>(Tensor {
        storage,
        shape: [1, 2, 1],
        strides: [2, 1, 1],
    });
    let mut dst = host.clone();
    for result in [
        threshold_otsu(&device, &mut dst, 255),
        threshold_otsu(&host, &mut device, 255),
    ] {
        assert!(
            matches!(result, Err(ImageError::UnsupportedDevice)),
            "{result:?}"
        );
    }
    assert_eq!(dst.as_slice(), &[9, 9]);
    Ok(())
}
