//! Tests of the Otsu threshold, and of the other global thresholds against
//! per-value references.

use crate::threshold::{
    compute_otsu_threshold, compute_otsu_threshold_with_separability, in_range, in_range_pixels,
    threshold_binary, threshold_binary_inverse, threshold_otsu, threshold_to_zero,
    threshold_to_zero_inverse, threshold_truncate,
};
use kornia_image::{Image, ImageError};
use num_traits::Zero;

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

/// One image below the parallel limit and one above it, with a size that no
/// SIMD width divides.
const REFERENCE_SIZES: [[usize; 2]; 2] = [[37, 5], [1031, 1021]];

/// Compare every value-to-value threshold but `threshold_binary` with one comparison per value.
/// `bits` makes two NaN values with the same payload equal.
fn check_value_thresholds<T, const C: usize>(
    values: &[T],
    [threshold, max_value, zero]: [T; 3],
    bits: impl Fn(T) -> u32,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    for size in REFERENCE_SIZES {
        let data = values.iter().copied().cycle();
        let src = Image::<T, C>::new(size.into(), data.take(size[0] * size[1] * C).collect())?;
        let mut dst = Image::<T, C>::from_size_val(src.size(), max_value)?;
        let check = |dst: &Image<T, C>, name: &str, rule: &dyn Fn(T) -> T| {
            let mut pairs = dst.as_slice().iter().zip(src.as_slice());
            let wrong = pairs.position(|(&d, &s)| bits(d) != bits(rule(s)));
            assert_eq!(wrong, None, "{name}, {size:?}, {C} channels");
        };

        threshold_binary_inverse(&src, &mut dst, threshold, max_value)?;
        check(&dst, "inverse", &|v| {
            if v > threshold {
                zero
            } else {
                max_value
            }
        });
        threshold_truncate(&src, &mut dst, threshold)?;
        check(&dst, "truncate", &|v| {
            if v > threshold {
                threshold
            } else {
                v
            }
        });
        threshold_to_zero(&src, &mut dst, threshold)?;
        check(&dst, "to_zero", &|v| if v > threshold { v } else { zero });
        threshold_to_zero_inverse(&src, &mut dst, threshold)?;
        check(&dst, "to_zero_inverse", &|v| {
            if v > threshold {
                zero
            } else {
                v
            }
        });
    }
    Ok(())
}

/// Compare `in_range` with one comparison per channel.
fn check_in_range<T, const C: usize>(
    values: &[T],
    lower: [T; C],
    upper: [T; C],
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    for size in REFERENCE_SIZES {
        let data = values.iter().copied().cycle();
        let src = Image::<T, C>::new(size.into(), data.take(size[0] * size[1] * C).collect())?;
        let mut dst = Image::<u8, 1>::from_size_val(src.size(), 7)?;
        in_range(&src, &mut dst, &lower, &upper)?;

        let mut pairs = dst.as_slice().iter().zip(src.as_slice().chunks_exact(C));
        let wrong = pairs.position(|(&d, pixel)| {
            let inside = (0..C).all(|c| lower[c] <= pixel[c] && pixel[c] <= upper[c]);
            d != if inside { 255 } else { 0 }
        });
        assert_eq!(wrong, None, "{size:?}, {C} channels");
        // The bounds must split the pixels, or the check above proves little.
        assert!(dst.as_slice().contains(&0) && dst.as_slice().contains(&255));

        // The loop for CPUs without AVX2, which `in_range` may not have used.
        let mut portable = vec![7; dst.as_slice().len()];
        in_range_pixels(src.as_slice(), &mut portable, &lower, &upper);
        assert!(portable == dst.as_slice(), "{size:?}, {C} channels");
    }
    Ok(())
}

/// 251 values, a prime, so that the pattern shifts against every row.
fn f32_values() -> Vec<f32> {
    let mut values: Vec<f32> = (0..251).map(|i| (i * 73 % 251) as f32 - 100.5).collect();
    values[3] = f32::NAN;
    values[90] = -f32::NAN;
    values[120] = f32::INFINITY;
    values[200] = f32::NEG_INFINITY;
    values[201] = -0.0;
    values[202] = 20.0;
    values
}

#[test]
fn value_thresholds_match_reference() -> Result<(), ImageError> {
    let u8_values: Vec<u8> = (0..=255).collect();
    for threshold in [0, 127, 255] {
        check_value_thresholds::<u8, 1>(&u8_values, [threshold, 200, 0], u32::from)?;
    }
    check_value_thresholds::<u8, 3>(&u8_values, [127, 200, 0], u32::from)?;

    check_value_thresholds::<f32, 1>(&f32_values(), [20.0, 1.5, 0.0], f32::to_bits)?;
    check_value_thresholds::<f32, 3>(&f32_values(), [20.0, 1.5, 0.0], f32::to_bits)?;
    Ok(())
}

#[test]
fn in_range_matches_reference() -> Result<(), ImageError> {
    let u8_values: Vec<u8> = (0..251).map(|i| (i * 73 % 251) as u8).collect();
    check_in_range(&u8_values, [60], [200])?;
    check_in_range(&u8_values, [10, 60], [220, 200])?;
    check_in_range(&u8_values, [10, 60, 0], [220, 200, 180])?;
    check_in_range(&u8_values, [10, 60, 0, 30], [220, 200, 180, 255])?;

    let i8_values: Vec<i8> = u8_values.iter().map(|&v| v as i8).collect();
    check_in_range(&i8_values, [-90, -60, -128], [100, 127, 80])?;

    check_in_range(&f32_values(), [-50.0], [20.0])?;
    check_in_range(&f32_values(), [-90.0, -50.0, 0.0], [90.0, 120.0, 140.0])?;
    Ok(())
}

#[test]
fn nan_pixels_keep_their_result() -> Result<(), ImageError> {
    let src = Image::<f32, 1>::new([1, 1].into(), vec![f32::NAN])?;
    let mut dst = Image::<f32, 1>::from_size_val(src.size(), 9.0)?;
    threshold_binary_inverse(&src, &mut dst, 0.5, 1.0)?;
    assert_eq!(dst.as_slice(), &[1.0]);
    threshold_truncate(&src, &mut dst, 0.5)?;
    assert!(dst.as_slice()[0].is_nan());
    threshold_to_zero(&src, &mut dst, 0.5)?;
    assert_eq!(dst.as_slice(), &[0.0]);
    threshold_to_zero_inverse(&src, &mut dst, 0.5)?;
    assert!(dst.as_slice()[0].is_nan());

    let mut mask = Image::<u8, 1>::from_size_val(src.size(), 9)?;
    in_range(&src, &mut mask, &[f32::NEG_INFINITY], &[f32::INFINITY])?;
    assert_eq!(mask.as_slice(), &[0]);
    Ok(())
}

#[test]
fn threshold_family_checks_sizes_and_accepts_empty_images() -> Result<(), ImageError> {
    type Threshold = fn(&Image<u8, 1>, &mut Image<u8, 1>) -> Result<(), ImageError>;
    let family: [Threshold; 5] = [
        |src, dst| threshold_binary_inverse(src, dst, 9, 255),
        |src, dst| threshold_truncate(src, dst, 9),
        |src, dst| threshold_to_zero(src, dst, 9),
        |src, dst| threshold_to_zero_inverse(src, dst, 9),
        |src, dst| in_range(src, dst, &[1], &[9]),
    ];
    let src = Image::<u8, 1>::from_size_val([3, 2].into(), 9)?;
    let empty = Image::<u8, 1>::new([0, 0].into(), vec![])?;
    for threshold in family {
        let mut dst = Image::from_size_val([2, 3].into(), 99)?;
        assert!(matches!(
            threshold(&src, &mut dst),
            Err(ImageError::InvalidImageSize(3, 2, 2, 3))
        ));
        assert_eq!(dst.as_slice(), &[99; 6]);
        threshold(&empty, &mut Image::new([0, 0].into(), vec![])?)?;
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

#[test]
fn separability_known_values() -> Result<(), ImageError> {
    // (pixels, expected threshold, expected eta)
    let cases = [
        ([10u8, 10, 200, 200], 10, 1.0), // two clear groups
        ([7, 7, 7, 7], 0, 0.0),          // all the same
        ([10, 20, 30, 40], 20, 0.8),     // by hand: 100 / 125
    ];
    for (pixels, expected_threshold, expected_eta) in cases {
        let src = Image::<u8, 1>::new([2, 2].into(), pixels.to_vec())?;
        let (threshold, eta) = compute_otsu_threshold_with_separability(&src)?;
        assert_eq!(threshold, expected_threshold);
        assert!((eta - expected_eta).abs() < 1e-12, "eta was {eta}");
    }
    Ok(())
}

#[test]
fn separability_of_empty_image() -> Result<(), ImageError> {
    let src = Image::<u8, 1>::new([0, 0].into(), vec![])?;
    assert_eq!(compute_otsu_threshold_with_separability(&src)?, (0, 0.0));
    Ok(())
}

#[test]
fn separability_edge_cases() -> Result<(), ImageError> {
    for size in [[0, 5], [5, 0]] {
        let src = Image::<u8, 1>::new(size.into(), vec![])?;
        assert_eq!(compute_otsu_threshold_with_separability(&src)?, (0, 0.0));
    }

    let src = Image::<u8, 1>::new([1, 1].into(), vec![9])?;
    assert_eq!(compute_otsu_threshold_with_separability(&src)?, (0, 0.0));

    // Mean 30, total variance 1900/3, best between-class variance 4900/9.
    let src = Image::<u8, 1>::new([6, 1].into(), vec![0, 0, 20, 40, 60, 60])?;
    let (threshold, eta) = compute_otsu_threshold_with_separability(&src)?;
    assert_eq!(threshold, 20);
    assert!((eta - 49.0 / 57.0).abs() < 1e-12, "eta was {eta}");

    // One pixel in 9 million is below the smallest class share.
    let mut pixels = vec![0u8; 3000 * 3000];
    pixels[0] = 255;
    let src = Image::<u8, 1>::new([3000, 3000].into(), pixels)?;
    assert_eq!(compute_otsu_threshold_with_separability(&src)?, (0, 0.0));
    Ok(())
}

#[test]
fn separability_stays_in_range() -> Result<(), ImageError> {
    for step in [1usize, 3, 7, 31, 97] {
        let pixels: Vec<u8> = (0..4096).map(|i| (i * step % 256) as u8).collect();
        let src = Image::<u8, 1>::new([64, 64].into(), pixels)?;
        let (_, eta) = compute_otsu_threshold_with_separability(&src)?;
        assert!((0.0..=1.0).contains(&eta), "step {step}: eta was {eta}");
    }
    Ok(())
}
