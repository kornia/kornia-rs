use super::*;
use crate::filter::{kernels, scharr, separable_filter, sobel};
use kornia_image::ImageSize;

/// Deterministic values in `[-64, 64)` with fractional parts.
fn pattern(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 1_280_000) as f32 / 10_000.0 - 64.0
        })
        .collect()
}

/// The magnitude as two full separable filters and a per-value square root.
fn reference<const C: usize>(
    src: &Image<f32, C>,
    kernel_d: &[f32],
    kernel_s: &[f32],
) -> Result<Vec<f32>, ImageError> {
    let mut gx = Image::<f32, C>::from_size_val(src.size(), 0.0)?;
    let mut gy = Image::<f32, C>::from_size_val(src.size(), 0.0)?;
    separable_filter(src, &mut gx, kernel_d, kernel_s)?;
    separable_filter(src, &mut gy, kernel_s, kernel_d)?;
    Ok(gx
        .as_slice()
        .iter()
        .zip(gy.as_slice())
        .map(|(&x, &y)| (x * x + y * y).sqrt())
        .collect())
}

fn assert_same_bits(got: &[f32], expected: &[f32], what: &str) {
    assert_eq!(got.len(), expected.len(), "{what}");
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        let same = g.to_bits() == e.to_bits() || (g.is_nan() && e.is_nan());
        assert!(same, "{what} at {i}: {g} vs {e}");
    }
}

/// Builds a filter's 1d kernels from its kernel size.
type KernelsFn = fn(usize) -> Result<(Vec<f32>, Vec<f32>), ImageError>;
/// A public gradient-magnitude filter.
type ApplyFn<const C: usize> =
    fn(&Image<f32, C>, &mut Image<f32, C>, usize) -> Result<(), ImageError>;

/// A public filter and the 1d kernels it uses.
struct Filter<const C: usize> {
    name: &'static str,
    kernels: KernelsFn,
    apply: ApplyFn<C>,
}

fn sobel_filter<const C: usize>() -> Filter<C> {
    Filter {
        name: "sobel",
        kernels: kernels::sobel_kernel_1d,
        apply: sobel,
    }
}

fn scharr_filter<const C: usize>() -> Filter<C> {
    Filter {
        name: "scharr",
        kernels: kernels::scharr_kernel_1d,
        apply: scharr,
    }
}

fn check<const C: usize>(
    filter: Filter<C>,
    width: usize,
    height: usize,
    kernel_size: usize,
    seed: u32,
) -> Result<(), ImageError> {
    let size = ImageSize { width, height };
    let src = Image::<f32, C>::new(size, pattern(width * height * C, seed))?;
    let (kernel_d, kernel_s) = (filter.kernels)(kernel_size)?;
    let expected = reference(&src, &kernel_d, &kernel_s)?;
    let mut dst = Image::<f32, C>::from_size_val(size, f32::NAN)?;
    (filter.apply)(&src, &mut dst, kernel_size)?;
    let what = format!("{} {width}x{height} C={C} k={kernel_size}", filter.name);
    assert_same_bits(dst.as_slice(), &expected, &what);
    Ok(())
}

/// Sizes narrower and shorter than the kernel, and rows across several
/// parallel tasks.
const SIZES: [(usize, usize); 10] = [
    (1, 1),
    (2, 1),
    (1, 6),
    (4, 3),
    (5, 5),
    (7, 2),
    (33, ROWS_PER_TASK + 1),
    (64, 3 * ROWS_PER_TASK + 5),
    (101, 47),
    (640, 360),
];

#[test]
fn sobel_matches_separable_filters_bit_for_bit() -> Result<(), ImageError> {
    for (seed, &(width, height)) in (0u32..).zip(&SIZES) {
        for kernel_size in [3, 5] {
            check(sobel_filter::<1>(), width, height, kernel_size, seed)?;
            check(sobel_filter::<3>(), width, height, kernel_size, seed + 100)?;
        }
    }
    Ok(())
}

#[test]
fn scharr_matches_separable_filters_bit_for_bit() -> Result<(), ImageError> {
    for (seed, &(width, height)) in (0u32..).zip(&SIZES) {
        check(scharr_filter::<1>(), width, height, 3, seed + 200)?;
        check(scharr_filter::<3>(), width, height, 3, seed + 300)?;
    }
    Ok(())
}

/// Infinities and NaNs reach the same outputs as in the separable filters.
#[test]
fn non_finite_pixels_propagate_like_separable_filters() -> Result<(), ImageError> {
    let size = ImageSize {
        width: 9,
        height: 7,
    };
    let mut data = pattern(9 * 7, 7);
    data[0] = f32::INFINITY;
    data[20] = f32::NEG_INFINITY;
    data[40] = f32::NAN;
    let src = Image::<f32, 1>::new(size, data)?;
    for (filter, kernel_size) in [
        (sobel_filter(), 3),
        (sobel_filter(), 5),
        (scharr_filter(), 3),
    ] {
        let (kernel_d, kernel_s) = (filter.kernels)(kernel_size)?;
        let expected = reference(&src, &kernel_d, &kernel_s)?;
        let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
        (filter.apply)(&src, &mut dst, kernel_size)?;
        assert_same_bits(dst.as_slice(), &expected, filter.name);
    }
    Ok(())
}

#[test]
fn empty_image_is_ok() -> Result<(), ImageError> {
    for (width, height) in [(0, 0), (0, 4), (4, 0)] {
        let size = ImageSize { width, height };
        let src = Image::<f32, 1>::from_size_val(size, 0.0)?;
        let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
        sobel(&src, &mut dst, 3)?;
        scharr(&src, &mut dst, 3)?;
    }
    Ok(())
}

#[test]
fn rejects_wrong_kernel_length() -> Result<(), ImageError> {
    let size = ImageSize {
        width: 4,
        height: 4,
    };
    let src = Image::<f32, 1>::from_size_val(size, 1.0)?;
    let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
    let result = gradient_magnitude_f32::<1, 3>(&src, &mut dst, &[1.0; 5], &[1.0; 3]);
    assert!(matches!(result, Err(ImageError::InvalidKernelLength(5, 3))));
    Ok(())
}

#[test]
fn rejects_dst_of_another_size() -> Result<(), ImageError> {
    let src = Image::<f32, 1>::from_size_val(
        ImageSize {
            width: 4,
            height: 4,
        },
        1.0,
    )?;
    let mut dst = Image::<f32, 1>::from_size_val(
        ImageSize {
            width: 8,
            height: 2,
        },
        0.0,
    )?;
    for result in [sobel(&src, &mut dst, 3), scharr(&src, &mut dst, 3)] {
        assert!(matches!(
            result,
            Err(ImageError::InvalidImageSize(4, 4, 8, 2))
        ));
    }
    Ok(())
}
