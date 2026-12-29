use super::*;
use kornia_image::ImageSize;
use kornia_tensor::{storage::TensorStorage, MemoryDomain, Tensor};
use std::sync::Arc;

fn size(width: usize, height: usize) -> ImageSize {
    ImageSize { width, height }
}

/// Deterministic pseudo-random bytes.
fn pattern(n: usize) -> Vec<u8> {
    (0..n as u64)
        .map(|i| (i.wrapping_mul(0x9E37_79B1) >> 11) as u8)
        .collect()
}

/// Counts how often the window around `centre` reads each of `len` samples.
fn reads(centre: usize, len: usize, kernel: usize) -> Vec<u64> {
    assert_eq!(kernel % 2, 1, "the window must have a centre tap");
    let mut counts = vec![0; len];
    // Each in-bounds sample contributes once. Count the replicated taps
    // beyond each edge in bulk, even when both edges are the same pixel.
    let radius = kernel / 2;
    let first = centre.saturating_sub(radius);
    let last = (centre + radius).min(len - 1);
    counts[first..=last].fill(1);
    counts[0] += radius.saturating_sub(centre) as u64;
    counts[len - 1] += radius.saturating_sub(len - 1 - centre) as u64;
    counts
}

/// Window sums by definition: every pixel times the number of its reads.
fn direct_sums(src: &Image<u8, 1>, (kernel_x, kernel_y): (usize, usize)) -> Vec<u64> {
    let (width, height) = (src.width(), src.height());
    let columns: Vec<_> = (0..width).map(|x| reads(x, width, kernel_x)).collect();
    let rows: Vec<_> = (0..height).map(|y| reads(y, height, kernel_y)).collect();
    let mut sums = Vec::with_capacity(width * height);
    for row_reads in &rows {
        for column_reads in &columns {
            let row_sum = |row: &[u8]| -> u64 {
                let products = row.iter().zip(column_reads);
                products.map(|(&pixel, &n)| u64::from(pixel) * n).sum()
            };
            let rows = src.as_slice().chunks_exact(width).zip(row_reads);
            sums.push(rows.map(|(row, &n)| row_sum(row) * n).sum());
        }
    }
    sums
}

fn mean_of(sum: u64, area: u64) -> u8 {
    ((sum + area / 2) / area) as u8
}

fn box_mean(src: &Image<u8, 1>, kernel_size: (usize, usize)) -> Result<Vec<u8>, ImageError> {
    let mut dst = Image::from_size_val(src.size(), 99)?;
    box_mean_u8(src, &mut dst, kernel_size)?;
    Ok(dst.as_slice().to_vec())
}

fn box_sum(src: &Image<u8, 1>, kernel_size: (usize, usize)) -> Result<Vec<u32>, ImageError> {
    let mut dst = Image::from_size_val(src.size(), 99)?;
    box_sum_u8(src, &mut dst, kernel_size)?;
    Ok(dst.as_slice().to_vec())
}

#[test]
fn matches_direct_window_sums() -> Result<(), ImageError> {
    let sides = [1, 3, 5, 7, 15, 31, 101];
    for (width, height) in [(1, 1), (1, 9), (9, 1), (2, 3), (5, 4), (13, 17), (33, 6)] {
        let src = Image::new(size(width, height), pattern(width * height))?;
        for kernel_size in sides.iter().flat_map(|&x| sides.map(|y| (x, y))) {
            let expected = direct_sums(&src, kernel_size);
            let context = format!("{width}x{height}, kernel {kernel_size:?}");
            let sums: Vec<_> = box_sum(&src, kernel_size)?;
            assert!(
                sums.iter().map(|&v| u64::from(v)).eq(expected.clone()),
                "{context}"
            );
            let area = kernel_size.0 as u64 * kernel_size.1 as u64;
            let means = expected.iter().map(|&sum| mean_of(sum, area));
            assert!(
                box_mean(&src, kernel_size)?.into_iter().eq(means),
                "{context}"
            );
        }
    }
    Ok(())
}

/// Values from an independent implementation of the same definition.
#[test]
fn matches_reference_values() -> Result<(), ImageError> {
    #[rustfmt::skip]
    let src = Image::new(size(5, 4), vec![
        195, 201, 204,   9, 210,
         20, 170, 190, 199, 212,
          5,  88, 150, 200, 223,
         10,  65, 189, 230, 240,
    ])?;
    #[rustfmt::skip]
    let cases: [(_, [u32; 20], [u8; 20]); 4] = [
        ((3, 3), [
            1392, 1580, 1387, 1447, 1481,
             899, 1223, 1411, 1597, 1698,
             393,  887, 1481, 1833, 1979,
             268,  771, 1406, 1891, 2066,
        ], [
            155, 176, 154, 161, 165,
            100, 136, 157, 177, 189,
             44,  99, 165, 204, 220,
             30,  86, 156, 210, 230,
        ]),
        ((5, 3), [
            2400, 2207, 2429, 2651, 2711,
            1663, 1851, 2276, 2701, 2887,
             957, 1551, 2191, 2831, 3183,
             821, 1456, 2134, 2812, 3297,
        ], [
            160, 147, 162, 177, 181,
            111, 123, 152, 180, 192,
             64, 103, 146, 189, 212,
             55,  97, 142, 187, 220,
        ]),
        ((7, 1), [
            1194, 1209, 1224, 1239, 1254,
             639,  831, 1023, 1215, 1407,
             458,  676,  894, 1112, 1330,
             524,  754,  984, 1214, 1444,
        ], [
            171, 173, 175, 177, 179,
             91, 119, 146, 174, 201,
             65,  97, 128, 159, 190,
             75, 108, 141, 173, 206,
        ]),
        ((3, 9), [
            3433, 4151, 4035, 4607, 4834,
            2927, 3815, 4105, 4843, 5115,
            2421, 3479, 4175, 5079, 5396,
            1915, 3143, 4245, 5315, 5677,
        ], [
            127, 154, 149, 171, 179,
            108, 141, 152, 179, 189,
             90, 129, 155, 188, 200,
             71, 116, 157, 197, 210,
        ]),
    ];
    for (kernel_size, sums, means) in cases {
        assert_eq!(box_sum(&src, kernel_size)?, sums, "kernel {kernel_size:?}");
        assert_eq!(
            box_mean(&src, kernel_size)?,
            means,
            "kernel {kernel_size:?}"
        );
    }
    Ok(())
}

/// These windows need `u64` sums for the mean.
#[test]
fn large_windows_match_direct_window_sums() -> Result<(), ImageError> {
    let src = Image::new(size(5, 4), pattern(20))?;
    for kernel_size in [
        (4097, 4097),
        (3, 5_592_407),
        (5, 3_355_445),
        (5_592_407, 3),
        (101, 1_000_001),
        (99_999, 99_999),
    ] {
        let expected = direct_sums(&src, kernel_size);
        let area = kernel_size.0 as u64 * kernel_size.1 as u64;
        assert!(area > MAX_U32_AREA, "kernel {kernel_size:?}");
        let means: Vec<_> = expected.iter().map(|&sum| mean_of(sum, area)).collect();
        assert_eq!(
            box_mean(&src, kernel_size)?,
            means,
            "kernel {kernel_size:?}"
        );
        let sums = box_sum(&src, kernel_size);
        if area <= MAX_SUM_AREA {
            let sums = sums?.into_iter().map(u64::from);
            assert!(sums.eq(expected), "kernel {kernel_size:?}");
        } else {
            assert!(sums.is_err(), "kernel {kernel_size:?}");
        }
    }
    Ok(())
}

#[test]
fn wrapping_prefix_sums_stay_exact() -> Result<(), ImageError> {
    // The prefix sums of 1001 such rows exceed `u32`.
    let src = Image::new(size(70_000, 1), pattern(70_000))?;
    let once = box_sum(&src, (7, 1))?;
    let repeated = once.iter().map(|&sum| 1001 * sum);
    assert!(box_sum(&src, (7, 1001))?.into_iter().eq(repeated));

    // `u16` prefix sums wrap after eight columns, at the border or inside.
    for width in 1..=64 {
        let white = Image::from_size_val(size(width, 1), 255)?;
        assert_eq!(box_mean(&white, (7, 31))?, vec![255; width]);
    }
    Ok(())
}

/// White pixels give the largest sums, at the last and first area of each type.
#[test]
fn white_image_at_the_area_limits() -> Result<(), ImageError> {
    let white = Image::from_size_val(size(3, 2), 255)?;
    for kernel_size in [
        (1, 255),
        (257, 1),
        (4095, 4097),
        (257, 65_281),
        ((1 << 28) - 1, (1 << 28) + 1),
    ] {
        let means = box_mean(&white, kernel_size)?;
        assert_eq!(means, [255; 6], "kernel {kernel_size:?}");
    }
    assert_eq!(box_sum(&white, (257, 65_537))?, [u32::MAX; 6]);
    assert!(matches!(
        box_sum(&white, (16_843_011, 1)),
        Err(ImageError::InvalidKernelLength(16_843_011, 1))
    ));
    Ok(())
}

#[test]
fn reciprocal_means_are_exact() {
    for area in (3..=MAX_U16_AREA).step_by(2) {
        let mean = mean_from_u16(area);
        for sum in 0..=255 * area {
            assert_eq!(mean(sum as u16), mean_of(sum, area), "{sum} / {area}");
        }
    }
    // The mean is monotonic, so checking both sides of each step is enough.
    let check_steps = |area: u64, mean: &dyn Fn(u64) -> u8| {
        let steps = (1..=255).map(|value| value * area - area / 2);
        for sum in steps.flat_map(|sum| [sum - 1, sum]).chain([0, 255 * area]) {
            assert_eq!(mean(sum), mean_of(sum, area), "{sum} / {area}");
        }
    };
    let areas = (3..2000).chain(MAX_U32_AREA - 2000..=MAX_U32_AREA);
    for area in areas.filter(|area| area % 2 == 1) {
        let mean = mean_from_u32(area);
        check_steps(area, &|sum| mean(sum as u32));
    }
    let areas = (MAX_U32_AREA + 2..MAX_U32_AREA + 2000).chain(MAX_U64_AREA - 2000..=MAX_U64_AREA);
    for area in areas.filter(|area| area % 2 == 1) {
        check_steps(area, &mean_from_u64(area));
    }
}

#[test]
fn rejects_invalid_arguments_without_writing() -> Result<(), ImageError> {
    let src = Image::new(size(4, 6), pattern(24))?;
    let mut sum = Image::<u32, 1>::from_size_val(size(4, 6), 7)?;
    let mut mean = Image::<u8, 1>::from_size_val(size(4, 6), 7)?;
    // The areas of the last two are above 2^56 and above `u64::MAX`.
    let above_2_pow_56 = ((1 << 28) + 1, (1 << 28) + 1);
    for (x, y) in [
        (0, 3),
        (3, 0),
        (2, 3),
        (3, 4),
        above_2_pow_56,
        (usize::MAX, usize::MAX),
    ] {
        for result in [
            box_sum_u8(&src, &mut sum, (x, y)),
            box_mean_u8(&src, &mut mean, (x, y)),
        ] {
            assert!(
                matches!(result, Err(ImageError::InvalidKernelLength(a, b)) if (a, b) == (x, y)),
                "kernel ({x}, {y}): {result:?}"
            );
        }
    }
    assert!(sum.as_slice().iter().all(|&v| v == 7));
    assert!(mean.as_slice().iter().all(|&v| v == 7));

    // The same pixel count in another shape.
    let mut sum = Image::<u32, 1>::from_size_val(size(6, 4), 7)?;
    let mut mean = Image::<u8, 1>::from_size_val(size(6, 4), 7)?;
    for result in [
        box_sum_u8(&src, &mut sum, (3, 3)),
        box_mean_u8(&src, &mut mean, (3, 3)),
    ] {
        assert!(
            matches!(result, Err(ImageError::InvalidImageSize(4, 6, 6, 4))),
            "{result:?}"
        );
    }
    assert!(sum.as_slice().iter().all(|&v| v == 7));
    assert!(mean.as_slice().iter().all(|&v| v == 7));
    Ok(())
}

#[test]
fn rejects_device_image() -> Result<(), ImageError> {
    let host = Image::<u8, 1>::from_size_val(size(2, 1), 9)?;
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
        box_mean_u8(&device, &mut dst, (1, 1)),
        box_mean_u8(&host, &mut device, (1, 1)),
    ] {
        assert!(
            matches!(result, Err(ImageError::UnsupportedDevice)),
            "{result:?}"
        );
    }
    Ok(())
}

#[test]
fn accepts_empty_images() -> Result<(), ImageError> {
    for (width, height) in [(0, 4), (4, 0), (0, 0)] {
        let src = Image::new(size(width, height), vec![])?;
        for kernel_size in [(3, 3), (4097, 4097)] {
            assert!(box_sum(&src, kernel_size)?.is_empty());
            assert!(box_mean(&src, kernel_size)?.is_empty());
        }
    }
    Ok(())
}
