use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kornia_image::Image;
use kornia_imgproc::threshold::{
    in_range, threshold_binary, threshold_binary_inverse, threshold_otsu, threshold_to_zero,
    threshold_to_zero_inverse, threshold_truncate, AdaptiveThresholdMean,
};
use opencv::{core, imgproc, prelude::*};
use std::hint::black_box;

const OFFSET: i16 = 10;
const MAX_VALUE: u8 = 255;

/// Compare adaptive mean thresholding in kornia and OpenCV.
///
/// The input is one synthetic pattern, with `OFFSET` 10 and `MAX_VALUE` 255.
/// The windows cover the `u16`, `u32` and `u64` sums.
fn bench_adaptive_mean(c: &mut Criterion) {
    // The kornia path uses one thread. Make OpenCV also use one thread.
    core::set_num_threads(1).unwrap();

    let mut group = c.benchmark_group("adaptive_mean");

    for (width, height) in [(640, 480), (1920, 1080), (3840, 2160)] {
        let src = Image::<u8, 1>::new(
            [width, height].into(),
            (0..width * height)
                .map(|i| ((i * 73 + i / width * 11) % 256) as u8)
                .collect(),
        )
        .unwrap();
        let mut dst = Image::from_size_val(src.size(), 0).unwrap();

        // The OpenCV matrix uses the same pixels as the kornia image.
        let cv_src_flat = core::Mat::from_slice(src.as_slice()).unwrap();
        let cv_src = cv_src_flat.reshape(1, height as i32).unwrap();
        let mut cv_dst = core::Mat::default();

        group.throughput(Throughput::Elements((width * height) as u64));

        for block_size in [3, 5, 15, 31, 51, 67, 101, 4097] {
            let parameter = format!("{width}x{height}/{block_size}");

            let threshold = AdaptiveThresholdMean::new(block_size, OFFSET, MAX_VALUE).unwrap();
            imgproc::adaptive_threshold(
                &cv_src,
                &mut cv_dst,
                MAX_VALUE as f64,
                imgproc::ADAPTIVE_THRESH_MEAN_C,
                imgproc::THRESH_BINARY,
                block_size as i32,
                OFFSET as f64,
            )
            .unwrap();

            // Both outputs must match before timing.
            threshold.apply(&src, &mut dst).unwrap();
            // Report only the first different pixel. A full-buffer assert_eq
            // prints megabytes of output.
            let expected = cv_dst.data_bytes().unwrap();
            assert_eq!(dst.as_slice().len(), expected.len(), "size at {parameter}");
            if let Some(i) = dst
                .as_slice()
                .iter()
                .zip(expected)
                .position(|(kornia, opencv)| kornia != opencv)
            {
                panic!(
                    "kornia and OpenCV outputs differ at {parameter}, pixel (x {}, y {}): kornia {}, OpenCV {}",
                    i % width,
                    i / width,
                    dst.as_slice()[i],
                    expected[i]
                );
            }

            group.bench_function(BenchmarkId::new("kornia", &parameter), |b| {
                b.iter(|| {
                    threshold.apply(black_box(&src), &mut dst).unwrap();
                    black_box(dst.as_slice());
                })
            });

            group.bench_function(BenchmarkId::new("opencv", &parameter), |b| {
                b.iter(|| {
                    imgproc::adaptive_threshold(
                        black_box(&cv_src),
                        &mut cv_dst,
                        MAX_VALUE as f64,
                        imgproc::ADAPTIVE_THRESH_MEAN_C,
                        imgproc::THRESH_BINARY,
                        block_size as i32,
                        OFFSET as f64,
                    )
                    .unwrap();
                })
            });
        }
    }

    group.finish();
}

/// Compare Otsu thresholding in kornia and OpenCV.
///
/// `mixed` changes level at every pixel, `constant` has one level. Set
/// `RAYON_NUM_THREADS=1` so that kornia also uses one thread above 1,048,576 pixels.
fn bench_otsu(c: &mut Criterion) {
    core::set_num_threads(1).unwrap();
    core::set_use_opencl(false).unwrap();

    let mut group = c.benchmark_group("otsu");

    for (width, height) in [(640, 480), (1920, 1080), (3840, 2160)] {
        group.throughput(Throughput::Elements((width * height) as u64));

        let mixed: Vec<u8> = (0..width * height)
            .map(|i| ((i * 73 + i / width * 11) % 256) as u8)
            .collect();
        for (name, data) in [("mixed", mixed), ("constant", vec![77; width * height])] {
            let parameter = format!("{name}/{width}x{height}");
            let src = Image::<u8, 1>::new([width, height].into(), data).unwrap();
            let mut dst = Image::from_size_val(src.size(), 0).unwrap();
            let cv_src_flat = core::Mat::from_slice(src.as_slice()).unwrap();
            let cv_src = cv_src_flat.reshape(1, height as i32).unwrap();
            let mut cv_dst = core::Mat::default();
            let mut cv_otsu = || {
                imgproc::threshold(
                    black_box(&cv_src),
                    &mut cv_dst,
                    0.0,
                    MAX_VALUE as f64,
                    imgproc::THRESH_BINARY | imgproc::THRESH_OTSU,
                )
                .unwrap()
            };

            // Confirm that both select the same threshold before timing.
            let threshold = threshold_otsu(&src, &mut dst, MAX_VALUE).unwrap();
            assert_eq!(f64::from(threshold), cv_otsu(), "threshold at {parameter}");

            group.bench_function(BenchmarkId::new("kornia", &parameter), |b| {
                b.iter(|| threshold_otsu(black_box(&src), &mut dst, MAX_VALUE).unwrap())
            });
            group.bench_function(BenchmarkId::new("opencv", &parameter), |b| {
                b.iter(&mut cv_otsu)
            });
        }
    }

    group.finish();
}

/// Pixels that change level at every value.
fn mixed_pixels<T: From<u8>>(width: usize, height: usize, channels: usize) -> Vec<T> {
    (0..width * height * channels)
        .map(|i| T::from(((i * 73 + i / width * 11) % 256) as u8))
        .collect()
}

/// Compare the fixed-level thresholds and `in_range` in kornia and OpenCV for
/// one pixel type. Both outputs must match before timing.
macro_rules! bench_fixed_level {
    ($group:expr, $ty:ty, $width:expr, $height:expr) => {{
        let (width, height) = ($width, $height);
        let (level, max_value) = (127 as $ty, 255 as $ty);
        let name = |op: &str| format!("{op}/{}/{width}x{height}", stringify!($ty));

        let src =
            Image::<$ty, 1>::new([width, height].into(), mixed_pixels(width, height, 1)).unwrap();
        let mut dst = Image::<$ty, 1>::from_size_val(src.size(), 0 as $ty).unwrap();
        let cv_flat = core::Mat::from_slice(src.as_slice()).unwrap();
        let cv_src = cv_flat.reshape(1, height as i32).unwrap();
        let mut cv_dst = core::Mat::default();

        type Threshold = fn(&Image<$ty, 1>, &mut Image<$ty, 1>, $ty, $ty);
        let family: [(&str, Threshold, i32); 5] = [
            (
                "binary",
                |s, d, t, m| threshold_binary(s, d, t, m).unwrap(),
                imgproc::THRESH_BINARY,
            ),
            (
                "binary_inverse",
                |s, d, t, m| threshold_binary_inverse(s, d, t, m).unwrap(),
                imgproc::THRESH_BINARY_INV,
            ),
            (
                "truncate",
                |s, d, t, _| threshold_truncate(s, d, t).unwrap(),
                imgproc::THRESH_TRUNC,
            ),
            (
                "to_zero",
                |s, d, t, _| threshold_to_zero(s, d, t).unwrap(),
                imgproc::THRESH_TOZERO,
            ),
            (
                "to_zero_inverse",
                |s, d, t, _| threshold_to_zero_inverse(s, d, t).unwrap(),
                imgproc::THRESH_TOZERO_INV,
            ),
        ];
        for (op, threshold, cv_type) in family {
            let cv_threshold = |cv_dst: &mut core::Mat| {
                let (level, max_value) = (level as f64, max_value as f64);
                imgproc::threshold(black_box(&cv_src), cv_dst, level, max_value, cv_type).unwrap()
            };
            threshold(&src, &mut dst, level, max_value);
            cv_threshold(&mut cv_dst);
            assert!(
                dst.as_slice() == cv_dst.data_typed::<$ty>().unwrap(),
                "{op}"
            );

            $group.bench_function(BenchmarkId::new("kornia", name(op)), |b| {
                b.iter(|| threshold(black_box(&src), &mut dst, level, max_value))
            });
            $group.bench_function(BenchmarkId::new("opencv", name(op)), |b| {
                b.iter(|| cv_threshold(&mut cv_dst))
            });
        }

        bench_fixed_level!(@in_range $group, $ty, width, height, name, 1);
        bench_fixed_level!(@in_range $group, $ty, width, height, name, 3);
    }};
    (@in_range $group:expr, $ty:ty, $width:ident, $height:ident, $name:ident, $channels:literal) => {{
        let pixels = mixed_pixels($width, $height, $channels);
        let src = Image::<$ty, $channels>::new([$width, $height].into(), pixels).unwrap();
        let mut dst = Image::<u8, 1>::from_size_val(src.size(), 0).unwrap();
        let (lower, upper) = ([60 as $ty; $channels], [200 as $ty; $channels]);
        let cv_flat = core::Mat::from_slice(src.as_slice()).unwrap();
        let cv_src = cv_flat.reshape($channels, $height as i32).unwrap();
        let (cv_lower, cv_upper) = (core::Scalar::all(60.0), core::Scalar::all(200.0));
        let mut cv_dst = core::Mat::default();
        let op = concat!("in_range_c", $channels);

        in_range(&src, &mut dst, &lower, &upper).unwrap();
        core::in_range(&cv_src, &cv_lower, &cv_upper, &mut cv_dst).unwrap();
        assert!(dst.as_slice() == cv_dst.data_bytes().unwrap(), "{op}");

        $group.bench_function(BenchmarkId::new("kornia", $name(op)), |b| {
            b.iter(|| in_range(black_box(&src), &mut dst, &lower, &upper).unwrap())
        });
        $group.bench_function(BenchmarkId::new("opencv", $name(op)), |b| {
            b.iter(|| {
                core::in_range(black_box(&cv_src), &cv_lower, &cv_upper, &mut cv_dst).unwrap()
            })
        });
    }};
}

/// Set `RAYON_NUM_THREADS=1` so that kornia also uses one thread above
/// 1,048,576 values.
fn bench_fixed_levels(c: &mut Criterion) {
    core::set_num_threads(1).unwrap();
    core::set_use_opencl(false).unwrap();

    let mut group = c.benchmark_group("fixed_level");
    for (width, height) in [(640, 480), (1920, 1080)] {
        group.throughput(Throughput::Elements((width * height) as u64));
        bench_fixed_level!(group, u8, width, height);
        bench_fixed_level!(group, f32, width, height);
    }
    group.finish();
}

criterion_group!(benches, bench_adaptive_mean, bench_otsu, bench_fixed_levels);
criterion_main!(benches);
