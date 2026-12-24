use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kornia_image::Image;
use kornia_imgproc::threshold::{threshold_otsu, AdaptiveThresholdMean};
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

criterion_group!(benches, bench_adaptive_mean, bench_otsu);
criterion_main!(benches);
