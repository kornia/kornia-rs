//! Compares `box_sum_u8` and `box_mean_u8` with an integral image and, with the
//! `opencv_bench` feature, OpenCV's `boxFilter`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kornia_image::Image;
use kornia_imgproc::filter::{box_mean_u8, box_sum_u8, integral_image_u8};
use kornia_imgproc::padding::{spatial_padding, Padding2D, PaddingMode};
use std::hint::black_box;

/// Box sums from the integral image of the padded source. `padded` and `table`
/// exceed `src` by the window side in both dimensions.
fn integral_sums(
    src: &Image<u8, 1>,
    dst: &mut Image<u32, 1>,
    padded: &mut Image<u8, 1>,
    table: &mut Image<u32, 1>,
) {
    let (width, stride) = (src.width(), padded.width());
    let side = stride - width;
    let padding = Padding2D {
        top: side / 2 + 1,
        bottom: side / 2,
        left: side / 2 + 1,
        right: side / 2,
    };
    spatial_padding(src, padded, padding, PaddingMode::Replicate, [0]).unwrap();
    integral_image_u8(padded, table).unwrap();
    let row = |y: usize| &table.as_slice()[y * stride..][..stride];
    for (y, out) in dst.as_slice_mut().chunks_exact_mut(width).enumerate() {
        let above = row(y).iter().zip(&row(y)[side..]);
        let below = row(y + side).iter().zip(&row(y + side)[side..]);
        for ((out, (a, b)), (c, d)) in out.iter_mut().zip(above).zip(below) {
            *out = d.wrapping_sub(*c).wrapping_sub(b.wrapping_sub(*a));
        }
    }
}

fn bench_box_sum(c: &mut Criterion) {
    for (width, height) in [(640, 480), (1920, 1080)] {
        let pixel = |i: u64| (i.wrapping_mul(0x9E37_79B1) >> 11) as u8;
        let pixels = (0..(width * height) as u64).map(pixel).collect();
        let src = Image::<u8, 1>::new([width, height].into(), pixels).unwrap();
        let mut sum = Image::from_size_val(src.size(), 0).unwrap();
        let mut mean = Image::from_size_val(src.size(), 0).unwrap();

        let mut group = c.benchmark_group(format!("box_sum_{width}x{height}"));
        group.throughput(Throughput::Elements((width * height) as u64));
        for side in [3, 5, 15, 31, 101] {
            let kernel = (side, side);
            box_sum_u8(&src, &mut sum, kernel).unwrap();
            box_mean_u8(&src, &mut mean, kernel).unwrap();

            let mut padded = Image::from_size_val([width + side, height + side].into(), 0).unwrap();
            let mut table = Image::from_size_val(padded.size(), 0).unwrap();
            let mut from_table = Image::from_size_val(src.size(), 0).unwrap();
            integral_sums(&src, &mut from_table, &mut padded, &mut table);
            assert!(from_table.as_slice() == sum.as_slice(), "side {side}");
            group.bench_function(BenchmarkId::new("integral_sum", side), |b| {
                b.iter(|| integral_sums(black_box(&src), &mut from_table, &mut padded, &mut table))
            });
            group.bench_function(BenchmarkId::new("sum", side), |b| {
                b.iter(|| box_sum_u8(black_box(&src), &mut sum, kernel).unwrap())
            });
            group.bench_function(BenchmarkId::new("mean", side), |b| {
                b.iter(|| box_mean_u8(black_box(&src), &mut mean, kernel).unwrap())
            });
            #[cfg(feature = "opencv_bench")]
            {
                use opencv::{core, imgproc, prelude::*};
                core::set_num_threads(1).unwrap();
                let flat = core::Mat::from_slice(src.as_slice()).unwrap();
                let cv_src = flat.reshape(1, height as i32).unwrap();
                let size = core::Size::new(side as i32, side as i32);
                let filter = |dst: &mut core::Mat, depth, normalize| {
                    let (src, anchor) = (black_box(&cv_src), core::Point::new(-1, -1));
                    let border = core::BORDER_REPLICATE;
                    imgproc::box_filter(src, dst, depth, size, anchor, normalize, border).unwrap()
                };
                let (mut cv_sum, mut cv_mean) = (core::Mat::default(), core::Mat::default());
                filter(&mut cv_sum, core::CV_32S, false);
                filter(&mut cv_mean, core::CV_8U, true);
                // The means can round differently close to a half.
                let cv_sums = cv_sum.data_typed::<i32>().unwrap();
                let mut sums = cv_sums.iter().zip(sum.as_slice());
                assert!(sums.all(|(&a, &b)| a as u32 == b), "side {side}");
                let cv_means = cv_mean.data_typed::<u8>().unwrap();
                let mut means = cv_means.iter().zip(mean.as_slice());
                assert!(means.all(|(&a, &b)| a.abs_diff(b) <= 1), "side {side}");
                group.bench_function(BenchmarkId::new("opencv_sum", side), |b| {
                    b.iter(|| filter(&mut cv_sum, core::CV_32S, false))
                });
                group.bench_function(BenchmarkId::new("opencv_mean", side), |b| {
                    b.iter(|| filter(&mut cv_mean, core::CV_8U, true))
                });
            }
        }
        // The smallest square window that needs `u64` sums.
        group.bench_function(BenchmarkId::new("mean", 4097), |b| {
            b.iter(|| box_mean_u8(black_box(&src), &mut mean, (4097, 4097)).unwrap())
        });
        group.finish();
    }
}

criterion_group!(benches, bench_box_sum);
criterion_main!(benches);
