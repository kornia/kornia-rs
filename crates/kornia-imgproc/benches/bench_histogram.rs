//! Benchmarks for `compute_histogram` and the thresholds built on it.
//!
//! `imageproc_otsu` runs the same steps with the imageproc crate, which uses one
//! thread. Set `RAYON_NUM_THREADS=1` to measure one thread.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use image::{GrayImage, ImageBuffer};
use imageproc::contrast::{otsu_level, threshold_mut, ThresholdType};
use kornia_image::Image;
use kornia_imgproc::histogram::compute_histogram;
use kornia_imgproc::threshold::{threshold_binary, threshold_otsu};
use std::hint::black_box;

fn bench_histogram(c: &mut Criterion) {
    let mut group = c.benchmark_group("histogram");

    for (width, height) in [(640, 480), (1920, 1080), (3840, 2160)] {
        let size = format!("{width}x{height}");
        group.throughput(Throughput::Elements((width * height) as u64));

        // `mixed` changes level at every pixel. `constant` updates one counter
        // for every pixel, the worst case for a store followed by a load.
        let mixed: Vec<u8> = (0..width * height)
            .map(|i| ((i * 73 + i / width * 11) % 256) as u8)
            .collect();
        let inputs = [("mixed", mixed), ("constant", vec![77; width * height])];
        for (name, data) in inputs {
            let gray: GrayImage =
                ImageBuffer::from_raw(width as u32, height as u32, data.clone()).unwrap();
            let src = Image::<u8, 1>::new([width, height].into(), data).unwrap();
            for num_bins in [256, 64] {
                let mut hist = vec![0; num_bins];
                group.bench_function(
                    BenchmarkId::new(format!("compute_{num_bins}/{name}"), &size),
                    |b| {
                        b.iter(|| {
                            hist.fill(0);
                            compute_histogram(black_box(&src), &mut hist, num_bins).unwrap();
                            black_box(&hist);
                        })
                    },
                );
            }

            let mut dst = Image::from_size_val(src.size(), 0).unwrap();
            group.bench_function(
                BenchmarkId::new(format!("threshold_binary/{name}"), &size),
                |b| b.iter(|| threshold_binary(black_box(&src), &mut dst, 127, 255).unwrap()),
            );
            group.bench_function(
                BenchmarkId::new(format!("threshold_otsu/{name}"), &size),
                |b| b.iter(|| threshold_otsu(black_box(&src), &mut dst, 255).unwrap()),
            );

            // Preallocated output, as for `threshold_otsu`.
            let mut binary = gray.clone();
            // Both must select the same pixels, or the timings do not compare.
            // A constant image has no split, so its result is a convention.
            if name == "mixed" {
                threshold_otsu(&src, &mut dst, 255).unwrap();
                threshold_mut(&mut binary, otsu_level(&gray), ThresholdType::Binary);
                assert!(dst.as_slice() == binary.as_raw().as_slice());
            }
            group.bench_function(
                BenchmarkId::new(format!("imageproc_otsu/{name}"), &size),
                |b| {
                    b.iter(|| {
                        let level = otsu_level(black_box(&gray));
                        binary.copy_from_slice(&gray);
                        threshold_mut(&mut binary, level, ThresholdType::Binary);
                    })
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_histogram);
criterion_main!(benches);
