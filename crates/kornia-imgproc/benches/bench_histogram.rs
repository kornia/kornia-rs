//! Benchmarks for `compute_histogram` and the thresholds built on it.
//!
//! Set `RAYON_NUM_THREADS=1` to measure one thread.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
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
            let (src_f32, mut dst_f32) = (src.cast::<f32>().unwrap(), dst.cast::<f32>().unwrap());
            group.bench_function(
                BenchmarkId::new(format!("threshold_binary_f32/{name}"), &size),
                |b| {
                    b.iter(|| {
                        threshold_binary(black_box(&src_f32), &mut dst_f32, 127.0, 255.0).unwrap()
                    })
                },
            );
            group.bench_function(
                BenchmarkId::new(format!("threshold_otsu/{name}"), &size),
                |b| b.iter(|| threshold_otsu(black_box(&src), &mut dst, 255).unwrap()),
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_histogram);
criterion_main!(benches);
