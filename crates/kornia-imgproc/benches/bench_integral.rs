use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use kornia_image::{Image, ImageSize};
use kornia_imgproc::filter::integral_image_u8;

/// Deterministic pseudo-random bytes.
fn pattern(n: usize) -> Vec<u8> {
    (0..n as u64)
        .map(|i| (i.wrapping_mul(0x9E37_79B1) >> 11) as u8)
        .collect()
}

fn bench_channels<const C: usize>(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("integral_image_u8/{C}ch"));
    for (width, height) in [(1920usize, 1080usize), (3840, 2160)] {
        let size = ImageSize { width, height };
        let src = Image::<u8, C>::new(size, pattern(width * height * C)).unwrap();
        let mut dst = Image::<u32, C>::from_size_val(size, 0).unwrap();
        group.throughput(Throughput::Elements((width * height) as u64));
        group.bench_function(
            BenchmarkId::from_parameter(format!("{width}x{height}")),
            |b| {
                b.iter(|| {
                    integral_image_u8(std::hint::black_box(&src), &mut dst).unwrap();
                    std::hint::black_box(dst.as_slice());
                })
            },
        );
    }
    group.finish();
}

fn bench_integral(c: &mut Criterion) {
    bench_channels::<1>(c);
    bench_channels::<3>(c);
}

criterion_group!(benches, bench_integral);
criterion_main!(benches);
