use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use kornia_image::Image;
use kornia_imgproc::padding::{spatial_padding, Padding2D, PaddingMode};
use std::hint::black_box;

fn bench_padding(c: &mut Criterion) {
    let mut group = c.benchmark_group("spatial_padding");
    for (width, height, x, y) in [(2, 1024, 511, 0), (1920, 1080, 16, 16)] {
        let src = Image::<u8, 1>::new(
            [width, height].into(),
            (0..width * height).map(|i| i as u8).collect(),
        )
        .unwrap();
        let mut dst = Image::from_size_val([width + 2 * x, height + 2 * y].into(), 0).unwrap();
        for mode in [PaddingMode::Reflect, PaddingMode::Reflect101] {
            let id = BenchmarkId::new(format!("{mode:?}"), format!("{width}x{height}"));
            group.bench_function(id, |b| {
                b.iter(|| {
                    let padding = Padding2D {
                        left: x,
                        right: x,
                        top: y,
                        bottom: y,
                    };
                    spatial_padding(black_box(&src), black_box(&mut dst), padding, mode, [0])
                        .unwrap();
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_padding);
criterion_main!(benches);
