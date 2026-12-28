use criterion::{criterion_group, criterion_main, Criterion};
use kornia_image::Image;
use kornia_imgproc::core::hconcat;
use std::hint::black_box;

/// Copy the same number of RGB pixels with two different split points.
fn bench_hconcat(c: &mut Criterion) {
    for (name, split) in [("equal", 640), ("unequal", 800)] {
        let left = Image::<u8, 3>::from_size_val([split, 720].into(), 1).unwrap();
        let right = Image::from_size_val([1280 - split, 720].into(), 2).unwrap();
        let mut dst = Image::from_size_val([1280, 720].into(), 0).unwrap();
        c.bench_function(&format!("hconcat/rgb_1280x720/{name}"), |b| {
            b.iter(|| hconcat(vec![&left, &right], black_box(&mut dst)).unwrap())
        });
    }
}

criterion_group!(benches, bench_hconcat);
criterion_main!(benches);
