use criterion::{criterion_group, criterion_main, Criterion};
use kornia_image::{Image, ImageSize};
use kornia_io::{
    jpeg::read_image_jpeg_rgb8,
    jpegturbo::{read_image_jpegturbo_rgb8, JpegTurboDecoder, JpegTurboEncoder},
};

fn bench_read_jpeg(c: &mut Criterion) {
    let mut group = c.benchmark_group("JpegReader");

    let img_path = "../../tests/data/dog.jpeg";

    // NOTE: this is the fastest method
    group.bench_function("jpegturbo", |b| {
        b.iter(|| std::hint::black_box(read_image_jpegturbo_rgb8(img_path)).unwrap())
    });

    group.bench_function("image_any", |b| {
        b.iter(|| std::hint::black_box(read_image_jpeg_rgb8(img_path)).unwrap())
    });

    group.finish();
}

/// One decoder reused for every call, from tiny images, where the fixed cost per call shows, to 1080p.
fn bench_jpegturbo_decoder(c: &mut Criterion) {
    let mut group = c.benchmark_group("JpegTurboDecoder");
    let decoder = JpegTurboDecoder::new().unwrap();

    for (width, height) in [(64, 48), (640, 480), (1920, 1080)] {
        let pixels = (0..width * height * 3)
            .map(|i| (i / 97 + i % 7 * 5) as u8)
            .collect();
        let image = Image::<u8, 3>::new(ImageSize { width, height }, pixels).unwrap();
        let jpeg = JpegTurboEncoder::new()
            .unwrap()
            .encode_rgb8(&image)
            .unwrap();
        let mut dst = image;

        group.bench_function(format!("read_header/{width}x{height}"), |b| {
            b.iter(|| std::hint::black_box(decoder.read_header(&jpeg)).unwrap())
        });
        group.bench_function(format!("decode_rgb8/{width}x{height}"), |b| {
            b.iter(|| std::hint::black_box(decoder.decode_rgb8(&jpeg)).unwrap())
        });
        group.bench_function(format!("decode_rgb8_into/{width}x{height}"), |b| {
            b.iter(|| decoder.decode_rgb8_into(&jpeg, &mut dst).unwrap())
        });
    }

    group.finish();
}

criterion_group!(benches, bench_read_jpeg, bench_jpegturbo_decoder);
criterion_main!(benches);
