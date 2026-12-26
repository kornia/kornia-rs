use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

use kornia_image::{Image, ImageError};
use kornia_imgproc::metrics;

fn bench_metric(
    c: &mut Criterion,
    group_name: &str,
    function_name: &str,
    metric: impl Fn(&Image<f32, 3>, &Image<f32, 3>) -> Result<f32, ImageError>,
) {
    let mut group = c.benchmark_group(group_name);

    for (width, height) in [
        (256, 224),
        (512, 448),
        (640, 480),
        (1024, 896),
        (3840, 2160),
    ]
    .iter()
    {
        group.throughput(criterion::Throughput::Elements((*width * *height) as u64));

        let parameter_string = format!("{width}x{height}");

        // input image
        let image_size = [*width, *height].into();
        let image = Image::<u8, 3>::new(image_size, vec![0u8; width * height * 3]).unwrap();
        let image_f32 = image.cast::<f32>().unwrap();

        group.bench_with_input(
            BenchmarkId::new(function_name, &parameter_string),
            &image_f32,
            |b, i| b.iter(|| metric(std::hint::black_box(i), std::hint::black_box(i))),
        );
    }
    group.finish();
}

fn bench_mse(c: &mut Criterion) {
    bench_metric(c, "mse", "mse_map", metrics::mse);
}

fn bench_l1_loss(c: &mut Criterion) {
    bench_metric(c, "l1_loss", "l1_loss", metrics::l1_loss);
}

fn bench_huber(c: &mut Criterion) {
    bench_metric(c, "huber", "huber", |image1, image2| {
        metrics::huber(image1, image2, std::hint::black_box(1.0))
    });
}

criterion_group!(benches, bench_mse, bench_l1_loss, bench_huber);
criterion_main!(benches);
