use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;

use kornia_image::{Image, ImageError};
use kornia_imgproc::{
    interpolation::InterpolationMode,
    warp::{
        get_rotation_matrix2d, warp_affine, warp_affine_u8, warp_affine_u8_nearest,
        warp_perspective, warp_perspective_u8, warp_perspective_u8_nearest,
    },
};

/// A u8 RGB warp taking an `N`-element matrix, for the u8 arms.
type U8Warp<const N: usize> =
    fn(&Image<u8, 3>, &mut Image<u8, 3>, &[f32; N]) -> Result<(), ImageError>;

fn bench_warp_affine(c: &mut Criterion) {
    let mut group = c.benchmark_group("WarpAffine");

    for (width, height) in [(256, 224), (512, 448), (1024, 896)].iter() {
        group.throughput(criterion::Throughput::Elements((*width * *height) as u64));

        let parameter_string = format!("{width}x{height}");

        // input image
        let image_size = [*width, *height].into();
        let image = Image::<u8, 3>::new(image_size, vec![0u8; width * height * 3]).unwrap();
        let image_f32 = image.clone().cast::<f32>().unwrap();

        // output image
        let output = Image::<f32, 3>::from_size_val(image_size, 0.0).unwrap();
        let m = get_rotation_matrix2d((*width as f32 / 2.0, *height as f32 / 2.0), 45.0, 1.0);

        group.bench_with_input(
            BenchmarkId::new("ndarray_zip_par", &parameter_string),
            &(&image_f32, &output, m),
            |b, i| {
                let (src, mut dst, m) = (i.0.clone(), i.1.clone(), i.2);
                b.iter(|| {
                    warp_affine(
                        std::hint::black_box(&src),
                        std::hint::black_box(&mut dst),
                        std::hint::black_box(&m),
                        std::hint::black_box(InterpolationMode::Bilinear),
                    )
                })
            },
        );

        let mut dst_u8 = Image::<u8, 3>::from_size_val(image_size, 0).unwrap();
        let u8_arms: [(&str, U8Warp<6>); 2] = [
            ("u8_bilinear", warp_affine_u8),
            ("u8_nearest", warp_affine_u8_nearest),
        ];
        for (arm, warp) in u8_arms {
            group.bench_function(BenchmarkId::new(arm, &parameter_string), |b| {
                b.iter(|| warp(black_box(&image), black_box(&mut dst_u8), black_box(&m)))
            });
        }
    }
    group.finish();
}

fn bench_warp_perspective(c: &mut Criterion) {
    let mut group = c.benchmark_group("WarpPerspective");

    for (width, height) in [(256, 224), (512, 448), (1024, 896)].iter() {
        group.throughput(criterion::Throughput::Elements((*width * *height) as u64));

        let parameter_string = format!("{width}x{height}");

        // input image
        let image_size = [*width, *height].into();
        let image = Image::<u8, 3>::new(image_size, vec![0u8; width * height * 3]).unwrap();
        let image_f32 = image.clone().cast::<f32>().unwrap();

        // output image
        let output = Image::<f32, 3>::from_size_val(image_size, 0.0).unwrap();
        let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

        group.bench_with_input(
            BenchmarkId::new("ndarray_zip_par", &parameter_string),
            &(&image_f32, &output, m),
            |b, i| {
                let (src, mut dst, m) = (i.0.clone(), i.1.clone(), i.2);
                b.iter(|| {
                    warp_perspective(
                        std::hint::black_box(&src),
                        std::hint::black_box(&mut dst),
                        std::hint::black_box(&m),
                        std::hint::black_box(InterpolationMode::Bilinear),
                    )
                })
            },
        );

        let mut dst_u8 = Image::<u8, 3>::from_size_val(image_size, 0).unwrap();
        let u8_arms: [(&str, U8Warp<9>); 2] = [
            ("u8_bilinear", warp_perspective_u8),
            ("u8_nearest", warp_perspective_u8_nearest),
        ];
        for (arm, warp) in u8_arms {
            group.bench_function(BenchmarkId::new(arm, &parameter_string), |b| {
                b.iter(|| warp(black_box(&image), black_box(&mut dst_u8), black_box(&m)))
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_warp_affine, bench_warp_perspective);
criterion_main!(benches);
