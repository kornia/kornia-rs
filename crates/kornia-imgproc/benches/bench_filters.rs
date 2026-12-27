use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

use kornia_image::{Image, ImageError};
use kornia_imgproc::filter::{
    box_blur_fast, gaussian_blur, kernels, scharr, separable_filter, sobel,
};

use image::RgbImage;
use imageproc::filter::gaussian_blur_f32;

fn gaussian_blur_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    kernel_size: usize,
    sigma: f32,
) -> Result<(), ImageError> {
    let kernel_x = kernels::gaussian_kernel_1d(kernel_size, sigma);
    let kernel_y = kernels::gaussian_kernel_1d(kernel_size, sigma);
    separable_filter(src, dst, &kernel_x, &kernel_y)
}

fn bench_filters(c: &mut Criterion) {
    let mut group = c.benchmark_group("Gaussian Blur");

    for (width, height) in [(256, 224), (512, 448), (1024, 896)].iter() {
        for kernel_size in [3, 5, 7, 9, 11, 17].iter() {
            group.throughput(criterion::Throughput::Elements(
                (*width * *height * *kernel_size) as u64,
            ));

            let parameter_string = format!("{width}x{height}x{kernel_size}");

            // input image
            let image_data = vec![0f32; width * height * 3];
            let image_size = [*width, *height].into();

            let image_f32 = Image::<_, 3>::new(image_size, image_data).unwrap();
            let image_u8 = image_f32.cast::<u8>().unwrap();

            // output image
            let output_f32 = Image::<_, 3>::from_size_val(image_size, 0.0).unwrap();
            let output_u8 = output_f32.cast::<u8>().unwrap();

            group.bench_with_input(
                BenchmarkId::new("gaussian_blur_native_f32", &parameter_string),
                &(&image_f32, &output_f32),
                |b, i| {
                    let (src, mut dst) = (i.0, i.1.clone());
                    b.iter(|| {
                        std::hint::black_box(gaussian_blur(
                            src,
                            &mut dst,
                            (*kernel_size, *kernel_size),
                            (1.5, 1.5),
                        ))
                    })
                },
            );

            group.bench_with_input(
                BenchmarkId::new("gaussian_blur_native_u8", &parameter_string),
                &(&image_u8, &output_u8),
                |b, i| {
                    let (src, mut dst) = (i.0, i.1.clone());
                    b.iter(|| {
                        std::hint::black_box(gaussian_blur_u8(src, &mut dst, *kernel_size, 1.5))
                    })
                },
            );

            group.bench_with_input(
                BenchmarkId::new("gaussian_blur_imageproc", &parameter_string),
                &image_f32,
                |b, i| {
                    let rgb_image = RgbImage::new(i.cols() as u32, i.rows() as u32);
                    let sigma = (*kernel_size as f32) / 2.0;
                    b.iter(|| std::hint::black_box(gaussian_blur_f32(&rgb_image, sigma)))
                },
            );

            group.bench_with_input(
                BenchmarkId::new("box_blur_fast", &parameter_string),
                &(&image_f32, &output_f32),
                |b, i| {
                    let (src, mut dst) = (i.0, i.1.clone());
                    b.iter(|| std::hint::black_box(box_blur_fast(src, &mut dst, (1.5, 1.5))))
                },
            );
        }
    }

    group.finish();
}

/// The library's `gaussian_blur_u8` with a 3x3 kernel over a range of sigmas
/// (0.85 is the binomial's `[64, 128, 64]`; which of the others take the
/// binomial depends on the revision), with a 7x7 kernel, and with 5x5 and
/// 9x9 kernels (the striped general path on x86-64), at 1080p, at
/// 256x192 (gray and RGB, either side of the 3x3 serial cutoff) and on a
/// 64x48 frame (where spreading the work over threads costs more than the
/// blur). Only API that predates these changes, so the same file builds on
/// older revisions for a before/after.
fn bench_gaussian_blur_u8_lib(c: &mut Criterion) {
    use kornia_image::ImageSize;
    let mut group = c.benchmark_group("gaussian_blur_u8_lib");
    let size = ImageSize {
        width: 1920,
        height: 1080,
    };
    let n = size.width * size.height;
    let gray = Image::<u8, 1>::new(size, (0..n).map(|i| (i * 31 % 251) as u8).collect()).unwrap();
    let rgb =
        Image::<u8, 3>::new(size, (0..3 * n).map(|i| (i * 31 % 251) as u8).collect()).unwrap();
    let small_size = ImageSize {
        width: 64,
        height: 48,
    };
    let small = Image::<u8, 1>::new(
        small_size,
        (0..64 * 48).map(|i| (i * 31 % 251) as u8).collect(),
    )
    .unwrap();
    // Near the 3x3 serial cutoff: gray below it, RGB above it.
    let mid_size = ImageSize {
        width: 256,
        height: 192,
    };
    let mid_n = mid_size.width * mid_size.height;
    let mid_gray =
        Image::<u8, 1>::new(mid_size, (0..mid_n).map(|i| (i * 31 % 251) as u8).collect()).unwrap();
    let mid_rgb = Image::<u8, 3>::new(
        mid_size,
        (0..3 * mid_n).map(|i| (i * 31 % 251) as u8).collect(),
    )
    .unwrap();
    for (k, sigma) in [
        (3usize, 0.85f32),
        (3, 0.6),
        (3, 1.0),
        (3, 1.2),
        (3, 2.0),
        (7, 1.5),
        (5, 1.0),
        (9, 2.0),
    ] {
        let id = format!("k{k}_sigma{sigma}");
        let mut dst = Image::<u8, 1>::from_size_val(size, 0).unwrap();
        group.bench_function(BenchmarkId::new("gray_1080p", &id), |b| {
            b.iter(|| {
                kornia_imgproc::filter::gaussian_blur_u8(
                    std::hint::black_box(&gray),
                    &mut dst,
                    (k, k),
                    (sigma, sigma),
                )
                .unwrap()
            })
        });
        let mut mid_gray_dst = Image::<u8, 1>::from_size_val(mid_size, 0).unwrap();
        group.bench_function(BenchmarkId::new("gray_256x192", &id), |b| {
            b.iter(|| {
                kornia_imgproc::filter::gaussian_blur_u8(
                    std::hint::black_box(&mid_gray),
                    &mut mid_gray_dst,
                    (k, k),
                    (sigma, sigma),
                )
                .unwrap()
            })
        });
        let mut mid_rgb_dst = Image::<u8, 3>::from_size_val(mid_size, 0).unwrap();
        group.bench_function(BenchmarkId::new("rgb_256x192", &id), |b| {
            b.iter(|| {
                kornia_imgproc::filter::gaussian_blur_u8(
                    std::hint::black_box(&mid_rgb),
                    &mut mid_rgb_dst,
                    (k, k),
                    (sigma, sigma),
                )
                .unwrap()
            })
        });
        let mut small_dst = Image::<u8, 1>::from_size_val(small.size(), 0).unwrap();
        group.bench_function(BenchmarkId::new("gray_64x48", &id), |b| {
            b.iter(|| {
                kornia_imgproc::filter::gaussian_blur_u8(
                    std::hint::black_box(&small),
                    &mut small_dst,
                    (k, k),
                    (sigma, sigma),
                )
                .unwrap()
            })
        });
        let mut dst3 = Image::<u8, 3>::from_size_val(size, 0).unwrap();
        group.bench_function(BenchmarkId::new("rgb_1080p", &id), |b| {
            b.iter(|| {
                kornia_imgproc::filter::gaussian_blur_u8(
                    std::hint::black_box(&rgb),
                    &mut dst3,
                    (k, k),
                    (sigma, sigma),
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

/// `sobel` (both kernel sizes) and `scharr` on a 1080p frame with varied
/// content, gray and RGB. Only API that predates the fused kernel, for a
/// before/after.
fn bench_sobel(c: &mut Criterion) {
    if let Err(e) = sobel_cases(c) {
        eprintln!("sobel_f32 and scharr_f32 skipped: {e}");
    }
}

fn sobel_cases(c: &mut Criterion) -> Result<(), ImageError> {
    let mut group = c.benchmark_group("sobel_f32");
    let size = [1920, 1080].into();
    let values = |n| {
        (0..=254u8)
            .cycle()
            .step_by(37)
            .map(f32::from)
            .take(n)
            .collect()
    };
    let gray = Image::<f32, 1>::new(size, values(1920 * 1080))?;
    let rgb = Image::<f32, 3>::new(size, values(1920 * 1080 * 3))?;
    for k in [3, 5] {
        let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
        group.bench_function(BenchmarkId::new("gray_1080p", k), |b| {
            b.iter(|| {
                std::hint::black_box(sobel(
                    std::hint::black_box(&gray),
                    &mut dst,
                    std::hint::black_box(k),
                ))
            })
        });
        let mut dst = Image::<f32, 3>::from_size_val(size, 0.0)?;
        group.bench_function(BenchmarkId::new("rgb_1080p", k), |b| {
            b.iter(|| {
                std::hint::black_box(sobel(
                    std::hint::black_box(&rgb),
                    &mut dst,
                    std::hint::black_box(k),
                ))
            })
        });
    }
    group.finish();

    let mut group = c.benchmark_group("scharr_f32");
    let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
    group.bench_function("gray_1080p", |b| {
        b.iter(|| {
            std::hint::black_box(scharr(
                std::hint::black_box(&gray),
                &mut dst,
                std::hint::black_box(3),
            ))
        })
    });
    let mut dst = Image::<f32, 3>::from_size_val(size, 0.0)?;
    group.bench_function("rgb_1080p", |b| {
        b.iter(|| {
            std::hint::black_box(scharr(
                std::hint::black_box(&rgb),
                &mut dst,
                std::hint::black_box(3),
            ))
        })
    });
    group.finish();
    Ok(())
}

/// Public f32 filter latency with preallocated images and asymmetric taps.
/// The CUDA arm includes stream synchronization, with image transfers outside timing.
fn bench_separable_filter(c: &mut Criterion) {
    use std::hint::black_box;

    let mut group = c.benchmark_group("separable_filter_f32");
    let (w, h) = (640, 480);
    let data = (0..w * h * 3).map(|i| (i % 251) as f32 / 251.0).collect();
    let src = Image::<f32, 3>::new([w, h].into(), data).unwrap();
    let mut dst = Image::from_size_val(src.size(), 0.0).unwrap();
    let taps: Vec<_> = (0..33).map(|i| (i as f32 - 11.0) / 37.0).collect();
    group.throughput(criterion::Throughput::Elements((w * h) as u64));

    for (kx, ky) in [(3, 5), (32, 33), (33, 32)] {
        let id = format!("rgb_{w}x{h}_{kx}x{ky}");
        let (x, y) = (&taps[..kx], &taps[..ky]);
        group.bench_function(BenchmarkId::new("cpu", &id), |b| {
            b.iter(|| separable_filter(black_box(&src), black_box(&mut dst), x, y).unwrap())
        });

        #[cfg(feature = "cuda")]
        {
            let ctx = cudarc::driver::CudaContext::new(0).unwrap();
            let stream = ctx.new_stream().unwrap();
            let device = src.to_cuda(&stream).unwrap();
            let mut out = Image::zeros_cuda(src.size(), &stream).unwrap();
            // Warm the tap cache and check the result even if Criterion filtered out the CPU arm.
            separable_filter(&src, &mut dst, x, y).unwrap();
            separable_filter(&device, &mut out, x, y).unwrap();
            let actual = out.to_host_owned().unwrap();
            assert!(actual
                .as_slice()
                .iter()
                .zip(dst.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            group.bench_function(BenchmarkId::new("cuda", &id), |b| {
                b.iter(|| {
                    separable_filter(black_box(&device), black_box(&mut out), x, y).unwrap();
                    stream.synchronize().unwrap();
                })
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_filters,
    bench_gaussian_blur_u8_lib,
    bench_sobel,
    bench_separable_filter
);
criterion_main!(benches);
