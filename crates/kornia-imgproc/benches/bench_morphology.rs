use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

use kornia_image::{Image, ImageError};
use kornia_imgproc::morphology::{close, dilate, erode, open, Kernel, KernelShape};
use kornia_imgproc::padding::PaddingMode;

fn bench_morphology(c: &mut Criterion) {
    let mut group = c.benchmark_group("Morphology");

    for (width, height) in [(256, 224), (512, 448), (1024, 896)].iter() {
        for kernel_size in [3, 5, 7].iter() {
            let parameter_string = format!("{width}x{height}_k{kernel_size}");
            let image_size = [*width, *height].into();

            let image = Image::<u8, 1>::from_size_val(image_size, 128).unwrap();
            let dst = Image::<u8, 1>::from_size_val(image_size, 0).unwrap();

            let kernel = Kernel::new(KernelShape::Box { size: *kernel_size });

            group.bench_with_input(
                BenchmarkId::new("dilate", &parameter_string),
                &(&image, &dst),
                |b, i| {
                    let (src, mut out) = (i.0, i.1.clone());
                    b.iter(|| {
                        std::hint::black_box(dilate(
                            src,
                            &mut out,
                            &kernel,
                            PaddingMode::Reflect101,
                            [0],
                        ))
                    })
                },
            );

            group.bench_with_input(
                BenchmarkId::new("erode", &parameter_string),
                &(&image, &dst),
                |b, i| {
                    let (src, mut out) = (i.0, i.1.clone());
                    b.iter(|| {
                        std::hint::black_box(erode(
                            src,
                            &mut out,
                            &kernel,
                            PaddingMode::Reflect101,
                            [0],
                        ))
                    })
                },
            );

            group.bench_with_input(
                BenchmarkId::new("open", &parameter_string),
                &(&image, &dst),
                |b, i| {
                    let (src, mut out) = (i.0, i.1.clone());
                    b.iter(|| {
                        std::hint::black_box(open(
                            src,
                            &mut out,
                            &kernel,
                            PaddingMode::Reflect101,
                            [0],
                        ))
                    })
                },
            );

            group.bench_with_input(
                BenchmarkId::new("close", &parameter_string),
                &(&image, &dst),
                |b, i| {
                    let (src, mut out) = (i.0, i.1.clone());
                    b.iter(|| {
                        std::hint::black_box(close(
                            src,
                            &mut out,
                            &kernel,
                            PaddingMode::Reflect101,
                            [0],
                        ))
                    })
                },
            );
        }
    }

    group.finish();
}

/// `dilate` and `erode` with box kernels on a 1080p `u8` frame with varied
/// content, gray and RGB. Only API that exists on main, for a before/after.
fn bench_morphology_box_1080p(c: &mut Criterion) {
    if let Err(e) = box_1080p_cases(c) {
        eprintln!("morphology_box_1080p skipped: {e}");
    }
}

fn box_1080p_cases(c: &mut Criterion) -> Result<(), ImageError> {
    let mut group = c.benchmark_group("morphology_box_1080p");
    let size = [1920, 1080].into();
    let values = |n| (0..=254u8).cycle().step_by(37).take(n).collect();
    let gray = Image::<u8, 1>::new(size, values(1920 * 1080))?;
    let rgb = Image::<u8, 3>::new(size, values(1920 * 1080 * 3))?;
    let mut gray_dst = Image::<u8, 1>::from_size_val(size, 0)?;
    let mut rgb_dst = Image::<u8, 3>::from_size_val(size, 0)?;
    for k in [3, 5] {
        let kernel = Kernel::new(KernelShape::Box { size: k });
        group.bench_function(BenchmarkId::new("dilate_gray", k), |b| {
            b.iter(|| {
                std::hint::black_box(dilate(
                    std::hint::black_box(&gray),
                    &mut gray_dst,
                    &kernel,
                    PaddingMode::Reflect101,
                    [0],
                ))
            })
        });
        group.bench_function(BenchmarkId::new("erode_gray", k), |b| {
            b.iter(|| {
                std::hint::black_box(erode(
                    std::hint::black_box(&gray),
                    &mut gray_dst,
                    &kernel,
                    PaddingMode::Reflect101,
                    [0],
                ))
            })
        });
        group.bench_function(BenchmarkId::new("dilate_rgb", k), |b| {
            b.iter(|| {
                std::hint::black_box(dilate(
                    std::hint::black_box(&rgb),
                    &mut rgb_dst,
                    &kernel,
                    PaddingMode::Reflect101,
                    [0; 3],
                ))
            })
        });
    }
    group.finish();
    Ok(())
}

criterion_group!(benches, bench_morphology, bench_morphology_box_1080p);
criterion_main!(benches);
