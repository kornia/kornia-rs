//! Distributed textures with known translations and useful tracks at every scale.
//! The fixtures model successful tracking under a shared translation. Lost tracks,
//! divergence, and iteration-limit exits require separate workloads.
//!
//! The optional OpenCV cases time the image-to-tracks API. Cached timings
//! reuse already-built image pyramids and gradients in the Kornia cases.
//! The f32 tracker-frame timing is a tracker's steady state: rebuild the new
//! frame's pyramid in place, compute its gradients for the next call, and
//! track from the previous frame's kept pyramid.
//! The level-0 border case times sampling across the top and bottom edges.
//! Translation runs parallel to those edges to keep the current clamped samples
//! consistent across frames. Border-mode accuracy needs motion across an edge.
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::optical_flow_pyr_lk::{
    build_lk_precomputed, build_lk_pyramid, calc_optical_flow_pyr_lk,
    calc_optical_flow_pyr_lk_forward_backward, calc_optical_flow_pyr_lk_u8,
    calc_optical_flow_pyr_lk_with_precomputed, calc_optical_flow_pyr_lk_with_pyramids, BorderMode,
    LkPyramidU8, PyrLKParams, PyrLKPrecomputed,
};
use std::hint::black_box;

#[cfg(feature = "opencv_bench")]
use opencv::{core, prelude::*, video};

type GrayImage = Image<f32, 1>;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    dims: [usize; 2],
    count: usize,
    level: usize,
    border: bool,
    shift: [f32; 2],
}

const SUBPIXEL: [f32; 2] = [0.375, -0.625];
const CASES: [Case; 4] = [
    Case {
        name: "vga_integer",
        dims: [640, 480],
        count: 200,
        level: 3,
        border: false,
        shift: [5.0, -3.0],
    },
    Case {
        name: "vga_subpixel",
        dims: [640, 480],
        count: 200,
        level: 3,
        border: false,
        shift: SUBPIXEL,
    },
    Case {
        name: "hd_subpixel",
        dims: [1920, 1080],
        count: 800,
        level: 3,
        border: false,
        shift: SUBPIXEL,
    },
    Case {
        name: "vga_border_parallel",
        dims: [640, 480],
        count: 200,
        level: 0,
        border: true,
        shift: [2.0, 0.0],
    },
];

/// Sample and quantize a continuous texture shifted by the given pixel displacement.
fn texture([width, height]: [usize; 2], [dx, dy]: [f32; 2]) -> Image<u8, 1> {
    let pixels = (0..height)
        .flat_map(|row| {
            (0..width).map(move |col| {
                let x = col as f64 - f64::from(dx);
                let y = row as f64 - f64::from(dy);
                let value = 0.5
                    + 0.12 * (0.21 * x + 0.06 * y + 0.3).sin()
                    + 0.13 * (-0.07 * x + 0.19 * y + 1.2).sin()
                    + 0.10 * (0.072 * x + 0.017 * y + 2.0).sin()
                    + 0.08 * (0.012 * x - 0.088 * y + 2.1).sin()
                    + 0.047 * (0.22 * x - 0.18 * y + 1.1).sin();
                ((value as f32) * 255.0).round() as u8
            })
        })
        .collect();
    Image::new(ImageSize { width, height }, pixels).expect("valid fixture dimensions")
}

/// Scale byte intensities to [0, 1] for the f32 benchmark inputs.
fn normalized(image: &Image<u8, 1>) -> GrayImage {
    image
        .map(|&value| f32::from(value) / 255.0)
        .expect("valid normalized image")
}

/// Place points on an interior grid with coarse-level clearance or near the horizontal borders.
fn feature_points(case: Case) -> Vec<[f32; 2]> {
    if case.border {
        let [w, h] = case.dims.map(|v| v as f32);
        let pairs = case.count / 2;
        return (0..pairs)
            .flat_map(|i| {
                let x = 24.0 + (i as f32 + 0.5) * (w - 48.0) / pairs as f32;
                [[x, 4.0], [x, h - 5.0]]
            })
            .collect();
    }

    let margin = (12 * (1 << case.level)) as f32 + case.shift[0].abs().max(case.shift[1].abs());
    let [w, h] = case.dims.map(|d| d as f32 - 2.0 * margin);
    let cols = ((case.count as f32 * w / h).sqrt().ceil() as usize).max(1);
    let rows = case.count.div_ceil(cols);
    (0..case.count)
        .map(|i| {
            let row = i / cols;
            let count = cols.min(case.count - row * cols);
            [
                margin + (i % cols) as f32 * (w / count as f32) + w / (2 * count) as f32,
                margin + (row as f32 + 0.5) * h / rows as f32,
            ]
        })
        .collect()
}

/// Check point counts and require at least 95% of inputs to track within 0.1 px of ground truth.
fn check_tracks(
    case: Case,
    backend: &str,
    points: &[[f32; 2]],
    endpoints: &[[f32; 2]],
    status: &[u8],
) {
    assert_eq!(points.len(), case.count);
    assert_eq!(endpoints.len(), points.len());
    assert_eq!(status.len(), points.len());
    let retained = status.iter().filter(|&&s| s == 1).count();
    let accurate = points
        .iter()
        .zip(endpoints)
        .zip(status)
        .filter(|&((&[x, y], &[u, v]), &s)| {
            s == 1 && (u - x - case.shift[0]).hypot(v - y - case.shift[1]) <= 0.1
        })
        .count();
    eprintln!(
        "{} {backend}: {retained}/{} retained, {accurate} within 0.1 px",
        case.name,
        points.len()
    );
    assert!(
        accurate * 100 >= 95 * points.len(),
        "{} {backend}: unusable workload",
        case.name
    );
}

/// Validate fixtures and time preparation, cached tracking, and end-to-end tracking separately.
fn bench_optical_flow(c: &mut Criterion) {
    #[cfg(feature = "opencv_bench")]
    core::set_num_threads(rayon::current_num_threads() as i32).expect("OpenCV thread count");
    let mut group = c.benchmark_group("OpticalFlowPyrLK");
    for case in CASES {
        let points = feature_points(case);
        let (u1, u2) = (texture(case.dims, [0.0; 2]), texture(case.dims, case.shift));
        let (f1, f2) = (normalized(&u1), normalized(&u2));
        let fixed_params = PyrLKParams {
            max_level: case.level,
            ..Default::default()
        };
        // Approximate eigenvalue scaling for normalized, unscaled-image f32
        // Scharr vs u8 Scharr with the fixed-point tensor scaled by 2^-20.
        // The unscaled default threshold would reject a few tracks in the f32 fixtures.
        const FIXED_TO_FLOAT_EIGEN_SCALE: f32 = (32.0 * 255.0) * (32.0 * 255.0) / 1_048_576.0;
        let float_params = PyrLKParams {
            min_eigen_threshold: fixed_params.min_eigen_threshold / FIXED_TO_FLOAT_EIGEN_SCALE,
            ..fixed_params.clone()
        };
        let build_float = || build_lk_precomputed(&f1, &f2, case.level).expect("f32 pyramid");
        let build_fixed = || {
            let make = |image, grads| {
                LkPyramidU8::new(image, fixed_params.win_size, case.level, grads)
                    .expect("u8 pyramid")
            };
            (make(&u1, true), make(&u2, false))
        };
        let solve_float = |precomputed: &PyrLKPrecomputed,
                           points: &[[f32; 2]],
                           params: &PyrLKParams| {
            calc_optical_flow_pyr_lk_with_precomputed(precomputed, black_box(points), None, params)
                .expect("f32 cached LK")
        };
        let solve_fixed = |(prev, next): &(LkPyramidU8, LkPyramidU8)| {
            calc_optical_flow_pyr_lk_u8(prev, next, black_box(&points), None, &fixed_params)
                .expect("u8 cached LK")
        };
        let (f, u) = (build_float(), build_fixed());
        let u_out = solve_fixed(&u);
        check_tracks(case, "u8", &points, &u_out.next_pts, &u_out.status);

        group.throughput(Throughput::Elements(points.len() as u64));
        // Keep the original benchmark IDs for Clamp baselines.
        for (name, mode) in [
            ("f32", BorderMode::Clamp),
            ("f32_reflect101", BorderMode::Reflect101),
        ] {
            let params = PyrLKParams {
                border_mode: mode,
                ..float_params.clone()
            };
            let out = solve_float(&f, &points, &params);
            check_tracks(case, name, &points, &out.next_pts, &out.status);
            group.bench_function(
                BenchmarkId::new(format!("{name}_end_to_end"), case.name),
                |b| {
                    b.iter(|| {
                        black_box(
                            calc_optical_flow_pyr_lk(&f1, &f2, black_box(&points), None, &params)
                                .expect("f32 LK"),
                        )
                    })
                },
            );
            group.bench_function(BenchmarkId::new(format!("{name}_cached"), case.name), |b| {
                b.iter(|| black_box(solve_float(&f, &points, &params)))
            });
        }
        let mut prev = build_lk_pyramid(&f1, case.level).expect("f32 prev pyramid");
        prev.compute_gradients().expect("f32 prev gradients");
        let mut spare = build_lk_pyramid(&f2, case.level).expect("f32 spare pyramid");
        spare.compute_gradients().expect("f32 spare gradients");
        let forward = || {
            calc_optical_flow_pyr_lk_with_pyramids(
                &prev,
                &spare,
                black_box(&points),
                None,
                &float_params,
            )
            .expect("f32 tracker LK")
        };
        let both = || {
            calc_optical_flow_pyr_lk_forward_backward(
                &prev,
                &spare,
                black_box(&points),
                &float_params,
            )
            .expect("f32 forward-backward LK")
        };
        let t_out = forward();
        check_tracks(case, "f32 tracker", &points, &t_out.next_pts, &t_out.status);
        let consistent = both()
            .round_trip_error
            .iter()
            .filter(|&&e| e <= 0.1)
            .count();
        assert!(
            consistent * 100 >= 95 * points.len(),
            "{}: {consistent} consistent tracks",
            case.name
        );
        group.bench_function(BenchmarkId::new("f32_forward", case.name), |b| {
            b.iter(forward)
        });
        group.bench_function(BenchmarkId::new("f32_forward_backward", case.name), |b| {
            b.iter(both)
        });
        group.bench_function(BenchmarkId::new("f32_tracker_frame", case.name), |b| {
            b.iter(|| {
                spare.rebuild(&f2, case.level).expect("f32 rebuild");
                spare.compute_gradients().expect("f32 gradients");
                black_box(
                    calc_optical_flow_pyr_lk_with_pyramids(
                        &prev,
                        &spare,
                        black_box(&points),
                        None,
                        &float_params,
                    )
                    .expect("f32 tracker LK"),
                )
            })
        });
        group.bench_function(BenchmarkId::new("u8_end_to_end", case.name), |b| {
            b.iter(|| black_box(solve_fixed(&build_fixed())))
        });
        group.bench_function(BenchmarkId::new("u8_cached", case.name), |b| {
            b.iter(|| black_box(solve_fixed(&u)))
        });
        // Preparation does not visit feature points, so report time per pair.
        group.throughput(Throughput::Elements(1));
        group.bench_function(BenchmarkId::new("f32_prepare_pair", case.name), |b| {
            b.iter(|| black_box(build_float()))
        });
        group.bench_function(BenchmarkId::new("u8_prepare_pair", case.name), |b| {
            b.iter(|| black_box(build_fixed()))
        });
        if case.dims == [1920, 1080] {
            // One frame, level 0 through 3, including both Scharr planes.
            let prepare = |src: &Image<f32, 1>| {
                let mut p = build_lk_pyramid(src, case.level).unwrap();
                p.compute_gradients().unwrap();
                p
            };
            group.bench_function("f32_pyramid_cpu/1080p", |b| b.iter(|| prepare(&f1)));
            let mut host = prepare(&f1);
            group.bench_function("f32_pyramid_rebuild_cpu/1080p", |b| {
                b.iter(|| {
                    host.rebuild(&f1, case.level).unwrap();
                    host.compute_gradients().unwrap();
                    black_box(&host);
                })
            });
            let build =
                |src| LkPyramidU8::new(src, fixed_params.win_size, case.level, true).unwrap();
            group.bench_function("u8_pyramid_cpu/1080p", |b| b.iter(|| build(&u1)));
            #[cfg(feature = "cuda")]
            {
                let ctx = cudarc::driver::CudaContext::new(0).unwrap();
                let stream = ctx.new_stream().unwrap();
                let frame = f1.to_cuda(&stream).unwrap();
                let mut device = prepare(&frame);
                stream.synchronize().unwrap();
                group.bench_function("f32_pyramid_cuda/1080p", |b| {
                    b.iter(|| {
                        let p = prepare(&frame);
                        stream.synchronize().unwrap();
                        p
                    })
                });
                group.bench_function("f32_pyramid_rebuild_cuda/1080p", |b| {
                    b.iter(|| {
                        device.rebuild(&frame, case.level).unwrap();
                        device.compute_gradients().unwrap();
                        stream.synchronize().unwrap();
                        black_box(&device);
                    })
                });
                group.bench_function("f32_pyramid_upload/1080p", |b| {
                    b.iter(|| {
                        let input = f1.to_cuda(&stream).unwrap();
                        stream.synchronize().unwrap();
                        input
                    })
                });
                let input = u1.to_cuda(&stream).unwrap();
                // Exclude upload and first-use compilation. Time completed builds.
                black_box(build(&input));
                stream.synchronize().unwrap();
                group.bench_function("u8_pyramid_cuda/1080p", |b| {
                    b.iter(|| {
                        let pyramid = build(&input);
                        stream.synchronize().unwrap();
                        pyramid
                    })
                });
                let upload = || {
                    let a = u1.to_cuda(&stream).unwrap();
                    let b = u2.to_cuda(&stream).unwrap();
                    let make = |img, grad| {
                        LkPyramidU8::new(img, fixed_params.win_size, case.level, grad).unwrap()
                    };
                    (make(&a, true), make(&b, false))
                };
                let gpu = upload();
                for count in [100, 1000, 5000] {
                    let fixture = Case { count, ..case };
                    let pts = feature_points(fixture);
                    let run = |(a, b): &(LkPyramidU8, LkPyramidU8)| {
                        calc_optical_flow_pyr_lk_u8(a, b, black_box(&pts), None, &fixed_params)
                            .unwrap()
                    };
                    let (cpu, cuda) = (run(&u), run(&gpu));
                    check_tracks(fixture, "CUDA", &pts, &cuda.next_pts, &cuda.status);
                    assert_eq!(cpu.status, cuda.status);
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(cpu.next_pts.as_flattened()),
                        bits(cuda.next_pts.as_flattened())
                    );
                    assert_eq!(bits(&cpu.error), bits(&cuda.error));
                    group.throughput(Throughput::Elements(count as u64));
                    let id = |name| BenchmarkId::new(name, count);
                    group.bench_function(id("u8_cpu_cached"), |b| b.iter(|| run(&u)));
                    group.bench_function(id("u8_cuda_cached"), |b| b.iter(|| run(&gpu)));
                    group.bench_function(id("u8_cpu_full"), |b| b.iter(|| run(&build_fixed())));
                    group.bench_function(id("u8_cuda_full"), |b| b.iter(|| run(&upload())));
                }
            }
        }

        // The existing 200-point, level-3 VGA subpixel arm anchors both sweeps.
        if case.name == "vga_subpixel" {
            for count in [50, 100, 500] {
                let sweep_case = Case { count, ..case };
                let points = feature_points(sweep_case);
                let out = solve_float(&f, &points, &float_params);
                let label = format!("{}/points_{count}", case.name);
                check_tracks(sweep_case, &label, &points, &out.next_pts, &out.status);

                group.throughput(Throughput::Elements(points.len() as u64));
                group.bench_function(BenchmarkId::new("f32_cached", label), |b| {
                    b.iter(|| black_box(solve_float(&f, &points, &float_params)))
                });
            }

            // Keep the level-3 point grid so only the number of pyramid levels changes.
            for level in 0..case.level {
                let precomputed = build_lk_precomputed(&f1, &f2, level).expect("f32 pyramid");
                let params = PyrLKParams {
                    max_level: level,
                    ..float_params.clone()
                };
                let out = solve_float(&precomputed, &points, &params);
                let label = format!("{}/max_level_{level}", case.name);
                check_tracks(case, &label, &points, &out.next_pts, &out.status);

                group.throughput(Throughput::Elements(points.len() as u64));
                group.bench_function(BenchmarkId::new("f32_cached", label), |b| {
                    b.iter(|| black_box(solve_float(&precomputed, &points, &params)))
                });
            }
        }

        #[cfg(feature = "opencv_bench")]
        {
            let a = image_to_cv_mat(&u1).expect("OpenCV previous frame");
            let b = image_to_cv_mat(&u2).expect("OpenCV next frame");
            let cv_points = pts_to_cv_vec(&points);
            let run = || run_opencv_lk_once(&a, &b, &cv_points, &fixed_params).expect("OpenCV LK");
            let (endpoints, status, _) = run();
            let endpoints: Vec<_> = endpoints.iter().map(|p| [p.x, p.y]).collect();
            check_tracks(case, "opencv", &points, &endpoints, &status.to_vec());
            group.throughput(Throughput::Elements(points.len() as u64));
            group.bench_function(BenchmarkId::new("opencv_end_to_end", case.name), |b| {
                b.iter(|| black_box(run()))
            });
        }
    }
    group.finish();
}

#[cfg(feature = "opencv_bench")]
/// Copy grayscale bytes into an OpenCV CV_8UC1 matrix without rescaling.
fn image_to_cv_mat(img: &Image<u8, 1>) -> opencv::Result<core::Mat> {
    let mut mat =
        core::Mat::zeros(img.rows() as i32, img.cols() as i32, core::CV_8UC1)?.to_mat()?;
    for y in 0..img.rows() {
        for x in 0..img.cols() {
            *mat.at_2d_mut::<u8>(y as i32, x as i32)? = img.as_slice()[y * img.cols() + x];
        }
    }
    Ok(mat)
}

#[cfg(feature = "opencv_bench")]
/// Convert feature coordinates to OpenCV points in submission order.
fn pts_to_cv_vec(pts: &[[f32; 2]]) -> core::Vector<core::Point2f> {
    let mut out = core::Vector::<core::Point2f>::new();
    out.reserve(pts.len());
    for p in pts {
        out.push(core::Point2f::new(p[0], p[1]));
    }
    out
}

#[cfg(feature = "opencv_bench")]
/// Run OpenCV's image-input tracker with the supplied LK settings and no initial flow.
fn run_opencv_lk_once(
    prev: &core::Mat,
    next: &core::Mat,
    prev_pts: &core::Vector<core::Point2f>,
    params: &PyrLKParams,
) -> opencv::Result<(
    core::Vector<core::Point2f>,
    core::Vector<u8>,
    core::Vector<f32>,
)> {
    let mut next_pts = core::Vector::<core::Point2f>::new();
    let mut status = core::Vector::<u8>::new();
    let mut err = core::Vector::<f32>::new();

    let term_type = core::TermCriteria_Type::COUNT as i32 + core::TermCriteria_Type::EPS as i32;
    let term = core::TermCriteria::new(term_type, params.max_iter as i32, params.epsilon as f64)?;

    video::calc_optical_flow_pyr_lk(
        prev,
        next,
        prev_pts,
        &mut next_pts,
        &mut status,
        &mut err,
        core::Size::new(params.win_size as i32, params.win_size as i32),
        params.max_level as i32,
        term,
        0,
        params.min_eigen_threshold as f64,
    )?;

    Ok((next_pts, status, err))
}

criterion_group!(benches, bench_optical_flow);
criterion_main!(benches);
