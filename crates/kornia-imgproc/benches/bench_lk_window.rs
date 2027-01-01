//! `optical_flow_pyr_lk::{extract_template, track_template}` against the full-pyramid fixed-point LK
//! and, with `opencv_bench`, OpenCV's `calcOpticalFlowPyrLK` on prebuilt
//! pyramids. One rig camera's flow step: 48 tracks, 11×11, level 0, at most
//! 8 iterations from a start about a pixel off.
//!
//! `RAYON_NUM_THREADS=1 taskset -c 8 cargo bench -j2 -p kornia-imgproc
//! --features opencv_bench --bench bench_lk_window`
//!
//! The size sweep compares level-0 tracking from cached CPU templates with
//! `calc_optical_flow_pyr_lk_u8` on CUDA. Both CPU paths reuse their output.
//! `cpu_rayon` uses the full Rayon pool. Leave RAYON_NUM_THREADS unset for
//! that comparison. Each frame starts with the same per-point guesses.
//!
//! The allocating CUDA group measures synchronous public API calls. Each
//! `cuda_prebuilt` call allocates host and device storage, uploads points and
//! guesses, tracks on resident pyramids and waits for results on the host.
//! `cuda_frame` also uploads the next image into an existing device buffer and
//! rebuilds its level 0 without derivatives. The previous image and its Scharr
//! derivatives stay resident throughout.
//!
//! Run `cargo bench -p kornia-imgproc --features cuda --bench bench_lk_window`.
//! For each selected size and track count the sweep reports the fastest and
//! median batch means after five warm-up calls and three batches of 30 frames.
//!
//! To isolate the tracking kernel, build with the same command plus `--no-run`
//! and set BENCH to the executable path Cargo prints. In the per-launch trace,
//! select the burst of `lk_track_u8` launches after warm-up with GridX equal
//! to the track count (5000 here). Exclude the isolated parity checks.
//! ```sh
//! nsys profile -t cuda -o lk "$BENCH" --bench 'lk_window_allocating_cuda_640x480/cuda_prebuilt/5000$' --profile-time 5
//! nsys stats --report cuda_gpu_trace lk.nsys-rep
//! ```

use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
    Throughput,
};
use kornia_image::{Image, ImageSize};
use kornia_imgproc::optical_flow_pyr_lk::{calc_optical_flow_pyr_lk_u8, LkPyramidU8, PyrLKParams};
use kornia_imgproc::optical_flow_pyr_lk::{
    extract_template, track_template, LkFrame, LkTemplate, LkTrack,
};
use rayon::prelude::*;
use std::hint::black_box;
use std::time::Instant;

const WIDTH: usize = 640;
const HEIGHT: usize = 480;
const WIN: usize = 11;
const MAX_ITER: usize = 8;
const EPSILON: f32 = 0.01;
const GRIDS: [[usize; 2]; 4] = [[8, 6], [20, 10], [40, 25], [100, 50]];
const TRACKS: usize = GRIDS[0][0] * GRIDS[0][1];
/// The scene moves by this between the frames; starts are off by `MISS`.
const SHIFT: [f32; 2] = [1.3, -0.7];
const MISS: [f32; 2] = [0.8, -0.5];

/// Sample the same texture in both frames, translating only the second.
fn scene_pair(size: ImageSize) -> [Image<u8, 1>; 2] {
    [[0.0; 2], SHIFT].map(|[dx, dy]| {
        let mut data = Vec::with_capacity(size.width * size.height);
        for row in 0..size.height {
            let y = row as f32 - dy;
            for col in 0..size.width {
                let x = col as f32 - dx;
                let v = 128.0
                    + 50.0 * (0.31 * x).sin() * (0.27 * y).cos()
                    + 35.0 * (0.13 * (x + 2.0 * y)).sin()
                    + 20.0 * (0.71 * x - 0.53 * y).cos();
                data.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
        Image::new(size, data).unwrap()
    })
}

struct Grid {
    pts: Vec<[f32; 2]>,
    starts: Vec<[f32; 2]>,
    templates: Vec<LkTemplate>,
}

impl Grid {
    /// Build the point grid and cache each level-0 template and initial guess.
    fn extract(frame: &LkFrame, [cols, rows]: [usize; 2]) -> Self {
        let size = frame.plane().size();
        // Keep the subpixel offsets and the multiply-then-divide order of the rig grid.
        let offset = |index: usize, span: usize, count: usize| {
            index as f32 * span as f32 / (count - 1) as f32
        };
        let mut pts = Vec::with_capacity(cols * rows);
        for row in 0..rows {
            let y = 30.7 + offset(row, size.height - 60, rows);
            for col in 0..cols {
                pts.push([40.3 + offset(col, size.width - 80, cols), y]);
            }
        }
        let templates = pts
            .iter()
            .map(|&point| {
                let mut patch = LkTemplate::default();
                assert!(extract_template(frame, point, 0, WIN, &mut patch));
                patch
            })
            .collect();
        Self {
            starts: starts(&pts),
            pts,
            templates,
        }
    }

    /// Track one cached template into the next frame from its initial guess.
    fn track(&self, next: &LkFrame, index: usize) -> LkTrack {
        track_template(
            black_box(&self.templates[index]),
            black_box(next),
            black_box(self.starts[index]),
            black_box(MAX_ITER),
            black_box(EPSILON),
        )
    }
}

fn starts(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    pts.iter()
        .map(|p| [p[0] + SHIFT[0] - MISS[0], p[1] + SHIFT[1] - MISS[1]])
        .collect()
}

/// Benchmark the 48-track rig workload, then vary image size and track count.
fn bench_lk_window(c: &mut Criterion) {
    let [prev_img, next_img] = scene_pair([WIDTH, HEIGHT].into());
    let prev = LkFrame::new(&prev_img, WIN, 0).unwrap();
    let next = LkFrame::new(&next_img, WIN, 1).unwrap();
    let Grid {
        pts,
        starts,
        templates,
    } = Grid::extract(&prev, GRIDS[0]);

    let mut group = c.benchmark_group("lk_window");
    group.throughput(Throughput::Elements(TRACKS as u64));
    group.bench_function("frame_rebuild_640x480", |b| {
        let mut frame = LkFrame::new(&prev_img, WIN, 0).unwrap();
        let mut id = 0;
        b.iter(|| {
            id += 1;
            frame.rebuild(black_box(&next_img), id).unwrap();
        });
    });
    group.bench_function("build_coarse_level_1", |b| {
        let mut frame = LkFrame::new(&prev_img, WIN, 0).unwrap();
        b.iter(|| {
            frame.rebuild(&prev_img, 0).unwrap();
            frame.build_coarse(black_box(1)).unwrap();
        });
    });
    group.bench_function("templates_48", |b| {
        let mut scratch = vec![LkTemplate::default(); TRACKS];
        b.iter(|| {
            for (t, &p) in scratch.iter_mut().zip(&pts) {
                black_box(extract_template(&prev, black_box(p), 0, WIN, t));
            }
        });
    });
    group.bench_function("forward_48", |b| {
        b.iter(|| {
            for (t, &s) in templates.iter().zip(&starts) {
                black_box(track_template(t, &next, black_box(s), MAX_ITER, EPSILON));
            }
        });
    });
    group.bench_function("templates_and_forward_48", |b| {
        let mut scratch = LkTemplate::default();
        b.iter(|| {
            for (&p, &s) in pts.iter().zip(&starts) {
                extract_template(&prev, p, 0, WIN, &mut scratch);
                black_box(track_template(
                    &scratch,
                    &next,
                    black_box(s),
                    MAX_ITER,
                    EPSILON,
                ));
            }
        });
    });

    // kornia-rs's u8 LK from prebuilt pyramids: whole-image Scharr is not
    // timed, so this is the per-track kernel only.
    let params = PyrLKParams {
        win_size: WIN,
        max_level: 0,
        max_iter: MAX_ITER,
        epsilon: EPSILON,
        use_initial_flow: true,
        ..PyrLKParams::default()
    };
    let p = LkPyramidU8::new(&prev_img, WIN, 0, true).unwrap();
    let q = LkPyramidU8::new(&next_img, WIN, 0, false).unwrap();
    group.bench_function("kornia_u8_prebuilt_48", |b| {
        b.iter(|| {
            black_box(
                calc_optical_flow_pyr_lk_u8(&p, &q, &pts, Some(starts.as_slice()), &params)
                    .unwrap(),
            );
        });
    });

    #[cfg(feature = "opencv_bench")]
    opencv_arm::bench(&mut group, &prev_img, &next_img, &pts, &starts);

    group.finish();
    bench_scaling(c, &params);
}

/// Let Criterion select the cases. Use the identical frame closure in both timers.
fn measure<T>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    path: &str,
    count: usize,
    mut frame: impl FnMut() -> T,
) {
    let mut selected = false;
    let mut run = || {
        black_box(frame());
    };
    group.throughput(Throughput::Elements(count as u64));
    group.bench_function(BenchmarkId::new(path, count), |b| {
        selected = true;
        b.iter(&mut run);
    });

    // Criterion also enters the callback once in test mode and during profiling.
    if !selected
        || !std::env::args().any(|arg| arg == "--bench")
        || std::env::args().any(|arg| arg == "--test" || arg.starts_with("--profile-time"))
    {
        return;
    }
    const FRAMES: u32 = 30;
    for _ in 0..5 {
        run();
    }
    let mut batches = [0; 3].map(|_| {
        let start = Instant::now();
        for _ in 0..FRAMES {
            run();
        }
        start.elapsed()
    });
    batches.sort_unstable();
    let [best, median, _] = batches.map(|d| d.as_secs_f64() * 1000.0 / f64::from(FRAMES));
    println!("{name}/{path}/{count} best-of-3: {best:.5} ms/frame, median: {median:.5} ms/frame");
}

/// Compare serial and Rayon tracking across four grids at each resolution.
fn bench_scaling(c: &mut Criterion, params: &PyrLKParams) {
    for [width, height] in [[WIDTH, HEIGHT], [1920, 1080]] {
        let [a, b] = scene_pair([width, height].into());
        let prev = LkFrame::new(&a, params.win_size, 0).unwrap();
        let next = LkFrame::new(&b, params.win_size, 1).unwrap();
        let grids = GRIDS.map(|shape| Grid::extract(&prev, shape));
        #[cfg(feature = "cuda")]
        bench_allocating_cuda(c, &a, &b, &next, &grids, params);

        let name = format!("lk_window_{width}x{height}");
        let mut cpu = c.benchmark_group(&name);
        for grid in &grids {
            let n = grid.pts.len();
            let mut tracks: Vec<_> = (0..n).map(|i| grid.track(&next, i)).collect();
            let write = |(i, slot): (usize, &mut LkTrack)| *slot = grid.track(&next, i);
            measure(&mut cpu, &name, "cpu_single", n, || {
                tracks.iter_mut().enumerate().for_each(write);
                black_box(&tracks);
            });
            // Smaller chunks let more workers share the 48-point grid.
            let grain = (n / (2 * rayon::current_num_threads())).clamp(1, 16);
            measure(&mut cpu, &name, "cpu_rayon", n, || {
                tracks
                    .par_iter_mut()
                    .with_min_len(grain)
                    .enumerate()
                    .for_each(write);
                black_box(&tracks);
            });
        }
        cpu.finish();
    }
}

#[cfg(feature = "cuda")]
/// Check CPU parity before timing CUDA tracking with and without next-frame upload.
fn bench_allocating_cuda(
    c: &mut Criterion,
    previous: &Image<u8, 1>,
    incoming: &Image<u8, 1>,
    target: &LkFrame,
    grids: &[Grid],
    params: &PyrLKParams,
) {
    use kornia_imgproc::optical_flow_pyr_lk::PyrLKResult;

    let device = cudarc::driver::CudaContext::new(0).expect("open CUDA device 0");
    let stream = device.new_stream().expect("create LK benchmark stream");
    let source = previous.to_cuda(&stream).unwrap();
    let mut upload = incoming.to_cuda(&stream).unwrap();
    let (win, level) = (params.win_size, params.max_level);
    let reference = LkPyramidU8::new(&source, win, level, true).unwrap();
    let mut current = LkPyramidU8::new(&upload, win, level, false).unwrap();
    let ImageSize { width, height } = incoming.size();
    let name = format!("lk_window_allocating_cuda_{width}x{height}");
    eprintln!(
        "{name} includes per-call host and device allocations, point transfers and the wait for \
         host results. cuda_frame also uploads and rebuilds the next frame."
    );
    let mut gpu = c.benchmark_group(&name);
    for grid in grids {
        let n = grid.pts.len();
        let check = |result: PyrLKResult| {
            let lengths = [
                result.status.len(),
                result.next_pts.len(),
                result.error.len(),
            ];
            assert_eq!(lengths, [n; 3], "{name} result lengths");
            for i in 0..n {
                let expected = grid.track(target, i);
                let at = (width, height, n, i);
                assert_eq!(result.status[i], u8::from(expected.status), "status {at:?}");
                assert_eq!(
                    result.next_pts[i].map(f32::to_bits),
                    expected.pixel.map(f32::to_bits),
                    "position {at:?}"
                );
                assert_eq!(
                    result.error[i].to_bits(),
                    expected.error.to_bits(),
                    "error {at:?}"
                );
            }
        };
        let track = |pyramid: &LkPyramidU8| {
            calc_optical_flow_pyr_lk_u8(
                black_box(&reference),
                black_box(pyramid),
                black_box(&grid.pts),
                Some(black_box(&grid.starts)),
                black_box(params),
            )
            .unwrap()
        };
        check(track(&current));
        measure(&mut gpu, &name, "cuda_prebuilt", n, || track(&current));

        let mut frame = || {
            stream
                .memcpy_htod(
                    black_box(incoming.as_slice()),
                    black_box(upload.as_cudaslice_mut().unwrap()),
                )
                .unwrap();
            current
                .rebuild(black_box(&upload), win, level, false)
                .unwrap();
            track(&current)
        };
        check(frame());
        measure(&mut gpu, &name, "cuda_frame", n, frame);
    }
    gpu.finish();
}

#[cfg(feature = "opencv_bench")]
mod opencv_arm {
    use super::*;
    use criterion::measurement::WallTime;
    use criterion::BenchmarkGroup;
    use opencv::{core, prelude::*, video};

    pub(super) fn mat(img: &Image<u8, 1>) -> opencv::Result<core::Mat> {
        let mut mat =
            core::Mat::zeros(img.height() as i32, img.width() as i32, core::CV_8UC1)?.to_mat()?;
        for (i, &v) in img.as_slice().iter().enumerate() {
            *mat.at_2d_mut::<u8>((i / img.width()) as i32, (i % img.width()) as i32)? = v;
        }
        Ok(mat)
    }

    fn pyramid(img: &Image<u8, 1>) -> opencv::Result<core::Vector<core::Mat>> {
        let mut pyr = core::Vector::<core::Mat>::new();
        video::build_optical_flow_pyramid(
            &mat(img)?,
            &mut pyr,
            core::Size::new(WIN as i32, WIN as i32),
            0,
            true,
            core::BORDER_REFLECT_101,
            core::BORDER_CONSTANT,
            true,
        )?;
        Ok(pyr)
    }

    fn points(pts: &[[f32; 2]]) -> core::Vector<core::Point2f> {
        let mut out = core::Vector::<core::Point2f>::new();
        for p in pts {
            out.push(core::Point2f::new(p[0], p[1]));
        }
        out
    }

    pub(super) fn bench(
        group: &mut BenchmarkGroup<'_, WallTime>,
        prev_img: &Image<u8, 1>,
        next_img: &Image<u8, 1>,
        pts: &[[f32; 2]],
        starts: &[[f32; 2]],
    ) {
        let (prev, next) = (pyramid(prev_img).unwrap(), pyramid(next_img).unwrap());
        let prev_pts = points(pts);
        let term_type = core::TermCriteria_Type::COUNT as i32 + core::TermCriteria_Type::EPS as i32;
        let (mut status, mut err) = (core::Vector::<u8>::new(), core::Vector::<f32>::new());
        group.bench_function("opencv_prebuilt_48", |b| {
            // Allocated once, as the Rust arm's buffer is.
            let mut next_pts = points(starts);
            b.iter(|| {
                // In/out with OPTFLOW_USE_INITIAL_FLOW; refilling the 48 starts is timed too.
                for (i, p) in starts.iter().enumerate() {
                    next_pts.set(i, core::Point2f::new(p[0], p[1])).unwrap();
                }
                let term = core::TermCriteria::new(term_type, MAX_ITER as i32, f64::from(EPSILON))
                    .unwrap();
                video::calc_optical_flow_pyr_lk(
                    &prev,
                    &next,
                    &prev_pts,
                    &mut next_pts,
                    &mut status,
                    &mut err,
                    core::Size::new(WIN as i32, WIN as i32),
                    0,
                    term,
                    video::OPTFLOW_USE_INITIAL_FLOW,
                    1e-4,
                )
                .unwrap();
                black_box(&next_pts);
            });
        });
    }
}

criterion_group!(benches, bench_lk_window);
criterion_main!(benches);
