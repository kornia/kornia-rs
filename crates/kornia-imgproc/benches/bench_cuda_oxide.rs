//! Compare cuda-oxide kernels with their CPU paths using preallocated buffers.
//!
//! Protocol (docs/cuda-oxide.md): owned stream, GPU output verified equal to
//! the CPU output first, then `CYCLES` cycles alternating which arm runs first.
//! The GPU arm runs `ROUNDS` x `ITERS` back-to-back launches bracketed by events
//! (kernel time, no transfers); the CPU arm times `ITERS` calls on the wall
//! clock. Each cycle keeps its fastest round. Reported: min and median of the
//! cycle minima, their spread, and the GPU clock seen after each round.
//! End-to-end numbers (H2D + kernel + D2H) stay in `bench_cuda_imgproc`.
//!
//! ```text
//! cargo bench -p kornia-imgproc --bench bench_cuda_oxide --features cuda
//! ```
//!
//! `harness = false` like the other CUDA benches: criterion's sampling cannot
//! express the alternated, event-timed min-of-rounds protocol. Arguments
//! (cargo passes `--bench`) are ignored.

use std::{hint::black_box, sync::Arc, time::Instant};

use cudarc::driver::{sys::CUevent_flags, CudaContext, CudaSlice, CudaStream};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_imgproc::enhance::adjust_brightness;
use kornia_imgproc::{
    color::{
        apply_colormap, bgr_from_rgb, gray_from_rgb_u8, rgb_from_bgra, rgb_from_rgba,
        sepia_from_rgb_u8, ColormapType,
    },
    cuda::color::{
        gray::launch_gray_from_rgb_u8,
        misc::{launch_apply_colormap_u8, launch_sepia_from_rgb_u8},
        swizzle::{launch_bgr_from_rgb_u8, launch_rgb_from_rgba_u8},
        CudaColorError,
    },
    flip::{horizontal_flip, vertical_flip},
    interpolation::InterpolationMode::{self, Bilinear, Nearest},
    warp::{get_rotation_matrix2d, warp_affine_u8, warp_perspective_u8},
};
use kornia_oxide_kernels::ENTRIES;

const WARMUP: u32 = 50;
const ROUNDS: u32 = 5;
const ITERS: u32 = 100;
const CYCLES: usize = 5;
const GPU_FREQ: &str = "/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq";

type GpuFn = fn(
    &Arc<CudaStream>,
    &CudaSlice<u8>,
    &mut CudaSlice<u8>,
    ImageSize,
) -> Result<(), CudaColorError>;

/// One row: an op at one size, its CPU path and its GPU arm.
struct Case {
    op: &'static str,
    size: (usize, usize),
    /// Input channels (the input is `w * h * in_ch` bytes).
    in_ch: usize,
    /// Bytes read + written per pixel, for GB/s.
    bytes_per_px: usize,
    /// Builds the CPU runner around the input bytes.
    cpu: fn(ImageSize, Vec<u8>) -> Box<dyn CpuRun>,
    /// The public launcher, or `None` to run the CPU path's function on device images.
    gpu: Option<GpuFn>,
}

fn gray_cpu(size: ImageSize, input: Vec<u8>) -> Box<dyn CpuRun> {
    cpu_op::<3, 1>(size, input, gray_from_rgb_u8)
}

fn gray_gpu(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    size: ImageSize,
) -> Result<(), CudaColorError> {
    launch_gray_from_rgb_u8(stream, src, dst, size.width * size.height)
}

const fn gray(size: (usize, usize)) -> Case {
    Case {
        op: "gray_from_rgb_u8",
        size,
        in_ch: 3,
        bytes_per_px: 4,
        cpu: gray_cpu,
        gpu: Some(gray_gpu),
    }
}

const fn sepia(size: (usize, usize)) -> Case {
    Case {
        op: "sepia_from_rgb_u8",
        size,
        in_ch: 3,
        bytes_per_px: 6,
        cpu: |size, input| cpu_op::<3, 3>(size, input, sepia_from_rgb_u8),
        gpu: Some(|stream, src, dst, size| {
            launch_sepia_from_rgb_u8(stream, src, dst, size.width * size.height)
        }),
    }
}

/// CPU reference: `bgr_from_rgb` on a `size` image.
fn bgr_cpu(size: ImageSize, input: Vec<u8>) -> Box<dyn CpuRun> {
    cpu_op::<3, 3>(size, input, bgr_from_rgb::<u8>)
}

/// GPU arm: the public launcher on device-resident buffers.
fn bgr_gpu(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    size: ImageSize,
) -> Result<(), CudaColorError> {
    launch_bgr_from_rgb_u8(stream, src, dst, size.width * size.height)
}

/// `bgr_from_rgb_u8` case at `size`: 3 bytes read and 3 written per pixel.
const fn bgr(size: (usize, usize)) -> Case {
    Case {
        op: "bgr_from_rgb_u8",
        size,
        in_ch: 3,
        bytes_per_px: 6,
        cpu: bgr_cpu,
        gpu: Some(bgr_gpu),
    }
}

/// The colormap the `apply_colormap_u8` rows apply (the kernel is the same
/// for every map; only the uploaded LUT differs).
const COLORMAP: ColormapType = ColormapType::Jet;

/// CPU reference: `apply_colormap` on a `size` image.
fn colormap_cpu(size: ImageSize, input: Vec<u8>) -> Box<dyn CpuRun> {
    cpu_op::<1, 3>(size, input, |src, dst| apply_colormap(src, dst, COLORMAP))
}

/// GPU arm: the public launcher on device-resident buffers.
fn colormap_gpu(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    size: ImageSize,
) -> Result<(), CudaColorError> {
    launch_apply_colormap_u8(stream, src, dst, size.width * size.height, COLORMAP)
}

/// `apply_colormap_u8` at `size`: 1 byte read and 3 written per pixel (the
/// 1 KiB LUT stays in cache).
const fn colormap(size: (usize, usize)) -> Case {
    Case {
        op: "apply_colormap_u8",
        size,
        in_ch: 1,
        bytes_per_px: 4,
        cpu: colormap_cpu,
        gpu: Some(colormap_gpu),
    }
}

/// CPU reference: `rgb_from_rgba` (drop alpha) on a `size` image.
fn rgb_from_rgba_cpu(size: ImageSize, input: Vec<u8>) -> Box<dyn CpuRun> {
    cpu_op::<4, 3>(size, input, |src, dst| rgb_from_rgba(src, dst, None))
}

/// GPU arm: public `launch_rgb_from_rgba_u8` (`swapped = false`, `background = None`).
fn rgb_from_rgba_gpu(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    size: ImageSize,
) -> Result<(), CudaColorError> {
    launch_rgb_from_rgba_u8(stream, src, dst, size.width * size.height, false, None)
}

/// `rgb_from_rgba_u8` at `size`: 4 bytes read and 3 written per pixel.
const fn rgb_from_rgba_case(size: (usize, usize)) -> Case {
    Case {
        op: "rgb_from_rgba_u8",
        size,
        in_ch: 4,
        bytes_per_px: 7,
        cpu: rgb_from_rgba_cpu,
        gpu: Some(rgb_from_rgba_gpu),
    }
}

/// CPU reference: `rgb_from_bgra` (drop alpha, swap R/B) on a `size` image.
fn rgb_from_bgra_cpu(size: ImageSize, input: Vec<u8>) -> Box<dyn CpuRun> {
    cpu_op::<4, 3>(size, input, |src, dst| rgb_from_bgra(src, dst, None))
}

/// GPU arm: public `launch_rgb_from_rgba_u8` (`swapped = true`, `background = None`).
fn rgb_from_bgra_gpu(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    size: ImageSize,
) -> Result<(), CudaColorError> {
    launch_rgb_from_rgba_u8(stream, src, dst, size.width * size.height, true, None)
}

/// `rgb_from_bgra_u8` at `size`: 4 bytes read and 3 written per pixel.
const fn rgb_from_bgra_case(size: (usize, usize)) -> Case {
    Case {
        op: "rgb_from_bgra_u8",
        size,
        in_ch: 4,
        bytes_per_px: 7,
        cpu: rgb_from_bgra_cpu,
        gpu: Some(rgb_from_bgra_gpu),
    }
}

/// `horizontal_flip` at `size`: `C` bytes read and `C` written per pixel.
const fn hflip<const C: usize>(op: &'static str, size: (usize, usize)) -> Case {
    Case {
        op,
        size,
        in_ch: C,
        bytes_per_px: 2 * C,
        cpu: |size, input| cpu_op::<C, C>(size, input, horizontal_flip),
        gpu: None,
    }
}

/// `vertical_flip` at `size`, as [`hflip`].
const fn vflip<const C: usize>(op: &'static str, size: (usize, usize)) -> Case {
    Case {
        cpu: |size, input| cpu_op::<C, C>(size, input, vertical_flip),
        ..hflip::<C>(op, size)
    }
}

/// `warp_affine_u8`: a rotation by 30 degrees about the center.
fn rotate<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    mode: InterpolationMode,
) -> Result<(), ImageError> {
    let center = (src.width() as f32 / 2.0, src.height() as f32 / 2.0);
    let m = get_rotation_matrix2d(center, 30.0, 1.0);
    warp_affine_u8(src, dst, &m, mode)
}

/// [`rotate`] with nearest sampling.
fn rotate_nearest<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
) -> Result<(), ImageError> {
    rotate(src, dst, InterpolationMode::Nearest)
}

/// [`rotate`] with bilinear sampling.
fn rotate_bilinear<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
) -> Result<(), ImageError> {
    rotate(src, dst, InterpolationMode::Bilinear)
}

/// `warp_perspective_u8`: [`rotate`] and a tilt that moves the divisor by up to a tenth
/// along each axis.
fn tilt<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    mode: InterpolationMode,
) -> Result<(), ImageError> {
    let (w, h) = (src.width() as f32, src.height() as f32);
    let [a, b, c, d, e, f] = get_rotation_matrix2d((w / 2.0, h / 2.0), 30.0, 1.0);
    let m = [a, b, c, d, e, f, 0.1 / w, 0.1 / h, 1.0];
    warp_perspective_u8(src, dst, &m, mode)
}

/// [`rotate_nearest`] at `size`: `C` bytes written and at most `C` read per pixel.
const fn warp_nearest<const C: usize>(op: &'static str, size: (usize, usize)) -> Case {
    Case {
        op,
        size,
        in_ch: C,
        bytes_per_px: 2 * C,
        cpu: |size, input| cpu_op::<C, C>(size, input, rotate_nearest),
        gpu: None,
    }
}

/// [`rotate_bilinear`] at `size`. Neighbouring pixels share their taps, so the bytes are
/// those of [`warp_nearest`].
const fn warp_bilinear<const C: usize>(op: &'static str, size: (usize, usize)) -> Case {
    Case {
        cpu: |size, input| cpu_op::<C, C>(size, input, rotate_bilinear),
        ..warp_nearest::<C>(op, size)
    }
}

/// [`tilt`] with nearest sampling at `size`, as [`warp_nearest`].
const fn perspective_nearest<const C: usize>(op: &'static str, size: (usize, usize)) -> Case {
    Case {
        cpu: |size, input| cpu_op::<C, C>(size, input, |s, d| tilt(s, d, Nearest)),
        ..warp_nearest::<C>(op, size)
    }
}

/// [`tilt`] with bilinear sampling at `size`, as [`warp_bilinear`].
const fn perspective_bilinear<const C: usize>(op: &'static str, size: (usize, usize)) -> Case {
    Case {
        cpu: |size, input| cpu_op::<C, C>(size, input, |s, d| tilt(s, d, Bilinear)),
        ..warp_nearest::<C>(op, size)
    }
}

const CASES: &[Case] = &[
    gray((320, 240)),
    gray((1920, 1080)),
    gray((3840, 2160)),
    sepia((320, 240)),
    sepia((1920, 1080)),
    sepia((3840, 2160)),
    bgr((320, 240)),
    bgr((1920, 1080)),
    bgr((3840, 2160)),
    colormap((320, 240)),
    colormap((1920, 1080)),
    colormap((3840, 2160)),
    rgb_from_rgba_case((320, 240)),
    rgb_from_rgba_case((1920, 1080)),
    rgb_from_rgba_case((3840, 2160)),
    rgb_from_bgra_case((320, 240)),
    rgb_from_bgra_case((1920, 1080)),
    rgb_from_bgra_case((3840, 2160)),
    hflip::<1>("horizontal_flip_u8_c1", (320, 240)),
    hflip::<1>("horizontal_flip_u8_c1", (1920, 1080)),
    hflip::<1>("horizontal_flip_u8_c1", (3840, 2160)),
    hflip::<3>("horizontal_flip_u8_c3", (320, 240)),
    hflip::<3>("horizontal_flip_u8_c3", (1920, 1080)),
    hflip::<3>("horizontal_flip_u8_c3", (3840, 2160)),
    hflip::<4>("horizontal_flip_u8_c4", (320, 240)),
    hflip::<4>("horizontal_flip_u8_c4", (1920, 1080)),
    hflip::<4>("horizontal_flip_u8_c4", (3840, 2160)),
    vflip::<1>("vertical_flip_u8 (1 ch)", (320, 240)),
    vflip::<1>("vertical_flip_u8 (1 ch)", (1920, 1080)),
    vflip::<1>("vertical_flip_u8 (1 ch)", (3840, 2160)),
    vflip::<3>("vertical_flip_u8 (3 ch)", (320, 240)),
    vflip::<3>("vertical_flip_u8 (3 ch)", (1920, 1080)),
    vflip::<3>("vertical_flip_u8 (3 ch)", (3840, 2160)),
    vflip::<4>("vertical_flip_u8 (4 ch)", (320, 240)),
    vflip::<4>("vertical_flip_u8 (4 ch)", (1920, 1080)),
    vflip::<4>("vertical_flip_u8 (4 ch)", (3840, 2160)),
    warp_nearest::<1>("warp_affine_u8_nearest_c1", (320, 240)),
    warp_nearest::<1>("warp_affine_u8_nearest_c1", (1920, 1080)),
    warp_nearest::<1>("warp_affine_u8_nearest_c1", (3840, 2160)),
    warp_nearest::<3>("warp_affine_u8_nearest_c3", (320, 240)),
    warp_nearest::<3>("warp_affine_u8_nearest_c3", (1920, 1080)),
    warp_nearest::<3>("warp_affine_u8_nearest_c3", (3840, 2160)),
    warp_nearest::<4>("warp_affine_u8_nearest_c4", (320, 240)),
    warp_nearest::<4>("warp_affine_u8_nearest_c4", (1920, 1080)),
    warp_nearest::<4>("warp_affine_u8_nearest_c4", (3840, 2160)),
    warp_bilinear::<1>("warp_affine_u8_bilinear_c1", (320, 240)),
    warp_bilinear::<1>("warp_affine_u8_bilinear_c1", (1920, 1080)),
    warp_bilinear::<1>("warp_affine_u8_bilinear_c1", (3840, 2160)),
    warp_bilinear::<3>("warp_affine_u8_bilinear_c3", (320, 240)),
    warp_bilinear::<3>("warp_affine_u8_bilinear_c3", (1920, 1080)),
    warp_bilinear::<3>("warp_affine_u8_bilinear_c3", (3840, 2160)),
    warp_bilinear::<4>("warp_affine_u8_bilinear_c4", (320, 240)),
    warp_bilinear::<4>("warp_affine_u8_bilinear_c4", (1920, 1080)),
    warp_bilinear::<4>("warp_affine_u8_bilinear_c4", (3840, 2160)),
    perspective_nearest::<1>("warp_perspective_u8_nearest_c1", (320, 240)),
    perspective_nearest::<1>("warp_perspective_u8_nearest_c1", (1920, 1080)),
    perspective_nearest::<1>("warp_perspective_u8_nearest_c1", (3840, 2160)),
    perspective_nearest::<3>("warp_perspective_u8_nearest_c3", (320, 240)),
    perspective_nearest::<3>("warp_perspective_u8_nearest_c3", (1920, 1080)),
    perspective_nearest::<3>("warp_perspective_u8_nearest_c3", (3840, 2160)),
    perspective_nearest::<4>("warp_perspective_u8_nearest_c4", (320, 240)),
    perspective_nearest::<4>("warp_perspective_u8_nearest_c4", (1920, 1080)),
    perspective_nearest::<4>("warp_perspective_u8_nearest_c4", (3840, 2160)),
    perspective_bilinear::<1>("warp_perspective_u8_bilinear_c1", (320, 240)),
    perspective_bilinear::<1>("warp_perspective_u8_bilinear_c1", (1920, 1080)),
    perspective_bilinear::<1>("warp_perspective_u8_bilinear_c1", (3840, 2160)),
    perspective_bilinear::<3>("warp_perspective_u8_bilinear_c3", (320, 240)),
    perspective_bilinear::<3>("warp_perspective_u8_bilinear_c3", (1920, 1080)),
    perspective_bilinear::<3>("warp_perspective_u8_bilinear_c3", (3840, 2160)),
    perspective_bilinear::<4>("warp_perspective_u8_bilinear_c4", (320, 240)),
    perspective_bilinear::<4>("warp_perspective_u8_bilinear_c4", (1920, 1080)),
    perspective_bilinear::<4>("warp_perspective_u8_bilinear_c4", (3840, 2160)),
];

/// A CPU op with its images preallocated.
trait CpuRun {
    fn run(&mut self);
    fn output(&self) -> &[u8];
    /// The GPU launch to time: the same function on device images, made here and
    /// compared once with the output of [`run`](Self::run).
    fn on_device(&self, stream: &Arc<CudaStream>, op: &str) -> Box<dyn FnMut()>;
}

struct CpuOp<const C: usize, const D: usize> {
    src: Image<u8, C>,
    dst: Image<u8, D>,
    f: fn(&Image<u8, C>, &mut Image<u8, D>) -> Result<(), ImageError>,
}

impl<const C: usize, const D: usize> CpuRun for CpuOp<C, D> {
    fn run(&mut self) {
        (self.f)(black_box(&self.src), black_box(&mut self.dst)).expect("cpu op");
    }
    fn output(&self) -> &[u8] {
        self.dst.as_slice()
    }
    fn on_device(&self, stream: &Arc<CudaStream>, op: &str) -> Box<dyn FnMut()> {
        let (size, f) = (self.dst.size(), self.f);
        let src = self.src.to_cuda(stream).expect("htod");
        let mut dst = Image::zeros_cuda(size, stream).expect("alloc");
        f(&src, &mut dst).expect("launch");
        let out = dst.to_host_owned().expect("dtoh");
        assert_eq!(out.as_slice(), self.output(), "{op} GPU != CPU at {size}");
        Box::new(move || f(black_box(&src), black_box(&mut dst)).expect("launch"))
    }
}

fn cpu_op<const C: usize, const D: usize>(
    size: ImageSize,
    input: Vec<u8>,
    f: fn(&Image<u8, C>, &mut Image<u8, D>) -> Result<(), ImageError>,
) -> Box<dyn CpuRun> {
    Box::new(CpuOp {
        src: Image::new(size, input).expect("src image"),
        dst: Image::from_size_val(size, 0).expect("dst image"),
        f,
    })
}

fn gpu_mhz() -> u32 {
    std::fs::read_to_string(GPU_FREQ)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(0, |hz| (hz / 1_000_000) as u32)
}

/// Fastest per-launch time (ms) over `ROUNDS`, and the clock range seen.
fn time_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    launch: &mut impl FnMut(),
) -> (f64, u32, u32) {
    let ev = || {
        ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .expect("event")
    };
    let (start, end) = (ev(), ev());
    let (mut best, mut lo, mut hi) = (f64::INFINITY, u32::MAX, 0);
    for _ in 0..ROUNDS {
        start.record(stream).expect("record");
        for _ in 0..ITERS {
            launch();
        }
        end.record(stream).expect("record");
        stream.synchronize().expect("sync");
        best = best.min(start.elapsed_ms(&end).expect("elapsed") as f64 / ITERS as f64);
        let mhz = gpu_mhz();
        (lo, hi) = (lo.min(mhz), hi.max(mhz));
    }
    (best, lo, hi)
}

/// Fastest per-call wall time (ms) over `ROUNDS`.
fn time_cpu(cpu: &mut impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..ROUNDS {
        let t = Instant::now();
        for _ in 0..ITERS {
            cpu();
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3 / ITERS as f64);
    }
    best
}

/// (min, median, spread %) of the cycle minima.
fn stats(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let (min, med, max) = (v[0], v[v.len() / 2], v[v.len() - 1]);
    (min, med, (max - min) / min * 100.0)
}

/// LK uses wall time with point transfers and allocations on resident frames, unlike the event rows.
fn main() {
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.new_stream().expect("owned stream");
    let (major, minor) = ctx.compute_capability().expect("cc");
    // A kernel that does not load (stub PTX, GPU older than sm_75, failed
    // load) times its NVRTC fallback. Names, not `entry` consts, so the bench
    // also builds at a base without the kernel (`orin-test-bench.sh --base`).
    let path = |name| match kornia_oxide_kernels::__private::kernel(&stream, name) {
        Ok(_) => "oxide",
        Err(_) => "NVRTC fallback",
    };
    println!(
        "<!-- bench_cuda_oxide  GPU: {} (sm_{major}{minor})  gray: {}  bgr: {}  colormap: {}  rgba: {}  bgra: {}  hflip: {}  vflip: {}  warp: {}  perspective: {}  warmup={WARMUP} rounds={ROUNDS} iters={ITERS} cycles={CYCLES}  CPU threads: {} -->",
        ctx.name().unwrap_or_default(),
        path("gray_from_rgb_u8"),
        path("bgr_from_rgb_u8"),
        path("apply_colormap_u8"),
        path("rgb_from_rgba_u8"),
        path("rgb_from_bgra_u8"),
        path("horizontal_flip_u8_c3"),
        path("vertical_flip_u8"),
        path("warp_affine_u8_nearest_c3"),
        path("warp_perspective_u8_nearest_c3"),
        std::thread::available_parallelism().map_or(0, |n| n.get()),
    );
    // The A/B script also compiles this bench against revisions with host-only brightness.
    let brightness = "adjust_brightness_f32";
    let has_brightness = kornia_oxide_kernels::ENTRIES.contains(&brightness);
    if has_brightness {
        println!("<!-- {brightness}: {} -->", path(brightness));
    }
    println!();
    println!("| Op | Size | GPU min (ms) | GPU median | GPU spread | GB/s @ min | GPU MHz seen | CPU min (ms) | CPU median | CPU spread | CPU / GPU |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for case in CASES {
        // On a base without the kernel, a flip only has a CPU path.
        if case.op.contains("_flip_") && !ENTRIES.iter().any(|e| case.op.starts_with(e)) {
            continue;
        }
        let (w, h) = case.size;
        let size = ImageSize {
            width: w,
            height: h,
        };
        let n = w * h;
        let input: Vec<u8> = (0..n * case.in_ch)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_left(7) as u8)
            .collect();
        let mut cpu = (case.cpu)(size, input.clone());
        cpu.run();
        let stream = &stream;
        let launch: Box<dyn FnMut()> = match case.gpu {
            None => cpu.on_device(stream, case.op),
            Some(gpu) => {
                let src = stream.clone_htod(&input).expect("htod");
                let mut dst = stream.alloc_zeros::<u8>(cpu.output().len()).expect("alloc");
                gpu(stream, &src, &mut dst, size).expect("launch");
                let out = stream.clone_dtoh(&dst).expect("dtoh");
                stream.synchronize().expect("sync");
                assert_eq!(out, cpu.output(), "{} GPU != CPU at {w}x{h}", case.op);
                Box::new(move || {
                    gpu(
                        black_box(stream),
                        black_box(&src),
                        black_box(&mut dst),
                        black_box(size),
                    )
                    .expect("launch");
                })
            }
        };
        measure(
            &ctx,
            stream,
            case.op,
            case.size,
            case.bytes_per_px,
            || cpu.run(),
            launch,
        );
    }

    if has_brightness {
        for (w, h) in [(320, 240), (1920, 1080), (3840, 2160)] {
            let data = (0..w * h).map(|i| (i % 256) as f32 / 255.0).collect();
            let src = Image::<f32, 1>::new([w, h].into(), data).expect("src");
            let mut dst = Image::from_size_val(src.size(), 0.0).expect("dst");
            let x = src.to_cuda(&stream).expect("htod");
            let mut y = Image::zeros_cuda(src.size(), &stream).expect("alloc");
            let run = |input: &Image<f32, 1>, output: &mut Image<f32, 1>| {
                adjust_brightness(black_box(input), black_box(output), 0.25, true)
                    .expect("brightness");
            };
            run(&src, &mut dst);
            run(&x, &mut y);
            let actual = y.to_host_owned().expect("dtoh");
            assert_eq!(actual.as_slice(), dst.as_slice(), "{brightness} at {w}x{h}");
            measure(
                &ctx,
                &stream,
                brightness,
                (w, h),
                2 * size_of::<f32>(),
                || run(&src, &mut dst),
                || run(&x, &mut y),
            );
        }
    }
    if ENTRIES.contains(&"lk_track_f32") {
        #[path = "../tests/common/lk_motion.rs"]
        mod motion;
        let (pair, pts) = motion::fixture();
        let gpu = pair.each_ref().map(|img| img.to_cuda(&stream).unwrap());
        println!("\n| 1080p LK (+1.5 px) | points | prepared ms | two builds + Scharr + track ms |\n|---|---:|---:|---:|");
        for (name, images) in [("cpu", &pair), (path("lk_track_f32"), &gpu)] {
            let build = || motion::pyramids(black_box(images));
            let pair = build();
            for n in [100, 1000, 5000] {
                let run = |pair: &_| motion::track(pair, black_box(&pts[..n]));
                motion::check(&pts[..n], &run(&pair));
                let prepared = time_cpu(&mut || drop(black_box(run(black_box(&pair)))));
                let full = time_cpu(&mut || drop(black_box(run(&build()))));
                println!("| lk_track_f32 {name} | {n} | {prepared:.4} | {full:.4} |");
            }
        }
    }
}

/// Apply the same event and wall-clock protocol to byte and float operations.
fn measure(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    op: &str,
    (w, h): (usize, usize),
    bytes_per_px: usize,
    mut cpu: impl FnMut(),
    mut launch: impl FnMut(),
) {
    for _ in 0..WARMUP {
        launch();
    }
    stream.synchronize().expect("sync");
    let (mut g, mut c) = (Vec::new(), Vec::new());
    let (mut lo, mut hi) = (u32::MAX, 0);
    for cycle in 0..CYCLES {
        let cpu_first = cycle % 2 == 1;
        if cpu_first {
            c.push(time_cpu(&mut cpu));
        }
        let (t, l, hh) = time_gpu(ctx, stream, &mut launch);
        g.push(t);
        (lo, hi) = (lo.min(l), hi.max(hh));
        if !cpu_first {
            c.push(time_cpu(&mut cpu));
        }
    }
    let (gmin, gmed, gspread) = stats(&mut g);
    let (cmin, cmed, cspread) = stats(&mut c);
    let gbps = (w * h * bytes_per_px) as f64 / (gmin * 1e-3) / 1e9;
    println!(
        "| {} | {w}x{h} | {gmin:.4} | {gmed:.4} | {gspread:.1}% | {gbps:.1} | {lo}-{hi} | {cmin:.4} | {cmed:.4} | {cspread:.1}% | {:.1}x |",
        op,
        cmin / gmin
    );
}
