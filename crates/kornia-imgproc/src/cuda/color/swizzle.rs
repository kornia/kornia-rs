//! CUDA kernels for the bandwidth-bound channel & alpha conversions
//! (BGR↔RGB swap, RGBA/BGRA add/strip, optional alpha blend over a background).
//!
//! Mirrors `color/rgb/kernels.rs` (u8/f32 swizzles) and the `alpha_blend`
//! helper in `color/rgb/mod.rs` (f32 blend with `roundf`, matching Rust
//! `f32::round` half-away-from-zero semantics). RGB8 ↔ BGR8, RGB8 → RGBA8/BGRA8
//! and the plain RGBA8/BGRA8 → RGB8 strips are cuda-oxide kernels
//! (`kornia-oxide-kernels/device/src/color.rs`), with the NVRTC kernels below
//! as fallbacks; the rest are NVRTC.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_oxide_kernels as oxide;

use kornia_tensor::CudaKernel;

use super::{
    check_len, get_kernel, get_kernel_suite, launch_map, CudaColorError, KernelCell,
    KernelSuiteCell, PxPerThread,
};

// The NVRTC twin of the cuda-oxide kernel, for GPUs older than sm_75
// (Maxwell/Pascal, e.g. Jetson Nano/TX2) and builds without real PTX.
// Word-vectorized: 4 px/thread via the shared c3 quad helpers (bit-exact —
// pure byte permutation). Partial tail falls back to byte addressing.
static BGR_FROM_RGB_U8_SRC: &str = r#"
extern "C" __global__ void bgr_from_rgb_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int q = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int nquads = (npixels + 3u) / 4u;
    if (q >= nquads) return;
    unsigned int p = q * 4u;
    if (p + 4u <= npixels) {
        unsigned int r[4], g[4], b[4];
        load_c3_quad((const unsigned int*)src, q, r, g, b);
        store_c3_quad((unsigned int*)dst, q, b, g, r);
    } else {
        for (unsigned int i = p; i < npixels; ++i) {
            unsigned int s = i * 3u;
            unsigned char r = __ldg(&src[s]);
            unsigned char g = __ldg(&src[s + 1u]);
            unsigned char bl = __ldg(&src[s + 2u]);
            dst[s] = bl; dst[s + 1u] = g; dst[s + 2u] = r;
        }
    }
}
"#;

static BGR_FROM_RGB_F32_SRC: &str = r#"
extern "C" __global__ void bgr_from_rgb_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int b = i * 3u;
    float r = __ldg(&src[b]);
    float g = __ldg(&src[b + 1u]);
    float bl = __ldg(&src[b + 2u]);
    dst[b] = bl; dst[b + 1u] = g; dst[b + 2u] = r;
}
"#;

// 3→4 expansions: copy (or swap) RGB and append an opaque alpha. These u8
// kernels are the NVRTC twins of the cuda-oxide ones, one pixel per thread.
static EXPAND_U8_SRC: &str = r#"
extern "C" __global__ void rgba_from_rgb_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 3u, d = i * 4u;
    dst[d] = __ldg(&src[s]);
    dst[d + 1u] = __ldg(&src[s + 1u]);
    dst[d + 2u] = __ldg(&src[s + 2u]);
    dst[d + 3u] = 255;
}

extern "C" __global__ void bgra_from_rgb_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 3u, d = i * 4u;
    dst[d] = __ldg(&src[s + 2u]);
    dst[d + 1u] = __ldg(&src[s + 1u]);
    dst[d + 2u] = __ldg(&src[s]);
    dst[d + 3u] = 255;
}
"#;
const EXPAND_U8_FNS: &[&str] = &["rgba_from_rgb_u8", "bgra_from_rgb_u8"];

static EXPAND_F32_SRC: &str = r#"
extern "C" __global__ void rgba_from_rgb_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 3u, d = i * 4u;
    dst[d] = __ldg(&src[s]);
    dst[d + 1u] = __ldg(&src[s + 1u]);
    dst[d + 2u] = __ldg(&src[s + 2u]);
    dst[d + 3u] = 1.0f;
}

extern "C" __global__ void bgra_from_rgb_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 3u, d = i * 4u;
    dst[d] = __ldg(&src[s + 2u]);
    dst[d + 1u] = __ldg(&src[s + 1u]);
    dst[d + 2u] = __ldg(&src[s]);
    dst[d + 3u] = 1.0f;
}
"#;
const EXPAND_F32_FNS: &[&str] = &["rgba_from_rgb_f32", "bgra_from_rgb_f32"];

// 4→3 strips. `swap` variants read BGRA; `_bg` variants alpha-blend over a
// uniform background — separate entries, so no per-pixel branch on has_bg.
// Blend math matches color/rgb/mod.rs::alpha_blend (f32, roundf = Rust round).
// The two plain entries are the fallback for the cuda-oxide kernels, one pixel
// per thread, for GPUs older than sm_75 and builds without real PTX.
static STRIP_U8_SRC: &str = r#"
__device__ __forceinline__ unsigned char blend1(
    unsigned char c, unsigned char bg, float alpha)
{
    return (unsigned char)roundf((float)c * alpha + (float)bg * (1.0f - alpha));
}

extern "C" __global__ void rgb_from_rgba_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 4u, d = i * 3u;
    dst[d] = __ldg(&src[s]);
    dst[d + 1u] = __ldg(&src[s + 1u]);
    dst[d + 2u] = __ldg(&src[s + 2u]);
}

extern "C" __global__ void rgb_from_bgra_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 4u, d = i * 3u;
    dst[d] = __ldg(&src[s + 2u]);
    dst[d + 1u] = __ldg(&src[s + 1u]);
    dst[d + 2u] = __ldg(&src[s]);
}

extern "C" __global__ void rgb_from_rgba_bg_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels,
    unsigned int bg_r, unsigned int bg_g, unsigned int bg_b)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 4u, d = i * 3u;
    float alpha = (float)__ldg(&src[s + 3u]) / 255.0f;
    dst[d]      = blend1(__ldg(&src[s]),      (unsigned char)bg_r, alpha);
    dst[d + 1u] = blend1(__ldg(&src[s + 1u]), (unsigned char)bg_g, alpha);
    dst[d + 2u] = blend1(__ldg(&src[s + 2u]), (unsigned char)bg_b, alpha);
}

extern "C" __global__ void rgb_from_bgra_bg_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned int npixels,
    unsigned int bg_r, unsigned int bg_g, unsigned int bg_b)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int s = i * 4u, d = i * 3u;
    float alpha = (float)__ldg(&src[s + 3u]) / 255.0f;
    dst[d]      = blend1(__ldg(&src[s + 2u]), (unsigned char)bg_r, alpha);
    dst[d + 1u] = blend1(__ldg(&src[s + 1u]), (unsigned char)bg_g, alpha);
    dst[d + 2u] = blend1(__ldg(&src[s]),      (unsigned char)bg_b, alpha);
}
"#;
const STRIP_U8_FNS: &[&str] = &[
    "rgb_from_rgba_u8",
    "rgb_from_bgra_u8",
    "rgb_from_rgba_bg_u8",
    "rgb_from_bgra_bg_u8",
];

static BGR_FROM_RGB_U8: KernelCell = KernelCell::new();
static BGR_FROM_RGB_F32: KernelCell = KernelCell::new();
static EXPAND_U8: KernelSuiteCell = KernelSuiteCell::new();
static EXPAND_F32: KernelSuiteCell = KernelSuiteCell::new();
static STRIP_U8: KernelSuiteCell = KernelSuiteCell::new();

/// Launch RGB8 ↔ BGR8 channel swap (symmetric — also BGR → RGB;
/// word-vectorized 4 px/thread).
///
/// The kernel is written in Rust (`kornia-oxide-kernels/device/src/color.rs`).
/// On a GPU older than sm_75, in a build without real PTX, or if that module
/// fails to load, the same kernel compiled from CUDA C by NVRTC runs instead.
///
/// # Arguments
///
/// * `stream` - Stream to launch on.
/// * `src` - Interleaved RGB bytes, at least `3 * npixels` long.
/// * `dst` - Interleaved output with the R and B channels swapped, at least `3 * npixels` long.
/// * `npixels` - Pixel count; zero is a no-op.
///
/// # Returns
///
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
///
/// Returns [`CudaColorError::Compile`] if neither kernel is available (the
/// NVRTC fallback failed to compile), [`CudaColorError::TooManyPixels`] if `3 * npixels`
/// exceeds `u32::MAX`, [`CudaColorError::SliceTooSmall`] if a buffer is short,
/// [`CudaColorError::Misaligned`] if `src` or `dst` is not 4-byte aligned (an
/// alias at an odd offset), or [`CudaColorError::Cuda`] if the launch fails.
pub fn launch_bgr_from_rgb_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    launch_bgr_from_rgb_u8_with(stream, src, dst, npixels, BgrU8Kernel::Auto)
}

/// Which RGB8 ↔ BGR8 kernel to launch; tests force the fallback.
#[derive(Clone, Copy)]
enum BgrU8Kernel {
    /// cuda-oxide, else NVRTC.
    Auto,
    /// NVRTC only. Only tests pick it.
    #[cfg_attr(not(test), allow(dead_code))]
    Nvrtc,
}

/// The kernel for `which`: under `Auto` the cuda-oxide one if it loads, else
/// the NVRTC one (compiled once, cached). Errors only if NVRTC fails.
fn bgr_from_rgb_u8_kernel(
    stream: &Arc<CudaStream>,
    which: BgrU8Kernel,
) -> Result<&'static CudaKernel, CudaColorError> {
    if let BgrU8Kernel::Auto = which {
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC; the
        // loader caches a permanent failure, so after one this is a lookup.
        if let Ok(k) = oxide::__private::kernel(stream, oxide::entry::BGR_FROM_RGB_U8) {
            return Ok(k);
        }
    }
    get_kernel(
        &BGR_FROM_RGB_U8,
        stream,
        BGR_FROM_RGB_U8_SRC,
        "bgr_from_rgb_u8",
    )
}

/// [`launch_bgr_from_rgb_u8`] with the kernel picked by `which`. Zero pixels
/// returns `Ok(())` without fetching a kernel.
fn launch_bgr_from_rgb_u8_with(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
    which: BgrU8Kernel,
) -> Result<(), CudaColorError> {
    // Before the kernel fetch, so zero pixels never loads or compiles one.
    if npixels == 0 {
        return Ok(());
    }
    let kernel = bgr_from_rgb_u8_kernel(stream, which)?;
    launch_map(kernel, stream, src, dst, npixels, 3, 3, PxPerThread::Four)
}

/// Launch RGB f32 ↔ BGR f32 channel swap (symmetric).
pub fn launch_bgr_from_rgb_f32(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    let kernel = get_kernel(
        &BGR_FROM_RGB_F32,
        stream,
        BGR_FROM_RGB_F32_SRC,
        "bgr_from_rgb_f32",
    )?;
    launch_map(kernel, stream, src, dst, npixels, 3, 3, PxPerThread::One)
}

/// Which 3→4 expansion to run.
#[derive(Clone, Copy)]
enum Expand {
    Rgba = 0,
    Bgra = 1,
}

/// The NVRTC u8 expansion (compiled once, cached) and the pixels each of its
/// threads handles.
fn expand_u8_nvrtc(
    stream: &Arc<CudaStream>,
    which: Expand,
) -> Result<(&'static CudaKernel, PxPerThread), CudaColorError> {
    let k = get_kernel_suite(
        &EXPAND_U8,
        stream,
        EXPAND_U8_SRC,
        EXPAND_U8_FNS,
        which as usize,
    )?;
    Ok((k, PxPerThread::One))
}

/// The u8 expansion to launch and the pixels each of its threads handles: the
/// cuda-oxide kernel if it loads, else [`expand_u8_nvrtc`]. Errors only if
/// NVRTC fails.
fn expand_u8_kernel(
    stream: &Arc<CudaStream>,
    which: Expand,
) -> Result<(&'static CudaKernel, PxPerThread), CudaColorError> {
    let entry = match which {
        Expand::Rgba => oxide::entry::RGBA_FROM_RGB_U8,
        Expand::Bgra => oxide::entry::BGRA_FROM_RGB_U8,
    };
    // Any oxide error (old GPU, stub PTX, failed load) means NVRTC; the loader
    // caches a permanent failure, so after one this is a lookup.
    match oxide::__private::kernel(stream, entry) {
        Ok(k) => Ok((k, PxPerThread::FourAnyAlign)),
        Err(_) => expand_u8_nvrtc(stream, which),
    }
}

fn launch_expand_u8(
    which: Expand,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    // Before the kernel fetch, so zero pixels never loads or compiles one.
    if npixels == 0 {
        return Ok(());
    }
    let (kernel, px_per_thread) = expand_u8_kernel(stream, which)?;
    launch_map(kernel, stream, src, dst, npixels, 3, 4, px_per_thread)
}

fn launch_expand_f32(
    which: Expand,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    let kernel = get_kernel_suite(
        &EXPAND_F32,
        stream,
        EXPAND_F32_SRC,
        EXPAND_F32_FNS,
        which as usize,
    )?;
    launch_map(kernel, stream, src, dst, npixels, 3, 4, PxPerThread::One)
}

/// Launch RGB8 → RGBA8 (append opaque alpha 255), bit-exact vs the CPU path.
///
/// The kernel is written in Rust (`kornia-oxide-kernels/device/src/color.rs`)
/// and expands 4 pixels per thread: in whole words, or byte by byte when `src`
/// or `dst` is not 4-byte aligned (an alias at an odd offset). On a GPU older
/// than sm_75, in a build without real PTX, or if that module fails to load,
/// the NVRTC kernel (one pixel per thread) runs instead.
///
/// # Arguments
///
/// * `stream` - Stream to launch on.
/// * `src` - Interleaved RGB bytes, at least `3 * npixels` long.
/// * `dst` - Interleaved RGBA output, at least `4 * npixels` long.
/// * `npixels` - Pixel count; zero is a no-op.
///
/// # Returns
///
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
///
/// Returns [`CudaColorError::Compile`] if neither kernel is available (the
/// NVRTC fallback failed to compile), [`CudaColorError::TooManyPixels`] if
/// `4 * npixels` exceeds `u32::MAX`, [`CudaColorError::SliceTooSmall`] if a
/// buffer is short, or [`CudaColorError::Cuda`] if the launch fails.
pub fn launch_rgba_from_rgb_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    launch_expand_u8(Expand::Rgba, stream, src, dst, npixels)
}

/// Launch RGB8 → BGRA8 (swap R/B, append opaque alpha 255). `dst` receives BGRA;
/// everything else is as in [`launch_rgba_from_rgb_u8`].
///
/// # Errors
///
/// As [`launch_rgba_from_rgb_u8`].
pub fn launch_bgra_from_rgb_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    launch_expand_u8(Expand::Bgra, stream, src, dst, npixels)
}

/// Launch RGB f32 → RGBA f32 (append opaque alpha 1.0).
pub fn launch_rgba_from_rgb_f32(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    launch_expand_f32(Expand::Rgba, stream, src, dst, npixels)
}

/// Launch RGB f32 → BGRA f32 (swap R/B, append opaque alpha 1.0).
pub fn launch_bgra_from_rgb_f32(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    launch_expand_f32(Expand::Bgra, stream, src, dst, npixels)
}

/// Launch RGBA8/BGRA8 → RGB8 with an optional uniform background blend.
///
/// Without a background the alpha channel is dropped, bit-exact vs the CPU
/// path. That kernel is written in Rust
/// (`kornia-oxide-kernels/device/src/color.rs`) and strips 4 pixels per thread:
/// in whole words, or byte by byte when `src` or `dst` is not 4-byte aligned
/// (an alias at an odd offset). On a GPU older than sm_75, in a build without
/// real PTX, or if that module fails to load, the NVRTC kernel (one pixel per
/// thread) runs instead.
///
/// With a background each channel is alpha-blended over it with the CPU path's
/// formula (f32 math, round-half-away-from-zero), always by an NVRTC kernel.
///
/// # Arguments
///
/// * `stream` - Stream to launch on.
/// * `src` - Interleaved 4-channel bytes, at least `4 * npixels` long.
/// * `dst` - Interleaved RGB output, at least `3 * npixels` long.
/// * `npixels` - Pixel count, at least one.
/// * `swapped` - `false` reads RGBA order, `true` reads BGRA.
/// * `background` - RGB color to blend over, or `None` to drop alpha.
///
/// # Returns
///
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
///
/// Returns [`CudaColorError::Cuda`] for zero pixels or if the launch fails,
/// [`CudaColorError::TooManyPixels`] if `4 * npixels` exceeds `u32::MAX`,
/// [`CudaColorError::SliceTooSmall`] if a buffer is short, or
/// [`CudaColorError::Compile`] if no kernel is available (NVRTC failed to
/// compile).
///
/// # Example
///
/// ```no_run
/// use kornia_imgproc::cuda::color::swizzle::launch_rgb_from_rgba_u8;
/// let stream = cudarc::driver::CudaContext::new(0)?.default_stream();
/// let npixels = 640 * 480;
/// let rgba = stream.alloc_zeros::<u8>(4 * npixels)?;
/// let mut rgb = stream.alloc_zeros::<u8>(3 * npixels)?;
/// launch_rgb_from_rgba_u8(&stream, &rgba, &mut rgb, npixels, false, None)?;
/// stream.synchronize()?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn launch_rgb_from_rgba_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
    swapped: bool,
    background: Option<[u8; 3]>,
) -> Result<(), CudaColorError> {
    let which = StripU8Kernel::Auto;
    launch_rgb_from_rgba_u8_with(stream, src, dst, npixels, swapped, background, which)
}

/// Which plain RGBA8/BGRA8 → RGB8 kernel to launch.
#[derive(Clone, Copy)]
enum StripU8Kernel {
    /// cuda-oxide, else NVRTC.
    Auto,
    /// NVRTC only. Only tests pick it.
    #[allow(dead_code)]
    Nvrtc,
}

/// The plain strip kernel for `which` (BGRA input if `swapped`) and the pixels
/// each of its threads handles: under `Auto` the cuda-oxide one if it loads,
/// else the NVRTC one (compiled once, cached). Errors only if NVRTC fails.
fn strip_u8_kernel(
    stream: &Arc<CudaStream>,
    swapped: bool,
    which: StripU8Kernel,
) -> Result<(&'static CudaKernel, PxPerThread), CudaColorError> {
    // `index` is the position in `STRIP_U8_FNS`.
    let (entry, index) = if swapped {
        (oxide::entry::RGB_FROM_BGRA_U8, 1)
    } else {
        (oxide::entry::RGB_FROM_RGBA_U8, 0)
    };
    if let StripU8Kernel::Auto = which {
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC; the
        // loader caches a permanent failure, so after one this is a lookup.
        if let Ok(k) = oxide::__private::kernel(stream, entry) {
            return Ok((k, PxPerThread::Four));
        }
    }
    let k = get_kernel_suite(&STRIP_U8, stream, STRIP_U8_SRC, STRIP_U8_FNS, index)?;
    Ok((k, PxPerThread::One))
}

/// [`launch_rgb_from_rgba_u8`] with the plain kernel picked by `which`; a
/// background always takes the NVRTC blend kernel. Bad counts and short slices
/// fail before a kernel is fetched.
fn launch_rgb_from_rgba_u8_with(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
    swapped: bool,
    background: Option<[u8; 3]>,
    which: StripU8Kernel,
) -> Result<(), CudaColorError> {
    // A zero-thread grid is a launch error; fail before the kernel fetch.
    if npixels == 0 {
        return Err(CudaColorError::Cuda(
            "rgb_from_rgba requires at least one pixel".into(),
        ));
    }
    // Every kernel here indexes `src` in u32 (`4 * i`).
    let src_len = npixels
        .checked_mul(4)
        .filter(|&e| e <= u32::MAX as usize)
        .ok_or(CudaColorError::TooManyPixels { npixels })?;
    check_len("src", src.len(), src_len)?;
    check_len("dst", dst.len(), npixels * 3)?;
    let n = npixels as u32;

    if let Some(bg) = background {
        // rgb_from_rgba_bg_u8 or rgb_from_bgra_bg_u8 in `STRIP_U8_FNS`.
        let index = if swapped { 3 } else { 2 };
        let kernel = get_kernel_suite(&STRIP_U8, stream, STRIP_U8_SRC, STRIP_U8_FNS, index)?;
        let [bg_r, bg_g, bg_b] = bg.map(u32::from);
        kernel
            .launch_builder(stream)
            .arg(src)
            .arg(dst)
            .arg(&n)
            .arg(&bg_r)
            .arg(&bg_g)
            .arg(&bg_b)
            .launch_1d(n)?;
        return Ok(());
    }

    let (kernel, px_per_thread) = strip_u8_kernel(stream, swapped, which)?;
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&n)
        .launch_1d(px_per_thread.threads(n))?;
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod expand_tests;

#[cfg(all(test, feature = "cuda"))]
mod strip_tests;

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::cuda::color::test_utils::{default_stream, pattern_u8};

    #[test]
    fn bgr_swap_u8_bit_exact_vs_cpu() {
        let stream = default_stream();
        let n = 37 * 23;
        let src = pattern_u8(n * 3);
        let mut cpu = vec![0u8; n * 3];
        crate::color::rgb::kernels::bgr_from_rgb_u8(&src, &mut cpu, n);

        let d_src = stream.clone_htod(&src).unwrap();
        let mut d_dst = stream.alloc_zeros::<u8>(n * 3).unwrap();
        launch_bgr_from_rgb_u8(&stream, &d_src, &mut d_dst, n).unwrap();
        let gpu: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(gpu, cpu);
    }

    /// Public launcher vs the CPU path, byte for byte: every `n mod 4` tail, a
    /// 640x480 and an HD sweep over many blocks, no write past `npixels` into a
    /// sentinel-filled oversized `dst`; then image shapes (1xN, Nx1, odd,
    /// several blocks) through device `ConvertColor`, both Rgb8 -> Bgr8 and
    /// Bgr8 -> Rgb8 (one launcher serves both).
    #[test]
    fn bgr_from_rgb_u8_bit_exact() {
        use crate::color::ConvertColor;
        use kornia_image::color_spaces::{Bgr8, Rgb8};
        use kornia_image::ImageSize;

        const PAD: usize = 9;
        const SENTINEL: u8 = 0xAB;
        let stream = default_stream();

        for n in (1..=8).chain([1023, 37 * 23, 640 * 480, 1920 * 1080 + 3]) {
            let src = pattern_u8(n * 3);
            let mut cpu = vec![0u8; n * 3];
            crate::color::rgb::kernels::bgr_from_rgb_u8(&src, &mut cpu, n);

            let d_src = stream.clone_htod(&src).unwrap();
            let mut d_dst = stream.clone_htod(&vec![SENTINEL; n * 3 + PAD]).unwrap();
            launch_bgr_from_rgb_u8(&stream, &d_src, &mut d_dst, n).unwrap();
            let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
            stream.synchronize().unwrap();
            assert!(
                out[n * 3..].iter().all(|&b| b == SENTINEL),
                "wrote past npixels (n={n})"
            );
            assert_eq!(out[..n * 3], cpu[..], "GPU vs CPU (n={n})");
        }

        for (width, height) in [
            (1, 1),
            (1, 7),
            (7, 1),
            (1, 4099),
            (4099, 1),
            (33, 17),
            (255, 3),
            (1025, 1),
        ] {
            let size = ImageSize { width, height };
            let data = pattern_u8(width * height * 3);

            let rgb = Rgb8::from_size_vec(size, data.clone()).unwrap();
            let mut cpu = Bgr8::from_size_val(size, 0).unwrap();
            rgb.convert(&mut cpu).unwrap();
            let mut gpu = Bgr8::zeros_cuda(size, &stream).unwrap();
            rgb.to_cuda(&stream).unwrap().convert(&mut gpu).unwrap();
            let gpu = gpu.to_host(&stream).unwrap();
            assert_eq!(gpu.as_slice(), cpu.as_slice(), "rgb->bgr {width}x{height}");

            let bgr = Bgr8::from_size_vec(size, data).unwrap();
            let mut cpu = Rgb8::from_size_val(size, 0).unwrap();
            bgr.convert(&mut cpu).unwrap();
            let mut gpu = Rgb8::zeros_cuda(size, &stream).unwrap();
            bgr.to_cuda(&stream).unwrap().convert(&mut gpu).unwrap();
            let gpu = gpu.to_host(&stream).unwrap();
            assert_eq!(gpu.as_slice(), cpu.as_slice(), "bgr->rgb {width}x{height}");
        }
    }

    /// Zero pixels is a no-op; a pixel count whose byte count wraps `usize` or
    /// passes `u32::MAX` is an error, not a launch.
    #[test]
    fn bgr_from_rgb_u8_degenerate_npixels() {
        const SENTINEL: u8 = 0xAB;
        let stream = default_stream();
        let d_src = stream.clone_htod(&[7u8; 12]).unwrap();
        let mut d_dst = stream.clone_htod(&[SENTINEL; 12]).unwrap();

        launch_bgr_from_rgb_u8(&stream, &d_src, &mut d_dst, 0).unwrap();
        let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out, [SENTINEL; 12], "zero pixels must not write");

        // The first wraps 3 * n to 2.
        for n in [usize::MAX / 3 + 1, u32::MAX as usize / 3 + 1] {
            assert!(
                matches!(
                    launch_bgr_from_rgb_u8(&stream, &d_src, &mut d_dst, n),
                    Err(CudaColorError::TooManyPixels { npixels }) if npixels == n
                ),
                "n={n} must be rejected"
            );
        }
        // The inclusive edge (3 * n == u32::MAX) passes the range check and
        // stops at the length check.
        let n = u32::MAX as usize / 3;
        assert!(
            matches!(
                launch_bgr_from_rgb_u8(&stream, &d_src, &mut d_dst, n),
                Err(CudaColorError::SliceTooSmall { what: "src", .. })
            ),
            "n={n} must reach the length check"
        );
    }

    /// The NVRTC fallback (pre-sm_75 GPUs, stub PTX, a failed module load),
    /// forced here, matches the CPU path byte for byte on every tail.
    #[test]
    fn bgr_from_rgb_u8_nvrtc_fallback_bit_exact() {
        let stream = default_stream();
        for n in [1, 2, 3, 4, 5, 7, 8, 1023, 37 * 23, 640 * 480 + 1] {
            let src = pattern_u8(n * 3);
            let mut cpu = vec![0u8; n * 3];
            crate::color::rgb::kernels::bgr_from_rgb_u8(&src, &mut cpu, n);

            let d_src = stream.clone_htod(&src).unwrap();
            let mut d_dst = stream.alloc_zeros::<u8>(n * 3).unwrap();
            launch_bgr_from_rgb_u8_with(&stream, &d_src, &mut d_dst, n, BgrU8Kernel::Nvrtc)
                .unwrap();
            let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(out, cpu, "NVRTC vs CPU (n={n})");
        }
    }

    /// `Auto` picks the cuda-oxide kernel when it loads, and the NVRTC one
    /// otherwise (stub PTX, GPU older than the PTX target, failed load).
    #[test]
    fn bgr_from_rgb_u8_kernel_selection() {
        let stream = default_stream();
        // Looked up first: the loader caches a successful load, so `Auto` must
        // then return it. A failure that is not permanent is retried, so after
        // an error either kernel is a valid outcome.
        let loaded = oxide::__private::kernel(&stream, oxide::entry::BGR_FROM_RGB_U8);
        let auto = bgr_from_rgb_u8_kernel(&stream, BgrU8Kernel::Auto).unwrap();
        let nvrtc = bgr_from_rgb_u8_kernel(&stream, BgrU8Kernel::Nvrtc).unwrap();
        if let Ok(k) = loaded {
            assert!(std::ptr::eq(auto, k) && !std::ptr::eq(auto, nvrtc));
        }
        if oxide::IS_STUB {
            assert!(std::ptr::eq(auto, nvrtc));
        }
    }

    /// A slice aliasing an allocation at an odd offset (as `from_dlpack` builds
    /// for a sliced tensor) is rejected before the word loads would fault.
    #[test]
    fn bgr_from_rgb_u8_misaligned_alias() {
        use cudarc::driver::DevicePtr;
        let stream = default_stream();
        let d_src = stream.clone_htod(&[7u8; 64]).unwrap();
        let d_dst = stream.clone_htod(&[0u8; 64]).unwrap();
        let src_base = d_src.device_ptr(&stream).0;
        let dst_base = d_dst.device_ptr(&stream).0;
        for (src_off, dst_off, what) in [(9, 0, "src"), (0, 1, "dst")] {
            // SAFETY: both aliases stay inside the live allocations above and
            // are leaked below, so they never free memory they do not own.
            let src = unsafe { stream.upgrade_device_ptr::<u8>(src_base + src_off, 48) };
            // SAFETY: as above, for the destination alias.
            let mut dst = unsafe { stream.upgrade_device_ptr::<u8>(dst_base + dst_off, 48) };
            let r = launch_bgr_from_rgb_u8(&stream, &src, &mut dst, 16);
            src.leak();
            dst.leak();
            assert!(
                matches!(r, Err(CudaColorError::Misaligned { what: w, .. }) if w == what),
                "{what} offset: {r:?}"
            );
        }
        stream.synchronize().unwrap();
    }

    #[test]
    fn expand_and_strip_u8_bit_exact_vs_cpu() {
        let stream = default_stream();
        // Cross the 16-bit pixel-index boundary and leave a partial last block.
        let n = (1 << 16) + 3;
        let rgb = pattern_u8(n * 3);

        // RGB → RGBA / BGRA
        type Launch = fn(
            &Arc<CudaStream>,
            &CudaSlice<u8>,
            &mut CudaSlice<u8>,
            usize,
        ) -> Result<(), CudaColorError>;
        type CpuFn = fn(&[u8], &mut [u8], usize);
        for (launch, cpu_fn) in [
            (
                launch_rgba_from_rgb_u8 as Launch,
                crate::color::rgb::kernels::rgba_from_rgb_u8 as CpuFn,
            ),
            (
                launch_bgra_from_rgb_u8 as Launch,
                crate::color::rgb::kernels::bgra_from_rgb_u8 as CpuFn,
            ),
        ] {
            let mut cpu = vec![0u8; n * 4];
            cpu_fn(&rgb, &mut cpu, n);
            let d_src = stream.clone_htod(&rgb).unwrap();
            let mut d_dst = stream.alloc_zeros::<u8>(n * 4).unwrap();
            launch(&stream, &d_src, &mut d_dst, n).unwrap();
            let gpu: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(gpu, cpu);
        }

        // RGBA → RGB (drop alpha) — plain 4→3 copy.
        let rgba = pattern_u8(n * 4);
        let d_src = stream.clone_htod(&rgba).unwrap();
        let mut d_dst = stream.alloc_zeros::<u8>(n * 3).unwrap();
        launch_rgb_from_rgba_u8(&stream, &d_src, &mut d_dst, n, false, None).unwrap();
        let gpu: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        for i in 0..n {
            assert_eq!(&gpu[i * 3..i * 3 + 3], &rgba[i * 4..i * 4 + 3]);
        }
    }

    #[test]
    fn strip_with_background_close_to_cpu_blend() {
        let stream = default_stream();
        let n = 64 * 64;
        let rgba = pattern_u8(n * 4);
        let bg = [10u8, 200, 45];

        // Oracle = the production CPU path, so the GPU is always validated
        // against whatever blend semantics ship.
        use kornia_image::{Image, ImageSize};
        let size = ImageSize {
            width: 64,
            height: 64,
        };
        let src_img = Image::<u8, 4>::new(size, rgba.clone()).unwrap();
        let mut cpu_img = Image::<u8, 3>::from_size_val(size, 0).unwrap();
        crate::color::rgb_from_rgba(&src_img, &mut cpu_img, Some(bg)).unwrap();
        let cpu = cpu_img.as_slice().to_vec();

        let d_src = stream.clone_htod(&rgba).unwrap();
        let mut d_dst = stream.alloc_zeros::<u8>(n * 3).unwrap();
        launch_rgb_from_rgba_u8(&stream, &d_src, &mut d_dst, n, false, Some(bg)).unwrap();
        let gpu: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();

        // FMA contraction on the device may shift a round-to-nearest tie by 1.
        let max_diff = gpu
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (*a as i16 - *b as i16).unsigned_abs())
            .max()
            .unwrap();
        assert!(max_diff <= 1, "background blend differs by {max_diff} > 1");
    }
}
