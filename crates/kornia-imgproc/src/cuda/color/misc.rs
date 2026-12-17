//! CUDA kernels for miscellaneous color ops: sepia and colormap application.
//!
//! Sepia u8 mirrors the CPU Q8 fixed-point path bit-for-bit
//! (`color/sepia.rs::sepia_u8_scalar`); sepia f32 mirrors the shared
//! `matrix3_affine_f32` MAC (`b + m0·c0 + m1·c1 + m2·c2` evaluation order).
//!
//! Colormap passes the 256-entry LUT as a device buffer of `u32` words packed
//! `0x00BBGGRR` (the CPU AVX2 gather layout, `color/colormap.rs`). Uploaded
//! LUTs are cached per `(ColormapType, device ordinal)` — 21 maps × 1 KiB max.
//! The colormap kernel is a cuda-oxide kernel
//! (`kornia-oxide-kernels/device/src/color.rs`), with the NVRTC kernel below
//! as the fallback; sepia is NVRTC.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

pub use crate::color::ColormapType;

use super::{check_len, get_kernel, launch_map, CudaColorError, KernelCell, PxPerThread};

// Word-vectorized 4 px/thread; Q8 coefficients round(coeff*256) — matches
// color/sepia.rs::Q bit-for-bit.
static SEPIA_U8_SRC: &str = r#"
__device__ __forceinline__ void sepia_px(
    unsigned int r, unsigned int g, unsigned int b,
    unsigned int* rr, unsigned int* gg, unsigned int* bb)
{
    *rr = min((101u * r + 197u * g + 48u * b + 128u) >> 8, 255u);
    *gg = min(( 89u * r + 176u * g + 43u * b + 128u) >> 8, 255u);
    *bb = min(( 70u * r + 137u * g + 34u * b + 128u) >> 8, 255u);
}

extern "C" __global__ void sepia_from_rgb_u8(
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
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sepia_px(r[k], g[k], b[k], &r[k], &g[k], &b[k]);
        }
        store_c3_quad((unsigned int*)dst, q, r, g, b);
    } else {
        for (unsigned int i = p; i < npixels; ++i) {
            unsigned int s = i * 3u;
            unsigned int rr, gg, bb;
            sepia_px(__ldg(&src[s]), __ldg(&src[s + 1u]), __ldg(&src[s + 2u]),
                     &rr, &gg, &bb);
            dst[s] = (unsigned char)rr;
            dst[s + 1u] = (unsigned char)gg;
            dst[s + 2u] = (unsigned char)bb;
        }
    }
}
"#;

static SEPIA_F32_SRC: &str = r#"
extern "C" __global__ void sepia_from_rgb_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int b = i * 3u;
    float r  = __ldg(&src[b]);
    float g  = __ldg(&src[b + 1u]);
    float bl = __ldg(&src[b + 2u]);
    // Same MAC order as matrix3_affine_f32 with SEPIA_M and zero offset.
    dst[b]      = 0.393f * r + 0.769f * g + 0.189f * bl;
    dst[b + 1u] = 0.349f * r + 0.686f * g + 0.168f * bl;
    dst[b + 2u] = 0.272f * r + 0.534f * g + 0.131f * bl;
}
"#;

static SEPIA_U8: KernelCell = KernelCell::new();
static SEPIA_F32: KernelCell = KernelCell::new();

/// Launch sepia tone on RGB8 (Q8 fixed point, bit-exact vs CPU;
/// word-vectorized 4 px/thread).
///
/// # Arguments
///
/// * `stream` - Stream to launch on.
/// * `src` - Interleaved RGB bytes, at least `3 * npixels` long.
/// * `dst` - Interleaved sepia RGB output, at least `3 * npixels` long.
/// * `npixels` - Pixel count; zero is a no-op.
///
/// # Returns
///
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
///
/// [`CudaColorError::TooManyPixels`] if `3 * npixels` exceeds `u32::MAX`,
/// [`CudaColorError::SliceTooSmall`] if a buffer is short,
/// [`CudaColorError::Misaligned`] if `src` or `dst` is not 4-byte aligned (an
/// alias at an odd offset), or a compile or launch error.
pub fn launch_sepia_from_rgb_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    let kernel = get_kernel(&SEPIA_U8, stream, SEPIA_U8_SRC, "sepia_from_rgb_u8")?;
    launch_map(kernel, stream, src, dst, npixels, 3, 3, PxPerThread::Four)
}

/// Launch sepia tone on RGB f32 (linear matrix, no clamp — like the CPU path).
pub fn launch_sepia_from_rgb_f32(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    let kernel = get_kernel(&SEPIA_F32, stream, SEPIA_F32_SRC, "sepia_from_rgb_f32")?;
    launch_map(kernel, stream, src, dst, npixels, 3, 3, PxPerThread::One)
}

// The fallback for the cuda-oxide kernel, one pixel per thread, for GPUs
// older than sm_75 (Maxwell/Pascal, e.g. Jetson Nano/TX2) and builds without
// real PTX. Unchanged from before the port.
static COLORMAP_SRC: &str = r#"
extern "C" __global__ void apply_colormap_u8(
    const unsigned char* __restrict__ src,
    const unsigned int* __restrict__ lut,   // 256 x 0x00BBGGRR words
    unsigned char* __restrict__ dst,
    unsigned int npixels)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npixels) return;
    unsigned int w = __ldg(&lut[__ldg(&src[i])]);
    unsigned int d = i * 3u;
    dst[d]      = (unsigned char)(w & 0xFFu);
    dst[d + 1u] = (unsigned char)((w >> 8) & 0xFFu);
    dst[d + 2u] = (unsigned char)((w >> 16) & 0xFFu);
}
"#;

static COLORMAP_KERNEL: KernelCell = KernelCell::new();

/// Device-resident packed LUTs, keyed by (colormap, device ordinal).
type LutCache = Mutex<HashMap<(ColormapType, usize), Arc<CudaSlice<u32>>>>;
static LUT_CACHE: OnceLock<LutCache> = OnceLock::new();

fn device_lut(
    stream: &Arc<CudaStream>,
    colormap: ColormapType,
) -> Result<Arc<CudaSlice<u32>>, CudaColorError> {
    let key = (colormap, stream.context().ordinal());
    let mut cache = LUT_CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("colormap LUT cache mutex poisoned");
    if let Some(lut) = cache.get(&key) {
        return Ok(lut.clone());
    }
    // Pack the three channel LUTs into 0x00BBGGRR words (CPU AVX2 layout).
    let lut = colormap.lut();
    let mut packed = [0u32; 256];
    for (i, w) in packed.iter_mut().enumerate() {
        *w = (lut.r[i] as u32) | ((lut.g[i] as u32) << 8) | ((lut.b[i] as u32) << 16);
    }
    let dev = Arc::new(
        stream
            .clone_htod(&packed)
            .map_err(|e| CudaColorError::Cuda(e.to_string()))?,
    );
    cache.insert(key, dev.clone());
    Ok(dev)
}

/// Apply one of the 21 OpenCV colormaps to a Gray8 device buffer, producing
/// RGB8. Bit-exact vs the CPU LUT path (a table lookup has no rounding).
///
/// The kernel is written in Rust (`kornia-oxide-kernels/device/src/color.rs`)
/// and moves 4 pixels per thread in whole words. On a GPU older than sm_75, in
/// a build without real PTX, if that module fails to load, or when `src` or
/// `dst` is not 4-byte aligned (an alias at an odd offset), the NVRTC kernel
/// (one pixel per thread) runs instead.
///
/// # Arguments
///
/// * `stream` - Stream to launch on.
/// * `src` - Gray bytes, at least `npixels` long.
/// * `dst` - Interleaved RGB output, at least `3 * npixels` long.
/// * `npixels` - Pixel count, at least one.
/// * `colormap` - The colormap to apply.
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
/// or [`CudaColorError::Cuda`] for zero pixels or if the LUT upload or the
/// launch fails.
pub fn launch_apply_colormap_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
    colormap: ColormapType,
) -> Result<(), CudaColorError> {
    launch_apply_colormap_u8_with(stream, src, dst, npixels, colormap, ColormapKernel::Auto)
}

/// Which colormap kernel to launch.
#[derive(Clone, Copy)]
enum ColormapKernel {
    /// cuda-oxide, else NVRTC.
    Auto,
    /// NVRTC only: unaligned buffers, and tests that force the fallback.
    Nvrtc,
}

// Pixels per thread of the last colormap launch on this thread, so tests can
// tell which kernel the public launcher ran.
#[cfg(test)]
thread_local! {
    static LAST_LAUNCH: std::cell::Cell<Option<PxPerThread>> =
        const { std::cell::Cell::new(None) };
}

/// The kernel for `which` and the pixels each of its threads handles: under
/// `Auto` the cuda-oxide one if it loads, else the NVRTC one (compiled once,
/// cached). Errors only if NVRTC fails.
fn apply_colormap_u8_kernel(
    stream: &Arc<CudaStream>,
    which: ColormapKernel,
) -> Result<(&'static CudaKernel, PxPerThread), CudaColorError> {
    if let ColormapKernel::Auto = which {
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC; the
        // loader caches a permanent failure, so after one this is a lookup.
        if let Ok(k) = oxide::__private::kernel(stream, oxide::entry::APPLY_COLORMAP_U8) {
            return Ok((k, PxPerThread::Four));
        }
    }
    let k = get_kernel(&COLORMAP_KERNEL, stream, COLORMAP_SRC, "apply_colormap_u8")?;
    Ok((k, PxPerThread::One))
}

/// [`launch_apply_colormap_u8`] with the kernel picked by `which`. Zero pixels
/// fails before a LUT is uploaded or a kernel fetched.
fn launch_apply_colormap_u8_with(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
    colormap: ColormapType,
    which: ColormapKernel,
) -> Result<(), CudaColorError> {
    // Both kernels index `dst` in u32 (`3 * i`).
    let dst_len = npixels
        .checked_mul(3)
        .filter(|&e| e <= u32::MAX as usize)
        .ok_or(CudaColorError::TooManyPixels { npixels })?;
    check_len("src", src.len(), npixels)?;
    check_len("dst", dst.len(), dst_len)?;
    // A zero-thread grid is a launch error, as it was before the port; fail
    // here, before the LUT upload and the kernel fetch.
    if npixels == 0 {
        return Err(CudaColorError::Cuda(
            "apply_colormap requires at least one pixel".into(),
        ));
    }
    // One device_ptr per slice, as in `launch_map`: the pointers checked are
    // the ones launched.
    let (src_ptr, _src_sync) = src.device_ptr(stream);
    let (dst_ptr, _dst_sync) = dst.device_ptr_mut(stream);
    // The oxide kernel moves whole u32 words; an unaligned alias takes the
    // NVRTC kernel, which reads and writes bytes.
    let which = if (src_ptr | dst_ptr).is_multiple_of(4) {
        which
    } else {
        ColormapKernel::Nvrtc
    };
    let lut = device_lut(stream, colormap)?;
    let (kernel, px_per_thread) = apply_colormap_u8_kernel(stream, which)?;
    let n = npixels as u32;
    let threads = match px_per_thread {
        PxPerThread::One => n,
        PxPerThread::Four => n.div_ceil(4),
    };
    kernel
        .launch_builder(stream)
        .arg(&src_ptr)
        .arg(lut.as_ref())
        .arg(&dst_ptr)
        .arg(&n)
        .launch_1d(threads)?;
    #[cfg(test)]
    LAST_LAUNCH.set(Some(px_per_thread));
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::cuda::color::test_utils::{default_stream, pattern_u8};
    use kornia_image::{Image, ImageError, ImageSize};

    const COLORMAPS: [ColormapType; 4] = [
        ColormapType::Jet,
        ColormapType::Viridis,
        ColormapType::Turbo,
        ColormapType::Twilight,
    ];
    /// Every `n mod 4` tail, block edges, 640x480 and an HD frame (+3).
    fn sizes() -> impl Iterator<Item = usize> {
        (1..=8).chain([255, 256, 257, 1023, 640 * 480, 1920 * 1080 + 3])
    }

    /// The CPU path's output for `gray`: the public `apply_colormap` on a
    /// `gray.len()` x 1 image.
    fn cpu_colormap(gray: &[u8], colormap: ColormapType) -> Vec<u8> {
        let size = ImageSize {
            width: gray.len(),
            height: 1,
        };
        let src = Image::<u8, 1>::new(size, gray.to_vec()).unwrap();
        let mut dst = Image::<u8, 3>::from_size_val(size, 0).unwrap();
        crate::color::apply_colormap(&src, &mut dst, colormap).unwrap();
        dst.as_slice().to_vec()
    }

    /// `launch` on `gray` into a `dst` with sentinel bytes past `3 * n`, which
    /// must stay untouched; returns the `3 * n` RGB bytes.
    fn gpu_colormap(
        gray: &[u8],
        launch: impl Fn(
            &Arc<CudaStream>,
            &CudaSlice<u8>,
            &mut CudaSlice<u8>,
            usize,
        ) -> Result<(), CudaColorError>,
    ) -> Vec<u8> {
        const PAD: usize = 9;
        const SENTINEL: u8 = 0xAB;
        let stream = default_stream();
        let n = gray.len();
        let d_src = stream.clone_htod(gray).unwrap();
        let mut d_dst = stream.clone_htod(&vec![SENTINEL; n * 3 + PAD]).unwrap();
        launch(&stream, &d_src, &mut d_dst, n).unwrap();
        let mut out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        assert!(
            out[n * 3..].iter().all(|&b| b == SENTINEL),
            "wrote past npixels (n={n})"
        );
        out.truncate(n * 3);
        out
    }

    /// Whether the last colormap launch on this thread ran the cuda-oxide
    /// kernel (4 px/thread) or the NVRTC one (1 px/thread).
    fn last_launch_was_oxide() -> bool {
        match LAST_LAUNCH.get() {
            Some(PxPerThread::Four) => true,
            Some(PxPerThread::One) => false,
            None => panic!("no colormap launch on this thread"),
        }
    }

    /// Every index 0..=255, then 37x23 `pattern_u8` bytes.
    fn every_index() -> Vec<u8> {
        (0..=255).chain(pattern_u8(37 * 23)).collect()
    }

    /// Public launcher vs the CPU path, byte for byte: every index under
    /// four colormaps; `sizes()` with no write past `3 * npixels`; then image
    /// shapes (1xN, Nx1, odd, several blocks, HD) through device
    /// `apply_colormap`. With real PTX on sm_75 or newer, every launch must
    /// have run the cuda-oxide kernel: a failed module load fails this test
    /// instead of passing on the NVRTC fallback.
    #[test]
    fn apply_colormap_u8_bit_exact() {
        let stream = default_stream();
        let want_oxide =
            !oxide::IS_STUB && stream.context().compute_capability().unwrap() >= oxide::MIN_SM;
        let gray = every_index();
        for cm in COLORMAPS {
            let gpu = gpu_colormap(&gray, |s, src, dst, n| {
                launch_apply_colormap_u8(s, src, dst, n, cm)
            });
            assert_eq!(gpu, cpu_colormap(&gray, cm), "GPU vs CPU ({cm:?})");
            assert_eq!(last_launch_was_oxide(), want_oxide, "kernel run ({cm:?})");
        }
        let cm = ColormapType::Turbo;
        for n in sizes() {
            let gray = pattern_u8(n);
            let gpu = gpu_colormap(&gray, |s, src, dst, n| {
                launch_apply_colormap_u8(s, src, dst, n, cm)
            });
            assert_eq!(gpu, cpu_colormap(&gray, cm), "GPU vs CPU (n={n})");
            assert_eq!(last_launch_was_oxide(), want_oxide, "kernel run (n={n})");
        }

        for (width, height) in [
            (1, 1),
            (1, 7),
            (7, 1),
            (1, 4099),
            (4099, 1),
            (33, 17),
            (255, 3),
            (1919, 1081),
        ] {
            let size = ImageSize { width, height };
            let src = Image::<u8, 1>::new(size, pattern_u8(width * height)).unwrap();
            let mut cpu = Image::<u8, 3>::from_size_val(size, 0).unwrap();
            crate::color::apply_colormap(&src, &mut cpu, cm).unwrap();
            let mut gpu = Image::<u8, 3>::zeros_cuda(size, &stream).unwrap();
            crate::color::apply_colormap(&src.to_cuda(&stream).unwrap(), &mut gpu, cm).unwrap();
            let gpu = gpu.to_host_image(&stream).unwrap();
            assert_eq!(gpu.as_slice(), cpu.as_slice(), "{width}x{height}");
            assert_eq!(last_launch_was_oxide(), want_oxide, "{width}x{height}");
        }
    }

    /// Device images with the same pixel count but different shapes are
    /// rejected before a launch, and `dst` is not written.
    #[test]
    fn apply_colormap_u8_shape_mismatch() {
        const SENTINEL: u8 = 0xAB;
        let stream = default_stream();
        let wide = ImageSize {
            width: 3,
            height: 2,
        };
        let tall = ImageSize {
            width: 2,
            height: 3,
        };
        let src = Image::<u8, 1>::new(wide, pattern_u8(6)).unwrap();
        let src = src.to_cuda(&stream).unwrap();
        let dst = Image::<u8, 3>::from_size_val(tall, SENTINEL).unwrap();
        let mut dst = dst.to_cuda(&stream).unwrap();
        let r = crate::color::apply_colormap(&src, &mut dst, ColormapType::Jet);
        assert!(
            matches!(r, Err(ImageError::InvalidImageSize(3, 2, 2, 3))),
            "{r:?}"
        );
        let dst = dst.to_host_image(&stream).unwrap();
        assert!(dst.as_slice().iter().all(|&b| b == SENTINEL));
    }

    /// Zero pixels, and a pixel count whose byte count wraps `usize` or passes
    /// `u32::MAX`, are errors, not launches; none of them writes `dst`.
    #[test]
    fn apply_colormap_u8_degenerate_npixels() {
        const SENTINEL: u8 = 0xAB;
        let cm = ColormapType::Jet;
        let stream = default_stream();
        let d_src = stream.clone_htod(&[7u8; 4]).unwrap();
        let mut d_dst = stream.clone_htod(&[SENTINEL; 12]).unwrap();

        assert!(
            matches!(
                launch_apply_colormap_u8(&stream, &d_src, &mut d_dst, 0, cm),
                Err(CudaColorError::Cuda(_))
            ),
            "zero pixels must be rejected"
        );

        // The first wraps 3 * n to 2.
        for n in [usize::MAX / 3 + 1, u32::MAX as usize / 3 + 1] {
            assert!(
                matches!(
                    launch_apply_colormap_u8(&stream, &d_src, &mut d_dst, n, cm),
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
                launch_apply_colormap_u8(&stream, &d_src, &mut d_dst, n, cm),
                Err(CudaColorError::SliceTooSmall { what: "src", .. })
            ),
            "n={n} must reach the length check"
        );
        let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out, [SENTINEL; 12], "a rejected launch must not write");
    }

    /// The NVRTC fallback (pre-sm_75 GPUs, stub PTX, a failed module load),
    /// forced here, matches the CPU path byte for byte on every index and
    /// on `sizes()`.
    #[test]
    fn apply_colormap_u8_nvrtc_fallback_bit_exact() {
        let nvrtc = ColormapKernel::Nvrtc;
        let gray = every_index();
        for cm in COLORMAPS {
            let gpu = gpu_colormap(&gray, |s, src, dst, n| {
                launch_apply_colormap_u8_with(s, src, dst, n, cm, nvrtc)
            });
            assert_eq!(gpu, cpu_colormap(&gray, cm), "NVRTC vs CPU ({cm:?})");
        }
        let cm = ColormapType::Turbo;
        for n in sizes() {
            let gray = pattern_u8(n);
            let gpu = gpu_colormap(&gray, |s, src, dst, n| {
                launch_apply_colormap_u8_with(s, src, dst, n, cm, nvrtc)
            });
            assert_eq!(gpu, cpu_colormap(&gray, cm), "NVRTC vs CPU (n={n})");
        }
    }

    /// `Auto` picks the cuda-oxide kernel (4 px/thread) when it loads, and the
    /// NVRTC one (1 px/thread) without real PTX.
    #[test]
    fn apply_colormap_u8_kernel_selection() {
        let stream = default_stream();
        // First, so a successful load is cached before `Auto` asks for it.
        let loaded = oxide::__private::kernel(&stream, oxide::entry::APPLY_COLORMAP_U8);
        let (auto, auto_px) = apply_colormap_u8_kernel(&stream, ColormapKernel::Auto).unwrap();
        let (nvrtc, nvrtc_px) = apply_colormap_u8_kernel(&stream, ColormapKernel::Nvrtc).unwrap();
        assert!(matches!(nvrtc_px, PxPerThread::One));
        if let Ok(k) = loaded {
            assert!(std::ptr::eq(auto, k) && !std::ptr::eq(auto, nvrtc));
            assert!(matches!(auto_px, PxPerThread::Four));
        }
        if oxide::IS_STUB {
            assert!(std::ptr::eq(auto, nvrtc), "stub PTX must use NVRTC");
        }
    }

    /// Slices aliasing allocations at unaligned offsets (as `from_dlpack`
    /// builds for a sliced tensor) take the NVRTC kernel from the public
    /// launcher and match the CPU path, and nothing outside `dst` is written.
    #[test]
    fn apply_colormap_u8_misaligned_alias() {
        const SENTINEL: u8 = 0xAB;
        // Several quads and a tail.
        let n: usize = 37;
        let cm = ColormapType::Jet;
        let stream = default_stream();
        let gray = pattern_u8(n + 4);
        for (src_off, dst_off) in [(1usize, 0usize), (0, 1), (3, 2)] {
            let d_src = stream.clone_htod(&gray).unwrap();
            let d_dst = stream.clone_htod(&vec![SENTINEL; 3 * n + 4]).unwrap();
            let src_base = d_src.device_ptr(&stream).0;
            let dst_base = d_dst.device_ptr(&stream).0;
            // SAFETY: both aliases stay inside the live allocations above and
            // are leaked below, so they never free memory they do not own.
            let src = unsafe { stream.upgrade_device_ptr::<u8>(src_base + src_off as u64, n) };
            // SAFETY: as above, for the destination alias.
            let mut dst =
                unsafe { stream.upgrade_device_ptr::<u8>(dst_base + dst_off as u64, 3 * n) };
            let r = launch_apply_colormap_u8(&stream, &src, &mut dst, n, cm);
            src.leak();
            dst.leak();
            r.unwrap();
            assert!(
                !last_launch_was_oxide(),
                "unaligned buffers must take NVRTC"
            );
            let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
            stream.synchronize().unwrap();
            let (head, rest) = out.split_at(dst_off);
            let (rgb, tail) = rest.split_at(3 * n);
            let case = format!("offsets ({src_off}, {dst_off})");
            assert_eq!(rgb, cpu_colormap(&gray[src_off..src_off + n], cm), "{case}");
            assert!(
                head.iter().chain(tail).all(|&b| b == SENTINEL),
                "wrote outside dst ({case})"
            );
        }
    }

    #[test]
    fn sepia_u8_bit_exact_vs_cpu() {
        let stream = default_stream();
        let n = 640 * 480;
        let rgb = pattern_u8(n * 3);
        let mut cpu = vec![0u8; n * 3];
        crate::color::sepia::sepia_u8_scalar(&rgb, &mut cpu, n);

        let d_src = stream.clone_htod(&rgb).unwrap();
        let mut d_dst = stream.alloc_zeros::<u8>(n * 3).unwrap();
        launch_sepia_from_rgb_u8(&stream, &d_src, &mut d_dst, n).unwrap();
        let gpu: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(gpu, cpu);
    }

    /// Sepia u8 is word-vectorized like gray u8: an alias at an odd offset is
    /// rejected by `launch_map` before the word loads would fault.
    #[test]
    fn sepia_u8_misaligned_alias() {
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
            let mut dst = unsafe { stream.upgrade_device_ptr::<u8>(dst_base + dst_off, 48) };
            let r = launch_sepia_from_rgb_u8(&stream, &src, &mut dst, 16);
            src.leak();
            dst.leak();
            assert!(
                matches!(r, Err(CudaColorError::Misaligned { what: w, .. }) if w == what),
                "{what} offset: {r:?}"
            );
        }
        stream.synchronize().unwrap();
    }
}
