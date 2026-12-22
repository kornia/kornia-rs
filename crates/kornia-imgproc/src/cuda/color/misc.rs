//! CUDA kernels for miscellaneous color ops: sepia and colormap application.
//!
//! Sepia u8 mirrors the CPU Q8 fixed-point path bit-for-bit
//! (`color/sepia.rs::sepia_u8_scalar`); sepia f32 mirrors the shared
//! `matrix3_affine_f32` MAC (`b + m0·c0 + m1·c1 + m2·c2` evaluation order).
//!
//! Colormap passes the 256-entry LUT as a device buffer of `u32` words packed
//! `0x00BBGGRR` (the CPU AVX2 gather layout, `color/colormap.rs`). Uploaded
//! LUTs are cached per `(ColormapType, device ordinal)` — 21 maps × 1 KiB max.
//!
//! The u8 kernels are cuda-oxide kernels (`kornia-oxide-kernels/device/src/color.rs`)
//! with the NVRTC kernels below as fallbacks; sepia f32 is NVRTC only.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaSlice, CudaStream};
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

/// Launch the RGB8 sepia transform with four pixels per thread.
///
/// Both the cuda-oxide kernel and its NVRTC fallback use the CPU's Q8
/// coefficients, rounding and saturation.
///
/// # Arguments
///
/// * `stream` - Stream to launch on.
/// * `src` - Interleaved RGB bytes, at least `3 * npixels` long.
/// * `dst` - Interleaved sepia RGB output, at least `3 * npixels` long.
/// * `npixels` - Number of pixels to process, at least one.
///
/// # Returns
///
/// `Ok(())` once the kernel is enqueued.
///
/// # Errors
///
/// [`CudaColorError::Cuda`] for a zero pixel count or a launch failure,
/// [`CudaColorError::TooManyPixels`] if `3 * npixels` exceeds `u32::MAX`,
/// [`CudaColorError::SliceTooSmall`] if a buffer is short,
/// [`CudaColorError::Misaligned`] if `src` or `dst` is not 4-byte aligned (an
/// alias at an odd offset), or [`CudaColorError::Compile`] if neither kernel loads.
pub fn launch_sepia_from_rgb_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
) -> Result<(), CudaColorError> {
    if npixels == 0 {
        return Err(CudaColorError::Cuda(
            "sepia requires at least one pixel".into(),
        ));
    }
    let entry = oxide::__private::kernel(stream, oxide::entry::SEPIA_FROM_RGB_U8);
    launch_sepia_with_entry(stream, src, dst, npixels, entry)
}

// A missing PTX entry can fall back to NVRTC. Never retry a failed launch.
fn launch_sepia_with_entry(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    npixels: usize,
    entry: Result<&CudaKernel, oxide::OxideError>,
) -> Result<(), CudaColorError> {
    let kernel = match entry {
        Ok(kernel) => kernel,
        Err(_) => get_kernel(&SEPIA_U8, stream, SEPIA_U8_SRC, "sepia_from_rgb_u8")?,
    };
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
/// and maps 4 pixels per thread: in whole words, or byte by byte when `src` or
/// `dst` is not 4-byte aligned (an alias at an odd offset). On a GPU older than
/// sm_75, in a build without real PTX, or if that module fails to load, the
/// NVRTC kernel (one pixel per thread) runs instead.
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
///
/// # Example
///
/// ```no_run
/// use kornia_imgproc::cuda::color::misc::{launch_apply_colormap_u8, ColormapType};
/// let stream = cudarc::driver::CudaContext::new(0)?.default_stream();
/// let npixels = 640 * 480;
/// let gray = stream.alloc_zeros::<u8>(npixels)?;
/// let mut rgb = stream.alloc_zeros::<u8>(3 * npixels)?;
/// launch_apply_colormap_u8(&stream, &gray, &mut rgb, npixels, ColormapType::Jet)?;
/// stream.synchronize()?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
    /// NVRTC only. Only tests pick it.
    #[cfg_attr(not(test), allow(dead_code))]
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
    let lut = device_lut(stream, colormap)?;
    let (kernel, px_per_thread) = apply_colormap_u8_kernel(stream, which)?;
    let n = npixels as u32;
    let threads = match px_per_thread {
        PxPerThread::One => n,
        PxPerThread::Four => n.div_ceil(4),
    };
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(lut.as_ref())
        .arg(dst)
        .arg(&n)
        .launch_1d(threads)?;
    #[cfg(test)]
    LAST_LAUNCH.set(Some(px_per_thread));
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod colormap_tests;

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::cuda::color::test_utils::{default_stream, pattern_u8};

    fn check_sepia(
        stream: &Arc<CudaStream>,
        launch: impl Fn(&CudaSlice<u8>, &mut CudaSlice<u8>, usize) -> Result<(), CudaColorError>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use kornia_image::Image;

        // Cover all tails both alone and after a complete group of four.
        let strips = (1..=8).flat_map(|n| [[n, 1], [1, n]]);
        for [w, h] in strips.chain([[37, 23], [640, 480], [1920, 1080], [1921, 1081]]) {
            let n = w * h;
            let src = Image::<u8, 3>::new([w, h].into(), pattern_u8(3 * n))?;
            let mut expected = Image::<u8, 3>::from_size_val(src.size(), 0)?;
            crate::color::sepia_from_rgb_u8(&src, &mut expected)?;

            const SENTINEL: u8 = 0xa5;
            const GUARD_LEN: usize = 12;
            let input = stream.clone_htod(src.as_slice())?;
            let mut output = stream.clone_htod(&vec![SENTINEL; 3 * n + GUARD_LEN])?;
            launch(&input, &mut output, n)?;
            let actual = stream.clone_dtoh(&output)?;
            stream.synchronize()?;
            let (pixels, guard) = actual.split_at(3 * n);
            assert_eq!(pixels, expected.as_slice(), "{w}x{h}");
            assert_eq!(guard, [SENTINEL; GUARD_LEN], "write past {n} pixels");
        }
        Ok(())
    }

    #[test]
    fn sepia_from_rgb_u8_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
        let stream = default_stream();
        // A missing entry must fail this test even when NVRTC is available.
        oxide::__private::kernel(&stream, oxide::entry::SEPIA_FROM_RGB_U8)?;
        check_sepia(&stream, |src, dst, n| {
            launch_sepia_from_rgb_u8(&stream, src, dst, n)
        })
    }

    #[test]
    fn sepia_from_rgb_u8_nvrtc_fallback_bit_exact() -> Result<(), Box<dyn std::error::Error>> {
        let stream = default_stream();
        check_sepia(&stream, |src, dst, n| {
            launch_sepia_with_entry(&stream, src, dst, n, Err(oxide::OxideError::Stub))
        })
    }

    #[test]
    fn sepia_from_rgb_u8_degenerate_npixels() -> Result<(), Box<dyn std::error::Error>> {
        let stream = default_stream();
        let src = stream.clone_htod(&[0u8; 12])?;
        let mut dst = stream.clone_htod(&[0x5au8; 12])?;
        assert!(matches!(
            launch_sepia_from_rgb_u8(&stream, &src, &mut dst, 0),
            Err(CudaColorError::Cuda(_))
        ));
        for n in [u32::MAX as usize / 3 + 1, usize::MAX / 3 + 1] {
            assert!(matches!(
                launch_sepia_from_rgb_u8(&stream, &src, &mut dst, n),
                Err(CudaColorError::TooManyPixels { npixels }) if npixels == n
            ));
        }
        let actual = stream.clone_dtoh(&dst)?;
        stream.synchronize()?;
        assert_eq!(actual, [0x5a; 12]);
        Ok(())
    }

    #[test]
    fn sepia_u8_empty_device_shapes() -> Result<(), Box<dyn std::error::Error>> {
        use kornia_image::{Image, ImageError};

        let stream = default_stream();
        for size in [[0, 4], [4, 0]] {
            let src = Image::<u8, 3>::zeros_cuda(size.into(), &stream)?;
            let mut dst = Image::<u8, 3>::zeros_cuda(size.into(), &stream)?;
            crate::color::sepia_from_rgb_u8(&src, &mut dst)?;
        }
        let src = Image::<u8, 3>::zeros_cuda([0, 4].into(), &stream)?;
        let mut dst = Image::<u8, 3>::zeros_cuda([4, 0].into(), &stream)?;
        assert!(matches!(
            crate::color::sepia_from_rgb_u8(&src, &mut dst),
            Err(ImageError::InvalidImageSize(0, 4, 4, 0))
        ));
        Ok(())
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
