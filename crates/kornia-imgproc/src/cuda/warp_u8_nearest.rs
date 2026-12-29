//! Native CUDA u8 warp-affine and warp-perspective with nearest sampling,
//! byte-exact with the nearest arms of
//! [`warp_affine_u8`](crate::warp::warp_affine_u8) and
//! [`warp_perspective_u8`](crate::warp::warp_perspective_u8).
//!
//! # Exactness strategy
//!
//! The CPU evaluates every pixel on its own in f32: the source coordinate, the
//! bounds test, then the rounded index. The kernels repeat those expressions
//! in the same order. They compile without fused multiply-adds, and CUDA's f32
//! multiply, add and divide round like the CPU's, so each pixel reads the same
//! index. The CPU twins of the device code, to be changed together (the names
//! are the same in the cuda-oxide source below):
//!
//! | kernel source | CPU |
//! |---|---|
//! | `round_to_index` | `warp::common::round_to_index` |
//! | `axis_in_bounds` | `warp::affine::axis_in_bounds` |
//! | affine coordinate | `warp::affine::warp_affine_u8_nearest` |
//! | perspective coordinate | `warp::perspective::transform_point` |
//!
//! The launcher takes the inverted matrix: the adapters invert with the
//! function the CPU path calls, so the inversion is shared, not mirrored.
//!
//! The warps of 1, 3 and 4 channels are written in Rust
//! (`kornia-oxide-kernels/device/src/warp.rs`), with the NVRTC kernels below as
//! their fallback: on a GPU older than sm_75, in a build without real PTX, if that
//! module fails to load, or in a second context of a device. Other channel counts
//! run on NVRTC.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::ImageError;
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::{check_geometry, make_config, try_compile_with_l1};

/// The inverse (dst -> src) matrix, row-major. It picks the coordinate map the
/// kernel evaluates.
#[derive(Clone, Copy)]
pub(crate) enum InverseMap<'a> {
    Affine(&'a [f32; 6]),
    Perspective(&'a [f32; 9]),
}

impl InverseMap<'_> {
    fn name(self) -> &'static str {
        match self {
            Self::Affine(_) => "affine",
            Self::Perspective(_) => "perspective",
        }
    }

    fn matrix(&self) -> &[f32] {
        match self {
            Self::Affine(m) => m.as_slice(),
            Self::Perspective(m) => m.as_slice(),
        }
    }

    /// C statements that set `sx`, `sy` and `inside` from `xf`, `yf`. The
    /// grouping is the CPU's: do not regroup.
    fn coordinate(self) -> &'static str {
        match self {
            Self::Affine(_) => {
                r#"
    float sx0 = m1 * yf + m2;
    float sy0 = m4 * yf + m5;
    float sx = m0 * xf + sx0;
    float sy = m3 * xf + sy0;
    bool inside = axis_in_bounds(m0, sx0, sx, (float)src_w)
               && axis_in_bounds(m3, sy0, sy, (float)src_h);
"#
            }
            Self::Perspective(_) => {
                r#"
    float w = m6 * xf + m7 * yf + m8;
    float sx = (m0 * xf + m1 * yf + m2) / w;
    float sy = (m3 * xf + m4 * yf + m5) / w;
    // w == 0 gives an infinity or a NaN, which both fail the test.
    bool inside = sx >= 0.0f && sx < (float)src_w && sy >= 0.0f && sy < (float)src_h;
"#
            }
        }
    }
}

fn nearest_u8_src(name: &str, map: InverseMap, channels: u32) -> String {
    let params = (0..map.matrix().len())
        .map(|i| format!("float m{i}, "))
        .collect::<String>();
    let coordinate = map.coordinate();
    format!(
        r#"
#define C {channels}u

// warp::common::round_to_index: half away from zero, clamped to the image.
// A coordinate judged on its row constant (axis_in_bounds) can be below 0.
__device__ __forceinline__ unsigned int round_to_index(float v, unsigned int len) {{
    return v > 0.0f ? min((unsigned int)roundf(v), len - 1u) : 0u;
}}

// warp::affine::axis_in_bounds, with s = d * x + s0 already evaluated.
__device__ __forceinline__ bool axis_in_bounds(float d, float s0, float s, float len) {{
    float v = fabsf(d) < 1e-6f ? s0 : s;
    return v >= 0.0f && v < len;
}}

extern "C" __global__ void {name}(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__       dst,
    {params}
    unsigned int src_w, unsigned int src_h,
    unsigned int dst_w, unsigned int dst_h
) {{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    size_t d = ((size_t)y * dst_w + x) * C;
    float xf = (float)x;
    float yf = (float)y;
{coordinate}
    if (!inside) {{
        #pragma unroll
        for (unsigned int ch = 0; ch < C; ++ch) dst[d + ch] = 0;
        return;
    }}

    size_t s = ((size_t)round_to_index(sy, src_h) * src_w + round_to_index(sx, src_w)) * C;
    #pragma unroll
    for (unsigned int ch = 0; ch < C; ++ch) dst[d + ch] = __ldg(&src[s + ch]);
}}
"#
    )
}

/// Compiled kernels by CUDA context (they run in no other), map name and channel count.
type KernelCache = Mutex<HashMap<(usize, &'static str, u32), Arc<CudaKernel>>>;
static KERNELS: OnceLock<KernelCache> = OnceLock::new();

fn kernel(
    stream: &Arc<CudaStream>,
    map: InverseMap,
    channels: u32,
) -> Result<Arc<CudaKernel>, ImageError> {
    let ctx = stream.context();
    let key = (ctx.cu_ctx() as usize, map.name(), channels);
    let cache = || {
        let cache = KERNELS.get_or_init(Default::default);
        cache.lock().unwrap_or_else(PoisonError::into_inner)
    };
    let cached = cache().get(&key).cloned();
    if let Some(hit) = cached {
        return Ok(hit);
    }
    // Compile outside the lock; if another thread was faster, use its kernel.
    let name = format!("warp_{}_u8_nearest_c{channels}", map.name());
    let source = nearest_u8_src(&name, map, channels);
    let built = Arc::new(try_compile_with_l1(ctx, &source, &name).map_err(ImageError::Cuda)?);
    let mut cache = cache();
    if cache.len() >= 32 {
        // A kernel keeps its context alive: evict one so dropped contexts are released.
        let old = cache.keys().next().copied();
        old.and_then(|old| cache.remove(&old));
    }
    Ok(cache.entry(key).or_insert(built).clone())
}

/// The cuda-oxide kernel for `map`, or `None` if there is none or it does not load.
fn oxide_kernel(
    stream: &Arc<CudaStream>,
    map: InverseMap,
    channels: u32,
) -> Option<&'static CudaKernel> {
    let entry = match (map, channels) {
        (InverseMap::Affine(_), 1) => oxide::entry::WARP_AFFINE_U8_NEAREST_C1,
        (InverseMap::Affine(_), 3) => oxide::entry::WARP_AFFINE_U8_NEAREST_C3,
        (InverseMap::Affine(_), 4) => oxide::entry::WARP_AFFINE_U8_NEAREST_C4,
        (InverseMap::Perspective(_), 1) => oxide::entry::WARP_PERSPECTIVE_U8_NEAREST_C1,
        (InverseMap::Perspective(_), 3) => oxide::entry::WARP_PERSPECTIVE_U8_NEAREST_C3,
        (InverseMap::Perspective(_), 4) => oxide::entry::WARP_PERSPECTIVE_U8_NEAREST_C4,
        _ => return None,
    };
    // The loader caches a permanent failure, so after one this is a lookup.
    oxide::__private::kernel(stream, entry).ok()
}

/// Launch the u8 nearest warp of `map`. Sizes are `(width, height)`.
pub(crate) fn launch_warp_u8_nearest_cuda(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    map: InverseMap,
    src_size: (u32, u32),
    dst_size: (u32, u32),
    channels: u32,
) -> Result<(), ImageError> {
    let oxide = || oxide_kernel(stream, map, channels);
    launch(stream, src, dst, map, src_size, dst_size, channels, oxide)
}

/// [`launch_warp_u8_nearest_cuda`] with the kernel from `oxide`, or NVRTC's for `None`.
/// Loading binds the module to the context, so `oxide` is called after the checks.
#[allow(clippy::too_many_arguments)]
fn launch(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    map: InverseMap,
    (src_w, src_h): (u32, u32),
    (dst_w, dst_h): (u32, u32),
    channels: u32,
    oxide: impl FnOnce() -> Option<&'static CudaKernel>,
) -> Result<(), ImageError> {
    check_geometry(src_w, src_h, dst_w, dst_h, None).map_err(ImageError::Cuda)?;
    for (what, got, w, h) in [
        ("source", src.len(), src_w, src_h),
        ("destination", dst.len(), dst_w, dst_h),
    ] {
        let need = w as usize * h as usize * channels as usize;
        if got < need {
            return Err(ImageError::Cuda(format!(
                "warp_u8_nearest: {what} slice length {got} < required {need}"
            )));
        }
    }

    let nvrtc;
    let kernel = match oxide() {
        Some(kernel) => kernel,
        None => {
            nvrtc = kernel(stream, map, channels)?;
            &*nvrtc
        }
    };
    let mut builder = kernel.launch_builder(stream).arg(src).arg(dst);
    for v in map.matrix() {
        builder = builder.arg(v);
    }
    builder
        .arg(&src_w)
        .arg(&src_h)
        .arg(&dst_w)
        .arg(&dst_h)
        .launch_2d(dst_w, dst_h, make_config(dst_w, dst_h, None))
        .map_err(|e| ImageError::Cuda(e.to_string()))
}

#[cfg(test)]
mod tests;
