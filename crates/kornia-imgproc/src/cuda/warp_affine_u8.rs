//! Native CUDA u8 warp-affine (bilinear), byte-exact with `warp_affine_u8`.
//!
//! # Exactness strategy
//!
//! The CPU u8 path (`warp/affine.rs`) is integer fixed-point per row: a
//! per-row f32 anchor `sx_q_lo = ((sx0 + dsx*x_lo) * 65536) as i64` at the
//! valid span's left edge, then Q16 integer increments per column and a Q10
//! bilinear sampler. The span `[x_lo, x_hi)` is PART of the arithmetic (the
//! anchor is evaluated at `x_lo`). One thread per block-row searches for
//! the CPU's f32 crossings under `--fmad=false` and shares the span and
//! anchor. Every thread derives its coordinate as
//! `sx_q = sx_q_lo + (x - x_lo) * dsx_q` in 64-bit arithmetic, identical to
//! the CPU's i64 accumulation (i32 overflowed for coordinates >= 32768 px).
//!
//! The span is f32 and can disagree with the Q16 walk by one pixel at the
//! edges, so — exactly like the CPU sampler — the integer taps are clamped
//! into the image before any load: a negative tap becomes 0 with its
//! fractional weight dropped, a tap past the far edge becomes the last
//! column/row. In-range taps are unaffected.
//!
//! The Q10 sampler transcribes `bilinear_sample_u8_valid`'s scalar form:
//! `fx = (sx_q & 0xFFFF) >> 6` (truncation), `xi+1` clamped to the last
//! column/row (BORDER_REPLICATE at the far edge), u32 blend
//! `(top*fy1 + bot*fy + (1<<19)) >> 20` (round-half-up). Outside the span
//! the CPU memsets zero; the kernel writes zeros per pixel.
//!
//! The launcher takes the ALREADY-INVERTED matrix: the adapter inverts with
//! the same `invert_affine_transform` the CPU path calls, so the f32
//! inversion arithmetic is shared, not mirrored.
//!
//! The kernels for 1, 3 and 4 channels are written in Rust
//! (`kornia-oxide-kernels/device/src/warp.rs`), with the NVRTC kernel below as
//! their fallback: on a GPU older than sm_75, in a build without real PTX, or if
//! that module fails to load. Other channel counts run on NVRTC.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::resize::CudaResizeError as CudaWarpU8Error;
use super::{make_config, try_compile_with_l1};

fn affine_u8_src(channels: usize) -> String {
    format!(
        r#"
#define C {channels}
// First column on the far side of bound. A tiny slope can round to the
// same value for a whole row, so bound the work repeated by every block.
__device__ __forceinline__ unsigned int boundary(
    float d, float s0, float bound, unsigned int hi
) {{
    unsigned int lo = 0;
    while (lo < hi) {{
        unsigned int mid = lo + ((hi - lo) >> 1);
        if ((d * (float)mid + s0 < bound) == (d > 0.0f)) lo = mid + 1;
        else hi = mid;
    }}
    return lo;
}}

__device__ __forceinline__ void intersect_axis(
    float d, float s0, float upper, unsigned int width, unsigned int* lo, unsigned int* hi
) {{
    if (fabsf(d) < 1e-12f) {{
        if (!(s0 >= 0.0f && s0 < upper)) *hi = 0;
        return;
    }}
    *lo = max(*lo, boundary(d, s0, d > 0.0f ? 0.0f : upper, width));
    *hi = min(*hi, boundary(d, s0, d > 0.0f ? upper : 0.0f, width));
}}

extern "C" __global__ void warp_affine_u8_bilinear_c{channels}(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__       dst,
    float m0, float m1, float m2, float m3, float m4, float m5, // inverse map
    int   dsx_q, int dsy_q,       // host-quantized Q16 increments
    int   src_w, int src_h,
    unsigned int dst_w, unsigned int dst_h
) {{
    // Row prologue: one thread per block-row mirrors the CPU span + Q16
    // anchor computation; blockDim.y <= 8 (see make_config).
    __shared__ unsigned int s_xlo[8];
    __shared__ unsigned int s_xhi[8];
    __shared__ long long s_sxq[8];
    __shared__ long long s_syq[8];

    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (threadIdx.x == 0 && y < dst_h) {{
        float y_f = (float)y;
        float sx0 = m1 * y_f + m2;
        float sy0 = m4 * y_f + m5;

        // affine_valid_span(axes, dst_w, 1e-12): 0 <= d*x + s0 < upper.
        unsigned int xlo = 0, xhi = dst_w;
        intersect_axis(m0, sx0, (float)src_w, dst_w, &xlo, &xhi);
        if (xlo < xhi) intersect_axis(m3, sy0, (float)src_h, dst_w, &xlo, &xhi);
        if (xlo >= xhi) xlo = xhi = 0;
        s_xlo[threadIdx.y] = xlo;
        s_xhi[threadIdx.y] = xhi;
        // Q16 anchors at x_lo — same f32 expression + truncating cast as CPU.
        s_sxq[threadIdx.y] = xhi ? (long long)((sx0 + m0 * (float)xlo) * 65536.0f) : 0;
        s_syq[threadIdx.y] = xhi ? (long long)((sy0 + m3 * (float)xlo) * 65536.0f) : 0;
    }}
    __syncthreads();

    if (x >= dst_w || y >= dst_h) return;

    size_t d = ((size_t)y * dst_w + x) * C;
    unsigned int xlo = s_xlo[threadIdx.y];
    unsigned int xhi = s_xhi[threadIdx.y];
    // An empty source has nothing to sample: zero-fill instead of letting the
    // `src_w - 1` / `src_h - 1` tap clamps below go negative.
    if (src_w <= 0 || src_h <= 0 || x < xlo || x >= xhi) {{
        #pragma unroll
    for (unsigned int ch = 0; ch < C; ++ch) dst[d + ch] = 0;
        return;
    }}

    // 64-bit Q16 coordinate, identical to the CPU's i64 accumulation.
    long long rel = (long long)(x - xlo);
    long long sx_q = s_sxq[threadIdx.y] + rel * (long long)dsx_q;
    long long sy_q = s_syq[threadIdx.y] + rel * (long long)dsy_q;

    // Arithmetic shift, then clamp to [-1, src] before narrowing (CPU:
    // `(sx_q >> 16).clamp(-1, src_w) as i32`).
    long long xl = sx_q >> 16;
    long long yl = sy_q >> 16;
    xl = xl < -1ll ? -1ll : (xl > (long long)src_w ? (long long)src_w : xl);
    yl = yl < -1ll ? -1ll : (yl > (long long)src_h ? (long long)src_h : yl);
    int xi = (int)xl;
    int yi = (int)yl;
    unsigned int fx = ((unsigned int)(sx_q & 0xFFFF)) >> 6; // Q10, truncation
    unsigned int fy = ((unsigned int)(sy_q & 0xFFFF)) >> 6;
    // Clamp taps into the image — mirror of bilinear_sample_u8_valid.
    if (xi < 0) {{ xi = 0; fx = 0u; }}
    if (yi < 0) {{ yi = 0; fy = 0u; }}
    if (xi > src_w - 1) xi = src_w - 1;
    if (yi > src_h - 1) yi = src_h - 1;
    unsigned int fx1 = 1024u - fx;
    unsigned int fy1 = 1024u - fy;

    int xi1 = (xi + 1 < src_w) ? xi + 1 : xi;             // replicate far edge
    int yi1 = (yi + 1 < src_h) ? yi + 1 : yi;

    size_t row0 = (size_t)yi * src_w * C;
    size_t row1 = (size_t)yi1 * src_w * C;
    size_t off0 = (size_t)xi * C;
    size_t off1 = (size_t)xi1 * C;

    #pragma unroll
    for (unsigned int ch = 0; ch < C; ++ch) {{
        unsigned int p00 = (unsigned int)__ldg(&src[row0 + off0 + ch]);
        unsigned int p01 = (unsigned int)__ldg(&src[row0 + off1 + ch]);
        unsigned int p10 = (unsigned int)__ldg(&src[row1 + off0 + ch]);
        unsigned int p11 = (unsigned int)__ldg(&src[row1 + off1 + ch]);
        unsigned int top = p00 * fx1 + p01 * fx;
        unsigned int bot = p10 * fx1 + p11 * fx;
        dst[d + ch] = (unsigned char)((top * fy1 + bot * fy + (1u << 19)) >> 20);
    }}
}}
"#
    )
}

/// Keyed by `(device ordinal, warp, channels)`: a kernel runs only in the context that loaded it.
type PerCKernelCache = Mutex<HashMap<(usize, &'static str, u32), Arc<CudaKernel>>>;
static BILINEAR_U8_KERNELS: OnceLock<PerCKernelCache> = OnceLock::new();

/// The NVRTC kernel of `warp` for `channels`, compiled from `source(channels)` on first use.
pub(super) fn nvrtc_kernel(
    ctx: &Arc<CudaContext>,
    warp: &'static str,
    source: fn(usize) -> String,
    channels: u32,
) -> Result<Arc<CudaKernel>, CudaWarpU8Error> {
    // Per-C specialized kernel (scoped-guard cache lookup).
    let cache = BILINEAR_U8_KERNELS.get_or_init(Default::default);
    let key = (ctx.ordinal(), warp, channels);
    let cached = cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .cloned();
    if let Some(hit) = cached {
        return Ok(hit);
    }
    let src_code = source(channels as usize);
    let name = format!("warp_{warp}_u8_bilinear_c{channels}");
    let built =
        Arc::new(try_compile_with_l1(ctx, &src_code, &name).map_err(CudaWarpU8Error::Cuda)?);
    Ok(cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(key)
        .or_insert(built)
        .clone())
}

/// The cuda-oxide kernel for `channels`, or `None` if there is none or it does not load.
fn oxide_kernel(stream: &Arc<CudaStream>, channels: u32) -> Option<&'static CudaKernel> {
    let entry = match channels {
        1 => oxide::entry::WARP_AFFINE_U8_BILINEAR_C1,
        3 => oxide::entry::WARP_AFFINE_U8_BILINEAR_C3,
        4 => oxide::entry::WARP_AFFINE_U8_BILINEAR_C4,
        _ => return None,
    };
    // The loader caches a permanent failure, so after one this is a lookup.
    oxide::__private::kernel(stream, entry).ok()
}

/// Launch the u8 bilinear warp-affine kernel.
///
/// `m_inv` is the INVERSE (dst→src) 2×3 matrix — invert the forward matrix
/// with `warp::invert_affine_transform` on the host so the f32 inversion is
/// the same code the CPU path runs. `block_dim.1` must be ≤ 8 (row-prologue
/// shared-memory arrays); the default config satisfies this.
#[allow(clippy::too_many_arguments)]
pub fn launch_warp_affine_u8_bilinear_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    m_inv: &[f32; 6],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    channels: u32,
    block_dim: Option<(u32, u32)>,
) -> Result<(), CudaWarpU8Error> {
    let oxide = || oxide_kernel(stream, channels);
    let (src_size, dst_size) = ((src_width, src_height), (dst_width, dst_height));
    launch(
        ctx, stream, src, dst, m_inv, src_size, dst_size, channels, block_dim, oxide,
    )
}

/// [`launch_warp_affine_u8_bilinear_cuda`] with the kernel from `oxide`, or NVRTC's for `None`.
/// Loading binds the module to the context, so `oxide` is called after the checks.
#[allow(clippy::too_many_arguments)]
fn launch(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    m_inv: &[f32; 6],
    (src_width, src_height): (u32, u32),
    (dst_width, dst_height): (u32, u32),
    channels: u32,
    block_dim: Option<(u32, u32)>,
    oxide: impl FnOnce() -> Option<&'static CudaKernel>,
) -> Result<(), CudaWarpU8Error> {
    super::check_geometry(src_width, src_height, dst_width, dst_height, block_dim)
        .map_err(CudaWarpU8Error::Cuda)?;
    if block_dim.is_some_and(|(_, bh)| bh > 8) {
        return Err(CudaWarpU8Error::Cuda(
            "warp_affine_u8: block_dim.1 must be <= 8 (row-prologue smem)".into(),
        ));
    }
    // The kernels take these as i32.
    let (Ok(src_w_i), Ok(src_h_i)) = (i32::try_from(src_width), i32::try_from(src_height)) else {
        return Err(CudaWarpU8Error::Cuda(
            "warp_affine_u8: source sides must be <= i32::MAX".into(),
        ));
    };
    let need = (dst_width as usize) * (dst_height as usize) * (channels as usize);
    if dst.len() < need {
        return Err(CudaWarpU8Error::SliceTooSmall {
            got: dst.len(),
            need,
        });
    }
    // Symmetric source check: the kernel gathers up to src_w*src_h*C-1 and
    // the adapter is not the only caller of this pub launcher.
    let src_need = (src_width as usize) * (src_height as usize) * (channels as usize);
    if src.len() < src_need {
        return Err(CudaWarpU8Error::SliceTooSmall {
            got: src.len(),
            need: src_need,
        });
    }

    let nvrtc;
    let kernel = match oxide() {
        Some(kernel) => kernel,
        None => {
            nvrtc = nvrtc_kernel(ctx, "affine", affine_u8_src, channels)?;
            &*nvrtc
        }
    };

    // Same Q16 quantization (f32 -> i32 truncating cast) the CPU applies.
    let dsx_q = (m_inv[0] * 65536.0) as i32;
    let dsy_q = (m_inv[3] * 65536.0) as i32;

    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&m_inv[0])
        .arg(&m_inv[1])
        .arg(&m_inv[2])
        .arg(&m_inv[3])
        .arg(&m_inv[4])
        .arg(&m_inv[5])
        .arg(&dsx_q)
        .arg(&dsy_q)
        .arg(&src_w_i)
        .arg(&src_h_i)
        .arg(&dst_width)
        .arg(&dst_height)
        .launch_2d(
            dst_width,
            dst_height,
            make_config(dst_width, dst_height, block_dim),
        )
        .map_err(|e| CudaWarpU8Error::Cuda(e.to_string()))
}

#[cfg(test)]
mod tests;
