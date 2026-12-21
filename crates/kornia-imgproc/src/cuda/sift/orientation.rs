//! Orientation assignment: a 36-bin gradient histogram per keypoint.
//!
//! # Why one thread per keypoint
//!
//! The reference accumulates `hist[bin] += W[k] * Mag[k]` sequentially over the
//! patch, in a fixed `k` order. Float addition is not associative, so a
//! parallel histogram — whether via `atomicAdd` or a tree reduction — would
//! produce a different sum and break bit equality. One thread per keypoint
//! reproduces the order exactly. Keypoint counts are in the thousands, so there
//! is still ample parallelism; the patch loop is the inner work.
//!
//! # Numerics
//!
//! Uses the bit-exact primitives from [`super::hal`]: the reference computes the
//! weights with its own `exp`, the angles with its own `atan2` (degree-valued,
//! reciprocal-estimate based) and the magnitudes as `recip(rsqrt(x*x + y*y))`.
//! None of `expf`, `atan2f` or `sqrtf` reproduce those.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, CudaView, CudaViewMut};

use super::hal::hal_device_src;
use super::kernels::get_or_compile;
use super::{SiftCudaConfig, SiftCudaError};
use crate::cuda::make_config;

// The reference's orientation constants have one definition, in
// `features::sift::orient`, and both backends read it from there. Re-declaring
// the literals here is what let the layer sigmas drift once already; see
// `SiftCudaConfig::shared_config`.
/// Histogram bins (`SIFT_ORI_HIST_BINS`).
pub const ORI_HIST_BINS: usize = crate::features::ORI_HIST_BINS;
/// Patch radius factor (`SIFT_ORI_RADIUS`).
pub const ORI_RADIUS: f32 = crate::features::sift::orient::ORI_RADIUS;
/// Gaussian weight sigma factor (`SIFT_ORI_SIG_FCTR`).
pub const ORI_SIG_FCTR: f32 = crate::features::sift::orient::ORI_SIG_FCTR;
/// Secondary-peak acceptance ratio (`SIFT_ORI_PEAK_RATIO`).
pub const ORI_PEAK_RATIO: f32 = crate::features::sift::orient::ORI_PEAK_RATIO;

/// `f32` slots per oriented keypoint: `x, y, size, response, octave, angle`.
pub const ORI_KP_STRIDE: usize = 6;

fn orientation_src() -> String {
    let n = ORI_HIST_BINS;
    format!(
        r#"{hal}

#define ORI_N {n}

__device__ __forceinline__ int cv_round_ori(float v) {{ return __float2int_rn(v); }}

extern "C" __global__ void sift_orientation(
    const float* __restrict__ img, int w, int h,
    const float* __restrict__ kp_in, int n_kp, int kp_stride,
    float* __restrict__ out_kp, int* __restrict__ out_count, int max_out,
    int layer_filter)
{{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_kp) return;
    if (layer_filter >= 0 && __float_as_int(kp_in[(long)t * kp_stride + 5]) != layer_filter)
        return;

    const float* k = kp_in + (long)t * kp_stride;
    const float kx = k[0], ky = k[1], ksize = k[2], kresp = k[3];
    const int packed = __float_as_int(k[4]);
    const int layer  = __float_as_int(k[5]);
    const int cc     = __float_as_int(k[7]);
    const int rr     = __float_as_int(k[8]);
    const int octv   = packed & 255;

    // scl_octv = kpt.size * 0.5 / (1 << octv), with `size` still in the
    // octave's own scale (the 0.5 first-octave rescale happens later).
    const float scl_octv = ksize * 0.5f / (float)(1 << octv);
    const int radius = cv_round_ori({ori_radius}f * scl_octv);
    const float sigma = {ori_sig}f * scl_octv;
    const float expf_scale = -1.0f / (2.0f * sigma * sigma);

    float temphist[ORI_N];
    for (int i = 0; i < ORI_N; i++) temphist[i] = 0.0f;

    // Same traversal order as the reference: rows outer, columns inner.
    //
    // `calcOrientationHist` has a SIMD binning block and a scalar tail, and the
    // reference build DOES take the vector path. The two round differently:
    //
    //   SIMD:  w = w * mag;  then  temphist[bin] += w;   // two roundings
    //   tail:  temphist[bin] += W[k] * Mag[k];           // contracts to one fma
    //
    // Which samples land in the tail depends only on the total count, and that
    // count is `nx * ny` in closed form because the loop is a rectangle clipped
    // to the image interior and the column bound does not depend on the row.
    //
    // Assuming the scalar form throughout -- which this comment used to assert
    // -- left 96 of 1334 angles wrong on mh01.
    // NOTE: `magnitude32f`'s NEON body and scalar tail disagree -- the body
    // composes `recip(rsqrt(x*x + y*y))` from ARM's estimate instructions while
    // the tail is a plain `sqrtf`, and dumping the reference's own Mag array
    // confirms the last `len % 4` samples take the sqrt. Reproducing it changes
    // no angle: the sample count is `nx * ny` in closed form (the column bound
    // does not depend on the row), so this was implemented exactly and measured
    // -- 5 / 96 / 65 / 99 / 38 mismatches on dog / mh01 / tags / frame2 / sat,
    // identical to without. Do not re-try. (`exp32f` and `fastAtan2` were
    // checked the same way and show no tail difference at all.)
    const int y0 = max(rr - radius, 1), y1 = min(rr + radius, h - 2);
    const int x0 = max(cc - radius, 1), x1 = min(cc + radius, w - 2);
    const int nx = x1 >= x0 ? x1 - x0 + 1 : 0;
    const int ny = y1 >= y0 ? y1 - y0 + 1 : 0;
    const int vec_end = (nx * ny) & ~3;
    int ki = 0;

    for (int i = -radius; i <= radius; i++) {{
        const int y = rr + i;
        if (y <= 0 || y >= h - 1) continue;
        for (int j = -radius; j <= radius; j++) {{
            const int x = cc + j;
            if (x <= 0 || x >= w - 1) continue;

            const float dx = img[y * w + x + 1] - img[y * w + x - 1];
            const float dy = img[(y - 1) * w + x] - img[(y + 1) * w + x];
            const float wgt = sift_exp((float)(i * i + j * j) * expf_scale);
            const float ori = sift_atan2_deg(dy, dx);
            const float mag = sift_magnitude(dx, dy);

            int bin = cv_round_ori(((float)ORI_N / 360.0f) * ori);
            if (bin >= ORI_N) bin -= ORI_N;
            if (bin < 0) bin += ORI_N;
            if (ki++ < vec_end) temphist[bin] += wgt * mag;
            else temphist[bin] = __fmaf_rn(wgt, mag, temphist[bin]);
        }}
    }}

    // Smooth with [1,4,6,4,1]/16, wrapping, in the SIMD branch's association --
    // the same dispatch the binning above takes. n = 36 is a multiple of the
    // vector width, so there is no scalar remainder here.
    float hist[ORI_N];
    for (int i = 0; i < ORI_N; i++) {{
        const float tn2 = temphist[(i - 2 + ORI_N) % ORI_N];
        const float tn1 = temphist[(i - 1 + ORI_N) % ORI_N];
        const float t0  = temphist[i];
        const float t1  = temphist[(i + 1) % ORI_N];
        const float t2  = temphist[(i + 2) % ORI_N];
        hist[i] = __fmaf_rn(tn2 + t2, 1.0f / 16.0f,
                  __fmaf_rn(tn1 + t1, 4.0f / 16.0f, t0 * (6.0f / 16.0f)));
    }}

    float omax = hist[0];
    for (int i = 1; i < ORI_N; i++) if (hist[i] > omax) omax = hist[i];
    const float mag_thr = omax * {peak_ratio}f;

    for (int j = 0; j < ORI_N; j++) {{
        const int l = j > 0 ? j - 1 : ORI_N - 1;
        const int r2 = j < ORI_N - 1 ? j + 1 : 0;
        if (hist[j] > hist[l] && hist[j] > hist[r2] && hist[j] >= mag_thr) {{
            // Parabolic peak interpolation, unfused in both the denominator
            // and the offset. All four fused/unfused combinations were swept
            // and scored identically against the reference, so this is the
            // plain reading of its source rather than a tuned shape.
            const float den = hist[l] - 2.0f * hist[j] + hist[r2];
            float bin = (float)j + 0.5f * (hist[l] - hist[r2]) / den;
            bin = bin < 0.0f ? (float)ORI_N + bin
                : bin >= (float)ORI_N ? bin - (float)ORI_N : bin;
            // `360.f - (360.f/n)*bin` is a mul-then-subtract, which the
            // reference build contracts. Rounding the product separately shifts
            // the angle by an ULP; the interpolation's own shape does not
            // matter (every den/bin variant agrees once this one is fused).
            float angle = __fmaf_rn(-(360.0f / (float)ORI_N), bin, 360.0f);
            if (fabsf(angle - 360.0f) < 1.19209290e-07f) angle = 0.0f;

            const int slot = atomicAdd(out_count, 1);
            if (slot >= max_out) return;
            float* o = out_kp + (long)slot * {stride};
            o[0] = kx; o[1] = ky; o[2] = ksize; o[3] = kresp;
            o[4] = __int_as_float(packed); o[5] = angle;
        }}
    }}
    (void)layer;
}}
"#,
        hal = hal_device_src(),
        n = n,
        ori_radius = ORI_RADIUS,
        ori_sig = ORI_SIG_FCTR,
        peak_ratio = ORI_PEAK_RATIO,
        stride = ORI_KP_STRIDE,
    )
}

/// Threads per block for the block-per-keypoint orientation kernel.
///
/// Swept on mh01 (whole-pipeline median, `KORNIA_SIFT_ORI_T`): **32 -> 20.6 ms**,
/// 64 -> 21.5, 128 -> 22.1, 256 -> 23.4. The opposite of the descriptor's
/// preference, and for a clear reason: the orientation patch is much smaller, so
/// a wide block leaves most threads idle, and the serial fold that preserves the
/// reference's accumulation order costs one sync per chunk regardless of width.
pub const ORI_BLOCK_THREADS: usize = 32;

/// Block-per-keypoint orientation, bit-identical to [`orientation_src`].
///
/// # Why this is still exact
///
/// The reference bins sequentially, `temphist[bin] = fma(w, m, temphist[bin])`,
/// and float addition is not associative — so the accumulation order cannot
/// change. It doesn't. The block splits only the *gather*: each thread computes
/// `(bin, w, m)` for one sample into shared memory, and a single thread then
/// folds a chunk into the histogram in the reference's own index order. Chunks
/// run in order, and samples within a chunk run in order, so every FMA happens
/// exactly where it did before.
///
/// That split is worth it because the gather is the expensive half — four
/// scattered global loads and three primitive evaluations per sample — while
/// the serial fold is one FMA. The old kernel ran one thread per keypoint,
/// which at realistic counts is ~2500 threads, under three warps per SM: it was
/// starved of occupancy, not of arithmetic (the HAL is ~4.6% of frame time,
/// which removes the arithmetic and changes nothing).
///
/// The sample count is `nx * ny` in closed form — the loop is a rectangle
/// clipped to the image interior and the column bound does not depend on the
/// row — so a thread can map its flat index straight to a pixel.
fn orientation_block_src(threads: usize, fast: bool) -> String {
    // The exact fold replays the reference's sample order: one thread, under two
    // barriers per chunk, carrying a dependency through `temphist`. The fast
    // tier drops that ordering for shared atomics -- **not bit-exact**, because
    // float addition does not associate. That ordering, not the arithmetic, is
    // what this kernel pays for: it also forces a one-warp block, which pins
    // occupancy at 33% on GA10x regardless of registers or shared memory.
    let fold = if fast {
        "        if (s < total) atomicAdd(&temphist[bin], wgt * mag);
        __syncthreads();"
    } else {
        "        s_bin[tid] = bin; s_w[tid] = wgt; s_m[tid] = mag;
        __syncthreads();
        // Serial fold, in the reference's sample order. One FMA per sample.
        if (tid == 0) {
            const int m = min(NTHREADS, total - base);
            for (int q = 0; q < m; q++) {
                // Vector body rounds the product then adds; the scalar tail
                // fuses. See the note on the exact kernel above.
                if (base + q < vec_end) temphist[s_bin[q]] += s_w[q] * s_m[q];
                else temphist[s_bin[q]] = __fmaf_rn(s_w[q], s_m[q], temphist[s_bin[q]]);
            }
        }
        __syncthreads();"
    };
    let n = ORI_HIST_BINS;
    format!(
        r#"{hal}

#define ORI_N {n}
#define NTHREADS {threads}

__device__ __forceinline__ int cv_round_ori(float v) {{ return __float2int_rn(v); }}

extern "C" __global__ void __launch_bounds__(NTHREADS) sift_orientation_block(
    const float* __restrict__ img, int w, int h,
    const float* __restrict__ kp_in, int n_kp, int kp_stride,
    float* __restrict__ out_kp, int* __restrict__ out_count, int max_out,
    int layer_filter)
{{
    const int t = blockIdx.x;
    if (t >= n_kp) return;
    // Keypoints stay on device; each launch handles the ones belonging to the
    // Gaussian layer it was given. Filtering here instead of on the host saves a
    // download and an upload per layer per octave.
    if (layer_filter >= 0 && __float_as_int(kp_in[(long)t * kp_stride + 5]) != layer_filter)
        return;
    const int tid = threadIdx.x;

    __shared__ float temphist[ORI_N];
    __shared__ float hist[ORI_N];
    __shared__ int   s_bin[NTHREADS];
    __shared__ float s_w[NTHREADS];
    __shared__ float s_m[NTHREADS];
    __shared__ float s_omax;

    const float* k = kp_in + (long)t * kp_stride;
    const float kx = k[0], ky = k[1], ksize = k[2], kresp = k[3];
    const int packed = __float_as_int(k[4]);
    const int cc     = __float_as_int(k[7]);
    const int rr     = __float_as_int(k[8]);
    const int octv   = packed & 255;

    const float scl_octv = ksize * 0.5f / (float)(1 << octv);
    const int radius = cv_round_ori({ori_radius}f * scl_octv);
    const float sigma = {ori_sig}f * scl_octv;
    const float expf_scale = -1.0f / (2.0f * sigma * sigma);

    for (int i = tid; i < ORI_N; i += NTHREADS) temphist[i] = 0.0f;

    // Rows outer, columns inner — the reference's traversal, flattened.
    const int y0 = max(rr - radius, 1), y1 = min(rr + radius, h - 2);
    const int x0 = max(cc - radius, 1), x1 = min(cc + radius, w - 2);
    const int nx = x1 >= x0 ? x1 - x0 + 1 : 0;
    const int ny = y1 >= y0 ? y1 - y0 + 1 : 0;
    const int total = nx * ny;
    const int vec_end = total & ~3;
    __syncthreads();

    // (sy, sx) carried incrementally: `nx` is runtime, so s/nx + s%nx was a
    // full division sequence per sample. The stride is the compile-time
    // NTHREADS, so one divide per keypoint splits it and the loop pays an add
    // and a wrap test. The (y, x) each `s` maps to is IDENTICAL, so the serial
    // fold consumes the same values in the same order — bit-exact.
    const int stp_y = NTHREADS / nx, stp_x = NTHREADS % nx;
    int sy = tid / nx, sx = tid % nx;
    for (int base = 0; base < total; base += NTHREADS,
         sx += stp_x, sy += stp_y + (sx >= nx), sx -= (sx >= nx) ? nx : 0) {{
        const int s = base + tid;
        int bin = -1;
        float wgt = 0.0f, mag = 0.0f;
        if (s < total) {{
            const int y = y0 + sy, x = x0 + sx;
            const int i = y - rr, j = x - cc;
            const float dx = img[y * w + x + 1] - img[y * w + x - 1];
            const float dy = img[(y - 1) * w + x] - img[(y + 1) * w + x];
            wgt = sift_exp((float)(i * i + j * j) * expf_scale);
            const float ori = sift_atan2_deg(dy, dx);
            mag = sift_magnitude(dx, dy);
            bin = cv_round_ori(((float)ORI_N / 360.0f) * ori);
            if (bin >= ORI_N) bin -= ORI_N;
            if (bin < 0) bin += ORI_N;
        }}
{fold}
    }}

    // Smoothing is per-bin independent, so it parallelises freely.
    for (int i = tid; i < ORI_N; i += NTHREADS) {{
        const float tn2 = temphist[(i - 2 + ORI_N) % ORI_N];
        const float tn1 = temphist[(i - 1 + ORI_N) % ORI_N];
        const float t0  = temphist[i];
        const float t1  = temphist[(i + 1) % ORI_N];
        const float t2  = temphist[(i + 2) % ORI_N];
        hist[i] = __fmaf_rn(tn2 + t2, 1.0f / 16.0f,
                  __fmaf_rn(tn1 + t1, 4.0f / 16.0f, t0 * (6.0f / 16.0f)));
    }}
    __syncthreads();

    if (tid == 0) {{
        float omax = hist[0];
        for (int i = 1; i < ORI_N; i++) if (hist[i] > omax) omax = hist[i];
        s_omax = omax;
    }}
    __syncthreads();
    const float mag_thr = s_omax * {peak_ratio}f;

    // One thread per bin. Peaks are emitted in whatever order the atomics land;
    // the host sorts the final keypoint list, so order here is not observable.
    for (int j = tid; j < ORI_N; j += NTHREADS) {{
        const int l = j > 0 ? j - 1 : ORI_N - 1;
        const int r2 = j < ORI_N - 1 ? j + 1 : 0;
        if (hist[j] > hist[l] && hist[j] > hist[r2] && hist[j] >= mag_thr) {{
// Peak interpolation. Every f32 expression tree here has been swept
            // (fused/unfused den, fused/unfused bin, fused/unfused angle) and
            // they all agree, so the shape does not matter -- only the fused
            // angle below does.
            //
            // Evaluating the interpolation and the angle in DOUBLE was also
            // tried, because on one hand-checked keypoint it reproduced the
            // oracle's stored angle exactly. It does not generalise: measured
            // over five oracles it is 4-6x WORSE (dog/mh01/tags/frame2/sat go
            // 5/96/65/99/38 -> 21/590/437/539/244). One matching sample out of a
            // 1-ULP difference is a coin flip; do not re-try this.
            const float den = hist[l] - 2.0f * hist[j] + hist[r2];
            float bin = (float)j + 0.5f * (hist[l] - hist[r2]) / den;
            bin = bin < 0.0f ? (float)ORI_N + bin
                : bin >= (float)ORI_N ? bin - (float)ORI_N : bin;
            float angle = __fmaf_rn(-(360.0f / (float)ORI_N), bin, 360.0f);
            if (fabsf(angle - 360.0f) < 1.19209290e-07f) angle = 0.0f;

            const int slot = atomicAdd(out_count, 1);
            if (slot < max_out) {{
                float* o = out_kp + (long)slot * {stride};
                o[0] = kx; o[1] = ky; o[2] = ksize; o[3] = kresp;
                o[4] = __int_as_float(packed); o[5] = angle;
            }}
        }}
    }}
}}
"#,
        hal = hal_device_src(),
        n = n,
        threads = threads,
        ori_radius = ORI_RADIUS,
        ori_sig = ORI_SIG_FCTR,
        peak_ratio = ORI_PEAK_RATIO,
        stride = ORI_KP_STRIDE,
    )
}

/// Assign orientations to detected keypoints.
///
/// `kp_in` is the detector's SoA buffer (stride [`super::KP_STRIDE`]); `img` is
/// the Gaussian layer the keypoint was found in. One keypoint may emit several
/// oriented copies, so `out_count` is incremented atomically and may exceed
/// `max_out` — treat that as overflow rather than assuming every hit was stored.
///
/// `KORNIA_SIFT_ORI=exact` selects the one-thread-per-keypoint kernel. Both are
/// bit-identical; the block kernel is the default because it is far faster.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_orientation_cuda_view(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    _cfg: &SiftCudaConfig,
    img: &CudaView<'_, f32>,
    width: u32,
    height: u32,
    kp_in: &CudaView<'_, f32>,
    n_kp: u32,
    kp_stride: u32,
    out_kp: &mut CudaViewMut<'_, f32>,
    out_count: &mut CudaViewMut<'_, i32>,
    layer_filter: i32,
    // Fast tier: shared-atomic accumulation instead of the reference's serial
    // fold. NOT bit-exact -- float addition does not associate.
    fast: bool,
) -> Result<(), SiftCudaError> {
    if width == 0 || height == 0 {
        return Err(SiftCudaError::Geometry(
            "image dimensions must be non-zero".into(),
        ));
    }
    let need = (width as usize) * (height as usize);
    if img.len() < need {
        return Err(SiftCudaError::SliceTooSmall {
            got: img.len(),
            need,
        });
    }
    // Both kernels read columns 0..=8 of every row (position, size, response,
    // the packed octave, the layer, and the converged `cc`/`rr`). A shorter
    // stride is not just wrong, it reads past the end of the buffer on the last
    // row — this is a `pub` entry point, so the precondition is checked here
    // rather than left to the pipeline that happens to satisfy it.
    if (kp_stride as usize) < super::KP_STRIDE {
        return Err(SiftCudaError::Geometry(format!(
            "keypoint stride {kp_stride} is smaller than the {} columns the kernel reads",
            super::KP_STRIDE
        )));
    }
    if kp_in.len() < (n_kp as usize) * (kp_stride as usize) {
        return Err(SiftCudaError::SliceTooSmall {
            got: kp_in.len(),
            need: (n_kp as usize) * (kp_stride as usize),
        });
    }
    if out_count.is_empty() {
        return Err(SiftCudaError::SliceTooSmall { got: 0, need: 1 });
    }
    if n_kp == 0 {
        return Ok(());
    }
    let max_out = (out_kp.len() / ORI_KP_STRIDE) as i32;

    let (w_i, h_i, n_i, s_i) = (width as i32, height as i32, n_kp as i32, kp_stride as i32);
    // Read once: this launcher runs once per (octave, layer), and `env::var`
    // allocates and scans the whole environment on every call.
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let exact = *EXACT.get_or_init(|| std::env::var("KORNIA_SIFT_ORI").as_deref() == Ok("exact"));

    if exact {
        let kernel = get_or_compile(ctx, "sift_orientation", orientation_src, "sift_orientation")?;
        return kernel
            .launch_builder(stream)
            .arg(img)
            .arg(&w_i)
            .arg(&h_i)
            .arg(kp_in)
            .arg(&n_i)
            .arg(&s_i)
            .arg(out_kp)
            .arg(out_count)
            .arg(&max_out)
            .arg(&layer_filter)
            .launch_2d(n_kp, 1, make_config(n_kp, 1, Some((64, 1))))
            .map_err(|e| SiftCudaError::Cuda(e.to_string()));
    }

    // The fast tier accumulates with atomics, so the one-warp block that the
    // serial fold required no longer applies: widen it to clear the 33%
    // occupancy cap that block shape imposes on GA10x.
    let threads = if fast { 128 } else { 0 };
    // Swept with KORNIA_SIFT_ORI_T; read once, as above.
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let _ = &THREADS;
    let threads_env = *THREADS.get_or_init(|| {
        std::env::var("KORNIA_SIFT_ORI_T")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|t| t.is_power_of_two() && *t >= 32 && *t <= 1024)
            .unwrap_or(ORI_BLOCK_THREADS)
    });
    let threads = if threads != 0 { threads } else { threads_env };
    let kernel = get_or_compile(
        ctx,
        &format!("sift_orientation_block:{threads}:{fast}"),
        || orientation_block_src(threads, fast),
        "sift_orientation_block",
    )?;
    // One block per keypoint: the grid is the keypoint count, not a tiling.
    let cfg = cudarc::driver::LaunchConfig {
        grid_dim: (n_kp, 1, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    kernel
        .launch_builder(stream)
        .arg(img)
        .arg(&w_i)
        .arg(&h_i)
        .arg(kp_in)
        .arg(&n_i)
        .arg(&s_i)
        .arg(out_kp)
        .arg(out_count)
        .arg(&max_out)
        .arg(&layer_filter)
        .launch_cfg(cfg)
        .map_err(|e| SiftCudaError::Cuda(e.to_string()))
}

/// Convenience wrapper over [`launch_sift_orientation_cuda_view`] for whole buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_sift_orientation_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    _cfg: &SiftCudaConfig,
    img: &CudaSlice<f32>,
    width: u32,
    height: u32,
    kp_in: &CudaSlice<f32>,
    n_kp: u32,
    kp_stride: u32,
    out_kp: &mut CudaSlice<f32>,
    out_count: &mut CudaSlice<i32>,
    layer_filter: i32,
) -> Result<(), SiftCudaError> {
    launch_sift_orientation_cuda_view(
        ctx,
        stream,
        _cfg,
        &img.as_view(),
        width,
        height,
        &kp_in.as_view(),
        n_kp,
        kp_stride,
        &mut out_kp.as_view_mut(),
        &mut out_count.as_view_mut(),
        layer_filter,
        false,
    )
}
