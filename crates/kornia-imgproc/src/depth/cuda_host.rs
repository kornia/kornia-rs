//! Host-side CUDA depth validation and kernel source generation.
//!
//! Kept outside `#[cfg(feature = "cuda")]` so host-only validation, grid-Y
//! bounds, and 64-bit kernel indexing tests run in normal CI without a GPU.

use crate::depth::kernels::{COL3, MASK_FLAGGED, RANK9};

/// Threads per tile row: one warp (the warp-uniform fast path relies on
/// it). Each thread sorts exactly one column of the tile plus apron, so a
/// tile is `WARP - 2 * (ksize / 2)` outputs wide.
pub(crate) const WARP: u32 = 32;

/// Output tile height.
pub(crate) const TILE_H: u32 = 8;

/// Maximum CUDA grid dimension along Y.
pub(crate) const MAX_GRID_DIM_Y: usize = 65_535;

/// Maximum image height supported by the 8-row launch geometry.
pub(crate) const MAX_LAUNCH_HEIGHT: usize = MAX_GRID_DIM_Y * TILE_H as usize;

/// Error type for the CUDA depth launchers and host validation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CudaDepthError {
    /// CUDA driver / compile / launch error.
    #[error("CUDA depth error: {0}")]
    Cuda(String),
    /// A slice is smaller than required.
    #[error("device slice '{what}' length {got} < required {need}")]
    SliceTooSmall {
        /// Which operand was too small.
        what: &'static str,
        /// Actual length (elements).
        got: usize,
        /// Required length (elements).
        need: usize,
    },
    /// Image dimensions cause element-count overflow.
    #[error("image dimensions {width}x{height} overflow element count")]
    ElementCountOverflow {
        /// Image width in pixels.
        width: usize,
        /// Image height in pixels.
        height: usize,
    },
    /// Image height exceeds the maximum supported by the 8-row CUDA grid-Y limit.
    #[error(
        "image height {height} exceeds CUDA grid-Y limit (max {max_height} rows for {max_grid_y} blocks)"
    )]
    HeightExceedsGridLimit {
        /// Image height in pixels.
        height: usize,
        /// Maximum supported height in pixels (`65_535 * 8 = 524_280`).
        max_height: usize,
        /// CUDA grid dimension Y limit (`65_535`).
        max_grid_y: usize,
    },
}

impl CudaDepthError {
    /// Validate that a slice contains at least `need` elements.
    pub(crate) fn check_slice(what: &'static str, got: usize, need: usize) -> Result<(), Self> {
        if got < need {
            return Err(Self::SliceTooSmall { what, got, need });
        }
        Ok(())
    }
}

/// Device prelude for `u16` depth pixels.
pub(crate) const U16_PRELUDE: &str = r#"
typedef unsigned short T;
__device__ __forceinline__ bool is_valid(T v) { return v != 0; }
__device__ __forceinline__ T to_key(T v) { return (T)(v - 1); }
__device__ __forceinline__ T from_key(T k) { return (T)(k + 1); }
__device__ __forceinline__ T invalid_value() { return 0; }
__device__ __forceinline__ float abs_diff_f32(T a, T b) { return (float)abs((int)a - (int)b); }
#define CE(a, b) { T lo = min(a, b), hi = max(a, b); a = lo; b = hi; }
"#;

/// Device prelude for `f32` depth pixels.
pub(crate) const F32_PRELUDE: &str = r#"
typedef float T;
__device__ __forceinline__ bool is_valid(T v) { return isfinite(v) && v > 0.0f; }
__device__ __forceinline__ T to_key(T v) { return is_valid(v) ? v : __int_as_float(0x7f800000); }
__device__ __forceinline__ T from_key(T k) { return k; }
__device__ __forceinline__ T invalid_value() { return __int_as_float(0x7fc00000); }
__device__ __forceinline__ float abs_diff_f32(T a, T b) { return fabsf(a - b); }
#define CE(a, b) { T lo = fminf(a, b), hi = fmaxf(a, b); a = lo; b = hi; }
"#;

/// Output tile width for a `ksize` window: the warp minus the apron.
pub(crate) fn tile_w(ksize: usize) -> u32 {
    WARP - 2 * (ksize as u32 / 2)
}

/// Straight-line compare-exchanges on array `v`.
fn net_src(net: &[(usize, usize)], v: &str) -> String {
    net.iter()
        .map(|&(a, b)| format!("    CE({v}[{a}], {v}[{b}]);\n"))
        .collect()
}

/// `median_tile(src, w, h, c, &n)`: the shared-memory two-pass median of
/// the calling thread's pixel `(blockIdx.x * tile_w + threadIdx.x,
/// blockIdx.y * TILE_H + threadIdx.y)`, channel `c` of `channels`, for the
/// 3×3 window (`ksize` is [`FLYING_KSIZE`](crate::depth::kernels::FLYING_KSIZE)); returns
/// the rank-`n / 2` key, `n` = valid tap count. Every thread of the block
/// must call it (it synchronizes), including those outside the image and
/// the apron threads `threadIdx.x >= tile_w` (whose result is discarded).
fn median_fn_src(ksize: usize, channels: usize) -> String {
    let taps = ksize * ksize;
    let r = ksize / 2;
    let half = taps / 2;
    let span = WARP as usize;
    let tile_w = tile_w(ksize);
    let last = tile_w - 1;
    let col_net = net_src(COL3, "v");
    let rank_net = net_src(RANK9, "v");
    // med3(max(lows), med3(mids), min(highs)) on sorted columns.
    let median = "        m = med3(max(max(v[0], v[3]), v[6]), med3(v[1], v[4], v[7]), min(min(v[2], v[5]), v[8]));\n";
    format!(
        r#"
__device__ __forceinline__ T med3(T a, T b, T c) {{
    return max(min(a, b), min(max(a, b), c));
}}

__device__ __forceinline__ T median_tile(
    const T* __restrict__ src, int w, int h, int c, int* count
) {{
    __shared__ T sk[{tile_h}][{ksize}][{span}];
    __shared__ unsigned char sn[{tile_h}][{span}];
    int ty = threadIdx.y;
    long long x0 = (long long)blockIdx.x * {tile_w};
    long long y = min((long long)blockIdx.y * {tile_h} + ty, (long long)h - 1);
    {{
        int cx = threadIdx.x;
        long long sx = min(max(x0 + (long long)cx - {r}, 0LL), (long long)w - 1);
        T v[{ksize}];
        int n = 0;
        #pragma unroll
        for (int i = 0; i < {ksize}; ++i) {{
            long long sy = min(max(y + (long long)i - {r}, 0LL), (long long)h - 1);
            size_t idx = ((size_t)sy * w + sx) * {channels} + c;
            T s = __ldg(&src[idx]);
            n += is_valid(s) ? 1 : 0;
            v[i] = to_key(s);
        }}
{col_net}
        #pragma unroll
        for (int i = 0; i < {ksize}; ++i) sk[ty][i][cx] = v[i];
        sn[ty][cx] = (unsigned char)n;
    }}
    __syncthreads();
    T v[{taps}];
    int n = 0;
    // Apron threads read the last output's window (discarded, in range).
    int tx = min((int)threadIdx.x, {last});
    #pragma unroll
    for (int dc = 0; dc < {ksize}; ++dc) {{
        n += sn[ty][tx + dc];
        #pragma unroll
        for (int i = 0; i < {ksize}; ++i) v[dc * {ksize} + i] = sk[ty][i][tx + dc];
    }}
    __syncthreads();
    T m;
    if (__all_sync(0xffffffffu, n == {taps})) {{
{median}    }} else {{
{rank_net}
        int k = n / 2;
        m = v[0];
        #pragma unroll
        for (int i = 1; i <= {half}; ++i) {{
            if (i == k) m = v[i];
        }}
    }}
    *count = n;
    return from_key(m);
}}
"#,
        tile_h = TILE_H,
    )
}

/// Depth kernel variant.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Flying-pixel mask kernel.
    FlyingMask,
    /// Flagged-pixel removal kernel.
    RemoveFlagged,
}

/// Generate the CUDA kernel name and source for the requested [`Kind`] and pixel tag/prelude.
pub(crate) fn kernel_src(tag: &str, prelude: &str, kind: Kind) -> (String, String) {
    match kind {
        Kind::FlyingMask => {
            let ksize = crate::depth::kernels::FLYING_KSIZE;
            let name = format!("flying_pixel_mask_{tag}");
            let helper = median_fn_src(ksize, 1);
            let tile_w = tile_w(ksize);
            let src = format!(
                r#"{prelude}{helper}
extern "C" __global__ void {name}(
    const T* __restrict__ src, unsigned char* __restrict__ mask, int w, int h,
    float abs_threshold, float rel_threshold, int min_valid
) {{
    long long x = (long long)blockIdx.x * {tile_w} + threadIdx.x;
    long long y = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    // No early return: every thread takes part in the tile's barriers.
    int n;
    T m = median_tile(src, w, h, 0, &n);
    if (threadIdx.x >= {tile_w} || x >= w || y >= h) return;
    size_t idx = (size_t)y * w + x;
    T d = src[idx];
    unsigned char out = 0;
    if (is_valid(d)) {{
        if (n < min_valid) {{
            out = {MASK_FLAGGED};
        }} else {{
            float threshold = fmaxf(abs_threshold, rel_threshold * (float)d);
            if (abs_diff_f32(d, m) > threshold) out = {MASK_FLAGGED};
        }}
    }}
    mask[idx] = out;
}}
"#
            );
            (name, src)
        }
        Kind::RemoveFlagged => {
            let name = format!("remove_flagged_{tag}");
            let src = format!(
                r#"{prelude}
extern "C" __global__ void {name}(
    const T* __restrict__ src, const unsigned char* __restrict__ mask,
    T* __restrict__ dst, int w, int h
) {{
    long long x = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long y = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    size_t i = (size_t)y * w + x;
    dst[i] = mask[i] != 0 ? invalid_value() : src[i];
}}
"#
            );
            (name, src)
        }
    }
}

/// True for an image with no pixel: every launcher returns `Ok(())`
/// without launching, as the CPU path does.
fn is_empty(width: usize, height: usize) -> bool {
    width == 0 || height == 0
}

/// Checked `i32` dimensions of a non-empty image.
fn dims_i32(width: usize, height: usize) -> Result<(i32, i32), CudaDepthError> {
    let w = i32::try_from(width).map_err(|_| CudaDepthError::Cuda("width exceeds i32".into()))?;
    let h = i32::try_from(height).map_err(|_| CudaDepthError::Cuda("height exceeds i32".into()))?;
    Ok((w, h))
}

/// Validate image dimensions, CUDA grid-Y bounds, and total element count with overflow protection.
///
/// Returns `Ok(None)` if the image is empty (`width == 0 || height == 0`),
/// or `Ok(Some((w, h, num_elements)))` with `w` and `h` fitting `i32`,
/// `height.div_ceil(TILE_H) <= MAX_GRID_DIM_Y`, and `num_elements` fitting `usize`.
pub(crate) fn validate_dims(
    width: usize,
    height: usize,
) -> Result<Option<(i32, i32, usize)>, CudaDepthError> {
    if is_empty(width, height) {
        return Ok(None);
    }
    let num_elements = width
        .checked_mul(height)
        .ok_or(CudaDepthError::ElementCountOverflow { width, height })?;
    if height.div_ceil(TILE_H as usize) > MAX_GRID_DIM_Y {
        return Err(CudaDepthError::HeightExceedsGridLimit {
            height,
            max_height: MAX_LAUNCH_HEIGHT,
            max_grid_y: MAX_GRID_DIM_Y,
        });
    }
    let (w, h) = dims_i32(width, height)?;
    Ok(Some((w, h, num_elements)))
}
