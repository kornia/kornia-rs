//! Native CUDA u8 morphology (dilate / erode), byte-exact with the CPU ops.
//!
//! Morphology is a pure integer min/max over the structuring element's
//! active taps — commutative and association-free — so byte-exactness only
//! requires sampling the SAME value multiset as the CPU:
//!
//! - active taps: the `k_data[i] == 1` offsets of the
//!   [`Kernel`](crate::morphology::Kernel), relative to the output pixel;
//! - borders: the CPU pads with `spatial_padding`; the kernel instead maps
//!   out-of-bounds coordinates per pixel with the same index functions
//!   (`PaddingMode::map_index` — replicate / reflect / reflect101 / wrap)
//!   or substitutes the per-channel constant;
//! - empty-kernel corner: the CPU dilate starts its max at `T::default()`
//!   and erode's `unwrap_or_default()` yields 0 when no tap is active — the
//!   kernel writes 0 for zero taps, and dilate folds 0 into its max.
//!
//! # Per-structuring-element kernel specialization
//!
//! The tap offsets are BAKED INTO THE NVRTC SOURCE as literals and the
//! compiled kernel is cached per (element hash, op). Three designs were
//! measured on Orin (3×3 box, 1080p C1): a runtime tap loop over a global
//! LUT (1.8 ms — serialized dependent loads), the same with shared-memory
//! staging (2.2 ms — the 8 KB static allocation cut occupancy and fought
//! the PREFER_L1 carveout), and baked literals with a fully unrolled loop
//! (fastest — the pixel loads issue independently). Structuring elements
//! are static per pipeline, so the one-time NVRTC compile (~1 s) amortizes
//! to zero; interior threads (window in bounds by the tap extents) skip all
//! border logic.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kornia_tensor::CudaKernel;

use super::{make_config, try_compile_with_l1};

/// Error type for the CUDA morphology launchers.
#[derive(Debug, thiserror::Error)]
pub enum CudaMorphologyError {
    /// CUDA kernel compilation or launch failure.
    #[error("CUDA kernel compile/launch error: {0}")]
    Cuda(String),
    /// Output device slice is smaller than the required element count.
    #[error("output slice length {got} < required {need}")]
    SliceTooSmall {
        /// Actual slice length (in elements).
        got: usize,
        /// Minimum required length (width × height × channels).
        need: usize,
    },
}

/// Which morphological reduction the kernel applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MorphOp {
    /// Neighborhood maximum.
    Dilate,
    /// Neighborhood minimum.
    Erode,
}

/// Border handling, mirroring `padding::PaddingMode` (same index math).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphBorder {
    /// Fill with the per-channel constant value.
    Constant = 0,
    /// Clamp to the edge pixel.
    Replicate = 1,
    /// Mirror excluding the edge pixel (101 flavor).
    Reflect101 = 2,
    /// Mirror including the edge pixel.
    Reflect = 3,
    /// Circular wrap.
    Wrap = 4,
}

/// Maximum active taps a specialized kernel will bake: up to a 32×32 box or a
/// 35×35 ellipse. Full boxes on single-channel images take the separable
/// two-pass path, which bakes no taps, so this limit does not apply to them.
pub const MORPH_MAX_TAPS: usize = 1024;

/// Largest tap offset, in pixels and in either direction, that
/// [`launch_morphology_u8_cuda`] accepts. Far beyond any real structuring
/// element; it bounds the `int` coordinate arithmetic of the generated
/// kernels.
const MORPH_MAX_OFFSET: i32 = 1 << 15;

/// Longest box side the separable kernels fully unroll; a longer side folds in
/// a loop. Fully unrolled, a 1×1024 box took ~10 s in NVRTC alone (`sm_75`).
const SEP_MAX_UNROLLED: usize = 65;

/// Refuses a tap offset that could overflow the generated kernels' `int`
/// arithmetic on a `width` x `height` image.
///
/// The kernels form coordinates up to `side + 2 + |offset|` (the last lane of
/// a 4-pixel tile plus a tap), `side` being the longer image side, and
/// [`MAP_INDEX_SRC`] keeps its reflections within that range. Checked before
/// any other use of the offsets, so the extent arithmetic that follows cannot
/// overflow either.
fn check_offsets(taps: &[i32], width: u32, height: u32) -> Result<(), CudaMorphologyError> {
    let room = i64::from(i32::MAX) - 3 - i64::from(width.max(height));
    let limit = room.min(i64::from(MORPH_MAX_OFFSET));
    match taps.iter().find(|t| i64::from(t.unsigned_abs()) > limit) {
        None => Ok(()),
        Some(t) => Err(CudaMorphologyError::Cuda(format!(
            "structuring element offset {t} is out of range for a {width}x{height} \
             image; the GPU kernels take offsets up to {MORPH_MAX_OFFSET} pixels, \
             fewer on an image side near 2^31"
        ))),
    }
}

/// Device border mapping shared by both kernel paths: the index function of
/// `padding::PaddingMode::map_index`, with `mode` the [`MorphBorder`] value.
/// The reflections step back from `len - 1` instead of forming `2 * len`,
/// which overflows `int` on a side of 2^30 or more; the values are the same.
const MAP_INDEX_SRC: &str = r#"
// Iterative reflect loops match the CPU exactly; pads are tiny.
__device__ __forceinline__ int map_index(int i, int len, int mode) {
    if (mode == 1) { return min(max(i, 0), len - 1); }
    if (mode == 2) {
        if (len == 1) return 0;
        while (i < 0 || i >= len) { if (i < 0) i = -i; else i = (len - 1) - (i - (len - 1)); }
        return i;
    }
    if (mode == 3) {
        if (len == 1) return 0;
        while (i < 0 || i >= len) { if (i < 0) i = -i - 1; else i = (len - 1) - (i - len); }
        return i;
    }
    if (mode == 4) { int m = i % len; return m < 0 ? m + len : m; }
    return 0;
}
"#;

/// Generate the specialized source for one structuring element + op.
fn morph_source(taps: &[i32], op: MorphOp, channels: u32) -> String {
    let ntaps = taps.len() / 2;
    let (mut min_dy, mut max_dy, mut min_dx, mut max_dx) = (0i32, 0i32, 0i32, 0i32);
    let mut tap_lits = String::new();
    for (i, pair) in taps.chunks_exact(2).enumerate() {
        let (dy, dx) = (pair[0], pair[1]);
        if i == 0 {
            (min_dy, max_dy, min_dx, max_dx) = (dy, dy, dx, dx);
        } else {
            min_dy = min_dy.min(dy);
            max_dy = max_dy.max(dy);
            min_dx = min_dx.min(dx);
            max_dx = max_dx.max(dx);
        }
        let _ = write!(tap_lits, "{{{dy},{dx}}},");
    }
    let (acc_init, fold) = match op {
        MorphOp::Dilate => ("0u", "max"),
        MorphOp::Erode => ("255u", "min"),
    };
    // Zero-tap corner: both CPU ops default to 0 — emit a memset-style body.
    if ntaps == 0 {
        return r#"
extern "C" __global__ void morphology_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__       dst,
    const unsigned char* __restrict__ constant_value,
    int width, int height, unsigned int channels, int border
) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= (unsigned int)width || y >= (unsigned int)height) return;
    size_t d = ((size_t)y * width + x) * CHN;
    #pragma unroll
    for (unsigned int ch = 0; ch < CHN; ++ch) dst[d + ch] = 0;
}
"#
        .replace("CHN", &format!("{channels}u"))
        .to_string();
    }

    // Straight-line per-tap stanzas with literal offsets: the compiler folds
    // `dy*width + dx` into per-tap address math and every load issues
    // independently. (A `__constant__ TAPS[][2]` array variant measured 3×
    // slower — per-block constant-cache cold misses.)
    let mut interior_stanzas = String::new();
    let mut border_stanzas = String::new();
    for pair in taps.chunks_exact(2) {
        let (dy, dx) = (pair[0], pair[1]);
        let _ = writeln!(
            interior_stanzas,
            "        acc = {fold}(acc, (unsigned int)__ldg(base + \
             ((ptrdiff_t)({dy}) * width + ({dx})) * (ptrdiff_t)CHN));"
        );
        let _ = writeln!(border_stanzas, "        BORDER_TAP({dy}, {dx});");
    }
    let _ = tap_lits; // literals are emitted per-stanza above

    let scalar_kernel = format!(
        r#"
{MAP_INDEX_SRC}
#define BORDER_TAP(dy, dx) do {{ \
    int sy = (int)y + (dy); \
    int sx = (int)x + (dx); \
    unsigned int v; \
    if (sx >= 0 && sx < width && sy >= 0 && sy < height) {{ \
        v = (unsigned int)__ldg(&src[((size_t)sy * width + sx) * CHN + ch]); \
    }} else if (border == 0) {{ \
        v = (unsigned int)__ldg(&constant_value[ch]); \
    }} else {{ \
        int mx = map_index(sx, width, border); \
        int my = map_index(sy, height, border); \
        v = (unsigned int)__ldg(&src[((size_t)my * width + mx) * CHN + ch]); \
    }} \
    acc = {fold}(acc, v); \
}} while (0)

extern "C" __global__ void morphology_u8(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__       dst,
    const unsigned char* __restrict__ constant_value,
    int width, int height, unsigned int channels, int border
) {{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= (unsigned int)width || y >= (unsigned int)height) return;

    bool interior = (int)x >= {neg_min_dx} && (int)x < width - ({max_dx})
                 && (int)y >= {neg_min_dy} && (int)y < height - ({max_dy});

    size_t d = ((size_t)y * width + x) * CHN;
    #pragma unroll
    for (unsigned int ch = 0; ch < CHN; ++ch) {{
        unsigned int acc = {acc_init};
        if (interior) {{
            const unsigned char* base = src + d + ch;
{interior_stanzas}        }} else {{
{border_stanzas}        }}
        dst[d + ch] = (unsigned char)acc;
    }}
}}
"#,
        neg_min_dx = -min_dx,
        neg_min_dy = -min_dy,
    );
    // Channel count baked as a literal: the runtime `channels` argument
    // stays in the signature (launch ABI unchanged) but the body unrolls
    // over the literal — the C3 runtime loop cost 92 registers.
    let scalar_kernel = scalar_kernel.replace("CHN", &format!("{channels}u"));

    // ── C=1 vector kernel: 4×4 output tile per thread ─────────────────────
    //
    // Each thread produces a 4-wide × 4-tall output tile. Per INPUT row
    // (indices `min_dy ..= max_dy + 3`) the kernel loads the aligned u32
    // words covering the tile plus the dx span once, normalizes them to a
    // byte stream anchored at `x0 + min_dx` with one __byte_perm per word,
    // and computes one horizontal fold per distinct dx-set of the element
    // (box: one; cross: two). Each output row then folds the horizontal
    // results of its tap rows vertically — for a 3×3 box that is 6 row
    // loads + 6 horizontal folds serving 16 outputs, instead of 36 loads.
    // All folds are __vmaxu4 / __vminu4: per-byte-lane u8 min/max over
    // exactly the CPU's tap multiset, so the result stays byte-exact.
    // Tiles touching a border or the buffer ends fall back to the scalar
    // bounds-checked taps per lane, which compute identical values.
    use std::collections::BTreeMap;
    let mut rows: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
    for pair in taps.chunks_exact(2) {
        let mut dxs = rows.remove(&pair[0]).unwrap_or_default();
        dxs.push(pair[1]);
        rows.insert(pair[0], dxs);
    }
    // Distinct dx-sets → horizontal-fold classes.
    let mut classes: Vec<Vec<i32>> = Vec::new();
    let mut row_class: BTreeMap<i32, usize> = BTreeMap::new();
    for (dy, dxs) in &rows {
        let mut key = dxs.clone();
        key.sort_unstable();
        let cid = classes.iter().position(|c| *c == key).unwrap_or_else(|| {
            classes.push(key.clone());
            classes.len() - 1
        });
        row_class.insert(*dy, cid);
    }

    let span = (max_dx - min_dx) as usize;
    // Normalized stream words R[0..rn]: highest byte read is span + 3.
    let rn = span.div_ceil(4) + 1;
    let wn = rn + 1;
    let vfold = match op {
        MorphOp::Dilate => "__vmaxu4",
        MorphOp::Erode => "__vminu4",
    };
    let vinit = match op {
        MorphOp::Dilate => "0u",
        MorphOp::Erode => "0xffffffffu",
    };

    // Which classes are needed at each input row rr = dy + j (j in 0..4).
    let rr_lo = min_dy;
    let rr_hi = max_dy + 3;
    let mut needed: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for dy in rows.keys() {
        let cid = row_class[dy];
        for j in 0..4 {
            let e = needed.entry(dy + j).or_default();
            if !e.contains(&cid) {
                e.push(cid);
            }
        }
    }

    // Horizontal-fold expression for class `cid` over stream words R{k}_{i}.
    let hfold_expr = |cid: usize, k: usize| -> String {
        let mut expr = String::new();
        for (n, dx) in classes[cid].iter().enumerate() {
            let o = (dx - min_dx) as usize;
            let (wi, rem) = (o / 4, o % 4);
            let window = if rem == 0 {
                format!("R{k}_{wi}")
            } else {
                let sel = 0x3210u32 + 0x1111 * rem as u32;
                format!("__byte_perm(R{k}_{wi}, R{k}_{}, 0x{sel:04x}u)", wi + 1)
            };
            expr = if n == 0 {
                window
            } else {
                format!("{vfold}({expr}, {window})")
            };
        }
        expr
    };

    // Per-input-row blocks: declare H vars, then load + normalize + fold.
    let mut h_decls = String::new();
    let mut row_blocks = String::new();
    for (rr, cids) in &needed {
        let k = (rr - rr_lo) as usize;
        for cid in cids {
            let _ = writeln!(h_decls, "    unsigned int H{cid}_{k};");
        }
        let mut w_loads = String::new();
        for i in 0..wn {
            let _ = writeln!(w_loads, "        unsigned int W{i} = __ldg(wp + {i});");
        }
        let mut r_norms = String::new();
        for i in 0..rn {
            let _ = writeln!(
                r_norms,
                "        unsigned int R{k}_{i} = __byte_perm(W{i}, W{}, sel_n);",
                i + 1
            );
        }
        let mut h_folds = String::new();
        for cid in cids {
            let _ = writeln!(h_folds, "        H{cid}_{k} = {};", hfold_expr(*cid, k));
        }
        let _ = write!(
            row_blocks,
            "    {{ // input row y0 + ({rr})\n\
             \x20       const unsigned char* p = src + (ptrdiff_t)(y0 + ({rr})) * width + x0 + ({min_dx});\n\
             \x20       unsigned int s = (unsigned int)((size_t)p & 3u);\n\
             \x20       const unsigned int* wp = (const unsigned int*)(p - s);\n\
             \x20       unsigned int sel_n = 0x3210u + 0x1111u * s;\n\
             {w_loads}{r_norms}{h_folds}    }}\n"
        );
    }

    // Vertical folds + stores per output row.
    let mut out_rows = String::new();
    for j in 0..4 {
        let mut expr = String::from(vinit);
        for dy in rows.keys() {
            let cid = row_class[dy];
            let k = (dy + j - rr_lo) as usize;
            expr = format!("{vfold}({expr}, H{cid}_{k})");
        }
        let _ = write!(
            out_rows,
            "    {{\n\
             \x20       unsigned int acc4 = {expr};\n\
             \x20       size_t d = (size_t)(y0 + {j}) * width + x0;\n\
             \x20       if (((size_t)(dst + d) & 3u) == 0u) {{\n\
             \x20           *(unsigned int*)(dst + d) = acc4;\n\
             \x20       }} else {{\n\
             \x20           dst[d + 0] = (unsigned char)(acc4 & 0xffu);\n\
             \x20           dst[d + 1] = (unsigned char)((acc4 >> 8) & 0xffu);\n\
             \x20           dst[d + 2] = (unsigned char)((acc4 >> 16) & 0xffu);\n\
             \x20           dst[d + 3] = (unsigned char)((acc4 >> 24) & 0xffu);\n\
             \x20       }}\n\
             \x20   }}\n"
        );
    }

    let vector_kernel = format!(
        r#"
extern "C" __global__ void morphology_u8_c1v4(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__       dst,
    const unsigned char* __restrict__ constant_value,
    int width, int height, unsigned int channels, int border
) {{
    int x0 = 4 * (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y0 = 4 * (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x0 >= width || y0 >= height) return;

    bool vec_ok = x0 + 3 < width && y0 + 3 < height
               && x0 >= {neg_min_dx} && x0 + 3 < width - ({max_dx})
               && y0 >= {neg_min_dy} && y0 + 3 < height - ({max_dy});
    // The aligned word loads may reach up to 3 bytes before / after the
    // window; keep them inside the buffer (corner tiles take the scalar
    // fallback, whose values are identical).
    long long idx_lo = (long long)(y0 + ({rr_lo})) * width + x0 + ({min_dx});
    long long idx_hi = (long long)(y0 + ({rr_hi})) * width + x0 + ({min_dx});
    vec_ok = vec_ok && idx_lo >= 3
          && idx_hi + {load_span} <= (long long)width * height;

    if (vec_ok) {{
{h_decls}
{row_blocks}
{out_rows}
        return;
    }}

    unsigned int ch = 0u; // C == 1
    for (int jj = 0; jj < 4; ++jj) {{
        int yy = y0 + jj;
        if (yy >= height) break;
        unsigned int y = (unsigned int)yy;
        for (int lane = 0; lane < 4; ++lane) {{
            int x = x0 + lane;
            if (x >= width) break;
            unsigned int acc = {acc_init};
{border_stanzas_lane}            dst[(size_t)y * width + x] = (unsigned char)acc;
        }}
    }}
}}
"#,
        neg_min_dx = -min_dx,
        neg_min_dy = -min_dy,
        load_span = 4 * wn as i64,
        border_stanzas_lane = border_stanzas,
    );

    scalar_kernel + &vector_kernel
}

/// Compiled specialized kernels, keyed by (context, taps content, op,
/// vectorized, channels). A compiled module is valid only in the context it
/// was loaded into, so the key starts with the raw context handle; the cached
/// kernel holds that context alive, so the handle cannot be reused while the
/// entry exists. Structuring elements are static per pipeline, so this stays
/// tiny; at the cap one entry is evicted.
type MorphKernelCache = Mutex<HashMap<(usize, Vec<i32>, MorphOp, bool, u32), Arc<CudaKernel>>>;
static MORPH_KERNELS: OnceLock<MorphKernelCache> = OnceLock::new();
/// Separable kernels, keyed by (context, dy_lo, dy_hi, dx_lo, dx_hi, op).
type SepMorphKey = (usize, i32, i32, i32, i32, MorphOp);
type SepMorphCache = Mutex<HashMap<SepMorphKey, (Arc<CudaKernel>, Arc<CudaKernel>)>>;
static SEP_MORPH_KERNELS: OnceLock<SepMorphCache> = OnceLock::new();
const MORPH_KERNEL_CACHE_CAP: usize = 64;

/// Whether `taps` hold every `(dy, dx)` of the box `dy_lo..=dy_hi` x
/// `dx_lo..=dx_hi` exactly once and nothing else.
///
/// Comparing the tap count with the box area is not enough: a repeated tap
/// can stand in for a missing one, and the separable path would then fold
/// offsets the element never had.
fn is_full_box(taps: &[i32], (dy_lo, dy_hi, dx_lo, dx_hi): (i32, i32, i32, i32)) -> bool {
    let rows = u64::from(dy_hi.abs_diff(dy_lo)) + 1;
    let cols = u64::from(dx_hi.abs_diff(dx_lo)) + 1;
    let count = taps.len() / 2;
    // Checked: any `i32` extent fails here instead of overflowing. An
    // inverted range may pass this test; `contains` then rejects every tap.
    if rows.checked_mul(cols) != Some(count as u64) {
        return false;
    }
    // `cols <= count` now, so it fits in `usize`; one flag per box offset.
    let cols = cols as usize;
    let mut seen = vec![false; count];
    taps.chunks_exact(2).all(|pair| {
        let (dy, dx) = (pair[0], pair[1]);
        (dy_lo..=dy_hi).contains(&dy)
            && (dx_lo..=dx_hi).contains(&dx)
            && !std::mem::replace(
                &mut seen[dy.abs_diff(dy_lo) as usize * cols + dx.abs_diff(dx_lo) as usize],
                true,
            )
    })
}

/// Launch the u8 morphology kernel (dilate or erode), specialized for the
/// given structuring element.
///
/// `taps` are the active element offsets as `(dy, dx)` pairs relative to
/// the output pixel; they are baked into the kernel source (compiled once per
/// element + op, then cached), at most [`MORPH_MAX_TAPS`] of them. A full box
/// (at least 5 rows or columns) on a single-channel image takes the separable
/// two-pass path instead and has no tap limit.
/// `constant_value` is a device upload of the per-channel constant (read
/// only for [`MorphBorder::Constant`], but must hold `channels` bytes).
/// The launch is queued on `stream`; the call does not synchronize.
///
/// # Errors
///
/// [`CudaMorphologyError::SliceTooSmall`] if `src` or `dst` holds fewer than
/// `width * height * channels` bytes. [`CudaMorphologyError::Cuda`] for a zero
/// image side or block dimension, an odd `taps` length, a tap offset beyond
/// 32768 pixels (fewer on an image side near 2^31), a short
/// `constant_value`, more than [`MORPH_MAX_TAPS`] taps outside the separable
/// path, or a compile, allocation or launch failure.
#[allow(clippy::too_many_arguments)]
pub fn launch_morphology_u8_cuda(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    width: u32,
    height: u32,
    channels: u32,
    taps: &[i32],
    constant_value: &CudaSlice<u8>,
    op: MorphOp,
    border: MorphBorder,
    block_dim: Option<(u32, u32)>,
) -> Result<(), CudaMorphologyError> {
    super::check_geometry(width, height, width, height, block_dim)
        .map_err(CudaMorphologyError::Cuda)?;
    let need = (width as usize) * (height as usize) * (channels as usize);
    if dst.len() < need {
        return Err(CudaMorphologyError::SliceTooSmall {
            got: dst.len(),
            need,
        });
    }
    // Symmetric source check — the kernel gathers up to the same extent and
    // the adapter is not the only caller of this pub launcher.
    if src.len() < need {
        return Err(CudaMorphologyError::SliceTooSmall {
            got: src.len(),
            need,
        });
    }
    if !taps.len().is_multiple_of(2) {
        return Err(CudaMorphologyError::Cuda(
            "taps must be (dy, dx) pairs".into(),
        ));
    }
    check_offsets(taps, width, height)?;
    if constant_value.len() < channels as usize {
        return Err(CudaMorphologyError::Cuda(
            "constant_value must hold at least `channels` bytes".into(),
        ));
    }

    // FULL-BOX structuring elements on C1 take the separable two-pass fast
    // path: max/min are associative, so row-fold + column-fold is EXACTLY
    // the 2D fold (byte-exact; borders map per axis, matching the direct
    // kernel for every padding mode).
    if channels == 1 && !taps.is_empty() {
        let mut ext = (i32::MAX, i32::MIN, i32::MAX, i32::MIN); // dy_lo, dy_hi, dx_lo, dx_hi
        for pair in taps.chunks_exact(2) {
            ext.0 = ext.0.min(pair[0]);
            ext.1 = ext.1.max(pair[0]);
            ext.2 = ext.2.min(pair[1]);
            ext.3 = ext.3.max(pair[1]);
        }
        let wide_enough = (ext.1 - ext.0 + 1) >= 5 || (ext.3 - ext.2 + 1) >= 5;
        if wide_enough && is_full_box(taps, ext) {
            let key = (ctx.cu_ctx() as usize, ext.0, ext.1, ext.2, ext.3, op);
            let cache = SEP_MORPH_KERNELS.get_or_init(Default::default);
            let cached = cache
                .lock()
                .expect("sep morph cache poisoned")
                .get(&key)
                .cloned();
            let (kh, kv) = if let Some(hit) = cached {
                hit
            } else {
                let src_code = morph_sep_src(ext.2, ext.3, ext.0, ext.1, op);
                let built_h = Arc::new(
                    try_compile_with_l1(ctx, &src_code, "morph_sep_h")
                        .map_err(CudaMorphologyError::Cuda)?,
                );
                let built_v = Arc::new(
                    try_compile_with_l1(ctx, &src_code, "morph_sep_v")
                        .map_err(CudaMorphologyError::Cuda)?,
                );
                let mut map = cache.lock().expect("sep morph cache poisoned");
                if map.len() >= MORPH_KERNEL_CACHE_CAP {
                    // Evict one entry, not the whole map (stampede guard).
                    if let Some(k) = map.keys().next().copied() {
                        map.remove(&k);
                    }
                }
                map.entry(key).or_insert((built_h, built_v)).clone()
            };

            let tmp_len = (width as usize) * (height as usize);
            let mut tmp = unsafe { stream.alloc::<u8>(tmp_len) }
                .map_err(|e| CudaMorphologyError::Cuda(e.to_string()))?;

            let border_i = border as i32;
            let (w_i, h_i) = (width as i32, height as i32);
            let grid_w = width.div_ceil(4);

            kh.launch_builder(stream)
                .arg(src)
                .arg(&mut tmp)
                .arg(constant_value)
                .arg(&w_i)
                .arg(&h_i)
                .arg(&border_i)
                .launch_2d(grid_w, height, make_config(grid_w, height, block_dim))
                .map_err(|e| CudaMorphologyError::Cuda(e.to_string()))?;

            return kv
                .launch_builder(stream)
                .arg(&tmp)
                .arg(dst)
                .arg(constant_value)
                .arg(&w_i)
                .arg(&h_i)
                .arg(&border_i)
                .launch_2d(grid_w, height, make_config(grid_w, height, block_dim))
                .map_err(|e| CudaMorphologyError::Cuda(e.to_string()));
        }
    }

    // The taps below are baked into the kernel source; the separable path
    // above builds its kernels from the box extent alone, so only this path
    // has a tap limit.
    if taps.len() / 2 > MORPH_MAX_TAPS {
        return Err(CudaMorphologyError::Cuda(format!(
            "structuring element has {} active taps; the GPU kernel supports \
             at most {MORPH_MAX_TAPS} (use the CPU path for larger elements)",
            taps.len() / 2
        )));
    }

    // Single-channel images take the 4-pixel-per-thread vector kernel
    // (same tap multiset per byte lane via __vmaxu4/__vminu4 — byte-exact);
    // multi-channel and zero-tap elements use the scalar kernel.
    let vectorized = channels == 1 && !taps.is_empty();
    let fn_name = if vectorized {
        "morphology_u8_c1v4"
    } else {
        "morphology_u8"
    };

    let cache = MORPH_KERNELS.get_or_init(Default::default);
    let key = (
        ctx.cu_ctx() as usize,
        taps.to_vec(),
        op,
        vectorized,
        channels,
    );
    let cached = cache
        .lock()
        .expect("morph kernel cache poisoned")
        .get(&key)
        .cloned();
    let kernel = if let Some(hit) = cached {
        hit
    } else {
        let src_code = morph_source(taps, op, channels);
        let built = Arc::new(
            try_compile_with_l1(ctx, &src_code, fn_name).map_err(CudaMorphologyError::Cuda)?,
        );
        let mut map = cache.lock().expect("morph kernel cache poisoned");
        if map.len() >= MORPH_KERNEL_CACHE_CAP {
            // Evict one entry, not the whole map (stampede guard).
            if let Some(k) = map.keys().next().cloned() {
                map.remove(&k);
            }
        }
        map.entry(key).or_insert(built).clone()
    };

    let border_i = border as i32;
    let (w_i, h_i) = (width as i32, height as i32);
    let (grid_w, grid_h) = if vectorized {
        (width.div_ceil(4), height.div_ceil(4))
    } else {
        (width, height)
    };

    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(constant_value)
        .arg(&w_i)
        .arg(&h_i)
        .arg(&channels)
        .arg(&border_i)
        .launch_2d(grid_w, grid_h, make_config(grid_w, grid_h, block_dim))
        .map_err(|e| CudaMorphologyError::Cuda(e.to_string()))
}

// ── Separable box fast path ───────────────────────────────────────────────────

/// Separable two-pass kernels for FULL BOX structuring elements on C1.
///
/// `max`/`min` are associative and commutative, so a box dilate/erode
/// decomposes EXACTLY into a row pass followed by a column pass — the same
/// value multiset folds, byte-exact with the direct kernel and the CPU.
/// Both passes process 4 pixels per thread on u32 words: the row pass
/// assembles shifted 4-byte windows with `__byte_perm` (as in the direct
/// C1 kernel), the column pass reads whole words from consecutive rows —
/// fully coalesced. Borders are handled per pass with the same
/// `map_index` semantics; the horizontal pass resolves x borders, the
/// vertical pass y borders, which matches the 2D border sampling of the
/// direct kernel for every padding mode (each axis' index mapping is
/// independent). A side longer than [`SEP_MAX_UNROLLED`] folds in a loop.
fn morph_sep_src(dx_lo: i32, dx_hi: i32, dy_lo: i32, dy_hi: i32, op: MorphOp) -> String {
    let (vfold, vinit, sfold, sinit) = match op {
        MorphOp::Dilate => ("__vmaxu4", "0u", "max", "0u"),
        MorphOp::Erode => ("__vminu4", "0xffffffffu", "min", "255u"),
    };
    let span = (dx_hi - dx_lo) as usize;
    let rn = span.div_ceil(4) + 1;
    let wn = rn + 1;
    let unroll_x = span < SEP_MAX_UNROLLED;
    let unroll_y = ((dy_hi - dy_lo) as usize) < SEP_MAX_UNROLLED;
    // Past the limit the unrolled lists stay empty and loops replace them below.
    let mut h_folds = String::new();
    for dx in (dx_lo..=dx_hi).filter(|_| unroll_x) {
        let o = (dx - dx_lo) as usize;
        let (wi, rem) = (o / 4, o % 4);
        if rem == 0 {
            let _ = writeln!(h_folds, "        acc = {vfold}(acc, R{wi});");
        } else {
            let sel = 0x3210u32 + 0x1111 * rem as u32;
            let _ = writeln!(
                h_folds,
                "        acc = {vfold}(acc, __byte_perm(R{wi}, R{}, 0x{sel:04x}u));",
                wi + 1
            );
        }
    }
    let mut w_loads = String::new();
    for i in (0..wn).filter(|_| unroll_x) {
        let _ = writeln!(w_loads, "        unsigned int W{i} = __ldg(wp + {i});");
    }
    let mut r_norms = String::new();
    for i in (0..rn).filter(|_| unroll_x) {
        let _ = writeln!(
            r_norms,
            "        unsigned int R{i} = __byte_perm(W{i}, W{}, sel_n);",
            i + 1
        );
    }
    let mut v_folds = String::new();
    for dy in (dy_lo..=dy_hi).filter(|_| unroll_y) {
        let _ = writeln!(
            v_folds,
            "        acc = {vfold}(acc, __ldg((const unsigned int*)(tmp + \
             (size_t)(y + ({dy})) * width) + xw));"
        );
    }
    if !unroll_x {
        (r_norms, h_folds) = sep_row_loop(span, vfold);
    }
    if !unroll_y {
        v_folds = format!(
            "        #pragma unroll 4
        for (int dy = {dy_lo}; dy <= {dy_hi}; ++dy) {{
            acc = {vfold}(acc, __ldg((const unsigned int*)(tmp + (size_t)(y + dy) * width) + xw));
        }}
"
        );
    }

    format!(
        r#"
{MAP_INDEX_SRC}
// Row pass: tmp[y][x] = fold over dx of src[y][x+dx].
extern "C" __global__ void morph_sep_h(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__       tmp,
    const unsigned char* __restrict__ constant_value,
    int width, int height, int border
) {{
    int x0 = 4 * (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x0 >= width || y >= height) return;

    long long idx = (long long)y * width + x0 + ({dx_lo});
    // `x0 + 3 < width` bounds the 4-byte store; the read bound after it is
    // looser when every dx is negative, and the store would then spill into
    // the next row.
    bool vec_ok = x0 + 3 < width
               && x0 >= {neg_dx_lo} && x0 + 3 < width - ({dx_hi})
               && idx >= 3
               && idx + {load_span} <= (long long)width * height;
    if (vec_ok) {{
        const unsigned char* p = src + (size_t)y * width + x0 + ({dx_lo});
        unsigned int s = (unsigned int)((size_t)p & 3u);
        const unsigned int* wp = (const unsigned int*)(p - s);
        unsigned int sel_n = 0x3210u + 0x1111u * s;
{w_loads}{r_norms}        unsigned int acc = {vinit};
{h_folds}        size_t d = (size_t)y * width + x0;
        if (((size_t)(tmp + d) & 3u) == 0u) {{
            *(unsigned int*)(tmp + d) = acc;
        }} else {{
            tmp[d + 0] = (unsigned char)(acc & 0xffu);
            tmp[d + 1] = (unsigned char)((acc >> 8) & 0xffu);
            tmp[d + 2] = (unsigned char)((acc >> 16) & 0xffu);
            tmp[d + 3] = (unsigned char)((acc >> 24) & 0xffu);
        }}
        return;
    }}
    for (int x = x0; x < min(x0 + 4, width); ++x) {{
        unsigned int acc = {sinit};
        for (int dx = {dx_lo}; dx <= {dx_hi}; ++dx) {{
            int sx = x + dx;
            unsigned int v;
            if (sx >= 0 && sx < width) {{
                v = (unsigned int)__ldg(&src[(size_t)y * width + sx]);
            }} else if (border == 0) {{
                v = (unsigned int)__ldg(&constant_value[0]);
            }} else {{
                v = (unsigned int)__ldg(&src[(size_t)y * width + map_index(sx, width, border)]);
            }}
            acc = {sfold}(acc, v);
        }}
        tmp[(size_t)y * width + x] = (unsigned char)acc;
    }}
}}

// Column pass: dst[y][x] = fold over dy of tmp[y+dy][x] — whole-word reads,
// fully coalesced.
extern "C" __global__ void morph_sep_v(
    const unsigned char* __restrict__ tmp,
    unsigned char* __restrict__       dst,
    const unsigned char* __restrict__ constant_value,
    int width, int height, int border
) {{
    int x0 = 4 * (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int y  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (x0 >= width || y >= height) return;

    bool vec_ok = x0 + 3 < width
               && y >= {neg_dy_lo} && y < height - ({dy_hi})
               && ((width & 3) == 0) && ((x0 & 3) == 0);
    if (vec_ok) {{
        unsigned int xw = (unsigned int)x0 >> 2;
        unsigned int acc = {vinit};
{v_folds}        size_t d = (size_t)y * width + x0;
        *(unsigned int*)(dst + d) = acc;
        return;
    }}
    for (int x = x0; x < min(x0 + 4, width); ++x) {{
        unsigned int acc = {sinit};
        for (int dy = {dy_lo}; dy <= {dy_hi}; ++dy) {{
            int sy = y + dy;
            unsigned int v;
            if (sy >= 0 && sy < height) {{
                v = (unsigned int)__ldg(&tmp[(size_t)sy * width + x]);
            }} else if (border == 0) {{
                // The horizontal pass has already folded x; a y-border
                // constant contributes the raw constant, matching the 2D
                // direct kernel where out-of-y taps all read the constant.
                v = (unsigned int)__ldg(&constant_value[0]);
            }} else {{
                v = (unsigned int)__ldg(&tmp[(size_t)map_index(sy, height, border) * width + x]);
            }}
            acc = {sfold}(acc, v);
        }}
        dst[(size_t)y * width + x] = (unsigned char)acc;
    }}
}}
"#,
        neg_dx_lo = -dx_lo,
        neg_dy_lo = -dy_lo,
        load_span = 4 * wn as i64,
    )
}

/// Row-pass folds for a side longer than [`SEP_MAX_UNROLLED`]: four windows
/// per loop step with only two words live, then the last 1-3 windows. Max and
/// min fold in any order, so this equals the unrolled fold. Returns the lines
/// that go before and after the `acc` declaration.
fn sep_row_loop(span: usize, vfold: &str) -> (String, String) {
    let (groups, tail) = ((span + 1) / 4, (span + 1) % 4);
    let fold = |o: usize, pad: &str| match o {
        0 => format!("{pad}acc = {vfold}(acc, Ra);\n"),
        _ => format!(
            "{pad}acc = {vfold}(acc, __byte_perm(Ra, Rb, 0x{:04x}u));\n",
            0x3210 + 0x1111 * o
        ),
    };
    let step: String = (0..4).map(|o| fold(o, "            ")).collect();
    let mut folds = format!(
        "        #pragma unroll 4
        for (int i = 0; i < {groups}; ++i) {{
            Wb = Wc;
            Wc = __ldg(wp + i + 2);
            unsigned int Rb = __byte_perm(Wb, Wc, sel_n);
{step}            Ra = Rb;
        }}
"
    );
    if tail > 1 {
        let next = groups + 2;
        let _ = writeln!(
            folds,
            "        unsigned int Rb = __byte_perm(Wc, __ldg(wp + {next}), sel_n);"
        );
    }
    folds.extend((0..tail).map(|o| fold(o, "        ")));
    let head = "        unsigned int Wb = __ldg(wp), Wc = __ldg(wp + 1);
        unsigned int Ra = __byte_perm(Wb, Wc, sel_n);
";
    (head.to_string(), folds)
}

#[cfg(test)]
mod tests;
