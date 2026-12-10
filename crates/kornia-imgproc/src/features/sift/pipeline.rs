//! End-to-end CPU SIFT: base image, octave loop, and the reference's final
//! ordering.
//!
//! # Measured position
//!
//! On mh01 (752x480), median of 5, against `cv::SIFT` on one thread:
//!
//! ```text
//! OpenCV 5.0.0   225.4 ms      OpenCV 4.13.0   223.1 ms     (both 2515 kp)
//!
//! ours, fo=-1            ~138 ms exact    ~108 ms fast      1.6x / 2.1x
//! ours, fo=0, 4 octaves   ~40 ms exact     ~32 ms fast      5.7x / 7.1x
//! ```
//!
//! The two OpenCV versions are within 1% of each other — 5.0 dropped the Tegra
//! HAL that accelerates `exp`/`atan2`/`magnitude` on aarch64, and it makes no
//! measurable difference to SIFT.
//!
//! There is deliberately **no whole-layer gradient precompute** on this path.
//! Deriving magnitude and angle inside the orientation and descriptor loops is
//! what the reference does, and it is what the CUDA twin does too
//! (`cuda/sift/orientation.rs` and `cuda/sift/descriptor.rs` both take the
//! `dx`/`dy` stencil per sample) — so the two backends agree here.
//!
//! The precompute this replaced evaluated `magnitude` and `atan2` for every
//! pixel of every searched layer — 5.63M of them on a 752x480 frame — when the
//! keypoint patches only ever read about 3.1M. Measured at 30.9 ms saved
//! against 20.9 ms added, and it drops ~46 MB of workspace.
//!
//! The ceiling is set by one comparison: OpenCV's own `GaussianBlur` runs the
//! scale space's five layers in 42.7 ms, ours in 45.0 single-threaded. We are at
//! 0.95x of OpenCV *per core*, so the speedup has to come from threading, and
//! six cores bound that near 6x — which is where `fo=0` lands. Every lever has
//! been implemented and measured: threading, four-accumulator latency hiding,
//! a 4-lane NEON HAL, and the symmetric row filter. A rotated-frame descriptor
//! that samples a fixed 576 points regardless of scale was implemented too and
//! **regressed on CPU** despite sampling a third as many points — the rotated
//! walk loses the sequential row access the reference's stencil gets. It is
//! worth 2.9x on the GPU, where the access pattern does not matter the same
//! way, and lives there only.

use crate::parallel::prelude::*;

use super::descriptor::{compute_descriptor, descriptor_inputs, DescriptorScratch, DESCR_LEN};
use super::detect::{find_extrema, RawKeypoint};
use super::hal::grow_to;
use super::orient::{assign_orientations, OrientScratch, OrientedKeypoint, ORI_HIST_BINS};
use super::params::{
    gaussian_kernel_f32_into, gaussian_ksize, validate_source, SiftConfig, SiftConfigError,
};
use super::scalespace::{blur_layer, min_rows, StripScratch};

/// Keypoints per rayon task in the orientation stage. One orientation is
/// ~2.5 us of work on an AVX2 core, so this keeps a task near the ~100 us a
/// split can cost in thread wake-up (see `scalespace::MIN_TASK_PIXELS`).
const MIN_TASK_ORIENT: usize = 32;

/// Keypoints per rayon task in the descriptor stage, ~9 us each; see
/// [`MIN_TASK_ORIENT`].
const MIN_TASK_DESCRIBE: usize = 16;

// These three types are the backend-independent vocabulary of the pipeline, so
// like `params` they have one definition and `cuda::sift` re-exports it. They
// were declared twice — identical fields, identical derives — which meant the
// two backends' results were nominally different types and the Python binding
// had to import one of them under an alias.

/// Which scale the pyramid starts from.
///
/// `Double` matches OpenCV, COLMAP and VLFeat, which all upsample 2x before
/// building the pyramid; it roughly doubles the keypoint count and costs about
/// 3.6x the time. `Native` starts at the input resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstOctave {
    /// `first_octave = -1`: upsample 2x first (the reference's default).
    Double,
    /// `first_octave = 0`: start at the input resolution.
    Native,
}

/// A detected, oriented and described keypoint, in input-image coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiftKeypoint {
    /// Column, in input-image pixels.
    pub x: f32,
    /// Row, in input-image pixels.
    pub y: f32,
    /// Diameter of the meaningful neighbourhood.
    pub size: f32,
    /// Dominant gradient orientation, in degrees, clockwise from +x.
    pub angle: f32,
    /// Contrast at the refined extremum.
    pub response: f32,
    /// Packed `octave | (layer << 8) | (round((xi + 0.5) * 255) << 16)`.
    pub octave: i32,
}

/// Host-side result of a full detect-and-compute pass.
#[derive(Debug, Clone, Default)]
pub struct SiftFeatures {
    /// One entry per oriented keypoint.
    pub keypoints: Vec<SiftKeypoint>,
    /// Row-major `keypoints.len() * 128` descriptor block.
    pub descriptors: Vec<f32>,
}

impl SiftFeatures {
    /// Number of keypoints.
    pub fn len(&self) -> usize {
        self.keypoints.len()
    }
    /// Whether any keypoint was found.
    pub fn is_empty(&self) -> bool {
        self.keypoints.is_empty()
    }
}

/// Caller-owned output slices for [`detect_and_compute_into`].
#[derive(Debug)]
pub struct SiftOutput<'a> {
    /// Destination slice for surviving keypoints; its length caps the written count.
    pub keypoints: &'a mut [SiftKeypoint],
    /// Destination slice for row-major `128`-f32 descriptors (`>= keypoints.len() * DESCR_LEN`).
    pub descriptors: &'a mut [f32],
}

/// Separable bilinear 2x upsample forming the base of octave 0.
///
/// This is the reference's ordinary resize, **not** its precise-upscale affine
/// warp — the option defaults to off, and the two differ by a quarter pixel,
/// which shifts every downstream keypoint.
fn upsample2x(
    src: &[f32],
    sw: usize,
    sh: usize,
    dst: &mut [f32],
    hbuf: &mut [f32],
    parallel: bool,
) {
    let (dw, dh) = (sw * 2, sh * 2);
    // For a 2x upscale the source tap reduces to a parity test with weights
    // {0.75, 0.25}: `d/2 - 0.25` is exact in f32 for any integer `d`.
    let tap = |d: usize, n: usize| -> (usize, f32) {
        let odd = d & 1;
        let mut s = (d >> 1) as isize - ((odd ^ 1) as isize);
        let mut f = if odd == 1 { 0.25f32 } else { 0.75f32 };
        if s < 0 {
            f = 0.0;
            s = 0;
        }
        if s >= n as isize - 1 {
            f = 0.0;
            s = n as isize - 1;
        }
        (s as usize, f)
    };

    // Separate the two axes instead of evaluating a full bilinear per output
    // pixel. The row lerp of a given source row is what the fused form calls
    // `r0` for one output row and `r1` for the next, so it was computed twice
    // for every source row; here it is computed once. Bit-exact by
    // construction: the horizontal expression and its operands are unchanged,
    // and the vertical lerp still combines exactly those two values.
    let horiz = |(sy, hrow): (usize, &mut [f32])| {
        let base = sy * sw;
        // `x` advances (and `row` is read) only inside the NEON block, so
        // the x86 fallback build sees them unused — allow, don't gate the
        // declaration, since the tail loops below consume `x` on both.
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut x = 0usize;
        #[cfg(target_arch = "aarch64")]
        let row = &src[base..base + sw];

        // Vector body: away from the two clamped outputs (x = 0 and
        // x = dw-1) the taps are a fixed two-phase pattern —
        //   even x = 2m: src[m-1]*0.25 + src[m]*0.75
        //   odd  x = 2m+1: src[m]*0.75 + src[m+1]*0.25
        // so four source pixels yield eight outputs: two mul+mul+add
        // vectors (the scalar's exact expression shape — no FMA, Rust
        // does not contract) interleaved with vzip. The scalar loop
        // below remains the head (x < 2), the tail, and the whole row
        // for the non-NEON build.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            if sw >= 6 {
                let mut m = 1usize;
                x = 2;
                while m + 5 <= sw {
                    let am1 = vld1q_f32(row.as_ptr().add(m - 1));
                    let a = vld1q_f32(row.as_ptr().add(m));
                    let ap1 = vld1q_f32(row.as_ptr().add(m + 1));
                    // even: src[m-1]*(1-0.75) + src[m]*0.75
                    let e = vaddq_f32(vmulq_n_f32(am1, 0.25), vmulq_n_f32(a, 0.75));
                    // odd: src[m]*(1-0.25) + src[m+1]*0.25
                    let o = vaddq_f32(vmulq_n_f32(a, 0.75), vmulq_n_f32(ap1, 0.25));
                    vst1q_f32(hrow.as_mut_ptr().add(x), vzip1q_f32(e, o));
                    vst1q_f32(hrow.as_mut_ptr().add(x + 4), vzip2q_f32(e, o));
                    m += 4;
                    x += 8;
                }
            }
        }

        for (xx, o) in hrow.iter_mut().enumerate().skip(x) {
            let (sx, fx) = tap(xx, sw);
            let sx1 = (sx + 1).min(sw - 1);
            *o = src[base + sx] * (1.0 - fx) + src[base + sx1] * fx;
        }
        // The head (x = 0..2) is not covered by the vector loop.
        for (xx, o) in hrow.iter_mut().enumerate().take(x.min(2)) {
            let (sx, fx) = tap(xx, sw);
            let sx1 = (sx + 1).min(sw - 1);
            *o = src[base + sx] * (1.0 - fx) + src[base + sx1] * fx;
        }
    };
    if parallel {
        hbuf[..sh * dw]
            .par_chunks_mut(dw)
            .enumerate()
            .with_min_len(min_rows(dw))
            .for_each(horiz);
    } else {
        hbuf[..sh * dw].chunks_mut(dw).enumerate().for_each(horiz);
    }

    let vert = |(y, row): (usize, &mut [f32])| {
        let (sy, fy) = tap(y, sh);
        let sy1 = (sy + 1).min(sh - 1);
        let (r0, r1) = (&hbuf[sy * dw..sy * dw + dw], &hbuf[sy1 * dw..sy1 * dw + dw]);
        for ((o, a), b) in row.iter_mut().zip(r0.iter()).zip(r1.iter()) {
            *o = a * (1.0 - fy) + b * fy;
        }
    };
    if parallel {
        dst[..dw * dh]
            .par_chunks_mut(dw)
            .enumerate()
            .with_min_len(min_rows(dw))
            .for_each(vert);
    } else {
        dst[..dw * dh].chunks_mut(dw).enumerate().for_each(vert);
    }
}

/// Nearest stride-2 subsample — **not** a blur-and-decimate, which would break
/// parity with the reference.
fn downsample(
    src: &[f32],
    sw: usize,
    sh: usize,
    dst: &mut [f32],
    dw: usize,
    dh: usize,
    parallel: bool,
) {
    // The only caller passes `dw = sw / 2`, `dh = sh / 2`, and under that the
    // general rescale index reduces to the even pixel: `sw ∈ {2dw, 2dw+1}`, so
    // `(x * sw) / dw = 2x + x/dw = 2x` for every `x < dw` (identically for y).
    // The general form cost a non-pipelined 64-bit `udiv` per output pixel —
    // ~15 cycles in a loop that is otherwise one load and one store — and this
    // function sits between two stage probes, so none of it ever showed up in
    // a breakdown. Keep the general path for any future caller that halves
    // differently.
    let halving = dw > 0 && dh > 0 && sw / 2 == dw && sh / 2 == dh;
    let row_fn = |(y, row): (usize, &mut [f32])| {
        if halving {
            let r = &src[(2 * y) * sw..(2 * y) * sw + sw];
            for (x, o) in row.iter_mut().enumerate() {
                *o = r[2 * x];
            }
        } else {
            let sy = (y * sh) / dh;
            for (x, o) in row.iter_mut().enumerate() {
                *o = src[sy * sw + (x * sw) / dw];
            }
        }
    };
    if parallel {
        dst[..dw * dh]
            .par_chunks_mut(dw)
            .enumerate()
            .with_min_len(min_rows(dw))
            .for_each(row_fn);
    } else {
        dst[..dw * dh].chunks_mut(dw).enumerate().for_each(row_fn);
    }
}

/// Reusable scratch for [`detect_and_compute`].
///
/// The pipeline touches about a dozen full-resolution planes. Allocating and
/// zeroing those per call is tens of megabytes of pure overhead at `fo=-1`,
/// which is why a streaming caller should hold one of these and reuse it. This
/// is the same reason the CUDA path owns a plan object.
///
/// Only the Gaussian layers something reads after their octave is done stay
/// resident: layers `1..=n_octave_layers`, which orientation, the deferred
/// descriptors and the next octave's downsample read. Layer 0 and the layer
/// above the searched ones live in two scratch planes reused by every octave,
/// and the top layer is never stored at all — only its DoG is ever read. At
/// the default configuration that is 11 planes rather than 15.
#[derive(Default)]
pub struct SiftWorkspace {
    /// Layer 0 of the current octave: the blurred base, then each downsample.
    /// Also the 2x upsample's row scratch, before the base blur overwrites it.
    g0: Vec<f32>,
    /// Layer `n_octave_layers + 1` of the current octave, the last one another
    /// layer is blurred from. Also holds the 2x-upsampled base until it is
    /// blurred into `g0`.
    g_top: Vec<f32>,
    /// Resident Gaussian layers: `pyr[octave][layer - 1]` for layers
    /// `1..=n_octave_layers`.
    ///
    /// Resident for the whole frame so descriptors can run after the keypoint
    /// budget has been applied — the reference applies `retainBest` before
    /// `calcDescriptors`. Octave sizes are a geometric series, so holding all of
    /// them is ~1.33x the single-octave slab.
    pyr: Vec<Vec<Vec<f32>>>,
    dog: Vec<f32>,
    /// One ring per blur strip (see `scalespace::blur_layer`): at most
    /// `2 * ksize` rows each, at most one strip per worker thread.
    strips: Vec<StripScratch>,
    /// Cached kernel key: `(n_octave_layers, sigma.to_bits(), first_octave)`.
    cached_key: Option<(usize, u64, FirstOctave)>,
    layer_sigmas: Vec<f64>,
    base_kernel: Vec<f32>,
    layer_kernels: Vec<Vec<f32>>,
    kernel_tmp: Vec<f64>,
    oct_dims: Vec<(usize, usize)>,
    raw_kps: Vec<RawKeypoint>,
    raw_kps_scratch: Vec<RawKeypoint>,
    layer_offsets: Vec<usize>,
    all_oriented: Vec<(OrientedKeypoint, usize, usize)>,
    orient_scratch: OrientScratch,
    orient_one: Vec<OrientedKeypoint>,
    scratch_kps: Vec<SiftKeypoint>,
    order: Vec<usize>,
    dedup_out: Vec<usize>,
    rank: Vec<usize>,
    desc_scratch: DescriptorScratch,
}

impl SiftWorkspace {
    /// Preallocate all pyramid, DoG, blur-strip, kernel, and keypoint buffers
    /// for frames up to `max_w x max_h` (including [`FirstOctave::Double`]) and
    /// up to `max_keypoints` pre-cap keypoints under the default [`SiftConfig`].
    ///
    /// `max_keypoints` sizes the internal pre-cap keypoint buffers (raw extrema,
    /// oriented candidates, and ordering/ranking scratch) before `cfg.n_features`
    /// or `out.keypoints.len()` capping is applied. If a frame generates more
    /// intermediate keypoints than `max_keypoints`, those buffers grow once to
    /// fit. Pass `0` for `max_w` or `max_h` to skip pyramid preallocation, or
    /// `0` for `max_keypoints` when only using empty output buffers.
    ///
    /// Use [`SiftWorkspace::default()`] for an empty workspace that sizes on
    /// first use.
    pub fn new(max_w: usize, max_h: usize, max_keypoints: usize) -> Self {
        // Maximum patch side (`2 * r + 1`) preallocated for orientation
        // histograms. Under the default `SiftConfig` (`sigma = 1.6`,
        // `n_octave_layers = 3`), `scl_octv < 1.6 * 2^(3.5 / 3) ≈ 3.59`, so
        // `ORI_RADIUS * scl_octv` gives radius `<= 16` (`side <= 33`); `65`
        // (`radius = 32`) adds headroom for larger sigmas while keeping
        // `OrientScratch` under ~85 KiB.
        const MAX_ORI_PATCH_SIDE: usize = 65;
        // Maximum patch side (`2 * r + 1`) preallocated for descriptor
        // patches. Under the default `SiftConfig`,
        // `DESCR_SCL_FCTR * scl * sqrt(2) * (DESCR_WIDTH + 1) / 2` gives
        // radius `<= 38` (`side <= 77`); `105` (`radius = 52`) adds headroom
        // while keeping `DescriptorScratch` around ~300 KiB.
        const MAX_DESC_PATCH_SIDE: usize = 105;

        let mut ws = Self::default();
        let default_cfg = SiftConfig::default();
        ws.update_kernels(&default_cfg, FirstOctave::Native);
        ws.cached_key = Some((
            default_cfg.n_octave_layers,
            default_cfg.sigma.to_bits(),
            FirstOctave::Native,
        ));

        let cw_max = max_w.saturating_mul(2);
        let ch_max = max_h.saturating_mul(2);
        let plane_max = cw_max.saturating_mul(ch_max);
        let n_oct_max = if plane_max > 0 {
            let n_res = default_cfg.n_octave_layers;
            let n_dog = default_cfg.n_octave_layers.saturating_add(2);
            let n_oct = default_cfg.n_octaves(cw_max.min(ch_max), -1);
            ws.ensure(plane_max, n_res, n_dog, n_oct);

            let max_ksize = ws
                .layer_kernels
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0)
                .max(ws.base_kernel.len());
            ws.strips = Vec::from([StripScratch::with_capacity(cw_max, max_ksize)]);

            let ori_cap = MAX_ORI_PATCH_SIDE
                .saturating_mul(MAX_ORI_PATCH_SIDE)
                .min(plane_max);
            ws.orient_scratch = OrientScratch::with_capacity(ori_cap);
            let max_diag = (cw_max as f32).hypot(ch_max as f32) as usize;
            let max_side = max_diag
                .saturating_mul(2)
                .saturating_add(1)
                .min(MAX_DESC_PATCH_SIDE);
            let desc_cap = ch_max.min(max_side).saturating_mul(max_side);
            ws.desc_scratch = DescriptorScratch::with_capacity(desc_cap);
            n_oct
        } else {
            0
        };

        ws.oct_dims = Vec::with_capacity(n_oct_max);
        ws.raw_kps = Vec::with_capacity(max_keypoints);
        ws.raw_kps_scratch = Vec::with_capacity(max_keypoints);
        ws.layer_offsets = Vec::with_capacity(default_cfg.n_octave_layers.saturating_add(1));
        ws.all_oriented = Vec::with_capacity(max_keypoints);
        ws.orient_one = Vec::with_capacity(ORI_HIST_BINS);
        ws.scratch_kps = Vec::with_capacity(max_keypoints);
        ws.order = Vec::with_capacity(max_keypoints);
        ws.dedup_out = Vec::with_capacity(max_keypoints);
        ws.rank = Vec::with_capacity(max_keypoints);
        ws
    }

    /// Recompute layer sigmas and Gaussian kernels into reusable workspace vectors.
    fn update_kernels(&mut self, cfg: &SiftConfig, first_octave: FirstOctave) {
        let doubled = first_octave == FirstOctave::Double;
        let n_layers = cfg.n_octave_layers + 3;
        cfg.layer_sigmas_into(&mut self.layer_sigmas);
        let base_sigma = cfg.base_sig_diff(doubled) as f64;
        gaussian_kernel_f32_into(
            gaussian_ksize(base_sigma),
            base_sigma,
            &mut self.kernel_tmp,
            &mut self.base_kernel,
        );
        let n_lk = n_layers - 1;
        if self.layer_kernels.len() < n_lk {
            self.layer_kernels.resize_with(n_lk, Vec::new);
        }
        for (i, slot) in self.layer_kernels.iter_mut().take(n_lk).enumerate() {
            let s = self.layer_sigmas[i + 1];
            gaussian_kernel_f32_into(gaussian_ksize(s), s, &mut self.kernel_tmp, slot);
        }
    }

    /// Size the buffers for a frame, keeping each one that is already big
    /// enough.
    ///
    /// Every buffer is checked against what this frame reads from it, not
    /// against one summary size: a later frame can have fewer pixels but more
    /// octaves (1000x100 then 300x300), and sizing on the plane alone reused a
    /// pyramid one octave short and indexed past it.
    ///
    /// Each buffer only grows, and only to this frame's need, so alternating
    /// between two shapes settles instead of reallocating every frame. Growing
    /// every buffer to the largest plane *and* the largest layer count seen
    /// instead sized a 32x32 frame with 32 layers, after a 512x512 one with 3,
    /// as 32 layers of 512x512: 78.7 MiB where the two frames need 11.3 MiB.
    fn ensure(&mut self, plane: usize, n_res: usize, n_dog: usize, n_oct: usize) {
        grow_to(&mut self.g0, plane);
        grow_to(&mut self.g_top, plane);
        if self.pyr.len() < n_oct {
            self.pyr.resize_with(n_oct, Vec::new);
        }
        for (o, oct) in self.pyr.iter_mut().enumerate().take(n_oct) {
            if oct.len() < n_res {
                oct.resize_with(n_res, Vec::new);
            }
            // An octave of a `cw x ch` frame is `(cw >> o) x (ch >> o)`, at
            // most `plane >> 2o` pixels.
            let op = (plane >> (2 * o)).max(16);
            for layer in oct.iter_mut().take(n_res) {
                grow_to(layer, op);
            }
        }
        grow_to(&mut self.dog, plane * n_dog);
    }
}

/// Detect, orient and describe against caller-owned scratch.
///
/// Prefer this when processing more than one frame: it is the same work without
/// the per-call allocation of ~20 full-resolution planes.
///
/// # Arguments
///
/// * `ws` - Reusable scratch, sized on first use; a later frame regrows only
///   the buffers it needs more of. Keep one per thread and pass it every call.
/// * All remaining arguments are as in [`detect_and_compute_into`].
///
/// # Returns
///
/// [`SiftFeatures`]: the keypoints in the reference's final order, and a
/// row-major `keypoints.len() * 128` descriptor block. `ws` affects
/// allocation, never the result.
///
/// # Errors
///
/// [`SiftConfigError::SourceLen`] if `src.len() < w * h`, and
/// [`SiftConfigError::Invalid`] if the dimensions overflow or a parameter in
/// `cfg` is out of range (for example `n_octave_layers == 0`).
///
/// # Example
///
/// ```rust
/// use kornia_imgproc::features::{sift_detect_and_compute, FirstOctave, SiftConfig, SiftWorkspace};
///
/// let (w, h) = (64, 64);
/// let img = vec![0.0f32; w * h];
/// let cfg = SiftConfig::default();
/// let mut ws = SiftWorkspace::default();
/// for _frame in 0..2 {
///     let feats = sift_detect_and_compute(
///         &mut ws, &img, w, h, &cfg, FirstOctave::Native, usize::MAX, false,
///     )?;
///     assert!(feats.is_empty()); // a flat image has no extrema
/// }
/// # Ok::<(), kornia_imgproc::features::SiftConfigError>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn detect_and_compute(
    ws: &mut SiftWorkspace,
    src: &[f32],
    w: usize,
    h: usize,
    cfg: &SiftConfig,
    first_octave: FirstOctave,
    max_octaves: usize,
    fast: bool,
) -> Result<SiftFeatures, SiftConfigError> {
    let parallel = true;
    let (n, timings) = detect_and_order(
        ws,
        src,
        w,
        h,
        cfg,
        first_octave,
        max_octaves,
        fast,
        None,
        parallel,
    )?;
    let keypoints: Vec<SiftKeypoint> = ws.dedup_out[..n]
        .iter()
        .map(|&i| ws.scratch_kps[i])
        .collect();
    let mut descriptors = vec![0.0f32; n * DESCR_LEN];
    describe_selected(ws, n, &mut descriptors, timings, parallel);
    Ok(SiftFeatures {
        keypoints,
        descriptors,
    })
}

/// Detect, orient and describe into caller-owned fixed-capacity output slices.
///
/// Executes sequentially even when the `rayon` feature is enabled so that
/// steady-state calls perform zero heap allocations when `ws` is sized via
/// [`SiftWorkspace::new`] for at least `w x h` and the frame's pre-cap keypoint
/// counts stay within `ws`'s preallocated capacity.
///
/// # Arguments
///
/// * `ws` - Reusable scratch sized via [`SiftWorkspace::new`] (for zero-alloc
///   steady-state calls) or [`SiftWorkspace::default()`] (sizes on first use).
/// * `src` - Row-major grayscale source image (typically in `0.0..=255.0`),
///   holding at least `w * h` elements.
/// * `w` - Source width in pixels (must be non-zero).
/// * `h` - Source height in pixels (must be non-zero).
/// * `cfg` - SIFT configuration parameters ([`SiftConfig`]).
/// * `first_octave` - Starting scale ([`FirstOctave::Double`] for `first_octave = -1`,
///   [`FirstOctave::Native`] for `0`).
/// * `max_octaves` - Maximum number of octaves (`usize::MAX` for unlimited; must be non-zero).
/// * `fast` - When `true`, uses symmetric row-pass Gaussian blur for speed;
///   when `false`, uses exact reference accumulation.
/// * `out` - Caller-owned output slices ([`SiftOutput`]).
///
/// # Returns
///
/// The number `n` of keypoints written (`n <= out.keypoints.len()`):
///
/// * `out.keypoints[..n]` holds the surviving keypoints in the reference's
///   final order, and `out.descriptors[..n * DESCR_LEN]` holds their row-major
///   `128`-`f32` descriptors.
/// * `out.keypoints[n..]` and `out.descriptors[n * DESCR_LEN..]` are left
///   untouched.
/// * If `cfg.n_features > 0`, `retainBest` is applied first (preserving ties at
///   the cutoff response, so more than `cfg.n_features` keypoints may remain).
///   If more than `out.keypoints.len()` keypoints survive after that, the
///   `out.keypoints.len()` highest-response keypoints are retained in their
///   existing relative order.
/// * If `out.keypoints.is_empty()`, validates inputs and returns `Ok(0)`
///   immediately without building the pyramid or touching `ws`.
///
/// # Errors
///
/// [`SiftConfigError::SourceLen`] if `src.len() < w * h`, and
/// [`SiftConfigError::Invalid`] if `w == 0` or `h == 0`, `w * h` or
/// `out.keypoints.len() * DESCR_LEN` overflows, a parameter in `cfg` or
/// `max_octaves` is invalid, or
/// `out.descriptors.len() < out.keypoints.len() * DESCR_LEN`.
///
/// # Example
///
/// ```rust
/// use kornia_imgproc::features::{
///     sift_detect_and_compute_into, FirstOctave, SiftConfig, SiftKeypoint, SiftOutput,
///     SiftWorkspace, DESCR_LEN,
/// };
///
/// let (w, h, max_kp) = (64, 64, 64);
/// let img = vec![0.0f32; w * h];
/// let cfg = SiftConfig::default();
/// let mut ws = SiftWorkspace::new(w, h, max_kp);
/// let mut kps = vec![
///     SiftKeypoint {
///         x: 0.0,
///         y: 0.0,
///         size: 0.0,
///         angle: 0.0,
///         response: 0.0,
///         octave: 0,
///     };
///     max_kp
/// ];
/// let mut desc = vec![0.0f32; max_kp * DESCR_LEN];
/// let mut out = SiftOutput {
///     keypoints: &mut kps,
///     descriptors: &mut desc,
/// };
/// let n = sift_detect_and_compute_into(
///     &mut ws, &img, w, h, &cfg, FirstOctave::Native, usize::MAX, false, &mut out,
/// )?;
/// assert_eq!(n, 0);
/// # Ok::<(), kornia_imgproc::features::SiftConfigError>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn detect_and_compute_into(
    ws: &mut SiftWorkspace,
    src: &[f32],
    w: usize,
    h: usize,
    cfg: &SiftConfig,
    first_octave: FirstOctave,
    max_octaves: usize,
    fast: bool,
    out: &mut SiftOutput<'_>,
) -> Result<usize, SiftConfigError> {
    let need_desc =
        out.keypoints.len().checked_mul(DESCR_LEN).ok_or_else(|| {
            SiftConfigError::Invalid("descriptor output capacity overflow".into())
        })?;
    if out.descriptors.len() < need_desc {
        return Err(SiftConfigError::Invalid(format!(
            "descriptor buffer has {} elements, need at least {} for {} keypoints",
            out.descriptors.len(),
            need_desc,
            out.keypoints.len(),
        )));
    }
    validate_source(src.len(), w, h)?;
    cfg.validate(max_octaves)?;
    if out.keypoints.is_empty() {
        return Ok(0);
    }
    let (n, timings) = detect_and_order(
        ws,
        src,
        w,
        h,
        cfg,
        first_octave,
        max_octaves,
        fast,
        Some(out.keypoints.len()),
        false,
    )?;
    for (dst, &i) in out.keypoints[..n].iter_mut().zip(ws.dedup_out[..n].iter()) {
        *dst = ws.scratch_kps[i];
    }
    describe_selected(ws, n, &mut out.descriptors[..n * DESCR_LEN], timings, false);
    Ok(n)
}

struct StageTimings {
    probe: bool,
    t_base: f64,
    t_blur: f64,
    t_det: f64,
    t_ori: f64,
}

#[allow(clippy::too_many_arguments)]
fn detect_and_order(
    ws: &mut SiftWorkspace,
    src: &[f32],
    w: usize,
    h: usize,
    cfg: &SiftConfig,
    first_octave: FirstOctave,
    max_octaves: usize,
    fast: bool,
    max_out: Option<usize>,
    parallel: bool,
) -> Result<(usize, StageTimings), SiftConfigError> {
    // Validated through the same selector the CUDA path uses, so which inputs
    // are rejected does not depend on where the image lives.
    let t_start = std::time::Instant::now();
    validate_source(src.len(), w, h)?;
    cfg.validate(max_octaves)?;
    let doubled = first_octave == FirstOctave::Double;
    let (mut cw, mut ch) = if doubled { (w * 2, h * 2) } else { (w, h) };

    let n_layers = cfg.n_octave_layers + 3;
    let n_dog = cfg.n_octave_layers + 2;
    let kernel_key = (cfg.n_octave_layers, cfg.sigma.to_bits(), first_octave);
    if ws.cached_key != Some(kernel_key) {
        ws.update_kernels(cfg, first_octave);
        ws.cached_key = Some(kernel_key);
    }

    let plane = cw * ch;
    let n_res = cfg.n_octave_layers;
    let n_oct = cfg
        .n_octaves(cw.min(ch), if doubled { -1 } else { 0 })
        .min(max_octaves);
    ws.ensure(plane, n_res, n_dog, n_oct);
    let SiftWorkspace {
        g0,
        g_top,
        pyr,
        dog,
        strips,
        base_kernel,
        layer_kernels,
        oct_dims,
        raw_kps,
        raw_kps_scratch,
        layer_offsets,
        all_oriented,
        orient_scratch,
        orient_one,
        scratch_kps,
        order,
        dedup_out,
        rank,
        ..
    } = ws;
    // The base layer is blurred straight from wherever the base lives: the
    // upsample's output, or the caller's own buffer at native scale — copying
    // it into a workspace plane first bought nothing.
    let base: &[f32] = if doubled {
        upsample2x(src, w, h, g_top, g0, parallel);
        &g_top[..plane]
    } else {
        // Slice: `validate_source` only requires `src` to be *at least* `w * h`.
        &src[..plane]
    };
    blur_layer(
        base,
        Some(&mut g0[..plane]),
        None,
        cw,
        ch,
        base_kernel,
        fast,
        strips,
        parallel,
    );

    // KORNIA_SIFT_STAGES=1 breaks the pass down. Each probe is a plain elapsed
    // measurement -- no synchronisation needed on CPU -- so the total is not
    // inflated the way the CUDA equivalent is.
    // Read once: this is a per-frame path and `env::var` locks and allocates.
    // Same treatment as the CUDA path in `cuda::sift::plan`.
    static PROBE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let probe = *PROBE.get_or_init(|| std::env::var("KORNIA_SIFT_STAGES").is_ok());
    let (mut t_blur, mut t_det, mut t_ori) = (0.0f64, 0.0f64, 0.0f64);
    let mark = || std::time::Instant::now();

    // The base image build is a stage in its own right: it upsamples and blurs
    // a full plane, and it sat outside every probe until it was measured at
    // 12 ms — the same way the gradient pass hid between two timers.
    let t_base = t_start.elapsed().as_secs_f64() * 1e3;

    all_oriented.clear();
    // The deferred descriptor pass needs each octave's dimensions; the loop
    // halves with integer division, which is not `>>` for odd sizes.
    oct_dims.clear();

    for (octv, oct) in pyr.iter_mut().enumerate().take(n_oct) {
        if cw < 16 || ch < 16 {
            break;
        }
        let p = cw * ch;
        oct_dims.push((cw, ch));
        let tb = mark();
        // Layer `i` is blurred from layer `i - 1` and its DoG is the
        // difference: layers `1..=n_res` are resident, `n_res + 1` goes to
        // `g_top`, and the top one only into its DoG.
        for i in 1..n_layers {
            let k = &layer_kernels[i - 1];
            let dg = Some(&mut dog[(i - 1) * p..i * p]);
            if i == 1 {
                blur_layer(
                    &g0[..p],
                    Some(&mut oct[0][..p]),
                    dg,
                    cw,
                    ch,
                    k,
                    fast,
                    strips,
                    parallel,
                );
            } else if i <= n_res {
                let (lo, hi) = oct.split_at_mut(i - 1);
                blur_layer(
                    &lo[i - 2][..p],
                    Some(&mut hi[0][..p]),
                    dg,
                    cw,
                    ch,
                    k,
                    fast,
                    strips,
                    parallel,
                );
            } else if i == n_res + 1 {
                blur_layer(
                    &oct[n_res - 1][..p],
                    Some(&mut g_top[..p]),
                    dg,
                    cw,
                    ch,
                    k,
                    fast,
                    strips,
                    parallel,
                );
            } else {
                blur_layer(&g_top[..p], None, dg, cw, ch, k, fast, strips, parallel);
            }
        }

        if probe {
            t_blur += tb.elapsed().as_secs_f64() * 1e3;
        }

        let td = mark();
        raw_kps.clear();
        for layer in 1..=cfg.n_octave_layers {
            find_extrema(
                &dog[..p * n_dog],
                cw,
                ch,
                n_dog,
                layer,
                octv,
                cfg,
                raw_kps,
                parallel,
            );
        }
        if probe {
            t_det += td.elapsed().as_secs_f64() * 1e3;
        }
        let to = mark();
        // One pass over the whole octave rather than one per layer:
        // each keypoint reads the Gaussian of the layer refinement moved it to,
        // and all of them are built by now. The stable bucket pass makes the
        // order exactly the old per-layer grouping (layer-major, detection
        // order within a layer) without allocating, and each task appends into
        // one buffer instead of allocating a `Vec` per keypoint.
        group_raw_kps_by_layer(raw_kps, raw_kps_scratch, layer_offsets, n_res);
        let layers = &*oct;
        // The refined layer travels with each keypoint as a plain integer
        // rather than being decoded from the packed `octave` field, which
        // only has eight bits for it.
        if parallel {
            let oriented: Vec<Vec<(OrientedKeypoint, usize)>> = raw_kps
                .par_iter()
                .with_min_len(MIN_TASK_ORIENT)
                .par_fold(
                    || (OrientScratch::new(), Vec::new(), Vec::new()),
                    |(mut sc, mut one, mut o), kp| {
                        // `layer` is in `1..=n_res`: refinement rejects any other.
                        let layer = kp.layer as usize;
                        let gl = &layers[layer - 1][..p];
                        one.clear();
                        assign_orientations(gl, cw, ch, kp, cfg, &mut one, &mut sc);
                        o.extend(one.iter().map(|&k| (k, layer)));
                        (sc, one, o)
                    },
                )
                .map(|(_, _, o)| o)
                .collect();
            for (k, layer) in oriented.into_iter().flatten() {
                all_oriented.push((k, octv, layer));
            }
        } else {
            orient_octave_seq(
                raw_kps,
                layers,
                p,
                cw,
                ch,
                octv,
                cfg,
                orient_one,
                orient_scratch,
                all_oriented,
            );
        }
        if probe {
            t_ori += to.elapsed().as_secs_f64() * 1e3;
        }
        let (nw, nh) = (cw / 2, ch / 2);
        if nw == 0 || nh == 0 || octv + 1 >= n_oct {
            break;
        }
        downsample(&oct[n_res - 1][..p], cw, ch, g0, nw, nh, parallel);
        cw = nw;
        ch = nh;
    }

    // first_octave = -1 post-processing, then the reference's ordering.
    let scale = if doubled { 0.5f32 } else { 1.0f32 };
    scratch_kps.clear();
    scratch_kps.extend(all_oriented.iter().map(|(k, _, _)| {
        let packed = k.octave;
        SiftKeypoint {
            x: k.x * scale,
            y: k.y * scale,
            size: k.size * scale,
            angle: k.angle,
            response: k.response,
            octave: if doubled {
                (packed & !255) | ((packed - 1) & 255)
            } else {
                packed
            },
        }
    }));

    sorted_dedup_order_into(scratch_kps, order, dedup_out);
    retain_best_in_place(scratch_kps, dedup_out, rank, cfg.n_features);
    if let Some(cap) = max_out {
        cap_to_strongest_in_place(scratch_kps, dedup_out, order, rank, cap);
    }

    Ok((
        dedup_out.len(),
        StageTimings {
            probe,
            t_base,
            t_blur,
            t_det,
            t_ori,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn orient_octave_seq(
    raw_kps: &[RawKeypoint],
    layers: &[Vec<f32>],
    p: usize,
    cw: usize,
    ch: usize,
    octv: usize,
    cfg: &SiftConfig,
    orient_one: &mut Vec<OrientedKeypoint>,
    orient_scratch: &mut OrientScratch,
    all_oriented: &mut Vec<(OrientedKeypoint, usize, usize)>,
) {
    for kp in raw_kps.iter() {
        // `layer` is in `1..=n_res`: refinement rejects any other.
        let layer = kp.layer as usize;
        let gl = &layers[layer - 1][..p];
        orient_one.clear();
        assign_orientations(gl, cw, ch, kp, cfg, orient_one, orient_scratch);
        for &k in orient_one.iter() {
            all_oriented.push((k, octv, layer));
        }
    }
}

fn describe_selected_seq(ws: &mut SiftWorkspace, n: usize, out_desc: &mut [f32]) {
    let SiftWorkspace {
        pyr,
        oct_dims,
        all_oriented,
        dedup_out,
        desc_scratch,
        ..
    } = ws;
    for (out, &i) in out_desc[..n * DESCR_LEN]
        .chunks_mut(DESCR_LEN)
        .zip(dedup_out[..n].iter())
    {
        let (k, octv, layer) = all_oriented[i];
        let (gw, gh) = oct_dims[octv];
        let gl = &pyr[octv][layer - 1][..gw * gh];
        let (x, y, s, a) = descriptor_inputs(&k, octv as i32);
        compute_descriptor(gl, gw, gh, x, y, s, a, out, desc_scratch);
    }
}

fn describe_selected(
    ws: &mut SiftWorkspace,
    n: usize,
    out_desc: &mut [f32],
    timings: StageTimings,
    parallel: bool,
) {
    // ── Descriptors, for the survivors only ─────────────────────────────────
    //
    // The reference applies `retainBest` before `calcDescriptors`; describing
    // inside the octave loop meant computing every descriptor and discarding
    // the ones the budget cut. That is why the pyramid stays resident. Writing
    // straight into `order` also removes the permutation the old code needed.
    let tds = std::time::Instant::now();
    if parallel {
        let SiftWorkspace {
            pyr,
            oct_dims,
            all_oriented,
            dedup_out,
            ..
        } = ws;
        out_desc[..n * DESCR_LEN]
            .par_chunks_mut(DESCR_LEN)
            .zip(dedup_out[..n].par_iter())
            .with_min_len(MIN_TASK_DESCRIBE)
            // One scratch per worker, not per keypoint: a patch is a few thousand
            // floats and allocating it per descriptor would dominate.
            .for_each_init(DescriptorScratch::new, |sc, (out, &i)| {
                let (k, octv, layer) = all_oriented[i];
                let (gw, gh) = oct_dims[octv];
                let gl = &pyr[octv][layer - 1][..gw * gh];
                let (x, y, s, a) = descriptor_inputs(&k, octv as i32);
                // `fast` deliberately does NOT select a rotated-frame descriptor
                // here: that variant is measured slower on CPU despite sampling a
                // third as many points, so it exists only on the CUDA path. See
                // this module's docs.
                compute_descriptor(gl, gw, gh, x, y, s, a, out, sc);
            });
    } else {
        describe_selected_seq(ws, n, out_desc);
    }
    if timings.probe {
        let t_desc = tds.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "    stages: base={:.1} blur={:.1} detect={:.1} \
orient={:.1} desc={t_desc:.1} (ms)",
            timings.t_base, timings.t_blur, timings.t_det, timings.t_ori
        );
    }
}

/// The reference's final keypoint order: `removeDuplicatedSorted`, then
/// `retainBest`. Returns indices into the input order.
///
/// Shared with the CUDA pipeline: both backends must return the same rows in the
/// same order, and this ordering is subtle enough in two places (the comparator's
/// descending fields, the tie behaviour at the budget cut-off) that keeping two
/// copies in step was never going to hold.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn final_order(kps: &[SiftKeypoint], n_features: usize) -> Vec<usize> {
    let mut order = Vec::with_capacity(kps.len());
    let mut out = Vec::with_capacity(kps.len());
    let mut rank = Vec::with_capacity(kps.len());
    sorted_dedup_order_into(kps, &mut order, &mut out);
    retain_best_in_place(kps, &mut out, &mut rank, n_features);
    out
}

/// Order keypoints the way `KeyPointsFilter::removeDuplicatedSorted` does, and
/// drop the exact duplicates it drops.
///
/// Two reasons this is not optional. The CUDA detector appends through an atomic
/// counter, so without it the row order varies run to run even though the set
/// does not — surprising for anything that caches indices or diffs two runs.
/// And the reference genuinely removes duplicates: one extremum can be reached
/// from neighbouring start pixels and land on the same refined point.
///
/// The comparator is the reference's, including its descending fields: `size`,
/// `response` and `octave` sort the opposite way to `x`, `y` and `angle`.
fn sorted_dedup_order_into(kps: &[SiftKeypoint], order: &mut Vec<usize>, out: &mut Vec<usize>) {
    order.clear();
    out.clear();
    if kps.is_empty() {
        return;
    }
    order.extend(0..kps.len());
    // `.then(a.cmp(&b))` makes this a strict total order, so unstable sort
    // matches `sort_by` identically without allocating a merge buffer.
    order.sort_unstable_by(|&a, &b| {
        let (p, q) = (&kps[a], &kps[b]);
        p.x.total_cmp(&q.x)
            .then(p.y.total_cmp(&q.y))
            .then(q.size.total_cmp(&p.size))
            .then(p.angle.total_cmp(&q.angle))
            .then(q.response.total_cmp(&p.response))
            .then(q.octave.cmp(&p.octave))
            .then(a.cmp(&b))
    });

    // The reference's duplicate test is NOT the full record: it compares only
    // `pt.x`, `pt.y`, `size` and `angle`, so two keypoints that agree on those
    // but differ in `response` or `octave` are still duplicates to it. Deriving
    // this from `PartialEq` on the whole struct would keep such a pair.
    let same = |a: &SiftKeypoint, b: &SiftKeypoint| {
        a.x == b.x && a.y == b.y && a.size == b.size && a.angle == b.angle
    };
    for &i in order.iter() {
        // Adjacent-equal only: the sort has already grouped duplicates.
        if out.last().is_some_and(|&p| same(&kps[p], &kps[i])) {
            continue;
        }
        out.push(i);
    }
}

/// Keep the `n` highest-response keypoints, matching `KeyPointsFilter::retainBest`.
///
/// `n == 0` means unlimited, as it does in `cv::SIFT::create`.
///
/// The subtlety worth preserving is the boundary: the reference partitions on
/// `response >= keypoints[n-1].response` **after** selecting, so every keypoint
/// tied with the cut-off survives and the result can be longer than `n`.
/// Truncating at exactly `n` would drop an arbitrary member of a tie group,
/// which is precisely the case the reference goes out of its way to avoid.
///
/// This is the faithful response-rank cut. It clusters keypoints on
/// high-contrast texture and thins the periphery — for pose estimation a
/// spatially-binned variant (as `orb::ExtractorNode::divide` does here) spreads
/// correspondences better, but it would not be what `cv2` returns.
fn retain_best_in_place(
    kps: &[SiftKeypoint],
    order: &mut Vec<usize>,
    rank: &mut Vec<usize>,
    n: usize,
) {
    if n == 0 || order.len() <= n {
        return;
    }
    rank.clear();
    rank.extend_from_slice(order);
    // Descending response, index breaking ties so the choice is reproducible.
    // Strict total order, so unstable sort allocates nothing.
    rank.sort_unstable_by(|&a, &b| kps[b].response.total_cmp(&kps[a].response).then(a.cmp(&b)));
    let cutoff = kps[rank[n - 1]].response;
    order.retain(|&i| kps[i].response >= cutoff);
}

/// Stable O(N) grouping of `raw_kps` by `layer` (`1..=n_res`) using preallocated
/// workspace buffers so steady-state calls never allocate.
fn group_raw_kps_by_layer(
    raw_kps: &mut Vec<RawKeypoint>,
    scratch: &mut Vec<RawKeypoint>,
    offsets: &mut Vec<usize>,
    n_res: usize,
) {
    if n_res <= 1 || raw_kps.len() <= 1 {
        return;
    }
    offsets.clear();
    offsets.resize(n_res + 1, 0);
    for kp in raw_kps.iter() {
        let l = (kp.layer as usize).clamp(1, n_res);
        offsets[l] += 1;
    }
    let mut sum = 0usize;
    for slot in offsets.iter_mut().skip(1) {
        let c = *slot;
        *slot = sum;
        sum += c;
    }
    scratch.resize(raw_kps.len(), raw_kps[0]);
    for &kp in raw_kps.iter() {
        let l = (kp.layer as usize).clamp(1, n_res);
        scratch[offsets[l]] = kp;
        offsets[l] += 1;
    }
    std::mem::swap(raw_kps, scratch);
}

/// Cap `dedup_out` to at most `cap` strongest keypoints without allocating,
/// preserving their existing relative order.
fn cap_to_strongest_in_place(
    kps: &[SiftKeypoint],
    dedup_out: &mut Vec<usize>,
    scratch: &mut Vec<usize>,
    rank: &mut Vec<usize>,
    cap: usize,
) {
    if dedup_out.len() <= cap {
        return;
    }
    if cap == 0 {
        dedup_out.clear();
        return;
    }
    rank.clear();
    rank.extend(0..dedup_out.len());
    rank.select_nth_unstable_by(cap - 1, |&a, &b| {
        kps[dedup_out[b]]
            .response
            .total_cmp(&kps[dedup_out[a]].response)
            .then(a.cmp(&b))
    });
    rank[..cap].sort_unstable();
    scratch.clear();
    for &pos in &rank[..cap] {
        scratch.push(dedup_out[pos]);
    }
    std::mem::swap(dedup_out, scratch);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every octave past the first runs on a plane smaller than the workspace
    /// buffers, so the scale-space calls must slice down to it. Passing a whole
    /// workspace buffer tripped `blur_h_f32_mode`'s length assert on octave 1,
    /// and nothing covered it: the only other test here is opt-in via env vars.
    #[test]
    fn runs_every_octave_on_reused_workspace() {
        let (w, h) = (128usize, 128usize);
        let img: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 251) as f32).collect();
        let cfg = SiftConfig::default();
        let mut ws = SiftWorkspace::default();
        for fo in [FirstOctave::Native, FirstOctave::Double] {
            // Two passes: the second reuses scratch sized by the first.
            for _ in 0..2 {
                let f = detect_and_compute(&mut ws, &img, w, h, &cfg, fo, usize::MAX, false)
                    .expect("valid configuration");
                assert_eq!(f.descriptors.len(), f.keypoints.len() * DESCR_LEN);
            }
        }
    }

    /// A workspace sized by one frame must serve a later frame with fewer
    /// pixels but more octaves. Sizing on the plane alone reused a pyramid one
    /// octave short and panicked indexing past it on the second frame here.
    /// Each result must also equal a fresh workspace's: reuse affects
    /// allocation, never the output.
    #[test]
    fn reused_workspace_regrows_for_more_octaves() {
        let cfg = SiftConfig::default();
        // One workspace per first octave: a `Double` call between two shapes
        // would already have grown it past what the next `Native` frame
        // needs, and the test would not reach the case that panicked.
        for fo in [FirstOctave::Native, FirstOctave::Double] {
            let mut ws = SiftWorkspace::default();
            for (w, h) in [(1000usize, 100usize), (300, 300), (1000, 100), (64, 640)] {
                let img: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 251) as f32).collect();
                let reused = detect_and_compute(&mut ws, &img, w, h, &cfg, fo, usize::MAX, false)
                    .expect("valid configuration");
                let fresh = detect_and_compute(
                    &mut SiftWorkspace::default(),
                    &img,
                    w,
                    h,
                    &cfg,
                    fo,
                    usize::MAX,
                    false,
                )
                .expect("valid configuration");
                assert_eq!(reused.keypoints, fresh.keypoints, "{w}x{h} {fo:?}");
                assert_eq!(reused.descriptors, fresh.descriptors, "{w}x{h} {fo:?}");
            }
        }
    }

    impl SiftWorkspace {
        /// Floats held by the frame-sized buffers.
        fn capacity(&self) -> usize {
            let pyr: usize = self.pyr.iter().flatten().map(Vec::capacity).sum();
            self.g0.capacity() + self.g_top.capacity() + self.dog.capacity() + pyr
        }
    }

    /// Reuse must cost at most what the frames cost apart. Growing every
    /// buffer to the largest plane and the largest layer count seen sized the
    /// small frame's 32 layers at the large frame's plane, ~7x the two frames'
    /// combined need. Alternating between the two must then settle.
    #[test]
    fn reused_workspace_does_not_multiply_peaks() {
        let wide = SiftConfig::default();
        let deep = SiftConfig {
            n_octave_layers: 32,
            ..SiftConfig::default()
        };
        let frames = [(512usize, 512usize, &wide), (32, 32, &deep)];
        let run = |ws: &mut SiftWorkspace, (w, h, cfg): (usize, usize, &SiftConfig)| {
            let img = vec![0.0f32; w * h];
            detect_and_compute(ws, &img, w, h, cfg, FirstOctave::Native, usize::MAX, false)
                .expect("valid configuration");
        };
        let apart: usize = frames
            .iter()
            .map(|&f| {
                let mut ws = SiftWorkspace::default();
                run(&mut ws, f);
                ws.capacity()
            })
            .sum();
        let mut ws = SiftWorkspace::default();
        for &f in &frames {
            run(&mut ws, f);
        }
        let settled = ws.capacity();
        assert!(settled <= apart, "reused {settled} floats > {apart} apart");
        for &f in &frames {
            run(&mut ws, f);
        }
        assert_eq!(ws.capacity(), settled, "alternating frames regrew");
    }

    /// A textured frame with enough structure for a few hundred keypoints at
    /// the default contrast threshold.
    fn textured(w: usize, h: usize) -> Vec<f32> {
        let mut seed = 0x2545F491u32;
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = ((seed >> 16) & 31) as f32 - 16.0;
                128.0
                    + 60.0 * (x * 0.21).sin() * (y * 0.17).cos()
                    + 40.0 * ((x + y) * 0.05).sin()
                    + n
            })
            .collect()
    }

    /// `textured` with a 3x3 NaN block and a 3x3 +inf block, as a camera
    /// pipeline's invalid-pixel markers would put there.
    fn with_non_finite(mut img: Vec<f32>, w: usize, h: usize) -> Vec<f32> {
        for (cx, cy, v) in [(w / 2, h / 2, f32::NAN), (w / 3, 2 * h / 3, f32::INFINITY)] {
            for dy in 0..3 {
                for dx in 0..3 {
                    img[(cy + dy) * w + cx + dx] = v;
                }
            }
        }
        img
    }

    /// Bit for bit, except that two NaNs agree whatever their payload.
    #[cfg(target_arch = "x86_64")]
    fn same_features(p: &SiftFeatures, q: &SiftFeatures) -> Result<(), String> {
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        if p.keypoints.len() != q.keypoints.len() || p.descriptors.len() != q.descriptors.len() {
            return Err(format!(
                "{} vs {} keypoints",
                p.keypoints.len(),
                q.keypoints.len()
            ));
        }
        for (i, (a, b)) in p.keypoints.iter().zip(&q.keypoints).enumerate() {
            let fields = [
                (a.x, b.x),
                (a.y, b.y),
                (a.size, b.size),
                (a.angle, b.angle),
                (a.response, b.response),
            ];
            if !fields.iter().all(|&(u, v)| same(u, v)) || a.octave != b.octave {
                return Err(format!("keypoint {i}: {a:?} vs {b:?}"));
            }
        }
        match p
            .descriptors
            .iter()
            .zip(&q.descriptors)
            .position(|(&a, &b)| !same(a, b))
        {
            Some(i) => Err(format!("descriptor value {i}")),
            None => Ok(()),
        }
    }

    /// A non-finite pixel must not take the pipeline out of bounds. It did:
    /// the AVX2 descriptor scatter turned a NaN orientation bin into
    /// `i32::MIN` and wrote through it, and the public entry accepts any
    /// `f32`. Runs on every architecture through the default dispatch.
    #[test]
    fn non_finite_pixels_stay_in_bounds() {
        let (w, h) = (320usize, 240usize);
        let img = with_non_finite(textured(w, h), w, h);
        let cfg = SiftConfig::default();
        for fo in [FirstOctave::Native, FirstOctave::Double] {
            for fast in [false, true] {
                let f = detect_and_compute(
                    &mut SiftWorkspace::default(),
                    &img,
                    w,
                    h,
                    &cfg,
                    fo,
                    usize::MAX,
                    fast,
                )
                .expect("valid configuration");
                assert_eq!(f.descriptors.len(), f.keypoints.len() * DESCR_LEN);
            }
        }
    }

    /// Every x86 vector path — blur, prefilter, HAL batches, descriptor
    /// collect and scatter, and the `avx2,fma` builds of the orientation and
    /// descriptor bodies — against the scalar fallback the same build runs on
    /// a CPU without AVX2, end to end. Includes non-finite pixels, where the
    /// vector and scalar forms first disagreed.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_end_to_end() {
        use super::super::hal::{avx2_fma, FORCE_SCALAR};
        if !avx2_fma() {
            eprintln!("no AVX2+FMA; skipping");
            return;
        }
        // One worker, and the switch set on it: every nested parallel loop
        // then runs on the thread that sees the switch.
        let pool = crate::parallel::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("thread pool");
        let cfg = SiftConfig::default();
        // The blur spreads a non-finite pixel over tens of pixels per layer, so
        // that case needs a frame big enough to keep keypoints clear of it —
        // and close enough for some descriptor patch to reach it.
        let clean = (160usize, 120usize, textured(160, 120));
        let dirty = (
            320usize,
            240usize,
            with_non_finite(textured(320, 240), 320, 240),
        );
        for (name, (w, h, img)) in [("clean", &clean), ("non-finite", &dirty)] {
            let (w, h) = (*w, *h);
            for fo in [FirstOctave::Native, FirstOctave::Double] {
                for fast in [false, true] {
                    let run = |scalar: bool| {
                        pool.install(|| {
                            FORCE_SCALAR.with(|f| f.set(scalar));
                            let r = detect_and_compute(
                                &mut SiftWorkspace::default(),
                                img,
                                w,
                                h,
                                &cfg,
                                fo,
                                usize::MAX,
                                fast,
                            );
                            FORCE_SCALAR.with(|f| f.set(false));
                            r.expect("valid configuration")
                        })
                    };
                    let (simd, scalar) = (run(false), run(true));
                    let ctx = format!("{name} {fo:?} fast={fast}");
                    assert!(
                        simd.len() > 30,
                        "{ctx}: too few keypoints to compare ({})",
                        simd.len()
                    );
                    if name == "non-finite" {
                        // Otherwise the case never reached the scatter with a
                        // NaN angle, which is the path that went out of bounds.
                        assert!(
                            scalar.descriptors.iter().any(|v| v.is_nan()),
                            "{ctx}: no descriptor saw the non-finite pixels"
                        );
                    }
                    if let Err(e) = same_features(&simd, &scalar) {
                        panic!("{ctx}: AVX2 and scalar differ at {e}");
                    }
                }
            }
        }
    }

    /// The rejections are residency-independent: both backends route through
    /// `SiftConfig::validate` and `validate_source`, so this pins what the CPU
    /// side refuses. The CUDA side asserts the same set against the same
    /// selector in `cuda::sift::tests`.
    #[test]
    fn rejects_the_same_configurations_as_cuda() {
        let img = vec![0.0f32; 64 * 64];
        let cfg = SiftConfig::default();
        let ok = |c: &SiftConfig, m: usize, len: usize, w: usize, h: usize| {
            detect_and_compute(
                &mut SiftWorkspace::default(),
                &img[..len],
                w,
                h,
                c,
                FirstOctave::Native,
                m,
                false,
            )
            .is_ok()
        };
        assert!(ok(&cfg, usize::MAX, 64 * 64, 64, 64));
        // max_octaves = 0 used to clamp silently here and error on the GPU.
        assert!(!ok(&cfg, 0, 64 * 64, 64, 64));
        // A short source used to panic here and error on the GPU.
        assert!(!ok(&cfg, usize::MAX, 64 * 63, 64, 64));
        assert!(!ok(&cfg, usize::MAX, 64 * 64, 0, 64));
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let c = SiftConfig { sigma: bad, ..cfg };
            assert!(!ok(&c, usize::MAX, 64 * 64, 64, 64), "sigma {bad} accepted");
        }
        let c = SiftConfig {
            n_octave_layers: 0,
            ..cfg
        };
        assert!(!ok(&c, usize::MAX, 64 * 64, 64, 64));
    }

    /// A keypoint budget selects the highest-response keypoints, and a survivor
    /// keeps the descriptor row it would have had unbudgeted.
    ///
    /// `n_features > 0` had no test on either backend when `retainBest` was
    /// moved ahead of the descriptor stage, which is what this covers.
    ///
    /// **Scope, established by injecting faults rather than assumed.** The
    /// descriptor comparison is against this same pipeline with no budget, so it
    /// cannot catch anything that corrupts both runs identically — a wrong
    /// Gaussian layer and a uniform index shift were both injected and both went
    /// undetected, because the unbudgeted run computes them equally wrongly.
    /// What it does catch is budget-*specific* breakage: a survivor paired with
    /// another's row, a permutation that only misbehaves on a sparse set, or a
    /// grouping that depends on which keypoints survive — the code paths the
    /// reorder actually added. Descriptor *values* are checked against OpenCV by
    /// `matches_opencv_within_tolerance`, which runs at `n_features = 0`.
    #[test]
    fn budget_keeps_the_best_and_their_own_descriptors() {
        let (w, h) = (192usize, 144usize);
        let mut seed = 0x9E3779B9u32;
        let img: Vec<f32> = (0..w * h)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) & 255) as f32
            })
            .collect();
        let cfg = SiftConfig::default();
        let all = detect_and_compute(
            &mut SiftWorkspace::default(),
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            3,
            false,
        )
        .unwrap();
        assert!(all.keypoints.len() > 8, "need enough keypoints to budget");

        let n = all.keypoints.len() / 2;
        let budget = SiftConfig {
            n_features: n,
            ..cfg
        };
        let cut = detect_and_compute(
            &mut SiftWorkspace::default(),
            &img,
            w,
            h,
            &budget,
            FirstOctave::Native,
            3,
            false,
        )
        .unwrap();

        assert_eq!(cut.keypoints.len(), n, "budget must cap the count");
        assert_eq!(cut.descriptors.len(), n * DESCR_LEN, "one row per keypoint");

        // Every survivor must be at least as strong as every keypoint dropped,
        // which is what `retainBest` guarantees.
        let kept: Vec<f32> = cut.keypoints.iter().map(|k| k.response).collect();
        let worst_kept = kept.iter().cloned().fold(f32::INFINITY, f32::min);
        let dropped = all
            .keypoints
            .iter()
            .filter(|a| !cut.keypoints.iter().any(|b| b.x == a.x && b.y == a.y))
            .count();
        assert_eq!(dropped, all.keypoints.len() - n);
        for a in &all.keypoints {
            if !cut.keypoints.iter().any(|b| b.x == a.x && b.y == a.y) {
                assert!(
                    a.response <= worst_kept,
                    "dropped a keypoint stronger than one kept"
                );
            }
        }

        // ...and each survivor carries its own descriptor, bit for bit.
        for (i, k) in cut.keypoints.iter().enumerate() {
            let j = all
                .keypoints
                .iter()
                .position(|a| a.x == k.x && a.y == k.y && a.angle == k.angle)
                .expect("survivor missing from the unbudgeted run");
            let got = &cut.descriptors[i * DESCR_LEN..(i + 1) * DESCR_LEN];
            let want = &all.descriptors[j * DESCR_LEN..(j + 1) * DESCR_LEN];
            assert!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "keypoint {i} got a different descriptor under the budget"
            );
        }
    }

    /// Quality gate against OpenCV: both blur modes reproduce `cv2.SIFT`'s
    /// keypoints and descriptors on `tests/data/sift_opencv.bin` within the
    /// tolerances of [`super::super::opencv_fixture`].
    #[test]
    fn matches_opencv_within_tolerance() {
        let want = super::super::opencv_fixture::load();
        let cfg = SiftConfig::default();
        for fast in [false, true] {
            let got = detect_and_compute(
                &mut SiftWorkspace::default(),
                &want.image,
                want.w,
                want.h,
                &cfg,
                FirstOctave::Double,
                usize::MAX,
                fast,
            )
            .unwrap();
            let label = format!("cpu sift, fast={fast}");
            super::super::opencv_fixture::assert_close(
                &got.keypoints,
                &got.descriptors,
                &want,
                &label,
            );
        }
    }

    fn zero_keypoint() -> SiftKeypoint {
        SiftKeypoint {
            x: 0.0,
            y: 0.0,
            size: 0.0,
            angle: 0.0,
            response: 0.0,
            octave: 0,
        }
    }

    #[test]
    fn detect_and_compute_into_matches_vec_and_handles_overflow() {
        let (w, h) = (192usize, 144usize);
        let img = textured(w, h);
        let cfg = SiftConfig::default();
        let sentinel_kp = SiftKeypoint {
            x: -1.0,
            y: -2.0,
            size: 3.0,
            angle: 4.0,
            response: 5.0,
            octave: -9,
        };
        let sentinel_desc = -7.5f32;

        for fo in [FirstOctave::Native, FirstOctave::Double] {
            for fast in [false, true] {
                let expected = detect_and_compute(
                    &mut SiftWorkspace::default(),
                    &img,
                    w,
                    h,
                    &cfg,
                    fo,
                    3,
                    fast,
                )
                .unwrap();
                assert!(
                    expected.len() > 20,
                    "need enough keypoints to test overflow ({fo:?}, fast={fast})"
                );

                // Exact / larger capacity matches `detect_and_compute` bit for bit
                // and leaves the tail past `n` untouched.
                let max_kp = expected.len() + 32;
                let mut ws = SiftWorkspace::new(w, h, max_kp);
                let mut kps = vec![sentinel_kp; max_kp];
                let mut desc = vec![sentinel_desc; max_kp * DESCR_LEN];
                let mut out = SiftOutput {
                    keypoints: &mut kps,
                    descriptors: &mut desc,
                };
                let n = detect_and_compute_into(&mut ws, &img, w, h, &cfg, fo, 3, fast, &mut out)
                    .unwrap();
                assert_eq!(n, expected.len());
                assert_eq!(&out.keypoints[..n], &expected.keypoints[..]);
                assert_eq!(&out.descriptors[..n * DESCR_LEN], &expected.descriptors[..]);
                assert!(out.keypoints[n..].iter().all(|k| *k == sentinel_kp));
                assert!(out.descriptors[n * DESCR_LEN..]
                    .iter()
                    .all(|&v| v.to_bits() == sentinel_desc.to_bits()));

                // Overflow keeps the `cap` strongest responses and preserves their descriptors.
                let cap = expected.len() / 3;
                let mut out_kps = vec![zero_keypoint(); cap];
                let mut out_desc = vec![0.0f32; cap * DESCR_LEN];
                let mut overflow_out = SiftOutput {
                    keypoints: &mut out_kps,
                    descriptors: &mut out_desc,
                };
                let n_cap = detect_and_compute_into(
                    &mut ws,
                    &img,
                    w,
                    h,
                    &cfg,
                    fo,
                    3,
                    fast,
                    &mut overflow_out,
                )
                .unwrap();
                assert_eq!(n_cap, cap);
                let min_kept = overflow_out.keypoints[..n_cap]
                    .iter()
                    .map(|k| k.response)
                    .fold(f32::INFINITY, f32::min);
                let mut kept_count = 0usize;
                for (i, k) in overflow_out.keypoints[..n_cap].iter().enumerate() {
                    let j = expected
                        .keypoints
                        .iter()
                        .position(|a| a == k)
                        .expect("capped keypoint missing from unbudgeted run");
                    assert_eq!(
                        &overflow_out.descriptors[i * DESCR_LEN..(i + 1) * DESCR_LEN],
                        &expected.descriptors[j * DESCR_LEN..(j + 1) * DESCR_LEN]
                    );
                }
                for k in &expected.keypoints {
                    if !overflow_out.keypoints[..n_cap].contains(k) {
                        assert!(
                            k.response <= min_kept,
                            "dropped stronger keypoint ({}) than kept ({})",
                            k.response,
                            min_kept
                        );
                    } else {
                        kept_count += 1;
                    }
                }
                assert_eq!(kept_count, cap);

                // Zero-capacity output returns 0 without error.
                let mut empty_out = SiftOutput {
                    keypoints: &mut [],
                    descriptors: &mut [],
                };
                let n_zero =
                    detect_and_compute_into(&mut ws, &img, w, h, &cfg, fo, 3, fast, &mut empty_out)
                        .unwrap();
                assert_eq!(n_zero, 0);
            }
        }
    }

    #[test]
    fn detect_and_compute_into_combines_n_features_and_slice_cap() {
        let (w, h) = (192usize, 144usize);
        let img = textured(w, h);
        let all = detect_and_compute(
            &mut SiftWorkspace::default(),
            &img,
            w,
            h,
            &SiftConfig::default(),
            FirstOctave::Native,
            3,
            false,
        )
        .unwrap();
        assert!(all.len() > 24, "need enough keypoints to test double cap");

        let n_features = all.len() / 2;
        let cfg = SiftConfig {
            n_features,
            ..SiftConfig::default()
        };
        let budgeted = detect_and_compute(
            &mut SiftWorkspace::default(),
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            3,
            false,
        )
        .unwrap();
        assert!(budgeted.len() >= n_features);

        let mut ws = SiftWorkspace::new(w, h, all.len());
        let big_cap = budgeted.len() + 8;
        let mut big_kps = vec![zero_keypoint(); big_cap];
        let mut big_desc = vec![0.0f32; big_cap * DESCR_LEN];
        let mut big_out = SiftOutput {
            keypoints: &mut big_kps,
            descriptors: &mut big_desc,
        };
        let n_big = detect_and_compute_into(
            &mut ws,
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            3,
            false,
            &mut big_out,
        )
        .unwrap();
        assert_eq!(n_big, budgeted.len());
        assert_eq!(&big_out.keypoints[..n_big], &budgeted.keypoints[..]);
        assert_eq!(
            &big_out.descriptors[..n_big * DESCR_LEN],
            &budgeted.descriptors[..]
        );

        let cap = budgeted.len() / 2;
        let mut cap_kps = vec![zero_keypoint(); cap];
        let mut cap_desc = vec![0.0f32; cap * DESCR_LEN];
        let mut cap_out = SiftOutput {
            keypoints: &mut cap_kps,
            descriptors: &mut cap_desc,
        };
        let n_cap = detect_and_compute_into(
            &mut ws,
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            3,
            false,
            &mut cap_out,
        )
        .unwrap();
        assert_eq!(n_cap, cap);
        let min_kept = cap_out.keypoints[..n_cap]
            .iter()
            .map(|k| k.response)
            .fold(f32::INFINITY, f32::min);
        for (i, k) in cap_out.keypoints[..n_cap].iter().enumerate() {
            let j = budgeted
                .keypoints
                .iter()
                .position(|a| a == k)
                .expect("capped keypoint missing from n_features run");
            assert_eq!(
                &cap_out.descriptors[i * DESCR_LEN..(i + 1) * DESCR_LEN],
                &budgeted.descriptors[j * DESCR_LEN..(j + 1) * DESCR_LEN]
            );
        }
        for k in &budgeted.keypoints {
            if !cap_out.keypoints[..n_cap].contains(k) {
                assert!(k.response <= min_kept);
            }
        }
    }

    #[test]
    fn detect_and_compute_into_validates_and_handles_zero_sized_workspace() {
        let (w, h) = (64usize, 64usize);
        let img = textured(w, h);
        let cfg = SiftConfig::default();

        // Zero-sized workspace can be constructed and used both for empty output
        // (without touching pyramid buffers) and for real frames (growing on demand).
        let mut zero_ws = SiftWorkspace::new(0, 0, 0);
        assert_eq!(zero_ws.capacity(), 0);
        let mut empty_out = SiftOutput {
            keypoints: &mut [],
            descriptors: &mut [],
        };
        assert_eq!(
            detect_and_compute_into(
                &mut zero_ws,
                &img,
                w,
                h,
                &cfg,
                FirstOctave::Native,
                usize::MAX,
                false,
                &mut empty_out,
            )
            .unwrap(),
            0
        );
        assert_eq!(zero_ws.capacity(), 0);
        assert_eq!(zero_ws.raw_kps.capacity(), 0);

        // `SiftWorkspace::new(w, h, 0)` with empty output early-returns before
        // running the pyramid or touching keypoint scratch buffers.
        let mut frame_zero_kp_ws = SiftWorkspace::new(w, h, 0);
        assert_eq!(frame_zero_kp_ws.raw_kps.capacity(), 0);
        assert_eq!(frame_zero_kp_ws.all_oriented.capacity(), 0);
        assert_eq!(
            detect_and_compute_into(
                &mut frame_zero_kp_ws,
                &img,
                w,
                h,
                &cfg,
                FirstOctave::Double,
                usize::MAX,
                false,
                &mut empty_out,
            )
            .unwrap(),
            0
        );
        assert_eq!(frame_zero_kp_ws.raw_kps.capacity(), 0);
        assert_eq!(frame_zero_kp_ws.all_oriented.capacity(), 0);

        // Zero-sized workspace still works if given non-empty output buffers.
        let expected = detect_and_compute(
            &mut SiftWorkspace::default(),
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            usize::MAX,
            false,
        )
        .unwrap();
        let cap = expected.len().max(1);
        let mut kps = vec![zero_keypoint(); cap];
        let mut desc = vec![0.0f32; cap * DESCR_LEN];
        let mut out = SiftOutput {
            keypoints: &mut kps,
            descriptors: &mut desc,
        };
        let n = detect_and_compute_into(
            &mut zero_ws,
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            usize::MAX,
            false,
            &mut out,
        )
        .unwrap();
        assert_eq!(n, expected.len());
        assert_eq!(&out.keypoints[..n], &expected.keypoints[..]);

        // Invalid dimensions / source / config are rejected even when `out.keypoints` is empty.
        for (bw, bh) in [(0usize, 64usize), (64usize, 0usize)] {
            let err = detect_and_compute_into(
                &mut zero_ws,
                &img,
                bw,
                bh,
                &cfg,
                FirstOctave::Native,
                usize::MAX,
                false,
                &mut empty_out,
            )
            .unwrap_err();
            assert!(matches!(err, SiftConfigError::Invalid(_)));

            let mut kps1 = vec![zero_keypoint(); 1];
            let mut desc1 = vec![0.0f32; DESCR_LEN];
            let mut out1 = SiftOutput {
                keypoints: &mut kps1,
                descriptors: &mut desc1,
            };
            let err = detect_and_compute_into(
                &mut zero_ws,
                &img,
                bw,
                bh,
                &cfg,
                FirstOctave::Native,
                usize::MAX,
                false,
                &mut out1,
            )
            .unwrap_err();
            assert!(matches!(err, SiftConfigError::Invalid(_)));
        }

        let err = detect_and_compute_into(
            &mut zero_ws,
            &img[..w * h - 1],
            w,
            h,
            &cfg,
            FirstOctave::Native,
            usize::MAX,
            false,
            &mut empty_out,
        )
        .unwrap_err();
        assert!(matches!(err, SiftConfigError::SourceLen { .. }));

        let err = detect_and_compute_into(
            &mut zero_ws,
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            0,
            false,
            &mut empty_out,
        )
        .unwrap_err();
        assert!(matches!(err, SiftConfigError::Invalid(_)));
    }

    #[test]
    fn detect_and_compute_into_rejects_short_descriptor_buffer() {
        let (w, h) = (64usize, 64usize);
        let img = vec![0.0f32; w * h];
        let cfg = SiftConfig::default();
        let mut ws = SiftWorkspace::new(w, h, 4);
        let mut kps = vec![zero_keypoint(); 4];
        let mut desc = vec![0.0f32; 4 * DESCR_LEN - 1];
        let mut out = SiftOutput {
            keypoints: &mut kps,
            descriptors: &mut desc,
        };
        let err = detect_and_compute_into(
            &mut ws,
            &img,
            w,
            h,
            &cfg,
            FirstOctave::Native,
            usize::MAX,
            false,
            &mut out,
        )
        .unwrap_err();
        assert!(matches!(err, SiftConfigError::Invalid(_)));
    }
}
