//! Pinhole reprojection scoring for PnP RANSAC over structure-of-arrays points.
//!
//! [`score_pinhole`] counts the correspondences whose squared reprojection
//! error is at most a threshold, writing the inlier mask. On aarch64 it scores
//! four points per NEON instruction, on x86_64 with AVX2 and FMA eight points
//! per AVX instruction; elsewhere it calls [`project_sq_error`] per point.
//! Every path performs the same `f32` operations in the same order as
//! [`project_sq_error`] (the `glam` `Mat3A × Vec3A` products added column by
//! column, one division by the depth and a fused multiply-add for the squared
//! error), so the masks are bit-identical. [`count_pinhole`] counts the
//! inliers of a range of the correspondences without a mask, through the
//! same lane cores, as the chunked SPRT walk does.

// On targets without a SIMD kernel the PnP scorer never builds
// `PinholePoints`; the module still compiles there for its tests.
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64")),
    allow(dead_code)
)]

use super::ops::project_sq_error;
use crate::ransac::residuals::WalkIsa;
#[cfg(target_arch = "x86_64")]
use crate::ransac::residuals::MASK_POPCOUNT;
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};

/// World and image coordinates of the correspondences, one array per
/// coordinate, built once per RANSAC run.
pub(crate) struct PinholePoints {
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    u: Vec<f32>,
    v: Vec<f32>,
}

impl PinholePoints {
    /// Split the correspondences `world[i] ↔ image[i]`, up to the shorter of
    /// the two slices, so the five arrays always have the same length.
    pub(crate) fn new(world: &[Vec3AF32], image: &[Vec2F32]) -> Self {
        let n = world.len().min(image.len());
        let mut points = Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
            u: Vec::with_capacity(n),
            v: Vec::with_capacity(n),
        };
        for (w, uv) in world.iter().zip(image) {
            points.x.push(w.x);
            points.y.push(w.y);
            points.z.push(w.z);
            points.u.push(uv.x);
            points.v.push(uv.y);
        }
        points
    }

    /// The correspondences in the order `perm`, a permutation of
    /// `0..self.len()`: entry `p` holds correspondence `perm[p]`.
    pub(crate) fn permuted(&self, perm: &[usize]) -> Self {
        debug_assert_eq!(perm.len(), self.len(), "not a permutation of the points");
        let gather = |coord: &[f32]| perm.iter().map(|&i| coord[i]).collect::<Vec<f32>>();
        Self {
            x: gather(&self.x),
            y: gather(&self.y),
            z: gather(&self.z),
            u: gather(&self.u),
            v: gather(&self.v),
        }
    }

    /// Number of correspondences.
    pub(crate) fn len(&self) -> usize {
        self.x.len()
    }

    /// All correspondences.
    #[inline]
    fn view(&self) -> PinholeView<'_> {
        self.range(0, self.len())
    }

    /// The correspondences `start..end`.
    #[inline]
    pub(crate) fn range(&self, start: usize, end: usize) -> PinholeView<'_> {
        PinholeView {
            x: &self.x[start..end],
            y: &self.y[start..end],
            z: &self.z[start..end],
            u: &self.u[start..end],
            v: &self.v[start..end],
        }
    }
}

/// Consecutive correspondences of a [`PinholePoints`]: five coordinate slices
/// of one length.
#[derive(Clone, Copy)]
pub(crate) struct PinholeView<'a> {
    x: &'a [f32],
    y: &'a [f32],
    z: &'a [f32],
    u: &'a [f32],
    v: &'a [f32],
}

impl PinholeView<'_> {
    /// Number of correspondences.
    #[inline]
    fn len(&self) -> usize {
        self.x.len()
    }
}

/// The largest `f32` whose widening to `f64` is at most `threshold_sq`, so that
/// `sq <= bound` in `f32` decides exactly as `f64::from(sq) <= threshold_sq`.
/// `threshold_sq` must not be NaN.
pub(crate) fn f32_bound_at_most(threshold_sq: f64) -> f32 {
    let bound = threshold_sq as f32;
    if f64::from(bound) > threshold_sq {
        bound.next_down()
    } else {
        bound
    }
}

/// Whether [`score_pinhole`] runs a SIMD kernel on this CPU: always on
/// aarch64 (NEON), on x86_64 when the CPU has AVX2 and FMA. Without one,
/// callers should not build [`PinholePoints`]: gathering the points back from
/// the arrays was slower than scoring them where they are (AP3P RANSAC on
/// x86_64 with the kernel forced off, kornia-rs#1611).
pub(crate) fn has_simd_kernel() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(target_arch = "x86_64")]
    {
        crate::ransac::residuals::x86_simd()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

/// Whether correspondence `w ↔ uv` is a finite, in-front inlier of pose
/// `(r, t)`: depth `> 0` and [`project_sq_error`] `<= bound`. The one scalar
/// inlier decision, shared by [`score_pinhole_scalar`] and the PnP scorer's
/// per-point route; the SIMD kernels replay it lane by lane.
#[inline(always)]
pub(crate) fn is_pinhole_inlier(
    w: &Vec3AF32,
    uv: &Vec2F32,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
) -> bool {
    project_sq_error(w, uv, r, t, intr_x, intr_y, true)
        .is_some_and(|sq| sq.is_finite() && sq <= bound)
}

/// Write into `mask` whether each correspondence is a finite, in-front inlier
/// of pose `(r, t)`: depth `> 0` and squared reprojection error `<= bound`,
/// with the pinhole intrinsics rows `intr_x = (fx, 0, cx)` and
/// `intr_y = (0, fy, cy)`. Returns the inlier count. `mask` must have one
/// entry per correspondence.
pub(crate) fn score_pinhole(
    points: &PinholePoints,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
) -> usize {
    score_pinhole_impl::<false>(&points.view(), r, t, intr_x, intr_y, bound, mask, 0)
}

/// [`score_pinhole`]'s inlier count of `points`, a range of a
/// [`PinholePoints`], counted by the `isa`
/// kernels without branches or a mask: complete lane groups through the
/// scorer's lane core, the rest through [`is_pinhole_inlier`], which decides
/// alike. Inlined, so a walk compiled with the `isa` features runs the
/// kernels without a call or a CPU check per range.
#[inline(always)]
pub(crate) fn count_pinhole(
    isa: WalkIsa,
    points: PinholeView<'_>,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
) -> usize {
    let (mut count, tail) = match isa {
        #[cfg(target_arch = "x86_64")]
        WalkIsa::Avx2Fma(token) => {
            // SAFETY: the token proves AVX2 and FMA.
            let projection = unsafe { Avx2Projection::new(r, t, intr_x, intr_y, bound) };
            count_pinhole_avx2(token, &points, &projection)
        }
        #[cfg(target_arch = "aarch64")]
        WalkIsa::Neon => {
            count_pinhole_neon(&points, &NeonProjection::new(r, t, intr_x, intr_y, bound))
        }
        WalkIsa::Scalar => (0, 0),
    };
    for i in tail..points.len() {
        let w = Vec3AF32::new(points.x[i], points.y[i], points.z[i]);
        let uv = Vec2F32::new(points.u[i], points.v[i]);
        count += is_pinhole_inlier(&w, &uv, r, t, intr_x, intr_y, bound) as usize;
    }
    count
}

/// Number of correspondences between possible pruning checks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const CHECK_CHUNK: usize = 64;

/// Where a SIMD pinhole kernel that has scored `i` of `n` correspondences,
/// `count` of them inliers, next reduces its lane counters. A bounded score
/// waits until `n - incumbent` outliers could have been seen, since the pose
/// cannot lose before that, and checks on [`CHECK_CHUNK`] boundaries; callers
/// of a bounded score guarantee `incumbent < n`. Every score flushes within
/// 2^31 correspondences, so neither the u32 lane counters nor their 32-bit
/// horizontal sum on AVX2 can wrap.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn next_checkpoint<const BOUNDED: bool>(
    i: usize,
    count: usize,
    n: usize,
    incumbent: usize,
) -> usize {
    const FLUSH: usize = 1 << 31;
    debug_assert!(!BOUNDED || incumbent < n);
    let flush = i + FLUSH;
    if BOUNDED {
        (n - incumbent + count)
            .next_multiple_of(CHECK_CHUNK)
            .min(flush)
    } else {
        flush
    }
}

/// Score a raw pinhole pose, stopping if it cannot strictly beat the incumbent.
/// A rejected pose may leave part of the mask unwritten.
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_pinhole_bounded(
    points: &PinholePoints,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
    incumbent: usize,
) -> Option<usize> {
    if points.len() <= incumbent {
        return None;
    }
    let count =
        score_pinhole_impl::<true>(&points.view(), r, t, intr_x, intr_y, bound, mask, incumbent);
    (count > incumbent).then_some(count)
}

#[allow(clippy::too_many_arguments)]
fn score_pinhole_impl<const BOUNDED: bool>(
    points: &PinholeView<'_>,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
    _incumbent: usize,
) -> usize {
    let mask = &mut mask[..points.len()];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    let count = unsafe {
        score_pinhole_neon::<BOUNDED>(points, r, t, intr_x, intr_y, bound, mask, _incumbent)
    };
    #[cfg(target_arch = "x86_64")]
    let count = if crate::ransac::residuals::x86_simd() {
        // SAFETY: `x86_simd` confirmed that this CPU has AVX2 and FMA.
        unsafe {
            score_pinhole_avx2::<BOUNDED>(points, r, t, intr_x, intr_y, bound, mask, _incumbent)
        }
    } else {
        score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, 0)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let count = score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, 0);
    count
}

/// Scalar scoring of correspondences `start..`, through [`is_pinhole_inlier`].
#[allow(clippy::too_many_arguments)]
fn score_pinhole_scalar(
    points: &PinholeView<'_>,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
    start: usize,
) -> usize {
    let mut count = 0;
    for (i, keep) in mask.iter_mut().enumerate().take(points.len()).skip(start) {
        let w = Vec3AF32::new(points.x[i], points.y[i], points.z[i]);
        let uv = Vec2F32::new(points.u[i], points.v[i]);
        *keep = is_pinhole_inlier(&w, &uv, r, t, intr_x, intr_y, bound);
        count += *keep as usize;
    }
    count
}

/// Pose, intrinsics and inlier bound broadcast to the NEON lanes.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct NeonProjection {
    /// `r[row][col]`.
    r: [[std::arch::aarch64::float32x4_t; 3]; 3],
    t: [std::arch::aarch64::float32x4_t; 3],
    fx: std::arch::aarch64::float32x4_t,
    cx: std::arch::aarch64::float32x4_t,
    fy: std::arch::aarch64::float32x4_t,
    cy: std::arch::aarch64::float32x4_t,
    zero: std::arch::aarch64::float32x4_t,
    one: std::arch::aarch64::float32x4_t,
    bound: std::arch::aarch64::float32x4_t,
}

#[cfg(target_arch = "aarch64")]
impl NeonProjection {
    /// Correspondences per NEON group.
    const LANES: usize = 4;

    /// Broadcast pose `(r, t)`, intrinsics rows and the inlier `bound`.
    #[inline(always)]
    fn new(r: &Mat3AF32, t: &Vec3AF32, intr_x: &Vec3AF32, intr_y: &Vec3AF32, bound: f32) -> Self {
        use std::arch::aarch64::*;
        let (c0, c1, c2) = (r.x_axis(), r.y_axis(), r.z_axis());
        // Squared residuals are nonnegative. A finite bound also rejects
        // infinity, and an ordered comparison rejects NaN in either operand.
        let cutoff = if bound > f32::MAX { f32::MAX } else { bound };
        // SAFETY: NEON is baseline on aarch64; broadcasts touch no memory.
        let dup = |s: f32| unsafe { vdupq_n_f32(s) };
        Self {
            r: [
                [dup(c0.x), dup(c1.x), dup(c2.x)],
                [dup(c0.y), dup(c1.y), dup(c2.y)],
                [dup(c0.z), dup(c1.z), dup(c2.z)],
            ],
            t: [dup(t.x), dup(t.y), dup(t.z)],
            fx: dup(intr_x.x),
            cx: dup(intr_x.z),
            fy: dup(intr_y.y),
            cy: dup(intr_y.z),
            zero: dup(0.0),
            one: dup(1.0),
            bound: dup(cutoff),
        }
    }

    /// Inlier lanes (all ones) of correspondences `i..i + 4` of `points`,
    /// decided as [`is_pinhole_inlier`] decides each.
    ///
    /// # Safety
    /// `i + 4 <= points.len()`.
    #[inline(always)]
    unsafe fn keep(&self, points: &PinholeView<'_>, i: usize) -> std::arch::aarch64::uint32x4_t {
        use std::arch::aarch64::*;
        debug_assert!(i + Self::LANES <= points.len());
        // SAFETY: NEON is baseline on aarch64; every coordinate slice holds
        // `points.len()` entries and the caller keeps `i + 4` within them.
        unsafe {
            let load = |v: &[f32]| vld1q_f32(v.as_ptr().add(i));
            let (x, y, z) = (load(points.x), load(points.y), load(points.z));
            let [r0, r1, r2] = self.r;
            // glam's Mat3A × Vec3A: x_axis·x, then + y_axis·y, then + z_axis·z
            // (separate multiplies and adds), then + t.
            let px = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(vmulq_f32(r0[0], x), vmulq_f32(r0[1], y)),
                    vmulq_f32(r0[2], z),
                ),
                self.t[0],
            );
            let py = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(vmulq_f32(r1[0], x), vmulq_f32(r1[1], y)),
                    vmulq_f32(r1[2], z),
                ),
                self.t[1],
            );
            let pz = vaddq_f32(
                vaddq_f32(
                    vaddq_f32(vmulq_f32(r2[0], x), vmulq_f32(r2[1], y)),
                    vmulq_f32(r2[2], z),
                ),
                self.t[2],
            );
            let inv_z = vdivq_f32(self.one, pz);
            // intr_x · pc = (fx·px + 0·py) + cx·pz and intr_y · pc =
            // (0·px + fy·py) + cy·pz; the zero products drop out exactly.
            let u_hat = vmulq_f32(
                vaddq_f32(vmulq_f32(self.fx, px), vmulq_f32(self.cx, pz)),
                inv_z,
            );
            let v_hat = vmulq_f32(
                vaddq_f32(vmulq_f32(self.fy, py), vmulq_f32(self.cy, pz)),
                inv_z,
            );
            let du = vsubq_f32(u_hat, load(points.u));
            let dv = vsubq_f32(v_hat, load(points.v));
            // du.mul_add(du, dv * dv), fused.
            let sq = vfmaq_f32(vmulq_f32(dv, dv), du, du);
            let in_front = vcgtq_f32(pz, self.zero);
            vandq_u32(in_front, vcleq_f32(sq, self.bound))
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn score_pinhole_neon<const BOUNDED: bool>(
    points: &PinholeView<'_>,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
    incumbent: usize,
) -> usize {
    use std::arch::aarch64::*;
    let n = points.len();
    let mut next_check = next_checkpoint::<BOUNDED>(0, 0, n, incumbent);
    let projection = NeonProjection::new(r, t, intr_x, intr_y, bound);
    let mut count = 0;
    let mut lane_count = vdupq_n_u32(0);
    let mut i = 0;
    while i + NeonProjection::LANES <= n {
        // SAFETY: the loop keeps `i + 4 <= n`.
        let keep = unsafe { projection.keep(points, i) };
        // Each true lane is all ones, so subtracting it increments its counter.
        lane_count = vsubq_u32(lane_count, keep);
        let packed = vmovn_u32(keep);
        let packed = vmovn_u16(vcombine_u16(packed, vdup_n_u16(0)));
        let bytes = vget_lane_u32::<0>(vreinterpret_u32_u8(packed)) & 0x0101_0101;
        // SAFETY: four bool slots remain, and each byte written is 0 or 1.
        unsafe {
            mask.as_mut_ptr()
                .add(i)
                .cast::<u32>()
                .write_unaligned(bytes.to_le())
        };
        i += NeonProjection::LANES;
        if i == next_check {
            count += vaddlvq_u32(lane_count) as usize;
            lane_count = vdupq_n_u32(0);
            // Even accepting every remaining point cannot beat the raw bound.
            if BOUNDED && count + (n - i) <= incumbent {
                return count;
            }
            next_check = next_checkpoint::<BOUNDED>(i, count, n, incumbent);
        }
    }
    count
        + vaddlvq_u32(lane_count) as usize
        + score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, i)
}

/// Inliers among the leading complete lane groups of `points`, counted
/// without branches or a mask through [`NeonProjection::keep`]; returns
/// `(count, scalar tail start)`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn count_pinhole_neon(points: &PinholeView<'_>, projection: &NeonProjection) -> (usize, usize) {
    use std::arch::aarch64::*;
    let end = points.len() - points.len() % NeonProjection::LANES;
    // SAFETY: NEON is baseline on aarch64, and the loop keeps
    // `i + 4 <= end <= points.len()`.
    let count = unsafe {
        // A true comparison is all ones, i.e. -1 as an integer.
        let mut kept = vdupq_n_u32(0);
        let mut i = 0;
        while i < end {
            kept = vsubq_u32(kept, projection.keep(points, i));
            i += NeonProjection::LANES;
        }
        vaddlvq_u32(kept) as usize
    };
    (count, end)
}

/// Pose, intrinsics and inlier bound broadcast to the AVX2 lanes.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx2Projection {
    /// `r[row][col]`.
    r: [[std::arch::x86_64::__m256; 3]; 3],
    t: [std::arch::x86_64::__m256; 3],
    fx: std::arch::x86_64::__m256,
    cx: std::arch::x86_64::__m256,
    fy: std::arch::x86_64::__m256,
    cy: std::arch::x86_64::__m256,
    zero: std::arch::x86_64::__m256,
    one: std::arch::x86_64::__m256,
    bound: std::arch::x86_64::__m256,
}

#[cfg(target_arch = "x86_64")]
impl Avx2Projection {
    /// Correspondences per AVX2 group.
    const LANES: usize = 8;

    /// Broadcast pose `(r, t)`, intrinsics rows and the inlier `bound`.
    ///
    /// # Safety
    /// The CPU supports AVX2 and FMA.
    #[inline(always)]
    unsafe fn new(
        r: &Mat3AF32,
        t: &Vec3AF32,
        intr_x: &Vec3AF32,
        intr_y: &Vec3AF32,
        bound: f32,
    ) -> Self {
        use std::arch::x86_64::*;
        let (c0, c1, c2) = (r.x_axis(), r.y_axis(), r.z_axis());
        let cutoff = if bound > f32::MAX { f32::MAX } else { bound };
        // SAFETY: the caller guarantees AVX2; broadcasts touch no memory.
        unsafe {
            let dup = |s: f32| _mm256_set1_ps(s);
            Self {
                r: [
                    [dup(c0.x), dup(c1.x), dup(c2.x)],
                    [dup(c0.y), dup(c1.y), dup(c2.y)],
                    [dup(c0.z), dup(c1.z), dup(c2.z)],
                ],
                t: [dup(t.x), dup(t.y), dup(t.z)],
                fx: dup(intr_x.x),
                cx: dup(intr_x.z),
                fy: dup(intr_y.y),
                cy: dup(intr_y.z),
                zero: dup(0.0),
                one: dup(1.0),
                bound: dup(cutoff),
            }
        }
    }

    /// Inlier lanes (all ones) of correspondences `i..i + 8` of `points`,
    /// decided as [`is_pinhole_inlier`] decides each: the scalar path's
    /// `glam` products are SSE2 on x86_64 and add in the order replayed
    /// here, and its `f32::mul_add` is fused whether or not the build
    /// enables FMA.
    ///
    /// # Safety
    /// The CPU supports AVX2 and FMA, and `i + 8 <= points.len()`.
    #[inline(always)]
    unsafe fn keep(&self, points: &PinholeView<'_>, i: usize) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        debug_assert!(i + Self::LANES <= points.len());
        // SAFETY: the caller guarantees AVX2 and FMA and keeps `i + 8`
        // within every coordinate slice; `loadu` needs no alignment.
        unsafe {
            let load = |v: &[f32]| _mm256_loadu_ps(v.as_ptr().add(i));
            let (x, y, z) = (load(points.x), load(points.y), load(points.z));
            let [r0, r1, r2] = self.r;
            // glam's Mat3A × Vec3A: x_axis·x, then + y_axis·y, then + z_axis·z
            // (separate multiplies and adds), then + t.
            let px = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(r0[0], x), _mm256_mul_ps(r0[1], y)),
                    _mm256_mul_ps(r0[2], z),
                ),
                self.t[0],
            );
            let py = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(r1[0], x), _mm256_mul_ps(r1[1], y)),
                    _mm256_mul_ps(r1[2], z),
                ),
                self.t[1],
            );
            let pz = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(r2[0], x), _mm256_mul_ps(r2[1], y)),
                    _mm256_mul_ps(r2[2], z),
                ),
                self.t[2],
            );
            let inv_z = _mm256_div_ps(self.one, pz);
            // intr_x · pc = (fx·px + 0·py) + cx·pz and intr_y · pc =
            // (0·px + fy·py) + cy·pz; the zero products drop out exactly.
            let u_hat = _mm256_mul_ps(
                _mm256_add_ps(_mm256_mul_ps(self.fx, px), _mm256_mul_ps(self.cx, pz)),
                inv_z,
            );
            let v_hat = _mm256_mul_ps(
                _mm256_add_ps(_mm256_mul_ps(self.fy, py), _mm256_mul_ps(self.cy, pz)),
                inv_z,
            );
            let du = _mm256_sub_ps(u_hat, load(points.u));
            let dv = _mm256_sub_ps(v_hat, load(points.v));
            // du.mul_add(du, dv * dv), fused.
            let sq = _mm256_fmadd_ps(du, du, _mm256_mul_ps(dv, dv));
            // Ordered comparisons reject NaN in either operand; a finite
            // cutoff also rejects infinity.
            let in_front = _mm256_cmp_ps::<_CMP_GT_OQ>(pz, self.zero);
            let within = _mm256_cmp_ps::<_CMP_LE_OQ>(sq, self.bound);
            _mm256_castps_si256(_mm256_and_ps(in_front, within))
        }
    }
}

/// Sum of eight 32-bit lane counters.
///
/// # Safety
/// The CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_lane_sum(v: std::arch::x86_64::__m256i) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees AVX2; these intrinsics only use registers.
    unsafe {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        _mm_cvtsi128_si32(s) as u32 as usize
    }
}

/// The AVX2 + FMA version of [`score_pinhole_neon`], eight points per
/// instruction (see [`Avx2Projection::keep`]).
///
/// # Safety
/// The CPU supports AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_pinhole_avx2<const BOUNDED: bool>(
    points: &PinholeView<'_>,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
    incumbent: usize,
) -> usize {
    use std::arch::x86_64::*;
    const LANES: usize = Avx2Projection::LANES;
    let n = points.len();
    let mut next_check = next_checkpoint::<BOUNDED>(0, 0, n, incumbent);
    // SAFETY: the caller guarantees AVX2 and FMA.
    let projection = unsafe { Avx2Projection::new(r, t, intr_x, intr_y, bound) };
    let byte_one = _mm_set1_epi8(1);
    let mut count = 0;
    let mut lane_count = _mm256_setzero_si256();
    let mut i = 0;
    while i + LANES <= n {
        // SAFETY: the caller guarantees AVX2 and FMA; the loop keeps
        // `i + 8 <= n`.
        let keep = unsafe { projection.keep(points, i) };
        // Each true lane is all ones, so subtracting it increments its counter.
        lane_count = _mm256_sub_epi32(lane_count, keep);
        // Saturating packs keep 0 and -1, in lane order, as eight bytes.
        let words = _mm_packs_epi32(
            _mm256_castsi256_si128(keep),
            _mm256_extracti128_si256::<1>(keep),
        );
        let bytes = _mm_and_si128(_mm_packs_epi16(words, _mm_setzero_si128()), byte_one);
        // SAFETY: eight bool slots remain at `i`, `storel` needs no alignment,
        // and each byte written is 0 or 1.
        unsafe { _mm_storel_epi64(mask.as_mut_ptr().add(i).cast::<__m128i>(), bytes) };
        i += LANES;
        if i == next_check {
            // SAFETY: the caller guarantees AVX2.
            count += unsafe { avx2_lane_sum(lane_count) };
            lane_count = _mm256_setzero_si256();
            // Even accepting every remaining point cannot beat the raw bound.
            if BOUNDED && count + (n - i) <= incumbent {
                return count;
            }
            next_check = next_checkpoint::<BOUNDED>(i, count, n, incumbent);
        }
    }
    // SAFETY: the caller guarantees AVX2.
    count
        + unsafe { avx2_lane_sum(lane_count) }
        + score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, i)
}

/// AVX2 version of [`count_pinhole_neon`]; the token proves AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn count_pinhole_avx2(
    _: crate::ransac::residuals::Avx2Fma,
    points: &PinholeView<'_>,
    projection: &Avx2Projection,
) -> (usize, usize) {
    use std::arch::x86_64::*;
    let end = points.len() - points.len() % Avx2Projection::LANES;
    let mut count = 0;
    let mut i = 0;
    while i < end {
        // SAFETY: the token proves AVX2 and FMA, and the loop keeps
        // `i + 8 <= end <= points.len()`.
        let lanes = unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(projection.keep(points, i))) };
        count += MASK_POPCOUNT[(lanes & 0xff) as usize] as usize;
        i += Avx2Projection::LANES;
    }
    (count, end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{RngExt, SeedableRng};

    fn rotation_about_x(a: f32) -> Mat3AF32 {
        let (s, c) = a.sin_cos();
        Mat3AF32::from_cols_array(&[1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c])
    }

    fn rotation_about_y(a: f32) -> Mat3AF32 {
        let (s, c) = a.sin_cos();
        Mat3AF32::from_cols_array(&[c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c])
    }

    #[test]
    fn f32_bound_decides_like_the_f64_threshold() {
        for t in [0.0, 1e-7, 0.1, 16.0, 36.000_000_1, 1e30] {
            let b = f32_bound_at_most(t);
            assert!(f64::from(b) <= t);
            assert!(f64::from(b.next_up()) > t);
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn bounded_pinhole_rejects_losers_and_keeps_exact_winner_masks() {
        let n = 131;
        let world = vec![Vec3AF32::new(0.0, 0.0, 1.0); n];
        let image: Vec<_> = (0..n)
            .map(|i| Vec2F32::new(if i % 4 < 2 { 1.0 } else { 3.0 }, 0.0))
            .collect();
        let points = PinholePoints::new(&world, &image);
        let r = Mat3AF32::IDENTITY;
        let t = Vec3AF32::ZERO;
        let intr_x = Vec3AF32::new(1.0, 0.0, 0.0);
        let intr_y = Vec3AF32::new(0.0, 1.0, 0.0);
        let mut expected = vec![false; n];
        let count = score_pinhole_scalar(
            &points.view(),
            &r,
            &t,
            &intr_x,
            &intr_y,
            1.0,
            &mut expected,
            0,
        );
        assert_eq!(count, 66);
        let test_bound = |incumbent, mask: &mut [bool]| {
            score_pinhole_bounded(&points, &r, &t, &intr_x, &intr_y, 1.0, mask, incumbent)
        };
        let mut mask = vec![true; n];
        assert_eq!(test_bound(99, &mut mask), None);
        if has_simd_kernel() {
            assert_eq!(&mask[..64], &expected[..64]);
            assert!(mask[64..].iter().all(|&keep| keep));
        } else {
            assert_eq!(mask, expected);
        }
        assert_eq!(test_bound(count, &mut mask), None);
        assert_eq!(test_bound(count - 1, &mut mask), Some(count));
        assert_eq!(mask, expected);
    }

    /// The SIMD kernel and the per-point scalar path give the same mask on
    /// random poses with points behind the camera and non-finite coordinates.
    #[test]
    fn score_pinhole_matches_scalar_path() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let intr_x = Vec3AF32::new(572.4, 0.0, 325.3);
        let intr_y = Vec3AF32::new(0.0, 573.6, 242.0);
        for case in 0..200 {
            let n = 1 + (case * 7) % 61;
            let world: Vec<Vec3AF32> = (0..n)
                .map(|_| {
                    Vec3AF32::new(
                        rng.random_range(-100.0..100.0),
                        rng.random_range(-100.0..100.0),
                        rng.random_range(-100.0..100.0),
                    )
                })
                .collect();
            let mut image: Vec<Vec2F32> = (0..n)
                .map(|_| Vec2F32::new(rng.random_range(0.0..640.0), rng.random_range(0.0..480.0)))
                .collect();
            if case % 5 == 0 {
                image[0] = Vec2F32::new(f32::NAN, 1.0);
            }
            // A squared error that overflows to +inf; at an infinite bound
            // only the finiteness test rejects it.
            if case % 3 == 0 && n > 1 {
                image[1] = Vec2F32::new(1e30, -1e30);
            }
            let r = rotation_about_y(rng.random_range(-0.6..0.6))
                * rotation_about_x(rng.random_range(-0.6..0.6));
            let t = Vec3AF32::new(
                rng.random_range(-50.0..50.0),
                rng.random_range(-50.0..50.0),
                rng.random_range(20.0..400.0),
            );
            let points = PinholePoints::new(&world, &image);
            for thr in [1.0f64, 36.0, 1e4, 1e6, f64::INFINITY] {
                let bound = f32_bound_at_most(thr);
                let mut fast = vec![false; n];
                let mut slow = vec![false; n];
                let cf = score_pinhole(&points, &r, &t, &intr_x, &intr_y, bound, &mut fast);
                let cs = score_pinhole_scalar(
                    &points.view(),
                    &r,
                    &t,
                    &intr_x,
                    &intr_y,
                    bound,
                    &mut slow,
                    0,
                );
                assert_eq!(fast, slow, "case {case}, threshold {thr}");
                assert_eq!(cf, cs);
            }
        }
    }

    /// At a threshold equal to a point's own scalar squared error, the point
    /// is an inlier, and one float below it an outlier, in the vector body as
    /// in the scalar path; any change in operation order flips such a bit.
    #[test]
    fn score_pinhole_decides_like_scalar_at_each_points_own_error() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let intr_x = Vec3AF32::new(572.4, 0.0, 325.3);
        let intr_y = Vec3AF32::new(0.0, 573.6, 242.0);
        let r = rotation_about_y(0.3) * rotation_about_x(-0.2);
        let t = Vec3AF32::new(12.0, -7.0, 450.0);
        let n = 64;
        let world: Vec<Vec3AF32> = (0..n)
            .map(|_| {
                Vec3AF32::new(
                    rng.random_range(-80.0..80.0),
                    rng.random_range(-80.0..80.0),
                    rng.random_range(-80.0..80.0),
                )
            })
            .collect();
        let image: Vec<Vec2F32> = world
            .iter()
            .map(|w| {
                let pc = r * *w + t;
                Vec2F32::new(
                    intr_x.dot(pc) / pc.z + rng.random_range(-3.0..3.0),
                    intr_y.dot(pc) / pc.z + rng.random_range(-3.0..3.0),
                )
            })
            .collect();
        let points = PinholePoints::new(&world, &image);
        for i in 0..n {
            let sq = project_sq_error(&world[i], &image[i], &r, &t, &intr_x, &intr_y, true)
                .expect("in front of the camera");
            for (bound, inlier) in [(sq, true), (sq.next_down(), false)] {
                let mut fast = vec![false; n];
                let mut slow = vec![false; n];
                score_pinhole(&points, &r, &t, &intr_x, &intr_y, bound, &mut fast);
                score_pinhole_scalar(
                    &points.view(),
                    &r,
                    &t,
                    &intr_x,
                    &intr_y,
                    bound,
                    &mut slow,
                    0,
                );
                assert_eq!(fast[i], inlier, "point {i}, bound {bound}");
                assert_eq!(fast, slow, "point {i}, bound {bound}");
            }
        }
    }
}
