//! Pinhole reprojection scoring for PnP RANSAC over structure-of-arrays points.
//!
//! [`score_pinhole`] counts the correspondences whose squared reprojection
//! error is at most a threshold, writing the inlier mask. On aarch64 it scores
//! four points per NEON instruction, on x86_64 with AVX2 and FMA eight points
//! per AVX instruction; elsewhere it calls [`project_sq_error`] per point.
//! Every path performs the same `f32` operations in the same order as
//! [`project_sq_error`] (the `glam` `Mat3A × Vec3A` products added column by
//! column, one division by the depth and a fused multiply-add for the squared
//! error), so the masks are bit-identical. [`score_pinhole_view`] scores a
//! range of the correspondences, as the chunked SPRT walk does.

// On targets without a SIMD kernel the PnP scorer never builds
// `PinholePoints`; the module still compiles there for its tests.
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64")),
    allow(dead_code)
)]

use super::ops::project_sq_error;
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
    score_pinhole_view(points.view(), r, t, intr_x, intr_y, bound, mask)
}

/// [`score_pinhole`] of the correspondences in `points`, a range of a
/// [`PinholePoints`]: the same decisions, since every path decides each
/// correspondence alike. `mask` has at least one entry per correspondence of
/// the range; the first `points.len()` are written.
pub(crate) fn score_pinhole_view(
    points: PinholeView<'_>,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
) -> usize {
    score_pinhole_impl::<false>(&points, r, t, intr_x, intr_y, bound, mask, 0)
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
    let (c0, c1, c2) = (r.x_axis(), r.y_axis(), r.z_axis());
    let dup = |s: f32| vdupq_n_f32(s);
    let (r00, r10, r20) = (dup(c0.x), dup(c0.y), dup(c0.z));
    let (r01, r11, r21) = (dup(c1.x), dup(c1.y), dup(c1.z));
    let (r02, r12, r22) = (dup(c2.x), dup(c2.y), dup(c2.z));
    let (tx, ty, tz) = (dup(t.x), dup(t.y), dup(t.z));
    let (fx, cx) = (dup(intr_x.x), dup(intr_x.z));
    let (fy, cy) = (dup(intr_y.y), dup(intr_y.z));
    // Squared residuals are nonnegative. A finite bound also rejects infinity,
    // and an ordered comparison rejects NaN in either operand.
    let cutoff = if bound > f32::MAX { f32::MAX } else { bound };
    let (zero, one, bound_v) = (dup(0.0), dup(1.0), dup(cutoff));
    // Four lanes of `v` starting at `i`; callers keep `i + 4 <= n`.
    let load = |v: &[f32], i: usize| {
        debug_assert!(i + 4 <= v.len());
        // SAFETY: every coordinate array holds `n` entries and the loop below
        // only loads at `i` with `i + 4 <= n`.
        unsafe { vld1q_f32(v.as_ptr().add(i)) }
    };
    let mut count = 0;
    let mut lane_count = vdupq_n_u32(0);
    let mut i = 0;
    while i + 4 <= n {
        let (x, y, z) = (load(points.x, i), load(points.y, i), load(points.z, i));
        // glam's Mat3A × Vec3A: x_axis·x, then + y_axis·y, then + z_axis·z
        // (separate multiplies and adds), then + t.
        let px = vaddq_f32(
            vaddq_f32(
                vaddq_f32(vmulq_f32(r00, x), vmulq_f32(r01, y)),
                vmulq_f32(r02, z),
            ),
            tx,
        );
        let py = vaddq_f32(
            vaddq_f32(
                vaddq_f32(vmulq_f32(r10, x), vmulq_f32(r11, y)),
                vmulq_f32(r12, z),
            ),
            ty,
        );
        let pz = vaddq_f32(
            vaddq_f32(
                vaddq_f32(vmulq_f32(r20, x), vmulq_f32(r21, y)),
                vmulq_f32(r22, z),
            ),
            tz,
        );
        let inv_z = vdivq_f32(one, pz);
        // intr_x · pc = (fx·px + 0·py) + cx·pz and intr_y · pc =
        // (0·px + fy·py) + cy·pz; the zero products drop out exactly.
        let u_hat = vmulq_f32(vaddq_f32(vmulq_f32(fx, px), vmulq_f32(cx, pz)), inv_z);
        let v_hat = vmulq_f32(vaddq_f32(vmulq_f32(fy, py), vmulq_f32(cy, pz)), inv_z);
        let du = vsubq_f32(u_hat, load(points.u, i));
        let dv = vsubq_f32(v_hat, load(points.v, i));
        // du.mul_add(du, dv * dv), fused.
        let sq = vfmaq_f32(vmulq_f32(dv, dv), du, du);
        let in_front = vcgtq_f32(pz, zero);
        let keep = vandq_u32(in_front, vcleq_f32(sq, bound_v));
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
        i += 4;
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

/// The AVX2 + FMA version of [`score_pinhole_neon`], eight points per
/// instruction. The scalar path's `glam` products are SSE2 on x86_64 and add
/// in the order replayed here; its `f32::mul_add` is fused whether or not the
/// build enables FMA.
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
    const LANES: usize = 8;
    let n = points.len();
    let mut next_check = next_checkpoint::<BOUNDED>(0, 0, n, incumbent);
    let (c0, c1, c2) = (r.x_axis(), r.y_axis(), r.z_axis());
    let dup = |s: f32| _mm256_set1_ps(s);
    let (r00, r10, r20) = (dup(c0.x), dup(c0.y), dup(c0.z));
    let (r01, r11, r21) = (dup(c1.x), dup(c1.y), dup(c1.z));
    let (r02, r12, r22) = (dup(c2.x), dup(c2.y), dup(c2.z));
    let (tx, ty, tz) = (dup(t.x), dup(t.y), dup(t.z));
    let (fx, cx) = (dup(intr_x.x), dup(intr_x.z));
    let (fy, cy) = (dup(intr_y.y), dup(intr_y.z));
    let cutoff = if bound > f32::MAX { f32::MAX } else { bound };
    let (zero, one, bound_v) = (dup(0.0), dup(1.0), dup(cutoff));
    let byte_one = _mm_set1_epi8(1);
    // Eight lanes of `v` starting at `i`; callers keep `i + 8 <= n`.
    let load = |v: &[f32], i: usize| {
        debug_assert!(i + LANES <= v.len());
        // SAFETY: every coordinate array holds `n` entries and the loop below
        // only loads at `i` with `i + 8 <= n`; `loadu` needs no alignment.
        unsafe { _mm256_loadu_ps(v.as_ptr().add(i)) }
    };
    // Sum of eight 32-bit lane counters.
    let lane_sum = |v: __m256i| {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        _mm_cvtsi128_si32(s) as u32 as usize
    };
    let mut count = 0;
    let mut lane_count = _mm256_setzero_si256();
    let mut i = 0;
    while i + LANES <= n {
        let (x, y, z) = (load(points.x, i), load(points.y, i), load(points.z, i));
        // glam's Mat3A × Vec3A: x_axis·x, then + y_axis·y, then + z_axis·z
        // (separate multiplies and adds), then + t.
        let px = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(r00, x), _mm256_mul_ps(r01, y)),
                _mm256_mul_ps(r02, z),
            ),
            tx,
        );
        let py = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(r10, x), _mm256_mul_ps(r11, y)),
                _mm256_mul_ps(r12, z),
            ),
            ty,
        );
        let pz = _mm256_add_ps(
            _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(r20, x), _mm256_mul_ps(r21, y)),
                _mm256_mul_ps(r22, z),
            ),
            tz,
        );
        let inv_z = _mm256_div_ps(one, pz);
        // intr_x · pc = (fx·px + 0·py) + cx·pz and intr_y · pc =
        // (0·px + fy·py) + cy·pz; the zero products drop out exactly.
        let u_hat = _mm256_mul_ps(
            _mm256_add_ps(_mm256_mul_ps(fx, px), _mm256_mul_ps(cx, pz)),
            inv_z,
        );
        let v_hat = _mm256_mul_ps(
            _mm256_add_ps(_mm256_mul_ps(fy, py), _mm256_mul_ps(cy, pz)),
            inv_z,
        );
        let du = _mm256_sub_ps(u_hat, load(points.u, i));
        let dv = _mm256_sub_ps(v_hat, load(points.v, i));
        // du.mul_add(du, dv * dv), fused.
        let sq = _mm256_fmadd_ps(du, du, _mm256_mul_ps(dv, dv));
        // Ordered comparisons reject NaN in either operand; a finite cutoff
        // also rejects infinity.
        let in_front = _mm256_cmp_ps::<_CMP_GT_OQ>(pz, zero);
        let within = _mm256_cmp_ps::<_CMP_LE_OQ>(sq, bound_v);
        let keep = _mm256_castps_si256(_mm256_and_ps(in_front, within));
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
            count += lane_sum(lane_count);
            lane_count = _mm256_setzero_si256();
            // Even accepting every remaining point cannot beat the raw bound.
            if BOUNDED && count + (n - i) <= incumbent {
                return count;
            }
            next_check = next_checkpoint::<BOUNDED>(i, count, n, incumbent);
        }
    }
    count
        + lane_sum(lane_count)
        + score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, i)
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
