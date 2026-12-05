//! Pinhole reprojection scoring for PnP RANSAC over structure-of-arrays points.
//!
//! [`score_pinhole`] counts the correspondences whose squared reprojection
//! error is at most a threshold, writing the inlier mask. On aarch64 it scores
//! four points per NEON instruction; elsewhere it calls [`project_sq_error`]
//! per point. Both paths perform the same `f32` operations in the same order
//! as [`project_sq_error`] (the `glam` `Mat3A × Vec3A` products added
//! column by column, one division by the depth and a fused multiply-add for
//! the squared error), so the masks are bit-identical.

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
    /// Split `world` and `image`, which must have equal lengths.
    pub(crate) fn new(world: &[Vec3AF32], image: &[Vec2F32]) -> Self {
        debug_assert_eq!(world.len(), image.len());
        Self {
            x: world.iter().map(|p| p.x).collect(),
            y: world.iter().map(|p| p.y).collect(),
            z: world.iter().map(|p| p.z).collect(),
            u: image.iter().map(|p| p.x).collect(),
            v: image.iter().map(|p| p.y).collect(),
        }
    }

    /// Number of correspondences.
    pub(crate) fn len(&self) -> usize {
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
    let n = points.len();
    let mask = &mut mask[..n];
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline; every slice has `n`
        // entries, and the kernel reads and writes only indices below `n`.
        unsafe { score_pinhole_neon(points, r, t, intr_x, intr_y, bound, mask) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, 0)
    }
}

/// Scalar scoring of correspondences `start..`, through [`project_sq_error`].
#[allow(clippy::too_many_arguments)]
fn score_pinhole_scalar(
    points: &PinholePoints,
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
        *keep = project_sq_error(&w, &uv, r, t, intr_x, intr_y, true)
            .is_some_and(|sq| sq.is_finite() && sq <= bound);
        count += *keep as usize;
    }
    count
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_pinhole_neon(
    points: &PinholePoints,
    r: &Mat3AF32,
    t: &Vec3AF32,
    intr_x: &Vec3AF32,
    intr_y: &Vec3AF32,
    bound: f32,
    mask: &mut [bool],
) -> usize {
    use std::arch::aarch64::*;
    let n = points.len();
    let (c0, c1, c2) = (r.x_axis(), r.y_axis(), r.z_axis());
    let mut count = 0usize;
    let mut i = 0usize;
    // SAFETY (whole block): `i + 4 <= n` bounds every 4-lane load from the
    // five `n`-long coordinate arrays and every mask write below.
    unsafe {
        let dup = |s: f32| vdupq_n_f32(s);
        let (r00, r10, r20) = (dup(c0.x), dup(c0.y), dup(c0.z));
        let (r01, r11, r21) = (dup(c1.x), dup(c1.y), dup(c1.z));
        let (r02, r12, r22) = (dup(c2.x), dup(c2.y), dup(c2.z));
        let (tx, ty, tz) = (dup(t.x), dup(t.y), dup(t.z));
        let (fx, cx) = (dup(intr_x.x), dup(intr_x.z));
        let (fy, cy) = (dup(intr_y.y), dup(intr_y.z));
        let (zero, one, inf, bound_v) = (dup(0.0), dup(1.0), dup(f32::INFINITY), dup(bound));
        while i + 4 <= n {
            let x = vld1q_f32(points.x.as_ptr().add(i));
            let y = vld1q_f32(points.y.as_ptr().add(i));
            let z = vld1q_f32(points.z.as_ptr().add(i));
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
            let du = vsubq_f32(u_hat, vld1q_f32(points.u.as_ptr().add(i)));
            let dv = vsubq_f32(v_hat, vld1q_f32(points.v.as_ptr().add(i)));
            // du.mul_add(du, dv * dv), fused.
            let sq = vfmaq_f32(vmulq_f32(dv, dv), du, du);
            let in_front = vcgtq_f32(pz, zero);
            let finite = vcltq_f32(vabsq_f32(sq), inf);
            let within = vcleq_f32(sq, bound_v);
            let keep = vandq_u32(vandq_u32(in_front, finite), within);
            let lanes = [
                vgetq_lane_u32(keep, 0) != 0,
                vgetq_lane_u32(keep, 1) != 0,
                vgetq_lane_u32(keep, 2) != 0,
                vgetq_lane_u32(keep, 3) != 0,
            ];
            for (k, &lane) in lanes.iter().enumerate() {
                *mask.get_unchecked_mut(i + k) = lane;
                count += lane as usize;
            }
            i += 4;
        }
    }
    count + score_pinhole_scalar(points, r, t, intr_x, intr_y, bound, mask, i)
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

    /// The SIMD kernel and the per-point scalar path give the same mask on
    /// random poses with points behind the camera, boundary errors and
    /// non-finite coordinates.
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
            let r = rotation_about_y(rng.random_range(-0.6..0.6))
                * rotation_about_x(rng.random_range(-0.6..0.6));
            let t = Vec3AF32::new(
                rng.random_range(-50.0..50.0),
                rng.random_range(-50.0..50.0),
                rng.random_range(20.0..400.0),
            );
            let points = PinholePoints::new(&world, &image);
            for thr in [1.0f64, 36.0, 1e4, 1e6] {
                let bound = f32_bound_at_most(thr);
                let mut fast = vec![false; n];
                let mut slow = vec![false; n];
                let cf = score_pinhole(&points, &r, &t, &intr_x, &intr_y, bound, &mut fast);
                let cs =
                    score_pinhole_scalar(&points, &r, &t, &intr_x, &intr_y, bound, &mut slow, 0);
                assert_eq!(fast, slow, "case {case}, threshold {thr}");
                assert_eq!(cf, cs);
            }
        }
    }
}
