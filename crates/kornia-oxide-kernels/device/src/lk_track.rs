//! One warp tracks one point through one level. See fixed_point::track_point.
use crate::{tsdf_core::F32Ops, tsdf_ops::PtxOps};
use cuda_device::{kernel, launch_contract, thread, warp};

/// Sum the 32 lane contributions exactly and return the total to every lane.
#[inline(always)]
fn sum(mut v: i64) -> i64 {
    let mut mask = 16;
    while mask != 0 {
        v += warp::shuffle_xor_u64_sync(u32::MAX, v as u64, mask) as i64;
        mask >>= 1;
    }
    v
}

/// Padded offset and bilinear weights matching CPU q14_weights, including ties to even.
#[inline(always)]
fn patch(x: f32, y: f32, pitch: i32, pad: i32) -> (i32, [i32; 4]) {
    let weight = |v: f32| (v * 16384.0).round_ties_even() as i32;
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let (a, b) = (x - i as f32, y - j as f32);
    let (u, v, w) = (
        weight((1.0 - a) * (1.0 - b)),
        weight(a * (1.0 - b)),
        weight((1.0 - a) * b),
    );
    ((j + pad) * pitch + i + pad, [u, v, w, 16384 - u - v - w])
}

/// Interpolate at a valid 2×2 neighbourhood and shift the rounded product by n bits.
#[inline(always)]
unsafe fn sample<T: Copy + Into<i32>>(p: *const T, i: i32, s: i32, w: [i32; 4], n: i32) -> i32 {
    // SAFETY: the checked window and its bilinear neighbours fit in the halo.
    let at = |d: i32| unsafe { (*p.add((i + d) as usize)).into() };
    (at(0) * w[0] + at(1) * w[1] + at(s) * w[2] + at(s + 1) * w[3] + (1 << (n - 1))) >> n
}

/// Refine a point estimate and report mean absolute error at level zero.
///
/// # Safety
/// One 32-thread block per disjoint five-float record (original xy, estimate xy,
/// error). All four planes have the same padded layout, pad > win >= 3,
/// padded offsets fit i32, and the planes do not alias the records.
#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub unsafe fn lk_track_u8(
    prev: *const u8,
    next: *const u8,
    dx: *const i16,
    dy: *const i16,
    points: *mut f32,
    w: i32,
    h: i32,
    pad: i32,
    win: i32,
    scale: f32,
    factor: f32,
    limit: u64,
    eps2: f64,
    threshold: f32,
) {
    let lane = warp::lane_id() as i32;
    // SAFETY: the launch supplies exactly one record per block.
    let p = unsafe { points.add(thread::blockIdx_x() as usize * 5) };
    let half = (win - 1) as f32 * 0.5;
    // SAFETY: these four elements exist and are read before lane zero writes.
    let (x, y, mut u, mut v) = unsafe {
        (
            *p * scale - half,
            *p.add(1) * scale - half,
            *p.add(2) * factor,
            *p.add(3) * factor,
        )
    };
    thread::sync_threads();
    let (pitch, area) = (w + 2 * pad, win * win);
    let valid =
        |a: f32, b: f32| a >= -(win as f32) && b >= -(win as f32) && a < w as f32 && b < h as f32;
    let offset = |k: i32| k / win * pitch + k % win;
    let mut error = -1.0;
    if valid(x, y) {
        let (base, weights) = patch(x, y, pitch, pad);
        // SAFETY: valid top-left, offsets in the real window and pad > win.
        let template = |k| unsafe {
            let i = base + k;
            (
                sample(prev, i, pitch, weights, 9),
                sample(dx, i, pitch, weights, 14),
                sample(dy, i, pitch, weights, 14),
            )
        };
        let (mut xx, mut xy, mut yy) = (0i64, 0i64, 0i64);
        let mut k = lane;
        while k < area {
            let (_, gx, gy) = template(offset(k));
            xx += (gx * gx) as i64;
            xy += (gx * gy) as i64;
            yy += (gy * gy) as i64;
            k += 32;
        }
        // FLT_SCALE, then the CPU's unfused 2x2 solve in the same order.
        let scaled = |n| sum(n) as f32 * (1.0 / 1048576.0);
        let (a, b, c) = (scaled(xx), scaled(xy), scaled(yy));
        let det = a * c - b * b;
        let eig = (c + a - PtxOps::sqrt((a - c) * (a - c) + 4.0 * b * b)) / (2.0 * area as f32);
        if !(eig < threshold || det < f32::EPSILON) {
            let inv = 1.0 / det;
            let (mut i, mut j) = (u - half, v - half);
            let (mut last_x, mut last_y) = (0.0f32, 0.0f32);
            let mut it = 0u64;
            loop {
                let final_error = it == limit;
                if final_error {
                    if scale != 1.0 {
                        break;
                    }
                    (i, j) = (u - half, v - half);
                }
                if !valid(i, j) {
                    break;
                }
                let (start, wt) = patch(i, j, pitch, pad);
                let (mut bx, mut by) = (0i64, 0i64);
                k = lane;
                while k < area {
                    let d = offset(k);
                    let (t, gx, gy) = template(d);
                    // SAFETY: same padded bounds as the template, checked at (i,j).
                    let diff = unsafe { sample(next, start + d, pitch, wt, 9) } - t;
                    bx += if final_error { diff.abs() } else { diff * gx } as i64;
                    by += (diff * gy) as i64;
                    k += 32;
                }
                if final_error {
                    error = sum(bx) as f32 / (32.0 * area as f32);
                    break;
                }
                let (r, s) = (scaled(bx), scaled(by));
                let (du, dv) = ((b * s - c * r) * inv, (b * r - a * s) * inv);
                i += du;
                j += dv;
                (u, v) = (i + half, j + half);
                if du as f64 * du as f64 + dv as f64 * dv as f64 <= eps2 {
                    it = limit;
                } else if it > 0 && (du + last_x).abs() < 0.01 && (dv + last_y).abs() < 0.01 {
                    u -= du * 0.5;
                    v -= dv * 0.5;
                    it = limit;
                } else {
                    (last_x, last_y) = (du, dv);
                    it += 1;
                }
            }
        }
    }
    if lane == 0 {
        // SAFETY: only lane zero writes this block's estimate and error.
        unsafe {
            *p.add(2) = u;
            *p.add(3) = v;
            *p.add(4) = error;
        }
    }
}
