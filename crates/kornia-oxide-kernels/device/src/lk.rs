//! LK pyramid kernels. Only the fixed-point levels have a reflected halo.

use crate::{tsdf_core::F32Ops, tsdf_ops::PtxOps};
use cuda_device::{kernel, thread};
use cuda_device::{launch_contract, warp};

/// Normalized Scharr derivatives of one packed f32 pyramid level.
///
/// # Safety
/// Each plane spans w * h disjoint elements. Both dimensions are positive.
#[kernel]
pub unsafe fn lk_scharr_f32(src: *const f32, dx: *mut f32, dy: *mut f32, w: u32, h: u32) {
    let x = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let y = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
    if x >= w || y >= h {
        return;
    }
    let left = x.saturating_sub(1);
    let right = (x + 1).min(w - 1);
    // SAFETY: the row and column of each tap are clamped to the image.
    let at = |u: u32, v: u32| unsafe { *src.add(v as usize * w as usize + u as usize) };
    // Match normalized_scharr_kernel3 and the nine row-major additions in
    // scharr_spatial_gradient_float. Grouping terms by row changes rounding.
    let (a, b) = (0.09375f32, 0.3125f32);
    let (mut gx, mut gy) = (0.0f32, 0.0f32);
    let mut row = |v, weight: f32, side: f32, center: f32| {
        let (l, m, r) = (at(left, v), at(x, v), at(right, v));
        gx += l * -weight;
        gx += m * 0.0;
        gx += r * weight;
        gy += l * side;
        gy += m * center;
        gy += r * side;
    };
    row(y.saturating_sub(1), a, -a, -b);
    row(y, b, 0.0, 0.0);
    row((y + 1).min(h - 1), a, a, b);
    let i = y as usize * w as usize + x as usize;
    // SAFETY: each in-bounds thread owns one element of both outputs.
    unsafe {
        *dx.add(i) = gx;
        *dy.add(i) = gy;
    }
}

// Match pyramid::reflect_101 even when the padding spans several periods.
#[inline(always)]
fn reflect(p: i32, n: i32) -> i32 {
    if p >= 0 && p < n {
        return p;
    }
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let r = p.abs() % period;
    r.min(period - r)
}

/// Copy level zero or reduce the preceding level with the 5x5 Gaussian.
///
/// # Safety
/// `dst` spans the padded level, disjoint from `src`. A zero `pitch` means
/// packed input of size w by h. Otherwise `src` is the previous level with
/// the same pad (at least two). Padded offsets fit in i32.
#[kernel]
pub unsafe fn lk_level_u8(src: *const u8, dst: *mut u8, w: i32, h: i32, pad: i32, pitch: i32) {
    let x = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as i32;
    let y = (thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y()) as i32;
    let stride = w + 2 * pad;
    if x >= stride || y >= h + 2 * pad {
        return;
    }
    let (u, v) = (reflect(x - pad, w), reflect(y - pad, h));
    let value = if pitch == 0 {
        // SAFETY: reflection maps both coordinates into the packed input.
        unsafe { *src.add((v * w + u) as usize) }
    } else {
        let center = (2 * v + pad) * pitch + 2 * u + pad;
        // SAFETY: doubling an interior coordinate lands in the previous
        // interior even for odd sizes. The halo covers every offset of ±2.
        let at = |i: i32| unsafe { *src.add(i as usize) as i32 };
        let row = |i| at(i - 2) + at(i + 2) + 4 * (at(i - 1) + at(i + 1)) + 6 * at(i);
        let sum = row(center - 2 * pitch)
            + row(center + 2 * pitch)
            + 4 * (row(center - pitch) + row(center + pitch))
            + 6 * row(center);
        // Round once, as in pyrdown_c1_u8_strided.
        ((sum + 128) >> 8) as u8
    };
    // SAFETY: one thread per in-bounds padded output.
    unsafe { *dst.add((y * stride + x) as usize) = value };
}

/// Unscaled Scharr derivatives. The zeroed output halo stays untouched.
///
/// # Safety
/// Three disjoint planes of the same padded size, pad >= 1, offsets fit i32.
#[kernel]
pub unsafe fn lk_scharr_i16(src: *const u8, dx: *mut i16, dy: *mut i16, w: i32, h: i32, pad: i32) {
    let x = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as i32;
    let y = (thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y()) as i32;
    if x >= w || y >= h {
        return;
    }
    let s = w + 2 * pad;
    let i = (y + pad) * s + x + pad;
    // SAFETY: the 3x3 neighbourhood of each interior pixel fits in the halo.
    let p = |d: i32| unsafe { *src.add((i + d) as usize) as i32 };
    // Same 3, 10, 3 weights as scharr_deriv_i16_rows.
    let a = p(s + 1) - p(-s - 1);
    let b = p(-s + 1) - p(s - 1);
    let gx = 3 * (a + b) + 10 * (p(1) - p(-1));
    let gy = 3 * (a - b) + 10 * (p(s) - p(-s));
    // SAFETY: each thread owns one interior element in each output.
    unsafe {
        *dx.add(i as usize) = gx as i16;
        *dy.add(i as usize) = gy as i16;
    }
}

/// Track one 21×21 window per 32-thread block at a single pyramid level.
/// # Arguments
/// Packed w×h planes: images `prev`, `next` and previous Scharr gradients `gx`, `gy`. Border `mode` is
/// 0 Clamp, 1 Mirror, 2 Reject or 3 Reflect101. For each `points` record `[x,y,u,v,error]`,
/// `scale` maps x,y to this level (2^-level). `factor` scales u,v by `scale` at the top, else 2.
/// `limit` caps iterations, `eps2` is squared tolerance (<0 disables), `threshold` minimum eigenvalue.
/// # Returns
/// Writes displacement u,v in level pixels in place and mean absolute error at level zero.
/// # Errors
/// Lost points get error -1 and are skipped thereafter.
/// # Safety
/// Positive w,h, i32 reflection periods and one writable record per warp disjoint from all planes.
#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub unsafe fn lk_track_f32(
    prev: *const f32,
    next: *const f32,
    gx: *const f32,
    gy: *const f32,
    points: *mut f32,
    w: i32,
    h: i32,
    mode: u32,
    scale: f32,
    factor: f32,
    limit: u64,
    eps2: f32,
    threshold: f32,
) {
    use warp::reduce_sum_f32 as sum;
    let lane = warp::lane_id() as usize;
    // Keep the Reflect101 Scharr stencil out of the 14 unrolled interior samples.
    let border = {
        #[inline(never)]
        |prev, src, axis, mode, w: i32, h: i32, x, y, ox, oy| {
            // SAFETY: both inputs are global planes. Each tap maps (u, v) into w × h.
            let load = |p: *const f32, u: i32, v: i32| unsafe {
                let val: f32;
                let ptr = p.add(v as usize * w as usize + u as usize);
                cuda_device::ptx_asm!("ld.global.f32 %0, [%1];", out("=f") val, in("l") ptr as u64);
                val
            };
            let coord = |c: f32, d: i32, n: i32| {
                if mode == 3 {
                    return (c.floor() as i32 + d, c - c.floor());
                }
                let (mut f, end) = (c + d as f32, (n - 1) as f32);
                if mode == 1 && n > 1 {
                    let period = 2.0 * end;
                    let r = f.abs() - (f.abs() / period).floor() * period;
                    let t = if f < 0.0 { period - r } else { r };
                    f = if t > end { period - t } else { t };
                }
                let f = if mode == 2 { f } else { f.clamp(0.0, end) };
                (f as i32, f - f.floor())
            };
            let ((i, a), (j, b)) = (coord(x, ox, w), coord(y, oy, h));
            let tap = |u: i32, v: i32| {
                if mode == 3 && axis != 0 && (u <= 0 || v <= 0 || u >= w - 1 || v >= h - 1) {
                    if u < 0 || v < 0 || u >= w || v >= h {
                        return 0.0;
                    }
                    let mut g = 0.0;
                    for r in -1..=1 {
                        for c in -1..=1 {
                            let px = load(prev, reflect(u + c, w), reflect(v + r, h));
                            let (d, s) = if axis == 1 { (c, r) } else { (r, c) };
                            g += px * (d as f32 * if s == 0 { 0.3125 } else { 0.09375 });
                        }
                    }
                    return g;
                }
                let (u, v) = match mode {
                    3 => (reflect(u, w), reflect(v, h)),
                    _ if u >= w || v >= h => (i.min(w - 1), j.min(h - 1)),
                    _ => (u, v),
                };
                load(src, u, v)
            };
            let (l, t) = (1.0 - a, 1.0 - b);
            let top = tap(i, j) * (l * t) + tap(i + 1, j) * (a * t);
            top + tap(i, j + 1) * (l * b) + tap(i + 1, j + 1) * (a * b)
        }
    };
    let window = |x: f32, y: f32| {
        let r = if mode == 3 { 11 } else { 10 };
        let inside =
            x >= r as f32 && y >= r as f32 && (x as i32) < w - r - 1 && (y as i32) < h - r - 1;
        let (a, b) = (x - x.floor(), y - y.floor());
        let (tl, tr, bl, br) = ((1.0 - a) * (1.0 - b), a * (1.0 - b), (1.0 - a) * b, a * b);
        move |src: *const f32, axis: u32, k: usize| {
            let (ox, oy) = (k as i32 % 21 - 10, k as i32 / 21 - 10);
            if inside {
                let base = (y as i32 + oy) as usize * w as usize + (x as i32 + ox) as usize;
                // SAFETY: bounds include both bilinear neighbors and the Scharr halo in mode 3.
                let at = |d| unsafe { *src.add(base + d) };
                return at(0) * tl + at(1) * tr + at(w as usize) * bl + at(w as usize + 1) * br;
            }
            border(prev, src, axis, mode, w, h, x, y, ox, oy)
        }
    };
    let fits = |p: f32, n: i32| match mode {
        2 => p >= 10.0 && p < n as f32 - 10.0,
        _ => p - 10.0 >= -21.0 && p - 10.0 < n as f32,
    };
    let valid = |x, y| fits(x, w) && fits(y, h);
    // SAFETY: each block owns one record, read before lane zero updates it.
    unsafe {
        let p = points.add(thread::blockIdx_x() as usize * 5);
        if *p.add(4) < 0.0 {
            return;
        }
        let (x, y) = (*p * scale, *p.add(1) * scale);
        let (mut u, mut v) = (*p.add(2) * factor, *p.add(3) * factor);
        thread::sync_threads();
        let mut error = if scale == 1.0 { -1.0 } else { 0.0 };
        if valid(x, y) {
            let (origin, mut patch) = (window(x, y), [(0.0, 0.0, 0.0); 14]);
            let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
            #[unroll]
            for slot in 0..14 {
                let k = lane + 32 * slot;
                if k < 441 {
                    let (dx, dy) = (origin(gx, 1, k), origin(gy, 2, k));
                    patch[slot] = (origin(prev, 0, k), dx, dy);
                    (xx, xy, yy) = (xx + dx * dx, xy + dx * dy, yy + dy * dy);
                }
            }
            let (a, b, c) = (sum(xx), sum(xy), sum(yy));
            let det = a * c - b * b;
            let eigen = (a + c - PtxOps::sqrt((a - c) * (a - c) + 4.0 * b * b)) * 0.5 / 441.0;
            if det.abs() < 1e-7 || eigen < threshold {
                error = -1.0;
            } else {
                let (inv, mut it) = (1.0 / det, 0);
                while (it < limit || scale == 1.0) && valid(x + u, y + v) {
                    let (dest, mut d, mut e) = (window(x + u, y + v), 0.0, 0.0);
                    #[unroll]
                    for slot in 0..14 {
                        let k = lane + 32 * slot;
                        if k < 441 {
                            let (t, dx, dy) = patch[slot];
                            let r = dest(next, 0, k) - t;
                            match it == limit {
                                true => d += r.abs(),
                                false => (d, e) = (d - dx * r, e - dy * r),
                            }
                        }
                    }
                    d = sum(d);
                    if it == limit {
                        error = d / 441.0;
                        break;
                    }
                    let e = sum(e);
                    let (du, dv) = (inv * (c * d - b * e), inv * (-b * d + a * e));
                    (u, v) = (u + du, v + dv);
                    let stop = du * du + dv * dv < eps2;
                    it = if stop { limit } else { it + 1 };
                }
            }
        }
        if lane == 0 {
            (*p.add(2), *p.add(3), *p.add(4)) = (u, v, error);
        }
    }
}
