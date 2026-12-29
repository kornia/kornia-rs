//! LK pyramid kernels. Only the fixed-point levels have a reflected halo.

use cuda_device::{kernel, thread};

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
