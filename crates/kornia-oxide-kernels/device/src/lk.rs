//! Fixed-point LK pyramid. The preceding level already has its reflected halo.

use cuda_device::{kernel, thread};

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
