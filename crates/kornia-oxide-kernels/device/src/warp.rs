//! Warp kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/warp/`.

use cuda_device::{kernel, ptx_asm, thread, SharedArray};

/// `v as u32` in one instruction, which truncates and saturates and gives 0 for
/// NaN; the compiler would add range checks around it.
#[inline(always)]
fn truncate(v: f32) -> u32 {
    let t: u32;
    // SAFETY: register-only arithmetic, no memory or side effects.
    unsafe {
        ptx_asm!("cvt.rzi.u32.f32 %0, %1;", out("=r") t, in("f") v, options(register_only));
    }
    t
}

/// `warp::common::round_to_index`: half away from zero, clamped to the image.
/// A coordinate judged on its row constant (see [`axis_in_bounds`]) can be
/// below 0.
#[inline(always)]
fn round_to_index(v: f32, len: u32) -> u32 {
    let up: f32;
    // Rounding the sum toward zero keeps it on its side of every integer, so the
    // truncation is exact.
    // SAFETY: register-only arithmetic, no memory or side effects.
    unsafe {
        ptx_asm!("add.rz.f32 %0, %1, 0f3F000000;", out("=f") up, in("f") v, options(register_only));
    }
    truncate(up).min(len - 1)
}

/// `warp::affine::axis_in_bounds`, with `s = d * x + s0` already evaluated.
#[inline(always)]
fn axis_in_bounds(d: f32, s0: f32, s: f32, len: f32) -> bool {
    let v = if d.abs() < 1e-6 { s0 } else { s };
    v >= 0.0 && v < len
}

/// Write one pixel per thread: the source pixel nearest to `map(x, y)`, or zeros
/// where `map` gives `None`.
///
/// # Safety
///
/// `src` and `dst` hold `src_w * src_h` and `dst_w * dst_h` pixels of `C` bytes
/// and do not overlap; the source is not empty; the 2-D grid has `dst_w` x
/// `dst_h` threads, rounded up to whole blocks.
#[inline(always)]
unsafe fn warp_nearest<const C: usize>(
    src: *const u8,
    dst: *mut u8,
    (src_w, src_h): (u32, u32),
    (dst_w, dst_h): (u32, u32),
    map: impl Fn(f32, f32) -> Option<(f32, f32)>,
) {
    let x = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let y = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
    if x >= dst_w || y >= dst_h {
        return;
    }
    let (src, dst) = (src as *const [u8; C], dst as *mut [u8; C]);
    let pixel = match map(x as f32, y as f32) {
        Some((sx, sy)) => {
            let row = round_to_index(sy, src_h) as usize * src_w as usize;
            // SAFETY: `round_to_index` stays below `src_w` and `src_h`.
            unsafe { *src.add(row + round_to_index(sx, src_w) as usize) }
        }
        None => [0; C],
    };
    // SAFETY: `x < dst_w` and `y < dst_h`, and no other thread has this pixel.
    unsafe { *dst.add(y as usize * dst_w as usize + x as usize) = pixel };
}

/// The coordinate of `warp::affine::warp_affine_u8_nearest` under the inverse
/// matrix `m`. The grouping is the CPU's: do not regroup.
#[inline(always)]
fn affine_map(m: [f32; 6], src_w: u32, src_h: u32) -> impl Fn(f32, f32) -> Option<(f32, f32)> {
    let [m0, m1, m2, m3, m4, m5] = m;
    move |xf, yf| {
        let (sx0, sy0) = (m1 * yf + m2, m4 * yf + m5);
        let (sx, sy) = (m0 * xf + sx0, m3 * xf + sy0);
        let inside =
            axis_in_bounds(m0, sx0, sx, src_w as f32) && axis_in_bounds(m3, sy0, sy, src_h as f32);
        inside.then_some((sx, sy))
    }
}

/// Affine warp of a 1-channel u8 image with nearest sampling. `m0..m5` is the
/// inverse (dst -> src) matrix, row-major.
///
/// # Safety
///
/// As [`warp_nearest`]; `launch_warp_u8_nearest_cuda` checks the sizes and
/// lengths and sizes the grid.
#[kernel]
pub unsafe fn warp_affine_u8_nearest_c1(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let map = affine_map([m0, m1, m2, m3, m4, m5], src_w, src_h);
    // SAFETY: this kernel's contract.
    unsafe { warp_nearest::<1>(src, dst, (src_w, src_h), (dst_w, dst_h), map) }
}

/// As [`warp_affine_u8_nearest_c1`], for 3 interleaved channels.
///
/// # Safety
///
/// As [`warp_affine_u8_nearest_c1`], with 3 bytes per pixel.
#[kernel]
pub unsafe fn warp_affine_u8_nearest_c3(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let map = affine_map([m0, m1, m2, m3, m4, m5], src_w, src_h);
    // SAFETY: this kernel's contract.
    unsafe { warp_nearest::<3>(src, dst, (src_w, src_h), (dst_w, dst_h), map) }
}

/// As [`warp_affine_u8_nearest_c1`], for 4 interleaved channels.
///
/// # Safety
///
/// As [`warp_affine_u8_nearest_c1`], with 4 bytes per pixel.
#[kernel]
pub unsafe fn warp_affine_u8_nearest_c4(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let map = affine_map([m0, m1, m2, m3, m4, m5], src_w, src_h);
    // SAFETY: this kernel's contract.
    unsafe { warp_nearest::<4>(src, dst, (src_w, src_h), (dst_w, dst_h), map) }
}

/// The coordinate of `warp::perspective::transform_point` under the inverse matrix
/// `m`. The grouping is the CPU's: do not regroup.
#[inline(always)]
fn perspective_map(m: [f32; 9], src_w: u32, src_h: u32) -> impl Fn(f32, f32) -> Option<(f32, f32)> {
    let [m0, m1, m2, m3, m4, m5, m6, m7, m8] = m;
    move |xf, yf| {
        let w = m6 * xf + m7 * yf + m8;
        let sx = (m0 * xf + m1 * yf + m2) / w;
        let sy = (m3 * xf + m4 * yf + m5) / w;
        // A `w` of 0 gives an infinity or a NaN, which both fail the test.
        let inside = sx >= 0.0 && sx < src_w as f32 && sy >= 0.0 && sy < src_h as f32;
        inside.then_some((sx, sy))
    }
}

/// Perspective warp of a 1-channel u8 image with nearest sampling. `m0..m8` is the
/// inverse (dst -> src) homography, row-major. The source is `src_w` x `src_h` pixels and the
/// destination `dst_w` x `dst_h`.
///
/// # Safety
///
/// As [`warp_affine_u8_nearest_c1`].
#[kernel]
pub unsafe fn warp_perspective_u8_nearest_c1(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    m6: f32,
    m7: f32,
    m8: f32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let map = perspective_map([m0, m1, m2, m3, m4, m5, m6, m7, m8], src_w, src_h);
    // SAFETY: this kernel's contract.
    unsafe { warp_nearest::<1>(src, dst, (src_w, src_h), (dst_w, dst_h), map) }
}

/// As [`warp_perspective_u8_nearest_c1`], for 3 interleaved channels.
///
/// # Safety
///
/// As [`warp_perspective_u8_nearest_c1`], with 3 bytes per pixel.
#[kernel]
pub unsafe fn warp_perspective_u8_nearest_c3(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    m6: f32,
    m7: f32,
    m8: f32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let map = perspective_map([m0, m1, m2, m3, m4, m5, m6, m7, m8], src_w, src_h);
    // SAFETY: this kernel's contract.
    unsafe { warp_nearest::<3>(src, dst, (src_w, src_h), (dst_w, dst_h), map) }
}

/// As [`warp_perspective_u8_nearest_c1`], for 4 interleaved channels.
///
/// # Safety
///
/// As [`warp_perspective_u8_nearest_c1`], with 4 bytes per pixel.
#[kernel]
pub unsafe fn warp_perspective_u8_nearest_c4(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    m6: f32,
    m7: f32,
    m8: f32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) {
    let map = perspective_map([m0, m1, m2, m3, m4, m5, m6, m7, m8], src_w, src_h);
    // SAFETY: this kernel's contract.
    unsafe { warp_nearest::<4>(src, dst, (src_w, src_h), (dst_w, dst_h), map) }
}

/// Rows of a thread block that [`warp_affine_bilinear`] has room for.
const ROWS: usize = 8;

/// `v as i64`, without the range checks the compiler adds: the instruction
/// saturates. NaN, which needs a matrix that is not finite, gives `i64::MIN`.
#[inline(always)]
fn to_i64(v: f32) -> i64 {
    let t: i64;
    // SAFETY: register-only arithmetic, no memory or side effects.
    unsafe {
        ptx_asm!("cvt.rzi.s64.f32 %0, %1;", out("=l") t, in("f") v, options(register_only));
    }
    t
}

/// First column with coordinate >= bound for a rising axis, < bound for a
/// falling one. Even a row of equal rounded coordinates takes at most 32 probes.
#[inline(always)]
fn boundary(d: f32, s0: f32, bound: f32, mut hi: u32) -> u32 {
    let mut lo = 0;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if (d * mid as f32 + s0 < bound) == (d > 0.0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// One axis of `warp::span::affine_valid_span` for bilinear u8.
#[inline(always)]
fn intersect_axis((lo, hi): (u32, u32), d: f32, s0: f32, upper: f32, width: u32) -> (u32, u32) {
    if d.abs() < 1e-12 {
        return if s0 >= 0.0 && s0 < upper {
            (lo, hi)
        } else {
            (0, 0)
        };
    }
    let (start, end) = if d > 0.0 { (0.0, upper) } else { (upper, 0.0) };
    (
        lo.max(boundary(d, s0, start, width)),
        hi.min(boundary(d, s0, end, width)),
    )
}

/// The clamped taps and the Q10 weight of the second one on an axis of `len`
/// pixels, from a Q16 coordinate: `warp::common::bilinear_sample_u8_valid`.
/// The taps are u32 to make the row offset one wide multiply; with 64-bit ones the
/// kernel took 2 to 4% longer on an RTX 4050.
#[inline(always)]
fn taps(q: i64, len: i32) -> (u32, u32, u32) {
    let i = (q >> 16).max(-1).min(len as i64 - 1) as i32;
    let weight = (q as u32 & 0xFFFF) >> 6;
    let weight = if i < 0 { 0 } else { weight };
    let i = i.max(0);
    (i as u32, (i + 1).min(len - 1) as u32, weight)
}

/// Write one pixel per thread: the Q10 bilinear sample of
/// `warp::affine::warp_affine_u8_bilinear`, or zeros outside the row's valid span.
///
/// The CPU derives the span and the Q16 coordinate of its first column once per
/// row. Here the first thread of each block row does, in shared memory.
///
/// # Safety
///
/// `src` and `dst` hold `src_w * src_h` and `dst_w * dst_h` pixels of `C` bytes
/// and do not overlap; the 2-D grid has `dst_w` x `dst_h` threads, rounded up to
/// whole blocks of at most [`ROWS`] rows.
#[inline(always)]
unsafe fn warp_affine_bilinear<const C: usize>(
    src: *const u8,
    dst: *mut u8,
    [m0, m1, m2, m3, m4, m5]: [f32; 6],
    (dsx_q, dsy_q): (i32, i32),
    (src_w, src_h): (i32, i32),
    (dst_w, dst_h): (u32, u32),
) {
    static mut LO: SharedArray<u32, ROWS> = SharedArray::UNINIT;
    static mut HI: SharedArray<u32, ROWS> = SharedArray::UNINIT;
    static mut SX: SharedArray<i64, ROWS> = SharedArray::UNINIT;
    static mut SY: SharedArray<i64, ROWS> = SharedArray::UNINIT;

    let x = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let y = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
    let row = thread::threadIdx_y() as usize;
    // SAFETY: `row < ROWS`. Raw pointers, because indexing the arrays adds a check.
    let (lo, hi, sx, sy) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut LO).add(row),
            SharedArray::as_raw_mut_ptr(&raw mut HI).add(row),
            SharedArray::as_raw_mut_ptr(&raw mut SX).add(row),
            SharedArray::as_raw_mut_ptr(&raw mut SY).add(row),
        )
    };

    if thread::threadIdx_x() == 0 && y < dst_h {
        // The CPU's f32 expressions: do not regroup.
        let yf = y as f32;
        let (sx0, sy0) = (m1 * yf + m2, m4 * yf + m5);
        // `warp::span::affine_valid_span`; an image without pixels leaves it empty.
        let span = intersect_axis((0, dst_w), m0, sx0, src_w as f32, dst_w);
        let span = intersect_axis(span, m3, sy0, src_h as f32, dst_w);
        let span = if span.0 < span.1 { span } else { (0, 0) };
        // From 32 bits: a 64-bit to f32 conversion is slow enough to show in the timing.
        let first = span.0 as f32;
        // SAFETY: only this thread writes the row's slots, before the barrier.
        unsafe {
            *lo = span.0;
            *hi = span.1;
            *sx = to_i64((sx0 + m0 * first) * 65536.0);
            *sy = to_i64((sy0 + m3 * first) * 65536.0);
        }
    }
    thread::sync_threads();
    if x >= dst_w || y >= dst_h {
        return;
    }

    // SAFETY: `y < dst_h`, so the slots were written before the barrier.
    let (lo, hi, sx, sy) = unsafe { (*lo, *hi, *sx, *sy) };
    let mut pixel = [0u8; C];
    if x >= lo && x < hi {
        let step = (x - lo) as i64;
        let (x0, x1, fx) = taps(sx + step * dsx_q as i64, src_w);
        let (y0, y1, fy) = taps(sy + step * dsy_q as i64, src_h);
        let src = src as *const [u8; C];
        let (row0, row1) = (
            y0 as usize * src_w as u32 as usize,
            y1 as usize * src_w as u32 as usize,
        );
        let (x0, x1) = (x0 as usize, x1 as usize);
        // SAFETY: the taps are inside the source, which has pixels: the span of
        // an empty one is empty.
        let (p00, p01, p10, p11) = unsafe {
            (
                *src.add(row0 + x0),
                *src.add(row0 + x1),
                *src.add(row1 + x0),
                *src.add(row1 + x1),
            )
        };
        let lerp = |a: u32, b: u32, f: u32| a * (1024 - f) + b * f;
        let mut c = 0;
        while c < C {
            let top = lerp(p00[c] as u32, p01[c] as u32, fx);
            let bottom = lerp(p10[c] as u32, p11[c] as u32, fx);
            pixel[c] = ((lerp(top, bottom, fy) + (1 << 19)) >> 20) as u8;
            c += 1;
        }
    }
    // SAFETY: `x < dst_w` and `y < dst_h`, and no other thread has this pixel.
    unsafe { *(dst as *mut [u8; C]).add(y as usize * dst_w as usize + x as usize) = pixel };
}

/// Affine warp of a 1-channel u8 image with bilinear sampling. `m0..m5` is the
/// inverse (dst -> src) matrix, row-major; `dsx_q` and `dsy_q` are `m0` and `m3`
/// in Q16.
///
/// # Safety
///
/// As [`warp_affine_bilinear`]; `launch_warp_affine_u8_bilinear_cuda` checks the
/// sizes, the lengths and the block, and sizes the grid.
#[kernel]
pub unsafe fn warp_affine_u8_bilinear_c1(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    dsx_q: i32,
    dsy_q: i32,
    src_w: i32,
    src_h: i32,
    dst_w: u32,
    dst_h: u32,
) {
    let (m, step) = ([m0, m1, m2, m3, m4, m5], (dsx_q, dsy_q));
    // SAFETY: this kernel's contract.
    unsafe { warp_affine_bilinear::<1>(src, dst, m, step, (src_w, src_h), (dst_w, dst_h)) }
}

/// As [`warp_affine_u8_bilinear_c1`], for 3 interleaved channels.
///
/// # Safety
///
/// As [`warp_affine_u8_bilinear_c1`], with 3 bytes per pixel.
#[kernel]
pub unsafe fn warp_affine_u8_bilinear_c3(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    dsx_q: i32,
    dsy_q: i32,
    src_w: i32,
    src_h: i32,
    dst_w: u32,
    dst_h: u32,
) {
    let (m, step) = ([m0, m1, m2, m3, m4, m5], (dsx_q, dsy_q));
    // SAFETY: this kernel's contract.
    unsafe { warp_affine_bilinear::<3>(src, dst, m, step, (src_w, src_h), (dst_w, dst_h)) }
}

/// As [`warp_affine_u8_bilinear_c1`], for 4 interleaved channels.
///
/// # Safety
///
/// As [`warp_affine_u8_bilinear_c1`], with 4 bytes per pixel.
#[kernel]
pub unsafe fn warp_affine_u8_bilinear_c4(
    src: *const u8,
    dst: *mut u8,
    m0: f32,
    m1: f32,
    m2: f32,
    m3: f32,
    m4: f32,
    m5: f32,
    dsx_q: i32,
    dsy_q: i32,
    src_w: i32,
    src_h: i32,
    dst_w: u32,
    dst_h: u32,
) {
    let (m, step) = ([m0, m1, m2, m3, m4, m5], (dsx_q, dsy_q));
    // SAFETY: this kernel's contract.
    unsafe { warp_affine_bilinear::<4>(src, dst, m, step, (src_w, src_h), (dst_w, dst_h)) }
}
