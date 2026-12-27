//! Warp kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/warp/`.

use cuda_device::{kernel, ptx_asm, thread};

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
    let t = truncate(v);
    let up = (v - t as f32 >= 0.5) as u32;
    // The first `min` keeps the sum from overflowing for a saturated `t`.
    (t.min(len - 1) + up).min(len - 1)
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
