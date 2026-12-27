//! Flip kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/flip.rs`.

use cuda_device::{kernel, thread};

/// Mirror each row of `width` units: `dst[x] = map(src[width - 1 - x])`. A unit
/// is one pixel, or 4 adjacent pixels whose order `map` reverses.
///
/// Each thread writes `N` units one block stride apart, so a block's threads
/// touch consecutive units (as in `apply_colormap_u8`).
///
/// # Safety
///
/// `src` and `dst` each hold `width * height` units, are aligned for `P` and do
/// not overlap; `N` is 1 to 4; `width <= i32::MAX`; the 2-D grid has
/// `width.div_ceil(N)` x `height` threads, rounded up to whole blocks.
#[inline(always)]
unsafe fn mirror_rows<P: Copy, const N: u32>(
    src: *const P,
    dst: *mut P,
    width: u32,
    height: u32,
    map: impl Fn(P) -> P,
) {
    let dim = thread::blockDim_x();
    let x = thread::blockIdx_x() * dim * N + thread::threadIdx_x();
    let y = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
    if x >= width || y >= height {
        return;
    }
    let row = y as usize * width as usize;
    // SAFETY: `x < width` and `y < height`, so the mirrored unit is in row `y`.
    let s = unsafe { src.add(row + (width - 1 - x) as usize) };
    // SAFETY: as above, for unit `x`.
    let d = unsafe { dst.add(row + x as usize) };
    // From the thread's first unit to its unit `k`. Past the end of the row this
    // is 0, which copies the first unit again and saves a branch.
    let step = |k: u32| {
        if k < N && x + k * dim < width {
            (k * dim) as usize
        } else {
            0
        }
    };
    // SAFETY: `x + step(k) < width`, so the mirrored unit is in row `y`.
    let load = |k: u32| unsafe { *s.sub(step(k)) };
    // SAFETY: as above, for unit `x + step(k)`.
    let store = |k: u32, unit: P| unsafe { *d.add(step(k)) = map(unit) };
    // All loads before the first store.
    let (p0, p1, p2, p3) = (load(0), load(1), load(2), load(3));
    store(0, p0);
    store(1, p1);
    store(2, p2);
    store(3, p3);
}

/// True if both buffers can be accessed in whole `u32` words.
#[inline(always)]
fn word_aligned(src: *const u8, dst: *mut u8) -> bool {
    (src as usize | dst as usize) % 4 == 0
}

/// Reverse 4 RGB pixels: `r0 g0 b0 r1 | g1 b1 r2 g2 | b2 r3 g3 b3` becomes
/// `r3 g3 b3 r2 | g2 b2 r1 g1 | b1 r0 g0 b0`.
#[inline(always)]
fn reverse_rgb_quad([a, b, c]: [u32; 3]) -> [u32; 3] {
    [
        (c >> 8) | ((b >> 16) << 24),
        (b >> 24) | ((c & 0xFF) << 8) | ((a >> 24) << 16) | (b << 24),
        ((b >> 8) & 0xFF) | (a << 8),
    ]
}

/// Mirror each row of a 1-channel u8 image, 4 px/thread: one word when both
/// buffers are 4-byte aligned and `width` is a multiple of 4 (every row then
/// starts on a word), else 4 bytes.
///
/// # Safety
///
/// `src` and `dst` each hold `width * height` pixels and do not overlap;
/// `width <= i32::MAX`; the 2-D grid has `width.div_ceil(4)` x `height` threads,
/// rounded up to whole blocks. `launch_horizontal_flip_u8` checks the lengths
/// and the width and sizes the grid.
#[kernel]
pub unsafe fn horizontal_flip_u8_c1(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    if word_aligned(src, dst) && width % 4 == 0 {
        let (src, dst) = (src as *const u32, dst as *mut u32);
        // SAFETY: this kernel's contract, in aligned units of 4 pixels.
        unsafe { mirror_rows::<_, 1>(src, dst, width / 4, height, u32::swap_bytes) }
    } else {
        // SAFETY: this kernel's contract, in units of one pixel.
        unsafe { mirror_rows::<_, 4>(src, dst, width, height, |p| p) }
    }
}

/// Mirror each row of an interleaved 3-channel u8 image, 4 px/thread: three
/// words under the conditions of [`horizontal_flip_u8_c1`], else 12 bytes.
///
/// # Safety
///
/// As [`horizontal_flip_u8_c1`], with 3 bytes per pixel.
#[kernel]
pub unsafe fn horizontal_flip_u8_c3(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    if word_aligned(src, dst) && width % 4 == 0 {
        let (src, dst) = (src as *const [u32; 3], dst as *mut [u32; 3]);
        // SAFETY: this kernel's contract, in aligned units of 4 pixels.
        unsafe { mirror_rows::<_, 1>(src, dst, width / 4, height, reverse_rgb_quad) }
    } else {
        let (src, dst) = (src as *const [u8; 3], dst as *mut [u8; 3]);
        // SAFETY: this kernel's contract, in units of one pixel.
        unsafe { mirror_rows::<_, 4>(src, dst, width, height, |p| p) }
    }
}

/// Mirror each row of an interleaved 4-channel u8 image, 4 px/thread: one word
/// per pixel when both buffers are 4-byte aligned, else 4 bytes.
///
/// # Safety
///
/// As [`horizontal_flip_u8_c1`], with 4 bytes per pixel.
#[kernel]
pub unsafe fn horizontal_flip_u8_c4(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    if word_aligned(src, dst) {
        let (src, dst) = (src as *const u32, dst as *mut u32);
        // SAFETY: this kernel's contract, with one aligned word per pixel.
        unsafe { mirror_rows::<_, 4>(src, dst, width, height, |p| p) }
    } else {
        let (src, dst) = (src as *const [u8; 4], dst as *mut [u8; 4]);
        // SAFETY: this kernel's contract, in units of one pixel.
        unsafe { mirror_rows::<_, 4>(src, dst, width, height, |p| p) }
    }
}
