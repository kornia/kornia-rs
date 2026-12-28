//! Flip kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/flip.rs`.

use cuda_device::{kernel, thread};

/// The two values of `MIRROR` in [`flip_units`].
const HORIZONTAL: bool = true;
const VERTICAL: bool = false;

/// Flip an image of `width` x `height` units: `dst[y][x]` is
/// `map(src[y][width - 1 - x])` if `MIRROR`, else `map(src[height - 1 - y][x])`.
/// A unit is one pixel, or 4 adjacent pixels whose order `map` reverses; for a
/// vertical flip, which keeps the order within a row, it is 1, 2 or 4 bytes.
///
/// Each thread writes `N` units one block stride apart, so a block's threads
/// touch consecutive units (as in `apply_colormap_u8`).
///
/// # Safety
///
/// `src` and `dst` each hold `width * height` units, are aligned for `P` and do
/// not overlap; `N` is 1 to 8; `width <= i32::MAX`; the 2-D grid has
/// `width.div_ceil(N)` x `height` threads, rounded up to whole blocks.
#[inline(always)]
unsafe fn flip_units<P: Copy, const N: usize, const MIRROR: bool>(
    src: *const P,
    dst: *mut P,
    width: u32,
    height: u32,
    map: impl Fn(P) -> P,
) {
    let dim = thread::blockDim_x();
    let x = thread::blockIdx_x() * dim * N as u32 + thread::threadIdx_x();
    let y = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
    if x >= width || y >= height {
        return;
    }
    let row = y as usize * width as usize;
    let s = if MIRROR {
        // SAFETY: `x < width` and `y < height`, so the mirrored unit is in row `y`.
        unsafe { src.add(row + (width - 1 - x) as usize) }
    } else {
        // SAFETY: as above, so row `height - 1 - y` has a unit `x`.
        unsafe { src.add((height - 1 - y) as usize * width as usize + x as usize) }
    };
    // SAFETY: as above, for unit `x` of row `y`.
    let d = unsafe { dst.add(row + x as usize) };
    // From the thread's first unit to its unit `k`. Past the end of the row this
    // is 0, which copies the first unit again and saves a branch.
    let step = |k: usize| {
        let offset = k as u32 * dim;
        if x + offset < width {
            offset as usize
        } else {
            0
        }
    };
    let load = |k: usize| {
        if MIRROR {
            // SAFETY: `x + step(k) < width`, so the mirrored unit is in the row of `s`.
            unsafe { *s.sub(step(k)) }
        } else {
            // SAFETY: as above, for unit `x + step(k)`.
            unsafe { *s.add(step(k)) }
        }
    };
    // SAFETY: as above, for unit `x + step(k)` of row `y`.
    let store = |k: usize, unit: P| unsafe { *d.add(step(k)) = unit };
    // All loads before the first store.
    let units: [P; N] = core::array::from_fn(load).map(map);
    for k in 0..N {
        store(k, units[k]);
    }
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

/// Mirror each row of a 1-channel u8 image, 8 px/thread: two words when both
/// buffers are 4-byte aligned and `width` is a multiple of 4 (every row then
/// starts on a word), else 8 bytes.
///
/// # Safety
///
/// `src` and `dst` each hold `width * height` pixels and do not overlap;
/// `width <= i32::MAX`; the 2-D grid has `width.div_ceil(8)` x `height` threads,
/// rounded up to whole blocks. `launch_flip_u8` checks the lengths and the width
/// and sizes the grid.
#[kernel]
pub unsafe fn horizontal_flip_u8_c1(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    if word_aligned(src, dst) && width % 4 == 0 {
        let (src, dst) = (src as *const u32, dst as *mut u32);
        // SAFETY: this kernel's contract, in aligned units of 4 pixels.
        unsafe { flip_units::<_, 2, HORIZONTAL>(src, dst, width / 4, height, u32::swap_bytes) }
    } else {
        // SAFETY: this kernel's contract, in units of one pixel.
        unsafe { flip_units::<_, 8, HORIZONTAL>(src, dst, width, height, |p| p) }
    }
}

/// Mirror each row of an interleaved 3-channel u8 image, 4 px/thread: three
/// words under the conditions of [`horizontal_flip_u8_c1`], else 12 bytes.
///
/// # Safety
///
/// As [`horizontal_flip_u8_c1`], with 3 bytes per pixel and a grid of
/// `width.div_ceil(4)` x `height` threads.
#[kernel]
pub unsafe fn horizontal_flip_u8_c3(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    if word_aligned(src, dst) && width % 4 == 0 {
        let (src, dst) = (src as *const [u32; 3], dst as *mut [u32; 3]);
        // SAFETY: this kernel's contract, in aligned units of 4 pixels.
        unsafe { flip_units::<_, 1, HORIZONTAL>(src, dst, width / 4, height, reverse_rgb_quad) }
    } else {
        let (src, dst) = (src as *const [u8; 3], dst as *mut [u8; 3]);
        // SAFETY: this kernel's contract, in units of one pixel.
        unsafe { flip_units::<_, 4, HORIZONTAL>(src, dst, width, height, |p| p) }
    }
}

/// Mirror each row of an interleaved 4-channel u8 image, 4 px/thread: one word
/// per pixel when both buffers are 4-byte aligned, else 4 bytes.
///
/// # Safety
///
/// As [`horizontal_flip_u8_c3`], with 4 bytes per pixel.
#[kernel]
pub unsafe fn horizontal_flip_u8_c4(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    if word_aligned(src, dst) {
        let (src, dst) = (src as *const u32, dst as *mut u32);
        // SAFETY: this kernel's contract, with one aligned word per pixel.
        unsafe { flip_units::<_, 4, HORIZONTAL>(src, dst, width, height, |p| p) }
    } else {
        let (src, dst) = (src as *const [u8; 4], dst as *mut [u8; 4]);
        // SAFETY: this kernel's contract, in units of one pixel.
        unsafe { flip_units::<_, 4, HORIZONTAL>(src, dst, width, height, |p| p) }
    }
}

/// Reverse the order of the rows of a u8 image, 8 bytes/thread: 2 words when both
/// buffers and `row_bytes` are multiples of 4 (every row then starts on a word),
/// else 4 half-words if they are even, else 8 bytes.
///
/// With both buffers on a word and another row length, the two rows that change
/// places in an image of even height never start at the same offset from a word,
/// so none could be copied in words.
///
/// # Safety
///
/// `src` and `dst` each hold `row_bytes * height` bytes and do not overlap;
/// `row_bytes <= i32::MAX`; the 2-D grid has `row_bytes.div_ceil(8)` x `height`
/// threads, rounded up to whole blocks. `launch_flip_u8` checks the lengths and
/// the width and sizes the grid.
#[kernel]
pub unsafe fn vertical_flip_u8(src: *const u8, dst: *mut u8, row_bytes: u32, height: u32) {
    let align = src as usize | dst as usize | row_bytes as usize;
    if align % 4 == 0 {
        let (src, dst) = (src as *const u32, dst as *mut u32);
        // SAFETY: this kernel's contract, in aligned units of 4 bytes.
        unsafe { flip_units::<_, 2, VERTICAL>(src, dst, row_bytes / 4, height, |p| p) }
    } else if align % 2 == 0 {
        let (src, dst) = (src as *const u16, dst as *mut u16);
        // SAFETY: this kernel's contract, in aligned units of 2 bytes.
        unsafe { flip_units::<_, 4, VERTICAL>(src, dst, row_bytes / 2, height, |p| p) }
    } else {
        // SAFETY: this kernel's contract, in units of one byte.
        unsafe { flip_units::<_, 8, VERTICAL>(src, dst, row_bytes, height, |p| p) }
    }
}
