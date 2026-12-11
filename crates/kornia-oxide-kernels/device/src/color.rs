//! Color-conversion kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/color/`.

use cuda_device::{kernel, thread};

// OpenCV Q14 BT.601 weights; mirror `RW_Q14`/`GW_Q14`/`BW_Q14`/`Q14_GRAY_HALF`
// in `crates/kornia-imgproc/src/color/gray/kernels.rs`.
const WR: u32 = 4899;
const WG: u32 = 9617;
const WB: u32 = 1868;
const HALF: u32 = 8192;

#[inline(always)]
fn gray_q14(r: u32, g: u32, b: u32) -> u32 {
    (WR * r + WG * g + WB * b + HALF) >> 14
}

/// RGB8 -> Gray8, 4 px/thread: three u32 loads (12 RGB bytes), one u32 store
/// (4 grays); the final partial quad falls back to bytes.
///
/// # Safety
///
/// `src` holds `3 * npixels` bytes and `dst` `npixels`, both 4-byte aligned
/// (cudarc allocations are 256-byte aligned), and `3 * npixels <= u32::MAX`.
/// `launch_map` checks the lengths and the range.
#[kernel]
pub unsafe fn gray_from_rgb_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    let q = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let nquads = (npixels + 3) / 4;
    if q >= nquads {
        return;
    }

    let p = q * 4;
    // SAFETY: `p + 4 <= npixels` bounds the word path and `i < npixels` the
    // byte tail, within the lengths and 4-byte alignment launch_map checks.
    unsafe {
        if p + 4 <= npixels {
            let s32 = src as *const u32;
            let w0 = *s32.add((q * 3) as usize);
            let w1 = *s32.add((q * 3 + 1) as usize);
            let w2 = *s32.add((q * 3 + 2) as usize);
            // w0 = r0 g0 b0 r1 | w1 = g1 b1 r2 g2 | w2 = b2 r3 g3 b3
            let g0 = gray_q14(w0 & 0xFF, (w0 >> 8) & 0xFF, (w0 >> 16) & 0xFF);
            let g1 = gray_q14(w0 >> 24, w1 & 0xFF, (w1 >> 8) & 0xFF);
            let g2 = gray_q14((w1 >> 16) & 0xFF, w1 >> 24, w2 & 0xFF);
            let g3 = gray_q14((w2 >> 8) & 0xFF, (w2 >> 16) & 0xFF, w2 >> 24);
            *(dst as *mut u32).add(q as usize) = g0 | (g1 << 8) | (g2 << 16) | (g3 << 24);
        } else {
            for i in p..npixels {
                let b = (i * 3) as usize;
                let r = *src.add(b) as u32;
                let g = *src.add(b + 1) as u32;
                let bl = *src.add(b + 2) as u32;
                *dst.add(i as usize) = gray_q14(r, g, bl) as u8;
            }
        }
    }
}

// Rows mirror the RGB output rows of `Q` in `crates/kornia-imgproc/src/color/sepia.rs`.
const SEPIA_Q8: [[u32; 3]; 3] = [[101, 197, 48], [89, 176, 43], [70, 137, 34]];
// Mirrors the round-half-up bias in `sepia_u8_scalar` in the same file.
const SEPIA_Q8_HALF: u32 = 128;

/// Apply the CPU sepia coefficients to one RGB8 pixel with Q8 round-half-up
/// arithmetic. Each returned channel is saturated to 255.
#[inline(always)]
fn sepia_q8(r: u32, g: u32, b: u32) -> (u32, u32, u32) {
    let [[rr, rg, rb], [gr, gg, gb], [br, bg, bb]] = SEPIA_Q8;
    (
        ((rr * r + rg * g + rb * b + SEPIA_Q8_HALF) >> 8).min(255),
        ((gr * r + gg * g + gb * b + SEPIA_Q8_HALF) >> 8).min(255),
        ((br * r + bg * g + bb * b + SEPIA_Q8_HALF) >> 8).min(255),
    )
}

/// RGB8 sepia, with three word loads and stores for each four-pixel group.
/// A final partial group uses byte accesses.
///
/// # Safety
///
/// Both pointers must be 4-byte aligned and valid for reads (src) or writes
/// (dst) of `3 * npixels` bytes, with no overlap and `3 * npixels <= u32::MAX`.
#[kernel]
pub unsafe fn sepia_from_rgb_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    let q = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if q >= (npixels + 3) / 4 {
        return;
    }

    let p = q * 4;
    if p + 4 <= npixels {
        let word = (q * 3) as usize;
        // The branch bounds all three words in each caller-aligned buffer.
        let src = src.cast::<u32>();
        // SAFETY: first word of the four-pixel input group.
        let w0 = unsafe { *src.add(word) };
        // SAFETY: second word of the four-pixel input group.
        let w1 = unsafe { *src.add(word + 1) };
        // SAFETY: third word of the four-pixel input group.
        let w2 = unsafe { *src.add(word + 2) };
        // RGB triplets cross the little-endian word boundaries.
        let (r0, g0, b0) = sepia_q8(w0 & 0xFF, (w0 >> 8) & 0xFF, (w0 >> 16) & 0xFF);
        let (r1, g1, b1) = sepia_q8(w0 >> 24, w1 & 0xFF, (w1 >> 8) & 0xFF);
        let (r2, g2, b2) = sepia_q8((w1 >> 16) & 0xFF, w1 >> 24, w2 & 0xFF);
        let (r3, g3, b3) = sepia_q8((w2 >> 8) & 0xFF, (w2 >> 16) & 0xFF, w2 >> 24);
        let dst = dst.cast::<u32>();
        // SAFETY: first word of this thread's disjoint output group.
        unsafe { *dst.add(word) = r0 | (g0 << 8) | (b0 << 16) | (r1 << 24) };
        // SAFETY: second word of this thread's disjoint output group.
        unsafe { *dst.add(word + 1) = g1 | (b1 << 8) | (r2 << 16) | (g2 << 24) };
        // SAFETY: third word of this thread's disjoint output group.
        unsafe { *dst.add(word + 2) = b2 | (r3 << 8) | (g3 << 16) | (b3 << 24) };
    } else {
        for i in p..npixels {
            let byte = (i * 3) as usize;
            // SAFETY: i < npixels bounds the red byte of this input pixel.
            let r = unsafe { *src.add(byte) };
            // SAFETY: i < npixels bounds the green byte of this input pixel.
            let g = unsafe { *src.add(byte + 1) };
            // SAFETY: i < npixels bounds the blue byte of this input pixel.
            let b = unsafe { *src.add(byte + 2) };
            let (r, g, b) = sepia_q8(u32::from(r), u32::from(g), u32::from(b));
            // SAFETY: red byte of this thread's output pixel, within npixels.
            unsafe { *dst.add(byte) = r as u8 };
            // SAFETY: green byte of this thread's output pixel, within npixels.
            unsafe { *dst.add(byte + 1) = g as u8 };
            // SAFETY: blue byte of this thread's output pixel, within npixels.
            unsafe { *dst.add(byte + 2) = b as u8 };
        }
    }
}
