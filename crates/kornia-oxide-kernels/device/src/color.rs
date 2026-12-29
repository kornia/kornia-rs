//! Color-conversion kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/color/`.

use cuda_device::{kernel, thread};

// Mirror color/sepia.rs::Q and sepia_u8_scalar's round-half-up bias.
// Input and output pack R, G, B into the low three bytes, least significant first.
#[inline(always)]
fn sepia_q8(rgb: u32) -> u32 {
    const RED: [u32; 3] = [101, 197, 48];
    const GREEN: [u32; 3] = [89, 176, 43];
    const BLUE: [u32; 3] = [70, 137, 34];
    const ROUND_Q8: u32 = 1 << 7;

    let r = rgb & 255;
    let g = (rgb >> 8) & 255;
    let b = (rgb >> 16) & 255;
    let channel = |[wr, wg, wb]: [u32; 3]| ((wr * r + wg * g + wb * b + ROUND_Q8) >> 8).min(255);
    channel(RED) | (channel(GREEN) << 8) | (channel(BLUE) << 16)
}

/// Apply the Q8 sepia matrix to four interleaved RGB8 pixels per thread.
///
/// # Arguments
///
/// * `src` - Device pointer to the interleaved RGB8 input.
/// * `dst` - Device pointer to the interleaved RGB8 sepia output.
/// * `npixels` - Total number of pixels to process.
///
/// # Returns
///
/// Writes the result to `dst` and returns no value.
///
/// # Errors
///
/// The kernel reports no errors directly. The host launcher validates the buffers.
///
/// # Safety
///
/// `launch_map` checks that both pointers are word-aligned, each buffer spans
/// at least `3 * npixels` bytes and that byte count fits in a `u32`.
#[kernel]
pub unsafe fn sepia_from_rgb_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    let quad = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    let first = quad * 4;
    if first >= npixels {
        return;
    }

    // SAFETY: a full group spans exactly three aligned words. The last
    // partial group accesses only the three bytes of each remaining pixel.
    unsafe {
        if npixels - first >= 4 {
            let input = src.cast::<u32>().add((quad * 3) as usize);
            let output = dst.cast::<u32>().add((quad * 3) as usize);
            let a = *input;
            let b = *input.add(1);
            let c = *input.add(2);

            // Pixels 1 and 2 straddle word boundaries in the 12-byte group.
            let p0 = sepia_q8(a);
            let p1 = sepia_q8((a >> 24) | (b << 8));
            let p2 = sepia_q8((b >> 16) | (c << 16));
            let p3 = sepia_q8(c >> 8);
            *output = p0 | (p1 << 24);
            *output.add(1) = (p1 >> 8) | (p2 << 16);
            *output.add(2) = (p2 >> 16) | (p3 << 8);
        } else {
            for i in first..npixels {
                let offset = (3 * i) as usize;
                let r = *src.add(offset) as u32;
                let g = *src.add(offset + 1) as u32;
                let b = *src.add(offset + 2) as u32;
                let pixel = sepia_q8(r | (g << 8) | (b << 16));
                *dst.add(offset) = pixel as u8;
                *dst.add(offset + 1) = (pixel >> 8) as u8;
                *dst.add(offset + 2) = (pixel >> 16) as u8;
            }
        }
    }
}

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

/// RGB8 -> BGR8 (swap R and B), 4 px/thread: three u32 loads, three u32
/// stores; the final partial quad falls back to bytes.
///
/// # Safety
///
/// `src` and `dst` each hold `3 * npixels` bytes, both 4-byte aligned
/// (cudarc allocations are 256-byte aligned), and `3 * npixels <= u32::MAX`.
/// `launch_map` checks the lengths and the range.
#[kernel]
pub unsafe fn bgr_from_rgb_u8(src: *const u8, dst: *mut u8, npixels: u32) {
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
            let (r0, g0, b0, r1) = (w0 & 0xFF, (w0 >> 8) & 0xFF, (w0 >> 16) & 0xFF, w0 >> 24);
            let (g1, b1, r2, g2) = (w1 & 0xFF, (w1 >> 8) & 0xFF, (w1 >> 16) & 0xFF, w1 >> 24);
            let (b2, r3, g3, b3) = (w2 & 0xFF, (w2 >> 8) & 0xFF, (w2 >> 16) & 0xFF, w2 >> 24);
            // o0 = b0 g0 r0 b1 | o1 = g1 r1 b2 g2 | o2 = r2 b3 g3 r3
            let d32 = dst as *mut u32;
            *d32.add((q * 3) as usize) = b0 | (g0 << 8) | (r0 << 16) | (b1 << 24);
            *d32.add((q * 3 + 1) as usize) = g1 | (r1 << 8) | (b2 << 16) | (g2 << 24);
            *d32.add((q * 3 + 2) as usize) = r2 | (b3 << 8) | (g3 << 16) | (r3 << 24);
        } else {
            for i in p..npixels {
                let s = (i * 3) as usize;
                let r = *src.add(s);
                let g = *src.add(s + 1);
                let bl = *src.add(s + 2);
                *dst.add(s) = bl;
                *dst.add(s + 1) = g;
                *dst.add(s + 2) = r;
            }
        }
    }
}

/// Gray8 -> RGB8 through a 256-entry colormap LUT, 4 px/thread: one u32 load
/// (4 indices), four LUT words, three u32 stores (12 RGB bytes); the final
/// partial quad falls back to bytes. When `src` or `dst` is not 4-byte aligned
/// (a DLPack slice at an odd offset), every thread goes byte by byte over 4
/// pixels one block stride apart.
///
/// `lut` holds 256 words packed `0x00BBGGRR`, built on the host from the CPU
/// path's tables (`device_lut` in `crates/kornia-imgproc/src/cuda/color/misc.rs`).
///
/// # Safety
///
/// `src` holds `npixels` bytes and `dst` `3 * npixels`; `lut` holds 256 `u32`
/// words; `dst` overlaps neither input; `3 * npixels <= u32::MAX`; the 1-D
/// grid has at least `npixels.div_ceil(4)` and fewer than 2^30 threads.
/// `launch_apply_colormap_u8` checks the lengths and the range, sizes the grid
/// and uploads the LUT.
#[kernel]
pub unsafe fn apply_colormap_u8(src: *const u8, lut: *const u32, dst: *mut u8, npixels: u32) {
    let (dim, t) = (thread::blockDim_x(), thread::threadIdx_x());
    let block = thread::blockIdx_x() * dim;
    let q = block + t;
    let p = q * 4;
    let aligned = (src as usize | dst as usize) % 4 == 0;
    if aligned && p + 4 <= npixels {
        // SAFETY: `src` is 4-byte aligned and word `q` holds pixels `p..p + 4`,
        // all below `npixels`.
        let idx = unsafe { *(src as *const u32).add(q as usize) };
        // SAFETY: a byte indexes at most word 255 of the 256-word `lut`; the same
        // holds for the next three loads.
        let w0 = unsafe { *lut.add((idx & 0xFF) as usize) };
        // SAFETY: as above.
        let w1 = unsafe { *lut.add(((idx >> 8) & 0xFF) as usize) };
        // SAFETY: as above.
        let w2 = unsafe { *lut.add(((idx >> 16) & 0xFF) as usize) };
        // SAFETY: as above.
        let w3 = unsafe { *lut.add((idx >> 24) as usize) };
        // dst = r0 g0 b0 r1 | g1 b1 r2 g2 | b2 r3 g3 b3
        let d32 = dst as *mut u32;
        // SAFETY: `dst` is 4-byte aligned and words `3q..3q + 3` hold the 12 RGB
        // bytes of pixels `p..p + 4`, within `3 * npixels`.
        unsafe { *d32.add((q * 3) as usize) = (w0 & 0x00FF_FFFF) | (w1 << 24) };
        // SAFETY: as above.
        unsafe { *d32.add((q * 3 + 1) as usize) = ((w1 >> 8) & 0xFFFF) | (w2 << 16) };
        // SAFETY: as above.
        unsafe { *d32.add((q * 3 + 2) as usize) = ((w2 >> 16) & 0xFF) | (w3 << 8) };
    } else {
        // The final partial quad, or, unaligned, pixels one block stride
        // apart: in each step a block's threads read consecutive pixels (four
        // in a row per thread were over 3x slower at 4K). Each is loaded
        // before it is stored, as in the `gray_from_rgb_u8` tail; `dst`
        // overlaps no input, so a store cannot change a later load.
        let (first, stride) = if aligned {
            (p, 1)
        } else {
            (block * 4 + t, dim)
        };
        for k in 0..4 {
            let i = first + k * stride;
            if i >= npixels {
                return;
            }
            // SAFETY: `i < npixels`, the length of `src`.
            let s = unsafe { *src.add(i as usize) };
            // SAFETY: a byte indexes at most word 255 of the 256-word `lut`.
            let w = unsafe { *lut.add(s as usize) };
            let d = (i * 3) as usize;
            // SAFETY: `i < npixels`, so `d + 2 < 3 * npixels`, the length of `dst`.
            unsafe { *dst.add(d) = w as u8 };
            // SAFETY: as above.
            unsafe { *dst.add(d + 1) = (w >> 8) as u8 };
            // SAFETY: as above.
            unsafe { *dst.add(d + 2) = (w >> 16) as u8 };
        }
    }
}

/// Shared body of the two alpha strips: four loads, then three stores, for the
/// 4 pixels of a thread. `SWAP` reads BGRA instead of RGBA.
///
/// # Safety
///
/// As [`rgb_from_rgba_u8`].
#[inline(always)]
unsafe fn strip_alpha_u8<const SWAP: bool>(src: *const u8, dst: *mut u8, npixels: u32) {
    let (dim, t) = (thread::blockDim_x(), thread::threadIdx_x());
    let block = thread::blockIdx_x() * dim;
    let q = block + t;
    let p = q * 4;
    let aligned = (src as usize | dst as usize) % 4 == 0;
    if aligned && p + 4 <= npixels {
        // SAFETY: `src` is 4-byte aligned and pixel `p` is word `p`; `p..p + 4`
        // are below `npixels`, so the four words lie within `4 * npixels` bytes.
        let s32 = unsafe { (src as *const u32).add(p as usize) };
        // SAFETY: word 0 of the four above.
        let w0 = unsafe { *s32 };
        // SAFETY: word 1 of the four above.
        let w1 = unsafe { *s32.add(1) };
        // SAFETY: word 2 of the four above.
        let w2 = unsafe { *s32.add(2) };
        // SAFETY: word 3 of the four above.
        let w3 = unsafe { *s32.add(3) };
        // R, G, B in the low three bytes; the top byte is dropped below.
        let rgb = |w: u32| if SWAP { w.swap_bytes() >> 8 } else { w };
        let (w0, w1, w2, w3) = (rgb(w0), rgb(w1), rgb(w2), rgb(w3));
        // dst = r0 g0 b0 r1 | g1 b1 r2 g2 | b2 r3 g3 b3
        // SAFETY: `dst` is 4-byte aligned and words `3q..3q + 3` hold the 12 RGB
        // bytes of pixels `p..p + 4`, within `3 * npixels`.
        let d32 = unsafe { (dst as *mut u32).add((q * 3) as usize) };
        // SAFETY: word 0 of the three above.
        unsafe { *d32 = (w0 & 0x00FF_FFFF) | (w1 << 24) };
        // SAFETY: word 1 of the three above.
        unsafe { *d32.add(1) = ((w1 >> 8) & 0xFFFF) | (w2 << 16) };
        // SAFETY: word 2 of the three above.
        unsafe { *d32.add(2) = ((w2 >> 16) & 0xFF) | (w3 << 8) };
    } else {
        // The final partial quad, or, unaligned, pixels one block stride apart,
        // as in `apply_colormap_u8`. No early return on `q`: unaligned, a
        // thread past the last quad still owns pixels.
        let (first, stride) = if aligned {
            (p, 1)
        } else {
            (block * 4 + t, dim)
        };
        let (ri, bi) = if SWAP { (2, 0) } else { (0, 2) };
        for k in 0..4 {
            let i = first + k * stride;
            if i >= npixels {
                return;
            }
            // SAFETY: `i < npixels`, so bytes `4i..4i + 3` are within `4 * npixels`.
            let s = unsafe { src.add((i * 4) as usize) };
            // SAFETY: `ri <= 2`, a byte of pixel `i`.
            let r = unsafe { *s.add(ri) };
            // SAFETY: byte 1 of pixel `i`.
            let g = unsafe { *s.add(1) };
            // SAFETY: `bi <= 2`, a byte of pixel `i`.
            let b = unsafe { *s.add(bi) };
            // SAFETY: `i < npixels`, so bytes `3i..3i + 3` are within `3 * npixels`.
            let d = unsafe { dst.add((i * 3) as usize) };
            // SAFETY: byte 0 of the three above.
            unsafe { *d = r };
            // SAFETY: byte 1 of the three above.
            unsafe { *d.add(1) = g };
            // SAFETY: byte 2 of the three above.
            unsafe { *d.add(2) = b };
        }
    }
}

/// RGBA8 -> RGB8 (drop alpha), 4 px/thread: four u32 loads, three u32 stores;
/// the final partial quad falls back to bytes. When `src` or `dst` is not
/// 4-byte aligned (a DLPack slice at an odd offset), every thread goes byte by
/// byte over 4 pixels one block stride apart.
///
/// # Safety
///
/// `src` holds `4 * npixels` bytes and `dst` `3 * npixels`; `dst` does not
/// overlap `src`; `4 * npixels <= u32::MAX`; the launch is 1-D, in blocks of
/// 256 threads, with `npixels.div_ceil(4)` threads rounded up to whole blocks.
/// `launch_rgb_from_rgba_u8` checks the lengths and the range and sizes the grid.
#[kernel]
pub unsafe fn rgb_from_rgba_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    // SAFETY: the caller upholds this kernel's contract, which is the helper's.
    unsafe { strip_alpha_u8::<false>(src, dst, npixels) }
}

/// BGRA8 -> RGB8 (drop alpha, swap R and B); otherwise as [`rgb_from_rgba_u8`].
///
/// # Safety
///
/// As [`rgb_from_rgba_u8`].
#[kernel]
pub unsafe fn rgb_from_bgra_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    // SAFETY: the caller upholds this kernel's contract, which is the helper's.
    unsafe { strip_alpha_u8::<true>(src, dst, npixels) }
}

/// Appends an opaque alpha to the 4 pixels of this thread. `SWAP` writes BGRA
/// instead of RGBA.
///
/// # Safety
///
/// As [`rgba_from_rgb_u8`].
#[inline(always)]
unsafe fn append_alpha_u8<const SWAP: bool>(src: *const u8, dst: *mut u8, npixels: u32) {
    // The output word of a pixel whose R, G, B are the low three bytes of `rgb`;
    // the alpha overwrites whatever its top byte holds.
    let with_alpha = |rgb: u32| {
        let color = if SWAP { rgb.swap_bytes() >> 8 } else { rgb };
        color | 0xFF00_0000
    };

    let (dim, t) = (thread::blockDim_x(), thread::threadIdx_x());
    let block = thread::blockIdx_x() * dim;
    let quad = block + t;
    let p = quad * 4;
    let aligned = (src as usize | dst as usize) % 4 == 0;
    if aligned && p + 4 <= npixels {
        // SAFETY: `src` is 4-byte aligned and its words `3 * quad..3 * quad + 3`
        // are the 12 RGB bytes of pixels `p..p + 4`, all below `npixels`.
        let s32 = unsafe { src.cast::<u32>().add((quad * 3) as usize) };
        // SAFETY: word 0 of those three.
        let w0 = unsafe { *s32 };
        // SAFETY: word 1 of those three.
        let w1 = unsafe { *s32.add(1) };
        // SAFETY: word 2 of those three.
        let w2 = unsafe { *s32.add(2) };
        // w0 = r0 g0 b0 r1 | w1 = g1 b1 r2 g2 | w2 = b2 r3 g3 b3
        let o0 = with_alpha(w0);
        let o1 = with_alpha((w0 >> 24) | (w1 << 8));
        let o2 = with_alpha((w1 >> 16) | (w2 << 16));
        let o3 = with_alpha(w2 >> 8);
        // SAFETY: `dst` is 4-byte aligned and holds one word per pixel, so words
        // `p..p + 4` are within its `npixels` words.
        let d32 = unsafe { dst.cast::<u32>().add(p as usize) };
        // SAFETY: word 0 of those four.
        unsafe { *d32 = o0 };
        // SAFETY: word 1 of those four.
        unsafe { *d32.add(1) = o1 };
        // SAFETY: word 2 of those four.
        unsafe { *d32.add(2) = o2 };
        // SAFETY: word 3 of those four.
        unsafe { *d32.add(3) = o3 };
    } else {
        // The last partial quad or, unaligned, 4 pixels one block stride apart,
        // as in `apply_colormap_u8`. There, a thread past the last quad can
        // still own a pixel, so only `i` ends the loop.
        let (first, stride) = if aligned {
            (p, 1)
        } else {
            (block * 4 + t, dim)
        };
        for k in 0..4 {
            let i = first + k * stride;
            if i >= npixels {
                return;
            }
            // SAFETY: `i < npixels`, so bytes `3i..3i + 3` are within `src`.
            let s = unsafe { src.add((i * 3) as usize) };
            // SAFETY: byte 0 of those three.
            let r = unsafe { *s } as u32;
            // SAFETY: byte 1 of those three.
            let g = unsafe { *s.add(1) } as u32;
            // SAFETY: byte 2 of those three.
            let b = unsafe { *s.add(2) } as u32;
            let out = with_alpha(r | (g << 8) | (b << 16));
            // SAFETY: `i < npixels`, so bytes `4i..4i + 4` are within `dst`.
            let d = unsafe { dst.add((i * 4) as usize) };
            // SAFETY: byte 0 of those four.
            unsafe { *d = out as u8 };
            // SAFETY: byte 1 of those four.
            unsafe { *d.add(1) = (out >> 8) as u8 };
            // SAFETY: byte 2 of those four.
            unsafe { *d.add(2) = (out >> 16) as u8 };
            // SAFETY: byte 3 of those four.
            unsafe { *d.add(3) = (out >> 24) as u8 };
        }
    }
}

/// RGB8 -> RGBA8 with alpha 255, 4 px/thread: three u32 loads (12 RGB bytes),
/// four u32 stores; the final partial quad falls back to bytes. When `src` or
/// `dst` is not 4-byte aligned (a DLPack slice at an odd offset), every thread
/// goes byte by byte over 4 pixels one block stride apart.
///
/// # Safety
///
/// `src` holds `3 * npixels` bytes and `dst` `4 * npixels`; the two do not
/// overlap; `4 * npixels <= u32::MAX`; the launch is 1-D over
/// `npixels.div_ceil(4)` threads, rounded up to whole blocks. `launch_map`
/// checks the lengths and the range and sizes the grid.
#[kernel]
pub unsafe fn rgba_from_rgb_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    // SAFETY: this kernel's contract is the helper's.
    unsafe { append_alpha_u8::<false>(src, dst, npixels) }
}

/// RGB8 -> BGRA8 with alpha 255 (swaps R and B); otherwise as
/// [`rgba_from_rgb_u8`].
///
/// # Safety
///
/// As [`rgba_from_rgb_u8`].
#[kernel]
pub unsafe fn bgra_from_rgb_u8(src: *const u8, dst: *mut u8, npixels: u32) {
    // SAFETY: this kernel's contract is the helper's.
    unsafe { append_alpha_u8::<true>(src, dst, npixels) }
}
