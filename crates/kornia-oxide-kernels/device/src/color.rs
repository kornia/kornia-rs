//! Color-conversion kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/color/`.

use cuda_device::{kernel, thread};

use crate::tsdf_core::unpack_rgb;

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
            let [r, g, b] = unpack_rgb(unsafe { *lut.add(s as usize) });
            let d = (i * 3) as usize;
            // SAFETY: `i < npixels`, so `d + 2 < 3 * npixels`, the length of `dst`.
            unsafe { *dst.add(d) = r };
            // SAFETY: as above.
            unsafe { *dst.add(d + 1) = g };
            // SAFETY: as above.
            unsafe { *dst.add(d + 2) = b };
        }
    }
}
