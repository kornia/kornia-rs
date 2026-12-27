//! Elementwise image enhancement kernels.

use cuda_device::{kernel, thread};

/// Add a brightness offset to each channel value, optionally clipping to [0, 1].
///
/// # Safety
///
/// The launcher supplies disjoint, aligned buffers of at least `n` floats.
/// Each thread writes only its own element.
#[kernel]
pub unsafe fn adjust_brightness_f32(
    src: *const f32,
    dst: *mut f32,
    n: u32,
    factor: f32,
    clip: u32,
) {
    let i = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
    if i >= n {
        return;
    }
    // SAFETY: i is in bounds for both buffers and unique to this thread.
    unsafe {
        let value = *src.add(i as usize) + factor;
        // Match enhance::adjust_brightness: ordered comparisons preserve NaN and -0.0.
        *dst.add(i as usize) = if clip != 0 && value < 0.0 {
            0.0
        } else if clip != 0 && value > 1.0 {
            1.0
        } else {
            value
        };
    }
}
