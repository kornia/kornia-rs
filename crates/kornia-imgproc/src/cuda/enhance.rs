//! Flat f32 brightness adjustment with a per-device NVRTC fallback.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::color::{check_len, kernel_cache_err, CudaColorError, KernelCell};
use super::get_kernel_cached;

// Mirror enhance::adjust_brightness and the oxide kernel's comparison order.
const BRIGHTNESS_SRC: &str = r#"
extern "C" __global__ void adjust_brightness_f32(
    const float* src, float* dst, unsigned int n, float factor, unsigned int clip)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value = src[i] + factor;
    if (clip && value < 0.0f) value = 0.0f;
    else if (clip && value > 1.0f) value = 1.0f;
    dst[i] = value;
}
"#;

fn fallback(ctx: &Arc<CudaContext>) -> Result<&'static CudaKernel, CudaColorError> {
    static NVRTC: KernelCell = KernelCell::new();
    get_kernel_cached(
        &NVRTC,
        ctx,
        BRIGHTNESS_SRC,
        oxide::entry::ADJUST_BRIGHTNESS_F32,
    )
    .map_err(kernel_cache_err)
}

/// Enqueue brightness adjustment on the first `n` channel values of `src`.
/// Each value receives `factor` before optional clipping to [0, 1].
///
/// # Errors
///
/// Returns an error for zero or oversized counts, short buffers or a kernel
/// compilation or launch failure.
pub fn launch_adjust_brightness_f32(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    n: usize,
    factor: f32,
    clip: bool,
) -> Result<(), CudaColorError> {
    let entry = oxide::__private::kernel(stream, oxide::entry::ADJUST_BRIGHTNESS_F32);
    launch_with_entry(stream, src, dst, n, factor, clip, entry)
}

fn launch_with_entry(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    n: usize,
    factor: f32,
    clip: bool,
    entry: Result<&CudaKernel, oxide::OxideError>,
) -> Result<(), CudaColorError> {
    if n == 0 {
        return Err(CudaColorError::Cuda(
            "brightness requires at least one value".into(),
        ));
    }
    let count = u32::try_from(n).map_err(|_| CudaColorError::TooManyPixels { npixels: n })?;
    check_len("src", src.len(), n)?;
    check_len("dst", dst.len(), n)?;
    let kernel = match entry {
        Ok(kernel) => kernel,
        Err(_) => fallback(stream.context())?,
    };
    let clip = u32::from(clip);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&count)
        .arg(&factor)
        .arg(&clip)
        .launch_1d(count)?;
    Ok(())
}

#[cfg(test)]
mod tests;
