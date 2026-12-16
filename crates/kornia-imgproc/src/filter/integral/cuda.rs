use cudarc::driver::{CudaContext, CudaStream};
use kornia_image::{Image, ImageError};
use kornia_tensor::CudaKernel;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::color::kernel_common::check_size;
use crate::cuda::dispatch::{device_slices, dims_u32, untyped_device_err};
use crate::cuda::try_compile_with_l1;

static INTEGRAL_H_SRC: &str = r#"
extern "C" __global__ void integral_h_u8(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst,
    unsigned int w,
    unsigned int h,
    unsigned int c
) {
    unsigned int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= h) return;

    if (c == 1) {
        float sum = 0.0f;
        for (unsigned int x = 0; x < w; ++x) {
            sum += (float)src[y * w + x];
            dst[y * w + x] = sum;
        }
    } else if (c == 3) {
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
        for (unsigned int x = 0; x < w; ++x) {
            unsigned int idx = (y * w + x) * 3;
            sum0 += (float)src[idx];
            sum1 += (float)src[idx + 1];
            sum2 += (float)src[idx + 2];
            dst[idx] = sum0;
            dst[idx + 1] = sum1;
            dst[idx + 2] = sum2;
        }
    }
}

extern "C" __global__ void integral_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int w,
    unsigned int h,
    unsigned int c
) {
    unsigned int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= h) return;

    if (c == 1) {
        float sum = 0.0f;
        for (unsigned int x = 0; x < w; ++x) {
            sum += src[y * w + x];
            dst[y * w + x] = sum;
        }
    } else if (c == 3) {
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
        for (unsigned int x = 0; x < w; ++x) {
            unsigned int idx = (y * w + x) * 3;
            sum0 += src[idx];
            sum1 += src[idx + 1];
            sum2 += src[idx + 2];
            dst[idx] = sum0;
            dst[idx + 1] = sum1;
            dst[idx + 2] = sum2;
        }
    }
}
"#;

static INTEGRAL_V_SRC: &str = r#"
extern "C" __global__ void integral_v(
    float* __restrict__ dst,
    unsigned int w,
    unsigned int h,
    unsigned int c
) {
    // 1 thread per element (x, c)
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= w * c) return;

    float sum = dst[x];
    for (unsigned int y = 1; y < h; ++y) {
        unsigned int idx = y * w * c + x;
        sum += dst[idx];
        dst[idx] = sum;
    }
}
"#;

static INTEGRAL_H_U8_KERNEL: OnceLock<Result<CudaKernel, String>> = OnceLock::new();
static INTEGRAL_H_F32_KERNEL: OnceLock<Result<CudaKernel, String>> = OnceLock::new();
static INTEGRAL_V_KERNEL: OnceLock<Result<CudaKernel, String>> = OnceLock::new();

/// Native CUDA implementation for integral image computation with an `f32`
/// table.
///
/// Dispatches internally based on the element type. Supports 1- and 3-channel
/// images only: for other channel counts it returns `Ok(())` and the contents
/// of `dst` are unspecified. For an exact table of a `u8` image use
/// [`integral_image_u8_cuda`].
pub fn integral_image_cuda<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<f32, C>,
    stream: &Arc<CudaStream>,
) -> Result<(), ImageError>
where
    T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits + 'static,
{
    let ctx = stream.context();
    let src_slice = src
        .0
        .as_cudaslice()
        .ok_or(ImageError::Cuda("not cuda".into()))?;
    let dst_slice = dst
        .0
        .as_cudaslice_mut()
        .ok_or(ImageError::Cuda("not cuda".into()))?;
    let w = src.cols() as u32;
    let h = src.rows() as u32;
    let c = C as u32;

    let is_u8 = std::any::type_name::<T>() == "u8";

    let kernel_h = if is_u8 {
        INTEGRAL_H_U8_KERNEL
            .get_or_init(|| try_compile_with_l1(ctx, INTEGRAL_H_SRC, "integral_h_u8"))
            .as_ref()
            .map_err(|e| ImageError::Cuda(e.clone()))?
    } else {
        INTEGRAL_H_F32_KERNEL
            .get_or_init(|| try_compile_with_l1(ctx, INTEGRAL_H_SRC, "integral_h_f32"))
            .as_ref()
            .map_err(|e| ImageError::Cuda(e.clone()))?
    };

    let kernel_v = INTEGRAL_V_KERNEL
        .get_or_init(|| try_compile_with_l1(ctx, INTEGRAL_V_SRC, "integral_v"))
        .as_ref()
        .map_err(|e| ImageError::Cuda(e.clone()))?;

    // Pass 1: Horizontal sum (1 thread per row)
    kernel_h
        .launch_builder(stream)
        .arg(src_slice)
        .arg(&mut *dst_slice)
        .arg(&w)
        .arg(&h)
        .arg(&c)
        .launch_1d(h)
        .map_err(|e| ImageError::Cuda(e.to_string()))?;

    // Pass 2: Vertical sum (1 thread per column * channel)
    kernel_v
        .launch_builder(stream)
        .arg(dst_slice)
        .arg(&w)
        .arg(&h)
        .arg(&c)
        .launch_1d(w * c)
        .map_err(|e| ImageError::Cuda(e.to_string()))?;

    Ok(())
}

// Exact u32 table of a u8 image. Unsigned overflow wraps modulo 2^32 in CUDA C,
// as `u32::wrapping_add` does in the CPU twin (`kernels.rs`,
// `integral_image_two_pass`); both add in the same order per channel, so the
// tables are equal.
static INTEGRAL_U32_SRC: &str = r#"
// One thread per row. Each channel adds left to right, as on the CPU. 1 and 3
// channels walk the row pixel by pixel with one accumulator per channel; any
// other channel count takes one strided sweep of the row per channel (the
// channel count is a runtime argument). Offsets are size_t: an image may have
// more than 2^32 elements.
extern "C" __global__ void integral_h_u8_u32(
    const unsigned char* __restrict__ src,
    unsigned int* __restrict__ dst,
    unsigned int w,
    unsigned int h,
    unsigned int c
) {
    unsigned int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= h) return;

    size_t row = (size_t)y * w * c;
    if (c == 1) {
        unsigned int sum = 0u;
        for (unsigned int x = 0; x < w; ++x) {
            size_t i = row + x;
            sum += (unsigned int)src[i];
            dst[i] = sum;
        }
    } else if (c == 3) {
        unsigned int sum0 = 0u, sum1 = 0u, sum2 = 0u;
        for (unsigned int x = 0; x < w; ++x) {
            size_t i = row + (size_t)x * 3;
            sum0 += (unsigned int)src[i];
            sum1 += (unsigned int)src[i + 1];
            sum2 += (unsigned int)src[i + 2];
            dst[i] = sum0;
            dst[i + 1] = sum1;
            dst[i + 2] = sum2;
        }
    } else {
        for (unsigned int ch = 0; ch < c; ++ch) {
            unsigned int sum = 0u;
            for (unsigned int x = 0; x < w; ++x) {
                size_t i = row + (size_t)x * c + ch;
                sum += (unsigned int)src[i];
                dst[i] = sum;
            }
        }
    }
}

// One thread per element of a row (x, channel), sweeping down the rows.
extern "C" __global__ void integral_v_u32(
    unsigned int* __restrict__ dst,
    unsigned int row_len,
    unsigned int h
) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= row_len) return;

    unsigned int sum = dst[x];
    for (unsigned int y = 1; y < h; ++y) {
        size_t i = (size_t)y * row_len + x;
        sum += dst[i];
        dst[i] = sum;
    }
}
"#;

/// The horizontal and vertical u32 kernels, loaded in one context.
struct IntegralU32Kernels {
    horizontal: CudaKernel,
    vertical: CudaKernel,
}

/// Keyed by device ordinal: a module is loaded into one context and cannot be
/// launched on another device's stream.
type IntegralU32Map = Mutex<HashMap<usize, Arc<IntegralU32Kernels>>>;
static INTEGRAL_U32_KERNELS: OnceLock<IntegralU32Map> = OnceLock::new();

fn integral_u32_kernels(ctx: &Arc<CudaContext>) -> Result<Arc<IntegralU32Kernels>, ImageError> {
    let map = INTEGRAL_U32_KERNELS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = ctx.ordinal();
    let lock_err = |_| ImageError::Cuda("integral kernel cache lock poisoned".into());
    if let Some(k) = map.lock().map_err(lock_err)?.get(&key).cloned() {
        return Ok(k);
    }
    // Compile outside the lock, then insert (a racing compile loses).
    let compiled = CudaKernel::compile_many(
        ctx,
        INTEGRAL_U32_SRC,
        &["integral_h_u8_u32", "integral_v_u32"],
    )
    .map_err(|e| ImageError::Cuda(format!("failed to compile integral u32 kernels: {e}")))?;
    let mut compiled = compiled.into_iter();
    let (Some(horizontal), Some(vertical)) = (compiled.next(), compiled.next()) else {
        return Err(ImageError::Cuda(
            "integral u32 kernels missing from the compiled module".into(),
        ));
    };
    // Neither kernel uses shared memory; give the space to L1.
    let _ = horizontal.prefer_l1_cache();
    let _ = vertical.prefer_l1_cache();
    let kernels = Arc::new(IntegralU32Kernels {
        horizontal,
        vertical,
    });
    Ok(map
        .lock()
        .map_err(lock_err)?
        .entry(key)
        .or_insert(kernels)
        .clone())
}

/// Computes the exact `u32` integral table of a device `u8` image, for any
/// channel count.
///
/// The device twin of [`integral_image_u8`](crate::filter::integral_image_u8):
/// the same inclusive table, accumulated with wrapping `u32` addition, equal
/// to the CPU result element for element. See that function for when the
/// table and the box sums read from it are exact.
///
/// The work is queued on `stream`; synchronize it before reading `dst` on the
/// host. An image with zero width or height returns `Ok(())` without a launch.
///
/// # Arguments
///
/// * `src` - Device-resident `u8` input image.
/// * `dst` - Device-resident `u32` output image of the same dimensions.
/// * `stream` - Stream to launch on.
///
/// # Returns
///
/// `Ok(())` once both kernels are queued.
///
/// # Errors
///
/// - [`ImageError::InvalidImageSize`] if `src` and `dst` dimensions differ;
///   `dst` is not modified.
/// - [`ImageError::Cuda`] if either image is not a typed device image (also
///   when it is empty), if its width or height, or the element count of one
///   row, exceeds `u32::MAX`, or if compiling or launching the kernels fails.
pub fn integral_image_u8_cuda<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u32, C>,
    stream: &Arc<CudaStream>,
) -> Result<(), ImageError> {
    check_size(src, dst)?;
    let (w, h) = dims_u32(src)?;
    let c = u32::try_from(C).map_err(|_| ImageError::Cuda("too many channels".into()))?;
    let (src_slice, dst_slice) = device_slices!(src, dst);
    if w == 0 || h == 0 || c == 0 {
        return Ok(());
    }
    // Elements per row: a 32-bit kernel argument and launch size.
    let row_len = w.checked_mul(c).ok_or_else(|| {
        ImageError::Cuda("integral image row has more than u32::MAX elements".into())
    })?;

    let kernels = integral_u32_kernels(stream.context())?;

    // Pass 1: per-row prefix sum (one thread per row).
    kernels
        .horizontal
        .launch_builder(stream)
        .arg(src_slice)
        .arg(&mut *dst_slice)
        .arg(&w)
        .arg(&h)
        .arg(&c)
        .launch_1d(h)
        .map_err(|e| ImageError::Cuda(e.to_string()))?;

    // Pass 2: per-column prefix sum (one thread per element of a row).
    kernels
        .vertical
        .launch_builder(stream)
        .arg(dst_slice)
        .arg(&row_len)
        .arg(&h)
        .launch_1d(row_len)
        .map_err(|e| ImageError::Cuda(e.to_string()))?;

    Ok(())
}
