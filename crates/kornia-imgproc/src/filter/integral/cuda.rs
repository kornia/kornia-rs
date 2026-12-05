use cudarc::driver::{CudaContext, CudaStream};
use kornia_image::{Image, ImageError};
use kornia_tensor::CudaKernel;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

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

// u8 -> u32 summed-area table: integer sums, wrapping modulo 2^32 like the
// CPU path (`kernels::integral_image_u8_to_u32`). Any channel count.
static INTEGRAL_U32_SRC: &str = r#"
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
    for (unsigned int ch = 0; ch < c; ++ch) {
        unsigned int sum = 0u;
        for (unsigned int x = 0; x < w; ++x) {
            size_t idx = row + (size_t)x * c + ch;
            sum += (unsigned int)src[idx];
            dst[idx] = sum;
        }
    }
}

extern "C" __global__ void integral_v_u32(
    unsigned int* __restrict__ dst,
    unsigned int w,
    unsigned int h,
    unsigned int c
) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= w * c) return;
    size_t stride = (size_t)w * c;
    unsigned int sum = dst[x];
    for (unsigned int y = 1; y < h; ++y) {
        size_t idx = (size_t)y * stride + x;
        sum += dst[idx];
        dst[idx] = sum;
    }
}
"#;

/// `(integral_h_u8_u32, integral_v_u32)` per device ordinal, compiled once
/// per device from one source: a module is loaded into one context and cannot
/// be launched on another device's stream.
type U32KernelMap = Mutex<HashMap<usize, Arc<(CudaKernel, CudaKernel)>>>;
static INTEGRAL_U32_KERNELS: OnceLock<U32KernelMap> = OnceLock::new();

/// The u32 integral kernels for `ctx`'s device, compiled on first use.
fn integral_u32_kernels(
    ctx: &Arc<CudaContext>,
) -> Result<Arc<(CudaKernel, CudaKernel)>, ImageError> {
    let map = INTEGRAL_U32_KERNELS.get_or_init(|| Mutex::new(HashMap::new()));
    let lock_err = |_| ImageError::Cuda("integral kernel cache lock poisoned".into());
    let key = ctx.ordinal();
    if let Some(k) = map.lock().map_err(lock_err)?.get(&key).cloned() {
        return Ok(k);
    }
    // Compile outside the lock; if two threads race, the first insert wins.
    let compiled = Arc::new(compile_integral_u32(ctx).map_err(ImageError::Cuda)?);
    Ok(map
        .lock()
        .map_err(lock_err)?
        .entry(key)
        .or_insert(compiled)
        .clone())
}

fn compile_integral_u32(ctx: &Arc<CudaContext>) -> Result<(CudaKernel, CudaKernel), String> {
    let compiled = CudaKernel::compile_many(
        ctx,
        INTEGRAL_U32_SRC,
        &["integral_h_u8_u32", "integral_v_u32"],
    )
    .map_err(|e| format!("failed to compile the u32 integral kernels: {e}"))?;
    let mut compiled = compiled.into_iter();
    let (Some(h), Some(v)) = (compiled.next(), compiled.next()) else {
        return Err("u32 integral kernels missing from the compiled module".into());
    };
    let _ = h.prefer_l1_cache();
    let _ = v.prefer_l1_cache();
    Ok((h, v))
}
static INTEGRAL_H_U8_KERNEL: OnceLock<Result<CudaKernel, String>> = OnceLock::new();
static INTEGRAL_H_F32_KERNEL: OnceLock<Result<CudaKernel, String>> = OnceLock::new();
static INTEGRAL_V_KERNEL: OnceLock<Result<CudaKernel, String>> = OnceLock::new();

/// CUDA `u8` → `u32` integral image, the device twin of
/// [`integral_image_u8`](crate::filter::integral_image_u8): the same exact,
/// wrapping `u32` sums, for any channel count.
///
/// # Arguments
///
/// * `src` - Device-resident `u8` image.
/// * `dst` - Device-resident `u32` image of the same size.
/// * `stream` - Stream to launch on.
///
/// # Returns
///
/// `Ok(())` once both kernels are enqueued on `stream`; synchronize before
/// reading `dst` on the host.
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] if the sizes differ, and
/// [`ImageError::Cuda`] if an image is not a typed device image or a kernel
/// fails to compile or launch.
pub fn integral_image_u8_cuda<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u32, C>,
    stream: &Arc<CudaStream>,
) -> Result<(), ImageError> {
    crate::color::kernel_common::check_size(src, dst)?;
    let (w, h, c) = (src.cols() as u32, src.rows() as u32, C as u32);
    if w == 0 || h == 0 {
        return Ok(());
    }
    let ctx = stream.context();
    let src_slice = src
        .0
        .as_cudaslice()
        .ok_or(ImageError::Cuda("not cuda".into()))?;
    let dst_slice = dst
        .0
        .as_cudaslice_mut()
        .ok_or(ImageError::Cuda("not cuda".into()))?;

    let kernels = integral_u32_kernels(ctx)?;
    let (kernel_h, kernel_v) = &*kernels;

    // Pass 1: horizontal sums, one thread per row.
    kernel_h
        .launch_builder(stream)
        .arg(src_slice)
        .arg(&mut *dst_slice)
        .arg(&w)
        .arg(&h)
        .arg(&c)
        .launch_1d(h)
        .map_err(|e| ImageError::Cuda(e.to_string()))?;
    // Pass 2: vertical sums, one thread per (column, channel).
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

/// Native CUDA implementation for integral image computation, into an `f32`
/// table.
///
/// Dispatches internally based on the element type. For `u8` input prefer
/// [`integral_image_u8_cuda`]: an `f32` table is exact only up to 2^24.
///
/// Only 1- and 3-channel images are supported. Other channel counts return
/// `Ok(())` with `dst` contents unspecified.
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
