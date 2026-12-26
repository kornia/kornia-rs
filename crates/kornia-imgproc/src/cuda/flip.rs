//! CUDA horizontal flip of u8 images with 1, 3 or 4 channels, byte-exact with
//! the CPU path in `flip.rs`.
//!
//! The kernels are written in Rust (`kornia-oxide-kernels/device/src/flip.rs`,
//! 4 px/thread). On a GPU older than sm_75, in a build without real PTX, or if
//! that module fails to load, their NVRTC twins below run (1 px/thread).

use std::any::Any;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::{Image, ImageError};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::dispatch::{device_slices, dims_u32, pair_residency, untyped_device_err, Residency};
use crate::depth::cuda_host::MAX_GRID_DIM_Y;

static HORIZONTAL_FLIP_U8_SRC: &str = r#"
#define HORIZONTAL_FLIP_U8(C)                                                 \
extern "C" __global__ void horizontal_flip_u8_c##C(                           \
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,   \
    unsigned int width, unsigned int height)                                  \
{                                                                             \
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;                   \
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;                   \
    if (x >= width || y >= height) return;                                    \
    size_t row = (size_t)y * width;                                           \
    const unsigned char* s = src + (row + (width - 1u - x)) * C;              \
    unsigned char* d = dst + (row + x) * C;                                   \
    for (int c = 0; c < C; ++c) d[c] = s[c];                                  \
}
HORIZONTAL_FLIP_U8(1)
HORIZONTAL_FLIP_U8(3)
HORIZONTAL_FLIP_U8(4)
"#;

/// The kernels by channel count.
const ENTRIES: [(usize, &str); 3] = [
    (1, oxide::entry::HORIZONTAL_FLIP_U8_C1),
    (3, oxide::entry::HORIZONTAL_FLIP_U8_C3),
    (4, oxide::entry::HORIZONTAL_FLIP_U8_C4),
];

/// Which build of a kernel to launch.
#[derive(Clone, Copy)]
enum FlipKernel {
    /// cuda-oxide, else NVRTC.
    Auto,
    /// NVRTC only. Only tests pick it.
    #[cfg_attr(not(test), allow(dead_code))]
    Nvrtc,
}

/// The kernel `ENTRIES[index]` and the pixels each of its threads writes.
fn horizontal_flip_u8_kernel(
    stream: &Arc<CudaStream>,
    index: usize,
    which: FlipKernel,
) -> Result<(&'static CudaKernel, u32), ImageError> {
    static NVRTC: [OnceLock<Result<CudaKernel, String>>; 3] = [const { OnceLock::new() }; 3];
    let (_, entry) = ENTRIES[index];
    if let FlipKernel::Auto = which {
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC; the
        // loader caches a permanent failure, so after one this is a lookup.
        if let Ok(kernel) = oxide::__private::kernel(stream, entry) {
            return Ok((kernel, 4));
        }
    }
    let src = HORIZONTAL_FLIP_U8_SRC;
    super::get_kernel_cached(&NVRTC[index], stream.context(), src, entry)
        .map(|kernel| (kernel, 1))
        .map_err(ImageError::Cuda)
}

/// Rows per block, or more for an image too tall for the grid. With the usual 8,
/// a 3-channel 1918x1080 image in the L2 cache took 19% longer.
const BLOCK_ROWS: u32 = 4;

/// Mirror each row of `src` into `dst`, both tightly packed. An image without
/// pixels is a no-op.
fn launch_horizontal_flip_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    (width, height): (u32, u32),
    channels: usize,
    which: FlipKernel,
) -> Result<(), ImageError> {
    let index = ENTRIES
        .iter()
        .position(|&(c, _)| c == channels)
        .ok_or(ImageError::UnsupportedChannelCount(channels))?;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let block_rows = height.div_ceil(MAX_GRID_DIM_Y as u32).max(BLOCK_ROWS);
    // The kernels index columns in u32, and a block has at most 1024 threads.
    if width > i32::MAX as u32 || block_rows > 1024 / super::BLOCK_W {
        let msg = format!("horizontal_flip: {width}x{height} is too large for a GPU launch");
        return Err(ImageError::Cuda(msg));
    }
    let need = width as usize * height as usize * channels;
    if src.len() < need || dst.len() < need {
        let msg = format!("horizontal_flip: a buffer is shorter than {width}x{height}x{channels}");
        return Err(ImageError::Cuda(msg));
    }
    let (kernel, px_per_thread) = horizontal_flip_u8_kernel(stream, index, which)?;
    let columns = width.div_ceil(px_per_thread);
    let block = (columns.min(super::BLOCK_W), block_rows);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_cfg(super::make_config(columns, height, Some(block)))
        .map_err(|e| ImageError::Cuda(e.to_string()))
}

/// The GPU path of [`crate::flip::horizontal_flip`], for images of equal size of
/// which at least one is in device or unified memory.
pub(crate) fn horizontal_flip_device<T: 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
) -> Result<(), ImageError> {
    // The downcasts succeed only for `T == u8`.
    let (Some(src), Some(dst)) = (
        (src as &dyn Any).downcast_ref::<Image<u8, C>>(),
        (dst as &mut dyn Any).downcast_mut::<Image<u8, C>>(),
    ) else {
        return Err(ImageError::UnsupportedDevice);
    };
    let Residency::Device(exec) = pair_residency(src, dst)? else {
        let msg = "horizontal_flip_device called with host images";
        return Err(ImageError::Cuda(msg.into()));
    };
    let dims = dims_u32(src)?;
    exec.run(|stream| {
        let (src, dst) = device_slices!(src, dst);
        launch_horizontal_flip_u8(stream, src, dst, dims, C, FlipKernel::Auto)
    })
}

#[cfg(test)]
mod tests;
