//! CUDA flips of u8 images, byte-exact with the CPU paths in `flip.rs`:
//! horizontal with 1, 3 or 4 channels, vertical with any number of channels.
//!
//! The kernels are written in Rust (`kornia-oxide-kernels/device/src/flip.rs`).
//! On a GPU older than sm_75, in a build without real PTX, or if that module
//! fails to load, their NVRTC twins below run.

use std::any::Any;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::{Image, ImageError};
use kornia_oxide_kernels::{self as oxide, entry};
use kornia_tensor::{kernel_cache::KernelCache, CudaKernel};

use super::dispatch::{device_slices, dims_u32, pair_residency, untyped_device_err, Residency};
use crate::depth::cuda_host::MAX_GRID_DIM_Y;

/// 3 and 4 channels, 1 px/thread.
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
HORIZONTAL_FLIP_U8(3)
HORIZONTAL_FLIP_U8(4)
"#;

/// The kernels that count a row in bytes, 8 bytes/thread.
static FLIP_BYTES_SRC: &str = r#"
template <typename T>
__device__ __forceinline__ T reverse_bytes(T unit)
{
    // The reversed bytes of a narrower T end up at the top of the word.
    return (T)(__byte_perm(unit, 0u, 0x0123u) >> (32 - 8 * sizeof(T)));
}

template <typename T, int N, bool MIRROR>
__device__ __forceinline__ void flip_units(
    const void* src, void* dst, unsigned int row_bytes, unsigned int height)
{
    unsigned int width = row_bytes / sizeof(T);
    unsigned int x = blockIdx.x * blockDim.x * N + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height) return;
    const T* s = (const T*)src + (size_t)(MIRROR ? y : height - 1u - y) * width;
    T* d = (T*)dst + (size_t)y * width;
    for (int k = 0; k < N && x < width; ++k, x += blockDim.x)
        d[x] = MIRROR ? reverse_bytes(s[width - 1u - x]) : s[x];
}

extern "C" __global__ void horizontal_flip_u8_c1(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned int width, unsigned int height)
{
    size_t align = (size_t)src | (size_t)dst | width;
    if (align % 4 == 0) flip_units<unsigned int, 2, true>(src, dst, width, height);
    else flip_units<unsigned char, 8, true>(src, dst, width, height);
}

extern "C" __global__ void vertical_flip_u8(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
    unsigned int row_bytes, unsigned int height)
{
    size_t align = (size_t)src | (size_t)dst | row_bytes;
    if (align % 4 == 0) flip_units<unsigned int, 2, false>(src, dst, row_bytes, height);
    else if (align % 2 == 0) flip_units<unsigned short, 4, false>(src, dst, row_bytes, height);
    else flip_units<unsigned char, 8, false>(src, dst, row_bytes, height);
}
"#;

/// The entry and the NVRTC source of each kernel, and how many units of a row one
/// thread writes with cuda-oxide and with NVRTC. A unit is what the kernel counts
/// a row in: a pixel, for `vertical_flip_u8` a byte.
const KERNELS: [(&str, &str, [u32; 2]); 4] = [
    (entry::HORIZONTAL_FLIP_U8_C1, FLIP_BYTES_SRC, [8, 8]),
    (entry::HORIZONTAL_FLIP_U8_C3, HORIZONTAL_FLIP_U8_SRC, [4, 1]),
    (entry::HORIZONTAL_FLIP_U8_C4, HORIZONTAL_FLIP_U8_SRC, [4, 1]),
    (entry::VERTICAL_FLIP_U8, FLIP_BYTES_SRC, [8, 8]),
];

/// Which way to flip.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Flip {
    /// Mirror each row.
    Horizontal,
    /// Reverse the order of the rows.
    Vertical,
}

/// Which build of a kernel to launch.
#[derive(Clone, Copy)]
enum FlipKernel {
    /// cuda-oxide, else NVRTC.
    Auto,
    /// NVRTC only. Only tests pick it.
    #[cfg_attr(not(test), allow(dead_code))]
    Nvrtc,
}

/// The kernel `KERNELS[index]` and the units of a row each of its threads writes.
fn flip_u8_kernel(
    stream: &Arc<CudaStream>,
    index: usize,
    which: FlipKernel,
) -> Result<(&'static CudaKernel, u32), ImageError> {
    static NVRTC: [KernelCache<CudaKernel>; 4] = [const { KernelCache::new() }; 4];
    let (entry, src, [oxide_units, nvrtc_units]) = KERNELS[index];
    if let FlipKernel::Auto = which {
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC; the
        // loader caches a permanent failure, so after one this is a lookup.
        if let Ok(kernel) = oxide::__private::kernel(stream, entry) {
            return Ok((kernel, oxide_units));
        }
    }
    super::get_kernel_cached(&NVRTC[index], stream.context(), src, entry)
        .map(|kernel| (kernel, nvrtc_units))
        .map_err(|e| ImageError::Cuda(e.to_string()))
}

/// Rows per block, or more for an image too tall for the grid. With the usual 8,
/// the horizontal flip of a 3-channel 1918x1080 image in the L2 cache took 19%
/// longer.
const BLOCK_ROWS: u32 = 4;

/// Flip `src` into `dst`, both tightly packed. An image without pixels is a no-op.
fn launch_flip_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    (width, height): (u32, u32),
    channels: usize,
    flip: Flip,
    which: FlipKernel,
) -> Result<(), ImageError> {
    let (width, row_bytes) = (width as usize, width as usize * channels);
    // The kernel, and the length of a row in its units.
    let (index, units) = match (flip, channels) {
        (Flip::Horizontal, 1) => (0, width),
        (Flip::Horizontal, 3) => (1, width),
        (Flip::Horizontal, 4) => (2, width),
        (Flip::Horizontal, _) => return Err(ImageError::UnsupportedChannelCount(channels)),
        (Flip::Vertical, _) => (3, row_bytes),
    };
    if units == 0 || height == 0 {
        return Ok(());
    }
    let (entry, ..) = KERNELS[index];
    let block_rows = height.div_ceil(MAX_GRID_DIM_Y as u32).max(BLOCK_ROWS);
    // The kernels index a row in u32, and a block has at most 1024 threads.
    if units > i32::MAX as usize || block_rows > 1024 / super::BLOCK_W {
        let msg = format!("{entry}: {width}x{height}x{channels} is too large for a GPU launch");
        return Err(ImageError::Cuda(msg));
    }
    let need = row_bytes * height as usize;
    if src.len() < need || dst.len() < need {
        let msg = format!("{entry}: a buffer is shorter than {width}x{height}x{channels}");
        return Err(ImageError::Cuda(msg));
    }
    let units = units as u32;
    let (kernel, units_per_thread) = flip_u8_kernel(stream, index, which)?;
    let columns = units.div_ceil(units_per_thread);
    let block = (columns.min(super::BLOCK_W), block_rows);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&units)
        .arg(&height)
        .launch_cfg(super::make_config(columns, height, Some(block)))
        .map_err(|e| ImageError::Cuda(e.to_string()))
}

/// The GPU path of the functions in [`crate::flip`], for images of equal size of
/// which at least one is in device or unified memory.
pub(crate) fn flip_device<T: 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    flip: Flip,
) -> Result<(), ImageError> {
    // The downcasts succeed only for `T == u8`.
    let (Some(src), Some(dst)) = (
        (src as &dyn Any).downcast_ref::<Image<u8, C>>(),
        (dst as &mut dyn Any).downcast_mut::<Image<u8, C>>(),
    ) else {
        return Err(ImageError::UnsupportedDevice);
    };
    let Residency::Device(exec) = pair_residency(src, dst)? else {
        let msg = "flip_device called with host images";
        return Err(ImageError::Cuda(msg.into()));
    };
    let dims = dims_u32(src)?;
    exec.run(|stream| {
        let (src, dst) = device_slices!(src, dst);
        launch_flip_u8(stream, src, dst, dims, C, flip, FlipKernel::Auto)
    })
}

#[cfg(test)]
mod tests;
