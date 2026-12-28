//! Device levels use the same padded layout as the host planes.

use super::{PyrLKParams, PyrLKResult, PyrLkU8Error, TermCriteria, WinShape};
use crate::cuda::{dispatch::untyped_device_err, make_config, pyramid::REFLECT_101};
use crate::depth::cuda_host::MAX_LAUNCH_HEIGHT;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;
use std::sync::{Arc, OnceLock};

#[derive(Clone)]
pub(super) struct Level {
    pub(super) size: ImageSize,
    pixels: CudaSlice<u8>,
    deriv: Option<(CudaSlice<i16>, CudaSlice<i16>)>,
}

// NVRTC twins of device/src/lk.rs for builds without PTX and pre-Turing GPUs.
const SRC: &str = r#"
__device__ int row(const unsigned char* p) {
    return p[-2] + p[2] + 4 * (p[-1] + p[1]) + 6 * p[0];
}
extern "C" __global__ void lk_level_u8(const unsigned char* src, unsigned char* dst,
                                        int w, int h, int pad, int pitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int s = w + 2 * pad;
    if (x >= s || y >= h + 2 * pad) return;
    int u = x - pad, v = y - pad;
    if (u < 0 || u >= w) u = reflect_101(u, w);
    if (v < 0 || v >= h) v = reflect_101(v, h);
    if (!pitch) {
        dst[y*s+x] = src[v*w+u];
        return;
    }
    const unsigned char* p = src + (2*v + pad)*pitch + 2*u + pad;
    int sum = row(p-2*pitch) + row(p+2*pitch) + 4*(row(p-pitch) + row(p+pitch)) + 6*row(p);
    dst[y*s+x] = (sum + 128) >> 8;
}
extern "C" __global__ void lk_scharr_i16(const unsigned char* src, short* dx, short* dy,
                                          int w, int h, int pad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int s = w + 2 * pad, i = (y + pad)*s + x + pad;
    const unsigned char* p = src + i;
    int a = p[s+1] - p[-s-1], b = p[-s+1] - p[s-1];
    dx[i] = 3*(a+b) + 10*(p[1]-p[-1]);
    dy[i] = 3*(a-b) + 10*(p[s]-p[-s]);
}
"#;

fn cuda_err(e: impl std::fmt::Display) -> ImageError {
    ImageError::Cuda(e.to_string())
}

const NAMES: [&str; 2] = [oxide::entry::LK_LEVEL_U8, oxide::entry::LK_SCHARR_I16];

fn kernels(stream: &Arc<CudaStream>, nvrtc: bool) -> Result<[&'static CudaKernel; 2], ImageError> {
    if !nvrtc
        && let [Ok(level), Ok(scharr)] = NAMES.map(|name| oxide::__private::kernel(stream, name))
    {
        return Ok([level, scharr]);
    }
    // CUDA functions belong to the device on which they were loaded.
    use crate::cuda::color::KernelSuiteCell as Slot;
    static SLOTS: OnceLock<Vec<Slot>> = OnceLock::new();
    let slots = match SLOTS.get() {
        Some(slots) => slots,
        None => {
            let n = CudaContext::device_count().map_err(cuda_err)?;
            SLOTS.get_or_init(|| (0..n).map(|_| Slot::new()).collect())
        }
    };
    let ctx = stream.context();
    let ks = slots
        .get(ctx.ordinal())
        .ok_or(ImageError::UnsupportedDevice)?
        .get_or_init(|| {
            CudaKernel::compile_many(ctx, &format!("{REFLECT_101}{SRC}"), &NAMES)
                .map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(cuda_err)?;
    Ok([&ks[0], &ks[1]])
}

pub(super) fn build(
    levels: &mut Vec<Level>,
    stream: &Arc<CudaStream>,
    image: &Image<u8, 1>,
    sizes: &[ImageSize],
    pad: usize,
    gradients: bool,
    nvrtc: bool,
) -> Result<(), ImageError> {
    let src = image
        .0
        .as_cudaslice()
        .ok_or_else(|| untyped_device_err("source"))?;
    let len = |s: ImageSize| (s.width + 2 * pad) * (s.height + 2 * pad);
    // All smaller levels inherit these bounds. The grid uses 8 rows per block.
    let size = image.size();
    if src.len() < size.checked_len(1)?
        || size.height.saturating_add(2 * pad) > MAX_LAUNCH_HEIGHT
        || size.width.saturating_add(2 * pad) > i32::MAX as usize / (size.height + 2 * pad)
    {
        return Err(cuda_err("invalid LK pyramid dimensions or source length"));
    }
    let [level, scharr] = kernels(stream, nvrtc)?;
    // Publish a new layout only after all launches succeed.
    let mut fresh = None;
    if levels.len() != sizes.len()
        || !levels.iter().zip(sizes).all(|(l, &s)| {
            l.size == s
                && l.pixels.len() == len(s)
                && l.deriv.is_some() == gradients
                && l.pixels.context().cu_ctx() == stream.context().cu_ctx()
                && l.pixels.stream().cu_stream() == stream.cu_stream()
        })
    {
        let buffers = sizes
            .iter()
            .map(|&size| {
                let n = len(size);
                let deriv = if gradients {
                    Some((stream.alloc_zeros(n)?, stream.alloc_zeros(n)?))
                } else {
                    None
                };
                Ok(Level {
                    size,
                    pixels: stream.alloc_zeros(n)?,
                    deriv,
                })
            })
            .collect::<Result<_, cudarc::driver::DriverError>>()
            .map_err(cuda_err)?;
        fresh = Some(buffers);
    }
    let pad = pad as i32;
    let (mut input, mut pitch) = (src, 0i32);
    for l in fresh.as_mut().unwrap_or(levels) {
        let (w, h) = (l.size.width as i32, l.size.height as i32);
        let stride = w + 2 * pad;
        let grid = make_config(stride as u32, (h + 2 * pad) as u32, None);
        level
            .launch_builder(stream)
            .arg(input)
            .arg(&mut l.pixels)
            .arg(&w)
            .arg(&h)
            .arg(&pad)
            .arg(&pitch)
            .launch_cfg(grid)
            .map_err(cuda_err)?;
        if let Some((x, y)) = &mut l.deriv {
            scharr
                .launch_builder(stream)
                .arg(&l.pixels)
                .arg(x)
                .arg(y)
                .arg(&w)
                .arg(&h)
                .arg(&pad)
                .launch_cfg(make_config(w as u32, h as u32, None))
                .map_err(cuda_err)?;
        }
        input = &l.pixels;
        pitch = stride;
    }
    if let Some(buffers) = fresh {
        *levels = buffers;
    }
    Ok(())
}

/// Track on the previous frame's stream and wait once for all host results.
pub(super) fn track(
    prev: &[Level],
    next: &[Level],
    pts: &[[f32; 2]],
    guesses: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
    nvrtc: bool,
) -> Result<PyrLKResult, PyrLkU8Error> {
    let (stream, other) = (prev[0].pixels.stream(), next[0].pixels.stream());
    if stream.context().cu_ctx() != other.context().cu_ctx() {
        return Err(ImageError::DeviceMismatch.into());
    }
    if prev[0].deriv.is_none() {
        return Err(PyrLkU8Error::MissingDerivatives);
    }
    let count = i32::try_from(pts.len()).map_err(cuda_err)?;
    let initial = guesses.unwrap_or(pts);
    let mut rows: Vec<_> = pts
        .iter()
        .zip(initial)
        .map(|(p, g)| [p[0], p[1], g[0], g[1], 0.0])
        .collect();
    if count > 0 {
        let name = oxide::entry::LK_TRACK_U8;
        let fallback;
        let kernel = if !nvrtc && let Ok(k) = oxide::__private::kernel(stream, name) {
            k
        } else {
            fallback = tracking_fallback(stream.context(), name)?;
            &fallback
        };
        if stream.cu_stream() != other.cu_stream() {
            stream.join(other).map_err(cuda_err)?;
        }
        let mut state = stream.clone_htod(&rows).map_err(cuda_err)?;
        let top = params.max_level.min(prev.len() - 1);
        let eps2 = match params.term_criteria {
            TermCriteria::Count => -1.0,
            _ => f64::from(params.epsilon) * f64::from(params.epsilon),
        };
        let win = params.win_size as i32;
        let pad = WinShape::new(params.win_size).pad() as i32;
        for l in (0..=top).rev() {
            let a = &prev[l];
            let (dx, dy) = a.deriv.as_ref().ok_or(PyrLkU8Error::MissingDerivatives)?;
            let scale = 1.0f32 / (1u32 << l) as f32;
            let factor = if l == top { scale } else { 2.0 };
            let (w, h) = (a.size.width as i32, a.size.height as i32);
            let launch = kernel.launch_builder(stream);
            let images = launch.arg(&a.pixels).arg(&next[l].pixels);
            let data = images.arg(dx).arg(dy).arg(&mut state);
            let layout = data.arg(&w).arg(&h).arg(&pad).arg(&win);
            layout
                .arg(&scale)
                .arg(&factor)
                .arg(&(params.max_iter as u64))
                .arg(&eps2)
                .arg(&params.min_eigen_threshold)
                .launch_cfg(cudarc::driver::LaunchConfig {
                    grid_dim: (count as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cuda_err)?;
        }
        stream.memcpy_dtoh(&state, &mut rows).map_err(cuda_err)?;
        stream.synchronize().map_err(cuda_err)?;
    }
    // CUDA canonicalizes NaNs. Set the quiet bit like the CPU while keeping sign and payload.
    let quiet = |x: f32| f32::from_bits(x.to_bits() | (1 << 22));
    let coord = |x: f32, value| if x.is_nan() { quiet(x) } else { value };
    Ok(PyrLKResult {
        next_pts: rows
            .iter()
            .zip(initial)
            .map(|(p, g)| [coord(g[0], p[2]), coord(g[1], p[3])])
            .collect(),
        // The final mean absolute error is nonnegative. -1 marks a lost point.
        status: rows.iter().map(|p| u8::from(p[4] >= 0.0)).collect(),
        error: rows.iter().map(|p| p[4].max(0.0)).collect(),
    })
}

/// Cache only a successful load for the last context so a failed load is retryable.
fn tracking_fallback(ctx: &Arc<CudaContext>, name: &str) -> Result<Arc<CudaKernel>, ImageError> {
    use std::sync::{Mutex, PoisonError};
    static LAST: Mutex<Option<(usize, Arc<CudaKernel>)>> = Mutex::new(None);
    let key = ctx.cu_ctx() as usize;
    let cache = || LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, kernel)) = cache().as_ref().filter(|(id, _)| *id == key) {
        return Ok(kernel.clone());
    }
    let k = Arc::new(CudaKernel::compile(ctx, include_str!("track.cu"), name).map_err(cuda_err)?);
    *cache() = Some((key, k.clone()));
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::super::{level_sizes, LkPyramidU8, WinShape};
    use super::*;
    use crate::cuda::color::test_utils::default_stream;

    fn compare(gradients: bool, nvrtc: bool) {
        let stream = default_stream();
        for (width, height) in [(1, 1), (1, 17), (23, 1), (641, 479), (1920, 1080)] {
            let size = ImageSize { width, height };
            let data = (0..width * height)
                .map(|i| ((i as u32).wrapping_mul(0x9e3779b1) >> 24) as u8)
                .collect();
            let image = Image::new(size, data).unwrap();
            let gpu = image.to_cuda(&stream).unwrap();
            let cpu = LkPyramidU8::new(&image, 21, 3, gradients).unwrap();
            let blank = Image::zeros_cuda(size, &stream).unwrap();
            let mut p = LkPyramidU8::new(&blank, 21, 3, gradients).unwrap();
            assert_eq!((p.size(), p.num_levels()), (size, cpu.num_levels()));
            if nvrtc {
                let (sizes, n) = level_sizes(size, 21, 3);
                let pad = WinShape::new(21).pad();
                let dst = &mut p.device;
                build(dst, &stream, &gpu, &sizes[..n], pad, gradients, true).unwrap();
            } else {
                p.rebuild(&gpu, 21, 3, gradients).unwrap();
            }
            assert_eq!(p.device.len(), cpu.levels.len());
            for (a, b) in cpu.levels.iter().zip(&p.device) {
                let pixels = stream.clone_dtoh(&b.pixels).unwrap();
                let deriv = b
                    .deriv
                    .as_ref()
                    .map(|(x, y)| (stream.clone_dtoh(x).unwrap(), stream.clone_dtoh(y).unwrap()));
                stream.synchronize().unwrap();
                assert!(pixels == a.image.data, "pixels at {:?}", b.size);
                assert_eq!(deriv.is_some(), gradients);
                if let Some((x, y)) = deriv {
                    let (dx, dy) = a.deriv.as_ref().unwrap();
                    assert!(x == dx.data && y == dy.data, "derivatives at {:?}", b.size);
                }
            }
        }
    }

    #[test]
    fn lk_level_u8_bit_exact() {
        compare(false, false);
    }
    #[test]
    fn lk_scharr_i16_bit_exact() {
        compare(true, false);
    }
    #[test]
    fn lk_level_u8_nvrtc_fallback_bit_exact() {
        compare(false, true);
    }
    #[test]
    fn lk_scharr_i16_nvrtc_fallback_bit_exact() {
        compare(true, true);
    }
}
