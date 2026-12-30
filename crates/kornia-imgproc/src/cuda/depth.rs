//! CUDA kernels for the flying-pixel mask and flagged-pixel removal — twins
//! of `depth/kernels.rs`.
//!
//! One launch per op. The mask kernel's block owns a `tile_w(ksize) ×
//! TILE_H` output tile: its threads first sort the `ksize`-sample columns of
//! the tile plus a `ksize / 2` apron into shared memory (each column once,
//! shared by the `ksize` windows that contain it), synchronize, then run
//! the rank-selection network on `ksize` adjacent sorted columns. A warp
//! whose windows are all fully valid takes the plain median of 9 instead (a
//! warp-uniform branch, so no divergence). The networks are code-generated
//! from the const arrays the CPU uses (`COL3`, `RANK9`), keys and the
//! flying-pixel test are the same expressions, and every selection is
//! exact, so device and host results are bit-identical.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, ValidAsZeroBits,
};
use kornia_tensor::CudaKernel;

use super::try_compile_with_l1;
pub(crate) use crate::depth::cuda_host::CudaDepthError;
use crate::depth::cuda_host::{
    kernel_src, tile_w, validate_dims, Kind, F32_PRELUDE, TILE_H, U16_PRELUDE, WARP,
};
use crate::depth::kernels::FLYING_KSIZE;

impl From<cudarc::driver::DriverError> for CudaDepthError {
    fn from(e: cudarc::driver::DriverError) -> Self {
        Self::Cuda(e.to_string())
    }
}

/// Device-side spelling of a depth dtype's semantics (mirror of
/// `depth::kernels::DepthRepr`).
pub(crate) trait CudaDepthPixel: DeviceRepr + ValidAsZeroBits + Copy + 'static {
    /// Short tag used in kernel names and the kernel cache key.
    const TAG: &'static str;
    /// Device helper functions: `T`, `is_valid`, `to_key`, `from_key`,
    /// `invalid_value`, `abs_diff_f32`, `CE`. `is_valid` and `to_key` are
    /// the host rule ([`crate::depth::is_valid_depth_u16`] /
    /// [`crate::depth::is_valid_depth_f32`]) and `DepthRepr::key`,
    /// expression for expression.
    const PRELUDE: &'static str;
}

impl CudaDepthPixel for u16 {
    const TAG: &'static str = "u16";
    const PRELUDE: &'static str = U16_PRELUDE;
}

impl CudaDepthPixel for f32 {
    const TAG: &'static str = "f32";
    const PRELUDE: &'static str = F32_PRELUDE;
}

/// Keyed by device ordinal too: a kernel runs only in the context that loaded it.
type KernelMap = Mutex<HashMap<(usize, &'static str, Kind), Arc<CudaKernel>>>;
static KERNELS: OnceLock<KernelMap> = OnceLock::new();

fn get_kernel<T: CudaDepthPixel>(
    ctx: &Arc<CudaContext>,
    kind: Kind,
) -> Result<Arc<CudaKernel>, CudaDepthError> {
    let map = KERNELS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (ctx.ordinal(), T::TAG, kind);
    let lock_err = |_| CudaDepthError::Cuda("kernel cache lock poisoned".into());
    if let Some(k) = map.lock().map_err(lock_err)?.get(&key).cloned() {
        return Ok(k);
    }
    // Build outside the lock (scoped-guard idiom, like the sibling caches).
    let (name, src) = kernel_src(T::TAG, T::PRELUDE, kind);
    // The tile kernels use shared memory: leave the L1 / shared carveout to
    // the driver. The elementwise kernel prefers L1.
    let kernel = match kind {
        Kind::RemoveFlagged => try_compile_with_l1(ctx, &src, &name),
        Kind::FlyingMask => CudaKernel::compile(ctx, &src, &name)
            .map_err(|e| format!("failed to compile {name}: {e}")),
    }
    .map_err(CudaDepthError::Cuda)?;
    let kernel = Arc::new(kernel);
    Ok(map
        .lock()
        .map_err(lock_err)?
        .entry(key)
        .or_insert(kernel)
        .clone())
}

/// Launch geometry of the tile kernels: `WARP × TILE_H` threads per
/// `tile_w(ksize) × TILE_H` output tile.
fn tile_config(width: u32, height: u32, ksize: usize) -> LaunchConfig {
    LaunchConfig {
        block_dim: (WARP, TILE_H, 1),
        grid_dim: (width.div_ceil(tile_w(ksize)), height.div_ceil(TILE_H), 1),
        shared_mem_bytes: 0,
    }
}

/// Flying-pixel mask on device; same contract as
/// [`crate::depth::flying_pixel_mask`], which validates the thresholds
/// before dispatching here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_flying_pixel_mask<T: CudaDepthPixel>(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<T>,
    mask: &mut CudaSlice<u8>,
    width: usize,
    height: usize,
    abs_threshold: f32,
    rel_threshold: f32,
    min_valid: usize,
) -> Result<(), CudaDepthError> {
    let (w, h, num_elements) = match validate_dims(width, height)? {
        Some(dims) => dims,
        None => return Ok(()),
    };
    CudaDepthError::check_slice("src", src.len(), num_elements)?;
    CudaDepthError::check_slice("mask", mask.len(), num_elements)?;
    // Any value above the tap count flags every valid pixel, as on the CPU.
    let min_valid = i32::try_from(min_valid).unwrap_or(i32::MAX);
    let kernel = get_kernel::<T>(ctx, Kind::FlyingMask)?;
    let cfg = tile_config(w as u32, h as u32, FLYING_KSIZE);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(mask)
        .arg(&w)
        .arg(&h)
        .arg(&abs_threshold)
        .arg(&rel_threshold)
        .arg(&min_valid)
        .launch_cfg(cfg)
        .map_err(|e| CudaDepthError::Cuda(e.to_string()))
}

/// Flagged-pixel removal on device; same contract as
/// [`crate::depth::invalidate_masked_depth`].
pub(crate) fn launch_remove_flagged<T: CudaDepthPixel>(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<T>,
    mask: &CudaSlice<u8>,
    dst: &mut CudaSlice<T>,
    width: usize,
    height: usize,
) -> Result<(), CudaDepthError> {
    let (w, h, num_elements) = match validate_dims(width, height)? {
        Some(dims) => dims,
        None => return Ok(()),
    };
    CudaDepthError::check_slice("src", src.len(), num_elements)?;
    CudaDepthError::check_slice("mask", mask.len(), num_elements)?;
    CudaDepthError::check_slice("dst", dst.len(), num_elements)?;
    let kernel = get_kernel::<T>(ctx, Kind::RemoveFlagged)?;
    let cfg = super::make_config(w as u32, h as u32, None);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(mask)
        .arg(dst)
        .arg(&w)
        .arg(&h)
        .launch_cfg(cfg)
        .map_err(|e| CudaDepthError::Cuda(e.to_string()))
}
