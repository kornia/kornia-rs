//! Device-resident f32 LK levels and lazy Scharr gradients.

use super::cuda_err;
use crate::cuda::{dispatch::untyped_device_err, make_config, pyramid::lk_scharr_f32_fallback};
use crate::depth::cuda_host::MAX_LAUNCH_HEIGHT;
use crate::pyramid::PyramidPlan;
use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::{Image, ImageError};
use kornia_oxide_kernels as oxide;
use std::sync::Arc;

// Cloning a device Image as host storage would panic. Share the immutable
// planes instead and detach before overwriting a clone's buffers.
#[derive(Clone)]
pub(super) struct Pyramid {
    pub(super) plan: Arc<PyramidPlan<1>>,
    pub(super) gradients: Arc<Vec<(CudaSlice<f32>, CudaSlice<f32>)>>,
}

/// Reuse the Gaussian plan only on its original stream and geometry.
pub(super) fn rebuild(
    dst: &mut Option<Pyramid>,
    image: &Image<f32, 1>,
    max_level: usize,
    stream: &Arc<CudaStream>,
) -> Result<(), ImageError> {
    let size = image.size();
    let src = image
        .as_cudaslice()
        .ok_or_else(|| untyped_device_err("source"))?;
    // pyrdown computes the signed reflection period 2*(width-1).
    if size.width == 0
        || size.height == 0
        || size.width > i32::MAX as usize / 2
        || size.height > MAX_LAUNCH_HEIGHT
        || src.len() != size.checked_len(1)?
    {
        return Err(cuda_err("invalid LK pyramid dimensions or source length"));
    }
    if let Some(p) = dst
        && let Some(plan) = Arc::get_mut(&mut p.plan)
        && plan.levels().len() == max_level + 1
        && plan.levels()[0].size() == size
        && let Some(old) = plan.levels()[0].0.cuda_stream()
        && old.context().cu_ctx() == stream.context().cu_ctx()
        && old.cu_stream() == stream.cu_stream()
    {
        return plan.run(image);
    }
    let mut plan = PyramidPlan::new(stream, size, max_level)?;
    plan.run(image)?;
    *dst = Some(Pyramid {
        plan: Arc::new(plan),
        gradients: Arc::default(),
    });
    Ok(())
}

impl Pyramid {
    /// Compute both derivatives in one launch per level on the plan's stream.
    pub(super) fn compute_gradients(&mut self, nvrtc: bool) -> Result<(), ImageError> {
        let levels = self.plan.levels();
        let stream = levels[0]
            .0
            .cuda_stream()
            .ok_or_else(|| untyped_device_err("level"))?;
        let fallback;
        let kernel = if !nvrtc
            && let Ok(k) = oxide::__private::kernel(stream, oxide::entry::LK_SCHARR_F32)
        {
            k
        } else {
            fallback = lk_scharr_f32_fallback(stream.context()).map_err(cuda_err)?;
            &fallback
        };
        let mut fresh = None;
        let buffers = match Arc::get_mut(&mut self.gradients) {
            Some(g) if !g.is_empty() => g,
            _ => {
                let alloc = |level: &Image<f32, 1>| {
                    let n = level.size().checked_len(1)?;
                    Ok((
                        stream.alloc_zeros(n).map_err(cuda_err)?,
                        stream.alloc_zeros(n).map_err(cuda_err)?,
                    ))
                };
                fresh.insert(
                    levels
                        .iter()
                        .map(alloc)
                        .collect::<Result<Vec<_>, ImageError>>()?,
                )
            }
        };
        for (level, (dx, dy)) in levels.iter().zip(buffers) {
            let (w, h) = crate::cuda::dispatch::dims_u32(level)?;
            let src = level
                .as_cudaslice()
                .ok_or_else(|| untyped_device_err("level"))?;
            kernel
                .launch_builder(stream)
                .arg(src)
                .arg(dx)
                .arg(dy)
                .arg(&w)
                .arg(&h)
                .launch_cfg(make_config(w, h, None))
                .map_err(cuda_err)?;
        }
        if let Some(buffers) = fresh {
            self.gradients = Arc::new(buffers);
        }
        Ok(())
    }
}
