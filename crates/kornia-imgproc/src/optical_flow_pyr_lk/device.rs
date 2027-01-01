//! Device-resident f32 LK levels and lazy Scharr gradients.

use super::cuda_err;
use super::{LkPyramid, PyrLKError, PyrLKParams, PyrLKResult, TermCriteria};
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

/// Run coarse to fine on the previous pyramid's stream, then read back once.
pub(super) fn track(
    a: &LkPyramid,
    b: &LkPyramid,
    pts: &[[f32; 2]],
    guesses: Option<&[[f32; 2]]>,
    params: &PyrLKParams,
    nvrtc: bool,
) -> Result<PyrLKResult, PyrLKError> {
    let (Some(p), Some(_)) = (&a.device, &b.device) else {
        return Err(ImageError::UnsupportedDevice.into());
    };
    let (prev, next) = (a.levels(), b.levels());
    if params.win_size != 21 {
        return Err(PyrLKError::InvalidWindowSize(params.win_size));
    }
    let n = params.max_level + 1;
    let available = n.min(p.gradients.len());
    let gradients = if a.has_gradients() { available } else { 0 };
    if gradients < n || prev.len() < n || next.len() < n {
        return Err(PyrLKError::InvalidPrecomputedLevels {
            expected_levels: n,
            prev_levels: n.min(prev.len()),
            next_levels: n.min(next.len()),
            grad_x_levels: gradients,
            grad_y_levels: gradients,
        });
    }
    // The plan fixes the geometry and stream of every level.
    let size = prev[0].size();
    if size != next[0].size() {
        return Err(PyrLKError::InvalidPrecomputedSizes {
            level: 0,
            prev_size: size,
            next_size: next[0].size(),
            grad_x_size: size,
            grad_y_size: size,
        });
    }
    let stream = p.gradients[0].0.stream();
    let missing = || untyped_device_err("LK level");
    let other = next[0].0.cuda_stream().ok_or_else(missing)?;
    if stream.context().cu_ctx() != other.context().cu_ctx() {
        return Err(ImageError::DeviceMismatch.into());
    }
    let count = i32::try_from(pts.len()).map_err(cuda_err)?;
    let mut initial = pts;
    if params.use_initial_flow {
        initial = guesses.ok_or(PyrLKError::InitialFlowMissing)?;
        let (expected, provided) = (pts.len(), initial.len());
        if expected != provided {
            return Err(PyrLKError::InitialFlowLengthMismatch { expected, provided });
        }
    }
    let point = |(p, g): (&[f32; 2], &[f32; 2])| [p[0], p[1], g[0] - p[0], g[1] - p[1], 0.0];
    let mut rows: Vec<_> = pts.iter().zip(initial).map(point).collect();
    if count > 0 {
        let fallback;
        let name = oxide::entry::LK_TRACK_F32;
        let kernel = if !nvrtc && let Ok(k) = oxide::__private::kernel(stream, name) {
            k
        } else {
            fallback = crate::cuda::pyramid::lk_track(stream.context()).map_err(cuda_err)?;
            &fallback
        };
        if stream.cu_stream() != other.cu_stream() {
            stream.join(other).map_err(cuda_err)?;
        }
        let mut state = stream.clone_htod(&rows).map_err(cuda_err)?;
        let top = super::fixed_point::level_sizes(size, 21, params.max_level).1 - 1;
        let count_only = matches!(params.term_criteria, TermCriteria::Count);
        // Kernel ABI follows BorderMode: Clamp, Mirror, Reject, Reflect101.
        let (eps, mode) = (params.epsilon, params.border_mode as u32);
        let eps2 = if count_only { -1.0 } else { eps * eps };
        let mut config = make_config(32, 1, Some((32, 1)));
        config.grid_dim.0 = count as u32;
        let (limit, threshold) = (params.max_iter as u64, params.min_eigen_threshold);
        for l in (0..=top).rev() {
            let (dx, dy) = &p.gradients[l];
            let scale = 1.0f32 / (1u32 << l) as f32;
            let factor = if l == top { scale } else { 2.0 };
            let (w, h) = (prev[l].cols() as i32, prev[l].rows() as i32);
            let src = prev[l].as_cudaslice().ok_or_else(missing)?;
            let dst = next[l].as_cudaslice().ok_or_else(missing)?;
            let launch = kernel.launch_builder(stream);
            let data = launch.arg(src).arg(dst).arg(dx).arg(dy).arg(&mut state);
            let layout = data.arg(&w).arg(&h).arg(&mode).arg(&scale).arg(&factor);
            let stop = layout.arg(&limit).arg(&eps2).arg(&threshold);
            stop.launch_cfg(config).map_err(cuda_err)?;
        }
        stream.memcpy_dtoh(&state, &mut rows).map_err(cuda_err)?;
        stream.synchronize().map_err(cuda_err)?;
    }
    let result = |[x, y, u, v, e]: [f32; 5]| {
        let next = if e < 0.0 { [x, y] } else { [x + u, y + v] };
        (next, u8::from(e != -1.0), if e < 0.0 { 0.0 } else { e })
    };
    let (next_pts, status, error) = rows.into_iter().map(result).collect();
    Ok(PyrLKResult {
        next_pts,
        status,
        error,
    })
}
