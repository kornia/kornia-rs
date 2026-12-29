use std::f32::consts::PI;

use kornia_image::{Image, ImageError};
use kornia_tensor::TensorError;
// Rayon's iterator traits; the serial build needs none of the stand-in's.
#[cfg(feature = "rayon")]
use crate::parallel::prelude::*;

use super::common::nearest_sample_u8;
use super::kernels::process_affine_span;
use crate::interpolation::{validate_interpolation, InterpolationMode};
use crate::parallel::{par_row_chunks_mut, par_rows_exact_mut};

/// Inverts a 2x3 affine transformation matrix.
///
/// Arguments:
///
/// * `m` - The 2x3 affine transformation matrix.
///
/// Returns:
///
/// The inverted 2x3 affine transformation matrix.
///
/// If `m` is finite and its determinant is zero, every element of the result is
/// zero.
pub fn invert_affine_transform(m: &[f32; 6]) -> [f32; 6] {
    let (a, b, c, d, e, f) = (m[0], m[1], m[2], m[3], m[4], m[5]);

    // follow OpenCV: check for determinant == 0
    // https://github.com/opencv/opencv/blob/4.9.0/modules/imgproc/src/imgwarp.cpp#L2765
    let determinant = a * e - b * d;
    let inv_determinant = if determinant != 0.0 {
        1.0 / determinant
    } else {
        0.0
    };

    let new_a = e * inv_determinant;
    let new_b = -b * inv_determinant;
    let new_d = -d * inv_determinant;
    let new_e = a * inv_determinant;
    let new_c = -(new_a * c + new_b * f);
    let new_f = -(new_d * c + new_e * f);

    [new_a, new_b, new_c, new_d, new_e, new_f]
}

/// [`invert_affine_transform`], but an error if the determinant is zero, or if
/// it or the inverse is not finite.
pub(crate) fn inverse_affine_matrix(m: &[f32; 6]) -> Result<[f32; 6], ImageError> {
    let inv = invert_affine_transform(m);
    // The linear part is all zero if the determinant is zero or overflows.
    let singular = [inv[0], inv[1], inv[3], inv[4]].iter().all(|&v| v == 0.0);
    if singular || inv.iter().any(|v| !v.is_finite()) {
        return Err(ImageError::CannotComputeDeterminant);
    }
    Ok(inv)
}

/// Returns a 2x3 rotation matrix for a 2D rotation around a center point.
///
/// The rotation matrix is defined as:
///
/// | alpha  beta  tx |
/// | -beta  alpha ty |
///
/// where:
///
/// alpha = scale * cos(angle)
/// beta = scale * sin(angle)
/// tx = (1 - alpha) * center.x - beta * center.y
/// ty = beta * center.x + (1 - alpha) * center.y
///
/// # Arguments
///
/// * `center` - The center point of the rotation.
/// * `angle` - The angle of rotation in degrees.
/// * `scale` - The scale factor.
///
/// # Example
///
/// ```
/// use kornia_imgproc::warp::get_rotation_matrix2d;
///
/// let center = (0.0, 0.0);
/// let angle = 90.0;
/// let scale = 1.0;
/// let rotation_matrix = get_rotation_matrix2d(center, angle, scale);
/// ```
pub fn get_rotation_matrix2d(center: (f32, f32), angle: f32, scale: f32) -> [f32; 6] {
    let angle = angle * PI / 180.0f32;
    let alpha = scale * angle.cos();
    let beta = scale * angle.sin();

    let tx = (1.0 - alpha) * center.0 - beta * center.1;
    let ty = beta * center.0 + (1.0 - alpha) * center.1;

    [alpha, beta, tx, -beta, alpha, ty]
}

/// Applies an affine transformation to a point.
/// Applies an affine transformation to an image.
///
/// # Arguments
///
/// * `src` - The input image with shape (height, width, channels).
/// * `dst` - The output image with shape (height, width, channels).
/// * `m` - The 2x3 affine transformation matrix.
/// * `interpolation` - The interpolation mode to use.
///
/// # Returns
///
/// The output image with shape (new_height, new_width, channels).
///
/// # Errors
///
/// * [`ImageError::CannotComputeDeterminant`] if the determinant of
///   `m` is zero, or if it or the inverse is not finite in `f32`. `dst` is
///   then unchanged.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::interpolation::InterpolationMode;
/// use kornia_imgproc::warp::warp_affine;
///
/// let src = Image::<_, 3>::from_size_val(
///    ImageSize {
///       width: 4,
///      height: 5,
///  },
///  1f32,
/// ).unwrap();
///
/// let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
/// let new_size = ImageSize {
///    width: 4,
///   height: 5,
/// };
///
/// let mut dst = Image::<_, 3>::from_size_val(new_size, 0.0).unwrap();
///
/// warp_affine(&src, &mut dst, &m, InterpolationMode::Nearest).unwrap();
///
/// assert_eq!(dst.size().width, 4);
/// assert_eq!(dst.size().height, 5);
/// ```
pub fn warp_affine<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    m: &[f32; 6],
    interpolation: InterpolationMode,
) -> Result<(), ImageError> {
    validate_interpolation(interpolation)?;
    crate::try_metal!(src, dst, |ctx| {
        crate::metal::warp::affine::warp_affine(src, dst, m, interpolation, ctx)
    });

    // Device pairs route to the CUDA kernels (bit-identical output — the
    // byte-exact contract asserted in `cuda::warp_affine`). Mixed pairs are a
    // typed error; no implicit transfers.
    #[cfg(feature = "cuda")]
    if let crate::cuda::dispatch::Residency::Device(exec) =
        crate::cuda::dispatch::pair_residency(src, dst)?
    {
        inverse_affine_matrix(m)?;
        return exec
            .run(|stream| super::cuda::warp_affine_f32_cuda(src, dst, m, interpolation, stream));
    }

    let m_inv = inverse_affine_matrix(m)?;

    let src_w = src.cols();
    let src_h = src.rows();
    let dst_w = dst.cols();
    let row_len = dst_w * C;

    // Per-column increments (affine: same for every row).
    let dsx = m_inv[0];
    let dsy = m_inv[3];
    let src_w_f = src_w as f32;
    let src_h_f = src_h as f32;

    // Analytical valid-x range: solve 0 <= dsx*x + sx0 < src_w and
    // 0 <= dsy*x + sy0 < src_h for x, intersected to [x_lo, x_hi) — see
    // `warp::span` for the inclusive/strict boundary rules.
    //
    // 1e-6 degenerate-step threshold covers f32 trig imprecision (e.g.
    // cos(π/2) ≈ −4.4e-8); assumes source step ≥ ~1e-6 px/col (extreme
    // downscale > 1e6:1 is not a use case here).
    let compute_range = |sx0: f32, sy0: f32| -> (usize, usize) {
        super::span::affine_valid_span([(dsx, sx0, src_w_f), (dsy, sy0, src_h_f)], dst_w, 1e-6)
    };

    // 16 rows per Rayon task — same granularity as parallel.rs — keeps spawn
    // overhead low without sacrificing work-stealing balance.
    const ROWS_PER_TASK: usize = 16;
    let src_slice = src.as_slice();

    // BYTE-EXACT CONTRACT with the CUDA warp kernels: the source coordinate is
    // `dsx * x + sx0` with `sx0 = m_inv[1]*y + m_inv[2]`, evaluated PER PIXEL
    // (not accumulated `sx += dsx`, which drifts by an ulp per column), and the
    // kernels compute the identically grouped `m0*gx + (m1*gy + m2)` under
    // `--fmad=false`. Same expression tree, same roundings, bit-identical
    // coordinates — asserted by the CPU/GPU parity tests. Do not regroup or
    // reintroduce accumulation on one side only. `axis_in_bounds` evaluates
    // this expression.

    // Per-call product tables: `xstep[x] = fl(d * x)`, so the inner loop's
    // `xstep[x] + s0` performs the identical mul-then-add (one rounding each)
    // as `axis_in_bounds` and the GPU kernel — bit-identical, but the int→float
    // convert and multiply leave the per-pixel path. Without this the direct
    // per-pixel evaluation costs 15–60% on the CPU warp bench.
    let xstep_x: Vec<f32> = (0..dst_w).map(|x| dsx * x as f32).collect();
    let xstep_y: Vec<f32> = (0..dst_w).map(|x| dsy * x as f32).collect();

    // The analytic span from `compute_range` can disagree with the per-pixel
    // float predicate by one column when a boundary quotient rounds across an
    // integer, so each end is refined against the exact validity predicate —
    // a couple of probes per row. The GPU kernels evaluate this IDENTICAL
    // predicate per pixel, so the zero-filled region matches bit-for-bit.
    //
    // The degenerate-axis branch is load-bearing: for an axis whose per-column
    // step is below 1e-6 (e.g. cos(90°) ≈ -4.4e-8 in a right-angle rotation),
    // the coordinate is the row constant plus trig noise, and an ulp-negative
    // value must NOT invalidate the pixel — validity is judged on the row
    // constant and the noise is absorbed by the interpolation clamp. A strict
    // per-pixel test here zero-fills edge pixels of exact 90° rotations
    // (which is what the GPU kernels used to do).
    let in_bounds = move |sx0: f32, sy0: f32, x: usize| -> bool {
        axis_in_bounds(dsx, sx0, x, src_w_f) && axis_in_bounds(dsy, sy0, x, src_h_f)
    };
    let refine_range = move |sx0: f32, sy0: f32| -> (usize, usize) {
        let (mut lo, mut hi) = compute_range(sx0, sy0);
        if lo >= hi {
            return (0, 0);
        }
        while lo < hi && !in_bounds(sx0, sy0, lo) {
            lo += 1;
        }
        while lo > 0 && in_bounds(sx0, sy0, lo - 1) {
            lo -= 1;
        }
        while hi > lo && !in_bounds(sx0, sy0, hi - 1) {
            hi -= 1;
        }
        while hi < dst_w && in_bounds(sx0, sy0, hi) {
            hi += 1;
        }
        if lo >= hi {
            (0, 0)
        } else {
            (lo, hi)
        }
    };

    // Lift the interpolation branch outside the parallel loop so each task is
    // branch-free in its inner loop.
    macro_rules! run_rows {
        ($chunk:expr, $y_base:expr, $inner:expr) => {
            for (dy, dst_row) in $chunk.chunks_exact_mut(row_len).enumerate() {
                let y_f = ($y_base + dy) as f32;
                let sx0 = m_inv[1] * y_f + m_inv[2];
                let sy0 = m_inv[4] * y_f + m_inv[5];
                let (x_lo, x_hi) = refine_range(sx0, sy0);
                dst_row[..x_lo * C].fill(0.0);
                dst_row[x_hi * C..].fill(0.0);
                if x_lo < x_hi {
                    $inner(dst_row, x_lo, x_hi, sx0, sy0);
                }
            }
        };
    }

    match interpolation {
        InterpolationMode::Nearest => {
            par_row_chunks_mut(dst.as_slice_mut(), row_len, ROWS_PER_TASK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    run_rows!(
                        chunk,
                        ci * ROWS_PER_TASK,
                        |dst_row: &mut [f32], x_lo: usize, x_hi: usize, sx0: f32, sy0: f32| {
                            let pixels = dst_row[x_lo * C..x_hi * C].chunks_exact_mut(C);
                            let steps = xstep_x[x_lo..x_hi].iter().zip(&xstep_y[x_lo..x_hi]);
                            for (dst_pixel, (&tx, &ty)) in pixels.zip(steps) {
                                let sx = tx + sx0;
                                let sy = ty + sy0;
                                let xi = sx.round().clamp(0.0, src_w_f - 1.0) as usize;
                                let yi = sy.round().clamp(0.0, src_h_f - 1.0) as usize;
                                dst_pixel.copy_from_slice(&src_slice[(yi * src_w + xi) * C..][..C]);
                            }
                        }
                    );
                });
        }
        InterpolationMode::Bilinear => {
            par_row_chunks_mut(dst.as_slice_mut(), row_len, ROWS_PER_TASK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    run_rows!(
                        chunk,
                        ci * ROWS_PER_TASK,
                        |dst_row: &mut [f32], x_lo: usize, x_hi: usize, sx0: f32, sy0: f32| {
                            let pixels = dst_row[x_lo * C..x_hi * C].chunks_exact_mut(C);
                            let steps = xstep_x[x_lo..x_hi].iter().zip(&xstep_y[x_lo..x_hi]);
                            for (dst_pixel, (&tx, &ty)) in pixels.zip(steps) {
                                let sx = tx + sx0;
                                let sy = ty + sy0;
                                let sx_c = sx.clamp(0.0, src_w_f - 1.0);
                                let sy_c = sy.clamp(0.0, src_h_f - 1.0);
                                let x0 = sx_c as usize;
                                let y0 = sy_c as usize;
                                let x1 = (x0 + 1).min(src_w - 1);
                                let y1 = (y0 + 1).min(src_h - 1);
                                let fx = sx_c - x0 as f32;
                                let fy = sy_c - y0 as f32;
                                let w00 = (1.0 - fy) * (1.0 - fx);
                                let w10 = (1.0 - fy) * fx;
                                let w01 = fy * (1.0 - fx);
                                let w11 = fy * fx;
                                let b00 = (y0 * src_w + x0) * C;
                                let b10 = (y0 * src_w + x1) * C;
                                let b01 = (y1 * src_w + x0) * C;
                                let b11 = (y1 * src_w + x1) * C;
                                for k in 0..C {
                                    dst_pixel[k] = w00 * src_slice[b00 + k]
                                        + w10 * src_slice[b10 + k]
                                        + w01 * src_slice[b01 + k]
                                        + w11 * src_slice[b11 + k];
                                }
                            }
                        }
                    );
                });
        }
        // Bicubic / Lanczos: the per-pixel samplers in `interpolation` are the
        // byte-exact twins of the CUDA kernels; the coordinate and span math
        // is identical to the fast modes above.
        InterpolationMode::Bicubic | InterpolationMode::Lanczos => {
            // Mode hoisted out of the pixel loop like everywhere else; the
            // samplers are the byte-exact twins of the CUDA kernels.
            macro_rules! run_sampled {
                ($sampler:path) => {
                    par_row_chunks_mut(dst.as_slice_mut(), row_len, ROWS_PER_TASK)
                        .enumerate()
                        .for_each(|(ci, chunk)| {
                            run_rows!(
                                chunk,
                                ci * ROWS_PER_TASK,
                                |dst_row: &mut [f32],
                                 x_lo: usize,
                                 x_hi: usize,
                                 sx0: f32,
                                 sy0: f32| {
                                    let pixels = dst_row[x_lo * C..x_hi * C].chunks_exact_mut(C);
                                    let steps =
                                        xstep_x[x_lo..x_hi].iter().zip(&xstep_y[x_lo..x_hi]);
                                    for (dst_pixel, (&tx, &ty)) in pixels.zip(steps) {
                                        let sx = tx + sx0;
                                        let sy = ty + sy0;
                                        for (k, pixel) in dst_pixel.iter_mut().enumerate() {
                                            *pixel = $sampler(src, sx, sy, k);
                                        }
                                    }
                                }
                            );
                        })
                };
            }
            if interpolation == InterpolationMode::Bicubic {
                run_sampled!(crate::interpolation::bicubic_sample);
            } else {
                run_sampled!(crate::interpolation::lanczos_sample);
            }
        }
    }

    Ok(())
}

/// Per-pixel validity of one axis of an affine source coordinate: whether
/// `d * x + s0` lies in `[0, len)`. An axis whose per-column step `d` is below
/// 1e-6 is judged on the row constant `s0` instead (see the degenerate-axis
/// note in [`warp_affine`]). Shared by the f32 warp and the nearest arm of
/// [`warp_affine_u8`] so both apply one rule; `cuda::warp_u8_nearest` repeats it.
#[inline(always)]
fn axis_in_bounds(d: f32, s0: f32, x: usize, len: f32) -> bool {
    let s = if d.abs() < 1e-6 {
        s0
    } else {
        d * x as f32 + s0
    };
    s >= 0.0 && s < len
}

/// u8 warp-affine with nearest or bilinear sampling, without an f32
/// round-trip.
///
/// Each destination pixel `(x, y)` gets the source coordinate
/// `m_inv * (x, y, 1)`. A pixel whose coordinate lies outside
/// `[0, src_w) x [0, src_h)` is set to 0.
///
/// * [`InterpolationMode::Bilinear`] blends the four neighbours with Q10
///   fixed-point weights.
/// * [`InterpolationMode::Nearest`] takes the source pixel at the rounded
///   coordinate (half away from zero, clamped to the image), evaluated like
///   [`warp_affine`] does. An axis whose per-column step is below 1e-6 (e.g. a
///   90° rotation) is judged on its row constant, so trig noise does not cut
///   off an edge column. No value is blended, so label maps and masks keep
///   only values that occur in `src`.
///
/// Device images run the CUDA kernel of the same mode, which gives the same
/// bytes as the CPU.
///
/// `m` is the forward 2x3 transform; this function inverts it.
///
/// # Errors
///
/// * [`ImageError::UnsupportedInterpolation`] for
///   [`InterpolationMode::Bicubic`] and [`InterpolationMode::Lanczos`].
/// * [`ImageError::CannotComputeDeterminant`] if the determinant of
///   `m` is zero, or if it or the inverse is not finite in `f32`. `dst` is
///   then unchanged.
/// * [`ImageError::InvalidImageShape`] for [`InterpolationMode::Bilinear`] if a
///   side of `src` is above `i32::MAX`.
/// * With the `cuda` feature of this crate: [`ImageError::MixedResidency`] for
///   a host/device pair, and [`ImageError::Cuda`] if a device image has a zero
///   dimension or the kernel launch fails.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::interpolation::InterpolationMode;
/// use kornia_imgproc::warp::warp_affine_u8;
///
/// let size = ImageSize { width: 4, height: 1 };
/// let src = Image::<u8, 1>::new(size, vec![1, 2, 3, 4]).unwrap();
/// let mut dst = Image::<u8, 1>::from_size_val(size, 0).unwrap();
///
/// // Horizontal flip: x' = 3 - x.
/// let m = [-1.0, 0.0, 3.0, 0.0, 1.0, 0.0];
/// warp_affine_u8(&src, &mut dst, &m, InterpolationMode::Nearest).unwrap();
/// assert_eq!(dst.as_slice(), &[4, 3, 2, 1]);
/// ```
pub fn warp_affine_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    m: &[f32; 6],
    interpolation: InterpolationMode,
) -> Result<(), ImageError> {
    match interpolation {
        InterpolationMode::Bilinear => warp_affine_u8_bilinear(src, dst, m),
        InterpolationMode::Nearest => warp_affine_u8_nearest(src, dst, m),
        mode => Err(ImageError::UnsupportedInterpolation(mode)),
    }
}

/// Bilinear arm of [`warp_affine_u8`]: rowwise incremental coordinates and
/// Q10 fixed-point weights.
fn warp_affine_u8_bilinear<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    m: &[f32; 6],
) -> Result<(), ImageError> {
    // Before the dispatch, so host and device images give the same error.
    let (Ok(src_w), Ok(src_h)) = (i32::try_from(src.cols()), i32::try_from(src.rows())) else {
        return Err(ImageError::InvalidImageShape(
            TensorError::UnsupportedOperation(
                "warp_affine_u8: source sides must be <= i32::MAX".into(),
            ),
        ));
    };

    // Device pairs route to the CUDA u8 kernel (bit-identical output — the
    // kernel mirrors this function's span + Q16/Q10 arithmetic; see
    // `cuda::warp_affine_u8`). Mixed host/device pairs are a typed error;
    // there is no implicit transfer in either direction.
    #[cfg(feature = "cuda")]
    if let crate::cuda::dispatch::Residency::Device(exec) =
        crate::cuda::dispatch::pair_residency(src, dst)?
    {
        inverse_affine_matrix(m)?;
        return exec.run(|stream| {
            super::cuda::warp_affine_u8_cuda(src, dst, m, InterpolationMode::Bilinear, stream)
        });
    }

    let m_inv = inverse_affine_matrix(m)?;
    let src_stride = src.cols() * C;
    let dst_w = dst.cols();
    let dst_stride = dst_w * C;
    let src_slice = src.as_slice();

    // Q16 fixed-point coords for the inner loop: replaces per-pixel
    // `.floor() as i32` (frintm+fcvtzs) with a single arithmetic shift.
    //
    // The per-column increment keeps the historical i32 quantization (so the
    // bytes match the CUDA kernel), but the running coordinate is carried in
    // i64: in i32 it overflows for coordinates >= 32768 px.
    const Q: i32 = 16;
    const Q_SCALE: f32 = (1 << Q) as f32;
    let dsx = m_inv[0];
    let dsy = m_inv[3];
    let dsx_q = (dsx * Q_SCALE) as i32 as i64;
    let dsy_q = (dsy * Q_SCALE) as i32 as i64;
    // Valid iff `0 <= xi < src_w`, i.e. src coord in `[0, src_w)`. The
    // sampler clamps `xi+1` to `src_w-1` (BORDER_REPLICATE), so exact-edge
    // integer coords (fx=0) produce `src[yi, xi]` — matching the f32
    // reference kernel's identity behavior. Same for y.
    let sx_upper = src_w as f32;
    let sy_upper = src_h as f32;

    par_rows_exact_mut(dst.as_slice_mut(), dst_stride)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_f = y as f32;
            let sx0 = m_inv[1] * y_f + m_inv[2];
            let sy0 = m_inv[4] * y_f + m_inv[5];

            // Analytical valid-x range so the inner loop is branch-free:
            // 0 <= dsx*x + sx0 < sx_upper (same for y), intersected — see
            // `warp::span` for the inclusive/strict boundary rules.
            let (x_lo_u, x_hi_u) = super::span::affine_valid_span(
                [(dsx, sx0, sx_upper), (dsy, sy0, sy_upper)],
                dst_w,
                1e-12,
            );
            dst_row[..x_lo_u * C].fill(0);
            dst_row[x_hi_u * C..].fill(0);

            if x_lo_u >= x_hi_u {
                return;
            }

            // Q16 coord at x_lo.
            let sx_q_lo = ((sx0 + dsx * x_lo_u as f32) * Q_SCALE) as i64;
            let sy_q_lo = ((sy0 + dsy * x_lo_u as f32) * Q_SCALE) as i64;

            // Branch-free inner loop over the valid region (dispatched
            // to the best backend by the kernels module).
            process_affine_span::<C>(
                src_slice, src_w, src_h, src_stride, dst_row, x_lo_u, x_hi_u, sx_q_lo, sy_q_lo,
                dsx_q, dsy_q,
            );
        });

    Ok(())
}

/// Nearest arm of [`warp_affine_u8`]. `cuda::warp_u8_nearest` repeats this rule on
/// the device: change both together.
fn warp_affine_u8_nearest<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    m: &[f32; 6],
) -> Result<(), ImageError> {
    #[cfg(feature = "cuda")]
    if let crate::cuda::dispatch::Residency::Device(exec) =
        crate::cuda::dispatch::pair_residency(src, dst)?
    {
        inverse_affine_matrix(m)?;
        return exec.run(|stream| {
            super::cuda::warp_affine_u8_cuda(src, dst, m, InterpolationMode::Nearest, stream)
        });
    }

    let m_inv = inverse_affine_matrix(m)?;
    let (src_w, src_h) = (src.cols(), src.rows());
    let (src_w_f, src_h_f) = (src_w as f32, src_h as f32);
    let (dsx, dsy) = (m_inv[0], m_inv[3]);
    let row_len = dst.cols() * C;
    let src_slice = src.as_slice();

    par_rows_exact_mut(dst.as_slice_mut(), row_len)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_f = y as f32;
            let sx0 = m_inv[1] * y_f + m_inv[2];
            let sy0 = m_inv[4] * y_f + m_inv[5];
            for (x, dst_pixel) in dst_row.chunks_exact_mut(C).enumerate() {
                if axis_in_bounds(dsx, sx0, x, src_w_f) && axis_in_bounds(dsy, sy0, x, src_h_f) {
                    let sx = dsx * x as f32 + sx0;
                    let sy = dsy * x as f32 + sy0;
                    nearest_sample_u8::<C>(src_slice, src_w, src_h, sx, sy, dst_pixel);
                } else {
                    dst_pixel.fill(0);
                }
            }
        });

    Ok(())
}

#[cfg(test)]
mod tests {

    use kornia_image::{Image, ImageError, ImageSize};

    /// Bilinear refuses a source side above `i32::MAX`, which its i32 indices cannot hold.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn warp_affine_u8_bilinear_rejects_huge_sides() -> Result<(), ImageError> {
        use crate::interpolation::InterpolationMode::Bilinear;
        let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (max, one) = (i32::MAX as usize, [1, 1].into());
        // No rows or no columns, so nothing is allocated.
        for (side, ok) in [(max, true), (max + 1, false)] {
            for size in [[side, 0], [0, side]] {
                let src = Image::<u8, 1>::new(size.into(), vec![])?;
                let mut dst = Image::<u8, 1>::from_size_val(one, 7)?;
                let result = super::warp_affine_u8(&src, &mut dst, &m, Bilinear);
                if ok {
                    result?;
                    assert_eq!(dst.as_slice(), &[0]);
                } else {
                    assert!(matches!(result, Err(ImageError::InvalidImageShape(_))));
                    assert_eq!(dst.as_slice(), &[7]);
                }
            }
        }
        Ok(())
    }

    /// A matrix without a usable inverse is an error in both modes and leaves
    /// `dst` alone. A strong downscale is still valid.
    #[test]
    fn warp_affine_requires_an_inverse() -> Result<(), ImageError> {
        use crate::interpolation::InterpolationMode::{Bilinear, Nearest};
        let size = ImageSize {
            width: 3,
            height: 2,
        };
        let src = Image::<u8, 1>::new(size, vec![11, 12, 13, 14, 15, 16])?;
        let src_f = Image::<f32, 1>::new(size, vec![11.0, 12.0, 13.0, 14.0, 15.0, 16.0])?;
        let rejected = [
            ("zero matrix", [0.0; 6]),
            ("parallel rows", [2.0, 1.0, 5.0, 4.0, 2.0, -3.0]),
            ("NaN", [1.0, 0.0, f32::NAN, 0.0, 1.0, 0.0]),
            ("infinite", [f32::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0]),
            ("determinant overflows", [1e30, 0.0, 0.0, 0.0, 1e30, 0.0]),
            (
                "1 / determinant overflows",
                [1e-20, 0.0, 0.0, 0.0, 1e-20, 0.0],
            ),
        ];
        for mode in [Nearest, Bilinear] {
            let mut dst = Image::<u8, 1>::from_size_val(size, 200)?;
            let mut dst_f = Image::<f32, 1>::from_size_val(size, 200.0)?;
            for (what, m) in &rejected {
                let results = [
                    super::warp_affine_u8(&src, &mut dst, m, mode),
                    super::warp_affine(&src_f, &mut dst_f, m, mode),
                ];
                for result in results {
                    assert!(
                        matches!(result, Err(ImageError::CannotComputeDeterminant)),
                        "{what} {mode:?}: {result:?}"
                    );
                }
            }
            assert_eq!(dst.as_slice(), [200; 6]);
            assert_eq!(dst_f.as_slice(), [200.0; 6]);

            // Only the first pixel maps into the source.
            let m = [1e-3, 0.0, 0.0, 0.0, 1e-3, 0.0];
            super::warp_affine_u8(&src, &mut dst, &m, mode)?;
            super::warp_affine(&src_f, &mut dst_f, &m, mode)?;
            assert_eq!(dst.as_slice(), [11, 0, 0, 0, 0, 0]);
            assert_eq!(dst_f.as_slice(), [11.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        Ok(())
    }

    /// A destination pixel whose source coordinate lands *exactly* on the top or
    /// left edge (`sx == 0.0` / `sy == 0.0`) is inside the image and must be
    /// sampled, not zero-filled.
    ///
    /// `compute_range` derives the valid column span analytically. When the step
    /// along an axis is negative, the inclusive/strict ends of the interval swap;
    /// an earlier revision applied `ceil` to both, which dropped the valid column
    /// whenever the boundary fell on an exact integer — zeroing a real pixel.
    /// Exact-integer boundaries are the common case for axis-aligned transforms,
    /// so this is not a corner case.
    ///
    /// Here a horizontal flip maps dst x=3 to src x=0.0 exactly; that column must
    /// carry the source's first column, not zeros.
    #[test]
    fn warp_affine_samples_pixels_exactly_on_the_edge() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 4,
            height: 2,
        };
        // Distinct non-zero values so a zero-fill is unmistakable.
        let src = Image::<f32, 1>::new(size, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
        let mut dst = Image::<f32, 1>::from_size_val(size, -1.0)?;

        // Horizontal flip: dst_x = 3 - src_x, so dst x=3 <- src x=0 (dsx = -1).
        let m = [-1.0, 0.0, 3.0, 0.0, 1.0, 0.0];
        super::warp_affine(
            &src,
            &mut dst,
            &m,
            crate::interpolation::InterpolationMode::Nearest,
        )?;

        assert_eq!(
            dst.as_slice(),
            &[4.0, 3.0, 2.0, 1.0, 8.0, 7.0, 6.0, 5.0],
            "flip must sample every column, including the one landing exactly on src x=0"
        );
        Ok(())
    }

    #[test]
    fn warp_affine_smoke_ch3() -> Result<(), ImageError> {
        let image = Image::<_, 3>::new(
            ImageSize {
                width: 4,
                height: 5,
            },
            vec![0f32; 4 * 5 * 3],
        )?;

        let new_size = ImageSize {
            width: 2,
            height: 3,
        };

        let mut image_transformed = Image::<_, 3>::from_size_val(new_size, 0.0)?;

        super::warp_affine(
            &image,
            &mut image_transformed,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            super::InterpolationMode::Bilinear,
        )?;

        assert_eq!(image_transformed.num_channels(), 3);
        assert_eq!(image_transformed.size().width, 2);
        assert_eq!(image_transformed.size().height, 3);

        Ok(())
    }

    /// Bicubic/Lanczos are supported since the CPU samplers landed; an
    /// identity warp must succeed on all modes.
    #[test]
    fn warp_affine_supports_all_modes() -> Result<(), ImageError> {
        let src = Image::<_, 1>::from_size_val(
            ImageSize {
                width: 2,
                height: 2,
            },
            0.0f32,
        )?;
        let mut dst = Image::<_, 1>::from_size_val(
            ImageSize {
                width: 2,
                height: 2,
            },
            0.0f32,
        )?;
        let m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        super::warp_affine(&src, &mut dst, &m, super::InterpolationMode::Bicubic)?;
        super::warp_affine(&src, &mut dst, &m, super::InterpolationMode::Lanczos)?;
        Ok(())
    }

    #[test]
    fn warp_affine_smoke_ch1() -> Result<(), ImageError> {
        use kornia_image::{Image, ImageSize};
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 4,
                height: 5,
            },
            vec![0f32; 4 * 5],
        )?;

        let new_size = ImageSize {
            width: 2,
            height: 3,
        };

        let mut image_transformed = Image::<_, 1>::from_size_val(new_size, 0.0)?;

        super::warp_affine(
            &image,
            &mut image_transformed,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            super::InterpolationMode::Nearest,
        )?;

        assert_eq!(image_transformed.num_channels(), 1);
        assert_eq!(image_transformed.size().width, 2);
        assert_eq!(image_transformed.size().height, 3);

        Ok(())
    }

    #[test]
    fn warp_affine_correctness_identity() -> Result<(), ImageError> {
        use kornia_image::{Image, ImageSize};
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 4,
                height: 5,
            },
            (0..20).map(|x| x as f32).collect(),
        )?;

        let new_size = ImageSize {
            width: 4,
            height: 5,
        };

        let mut image_transformed = Image::<_, 1>::from_size_val(new_size, 0.0)?;

        super::warp_affine(
            &image,
            &mut image_transformed,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            super::InterpolationMode::Nearest,
        )?;

        assert_eq!(image_transformed.as_slice(), image.as_slice());
        assert_eq!(image_transformed.size(), image.size());

        Ok(())
    }

    #[test]
    fn warp_affine_correctness_rot90() -> Result<(), ImageError> {
        use kornia_image::{Image, ImageSize};
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![0.0f32, 1.0f32, 2.0f32, 3.0f32],
        )?;

        let new_size = ImageSize {
            width: 2,
            height: 2,
        };

        let mut image_transformed = Image::<_, 1>::from_size_val(new_size, 0.0)?;

        super::warp_affine(
            &image,
            &mut image_transformed,
            &super::get_rotation_matrix2d((0.5, 0.5), 90.0, 1.0),
            super::InterpolationMode::Nearest,
        )?;

        assert_eq!(
            image_transformed.as_slice(),
            &[1.0f32, 3.0f32, 0.0f32, 2.0f32]
        );

        Ok(())
    }
}

#[cfg(test)]
mod memory_safety_tests {
    use kornia_image::{Image, ImageError, ImageSize};

    fn sz(width: usize, height: usize) -> ImageSize {
        ImageSize { width, height }
    }

    /// Regression (audit repro): the f32 valid span admitted columns whose Q16
    /// coordinate landed outside the 3-pixel source, and the unchecked
    /// sampler read past the buffer.
    #[test]
    fn warp_affine_u8_span_q16_mismatch_stays_in_bounds() -> Result<(), ImageError> {
        let src = Image::<u8, 3>::new(sz(3, 1), (0..9u8).map(|v| v * 20).collect())?;
        let mut dst = Image::<u8, 3>::from_size_val(sz(11, 1), 0)?;
        super::warp_affine_u8(
            &src,
            &mut dst,
            &[3.1362, 1.0, 0.0, -1.0, 1.0, -1.0],
            super::InterpolationMode::Bilinear,
        )?;
        let max = *src.as_slice().iter().max().unwrap_or(&0);
        assert!(dst.as_slice().iter().all(|&v| v <= max));
        Ok(())
    }

    /// Regression: Q16 coordinates overflowed i32 at >= 32768 px, wrapping to
    /// arbitrary (out-of-bounds) indices. An identity warp must reproduce the
    /// source exactly on very wide and very tall images.
    #[test]
    fn warp_affine_u8_identity_on_huge_dims() -> Result<(), ImageError> {
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for size in [sz(40_000, 1), sz(1, 40_000)] {
            let data: Vec<u8> = (0..40_000usize).map(|i| (i % 251) as u8).collect();
            let src = Image::<u8, 1>::new(size, data)?;
            let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
            super::warp_affine_u8(
                &src,
                &mut dst,
                &identity,
                super::InterpolationMode::Bilinear,
            )?;
            assert_eq!(dst.as_slice(), src.as_slice(), "size {size:?}");
        }
        Ok(())
    }

    /// Zero-sized destinations are a no-op, not a panic.
    #[test]
    fn warp_affine_empty_images() -> Result<(), ImageError> {
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let src = Image::<u8, 3>::from_size_val(sz(4, 4), 1)?;
        let mut dst = Image::<u8, 3>::from_size_val(sz(0, 4), 0)?;
        super::warp_affine_u8(
            &src,
            &mut dst,
            &identity,
            super::InterpolationMode::Bilinear,
        )?;
        let src_empty = Image::<u8, 3>::from_size_val(sz(0, 0), 1)?;
        let mut dst = Image::<u8, 3>::from_size_val(sz(4, 4), 9)?;
        super::warp_affine_u8(
            &src_empty,
            &mut dst,
            &identity,
            super::InterpolationMode::Bilinear,
        )?;
        assert!(dst.as_slice().iter().all(|&v| v == 0));

        let srcf = Image::<f32, 1>::from_size_val(sz(4, 4), 1.0)?;
        let mut dstf = Image::<f32, 1>::from_size_val(sz(0, 3), 0.0)?;
        super::warp_affine(
            &srcf,
            &mut dstf,
            &identity,
            crate::interpolation::InterpolationMode::Bilinear,
        )?;
        Ok(())
    }
}
