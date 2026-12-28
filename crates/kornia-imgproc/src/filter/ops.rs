use crate::color::kernel_common::{check_host_dst, check_host_pair};
use crate::parallel::prelude::*;
use kornia_algebra::simd::F32x8;
use kornia_image::{Image, ImageError, ImageSize};

use super::gradient_magnitude::gradient_magnitude_f32;
use super::{fast_horizontal_filter, kernels, separable_filter};
use crate::try_device;

/// Which u8 gaussian-blur kernel a `(kernel, sigma)` combination resolves to
/// — the single decision shared by the CPU fast-path branch and the CUDA
/// adapter, so the two sides route identically (see the one-selector rule
/// applied to resize in `resize::resize_u8_path`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlurU8Path {
    /// `[1,2,1]/4` nested halving-adds (see [`blur_u8_path`] for when).
    Binomial3,
    /// General Q8 two-pass with `quantize_kernel_256` weights.
    GeneralQ8,
}

/// Q8 weights of the 3-tap binomial `[1, 2, 1] / 4`.
const BINOMIAL3_Q8: [u8; 3] = [64, 128, 64];

/// Picks the u8 gaussian-blur path for kernel size `(kx, ky)` and sigma
/// `(sx, sy)`, both already resolved by `resolve_gaussian_params`.
///
/// Returns [`BlurU8Path::Binomial3`] only for a 3x3 kernel whose two Q8
/// kernels are both [`BINOMIAL3_Q8`] (sigma about 0.84 to 0.86), where the
/// binomial computes the kernel that was asked for. Every other combination,
/// including the other 3x3 sigmas, returns [`BlurU8Path::GeneralQ8`].
pub(crate) fn blur_u8_path(kx: usize, ky: usize, sx: f32, sy: f32) -> BlurU8Path {
    if kx == 3
        && ky == 3
        && gaussian_kernel_q8::<3>(sx) == BINOMIAL3_Q8
        && gaussian_kernel_q8::<3>(sy) == BINOMIAL3_Q8
    {
        BlurU8Path::Binomial3
    } else {
        BlurU8Path::GeneralQ8
    }
}

/// A 3x3 u8 blur over `(src, dst, rows, cols)`.
type Blur3U8 = fn(&[u8], &mut [u8], usize, usize);

/// The kernel [`BlurU8Path::Binomial3`] runs on this CPU for `C` channels:
/// NEON on aarch64, AVX2 on x86-64. `None` elsewhere, where the binomial's
/// `[64, 128, 64]` goes through the general Q8 path instead.
pub(crate) fn binomial3_cpu<const C: usize>() -> Option<Blur3U8> {
    #[cfg(target_arch = "aarch64")]
    let blur: Option<Blur3U8> = Some(gaussian_blur_3x3_binomial_u8::<C>);
    #[cfg(target_arch = "x86_64")]
    let blur: Option<Blur3U8> = crate::simd::cpu_features()
        .has_avx2
        .then_some(gaussian_blur_3x3_binomial_u8_avx2::<C>);
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let blur: Option<Blur3U8> = None;
    blur
}

/// Blur an image using a box blur filter
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with shape (H, W, C).
/// * `kernel_size` - The size of the kernel (kernel_x, kernel_y).
///
/// PRECONDITION: `src` and `dst` must have the same shape.
pub fn box_blur<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    kernel_size: (usize, usize),
) -> Result<(), ImageError> {
    let kernel_x = kernels::box_blur_kernel_1d(kernel_size.0);
    let kernel_y = kernels::box_blur_kernel_1d(kernel_size.1);
    try_device!(src, dst, |stream| super::cuda::separable_filter_f32_cuda(
        src, dst, &kernel_x, &kernel_y, stream
    ));
    separable_filter(src, dst, &kernel_x, &kernel_y)?;
    Ok(())
}

/// Box blur for u8 images (NEON-accelerated separable path).
///
/// Same semantics as [`box_blur`] but operates directly on u8 via a Q8 uniform
/// kernel summing to 256, reusing the same striped ring-buffer path as
/// [`gaussian_blur_u8`]. The k=5 case hits the 32-u8/iter vmull/vmlal V-pass
/// unroll.
pub fn box_blur_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    kernel_size: (usize, usize),
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    let (kx, ky) = kernel_size;
    if kx == 0 || ky == 0 || kx.is_multiple_of(2) || ky.is_multiple_of(2) {
        return Err(ImageError::InvalidSigmaValue(kx as f32, ky as f32));
    }

    // Empty image: nothing to blur.
    if src.cols() == 0 || src.rows() == 0 {
        return Ok(());
    }

    let ikx = quantize_kernel_256(&kernels::box_blur_kernel_1d(kx));
    let iky = quantize_kernel_256(&kernels::box_blur_kernel_1d(ky));

    try_device!(src, dst, |stream| super::cuda::separable_blur_u8_cuda(
        src, dst, &ikx, &iky, stream
    ));
    check_host_pair(src, dst)?;
    separable_blur_u8_striped(
        src.as_slice(),
        dst.as_slice_mut(),
        src.rows(),
        src.cols(),
        C,
        &ikx,
        kx / 2,
        &iky,
        ky / 2,
    );

    Ok(())
}

/// Blur an image using a gaussian blur filter
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with shape (H, W, C).
/// * `kernel_size` - The size of the kernel (kernel_x, kernel_y). They can differ,
///   but they both have to be positive and odd. Or, they can be zero
///   and they will be computed from sigma values based on:
///   kernel_size = 8*sigma + 1
/// * `sigma` - The sigma of the gaussian kernel (sigma_x, sigma_y). sigma_y can
///   be zero and it will take on the same value as sigma_x. Or, they
///   can both be zero and they will be computed based on:
///   sigma = (kernel_size - 1) / 8
///
/// PRECONDITION: `src` and `dst` must have the same shape.
/// NOTE: This function uses a constant border type.
pub fn gaussian_blur<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    kernel_size: (usize, usize),
    sigma: (f32, f32),
) -> Result<(), ImageError> {
    let (mut kernel_x, mut kernel_y) = kernel_size;
    let (mut sigma_x, mut sigma_y) = sigma;

    // Satisfy setting sigma_y = sigma_x if sigma_y is zero.
    if sigma_y <= 0.0 {
        sigma_y = sigma_x;
    }

    // Auto-compute the kernel sizes based on sigma if 0 or negative using SciPy convention.
    // NOTE: the `| 1` is to ensure that the number is always odd i.e. the 2^0
    //       bit is always ON.
    if kernel_x == 0 && sigma_x > 0.0 {
        kernel_x = (2.0 * (4.0 * sigma_x).round() + 1.0) as usize | 1;
    }
    if kernel_y == 0 && sigma_y > 0.0 {
        kernel_y = (2.0 * (4.0 * sigma_y).round() + 1.0) as usize | 1;
    }
    if !(kernel_x > 0 && kernel_x % 2 == 1 && kernel_y > 0 && kernel_y % 2 == 1) {
        return Err(ImageError::InvalidSigmaValue(sigma_x, sigma_y));
    }

    // Sigma should be always positive.
    sigma_x = sigma_x.max(0.0);
    sigma_y = sigma_y.max(0.0);

    // Auto-compute the sigma values using SciPy convention.
    if sigma_x == 0.0 {
        sigma_x = (kernel_x as f32 - 1.0) / 8.0;
    }
    if sigma_y == 0.0 {
        sigma_y = (kernel_y as f32 - 1.0) / 8.0;
    }

    let kernel_x = kernels::gaussian_kernel_1d(kernel_x, sigma_x);
    let kernel_y = kernels::gaussian_kernel_1d(kernel_y, sigma_y);
    try_device!(src, dst, |stream| super::cuda::separable_filter_f32_cuda(
        src, dst, &kernel_x, &kernel_y, stream
    ));
    separable_filter(src, dst, &kernel_x, &kernel_y)?;

    Ok(())
}

/// Computer sobel filter
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with shape (H, W, C).
/// * `kernel_size` - The size of the kernel (kernel_x, kernel_y).
///
/// # Errors
///
/// * [`ImageError::InvalidKernelLength`] if `kernel_size` is not 3 or 5.
/// * [`ImageError::InvalidImageSize`] if the sizes of host images `src` and
///   `dst` differ.
/// * With the `cuda` feature: [`ImageError::MixedResidency`] if one image is
///   on the host and the other on a device, and the CUDA path's errors for
///   device images.
pub fn sobel<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    kernel_size: usize,
) -> Result<(), ImageError> {
    // get the sobel kernels
    let (kernel_x, kernel_y) = kernels::sobel_kernel_1d(kernel_size)?;

    try_device!(src, dst, |stream| super::cuda::gradient_magnitude_f32_cuda(
        src, dst, &kernel_x, &kernel_y, stream
    ));

    match kernel_size {
        3 => gradient_magnitude_f32::<C, 3>(src, dst, &kernel_x, &kernel_y),
        _ => gradient_magnitude_f32::<C, 5>(src, dst, &kernel_x, &kernel_y),
    }
}

/// Compute Scharr filter
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with shape (H, W, C).
/// * `kernel_size` - The kernel size; must be 3.
///
/// # Errors
///
/// * [`ImageError::InvalidKernelLength`] if `kernel_size` is not 3.
/// * [`ImageError::InvalidImageSize`] if the sizes of host images `src` and
///   `dst` differ.
/// * With the `cuda` feature: [`ImageError::MixedResidency`] if one image is
///   on the host and the other on a device, and the CUDA path's errors for
///   device images.
pub fn scharr<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    kernel_size: usize,
) -> Result<(), ImageError> {
    let (kernel_x, kernel_y) = kernels::scharr_kernel_1d(kernel_size)?;

    try_device!(src, dst, |stream| super::cuda::gradient_magnitude_f32_cuda(
        src, dst, &kernel_x, &kernel_y, stream
    ));

    gradient_magnitude_f32::<C, 3>(src, dst, &kernel_x, &kernel_y)
}

/// Blur an image using a box blur filter multiple times to achieve a near gaussian blur
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with shape (H, W, C).
/// * `sigma` - The sigma of the gaussian kernel, xy-ordered. An axis with a sigma of 0.57 or less
///   is not blurred: its boxes are all one pixel wide.
///
/// PRECONDITION: `src` and `dst` must have the same shape.
pub fn box_blur_fast<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    sigma: (f32, f32),
) -> Result<(), ImageError> {
    check_host_pair(src, dst)?;
    // The kernels are full box widths, always odd, and the filter takes a radius.
    let [x_radii, y_radii] = [sigma.0, sigma.1].map(|sigma| {
        kernels::box_blur_fast_kernels_1d(sigma, 3)
            .into_iter()
            .map(|width| width / 2)
    });

    let transposed_size = ImageSize {
        width: src.size().height,
        height: src.size().width,
    };

    let mut input_img = src;
    let mut transposed = Image::<f32, C>::from_size_val(transposed_size, 0.0)?;

    for (x_radius, y_radius) in x_radii.zip(y_radii) {
        fast_horizontal_filter(input_img, &mut transposed, x_radius)?;
        fast_horizontal_filter(&transposed, dst, y_radius)?;

        input_img = dst;
    }

    Ok(())
}

/// Compute the first order image derivative in both x and y using a Sobel operator.
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dx` - The destination image for x-derivative with shape (H, W, C).
/// * `dy` - The destination image for y-derivative with shape (H, W, C).
pub fn spatial_gradient_float<const C: usize>(
    src: &Image<f32, C>,
    dx: &mut Image<f32, C>,
    dy: &mut Image<f32, C>,
) -> Result<(), ImageError> {
    if src.size() != dx.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dx.cols(),
            dx.rows(),
        ));
    }

    if src.size() != dy.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dy.cols(),
            dy.rows(),
        ));
    }

    check_host_pair(src, dx)?;
    check_host_dst(dy)?;

    let (sobel_x, sobel_y) = kernels::normalized_sobel_kernel3();
    let cols = src.cols();

    let src_data = src.as_slice();

    dx.as_slice_mut()
        .chunks_mut(cols * C)
        .zip(dy.as_slice_mut().chunks_mut(cols * C))
        .enumerate()
        .for_each(|(r, (dx_row, dy_row))| {
            dx_row
                .chunks_mut(C)
                .zip(dy_row.chunks_mut(C))
                .enumerate()
                .for_each(|(c, (dx_c, dy_c))| {
                    let mut sum_x = [0.0; C];
                    let mut sum_y = [0.0; C];
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let row = (r + dy).min(src.rows()).max(1) - 1;
                            let col = (c + dx).min(src.cols()).max(1) - 1;
                            for ch in 0..C {
                                let src_pix_offset = (row * src.cols() + col) * C + ch;
                                let val = unsafe { src_data.get_unchecked(src_pix_offset) };
                                sum_x[ch] += val * sobel_x[dy][dx];
                                sum_y[ch] += val * sobel_y[dy][dx];
                            }
                        }
                    }
                    dx_c.copy_from_slice(&sum_x);
                    dy_c.copy_from_slice(&sum_y);
                });
        });

    Ok(())
}

/// Compute the first order image derivative in both x and y using a Sobel operator.
/// Parallel by row.
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dx` - The destination image for x-derivative with shape (H, W, C).
/// * `dy` - The destination image for y-derivative with shape (H, W, C).
pub fn spatial_gradient_float_parallel_row<const C: usize>(
    src: &Image<f32, C>,
    dx: &mut Image<f32, C>,
    dy: &mut Image<f32, C>,
) -> Result<(), ImageError> {
    if src.size() != dx.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dx.cols(),
            dx.rows(),
        ));
    }

    if src.size() != dy.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dy.cols(),
            dy.rows(),
        ));
    }

    check_host_pair(src, dx)?;
    check_host_dst(dy)?;

    let (sobel_x, sobel_y) = kernels::normalized_sobel_kernel3();
    let cols = src.cols();

    let src_data = src.as_slice();

    dx.as_slice_mut()
        .par_chunks_mut(cols * C)
        .zip(dy.as_slice_mut().par_chunks_mut(cols * C))
        .enumerate()
        .for_each(|(r, (dx_row, dy_row))| {
            dx_row
                .chunks_mut(C)
                .zip(dy_row.chunks_mut(C))
                .enumerate()
                .for_each(|(c, (dx_c, dy_c))| {
                    let mut sum_x = [0.0; C];
                    let mut sum_y = [0.0; C];
                    if src.rows() >= 2
                        && src.cols() >= 2
                        && r > 0
                        && r < src.rows() - 1
                        && c > 0
                        && c < src.cols() - 1
                    {
                        for dy in 0..3 {
                            let row = r + dy - 1;
                            for dx in 0..3 {
                                let col = c + dx - 1;
                                for ch in 0..C {
                                    let src_pix_offset = (row * src.cols() + col) * C + ch;
                                    let val = unsafe { *src_data.get_unchecked(src_pix_offset) };
                                    sum_x[ch] += val * sobel_x[dy][dx];
                                    sum_y[ch] += val * sobel_y[dy][dx];
                                }
                            }
                        }
                    } else {
                        for dy in 0..3 {
                            for dx in 0..3 {
                                let row = (r + dy).min(src.rows()).max(1) - 1;
                                let col = (c + dx).min(src.cols()).max(1) - 1;
                                for ch in 0..C {
                                    let src_pix_offset = (row * src.cols() + col) * C + ch;
                                    let val = unsafe { *src_data.get_unchecked(src_pix_offset) };
                                    sum_x[ch] += val * sobel_x[dy][dx];
                                    sum_y[ch] += val * sobel_y[dy][dx];
                                }
                            }
                        }
                    }
                    dx_c.copy_from_slice(&sum_x);
                    dy_c.copy_from_slice(&sum_y);
                });
        });

    Ok(())
}

/// Compute the first order image derivative in both x and y using a Sobel operator.
/// Parallel both by row and col.
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dx` - The destination image for x-derivative with shape (H, W, C).
/// * `dy` - The destination image for y-derivative with shape (H, W, C).
pub fn spatial_gradient_float_parallel<const C: usize>(
    src: &Image<f32, C>,
    dx: &mut Image<f32, C>,
    dy: &mut Image<f32, C>,
) -> Result<(), ImageError> {
    if src.size() != dx.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dx.cols(),
            dx.rows(),
        ));
    }

    if src.size() != dy.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dy.cols(),
            dy.rows(),
        ));
    }

    check_host_pair(src, dx)?;
    check_host_dst(dy)?;

    let (sobel_x, sobel_y) = kernels::normalized_sobel_kernel3();
    let cols = src.cols();

    let src_data = src.as_slice();

    dx.as_slice_mut()
        .par_chunks_mut(cols * C)
        .zip(dy.as_slice_mut().par_chunks_mut(cols * C))
        .enumerate()
        .for_each(|(r, (dx_row, dy_row))| {
            dx_row
                .par_chunks_mut(C)
                .zip(dy_row.par_chunks_mut(C))
                .enumerate()
                .for_each(|(c, (dx_c, dy_c))| {
                    let mut sum_x = [0.0; C];
                    let mut sum_y = [0.0; C];
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let row = (r + dy).min(src.rows()).max(1) - 1;
                            let col = (c + dx).min(src.cols()).max(1) - 1;
                            for ch in 0..C {
                                let src_pix_offset = (row * src.cols() + col) * C + ch;
                                let val = unsafe { src_data.get_unchecked(src_pix_offset) };
                                sum_x[ch] += val * sobel_x[dy][dx];
                                sum_y[ch] += val * sobel_y[dy][dx];
                            }
                        }
                    }
                    dx_c.copy_from_slice(&sum_x);
                    dy_c.copy_from_slice(&sum_y);
                });
        });

    Ok(())
}

/// Vectors per step of [`scharr_row_interior_c1`]: a wide step whose
/// independent add chains overlap on the add ports, then single vectors.
const SCHARR_VECTORS_PER_STEP: [usize; 2] = [4, 1];

/// Interior columns of one single-channel row of
/// [`scharr_spatial_gradient_float`], [`F32x8::LANES`] outputs per vector.
///
/// Each lane runs the scalar kernel's exact sequence (nine products added in
/// `dy`-major order, separate `*` and `+`, no FMA), so the output is
/// bit-identical to the per-pixel loop.
///
/// # Returns
///
/// The first column not written: columns `1..` it are done, the caller's
/// per-pixel loop covers the rest of the row.
fn scharr_row_interior_c1(
    src: &[f32],
    cols: usize,
    r: usize,
    kx: &[[f32; 3]; 3],
    ky: &[[f32; 3]; 3],
    dx_row: &mut [f32],
    dy_row: &mut [f32],
) -> usize {
    const LANES: usize = F32x8::LANES;
    let wx = kx.map(|row| row.map(F32x8::splat));
    let wy = ky.map(|row| row.map(F32x8::splat));
    let end = cols - 1;
    let mut c = 1usize;
    for width in SCHARR_VECTORS_PER_STEP {
        while c + LANES * width <= end {
            let Some((sum_x, sum_y)) = scharr_lanes(src, cols, r, c, width, &wx, &wy) else {
                return c;
            };
            for v in 0..width {
                let cv = c + LANES * v;
                let stored = dx_row
                    .get_mut(cv..)
                    .and_then(|d| sum_x[v].write_to_slice(d))
                    .and_then(|_| dy_row.get_mut(cv..))
                    .and_then(|d| sum_y[v].write_to_slice(d));
                if stored.is_none() {
                    return c;
                }
            }
            c += LANES * width;
        }
    }
    c
}

type ScharrSums = [F32x8; SCHARR_VECTORS_PER_STEP[0]];

/// `width` vectors of [`scharr_row_interior_c1`] sums starting at column `c`
/// of row `r`; `None` if a load runs past `src`.
#[inline(always)]
fn scharr_lanes(
    src: &[f32],
    cols: usize,
    r: usize,
    c: usize,
    width: usize,
    wx: &[[F32x8; 3]; 3],
    wy: &[[F32x8; 3]; 3],
) -> Option<(ScharrSums, ScharrSums)> {
    let mut sum_x = [F32x8::ZERO; SCHARR_VECTORS_PER_STEP[0]];
    let mut sum_y = [F32x8::ZERO; SCHARR_VECTORS_PER_STEP[0]];
    for (dy, (wx_row, wy_row)) in wx.iter().zip(wy).enumerate() {
        let row = (r + dy - 1) * cols + c - 1;
        for (dx, (&wx, &wy)) in wx_row.iter().zip(wy_row).enumerate() {
            for v in 0..width {
                let val = F32x8::from_slice(src.get(row + dx + F32x8::LANES * v..)?)?;
                sum_x[v] += val * wx;
                sum_y[v] += val * wy;
            }
        }
    }
    Some((sum_x, sum_y))
}

/// Compute the first order image derivative in both x and y using a Scharr operator.
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dx` - The destination image for x-derivative with shape (H, W, C).
/// * `dy` - The destination image for y-derivative with shape (H, W, C).
pub fn scharr_spatial_gradient_float<const C: usize>(
    src: &Image<f32, C>,
    dx: &mut Image<f32, C>,
    dy: &mut Image<f32, C>,
) -> Result<(), ImageError> {
    if src.size() != dx.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dx.cols(),
            dx.rows(),
        ));
    }

    if src.size() != dy.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dy.cols(),
            dy.rows(),
        ));
    }

    check_host_pair(src, dx)?;
    check_host_dst(dy)?;

    let (scharr_x, scharr_y) = kernels::normalized_scharr_kernel3();
    let cols = src.cols();

    let src_data = src.as_slice();

    dx.as_slice_mut()
        .par_chunks_mut(cols * C)
        .zip(dy.as_slice_mut().par_chunks_mut(cols * C))
        .enumerate()
        .for_each(|(r, (dx_row, dy_row))| {
            // Single-channel interior rows: vectors cover columns 1..vector_end,
            // so the per-pixel loop visits column 0 and vector_end.. only.
            let vector_end =
                if C == 1 && src.rows() >= 2 && src.cols() >= 2 && r > 0 && r < src.rows() - 1 {
                    scharr_row_interior_c1(src_data, cols, r, &scharr_x, &scharr_y, dx_row, dy_row)
                } else {
                    1
                };
            let (dx_head, dx_tail) = dx_row.split_at_mut(vector_end * C);
            let (dy_head, dy_tail) = dy_row.split_at_mut(vector_end * C);
            dx_head
                .chunks_mut(C)
                .zip(dy_head.chunks_mut(C))
                .take(1)
                .chain(dx_tail.chunks_mut(C).zip(dy_tail.chunks_mut(C)))
                .zip((0..1).chain(vector_end..cols))
                .for_each(|((dx_c, dy_c), c)| {
                    let mut sum_x = [0.0; C];
                    let mut sum_y = [0.0; C];
                    if src.rows() >= 2
                        && src.cols() >= 2
                        && r > 0
                        && r < src.rows() - 1
                        && c > 0
                        && c < src.cols() - 1
                    {
                        for dy in 0..3 {
                            let row = r + dy - 1;
                            for dx in 0..3 {
                                let col = c + dx - 1;
                                for ch in 0..C {
                                    let src_pix_offset = (row * src.cols() + col) * C + ch;
                                    let val = unsafe { *src_data.get_unchecked(src_pix_offset) };
                                    sum_x[ch] += val * scharr_x[dy][dx];
                                    sum_y[ch] += val * scharr_y[dy][dx];
                                }
                            }
                        }
                    } else {
                        for dy in 0..3 {
                            for dx in 0..3 {
                                let row = (r + dy).min(src.rows()).max(1) - 1;
                                let col = (c + dx).min(src.cols()).max(1) - 1;
                                for ch in 0..C {
                                    let src_pix_offset = (row * src.cols() + col) * C + ch;
                                    let val = unsafe { *src_data.get_unchecked(src_pix_offset) };
                                    sum_x[ch] += val * scharr_x[dy][dx];
                                    sum_y[ch] += val * scharr_y[dy][dx];
                                }
                            }
                        }
                    }
                    dx_c.copy_from_slice(&sum_x);
                    dy_c.copy_from_slice(&sum_y);
                });
        });

    Ok(())
}
type GaussianParams = ((usize, usize), (f32, f32));

/// Resolve gaussian parameters to a validated (kernel_size, sigma) pair.
/// Mirrors the auto-compute logic in `gaussian_blur` (f32 path).
fn resolve_gaussian_params(
    kernel_size: (usize, usize),
    sigma: (f32, f32),
) -> Result<GaussianParams, ImageError> {
    let (mut kx, mut ky) = kernel_size;
    let (mut sx, mut sy) = sigma;

    if sy <= 0.0 {
        sy = sx;
    }
    if kx == 0 && sx > 0.0 {
        kx = (2.0 * (4.0 * sx).round() + 1.0) as usize | 1;
    }
    if ky == 0 && sy > 0.0 {
        ky = (2.0 * (4.0 * sy).round() + 1.0) as usize | 1;
    }
    if !(kx > 0 && kx % 2 == 1 && ky > 0 && ky % 2 == 1) {
        return Err(ImageError::InvalidSigmaValue(sx, sy));
    }

    sx = sx.max(0.0);
    sy = sy.max(0.0);
    if sx == 0.0 {
        sx = (kx as f32 - 1.0) / 8.0;
    }
    if sy == 0.0 {
        sy = (ky as f32 - 1.0) / 8.0;
    }

    Ok(((kx, ky), (sx, sy)))
}

/// Gaussian blur for u8 images (NEON-accelerated separable path).
///
/// Same parameter semantics as [`gaussian_blur`] but operates directly on u8,
/// avoiding u8→f32 round-trips. Uses Q8 quantized 1D kernels summing to 256
/// so the final right-shift by 16 produces the clamped u8 result.
///
/// Every kernel size, 3x3 included, uses the Gaussian of the given `sigma`.
/// When both sigmas of a 3x3 kernel quantize to `[64, 128, 64]` (sigma about
/// 0.84 to 0.86), that kernel is the binomial `[1, 2, 1] / 4`, which a faster
/// binomial path computes on aarch64, on x86-64 with AVX2 and on CUDA images
/// (other CPUs use the general path). Its halving adds round up where the
/// general path rounds to nearest, so its output is 0 to 2 levels above the
/// general path's (about 0.75 on average for uniformly random pixels). Against
/// sigmas just outside that range, whose kernels also differ, the output steps
/// by up to 4 levels (about 1 on average for uniformly random pixels).
///
/// A Gaussian whose side taps all round to 0 in Q8 (k = 1, or sigma below
/// about 0.283 at any k, which includes sigma 0 at k = 3: it resolves to
/// 0.25) leaves its axis unchanged.
///
/// * `src` - Source u8 image.
/// * `dst` - Destination u8 image (same size as src).
/// * `kernel_size` - Kernel size (width, height). Must be odd and positive.
///   If zero, it is computed from `sigma`.
/// * `sigma` - Gaussian sigma (sigma_x, sigma_y). If zero, it is computed
///   from `kernel_size`.
pub fn gaussian_blur_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    kernel_size: (usize, usize),
    sigma: (f32, f32),
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    let ((kx, ky), (sx, sy)) = resolve_gaussian_params(kernel_size, sigma)?;
    let path = blur_u8_path(kx, ky, sx, sy);

    // Empty image: nothing to blur.
    if src.cols() == 0 || src.rows() == 0 {
        return Ok(());
    }

    try_device!(src, dst, |stream| match path {
        BlurU8Path::Binomial3 => super::cuda::binomial3_u8_cuda(src, dst, stream),
        BlurU8Path::GeneralQ8 => {
            let ikx = quantize_kernel_256(&kernels::gaussian_kernel_1d(kx, sx));
            let iky = quantize_kernel_256(&kernels::gaussian_kernel_1d(ky, sy));
            super::cuda::separable_blur_u8_cuda(src, dst, q8_taps(&ikx), q8_taps(&iky), stream)
        }
    });
    check_host_pair(src, dst)?;

    // Binomial fast path ([`blur_u8_path`]): one H-pass and one V-pass of
    // halving-adds that stay in u8 (no widen/multiply/pack). Other k=3 sigmas
    // take their own weights below.
    if path == BlurU8Path::Binomial3
        && let Some(blur) = binomial3_cpu::<C>()
    {
        blur(src.as_slice(), dst.as_slice_mut(), src.rows(), src.cols());
        return Ok(());
    }

    let ikx = quantize_kernel_256(&kernels::gaussian_kernel_1d(kx, sx));
    let iky = quantize_kernel_256(&kernels::gaussian_kernel_1d(ky, sy));
    let (ikx, iky) = (q8_taps(&ikx), q8_taps(&iky));

    // Symmetric 7-tap fast path. The Gaussian kernel is always symmetric, so
    // k[i] == k[6-i] and we can pair-sum `s[-i] + s[+i]` before multiplying,
    // collapsing 7 per-lane widening mlas into 4 and halving the critical
    // dependency chain on each accumulator. Triggered by ORB's pre-BRIEF
    // blur (7,7) sigma=2; no sigma gate — the symmetry optimization is
    // quality-neutral vs the general path for any symmetric 7-tap kernel.
    if ikx.len() == 7 && iky.len() == 7 {
        #[cfg(target_arch = "aarch64")]
        {
            gaussian_blur_7x7_sym_u8::<C>(
                src.as_slice(),
                dst.as_slice_mut(),
                src.rows(),
                src.cols(),
                ikx,
                iky,
            );
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if crate::simd::cpu_features().has_avx2 {
            gaussian_blur_7x7_sym_u8_avx2::<C>(
                src.as_slice(),
                dst.as_slice_mut(),
                src.rows(),
                src.cols(),
                ikx,
                iky,
            );
            return Ok(());
        }
    }

    // Symmetric 3x3 Q8 path on AVX2: every k=3 Gaussian the binomial above does
    // not take. The same bytes as the general path below, which has no x86
    // SIMD (see `gaussian_blur_u8_lib` in `bench_filters`).
    #[cfg(target_arch = "x86_64")]
    if ikx.len() == 3 && iky.len() == 3 && crate::simd::cpu_features().has_avx2 {
        gaussian_blur_3x3_sym_u8_avx2::<C>(
            src.as_slice(),
            dst.as_slice_mut(),
            src.rows(),
            src.cols(),
            ikx,
            iky,
        );
        return Ok(());
    }

    // Unified path: per-thread u8 ring buffer (Q8+Q8 decimated).
    //
    // Note: an earlier k=5 register-rolling specialization was tried but
    // consistently ran ~2.8× slower than this general path on A78AE — the
    // column-major writes broke write-combining and the primed H-pass
    // per-column overhead dominated. Removed 2026-04-18.
    separable_blur_u8_striped(
        src.as_slice(),
        dst.as_slice_mut(),
        src.rows(),
        src.cols(),
        C,
        ikx,
        ikx.len() / 2,
        iky,
        iky.len() / 2,
    );

    Ok(())
}
/// Frames below this many pixels are blurred on the calling thread by the
/// 3x3 u8 paths: splitting them over workers costs more than the blur.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const SERIAL_BLUR_PIXELS: usize = 256 * 1024;

/// Frames below this many bytes are blurred on the calling thread by the
/// symmetric 3x3 AVX2 path. Measured against per-worker strips with 4 and 12
/// threads: gray frames gain from strips between 49K and 76K pixels, RGB
/// frames between 19K and 30K pixels, both near 64 KB.
#[cfg(target_arch = "x86_64")]
const SERIAL_SYM3_BYTES: usize = 64 * 1024;

/// Q8 weights of the 7-tap Gaussian that [`gaussian_blur_u8`] uses for
/// `kernel_size = (7, 7)` and this `sigma`.
pub(crate) fn gaussian_kernel_7_q8(sigma: f32) -> [u8; 7] {
    gaussian_kernel_q8::<7>(sigma)
}

/// Serial 7x7 Gaussian blur of a 1-channel u8 plane into `dst` with the
/// caller's row buffers: the same bytes as [`gaussian_blur_u8`] with
/// `kernel_size = (7, 7)` and the sigma `kx`/`ky` came from
/// ([`gaussian_kernel_7_q8`]), without allocating once `ring` and `padded`
/// have grown to the largest plane. The exception is a sigma below about
/// 0.283, whose side taps are all 0: [`gaussian_blur_u8`] then copies the
/// axis (see [`q8_taps`]) while this still scales by 255/256. Its caller,
/// ORB, uses sigma 2.0.
///
/// Returns `false`, leaving `dst` untouched, when this CPU has no 7x7 SIMD
/// path (x86-64 without AVX2); the caller then uses [`gaussian_blur_u8`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn gaussian_blur_7x7_u8_serial(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    kx: &[u8; 7],
    ky: &[u8; 7],
    ring: &mut Vec<u8>,
    padded: &mut Vec<u8>,
) -> bool {
    let (ring_len, padded_len) = (7 * cols, cols + 6);
    if ring.len() < ring_len {
        ring.resize(ring_len, 0);
    }
    if padded.len() < padded_len {
        padded.resize(padded_len, 0);
    }
    let (ring, padded) = (&mut ring[..ring_len], &mut padded[..padded_len]);
    #[cfg(target_arch = "aarch64")]
    {
        blur7_strip_neon::<1>(src, dst, 0, rows, rows, cols, kx, ky, ring, padded);
        true
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !crate::simd::cpu_features().has_avx2 {
            return false;
        }
        let (wx, wy) = (sym_weights::<3>(kx), sym_weights::<3>(ky));
        // SAFETY: AVX2 is present.
        unsafe {
            blur_sym_strip_avx2::<1, 3>(src, dst, 0, rows, rows, cols, &wx, &wy, ring, padded)
        };
        true
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = (src, dst, rows, kx, ky, ring, padded);
        false
    }
}

/// Quantize a float kernel (summing to 1.0) to u8 weights summing to 256.
fn quantize_kernel_256(kernel: &[f32]) -> Vec<u8> {
    let mut ik = vec![0u8; kernel.len()];
    quantize_kernel_256_into(kernel, &mut ik);
    ik
}

/// [`quantize_kernel_256`] into a caller-provided `ik` of the same length.
fn quantize_kernel_256_into(kernel: &[f32], ik: &mut [u8]) {
    debug_assert_eq!(kernel.len(), ik.len());
    let half = kernel.len() / 2;
    for (w, &k) in ik.iter_mut().zip(kernel) {
        *w = (k * 256.0 + 0.5) as u8;
    }
    // Fix rounding: adjust center weight so weights sum to exactly 256
    let sum: u16 = ik.iter().map(|&w| w as u16).sum();
    if sum != 256 {
        let center = ik[half] as i16 + (256 - sum as i16);
        ik[half] = center.clamp(0, 255) as u8;
    }
}

/// The taps the Q8 passes run for `ik`, a [`quantize_kernel_256`] kernel.
///
/// When every side tap rounds to 0, the centre needs all 256 of the weight,
/// which a u8 cannot hold (the quantizer leaves 255, so each pass would scale
/// by 255/256). Such a unit kernel is cut to its centre tap: the Q8 passes run
/// a 1-tap kernel as the identity. Kernels with a non-zero side tap are
/// returned as they are.
///
/// A Gaussian so wide that every tap rounds to 0 (largest weight below 1/512:
/// sigma from about 204.3 with `kernel_size` 0, k = 1635) quantizes to the
/// same `[0, .., 255, .., 0]` and so becomes a copy too, rather than the
/// 255/256 scaling it had; quantizing such kernels is left to #1908.
fn q8_taps(ik: &[u8]) -> &[u8] {
    let half = ik.len() / 2;
    if ik[..half].iter().chain(&ik[half + 1..]).all(|&w| w == 0) {
        &ik[half..=half]
    } else {
        ik
    }
}

/// Q8 weights of the `N`-tap Gaussian for `sigma`, on the stack: the same
/// bytes as `quantize_kernel_256(&kernels::gaussian_kernel_1d(N, sigma))`.
fn gaussian_kernel_q8<const N: usize>(sigma: f32) -> [u8; N] {
    let mut kernel = [0.0f32; N];
    kernels::gaussian_kernel_1d_into(&mut kernel, sigma);
    let mut q = [0u8; N];
    quantize_kernel_256_into(&kernel, &mut q);
    q
}

/// Horizontal pass for a single source row (clamped to image bounds),
/// writing `stride` u8 results (post Q8 shift-right-8) into `dst_row`.
///
/// Uses Q8 split — instead of storing the full Q16 accumulator (u16),
/// we shift by 8 and store u8. This halves the ring-buffer footprint and
/// lets the V-pass reuse the cheap `vmull_u8 / vmlal_u8` path (32 u8 per
/// iter vs 16). The precision cost is ≤1 LSB per pass (≤2 total vs
/// u16-intermediate).
#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn hpass_u8_row(
    src: &[u8],
    src_row_abs: isize,
    rows: usize,
    cols: usize,
    channels: usize,
    stride: usize,
    half_x: usize,
    kernel_x: &[u8],
    #[cfg(target_arch = "aarch64")] kvecs_x: &[std::arch::aarch64::uint8x8_t],
    padded: &mut [u8],
    dst_row: &mut [u8],
) {
    let ksize_x = kernel_x.len();
    let src_r = src_row_abs.max(0).min(rows as isize - 1) as usize;
    let row_src = &src[src_r * stride..(src_r + 1) * stride];
    if ksize_x == 1 {
        // A 1-tap kernel is the identity (see `q8_taps`).
        dst_row.copy_from_slice(row_src);
        return;
    }
    let first_px = &row_src[0..channels];
    let last_px = &row_src[(cols - 1) * channels..cols * channels];
    for i in 0..half_x {
        padded[i * channels..(i + 1) * channels].copy_from_slice(first_px);
        let off = (half_x + cols + i) * channels;
        padded[off..off + channels].copy_from_slice(last_px);
    }
    padded[half_x * channels..(half_x + cols) * channels].copy_from_slice(row_src);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let pp = padded.as_ptr();
        let dp = dst_row.as_mut_ptr();
        let bulk16 = stride & !15;
        let mut j = 0usize;
        while j < bulk16 {
            let s0 = vld1q_u8(pp.add(j));
            let mut acc_lo = vmull_u8(vget_low_u8(s0), kvecs_x[0]);
            let mut acc_hi = vmull_u8(vget_high_u8(s0), kvecs_x[0]);
            for ki in 1..ksize_x {
                let sk = vld1q_u8(pp.add(j + ki * channels));
                acc_lo = vmlal_u8(acc_lo, vget_low_u8(sk), kvecs_x[ki]);
                acc_hi = vmlal_u8(acc_hi, vget_high_u8(sk), kvecs_x[ki]);
            }
            let packed = vcombine_u8(vrshrn_n_u16(acc_lo, 8), vrshrn_n_u16(acc_hi, 8));
            vst1q_u8(dp.add(j), packed);
            j += 16;
        }
        while j < stride {
            let mut a = 0u32;
            for ki in 0..ksize_x {
                a += *pp.add(j + ki * channels) as u32 * kernel_x[ki] as u32;
            }
            *dp.add(j) = ((a + 128) >> 8) as u8;
            j += 1;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for j in 0..stride {
            let mut acc = 0u32;
            for ki in 0..ksize_x {
                acc += padded[j + ki * channels] as u32 * kernel_x[ki] as u32;
            }
            dst_row[j] = ((acc + 128) >> 8) as u8;
        }
    }
}

/// Fused separable blur with per-thread u8 ring buffer (Q8+Q8 decimated).
///
/// For each output row `r`, the V-pass needs H-pass results for source rows
/// `r - half_y ..= r + half_y`. Instead of pre-computing the entire H-pass
/// into a large u16 temp buffer (which busts L2 at 1080p — ~2 MB/thread),
/// we keep a rolling window of exactly `ksize_y` H-passed rows in a ring.
/// The H-pass stores `>>8` of its u16 accumulator, so the ring holds u8
/// (~29 KB at 1080p 5×5, L1-resident). The V-pass reuses the cheap
/// `vmull_u8 / vmlal_u8` path — 32 u8 per iter, half the memory traffic
/// of a u16 ring. The intermediate truncation costs ≤2 LSB of precision
/// vs the full Q16 path; acceptable for image filtering.
///
/// A 1-tap kernel stands for the Q8 unit `[256]` (see [`q8_taps`]) and leaves
/// its axis unchanged.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn separable_blur_u8_striped(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    channels: usize,
    kernel_x: &[u8],
    half_x: usize,
    kernel_y: &[u8],
    half_y: usize,
) {
    if kernel_y.len() == 1 {
        // A 1-tap `kernel_y` is the identity: the H-pass alone, no ring, and
        // with a 1-tap `kernel_x` too, a copy.
        if kernel_x.len() == 1 {
            dst.copy_from_slice(src);
        } else {
            hpass_u8_rows(src, dst, rows, cols, channels, kernel_x, half_x);
        }
        return;
    }
    let stride = cols * channels;
    let ksize_y = kernel_y.len();
    let padded_stride = (cols + 2 * half_x) * channels;

    // One strip per rayon worker — pure parallel partition.
    let nthreads = crate::parallel::current_num_threads().max(1);
    let strip_h = rows.div_ceil(nthreads).max(1).min(rows);

    let strips: Vec<(usize, usize)> = (0..rows)
        .step_by(strip_h)
        .map(|start| (start, (start + strip_h).min(rows)))
        .collect();

    let mut strip_slices: Vec<&mut [u8]> = dst.chunks_mut(strip_h * stride).collect();

    strip_slices.par_iter_mut().zip(strips.par_iter()).for_each(
        |(strip_dst, &(out_start, out_end))| {
            let out_rows = out_end - out_start;

            // u8 ring buffer: `ksize_y` H-passed-and-shifted rows. Source row
            // with absolute index `r` lives at slot `r.rem_euclid(ksize_y)`.
            let ring_len = ksize_y * stride;
            // Zero-initialised (not `set_len` on uninit memory): every slot is
            // written by an H-pass before any V-pass read anyway, and the
            // one-per-strip memset is negligible next to the strip's work.
            let mut ring: Vec<u8> = vec![0u8; ring_len];

            let mut padded = vec![0u8; padded_stride];
            // Tap pointer table sized to the kernel (a fixed `[_; 32]` used to
            // panic for 33+ taps); one small allocation per strip, like the
            // ring buffers above.
            let mut tap_ptrs = vec![std::ptr::null::<u8>(); ksize_y];

            #[cfg(target_arch = "aarch64")]
            let kvecs_x: Vec<_> = kernel_x
                .iter()
                .map(|&w| unsafe { std::arch::aarch64::vdup_n_u8(w) })
                .collect();
            #[cfg(target_arch = "aarch64")]
            let kvecs_y: Vec<_> = kernel_y
                .iter()
                .map(|&w| unsafe { std::arch::aarch64::vdup_n_u8(w) })
                .collect();

            // Prime: H-pass source rows `out_start - half_y .. out_start + half_y`
            // (inclusive) into ring. After this, all taps for output row 0 are resident.
            for k in 0..ksize_y {
                let r_abs = out_start as isize + k as isize - half_y as isize;
                let slot = r_abs.rem_euclid(ksize_y as isize) as usize;
                let dst_row = &mut ring[slot * stride..(slot + 1) * stride];
                hpass_u8_row(
                    src,
                    r_abs,
                    rows,
                    cols,
                    channels,
                    stride,
                    half_x,
                    kernel_x,
                    #[cfg(target_arch = "aarch64")]
                    &kvecs_x,
                    &mut padded,
                    dst_row,
                );
            }

            for oi in 0..out_rows {
                // Evict the oldest tap and install the new one (same ring slot).
                if oi > 0 {
                    let r_new = out_start as isize + oi as isize + half_y as isize;
                    let slot = r_new.rem_euclid(ksize_y as isize) as usize;
                    let dst_row = &mut ring[slot * stride..(slot + 1) * stride];
                    hpass_u8_row(
                        src,
                        r_new,
                        rows,
                        cols,
                        channels,
                        stride,
                        half_x,
                        kernel_x,
                        #[cfg(target_arch = "aarch64")]
                        &kvecs_x,
                        &mut padded,
                        dst_row,
                    );
                }

                // Tap pointers: tap k = src row (out_start + oi - half_y + k),
                // at ring slot `that.rem_euclid(ksize_y)`. The table is sized
                // to the kernel (it used to be a fixed `[_; 32]`, which
                // panicked for kernels of 33+ taps).
                let ring_ptr = ring.as_ptr();
                for (k, tap) in tap_ptrs.iter_mut().enumerate() {
                    let r_abs = out_start as isize + oi as isize - half_y as isize + k as isize;
                    let slot = r_abs.rem_euclid(ksize_y as isize) as usize;
                    // SAFETY: `slot < ksize_y`, so `slot * stride + stride <=
                    // ring.len()`; the pointer stays inside `ring`.
                    *tap = unsafe { ring_ptr.add(slot * stride) };
                }

                let out_row = &mut strip_dst[oi * stride..(oi + 1) * stride];

                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let dp = out_row.as_mut_ptr();
                    let bulk16 = stride & !15;
                    let mut j = 0usize;

                    if ksize_y == 5 {
                        // 32-byte-per-iter V-pass for the common 5-tap case.
                        // Hoisting taps + kernel vectors out of the inner loop
                        // and emitting 10 loads + 10 vmull/vmlal lets the OoO
                        // core overlap 2 independent 16-byte lanes per iter.
                        let t0 = tap_ptrs[0];
                        let t1 = tap_ptrs[1];
                        let t2 = tap_ptrs[2];
                        let t3 = tap_ptrs[3];
                        let t4 = tap_ptrs[4];
                        let k0 = kvecs_y[0];
                        let k1 = kvecs_y[1];
                        let k2 = kvecs_y[2];
                        let k3 = kvecs_y[3];
                        let k4 = kvecs_y[4];
                        let bulk32 = stride & !31;
                        while j < bulk32 {
                            let a0 = vld1q_u8(t0.add(j));
                            let a1 = vld1q_u8(t1.add(j));
                            let a2 = vld1q_u8(t2.add(j));
                            let a3 = vld1q_u8(t3.add(j));
                            let a4 = vld1q_u8(t4.add(j));
                            let b0 = vld1q_u8(t0.add(j + 16));
                            let b1 = vld1q_u8(t1.add(j + 16));
                            let b2 = vld1q_u8(t2.add(j + 16));
                            let b3 = vld1q_u8(t3.add(j + 16));
                            let b4 = vld1q_u8(t4.add(j + 16));
                            let mut al = vmull_u8(vget_low_u8(a0), k0);
                            let mut ah = vmull_u8(vget_high_u8(a0), k0);
                            let mut bl = vmull_u8(vget_low_u8(b0), k0);
                            let mut bh = vmull_u8(vget_high_u8(b0), k0);
                            al = vmlal_u8(al, vget_low_u8(a1), k1);
                            ah = vmlal_u8(ah, vget_high_u8(a1), k1);
                            bl = vmlal_u8(bl, vget_low_u8(b1), k1);
                            bh = vmlal_u8(bh, vget_high_u8(b1), k1);
                            al = vmlal_u8(al, vget_low_u8(a2), k2);
                            ah = vmlal_u8(ah, vget_high_u8(a2), k2);
                            bl = vmlal_u8(bl, vget_low_u8(b2), k2);
                            bh = vmlal_u8(bh, vget_high_u8(b2), k2);
                            al = vmlal_u8(al, vget_low_u8(a3), k3);
                            ah = vmlal_u8(ah, vget_high_u8(a3), k3);
                            bl = vmlal_u8(bl, vget_low_u8(b3), k3);
                            bh = vmlal_u8(bh, vget_high_u8(b3), k3);
                            al = vmlal_u8(al, vget_low_u8(a4), k4);
                            ah = vmlal_u8(ah, vget_high_u8(a4), k4);
                            bl = vmlal_u8(bl, vget_low_u8(b4), k4);
                            bh = vmlal_u8(bh, vget_high_u8(b4), k4);
                            vst1q_u8(
                                dp.add(j),
                                vcombine_u8(vrshrn_n_u16(al, 8), vrshrn_n_u16(ah, 8)),
                            );
                            vst1q_u8(
                                dp.add(j + 16),
                                vcombine_u8(vrshrn_n_u16(bl, 8), vrshrn_n_u16(bh, 8)),
                            );
                            j += 32;
                        }
                        while j < bulk16 {
                            let s0 = vld1q_u8(t0.add(j));
                            let s1 = vld1q_u8(t1.add(j));
                            let s2 = vld1q_u8(t2.add(j));
                            let s3 = vld1q_u8(t3.add(j));
                            let s4 = vld1q_u8(t4.add(j));
                            let mut al = vmull_u8(vget_low_u8(s0), k0);
                            let mut ah = vmull_u8(vget_high_u8(s0), k0);
                            al = vmlal_u8(al, vget_low_u8(s1), k1);
                            ah = vmlal_u8(ah, vget_high_u8(s1), k1);
                            al = vmlal_u8(al, vget_low_u8(s2), k2);
                            ah = vmlal_u8(ah, vget_high_u8(s2), k2);
                            al = vmlal_u8(al, vget_low_u8(s3), k3);
                            ah = vmlal_u8(ah, vget_high_u8(s3), k3);
                            al = vmlal_u8(al, vget_low_u8(s4), k4);
                            ah = vmlal_u8(ah, vget_high_u8(s4), k4);
                            vst1q_u8(
                                dp.add(j),
                                vcombine_u8(vrshrn_n_u16(al, 8), vrshrn_n_u16(ah, 8)),
                            );
                            j += 16;
                        }
                    } else {
                        // 16 u8 per iter, using vmull/vmlal u8 — same pattern as H-pass.
                        while j < bulk16 {
                            let t0 = tap_ptrs[0];
                            let s0 = vld1q_u8(t0.add(j));
                            let mut acc_lo = vmull_u8(vget_low_u8(s0), kvecs_y[0]);
                            let mut acc_hi = vmull_u8(vget_high_u8(s0), kvecs_y[0]);
                            for ki in 1..ksize_y {
                                let tk = tap_ptrs[ki];
                                let sk = vld1q_u8(tk.add(j));
                                acc_lo = vmlal_u8(acc_lo, vget_low_u8(sk), kvecs_y[ki]);
                                acc_hi = vmlal_u8(acc_hi, vget_high_u8(sk), kvecs_y[ki]);
                            }
                            let packed =
                                vcombine_u8(vrshrn_n_u16(acc_lo, 8), vrshrn_n_u16(acc_hi, 8));
                            vst1q_u8(dp.add(j), packed);
                            j += 16;
                        }
                    }

                    while j < stride {
                        let mut acc = 0u32;
                        for ki in 0..ksize_y {
                            acc += *tap_ptrs[ki].add(j) as u32 * kernel_y[ki] as u32;
                        }
                        *dp.add(j) = ((acc + 128) >> 8) as u8;
                        j += 1;
                    }
                }

                #[cfg(not(target_arch = "aarch64"))]
                {
                    for (j, out) in out_row.iter_mut().enumerate() {
                        let mut acc = 0u32;
                        for (&tp, &kw) in tap_ptrs.iter().zip(kernel_y) {
                            // SAFETY: each tap points at a `stride`-byte ring
                            // row and `j < stride`.
                            acc += unsafe { *tp.add(j) } as u32 * kw as u32;
                        }
                        *out = ((acc + 128) >> 8) as u8;
                    }
                }
            }
        },
    );
}

/// [`separable_blur_u8_striped`] with a 1-tap `kernel_y`: the H-pass alone,
/// from each source row straight into its `dst` row.
fn hpass_u8_rows(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    channels: usize,
    kernel_x: &[u8],
    half_x: usize,
) {
    let stride = cols * channels;
    #[cfg(target_arch = "aarch64")]
    let kvecs_x: Vec<_> = kernel_x
        .iter()
        // SAFETY: NEON is architectural on aarch64; register-only op.
        .map(|&w| unsafe { std::arch::aarch64::vdup_n_u8(w) })
        .collect();
    dst.par_chunks_mut(stride).enumerate().for_each_init(
        || vec![0u8; (cols + 2 * half_x) * channels],
        |padded, (r, dst_row)| {
            hpass_u8_row(
                src,
                r as isize,
                rows,
                cols,
                channels,
                stride,
                half_x,
                kernel_x,
                #[cfg(target_arch = "aarch64")]
                &kvecs_x,
                padded,
                dst_row,
            )
        },
    );
}

/// 3x3 binomial Gaussian approximation for u8 using halving-add cascades.
///
/// Convolves the image with a single separable pass of [1,2,1]/4 per axis.
/// The 3-tap pass is `(a + 2b + c + 2) / 4`, computed via
/// `vrhaddq_u8(vrhaddq_u8(a,b), vrhaddq_u8(b,c))`. This yields
/// `(a + 2b + c + 3) / 4`, within ±1 LSB of the true 3x3 binomial — the same
/// trick OpenCV uses in its `cv2.GaussianBlur(sigma=0)` fast path.
///
/// Parallelized by row chunks; each worker keeps a rolling 3-row ring of H-passed
/// rows in ~10-20 KB of L1 so the tmp buffer never hits DRAM.
#[cfg(target_arch = "aarch64")]
fn gaussian_blur_3x3_binomial_u8<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
) {
    let stride = cols * C;

    // Small image: single-thread to skip rayon overhead.
    if rows * cols < SERIAL_BLUR_PIXELS {
        binomial_blur_chunk_3x3::<C>(src, dst, rows, cols, 0, rows);
        return;
    }

    // Row-chunked parallelism. Each chunk does its own H-pass with 2-row overlap
    // at boundaries (redundant work is O(rows/chunk), negligible).
    let n_threads = crate::parallel::current_num_threads().max(1);
    let chunk_rows = rows.div_ceil(n_threads).max(16);

    dst.par_chunks_mut(chunk_rows * stride)
        .enumerate()
        .for_each(|(chunk_idx, dst_chunk)| {
            let start = chunk_idx * chunk_rows;
            let end = (start + dst_chunk.len() / stride).min(rows);
            binomial_blur_chunk_3x3::<C>(src, dst_chunk, rows, cols, start, end);
        });
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn binomial_blur_chunk_3x3<const C: usize>(
    src: &[u8],
    dst_chunk: &mut [u8],
    rows: usize,
    cols: usize,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }
    let stride = cols * C;
    // 3-row ring. Fits in L1 for row up to ~10K pixels.
    let mut ring = vec![0u8; 3 * stride];

    let hprow = |y: usize, out: &mut [u8]| {
        let src_row = &src[y * stride..y * stride + stride];
        hpass_binomial_row::<C>(src_row, out, cols);
    };

    // Prefill ring[0] = H(start - 1 clamped), ring[1] = H(start).
    {
        let (r0, rest) = ring.split_at_mut(stride);
        let (r1, _r2) = rest.split_at_mut(stride);
        hprow(start.saturating_sub(1), r0);
        hprow(start, r1);
    }

    for (i, drow) in dst_chunk.chunks_exact_mut(stride).enumerate() {
        let y = start + i;
        let yp1 = (y + 1).min(rows - 1);
        let new_slot = (i + 2) % 3;
        // Write ring[new_slot] = H(yp1)
        let (new_lo, new_hi) = (new_slot * stride, new_slot * stride + stride);
        hprow(yp1, &mut ring[new_lo..new_hi]);

        // Read top=H(y-1), mid=H(y), bot=H(yp1) for V-pass
        let ring_view: &[u8] = &ring;
        let top_slot = i % 3;
        let mid_slot = (i + 1) % 3;
        let bot_slot = new_slot;
        let top = &ring_view[top_slot * stride..top_slot * stride + stride];
        let mid = &ring_view[mid_slot * stride..mid_slot * stride + stride];
        let bot = &ring_view[bot_slot * stride..bot_slot * stride + stride];
        vpass_binomial_row(top, mid, bot, drow);

        // If y is the last row, bot must already equal mid (yp1 clamps).
        // If i == 0 and start == 0, top must equal mid (y-1 clamps to 0).
        // Both are handled by our saturating_sub / min calls above.
        let _ = end;
    }
}

/// H-pass [1,2,1]/4 on one row. Edge pixels replicate.
/// For interleaved C-channel RGB storage, byte-strided by C gives per-channel neighbors.
#[cfg(target_arch = "aarch64")]
#[inline]
fn hpass_binomial_row<const C: usize>(src: &[u8], dst: &mut [u8], cols: usize) {
    use std::arch::aarch64::*;
    let stride = cols * C;

    // First pixel: left neighbor replicates to self.
    for c in 0..C {
        let a = src[c] as u16;
        let b = a;
        // Clamp right neighbor: when cols==1, stride==C, so right neighbor is self.
        let d = if stride > C { src[C + c] as u16 } else { b };
        dst[c] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
    }

    // Middle bytes: compute (src[i-C] + 2*src[i] + src[i+C] + 2) / 4 per byte.
    unsafe {
        let mut i = C;
        // Vector bulk: need i >= C and i + 16 + C <= stride.
        while i + 16 + C <= stride {
            let a = vld1q_u8(src.as_ptr().add(i - C));
            let b = vld1q_u8(src.as_ptr().add(i));
            let d = vld1q_u8(src.as_ptr().add(i + C));
            let ab = vrhaddq_u8(a, b);
            let bd = vrhaddq_u8(b, d);
            let out = vrhaddq_u8(ab, bd);
            vst1q_u8(dst.as_mut_ptr().add(i), out);
            i += 16;
        }
        // Scalar tail up to stride - C (last pixel handled below).
        while i + C < stride {
            let a = src[i - C] as u16;
            let b = src[i] as u16;
            let d = src[i + C] as u16;
            dst[i] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
            i += 1;
        }
    }

    // Last pixel: right neighbor replicates to self.
    // When cols==1, stride==C, so left neighbor is also self (same pixel).
    for c in 0..C {
        let a = if stride > C {
            src[stride - 2 * C + c] as u16
        } else {
            src[c] as u16
        };
        let b = src[stride - C + c] as u16;
        let d = b;
        dst[stride - C + c] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
    }
}

/// V-pass [1,2,1]/4 between 3 rows. All rows same length; byte-wise halving adds.
#[cfg(target_arch = "aarch64")]
#[inline]
fn vpass_binomial_row(top: &[u8], mid: &[u8], bot: &[u8], dst: &mut [u8]) {
    use std::arch::aarch64::*;
    let stride = dst.len();
    unsafe {
        let mut i = 0;
        while i + 16 <= stride {
            let a = vld1q_u8(top.as_ptr().add(i));
            let b = vld1q_u8(mid.as_ptr().add(i));
            let d = vld1q_u8(bot.as_ptr().add(i));
            let ab = vrhaddq_u8(a, b);
            let bd = vrhaddq_u8(b, d);
            let out = vrhaddq_u8(ab, bd);
            vst1q_u8(dst.as_mut_ptr().add(i), out);
            i += 16;
        }
        while i < stride {
            let a = top[i] as u16;
            let b = mid[i] as u16;
            let d = bot[i] as u16;
            dst[i] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
            i += 1;
        }
    }
}

/// Symmetric 7-tap Gaussian blur, u8, Q8 quantized.
///
/// Exploits kernel symmetry (`k[i] == k[6-i]`) by computing the three pair
/// sums `s[-3]+s[+3]`, `s[-2]+s[+2]`, `s[-1]+s[+1]` in u16 before the multiply.
/// Each accumulator runs 1 mul + 3 mlas (vs 7 mlas in the general path), so
/// the per-accumulator latency chain drops from ~7 to ~4 multiply-steps —
/// measured ~1.5× speedup at 1080p 1-channel over the general Q8+Q8 path.
///
/// `kx` and `ky` are the Q8 kernels from `quantize_kernel_256` (length 7,
/// sum 256). Result is bit-identical to the general path within 1 LSB
/// (same Q8+Q8 shift semantics).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn gaussian_blur_7x7_sym_u8<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    kx: &[u8],
    ky: &[u8],
) {
    debug_assert_eq!(kx.len(), 7);
    debug_assert_eq!(ky.len(), 7);

    let stride = cols * C;
    const KSIZE: usize = 7;
    const HALF: usize = 3;
    let padded_stride = (cols + 2 * HALF) * C;

    let nthreads = crate::parallel::current_num_threads().max(1);
    let strip_h = rows.div_ceil(nthreads).max(1).min(rows);
    let strips: Vec<(usize, usize)> = (0..rows)
        .step_by(strip_h)
        .map(|s| (s, (s + strip_h).min(rows)))
        .collect();
    let mut strip_slices: Vec<&mut [u8]> = dst.chunks_mut(strip_h * stride).collect();

    strip_slices.par_iter_mut().zip(strips.par_iter()).for_each(
        |(strip_dst, &(out_start, out_end))| {
            // Zero-initialised: see `separable_blur_u8_striped`.
            let mut ring: Vec<u8> = vec![0u8; KSIZE * stride];
            let mut padded = vec![0u8; padded_stride];
            blur7_strip_neon::<C>(
                src,
                strip_dst,
                out_start,
                out_end,
                rows,
                cols,
                kx,
                ky,
                &mut ring,
                &mut padded,
            );
        },
    );
}

/// One output strip `[out_start, out_end)` of the symmetric 7x7 blur, with
/// the caller's ring (`7 * cols * C` bytes) and padded-row (`(cols + 6) * C`
/// bytes) buffers; every ring row is written before it is read.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn blur7_strip_neon<const C: usize>(
    src: &[u8],
    strip_dst: &mut [u8],
    out_start: usize,
    out_end: usize,
    rows: usize,
    cols: usize,
    kx: &[u8],
    ky: &[u8],
    ring: &mut [u8],
    padded: &mut [u8],
) {
    // Four unique weights: outer, mid-outer, mid-inner, center.
    let (kx0, kx1, kx2, kx3) = (kx[0] as u16, kx[1] as u16, kx[2] as u16, kx[3] as u16);
    let (ky0, ky1, ky2, ky3) = (ky[0] as u16, ky[1] as u16, ky[2] as u16, ky[3] as u16);
    let stride = cols * C;
    const KSIZE: usize = 7;
    const HALF: usize = 3;
    let out_rows = out_end - out_start;

    // Prime: H-pass rows [out_start - HALF, out_start + HALF] into the ring.
    for k in 0..KSIZE {
        let r_abs = out_start as isize + k as isize - HALF as isize;
        let slot = r_abs.rem_euclid(KSIZE as isize) as usize;
        let dst_row = &mut ring[slot * stride..(slot + 1) * stride];
        hpass_sym7_row::<C>(
            src, r_abs, rows, cols, stride, kx0, kx1, kx2, kx3, padded, dst_row,
        );
    }

    for oi in 0..out_rows {
        if oi > 0 {
            let r_new = out_start as isize + oi as isize + HALF as isize;
            let slot = r_new.rem_euclid(KSIZE as isize) as usize;
            let dst_row = &mut ring[slot * stride..(slot + 1) * stride];
            hpass_sym7_row::<C>(
                src, r_new, rows, cols, stride, kx0, kx1, kx2, kx3, padded, dst_row,
            );
        }

        let ring_ptr = ring.as_ptr();
        let mut tap_ptrs: [*const u8; KSIZE] = [std::ptr::null(); KSIZE];
        for (k, slot_ptr) in tap_ptrs.iter_mut().enumerate() {
            let r_abs = out_start as isize + oi as isize - HALF as isize + k as isize;
            let slot = r_abs.rem_euclid(KSIZE as isize) as usize;
            *slot_ptr = unsafe { ring_ptr.add(slot * stride) };
        }

        let out_row = &mut strip_dst[oi * stride..(oi + 1) * stride];
        unsafe {
            use std::arch::aarch64::*;
            let dp = out_row.as_mut_ptr();
            let t0 = tap_ptrs[0];
            let t1 = tap_ptrs[1];
            let t2 = tap_ptrs[2];
            let t3 = tap_ptrs[3];
            let t4 = tap_ptrs[4];
            let t5 = tap_ptrs[5];
            let t6 = tap_ptrs[6];
            let bulk16 = stride & !15;
            let mut j = 0usize;
            while j < bulk16 {
                let s0 = vld1q_u8(t0.add(j));
                let s1 = vld1q_u8(t1.add(j));
                let s2 = vld1q_u8(t2.add(j));
                let s3 = vld1q_u8(t3.add(j));
                let s4 = vld1q_u8(t4.add(j));
                let s5 = vld1q_u8(t5.add(j));
                let s6 = vld1q_u8(t6.add(j));
                let p0_lo = vaddl_u8(vget_low_u8(s0), vget_low_u8(s6));
                let p1_lo = vaddl_u8(vget_low_u8(s1), vget_low_u8(s5));
                let p2_lo = vaddl_u8(vget_low_u8(s2), vget_low_u8(s4));
                let c_lo = vmovl_u8(vget_low_u8(s3));
                let p0_hi = vaddl_u8(vget_high_u8(s0), vget_high_u8(s6));
                let p1_hi = vaddl_u8(vget_high_u8(s1), vget_high_u8(s5));
                let p2_hi = vaddl_u8(vget_high_u8(s2), vget_high_u8(s4));
                let c_hi = vmovl_u8(vget_high_u8(s3));
                let mut al = vmulq_n_u16(p0_lo, ky0);
                let mut ah = vmulq_n_u16(p0_hi, ky0);
                al = vmlaq_n_u16(al, p1_lo, ky1);
                ah = vmlaq_n_u16(ah, p1_hi, ky1);
                al = vmlaq_n_u16(al, p2_lo, ky2);
                ah = vmlaq_n_u16(ah, p2_hi, ky2);
                al = vmlaq_n_u16(al, c_lo, ky3);
                ah = vmlaq_n_u16(ah, c_hi, ky3);
                let packed = vcombine_u8(vrshrn_n_u16(al, 8), vrshrn_n_u16(ah, 8));
                vst1q_u8(dp.add(j), packed);
                j += 16;
            }
            while j < stride {
                let a = *t0.add(j) as u32 + *t6.add(j) as u32;
                let b = *t1.add(j) as u32 + *t5.add(j) as u32;
                let c = *t2.add(j) as u32 + *t4.add(j) as u32;
                let d = *t3.add(j) as u32;
                let acc = a * ky0 as u32 + b * ky1 as u32 + c * ky2 as u32 + d * ky3 as u32;
                *dp.add(j) = ((acc + 128) >> 8) as u8;
                j += 1;
            }
        }
    }
}

/// Horizontal pass for the symmetric 7-tap path. Writes Q8-shifted u8 into `dst_row`.
/// Same padding scheme as `hpass_u8_row` (replicate edge pixels by HALF on each side).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
fn hpass_sym7_row<const C: usize>(
    src: &[u8],
    src_row_abs: isize,
    rows: usize,
    cols: usize,
    stride: usize,
    k0: u16,
    k1: u16,
    k2: u16,
    k3: u16,
    padded: &mut [u8],
    dst_row: &mut [u8],
) {
    use std::arch::aarch64::*;
    const HALF: usize = 3;

    let src_r = src_row_abs.max(0).min(rows as isize - 1) as usize;
    let row_src = &src[src_r * stride..(src_r + 1) * stride];
    let first_px = &row_src[0..C];
    let last_px = &row_src[(cols - 1) * C..cols * C];
    for i in 0..HALF {
        padded[i * C..(i + 1) * C].copy_from_slice(first_px);
        let off = (HALF + cols + i) * C;
        padded[off..off + C].copy_from_slice(last_px);
    }
    padded[HALF * C..(HALF + cols) * C].copy_from_slice(row_src);

    unsafe {
        let pp = padded.as_ptr();
        let dp = dst_row.as_mut_ptr();
        let bulk16 = stride & !15;
        let mut j = 0usize;
        while j < bulk16 {
            let s_m3 = vld1q_u8(pp.add(j));
            let s_m2 = vld1q_u8(pp.add(j + C));
            let s_m1 = vld1q_u8(pp.add(j + 2 * C));
            let s_p0 = vld1q_u8(pp.add(j + 3 * C));
            let s_p1 = vld1q_u8(pp.add(j + 4 * C));
            let s_p2 = vld1q_u8(pp.add(j + 5 * C));
            let s_p3 = vld1q_u8(pp.add(j + 6 * C));
            let p0_lo = vaddl_u8(vget_low_u8(s_m3), vget_low_u8(s_p3));
            let p1_lo = vaddl_u8(vget_low_u8(s_m2), vget_low_u8(s_p2));
            let p2_lo = vaddl_u8(vget_low_u8(s_m1), vget_low_u8(s_p1));
            let c_lo = vmovl_u8(vget_low_u8(s_p0));
            let p0_hi = vaddl_u8(vget_high_u8(s_m3), vget_high_u8(s_p3));
            let p1_hi = vaddl_u8(vget_high_u8(s_m2), vget_high_u8(s_p2));
            let p2_hi = vaddl_u8(vget_high_u8(s_m1), vget_high_u8(s_p1));
            let c_hi = vmovl_u8(vget_high_u8(s_p0));
            let mut al = vmulq_n_u16(p0_lo, k0);
            let mut ah = vmulq_n_u16(p0_hi, k0);
            al = vmlaq_n_u16(al, p1_lo, k1);
            ah = vmlaq_n_u16(ah, p1_hi, k1);
            al = vmlaq_n_u16(al, p2_lo, k2);
            ah = vmlaq_n_u16(ah, p2_hi, k2);
            al = vmlaq_n_u16(al, c_lo, k3);
            ah = vmlaq_n_u16(ah, c_hi, k3);
            let packed = vcombine_u8(vrshrn_n_u16(al, 8), vrshrn_n_u16(ah, 8));
            vst1q_u8(dp.add(j), packed);
            j += 16;
        }
        while j < stride {
            let a = *pp.add(j) as u32 + *pp.add(j + 6 * C) as u32;
            let b = *pp.add(j + C) as u32 + *pp.add(j + 5 * C) as u32;
            let c = *pp.add(j + 2 * C) as u32 + *pp.add(j + 4 * C) as u32;
            let d = *pp.add(j + 3 * C) as u32;
            let acc = a * k0 as u32 + b * k1 as u32 + c * k2 as u32 + d * k3 as u32;
            *dp.add(j) = ((acc + 128) >> 8) as u8;
            j += 1;
        }
    }
}

// =============================================================================
// AVX2 ports of the binomial-5x5 and symmetric-7x7 Gaussian fast paths.
//
// `vrhaddq_u8(a, b)` (rounded halving add) translates exactly to
// `_mm256_avg_epu8(a, b)` — both compute `(a + b + 1) >> 1` per byte, so the
// 5x5 binomial pyramid lifts one-for-one.
//
// For the symmetric 7-tap path, u8→u16 widening uses
// `_mm256_unpacklo/hi_epi8(x, 0)`, multiply-accumulate stays in u16, and pack
// back via `_mm256_packus_epi16(lo, hi)` — the unpack/pack pair is
// lane-symmetric on AVX2, so no `_mm256_permute4x64_epi64` correction is
// needed.
// =============================================================================

#[cfg(target_arch = "x86_64")]
fn gaussian_blur_3x3_binomial_u8_avx2<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
) {
    let stride = cols * C;

    if rows * cols < SERIAL_BLUR_PIXELS {
        binomial_blur_chunk_3x3_avx2::<C>(src, dst, rows, cols, 0, rows);
        return;
    }

    let n_threads = crate::parallel::current_num_threads().max(1);
    let chunk_rows = rows.div_ceil(n_threads).max(16);

    dst.par_chunks_mut(chunk_rows * stride)
        .enumerate()
        .for_each(|(chunk_idx, dst_chunk)| {
            let start = chunk_idx * chunk_rows;
            let end = (start + dst_chunk.len() / stride).min(rows);
            binomial_blur_chunk_3x3_avx2::<C>(src, dst_chunk, rows, cols, start, end);
        });
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn binomial_blur_chunk_3x3_avx2<const C: usize>(
    src: &[u8],
    dst_chunk: &mut [u8],
    rows: usize,
    cols: usize,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }
    let stride = cols * C;
    let mut ring = vec![0u8; 3 * stride];

    let hprow = |y: usize, out: &mut [u8]| {
        let src_row = &src[y * stride..y * stride + stride];
        unsafe { hpass_binomial_row_avx2::<C>(src_row, out, cols) };
    };

    {
        let (r0, rest) = ring.split_at_mut(stride);
        let (r1, _r2) = rest.split_at_mut(stride);
        hprow(start.saturating_sub(1), r0);
        hprow(start, r1);
    }

    for (i, drow) in dst_chunk.chunks_exact_mut(stride).enumerate() {
        let y = start + i;
        let yp1 = (y + 1).min(rows - 1);
        let new_slot = (i + 2) % 3;
        let (new_lo, new_hi) = (new_slot * stride, new_slot * stride + stride);
        hprow(yp1, &mut ring[new_lo..new_hi]);

        let ring_view: &[u8] = &ring;
        let top_slot = i % 3;
        let mid_slot = (i + 1) % 3;
        let bot_slot = new_slot;
        let top = &ring_view[top_slot * stride..top_slot * stride + stride];
        let mid = &ring_view[mid_slot * stride..mid_slot * stride + stride];
        let bot = &ring_view[bot_slot * stride..bot_slot * stride + stride];
        unsafe { vpass_binomial_row_avx2(top, mid, bot, drow) };

        let _ = end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hpass_binomial_row_avx2<const C: usize>(src: &[u8], dst: &mut [u8], cols: usize) {
    use std::arch::x86_64::*;
    let stride = cols * C;

    // First pixel: replicate left neighbor.
    for c in 0..C {
        let a = src[c] as u16;
        let b = a;
        // Clamp right neighbor: when cols==1, stride==C, so right neighbor is self.
        let d = if stride > C { src[C + c] as u16 } else { b };
        dst[c] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
    }

    let mut i = C;
    while i + 32 + C <= stride {
        let a = _mm256_loadu_si256(src.as_ptr().add(i - C) as *const __m256i);
        let b = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
        let d = _mm256_loadu_si256(src.as_ptr().add(i + C) as *const __m256i);
        let ab = _mm256_avg_epu8(a, b);
        let bd = _mm256_avg_epu8(b, d);
        let out = _mm256_avg_epu8(ab, bd);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
        i += 32;
    }
    while i + C < stride {
        let a = src[i - C] as u16;
        let b = src[i] as u16;
        let d = src[i + C] as u16;
        dst[i] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
        i += 1;
    }

    // Last pixel: replicate right neighbor.
    // When cols==1, stride==C, so left neighbor is also self (same pixel).
    for c in 0..C {
        let a = if stride > C {
            src[stride - 2 * C + c] as u16
        } else {
            src[c] as u16
        };
        let b = src[stride - C + c] as u16;
        let d = b;
        dst[stride - C + c] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn vpass_binomial_row_avx2(top: &[u8], mid: &[u8], bot: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let stride = dst.len();
    let mut i = 0;
    while i + 32 <= stride {
        let a = _mm256_loadu_si256(top.as_ptr().add(i) as *const __m256i);
        let b = _mm256_loadu_si256(mid.as_ptr().add(i) as *const __m256i);
        let d = _mm256_loadu_si256(bot.as_ptr().add(i) as *const __m256i);
        let ab = _mm256_avg_epu8(a, b);
        let bd = _mm256_avg_epu8(b, d);
        let out = _mm256_avg_epu8(ab, bd);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
        i += 32;
    }
    while i < stride {
        let a = top[i] as u16;
        let b = mid[i] as u16;
        let d = bot[i] as u16;
        dst[i] = ((((a + b + 1) >> 1) + ((b + d + 1) >> 1) + 1) >> 1) as u8;
        i += 1;
    }
}

// =============================================================================
// Symmetric 3x3 and 7x7 Q8 blur, x86_64 AVX2.
//
// One implementation for both sizes, generic over the half-width `HALF` (1 or
// 3): weights `[k0, .., k_HALF, .., k0]`, replicate borders, a Q8 H-pass
// rounded to u8 (`(acc + 128) >> 8`), then a Q8 V-pass over a `2 * HALF + 1`
// row ring, rounded the same way. Per output byte that is the arithmetic of
// `separable_blur_u8_striped` (the general path, which has no x86 SIMD), so
// the bytes are identical. The Q8 weights sum to at most 256, so every
// accumulator is at most 255 * 256 + 128 and fits in u16.
// =============================================================================

/// The symmetric 3x3 blur on AVX2: k=3 Gaussians that do not take the
/// `[1, 2, 1] / 4` binomial path.
#[cfg(target_arch = "x86_64")]
fn gaussian_blur_3x3_sym_u8_avx2<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    kx: &[u8],
    ky: &[u8],
) {
    gaussian_blur_sym_u8_avx2::<C, 1>(src, dst, rows, cols, kx, ky);
}

/// The symmetric 7x7 blur on AVX2.
#[cfg(target_arch = "x86_64")]
fn gaussian_blur_7x7_sym_u8_avx2<const C: usize>(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    kx: &[u8],
    ky: &[u8],
) {
    gaussian_blur_sym_u8_avx2::<C, 3>(src, dst, rows, cols, kx, ky);
}

/// Largest half-width the symmetric AVX2 blur takes (7x7).
#[cfg(target_arch = "x86_64")]
const SYM_MAX_HALF: usize = 3;

/// The `HALF + 1` unique Q8 weights `[k0, .., k_HALF]` of a symmetric
/// `2 * HALF + 1` kernel, widened to u16; entries past `HALF` are unused.
#[cfg(target_arch = "x86_64")]
fn sym_weights<const HALF: usize>(k: &[u8]) -> [u16; SYM_MAX_HALF + 1] {
    debug_assert_eq!(k.len(), 2 * HALF + 1);
    std::array::from_fn(|i| if i <= HALF { k[i] as u16 } else { 0 })
}

#[cfg(target_arch = "x86_64")]
fn gaussian_blur_sym_u8_avx2<const C: usize, const HALF: usize>(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    cols: usize,
    kx: &[u8],
    ky: &[u8],
) {
    use crate::parallel::prelude::*;
    const { assert!(HALF >= 1 && HALF <= SYM_MAX_HALF) };

    let ksize = 2 * HALF + 1;
    let stride = cols * C;
    let padded_stride = (cols + 2 * HALF) * C;
    let (wx, wy) = (sym_weights::<HALF>(kx), sym_weights::<HALF>(ky));

    // 3x3 below `SERIAL_SYM3_BYTES`: one strip on the calling thread, since
    // fanning a small frame out to every worker costs more than the blur. The
    // 7x7 keeps its per-worker strips at every size (its mid-size frames gain
    // from them).
    let nthreads = if HALF == 1 && rows * cols * C < SERIAL_SYM3_BYTES {
        1
    } else {
        crate::parallel::current_num_threads().max(1)
    };
    let strip_h = rows.div_ceil(nthreads).max(1).min(rows);
    let strips: Vec<(usize, usize)> = (0..rows)
        .step_by(strip_h)
        .map(|s| (s, (s + strip_h).min(rows)))
        .collect();
    let mut strip_slices: Vec<&mut [u8]> = dst.chunks_mut(strip_h * stride).collect();

    strip_slices.par_iter_mut().zip(strips.par_iter()).for_each(
        |(strip_dst, &(out_start, out_end))| {
            // Zero-initialised: see `separable_blur_u8_striped`.
            let mut ring: Vec<u8> = vec![0u8; ksize * stride];
            let mut padded = vec![0u8; padded_stride];
            // SAFETY: the caller dispatched here after checking AVX2.
            unsafe {
                blur_sym_strip_avx2::<C, HALF>(
                    src,
                    strip_dst,
                    out_start,
                    out_end,
                    rows,
                    cols,
                    &wx,
                    &wy,
                    &mut ring,
                    &mut padded,
                )
            };
        },
    );
}

/// One output strip `[out_start, out_end)` of the symmetric blur, with the
/// caller's ring (`(2 * HALF + 1) * cols * C` bytes) and padded-row
/// (`(cols + 2 * HALF) * C` bytes) buffers; every ring row is written before
/// it is read.
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn blur_sym_strip_avx2<const C: usize, const HALF: usize>(
    src: &[u8],
    strip_dst: &mut [u8],
    out_start: usize,
    out_end: usize,
    rows: usize,
    cols: usize,
    wx: &[u16; SYM_MAX_HALF + 1],
    wy: &[u16; SYM_MAX_HALF + 1],
    ring: &mut [u8],
    padded: &mut [u8],
) {
    let ksize = 2 * HALF + 1;
    let stride = cols * C;
    let out_rows = out_end - out_start;
    let slot_of = |r_abs: isize| r_abs.rem_euclid(ksize as isize) as usize;

    for k in 0..ksize {
        let r_abs = out_start as isize + k as isize - HALF as isize;
        let slot = slot_of(r_abs);
        let dst_row = &mut ring[slot * stride..(slot + 1) * stride];
        // SAFETY: AVX2 is guaranteed by this function's contract.
        unsafe { hpass_sym_row_avx2::<C, HALF>(src, r_abs, rows, cols, wx, padded, dst_row) };
    }

    for oi in 0..out_rows {
        if oi > 0 {
            let r_new = out_start as isize + oi as isize + HALF as isize;
            let slot = slot_of(r_new);
            let dst_row = &mut ring[slot * stride..(slot + 1) * stride];
            // SAFETY: AVX2 is guaranteed by this function's contract.
            unsafe { hpass_sym_row_avx2::<C, HALF>(src, r_new, rows, cols, wx, padded, dst_row) };
        }

        let ring_ptr = ring.as_ptr();
        let mut tap_ptrs = [std::ptr::null::<u8>(); 2 * SYM_MAX_HALF + 1];
        for (k, slot_ptr) in tap_ptrs.iter_mut().take(ksize).enumerate() {
            let r_abs = out_start as isize + oi as isize - HALF as isize + k as isize;
            // SAFETY: the slot is below `ksize`, so the row lies inside `ring`
            // (`ksize * stride` bytes).
            *slot_ptr = unsafe { ring_ptr.add(slot_of(r_abs) * stride) };
        }

        let out_row = &mut strip_dst[oi * stride..(oi + 1) * stride];
        // SAFETY: AVX2 is guaranteed by this function's contract; the first
        // `ksize` tap pointers and `out_row` cover `stride` bytes.
        unsafe { vpass_sym_row_avx2::<HALF>(&tap_ptrs, out_row.as_mut_ptr(), stride, wy) };
    }
}

/// `sum_t (row[-t] + row[+t]) * k_t + row[0] * k_HALF` on 32 bytes at a time,
/// in u16 lanes, rounded Q8; `at(o)` loads the 32 bytes of tap offset `o` in
/// `0..=2 * HALF`. Inlined into both passes.
///
/// # Safety
///
/// The CPU must support AVX2, and `at` must only perform in-bounds loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sym_q8_avx2<const HALF: usize>(
    at: impl Fn(usize) -> std::arch::x86_64::__m256i,
    w: &[u16; SYM_MAX_HALF + 1],
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    // Lane-symmetric unpack, so packus at the end restores byte order.
    let widen = |v: __m256i| (_mm256_unpacklo_epi8(v, zero), _mm256_unpackhi_epi8(v, zero));
    let (c_lo, c_hi) = widen(at(HALF));
    let kc = _mm256_set1_epi16(w[HALF] as i16);
    let mut acc_lo = _mm256_setzero_si256();
    let mut acc_hi = _mm256_setzero_si256();
    for (t, &wt) in w.iter().enumerate().take(HALF) {
        let (a_lo, a_hi) = widen(at(t));
        let (b_lo, b_hi) = widen(at(2 * HALF - t));
        let kv = _mm256_set1_epi16(wt as i16);
        acc_lo = _mm256_add_epi16(acc_lo, _mm256_mullo_epi16(_mm256_add_epi16(a_lo, b_lo), kv));
        acc_hi = _mm256_add_epi16(acc_hi, _mm256_mullo_epi16(_mm256_add_epi16(a_hi, b_hi), kv));
    }
    acc_lo = _mm256_add_epi16(acc_lo, _mm256_mullo_epi16(c_lo, kc));
    acc_hi = _mm256_add_epi16(acc_hi, _mm256_mullo_epi16(c_hi, kc));
    let round = _mm256_set1_epi16(128);
    acc_lo = _mm256_srli_epi16(_mm256_add_epi16(acc_lo, round), 8);
    acc_hi = _mm256_srli_epi16(_mm256_add_epi16(acc_hi, round), 8);
    _mm256_packus_epi16(acc_lo, acc_hi)
}

/// The scalar twin of [`sym_q8_avx2`] for one byte, for the row tails.
#[cfg(target_arch = "x86_64")]
#[inline]
fn sym_q8_scalar<const HALF: usize>(at: impl Fn(usize) -> u8, w: &[u16; SYM_MAX_HALF + 1]) -> u8 {
    let mut acc = at(HALF) as u32 * w[HALF] as u32;
    for (t, &wt) in w.iter().enumerate().take(HALF) {
        acc += (at(t) as u32 + at(2 * HALF - t) as u32) * wt as u32;
    }
    ((acc + 128) >> 8) as u8
}

/// V-pass of one output row from the `2 * HALF + 1` ring rows in `tap_ptrs`.
///
/// # Safety
///
/// The CPU must support AVX2; the first `2 * HALF + 1` pointers and `dp` must
/// each cover `stride` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn vpass_sym_row_avx2<const HALF: usize>(
    tap_ptrs: &[*const u8; 2 * SYM_MAX_HALF + 1],
    dp: *mut u8,
    stride: usize,
    w: &[u16; SYM_MAX_HALF + 1],
) {
    use std::arch::x86_64::*;
    let bulk32 = stride & !31;
    let mut j = 0usize;
    while j < bulk32 {
        // SAFETY: `j + 32 <= stride` and every tap row covers `stride` bytes.
        let v = unsafe {
            sym_q8_avx2::<HALF>(
                |o| _mm256_loadu_si256(tap_ptrs[o].add(j) as *const __m256i),
                w,
            )
        };
        // SAFETY: `dp` covers `stride` bytes.
        unsafe { _mm256_storeu_si256(dp.add(j) as *mut __m256i, v) };
        j += 32;
    }
    while j < stride {
        // SAFETY: `j < stride` for every tap row and for `dp`.
        unsafe { *dp.add(j) = sym_q8_scalar::<HALF>(|o| *tap_ptrs[o].add(j), w) };
        j += 1;
    }
}

/// H-pass of source row `src_row_abs` (clamped: replicate border) into
/// `dst_row`, through the replicate-padded copy in `padded`.
///
/// # Safety
///
/// The CPU must support AVX2; `padded` must hold `(cols + 2 * HALF) * C`
/// bytes and `dst_row` `cols * C`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hpass_sym_row_avx2<const C: usize, const HALF: usize>(
    src: &[u8],
    src_row_abs: isize,
    rows: usize,
    cols: usize,
    w: &[u16; SYM_MAX_HALF + 1],
    padded: &mut [u8],
    dst_row: &mut [u8],
) {
    use std::arch::x86_64::*;
    let stride = cols * C;
    let src_r = src_row_abs.max(0).min(rows as isize - 1) as usize;
    let row_src = &src[src_r * stride..(src_r + 1) * stride];
    let first_px = &row_src[0..C];
    let last_px = &row_src[(cols - 1) * C..cols * C];
    for i in 0..HALF {
        padded[i * C..(i + 1) * C].copy_from_slice(first_px);
        let off = (HALF + cols + i) * C;
        padded[off..off + C].copy_from_slice(last_px);
    }
    padded[HALF * C..(HALF + cols) * C].copy_from_slice(row_src);

    let pp = padded.as_ptr();
    let dp = dst_row.as_mut_ptr();
    let bulk32 = stride & !31;
    let mut j = 0usize;
    while j < bulk32 {
        // SAFETY: tap `o` reads `pp[j + o*C .. j + o*C + 32]`, inside `padded`
        // since `j + 32 <= stride` and `o * C <= 2 * HALF * C`.
        let v = unsafe {
            sym_q8_avx2::<HALF>(
                |o| _mm256_loadu_si256(pp.add(j + o * C) as *const __m256i),
                w,
            )
        };
        // SAFETY: `dst_row` covers `stride` bytes.
        unsafe { _mm256_storeu_si256(dp.add(j) as *mut __m256i, v) };
        j += 32;
    }
    while j < stride {
        dst_row[j] = sym_q8_scalar::<HALF>(|o| padded[j + o * C], w);
        j += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Through the public entry point, on a frame above `SERIAL_SYM3_BYTES`
    /// (so the frame is split into strips, each priming its own ring): the
    /// symmetric AVX2 dispatch gives the general path's bytes.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gaussian_blur_u8_sym_dispatch_matches_general_on_large_frames() -> Result<(), ImageError> {
        fn check<const C: usize>(k: usize, sx: f32, sy: f32) -> Result<(), ImageError> {
            let size = ImageSize {
                width: 601,
                height: 450,
            };
            let n = size.width * size.height * C;
            let px: Vec<u8> = (0..n).map(|i| ((i * 2654435761usize) >> 9) as u8).collect();
            let src = Image::<u8, C>::new(size, px)?;
            let mut dst = Image::<u8, C>::from_size_val(size, 0)?;
            gaussian_blur_u8(&src, &mut dst, (k, k), (sx, sy))?;
            let ikx = quantize_kernel_256(&kernels::gaussian_kernel_1d(k, sx));
            let iky = quantize_kernel_256(&kernels::gaussian_kernel_1d(k, sy));
            let mut want = vec![0u8; n];
            separable_blur_u8_striped(
                src.as_slice(),
                &mut want,
                size.height,
                size.width,
                C,
                &ikx,
                k / 2,
                &iky,
                k / 2,
            );
            assert_eq!(
                dst.as_slice(),
                want.as_slice(),
                "k {k} sigma ({sx}, {sy}) C {C}"
            );
            Ok(())
        }
        const { assert!(601 * 450 >= SERIAL_SYM3_BYTES) };
        // A pinned pool, so the frame is split into strips on any runner.
        let pool = crate::parallel::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("thread pool");
        pool.install(|| {
            for (k, sx, sy) in [(3, 2.0, 2.0), (3, 0.3, 1.5), (7, 1.5, 1.5), (7, 2.0, 0.8)] {
                check::<1>(k, sx, sy)?;
                check::<3>(k, sx, sy)?;
            }
            Ok(())
        })
    }

    /// The AVX2 symmetric 3x3 and 7x7 paths (one generic implementation) must
    /// give the general Q8 path's bytes, for widths below and above one 32-byte
    /// vector, 1-px rows/columns, C = 1/3/4.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gaussian_blur_sym_avx2_matches_general_q8() {
        if !crate::simd::cpu_features().has_avx2 {
            return;
        }
        fn check<const C: usize>(w: usize, h: usize, sigma: f32) {
            let n = w * h * C;
            let src: Vec<u8> = (0..n).map(|i| ((i * 2654435761usize) >> 9) as u8).collect();
            let k = quantize_kernel_256(&kernels::gaussian_kernel_1d(3, sigma));
            let mut simd = vec![0u8; n];
            let mut general = vec![0u8; n];
            gaussian_blur_3x3_sym_u8_avx2::<C>(&src, &mut simd, h, w, &k, &k);
            separable_blur_u8_striped(&src, &mut general, h, w, C, &k, 1, &k, 1);
            assert_eq!(simd, general, "3x3 {w}x{h}x{C} sigma {sigma}");

            let k7 = quantize_kernel_256(&kernels::gaussian_kernel_1d(7, sigma));
            gaussian_blur_7x7_sym_u8_avx2::<C>(&src, &mut simd, h, w, &k7, &k7);
            separable_blur_u8_striped(&src, &mut general, h, w, C, &k7, 3, &k7, 3);
            assert_eq!(simd, general, "7x7 {w}x{h}x{C} sigma {sigma}");
        }
        for sigma in [0.6f32, 1.0, 1.2, 2.0] {
            for (w, h) in [
                (1usize, 1usize),
                (1, 7),
                (7, 1),
                (5, 4),
                (31, 9),
                (33, 17),
                (67, 43),
                (161, 97),
            ] {
                check::<1>(w, h, sigma);
                check::<3>(w, h, sigma);
                check::<4>(w, h, sigma);
            }
        }
    }

    /// Independent per-pixel Scharr for one channel: every output reads its
    /// nine taps with replicated borders and adds the products in `dy`-major
    /// order, the order of the library kernel, so the two agree bit for bit.
    fn scharr_c1_reference(src: &[f32], width: usize, height: usize) -> (Vec<f32>, Vec<f32>) {
        let (kx, ky) = kernels::normalized_scharr_kernel3();
        let mut dx = vec![0.0f32; width * height];
        let mut dy = vec![0.0f32; width * height];
        for (i, (out_x, out_y)) in dx.iter_mut().zip(dy.iter_mut()).enumerate() {
            let (x, y) = (i % width, i / width);
            let (mut sum_x, mut sum_y) = (0.0f32, 0.0f32);
            for j in 0..3 {
                let sy = (y + j).clamp(1, height) - 1;
                for k in 0..3 {
                    let sx = (x + k).clamp(1, width) - 1;
                    let val = src[sy * width + sx];
                    sum_x += val * kx[j][k];
                    sum_y += val * ky[j][k];
                }
            }
            (*out_x, *out_y) = (sum_x, sum_y);
        }
        (dx, dy)
    }

    /// The single-channel vector rows, the per-pixel tail and the borders
    /// must match the per-pixel reference bit for bit (no FMA anywhere).
    #[test]
    fn test_scharr_float_vector_matches_scalar_bits() -> Result<(), ImageError> {
        let mut state = 0x2545_f491_u32;
        for (width, height) in [(2, 2), (3, 5), (9, 4), (17, 9), (94, 60), (752, 480)] {
            let size = ImageSize { width, height };
            let plane: Vec<f32> = (0..width * height)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state % 25_500) as f32 / 100.0
                })
                .collect();
            let (expected_dx, expected_dy) = scharr_c1_reference(&plane, width, height);
            let src = Image::<f32, 1>::new(size, plane)?;
            let mut dx = Image::<f32, 1>::from_size_val(size, 0.0)?;
            let mut dy = Image::<f32, 1>::from_size_val(size, 0.0)?;
            scharr_spatial_gradient_float(&src, &mut dx, &mut dy)?;
            for i in 0..width * height {
                // formatted only on failure: a `format!` per pixel was most of this test
                let (x, y) = (dx.as_slice()[i].to_bits(), dy.as_slice()[i].to_bits());
                assert_eq!(x, expected_dx[i].to_bits(), "{width}x{height} at {i}");
                assert_eq!(y, expected_dy[i].to_bits(), "{width}x{height} at {i}");
            }
        }
        Ok(())
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_gaussian_blur_7x7_sym_matches_general() {
        // Deterministic pseudo-random u8 image, odd-width non-multiple-of-16 to
        // exercise both the vector and scalar-tail branches.
        let rows = 37usize;
        let cols = 83usize;
        let mut src = vec![0u8; rows * cols];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(2654435761)) >> 24) as u8;
        }

        let sx = 2.0f32;
        let sy = 2.0f32;
        let ikx = quantize_kernel_256(&kernels::gaussian_kernel_1d(7, sx));
        let iky = quantize_kernel_256(&kernels::gaussian_kernel_1d(7, sy));

        let mut sym = vec![0u8; rows * cols];
        gaussian_blur_7x7_sym_u8::<1>(&src, &mut sym, rows, cols, &ikx, &iky);

        let mut r#gen = vec![0u8; rows * cols];
        separable_blur_u8_striped(&src, &mut r#gen, rows, cols, 1, &ikx, 3, &iky, 3);

        // Symmetric path computes pair sums before multiplying; general path
        // accumulates one tap at a time. The final Q8+Q8 result is identical
        // because addition is associative in u16 and neither path overflows
        // (kernel sums to 256, inputs ≤ 255, so pre-shift acc ≤ 256·255 < 2^16).
        assert_eq!(
            sym, r#gen,
            "7x7 symmetric path must match general Q8+Q8 path"
        );
    }

    /// Verify that gaussian_blur_u8 with k=5 produces the same result as the
    /// general separable path with the correctly-quantized 5-tap Gaussian kernel.
    /// Previously a 3x3 binomial fast-path was incorrectly dispatched for k=5.
    #[test]
    fn test_gaussian_blur_5x5_matches_general() -> Result<(), ImageError> {
        let rows = 37usize;
        let cols = 83usize;
        let n = rows * cols;
        let mut src_data = vec![0u8; n];
        for (i, v) in src_data.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(2654435761)) >> 24) as u8;
        }
        let src_img = Image::<u8, 1>::new(
            ImageSize {
                width: cols,
                height: rows,
            },
            src_data.clone(),
        )?;
        let mut dst_5x5 = Image::<u8, 1>::from_size_val(
            ImageSize {
                width: cols,
                height: rows,
            },
            0u8,
        )?;
        gaussian_blur_u8(&src_img, &mut dst_5x5, (5, 5), (1.0, 1.0))?;

        // General path reference (same as what gaussian_blur_u8 falls through to now).
        let ikx = quantize_kernel_256(&kernels::gaussian_kernel_1d(5, 1.0));
        let iky = ikx.clone();
        let mut r#gen = vec![0u8; n];
        separable_blur_u8_striped(&src_data, &mut r#gen, rows, cols, 1, &ikx, 2, &iky, 2);

        assert_eq!(
            dst_5x5.as_slice(),
            r#gen.as_slice(),
            "5x5 gaussian_blur_u8 must match general separable path"
        );
        Ok(())
    }

    /// The 3x3 binomial fast path is 0 to 2 LSB above the general Q8+Q8
    /// separable path with the binomial's own weights `[64, 128, 64]` (the
    /// bound the `gaussian_blur_u8` rustdoc states), for random data, C = 1
    /// and 3, widths that are not a multiple of the vector width (vector body
    /// + scalar tail) and the borders.
    #[test]
    fn test_gaussian_blur_3x3_binomial_matches_general() {
        fn check<const C: usize>(rows: usize, cols: usize) {
            let Some(binomial) = binomial3_cpu::<C>() else {
                eprintln!("skipped: this CPU runs no binomial path");
                return;
            };
            let n = rows * cols * C;
            let src: Vec<u8> = (0..n)
                .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
                .collect();
            let mut binom = vec![0u8; n];
            binomial(&src, &mut binom, rows, cols);

            let k = BINOMIAL3_Q8;
            let mut general = vec![0u8; n];
            separable_blur_u8_striped(&src, &mut general, rows, cols, C, &k, 1, &k, 1);

            // Each pass of halving adds is 0 or 1 above the Q8 pass, which
            // rounds to nearest: two passes are 0 to 2 above.
            for (i, (&b, &g)) in binom.iter().zip(&general).enumerate() {
                assert!(
                    (0..=2).contains(&(b as i16 - g as i16)),
                    "3x3 binomial {b} vs general Q8+Q8 {g} at byte {i} (C={C})"
                );
            }
        }
        check::<1>(37, 83);
        check::<3>(17, 45);
    }

    /// Blurs a `width`x`height` ramp at sigma 0.85, the binomial's own
    /// kernel, through the public entry point.
    fn blur_3x3_binomial(width: usize, height: usize) -> Result<(), ImageError> {
        let size = ImageSize { width, height };
        let px = (0..width * height).map(|i| (i * 50) as u8).collect();
        let src = Image::<u8, 1>::new(size, px)?;
        let mut dst = Image::<u8, 1>::from_size_val(size, 0u8)?;
        assert_eq!(blur_u8_path(3, 3, 0.85, 0.85), BlurU8Path::Binomial3);
        gaussian_blur_u8(&src, &mut dst, (3, 3), (0.85, 0.85))
    }

    /// 1-column image must not panic in the 3x3 binomial H-pass, where this
    /// CPU runs one: with stride == C the "right neighbor" access src[C+c]
    /// would be out of bounds.
    #[test]
    fn test_gaussian_blur_3x3_binomial_1col() -> Result<(), ImageError> {
        blur_3x3_binomial(1, 5)
    }

    /// 1-row image must not panic in the 3x3 binomial V-pass, where this CPU
    /// runs one.
    #[test]
    fn test_gaussian_blur_3x3_binomial_1row() -> Result<(), ImageError> {
        blur_3x3_binomial(5, 1)
    }

    /// The 3-tap kernels are the sampled, normalised Gaussian `exp(-x²/2σ²)`
    /// at x = -1, 0, 1 (values to 4 decimals). Their Q8 side weights are
    /// within half a step (1/512) of them; the centre weight, which takes up
    /// the side weights' rounding so the sum is 256, within one step.
    #[test]
    fn gaussian_kernel_3_matches_reference() {
        for (sigma, want) in [
            (0.6f32, [0.1664f32, 0.6672, 0.1664]),
            (0.7, [0.2095, 0.5811, 0.2095]),
            (1.0, [0.2741, 0.4519, 0.2741]),
            (1.2, [0.2928, 0.4144, 0.2928]),
        ] {
            let k = kernels::gaussian_kernel_1d(3, sigma);
            let q = gaussian_kernel_q8::<3>(sigma);
            for i in 0..3 {
                assert!(
                    (k[i] - want[i]).abs() < 5e-5,
                    "sigma {sigma} tap {i}: {} vs {}",
                    k[i],
                    want[i]
                );
                let step = if i == 1 { 1.0 / 256.0 } else { 1.0 / 512.0 };
                assert!(
                    (q[i] as f32 / 256.0 - want[i]).abs() <= step + 5e-5,
                    "sigma {sigma} tap {i}: Q8 {} vs {}",
                    q[i],
                    want[i]
                );
            }
        }
    }

    /// The stack Q8 kernels that pick the blur path are the bytes of the
    /// allocating `quantize_kernel_256(&gaussian_kernel_1d(..))` that the
    /// general path blurs with, over a dense sigma sweep and extreme sigmas.
    #[test]
    fn gaussian_kernel_q8_matches_quantize_kernel_256() {
        let sweep = (1..=40_000).map(|i| i as f32 * 1e-4);
        for sigma in sweep.chain([0.0, 10.0, 100.0, 1e6, f32::MAX]) {
            let want3 = quantize_kernel_256(&kernels::gaussian_kernel_1d(3, sigma));
            assert_eq!(
                gaussian_kernel_q8::<3>(sigma)[..],
                want3[..],
                "sigma {sigma}"
            );
            let want7 = quantize_kernel_256(&kernels::gaussian_kernel_1d(7, sigma));
            assert_eq!(gaussian_kernel_7_q8(sigma)[..], want7[..], "sigma {sigma}");
        }
    }

    /// `blur_u8_path` takes the binomial only for a 3x3 kernel whose two Q8
    /// kernels are `[64, 128, 64]`: one sigma interval around 0.85, and no
    /// other kernel size or sigma.
    #[test]
    fn blur_u8_path_binomial_only_for_its_kernel() {
        let mut binomial = Vec::new();
        for i in 0..=10_000 {
            let sigma = 0.5 + i as f32 * 1e-4;
            let path = blur_u8_path(3, 3, sigma, sigma);
            let exact = gaussian_kernel_q8::<3>(sigma) == BINOMIAL3_Q8;
            assert_eq!(path == BlurU8Path::Binomial3, exact, "sigma {sigma}");
            if exact {
                binomial.push((i, sigma));
            }
        }
        let ((first, lo), (last, hi)) = (binomial[0], binomial[binomial.len() - 1]);
        assert_eq!(binomial.len(), last - first + 1, "one sigma interval");
        assert!(lo > 0.83 && hi < 0.87, "binomial sigmas [{lo}, {hi}]");
        for (kx, ky, sx, sy) in [
            (3, 3, 0.85, 1.0),
            (3, 3, 1.0, 0.85),
            (3, 3, 0.6, 0.6),
            (3, 3, 1.0, 1.0),
            (3, 3, 1.2, 1.2),
            (3, 5, 0.85, 0.85),
            (5, 3, 0.85, 0.85),
            (5, 5, 0.85, 0.85),
        ] {
            assert_eq!(
                blur_u8_path(kx, ky, sx, sy),
                BlurU8Path::GeneralQ8,
                "k ({kx}, {ky}) sigma ({sx}, {sy})"
            );
        }
    }

    /// A 3x3 blur follows sigma: a blurred impulse matches the f32
    /// `gaussian_blur` with the same arguments to within 2 levels at every
    /// pixel, for sigmas across [0.6, 1.2], the binomial's 0.85 included.
    #[test]
    fn gaussian_blur_u8_k3_follows_sigma() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 9,
            height: 9,
        };
        let mut px = vec![0u8; 81];
        px[40] = 255;
        let src = Image::<u8, 1>::new(size, px.clone())?;
        let srcf = Image::<f32, 1>::new(size, px.iter().map(|&v| v as f32).collect())?;
        let sigmas = (0..=12).map(|i| 0.6 + i as f32 * 0.05).chain([0.85]);
        for sigma in sigmas {
            let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
            gaussian_blur_u8(&src, &mut dst, (3, 3), (sigma, sigma))?;
            let mut dstf = Image::<f32, 1>::from_size_val(size, 0.0)?;
            gaussian_blur(&srcf, &mut dstf, (3, 3), (sigma, sigma))?;
            for (i, (&u, &f)) in dst.as_slice().iter().zip(dstf.as_slice()).enumerate() {
                assert!(
                    (u as f32 - f).abs() <= 2.0,
                    "sigma {sigma}, pixel {i}: u8 {u} vs f32 {f}"
                );
            }
        }
        Ok(())
    }

    /// An empty image has nothing to blur, but a bad kernel size is still an error.
    #[test]
    fn box_blur_u8_empty_image() -> Result<(), ImageError> {
        for (width, height) in [(0, 5), (5, 0)] {
            let size = ImageSize { width, height };
            let src = Image::<u8, 1>::from_size_val(size, 0)?;
            let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
            for k in [1, 3, 5] {
                box_blur_u8(&src, &mut dst, (k, k))?;
            }
            assert!(box_blur_u8(&src, &mut dst, (2, 2)).is_err());
        }
        Ok(())
    }

    #[test]
    fn test_box_blur_fast() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let img = Image::new(size, (0..25).map(|x| x as f32).collect())?;
        let mut dst = Image::<_, 1>::from_size_val(size, 0.0)?;

        // Sigma 1 is one 3x3 box. On a ramp only the replicated border changes.
        box_blur_fast(&img, &mut dst, (1.0, 1.0))?;

        let ramp = [1.0 / 3.0, 1.0, 2.0, 3.0, 11.0 / 3.0];
        for (i, &value) in dst.as_slice().iter().enumerate() {
            let expected = 5.0 * ramp[i / 5] + ramp[i % 5];
            assert!(
                (value - expected).abs() < 1e-5,
                "pixel {i}: {value} vs {expected}"
            );
        }

        Ok(())
    }

    /// Blur a centred unit impulse.
    fn box_blur_fast_impulse(size: ImageSize, sigma: (f32, f32)) -> Result<Vec<f32>, ImageError> {
        let mut img = Image::<f32, 1>::from_size_val(size, 0.0)?;
        img.as_slice_mut()[size.height / 2 * size.width + size.width / 2] = 1.0;
        let mut dst = Image::<f32, 1>::from_size_val(size, 0.0)?;
        box_blur_fast(&img, &mut dst, sigma)?;
        Ok(dst.as_slice().to_vec())
    }

    #[test]
    fn test_box_blur_fast_width_one_keeps_impulse() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 3,
            height: 3,
        };
        let out = box_blur_fast_impulse(size, (0.5, 0.5))?;
        assert_eq!(out, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn test_box_blur_fast_impulse_support() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 9,
            height: 7,
        };
        // Sigma 1 has box widths 1, 1, 3 and sigma 0.5 only width 1.
        for (sigma, x_radius, y_radius) in
            [((1.0, 1.0), 1, 1), ((1.0, 0.5), 1, 0), ((0.5, 1.0), 0, 1)]
        {
            let weight = 1.0 / ((2 * x_radius + 1) * (2 * y_radius + 1)) as f32;
            let out = box_blur_fast_impulse(size, sigma)?;
            for (i, &value) in out.iter().enumerate() {
                let inside = (i % 9).abs_diff(4) <= x_radius && (i / 9).abs_diff(3) <= y_radius;
                let expected = if inside { weight } else { 0.0 };
                assert!(
                    (value - expected).abs() < 1e-6,
                    "sigma {sigma:?}, pixel {i}: {value} vs {expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_box_blur_fast_impulse_variance() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 33,
            height: 33,
        };
        let out = box_blur_fast_impulse(size, (3.0, 3.0))?;
        let variance: f32 = out
            .iter()
            .enumerate()
            .map(|(i, &value)| value * (i % 33).abs_diff(16).pow(2) as f32)
            .sum();
        // Widths 5, 5, 7: a box of width w has variance (w^2 - 1) / 12.
        assert!((variance - 8.0).abs() < 1e-3, "variance {variance}");
        Ok(())
    }

    #[test]
    fn test_gaussian_blur() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let img = Image::new(size, (0..25).map(|x| x as f32).collect())?;

        let mut dst = Image::<_, 1>::from_size_val(size, 0.0)?;

        gaussian_blur(&img, &mut dst, (3, 3), (0.5, 0.5))?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[
                0.57097936, 1.4260278, 2.3195207, 3.213014, 3.5739717,
                4.5739717, 5.999999, 7.0, 7.999999, 7.9349294,
                9.041435, 10.999999, 12.0, 12.999998, 12.402394,
                13.5089, 15.999998, 17.0, 17.999996, 16.86986,
                15.58594, 18.230816, 19.124311, 20.017801, 18.588936,
            ]
        );
        Ok(())
    }

    #[test]
    fn test_gaussian_blur_autocompute_ksize() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let img = Image::new(size, (0..25).map(|x| x as f32).collect())?;

        let mut dst = Image::<_, 1>::from_size_val(size, 0.0)?;

        gaussian_blur(&img, &mut dst, (0, 0), (0.5, 0.5))?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[0.573374, 1.4282724, 2.3214629, 3.2134287, 3.5740836,
              4.5745554, 5.999999, 7.000791, 7.997888, 7.9328527,
              9.039831, 10.997623, 11.999999, 12.996041, 12.399015,
              13.500337, 15.989445, 16.992872, 17.987333, 16.858635,
              15.576923, 18.21976, 19.117384, 20.004917, 18.577633,
            ]
        );
        Ok(())
    }

    #[test]
    fn test_gaussian_blur_autocompute_sigmas() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let img = Image::new(size, (0..25).map(|x| x as f32).collect())?;

        let mut dst = Image::<_, 1>::from_size_val(size, 0.0)?;

        gaussian_blur(&img, &mut dst, (3, 3), (0.0, 0.0))?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[0.002010752, 1.001341, 2.001006, 3.0006707, 3.9986594,
              4.998659, 6.0, 7.0000005, 8.0, 8.996648,
              9.996984, 11.0, 12.000002, 13.0, 13.994974,
              14.995307, 16.0, 17.0, 18.000002, 18.9933,
              19.985254, 20.991283, 21.990952, 22.990616, 23.981903,
            ]
        );

        gaussian_blur(&img, &mut dst, (1, 1), (0.0, 0.0))?;
        assert_eq!(dst.as_slice(), img.as_slice());

        // A single tap leaves its axis unchanged. Only the other axis blurs.
        let k = kernels::gaussian_kernel_1d(3, 0.25);
        let mut expected = Image::from_size_val(size, 0.0)?;
        gaussian_blur(&img, &mut dst, (1, 3), (0.0, 0.0))?;
        separable_filter(&img, &mut expected, &[1.0], &k)?;
        assert_eq!(dst.as_slice(), expected.as_slice());

        gaussian_blur(&img, &mut dst, (3, 1), (0.0, 0.0))?;
        separable_filter(&img, &mut expected, &k, &[1.0])?;
        assert_eq!(dst.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn test_spatial_gradient() -> Result<(), ImageError> {
        // First, define a type alias for the function signature
        type FilterFunction =
            fn(&Image<f32, 2>, &mut Image<f32, 2>, &mut Image<f32, 2>) -> Result<(), ImageError>;

        // Then, define a type for the test tuple
        type TestCase = (FilterFunction, &'static str);

        // Now use these types in the static array
        static TEST_FUNCTIONS: &[TestCase] = &[
            (spatial_gradient_float, "spatial_gradient_float"),
            (
                spatial_gradient_float_parallel_row,
                "spatial_gradient_float_parallel_row",
            ),
            (
                spatial_gradient_float_parallel,
                "spatial_gradient_float_parallel",
            ),
        ];

        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let img = Image::<f32, 2>::new(
            size,
            (0..25).flat_map(|x| [x as f32, x as f32 + 25.0]).collect(),
        )?;
        for (test_fn, fn_name) in TEST_FUNCTIONS {
            let mut dx = Image::<_, 2>::from_size_val(size, 0.0)?;
            let mut dy = Image::<_, 2>::from_size_val(size, 0.0)?;

            test_fn(&img, &mut dx, &mut dy)?;

            #[rustfmt::skip]
            assert_eq!(
                dx.channel(0)?.as_slice(),
                &[
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000
                ],
                "{fn_name} dx channel(0)",
            );

            #[rustfmt::skip]
            assert_eq!(
                dx.channel(1)?.as_slice(),
                &[
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000,
                    0.5000, 1.0000, 1.0000, 1.0000, 0.5000
                ],
                "{fn_name} dx channel(1)",
            );

            #[rustfmt::skip]
            assert_eq!(
                dy.channel(0)?.as_slice(),
                &[
                    2.5000, 2.5000, 2.5000, 2.5000, 2.5000,
                    5.0000, 5.0000, 5.0000, 5.0000, 5.0000,
                    5.0000, 5.0000, 5.0000, 5.0000, 5.0000,
                    5.0000, 5.0000, 5.0000, 5.0000, 5.0000,
                    2.5000, 2.5000, 2.5000, 2.5000, 2.5000
                ],
                "{fn_name} dy channel(0)",
            );

            #[rustfmt::skip]
            assert_eq!(
                dy.channel(1)?.as_slice(),
                &[
                    2.5000, 2.5000, 2.5000, 2.5000, 2.5000,
                    5.0000, 5.0000, 5.0000, 5.0000, 5.0000,
                    5.0000, 5.0000, 5.0000, 5.0000, 5.0000,
                    5.0000, 5.0000, 5.0000, 5.0000, 5.0000,
                    2.5000, 2.5000, 2.5000, 2.5000, 2.5000
                ],
                "{fn_name} dy channel(1)",
            );
        }

        Ok(())
    }

    #[test]
    fn test_scharr_spatial_gradient() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let img = Image::<f32, 2>::new(
            size,
            (0..25).flat_map(|x| [x as f32, x as f32 + 25.0]).collect(),
        )?;

        let mut dx = Image::<_, 2>::from_size_val(size, 0.0)?;
        let mut dy = Image::<_, 2>::from_size_val(size, 0.0)?;

        scharr_spatial_gradient_float(&img, &mut dx, &mut dy)?;

        assert_eq!(dx.channel(0)?.as_slice()[12], 1.0000); // 1.0 change per x-pixel
        assert_eq!(dy.channel(0)?.as_slice()[12], 5.0000); // 5.0 change per y-pixel (width=5)

        Ok(())
    }
}

#[cfg(test)]
mod gaussian_u8_regression_tests {
    use kornia_image::{Image, ImageError, ImageSize};

    /// A `size` image of `C`-channel noise from a fixed LCG.
    fn noise<const C: usize>(size: ImageSize) -> Result<Image<u8, C>, ImageError> {
        let mut s = 0x2545_f491_u32;
        let px = (0..size.width * size.height * C)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect();
        Image::new(size, px)
    }

    /// One Q8 pass of `k` along x (`horizontal`) or y, replicate border.
    fn q8_pass_1d<const C: usize>(src: &Image<u8, C>, k: &[u8], horizontal: bool) -> Vec<u8> {
        let (cols, rows, half) = (src.cols() as isize, src.rows() as isize, k.len() / 2);
        let mut out = vec![0u8; src.as_slice().len()];
        for (i, o) in out.iter_mut().enumerate() {
            let (px, ch) = (i / C, i % C);
            let (r, c) = ((px / src.cols()) as isize, (px % src.cols()) as isize);
            let acc: u32 = k
                .iter()
                .enumerate()
                .map(|(t, &w)| {
                    let d = t as isize - half as isize;
                    let (r, c) = if horizontal {
                        (r, (c + d).clamp(0, cols - 1))
                    } else {
                        ((r + d).clamp(0, rows - 1), c)
                    };
                    src.as_slice()[(r * cols + c) as usize * C + ch] as u32 * w as u32
                })
                .sum();
            *o = ((acc + 128) >> 8) as u8;
        }
        out
    }

    fn unit_tap_cases<const C: usize>(size: ImageSize) -> Result<(), ImageError> {
        use super::{kernels, quantize_kernel_256, resolve_gaussian_params};
        let flat = Image::<u8, C>::from_size_val(size, 255)?;
        let src = noise::<C>(size)?;
        // (kernel_size, sigma, x unit, y unit). Sigma 0 at k = 3 resolves to
        // 0.25; kernel_size (0, 0) with sigma 0.1 resolves to k = 1.
        for (k, sigma, unit_x, unit_y) in [
            ((3, 3), (0.0, 0.0), true, true),
            ((3, 3), (0.1, 0.1), true, true),
            ((3, 3), (0.25, 0.25), true, true),
            ((1, 1), (0.0, 0.0), true, true),
            ((0, 0), (0.1, 0.1), true, true),
            ((7, 7), (0.1, 0.1), true, true),
            ((3, 3), (0.1, 0.85), true, false),
            ((3, 3), (1.0, 0.2), false, true),
            ((3, 5), (0.1, 1.0), true, false),
            ((5, 3), (1.0, 0.1), false, true),
            ((7, 7), (0.1, 2.0), true, false),
            ((1, 7), (0.0, 0.0), true, false),
        ] {
            let ((kx, ky), (sx, sy)) = resolve_gaussian_params(k, sigma)?;
            let ikx = quantize_kernel_256(&kernels::gaussian_kernel_1d(kx, sx));
            let iky = quantize_kernel_256(&kernels::gaussian_kernel_1d(ky, sy));
            // A unit axis is one whose side taps all round to 0.
            let unit = |ik: &[u8]| ik.iter().filter(|&&w| w != 0).count() == 1;
            assert_eq!(
                (unit(&ikx), unit(&iky)),
                (unit_x, unit_y),
                "k {k:?} sigma {sigma:?}"
            );

            let mut dst = Image::<u8, C>::from_size_val(size, 0)?;
            super::gaussian_blur_u8(&flat, &mut dst, k, sigma)?;
            assert!(
                dst.as_slice().iter().all(|&v| v == 255),
                "flat 255, C {C}, k {k:?} sigma {sigma:?}"
            );

            super::gaussian_blur_u8(&src, &mut dst, k, sigma)?;
            let want = match (unit_x, unit_y) {
                (true, true) => src.as_slice().to_vec(),
                (true, false) => q8_pass_1d(&src, &iky, false),
                (false, true) => q8_pass_1d(&src, &ikx, true),
                (false, false) => unreachable!(),
            };
            assert!(
                dst.as_slice() == want.as_slice(),
                "noise, C {C}, k {k:?} sigma {sigma:?}"
            );
        }
        Ok(())
    }

    /// Regression (#1672): a Gaussian whose side taps all round to 0 in Q8
    /// (k = 1, or k = 3 with sigma below about 0.28, sigma 0 included) is the
    /// identity along its axis. A flat 255 image used to come out as 253.
    /// Now it stays 255, a unit kernel along both axes copies the image, and
    /// one along a single axis gives the other axis's 1-D Q8 blur.
    #[test]
    fn gaussian_blur_u8_unit_tap_is_identity() -> Result<(), ImageError> {
        for (width, height) in [(64, 48), (513, 301)] {
            let size = ImageSize { width, height };
            unit_tap_cases::<1>(size)?;
            unit_tap_cases::<3>(size)?;
        }
        Ok(())
    }

    /// A 1-wide box is the identity along its axis too (same Q8 unit kernel).
    #[test]
    fn box_blur_u8_width_one_is_identity() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 67,
            height: 45,
        };
        let src = noise::<3>(size)?;
        let mut dst = Image::<u8, 3>::from_size_val(size, 0)?;
        super::box_blur_u8(&src, &mut dst, (1, 1))?;
        assert_eq!(dst.as_slice(), src.as_slice());
        let flat = Image::<u8, 3>::from_size_val(size, 255)?;
        for k in [(1, 3), (5, 1)] {
            super::box_blur_u8(&flat, &mut dst, k)?;
            assert!(dst.as_slice().iter().all(|&v| v == 255), "k {k:?}");
        }
        Ok(())
    }

    /// Regression: kernels of 33+ taps indexed past a fixed `[_; 32]` tap
    /// table (panic); empty images panicked on `step_by(0)`.
    #[test]
    fn gaussian_blur_u8_large_kernels_and_empty() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 64,
            height: 48,
        };
        let src = Image::<u8, 1>::from_size_val(size, 7)?;
        for (k, sigma) in [
            ((0, 0), (4.0, 4.0)),
            ((35, 41), (0.0, 0.0)),
            ((33, 3), (5.0, 0.8)),
        ] {
            let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
            super::gaussian_blur_u8(&src, &mut dst, k, sigma)?;
            assert!(
                dst.as_slice().iter().all(|&v| v == 7),
                "constant image must stay constant for k={k:?}"
            );
        }
        let src3 = Image::<u8, 3>::from_size_val(size, 9)?;
        let mut dst3 = Image::<u8, 3>::from_size_val(size, 0)?;
        super::gaussian_blur_u8(&src3, &mut dst3, (37, 37), (0.0, 0.0))?;
        assert!(dst3.as_slice().iter().all(|&v| v == 9));

        for size in [
            ImageSize {
                width: 0,
                height: 5,
            },
            ImageSize {
                width: 5,
                height: 0,
            },
        ] {
            let src = Image::<u8, 1>::from_size_val(size, 7)?;
            let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
            for k in [3, 5, 7] {
                super::gaussian_blur_u8(&src, &mut dst, (k, k), (1.0, 1.0))?;
            }
        }
        Ok(())
    }
}
