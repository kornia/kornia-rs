use kornia_image::{Image, ImageError};
use num_traits::Zero;

/// Trait for floating point casting
pub trait FloatConversion {
    /// Convert the type to f32
    fn to_f32(&self) -> f32;
    /// Convert the type from f32
    fn from_f32(val: f32) -> Self;
}

impl FloatConversion for f32 {
    fn to_f32(&self) -> f32 {
        *self
    }

    fn from_f32(val: f32) -> Self {
        val
    }
}

impl FloatConversion for f64 {
    fn to_f32(&self) -> f32 {
        *self as f32
    }

    fn from_f32(val: f32) -> Self {
        val as f64
    }
}

impl FloatConversion for u8 {
    fn to_f32(&self) -> f32 {
        *self as f32
    }

    fn from_f32(val: f32) -> Self {
        val.clamp(0.0, 255.0) as u8
    }
}

/// A separable 2D filter that applies horizontal and vertical 1D convolutions sequentially.
///
/// This struct caches the kernel data and precomputed offsets for efficient filtering.
struct SeparableFilter {
    kernel_x: Vec<f32>,
    kernel_y: Vec<f32>,
    offsets_x: Vec<isize>,
    offsets_y: Vec<isize>,
}

impl SeparableFilter {
    /// Create a new separable filter with the given kernels.
    ///
    /// # Arguments
    ///
    /// * `kernel_x` - The horizontal convolution kernel
    /// * `kernel_y` - The vertical convolution kernel
    fn new(kernel_x: &[f32], kernel_y: &[f32]) -> Self {
        let half_x = kernel_x.len() / 2;
        let half_y = kernel_y.len() / 2;

        let offsets_x = (0..kernel_x.len())
            .map(|i| i as isize - half_x as isize)
            .collect();

        let offsets_y = (0..kernel_y.len())
            .map(|i| i as isize - half_y as isize)
            .collect();

        Self {
            kernel_x: kernel_x.to_vec(),
            kernel_y: kernel_y.to_vec(),
            offsets_x,
            offsets_y,
        }
    }

    /// Apply the filter to an image.
    ///
    /// Performs horizontal filtering followed by vertical filtering using a temporary buffer.
    ///
    /// # Arguments
    ///
    /// * `src` - The source image
    /// * `dst` - The destination image (must be same size as source)
    fn apply<T, const C: usize>(
        &self,
        src: &Image<T, C>,
        dst: &mut Image<T, C>,
    ) -> Result<(), ImageError>
    where
        T: FloatConversion + Clone + Zero,
    {
        let rows = src.rows();
        let cols = src.cols();

        let src_data = src.as_slice();
        let dst_data = dst.as_slice_mut();
        let mut temp = vec![0.0f32; src_data.len()];

        // Horizontal
        for r in 0..rows {
            let row_offset = r * cols * C;

            for c in 0..cols {
                let mut acc = [0.0f32; C];

                for (&k, &off) in self.kernel_x.iter().zip(self.offsets_x.iter()) {
                    let x = c as isize + off;
                    if x >= 0 && x < cols as isize {
                        let idx = row_offset + x as usize * C;
                        for (ch, acc_val) in acc.iter_mut().enumerate().take(C) {
                            *acc_val += unsafe { src_data.get_unchecked(idx + ch).to_f32() } * k;
                        }
                    }
                }

                let out_idx = row_offset + c * C;
                for (ch, &acc_val) in acc.iter().enumerate().take(C) {
                    unsafe {
                        *temp.get_unchecked_mut(out_idx + ch) = acc_val;
                    }
                }
            }
        }

        // Vertical
        for r in 0..rows {
            let row_offset = r * cols * C;

            for c in 0..cols {
                let mut acc = [0.0f32; C];

                for (&k, &off) in self.kernel_y.iter().zip(self.offsets_y.iter()) {
                    let y = r as isize + off;
                    if y >= 0 && y < rows as isize {
                        let idx = y as usize * cols * C + c * C;
                        for (ch, acc_val) in acc.iter_mut().enumerate().take(C) {
                            *acc_val += unsafe { *temp.get_unchecked(idx + ch) } * k;
                        }
                    }
                }

                let out_idx = row_offset + c * C;
                for (ch, &acc_val) in acc.iter().enumerate().take(C) {
                    unsafe {
                        *dst_data.get_unchecked_mut(out_idx + ch) = T::from_f32(acc_val);
                    }
                }
            }
        }

        Ok(())
    }
}

/// Check the launch grid and the signed coordinate arithmetic in `cuda/filter.rs`.
#[cfg(feature = "cuda")]
fn validate_cuda_shape(
    width: usize,
    height: usize,
    channels: usize,
    kx: usize,
    ky: usize,
) -> Result<(), ImageError> {
    use crate::depth::cuda_host::MAX_GRID_DIM_Y;

    if channels == 0 || u32::try_from(channels).is_err() {
        return Err(ImageError::UnsupportedChannelCount(channels));
    }
    let max = i32::MAX as usize;
    if kx > max || ky > max {
        return Err(ImageError::InvalidKernelLength(kx, ky));
    }
    // For nonempty images and taps the largest intermediate is
    // (extent - 1) + (taps - 1), before subtracting the anchor.
    if height.div_ceil(crate::cuda::BLOCK_H as usize) > MAX_GRID_DIM_Y
        || width > max // The kernel also compares against (int)cols.
        || width - 1 > max - (kx - 1)
        || height - 1 > max - (ky - 1)
    {
        return Err(ImageError::Cuda(
            "separable_filter exceeds CUDA grid or signed tap index limits".into(),
        ));
    }
    Ok(())
}

/// Apply horizontal then vertical taps in slice order with an `f32` intermediate.
///
/// Each axis uses `len / 2` as its anchor, including for even lengths. Taps
/// outside the image are skipped without renormalizing the remaining weights.
///
/// With `cuda`, two `f32` images in device or unified memory run on the GPU
/// without implicit image transfers. Synchronize the CUDA context before the
/// CPU reads a unified `dst` or reuses a unified `src`. Other pixel types in
/// unified memory now return an error. The `'static` bound enables pixel type
/// selection at runtime. Empty images with valid taps require no launch.
///
/// # Errors
///
/// Empty taps return [`ImageError::InvalidKernelLength`]. Different image sizes
/// return [`ImageError::InvalidImageSize`]. Mixed host/device pairs return
/// [`ImageError::MixedResidency`], unsupported device types [`ImageError::UnsupportedDevice`],
/// and different CUDA devices [`ImageError::DeviceMismatch`]. CUDA requires
/// width, tap counts and coordinate sums to fit in `i32`, a nonzero channel count
/// fitting in `u32`, and at most 524,280 rows.
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with shape (H, W, C).
/// * `kernel_x` - The horizontal kernel.
/// * `kernel_y` - The vertical kernel.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageError};
/// use kornia_imgproc::filter::separable_filter;
/// # fn main() -> Result<(), ImageError> {
/// let src = Image::<f32, 1>::new([3, 1].into(), vec![1.0, 3.0, 6.0])?;
/// let mut dst = Image::from_size_val(src.size(), 0.0)?;
/// separable_filter(&src, &mut dst, &[-1.0, 1.0], &[1.0])?;
/// assert_eq!(dst.as_slice(), &[1.0, 2.0, 3.0]);
/// # Ok(())
/// # }
/// ```
pub fn separable_filter<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel_x: &[f32],
    kernel_y: &[f32],
) -> Result<(), ImageError>
where
    T: FloatConversion + Clone + Zero + 'static,
{
    if kernel_x.is_empty() || kernel_y.is_empty() {
        return Err(ImageError::InvalidKernelLength(
            kernel_x.len(),
            kernel_y.len(),
        ));
    }

    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    #[cfg(feature = "cuda")]
    {
        use crate::cuda::dispatch::is_device;
        use std::any::Any;

        match (is_device(src), is_device(dst)) {
            (false, false) => {}
            (true, true) => {
                let (Some(src), Some(dst)) = (
                    (src as &dyn Any).downcast_ref::<Image<f32, C>>(),
                    (dst as &mut dyn Any).downcast_mut::<Image<f32, C>>(),
                ) else {
                    return Err(ImageError::UnsupportedDevice);
                };
                crate::try_device!(src, dst, |stream| {
                    if src.cols() == 0 || src.rows() == 0 {
                        return Ok(());
                    }
                    validate_cuda_shape(src.cols(), src.rows(), C, kernel_x.len(), kernel_y.len())?;
                    super::cuda::separable_filter_f32_cuda(src, dst, kernel_x, kernel_y, stream)
                });
            }
            _ => return Err(ImageError::MixedResidency),
        }
    }

    crate::color::kernel_common::check_host_pair(src, dst)?;

    let filter = SeparableFilter::new(kernel_x, kernel_y);
    filter.apply(src, dst)
}

/// Apply a fast filter horizontally using cumulative kernel
///
/// # Arguments
///
/// * `src` - The source image with shape (H, W, C).
/// * `dst` - The destination image with transposed shape (W, H, C).
/// * `half_kernel_x_size` - Half of the kernel at weight 1. The total size would be 2*this+1
pub(crate) fn fast_horizontal_filter<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    half_kernel_x_size: usize,
) -> Result<(), ImageError> {
    let src_data = src.as_slice();
    let dst_data = dst.as_slice_mut();
    let mut row_acc = [0.0; C];

    let mut leftmost_pixel = [0.0; C];
    let mut rightmost_pixel = [0.0; C];

    let pixels_between_first_last_cols = (src.cols() - 1) * C;
    let kernel_pix_offset_diffs: Vec<usize> =
        (0..half_kernel_x_size).map(|p| (p + 1) * C).collect();
    for (pix_offset, source_pixel) in src_data.iter().enumerate() {
        let ch = pix_offset % C;
        let rc = pix_offset / C;
        let c = rc % src.cols();
        let r = rc / src.cols();

        let transposed_r = c;
        let transposed_c = r;
        let transposed_pix_offset = transposed_r * src.rows() * C + transposed_c * C + ch;

        if c == 0 {
            row_acc[ch] = *source_pixel * (half_kernel_x_size + 1) as f32;
            for pix_diff in &kernel_pix_offset_diffs {
                row_acc[ch] += src_data[pix_offset + pix_diff]
            }
            leftmost_pixel[ch] = *source_pixel;
            rightmost_pixel[ch] = src_data[pix_offset + pixels_between_first_last_cols];
        } else {
            row_acc[ch] -= match c.checked_sub(half_kernel_x_size + 1) {
                Some(_) => {
                    let prv_leftmost_pix_offset = pix_offset - C * (half_kernel_x_size + 1);
                    src_data[prv_leftmost_pix_offset]
                }
                None => leftmost_pixel[ch],
            };

            let rightmost_x = c + half_kernel_x_size;

            row_acc[ch] += match rightmost_x {
                x if x < src.cols() => {
                    let rightmost_pix_offset = pix_offset + C * half_kernel_x_size;
                    src_data[rightmost_pix_offset]
                }
                _ => rightmost_pixel[ch],
            };
        }
        dst_data[transposed_pix_offset] = row_acc[ch] / (half_kernel_x_size * 2 + 1) as f32;
    }

    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::ImageSize;

    #[test]
    fn separable_filter_validation_order() -> Result<(), ImageError> {
        let src = Image::<f32, 1>::from_size_val([3, 5].into(), 1.0)?;
        let mut dst = Image::from_size_val([5, 3].into(), 7.0)?;
        for (x, y) in [(&[][..], &[1.0][..]), (&[1.0][..], &[][..])] {
            assert!(matches!(
                separable_filter(&src, &mut dst, x, y),
                Err(ImageError::InvalidKernelLength(..))
            ));
        }
        assert!(matches!(
            separable_filter(&src, &mut dst, &[1.0], &[1.0]),
            Err(ImageError::InvalidImageSize(..))
        ));
        assert_eq!(dst.as_slice(), &[7.0; 15]);
        Ok(())
    }

    #[test]
    fn separable_filter_even_anchor_and_skipped_borders() -> Result<(), ImageError> {
        let src = Image::<f64, 1>::new([2, 2].into(), vec![1., 2., 3., 4.])?;
        let mut dst = Image::from_size_val(src.size(), 0.)?;
        // Horizontal [2, 5, 6, 11], then a vertical difference with zero outside.
        separable_filter(&src, &mut dst, &[1., 2.], &[-1., 0., 1.])?;
        assert_eq!(dst.as_slice(), &[6., 11., -2., -5.]);
        for size in [[0, 1], [1, 0]] {
            let empty = Image::<f32, 1>::from_size_val(size.into(), 0.)?;
            let mut out = Image::from_size_val(empty.size(), 0.)?;
            separable_filter(&empty, &mut out, &[1.], &[1.])?;
            assert!(out.as_slice().is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_separable_filter_f32() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        #[rustfmt::skip]
        let img = Image::new(
            size,
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        )?;

        let mut dst = Image::<_, 1>::from_size_val(img.size(), 0f32)?;
        let kernel_x = vec![1.0, 1.0, 1.0];
        let kernel_y = vec![1.0, 1.0, 1.0];
        separable_filter(&img, &mut dst, &kernel_x, &kernel_y)?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 1.0, 1.0, 0.0,
                0.0, 1.0, 1.0, 1.0, 0.0,
                0.0, 1.0, 1.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        );

        let xsum = dst.as_slice().iter().sum::<f32>();
        assert_eq!(xsum, 9.0);

        Ok(())
    }

    #[test]
    fn test_separable_filter_u8() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        #[rustfmt::skip]
        let img = Image::new(
            size,
            vec![
                0, 0, 0, 0, 0,
                0, 0, 0, 0, 0,
                0, 0, 255, 0, 0,
                0, 0, 0, 0, 0,
                0, 0, 0, 0, 0,
            ]
        )?;

        let mut dst = Image::<u8, 1>::from_size_val(img.size(), 0)?;
        let kernel_x = vec![1.0, 1.0, 1.0];
        let kernel_y = vec![1.0, 1.0, 1.0];
        separable_filter(&img, &mut dst, &kernel_x, &kernel_y)?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[
                0, 0, 0, 0, 0,
                0, 255, 255, 255, 0,
                0, 255, 255, 255, 0,
                0, 255, 255, 255, 0,
                0, 0, 0, 0, 0,
            ]
        );
        Ok(())
    }

    #[test]
    fn test_separable_filter_u8_max_val() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        let kernel_x = vec![1.0, 1.0, 1.0];
        let kernel_y = vec![1.0, 1.0, 1.0];

        let mut img = Image::<u8, 1>::from_size_val(size, 0)?;
        img.as_slice_mut()[12] = 255;

        let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
        separable_filter(&img, &mut dst, &kernel_x, &kernel_y)?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[0, 0, 0, 0, 0,
            0, 255, 255, 255, 0,
            0, 255, 255, 255, 0,
            0, 255, 255, 255, 0,
            0, 0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn test_fast_horizontal_filter() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };

        #[rustfmt::skip]
        let img = Image::new(
            size,
            vec![
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 9.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        )?;

        let mut transposed = Image::<_, 1>::from_size_val(size, 0.0)?;

        fast_horizontal_filter(&img, &mut transposed, 1)?;

        #[rustfmt::skip]
        assert_eq!(
            transposed.as_slice(),
            &[
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 3.0, 0.0, 0.0,
                0.0, 0.0, 3.0, 0.0, 0.0,
                0.0, 0.0, 3.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        );

        let mut dst = Image::<_, 1>::from_size_val(size, 0.0)?;

        fast_horizontal_filter(&transposed, &mut dst, 1)?;

        #[rustfmt::skip]
        assert_eq!(
            dst.as_slice(),
            &[
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 1.0, 1.0, 0.0,
                0.0, 1.0, 1.0, 1.0, 0.0,
                0.0, 1.0, 1.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        );
        let xsum = dst.as_slice().iter().sum::<f32>();
        assert_eq!(xsum, 9.0);

        Ok(())
    }
}
