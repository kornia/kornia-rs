use crate::color::kernel_common::{check_host, check_host_pair};
use kornia_image::{Image, ImageError};
use num_traits::Float;

use crate::parallel;

/// Performs weighted addition of two images `src1` and `src2` with weights `alpha`
/// and `beta`, and an optional scalar `gamma`. The formula used is:
///
/// dst(x,y,c) = (src1(x,y,c) * alpha + src2(x,y,c) * beta + gamma)
///
/// # Arguments
///
/// * `src1` - The first input image.
/// * `alpha` - Weight of the first image elements to be multiplied.
/// * `src2` - The second input image.
/// * `beta` - Weight of the second image elements to be multiplied.
/// * `gamma` - Scalar added to each sum.
///
/// # Returns
///
/// Returns a new `Image` where each element is computed as described above.
///
/// # Errors
///
/// Returns an error if the sizes of `src1` and `src2` do not match.
/// Returns an error if the size of `dst` does not match the size of `src1` or `src2`.
pub fn add_weighted<T, const C: usize>(
    src1: &Image<T, C>,
    alpha: T,
    src2: &Image<T, C>,
    beta: T,
    gamma: T,
    dst: &mut Image<T, C>,
) -> Result<(), ImageError>
where
    T: num_traits::Float + num_traits::FromPrimitive + std::fmt::Debug + Send + Sync + Copy,
{
    if src1.size() != src2.size() {
        return Err(ImageError::InvalidImageSize(
            src1.cols(),
            src1.rows(),
            src2.cols(),
            src2.rows(),
        ));
    }

    if src1.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src1.width(),
            src1.height(),
            dst.width(),
            dst.height(),
        ));
    }
    check_host_pair(src1, dst)?;
    check_host(src2)?;

    // compute the weighted sum
    parallel::par_iter_rows_val_two(src1, src2, dst, |&src1_pixel, &src2_pixel, dst_pixel| {
        *dst_pixel = (src1_pixel * alpha) + (src2_pixel * beta) + gamma;
    });

    Ok(())
}

/// Adjust the brightness of an image.
///
/// dst(x,y,c) = src(x,y,c) + factor
///
/// The result is clamped to the range [0.0, 1.0] if clip_output is true.
///
/// With the `cuda` feature, two device-resident `f32` images run on the
/// source stream for any channel count, without implicit transfers. The
/// `'static` bound permits runtime pixel type selection. Host images still
/// support any floating-point type satisfying the bounds.
///
/// With CUDA, `f32` images in unified memory now run on the GPU. The call
/// returns before the GPU finishes. Synchronize the CUDA context before the
/// CPU reads `dst` or reuses `src`. Other pixel types in unified memory
/// now return an error.
///
/// # Arguments
///
/// * `src` - The input image.
/// * `dst` - The output image to store the result.
/// * `factor` - The brightness factor to add. Can be negative (decrease) or positive (increase).
/// * `clip_output` - Whether to clamp the output to the [0.0, 1.0] range.
///
/// # Returns
///
/// Returns Ok(()) if the operation is successful.
///
/// # Errors
///
/// Returns an [ImageError::InvalidImageSize] if the sizes of `src` and `dst` do not match.
/// With CUDA, mixed pairs return [`ImageError::MixedResidency`], different
/// devices return [`ImageError::DeviceMismatch`], and unsupported device
/// types or launch failures return [`ImageError::Cuda`].
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageError};
/// use kornia_imgproc::enhance::adjust_brightness;
/// # fn main() -> Result<(), ImageError> {
/// let src = Image::<f32, 1>::new([2, 1].into(), vec![0.25, 0.875])?;
/// let mut dst = Image::from_size_val(src.size(), 0.0)?;
/// adjust_brightness(&src, &mut dst, 0.25, true)?;
/// assert_eq!(dst.as_slice(), &[0.5, 1.0]);
/// # Ok(())
/// # }
/// ```
pub fn adjust_brightness<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    factor: T,
    clip_output: bool,
) -> Result<(), ImageError>
where
    T: Float + std::fmt::Debug + Send + Sync + Copy + 'static,
{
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
        use crate::cuda::dispatch::{
            device_slices, is_device, no_gpu_kernel_err, untyped_device_err,
        };
        use std::any::Any;

        match (is_device(src), is_device(dst)) {
            (false, false) => {}
            (true, true) => {
                let (Some(src), Some(dst), Some(&factor)) = (
                    (src as &dyn Any).downcast_ref::<Image<f32, C>>(),
                    (dst as &mut dyn Any).downcast_mut::<Image<f32, C>>(),
                    (&factor as &dyn Any).downcast_ref::<f32>(),
                ) else {
                    return Err(no_gpu_kernel_err("adjust_brightness", "f32 device images"));
                };
                crate::try_device!(src, dst, |stream| {
                    let n = src.numel();
                    if n == 0 {
                        return Ok(());
                    }
                    let (x, y) = device_slices!(src, dst);
                    crate::cuda::enhance::launch_adjust_brightness_f32(
                        stream,
                        x,
                        y,
                        n,
                        factor,
                        clip_output,
                    )
                    .map_err(ImageError::from)
                });
            }
            _ => return Err(ImageError::MixedResidency),
        }
    }
    check_host_pair(src, dst)?;

    // Both adjust_brightness_f32 kernels mirror this addition and ordered clamp.
    if clip_output {
        let zero = T::zero();
        let one = T::one();
        parallel::par_iter_rows_val(src, dst, |&src_pixel, dst_pixel| {
            let val = src_pixel + factor;
            *dst_pixel = val.clamp(zero, one);
        });
    } else {
        parallel::par_iter_rows_val(src, dst, |&src_pixel, dst_pixel| {
            *dst_pixel = src_pixel + factor;
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use kornia_image::{Image, ImageError, ImageSize};
    type TestImage = Image<f32, 1>;
    #[test]
    fn test_add_weighted() -> Result<(), ImageError> {
        let src1_data = vec![1.0f32, 2.0, 3.0, 4.0];
        let src1 = Image::<f32, 1>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            src1_data,
        )?;
        let src2_data = vec![4.0f32, 5.0, 6.0, 7.0];
        let src2 = Image::<f32, 1>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            src2_data,
        )?;
        let alpha = 2.0f32;
        let beta = 2.0f32;
        let gamma = 1.0f32;
        let expected = [11.0, 15.0, 19.0, 23.0];

        let mut weighted = Image::<f32, 1>::from_size_val(src1.size(), 0.0)?;

        super::add_weighted(&src1, alpha, &src2, beta, gamma, &mut weighted)?;

        weighted
            .as_slice()
            .iter()
            .zip(expected.iter())
            .for_each(|(a, b)| {
                assert!((a - b).abs() < 1e-6);
            });

        Ok(())
    }

    // Helper function to create a base image for tests
    fn create_test_image() -> Result<(TestImage, TestImage), ImageError> {
        let src_data = vec![0.5f32, 0.5];
        let src = Image::<f32, 1>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            src_data,
        )?;
        let dst = Image::<f32, 1>::from_size_val(src.size(), 0.0)?;
        Ok((src, dst))
    }

    #[test]
    fn adjust_brightness_special_values() -> Result<(), ImageError> {
        let src = TestImage::new([5, 1].into(), vec![-0.0, f32::NAN, -1.0, 1.0, 2.0])?;
        let mut dst = TestImage::from_size_val(src.size(), 0.0)?;
        for clip in [false, true] {
            super::adjust_brightness(&src, &mut dst, -0.0, clip)?;
            let values = dst.as_slice();
            assert_eq!(values[0].to_bits(), (-0.0f32).to_bits());
            assert!(values[1].is_nan());
            let expected = if clip {
                [0.0, 1.0, 1.0]
            } else {
                [-1.0, 1.0, 2.0]
            };
            assert_eq!(values[2..], expected);
        }
        Ok(())
    }

    #[test]
    fn adjust_brightness_host_shapes() -> Result<(), ImageError> {
        for size in [[0, 1], [1, 0], [3, 5]] {
            let src = Image::<f64, 2>::from_size_val(size.into(), 0.25)?;
            let mut dst = Image::from_size_val(src.size(), 0.0)?;
            super::adjust_brightness(&src, &mut dst, 0.5, true)?;
            assert!(dst.as_slice().iter().all(|&v| v == 0.75));
            let mut wrong = Image::from_size_val([1, 1].into(), 0.0)?;
            assert!(matches!(
                super::adjust_brightness(&src, &mut wrong, 0.5, false),
                Err(ImageError::InvalidImageSize(..))
            ));
        }
        let src = TestImage::from_size_val([3, 5].into(), 0.25)?;
        let mut transposed = TestImage::from_size_val([5, 3].into(), 0.0)?;
        assert!(matches!(
            super::adjust_brightness(&src, &mut transposed, 0.5, false),
            Err(ImageError::InvalidImageSize(..))
        ));
        Ok(())
    }

    #[test]
    fn test_adjust_brightness_normal() -> Result<(), ImageError> {
        let (src, mut dst) = create_test_image()?;
        let factor = 0.2f32;
        let expected = [0.7f32, 0.7];
        super::adjust_brightness(&src, &mut dst, factor, true)?;

        dst.as_slice()
            .iter()
            .zip(expected.iter())
            .for_each(|(a, b)| {
                assert!((a - b).abs() < 1e-6);
            });
        Ok(())
    }

    #[test]
    fn test_adjust_brightness_clamping() -> Result<(), ImageError> {
        let (src, mut dst) = create_test_image()?;
        let factor = 0.8f32;
        let expected = [1.0f32, 1.0];
        super::adjust_brightness(&src, &mut dst, factor, true)?;

        dst.as_slice()
            .iter()
            .zip(expected.iter())
            .for_each(|(a, b)| {
                assert!((a - b).abs() < 1e-6);
            });
        Ok(())
    }

    #[test]
    fn test_adjust_brightness_no_clip() -> Result<(), ImageError> {
        let (src, mut dst) = create_test_image()?;
        let factor = 0.8f32;
        let expected = [1.3f32, 1.3];
        super::adjust_brightness(&src, &mut dst, factor, false)?;

        dst.as_slice()
            .iter()
            .zip(expected.iter())
            .for_each(|(a, b)| {
                assert!((a - b).abs() < 1e-6);
            });
        Ok(())
    }

    #[test]
    fn test_adjust_brightness_negative_factor() -> Result<(), ImageError> {
        let (src, mut dst) = create_test_image()?;
        let factor = -0.3f32;
        let expected = [0.2f32, 0.2];
        super::adjust_brightness(&src, &mut dst, factor, true)?;

        dst.as_slice()
            .iter()
            .zip(expected.iter())
            .for_each(|(a, b)| {
                assert!((a - b).abs() < 1e-6);
            });
        Ok(())
    }
}
