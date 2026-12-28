use crate::color::kernel_common::{check_host_pair, check_size};
use kornia_image::{Image, ImageError};

/// CUDA kernels for integral image
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
/// CPU kernels for integral image
pub(crate) mod kernels;

/// Computes the integral image (summed area table) for a `f32` image.
///
/// The value at `(x, y)` in the output image is the sum of all pixels above and
/// to the left of `(x, y)`, inclusive, per channel. An image with zero width or
/// height leaves `dst` as it is.
///
/// Device-resident images run on the GPU for any channel count and produce the
/// same table.
///
/// # Arguments
///
/// * `src` - Input image.
/// * `dst` - Pre-allocated output image of the same dimensions. Must be `f32`.
///
/// # Returns
///
/// `Ok(())` on success, or a [`ImageError`] if dimensions mismatch.
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] if `src` and `dst` dimensions differ;
/// `dst` is not modified. With the `cuda` feature, a host image paired with a
/// device image returns [`ImageError::MixedResidency`], images on two devices
/// return [`ImageError::DeviceMismatch`], and device images can return the
/// errors of `cuda::filter::launch_integral_image_cuda`.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::filter::integral_image_f32;
///
/// let src = Image::<f32, 1>::new(ImageSize { width: 2, height: 2 }, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let mut dst = Image::<f32, 1>::from_size_val(ImageSize { width: 2, height: 2 }, 0.0).unwrap();
/// integral_image_f32(&src, &mut dst).unwrap();
///
/// let out = dst.as_slice();
/// assert_eq!(out[0], 1.0);
/// assert_eq!(out[1], 3.0);
/// assert_eq!(out[2], 4.0);
/// assert_eq!(out[3], 10.0);
/// ```
pub fn integral_image_f32<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
) -> Result<(), ImageError> {
    check_size(src, dst)?;

    crate::try_device!(src, dst, |stream| {
        #[cfg(feature = "cuda")]
        cuda::integral_image_cuda(src, dst, stream)?;
        #[cfg(not(feature = "cuda"))]
        unreachable!();
        Ok(())
    });

    // Without a row element there is nothing to read or write.
    if src.cols() * C == 0 {
        return Ok(());
    }
    check_host_pair(src, dst)?;
    kernels::integral_image_two_pass(src, dst);
    Ok(())
}

/// Computes the integral image (summed area table) of a `u8` image as an exact
/// `u32` table.
///
/// The value at `(x, y)` is the sum of all pixels above and to the left of
/// `(x, y)`, inclusive, per channel. The table is inclusive (`rows × cols`, no
/// leading zero row or column) and unsigned.
///
/// Entries are accumulated with wrapping `u32` addition, so each one is the
/// exact sum modulo 2^32. The whole table is exact while each channel of the
/// image sums to less than 2^32, which holds for any image of up to 16 843 009
/// pixels ((2^32 − 1) / 255, e.g. 4096 × 4096). On larger images the entries can wrap,
/// but a box sum read with wrapping arithmetic is still exact while the box
/// itself sums to less than 2^32:
///
/// ```text
/// box(x0..=x1, y0..=y1) = I(x1, y1) - I(x0 - 1, y1) - I(x1, y0 - 1) + I(x0 - 1, y0 - 1)
/// ```
///
/// with every `-` and `+` a `wrapping_sub` / `wrapping_add`, and a term dropped
/// when its `x0 - 1` or `y0 - 1` is negative.
///
/// An image with zero width or height leaves `dst` as it is. Device-resident
/// images run on the GPU for any channel count and produce the same table.
///
/// # Arguments
///
/// * `src` - Input image.
/// * `dst` - Pre-allocated `u32` output image of the same dimensions.
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] if `src` and `dst` dimensions differ;
/// `dst` is not modified. With the `cuda` feature, a host image paired with a
/// device image returns [`ImageError::MixedResidency`], and device images can
/// return the errors of `cuda::filter::launch_integral_image_u8_cuda`.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::filter::integral_image_u8;
///
/// let size = ImageSize { width: 3, height: 2 };
/// let src = Image::<u8, 1>::new(size, vec![1, 2, 3, 4, 5, 6]).unwrap();
/// let mut dst = Image::<u32, 1>::from_size_val(size, 0).unwrap();
/// integral_image_u8(&src, &mut dst).unwrap();
/// assert_eq!(dst.as_slice(), &[1, 3, 6, 5, 12, 21]);
///
/// // Sum of the box x in 1..=2, y in 1..=1 (5 + 6), read from the table.
/// let t = |x: usize, y: usize| dst.as_slice()[y * size.width + x];
/// let sum = t(2, 1).wrapping_sub(t(0, 1)).wrapping_sub(t(2, 0)).wrapping_add(t(0, 0));
/// assert_eq!(sum, 11);
/// ```
pub fn integral_image_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u32, C>,
) -> Result<(), ImageError> {
    check_size(src, dst)?;

    crate::try_device!(src, dst, |stream| {
        #[cfg(feature = "cuda")]
        cuda::integral_image_u8_cuda(src, dst, stream)?;
        #[cfg(not(feature = "cuda"))]
        unreachable!();
        Ok(())
    });

    // Without a row element there is nothing to read or write.
    if src.cols() * C == 0 {
        return Ok(());
    }
    check_host_pair(src, dst)?;
    kernels::integral_image_two_pass(src, dst);
    Ok(())
}

#[cfg(test)]
mod tests;
