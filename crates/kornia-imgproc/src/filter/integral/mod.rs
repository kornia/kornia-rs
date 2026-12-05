use kornia_image::{Image, ImageError};

/// CUDA kernels for integral image
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
/// CPU kernels for integral image
pub(crate) mod kernels;

/// Computes the integral image (summed area table) for a `f32` image.
///
/// The value at `(x, y)` in the output image is the sum of all pixels above and
/// to the left of `(x, y)`, inclusive.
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
/// Returns [`ImageError::InvalidImageSize`] if `src` and `dst` dimensions differ.
///
/// Device images run the CUDA f32 launcher, which supports only 1- and
/// 3-channel images. Other channel counts return `Ok(())` with `dst` contents
/// unspecified.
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
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    crate::try_device!(src, dst, |stream| {
        #[cfg(feature = "cuda")]
        cuda::integral_image_cuda(src, dst, stream)?;
        #[cfg(not(feature = "cuda"))]
        unreachable!();
        Ok(())
    });

    kernels::integral_image_f32_to_f32(src, dst);
    Ok(())
}

/// Computes the integral image (summed area table) of a `u8` image, as `u32`.
///
/// The value at `(x, y)` in the output image is the sum of all pixels above and
/// to the left of `(x, y)`, inclusive, per channel.
///
/// The sums are exact integers, accumulated with wrapping `u32` arithmetic.
/// The table is exact while the total stays below 2^32, which holds for any
/// image up to 16 843 009 pixels (e.g. 4096×4096) even if every pixel is 255.
/// Beyond that the table wraps modulo 2^32, and a box sum read from four
/// corners with wrapping arithmetic
/// (`br.wrapping_sub(bl).wrapping_sub(tr).wrapping_add(tl)`) is still exact
/// as long as the box itself sums to less than 2^32.
///
/// Reference: `cv2.integral(src, sdepth=cv2.CV_32S)`, without its leading zero
/// row and column (this table is inclusive and `rows × cols`), and unsigned.
///
/// # Arguments
///
/// * `src` - Input image.
/// * `dst` - Pre-allocated `u32` output image of the same size.
///
/// # Returns
///
/// `Ok(())` on success.
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] if `src` and `dst` sizes differ,
/// and, with the `cuda` feature, [`ImageError::MixedResidency`] /
/// [`ImageError::Cuda`] for device images on mixed residency or a launch
/// failure.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::filter::integral_image_u8;
///
/// let src = Image::<u8, 1>::new(ImageSize { width: 2, height: 2 }, vec![1, 2, 3, 4]).unwrap();
/// let mut dst = Image::<u32, 1>::from_size_val(src.size(), 0).unwrap();
/// integral_image_u8(&src, &mut dst).unwrap();
/// assert_eq!(dst.as_slice(), &[1, 3, 4, 10]);
/// ```
pub fn integral_image_u8<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u32, C>,
) -> Result<(), ImageError> {
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    crate::try_device!(src, dst, |stream| {
        #[cfg(feature = "cuda")]
        cuda::integral_image_u8_cuda(src, dst, stream)?;
        #[cfg(not(feature = "cuda"))]
        unreachable!();
        Ok(())
    });

    kernels::integral_image_u8_to_u32(src, dst);
    Ok(())
}

#[cfg(test)]
mod tests;
