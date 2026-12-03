use super::kernels::Kernel;
use crate::padding::{spatial_padding, Padding2D, PaddingMode};
use kornia_image::{Image, ImageError, ImageSize};
use rayon::prelude::*;

/// Validate that a morphological kernel has non-zero dimensions, matching buffer length,
/// and at least one active tap.
///
/// Note: returns [`ImageError::InvalidKernelLength`] with `(kernel.width(), kernel.height())`
/// for all invalid kernel states (zero dimensions, buffer length mismatch, or empty taps).
pub(crate) fn validate_kernel(kernel: &Kernel) -> Result<(), ImageError> {
    if !kernel.is_valid() {
        return Err(ImageError::InvalidKernelLength(
            kernel.width(),
            kernel.height(),
        ));
    }
    Ok(())
}

/// Dilate an image using a [`Kernel`].
///
/// Dilation expands white regions in the image. Each pixel is replaced
/// by the maximum value in the neighborhood defined by the kernel.
///
/// # Arguments
///
/// * `src` - The source image.
/// * `dst` - The destination image (will be overwritten).
/// * `kernel` - The morphological structuring element ([`Kernel`]).
/// * `padding_mode` - The border handling mode ([`PaddingMode`]).
/// * `constant_value` - The fill value for constant padding.
///
/// # Returns
///
/// `Ok(())` on success, modifying `dst` in place.
///
/// # Errors
///
/// Returns [`ImageError::InvalidKernelLength`] if `kernel` has zero dimensions, a mismatched
/// buffer length, or no active taps, [`ImageError::InvalidImageSize`] if `src` and `dst` sizes
/// do not match, or [`ImageError`] from padding/device dispatch.
pub fn dilate<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    // Device-resident operands route to the CUDA u8 kernel (bit-identical
    // output — min/max over the same tap multiset). Non-u8 device pairs and
    // mixed host/device pairs are typed errors; the CPU path below must
    // never see device pointers.
    #[cfg(feature = "cuda")]
    if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
        return super::cuda::morphology_device(
            src,
            dst,
            kernel,
            padding_mode,
            constant_value,
            crate::cuda::morphology::MorphOp::Dilate,
        );
    }

    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            dst.width(),
            dst.height(),
            src.width(),
            src.height(),
        ));
    }

    let width = src.width();
    let height = src.height();
    let (pad_h, pad_w) = kernel.pad();
    let k_height = kernel.height();
    let k_width = kernel.width();
    let k_data = kernel.data();

    let padded_size = ImageSize {
        width: width + 2 * pad_w,
        height: height + 2 * pad_h,
    };
    let padded_buffer = vec![T::default(); padded_size.width * padded_size.height * C];
    let mut padded = Image::new(padded_size, padded_buffer)?;

    let padding = Padding2D {
        top: pad_h,
        bottom: pad_h,
        left: pad_w,
        right: pad_w,
    };
    spatial_padding(src, &mut padded, padding, padding_mode, constant_value)?;

    // dilation
    let dst_slice = dst.as_slice_mut();
    let dst_chunks: Vec<_> = dst_slice.chunks_mut(width * C).collect();

    dst_chunks
        .into_par_iter()
        .enumerate()
        .for_each(|(h, row_chunk)| {
            for c in 0..C {
                for w in 0..width {
                    let mut max_val = T::default();

                    for kh in 0..k_height {
                        for kw in 0..k_width {
                            if k_data[kh * k_width + kw] == 1 {
                                let px = w + kw;
                                let py = h + kh;
                                if let Ok(pixel) = padded.get_pixel(px, py, c) {
                                    max_val = max_val.max(*pixel);
                                }
                            }
                        }
                    }

                    let idx = w * C + c;
                    row_chunk[idx] = max_val;
                }
            }
        });

    Ok(())
}

/// Erode an image using a [`Kernel`].
///
/// Erosion shrinks white regions in the image. Each pixel is replaced
/// by the minimum value in the neighborhood defined by the kernel.
///
/// # Arguments
///
/// * `src` - The source image.
/// * `dst` - The destination image (will be overwritten).
/// * `kernel` - The morphological structuring element ([`Kernel`]).
/// * `padding_mode` - The border handling mode ([`PaddingMode`]).
/// * `constant_value` - The fill value for constant padding.
///
/// # Returns
///
/// `Ok(())` on success, modifying `dst` in place.
///
/// # Errors
///
/// Returns [`ImageError::InvalidKernelLength`] if `kernel` has zero dimensions, a mismatched
/// buffer length, or no active taps, [`ImageError::InvalidImageSize`] if `src` and `dst` sizes
/// do not match, or [`ImageError`] from padding/device dispatch.
pub fn erode<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    // See `dilate` — same device routing, min instead of max.
    #[cfg(feature = "cuda")]
    if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
        return super::cuda::morphology_device(
            src,
            dst,
            kernel,
            padding_mode,
            constant_value,
            crate::cuda::morphology::MorphOp::Erode,
        );
    }

    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            dst.width(),
            dst.height(),
            src.width(),
            src.height(),
        ));
    }

    let width = src.width();
    let height = src.height();
    let (pad_h, pad_w) = kernel.pad();
    let k_height = kernel.height();
    let k_width = kernel.width();
    let k_data = kernel.data();

    let padded_size = ImageSize {
        width: width + 2 * pad_w,
        height: height + 2 * pad_h,
    };
    let padded_buffer = vec![T::default(); padded_size.width * padded_size.height * C];
    let mut padded = Image::new(padded_size, padded_buffer)?;

    let padding = Padding2D {
        top: pad_h,
        bottom: pad_h,
        left: pad_w,
        right: pad_w,
    };
    spatial_padding(src, &mut padded, padding, padding_mode, constant_value)?;

    // erosion
    let dst_slice = dst.as_slice_mut();
    let dst_chunks: Vec<_> = dst_slice.chunks_mut(width * C).collect();

    dst_chunks
        .into_par_iter()
        .enumerate()
        .for_each(|(h, row_chunk)| {
            for c in 0..C {
                for w in 0..width {
                    let mut min_val: Option<T> = None;

                    for kh in 0..k_height {
                        for kw in 0..k_width {
                            if k_data[kh * k_width + kw] == 1 {
                                let px = w + kw;
                                let py = h + kh;
                                if let Ok(pixel) = padded.get_pixel(px, py, c) {
                                    min_val = Some(match min_val {
                                        None => *pixel,
                                        Some(v) => v.min(*pixel),
                                    });
                                }
                            }
                        }
                    }

                    let idx = w * C + c;
                    row_chunk[idx] = min_val.unwrap_or_default();
                }
            }
        });

    Ok(())
}

/// Opening: erosion followed by dilation.
///
/// Removes small objects and smooths object boundaries.
///
/// # Arguments
///
/// * `src` - The source image.
/// * `dst` - The destination image (will be overwritten).
/// * `kernel` - The morphological structuring element ([`Kernel`]).
/// * `padding_mode` - The border handling mode ([`PaddingMode`]).
/// * `constant_value` - The fill value for constant padding.
///
/// # Returns
///
/// `Ok(())` on success, modifying `dst` in place.
///
/// # Errors
///
/// Returns [`ImageError::InvalidKernelLength`] if `kernel` has zero dimensions, a mismatched
/// buffer length, or no active taps, [`ImageError::InvalidImageSize`] if `src` and `dst` sizes
/// do not match, or [`ImageError`] from padding/device dispatch.
pub fn open<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    let mut temp_img = Image::from_size_val(src.size(), T::default())?;
    erode(src, &mut temp_img, kernel, padding_mode, constant_value)?;
    dilate(&temp_img, dst, kernel, padding_mode, constant_value)?;
    Ok(())
}

/// Closing: dilation followed by erosion.
///
/// Fills small holes and smooths object boundaries.
///
/// # Arguments
///
/// * `src` - The source image.
/// * `dst` - The destination image (will be overwritten).
/// * `kernel` - The morphological structuring element ([`Kernel`]).
/// * `padding_mode` - The border handling mode ([`PaddingMode`]).
/// * `constant_value` - The fill value for constant padding.
///
/// # Returns
///
/// `Ok(())` on success, modifying `dst` in place.
///
/// # Errors
///
/// Returns [`ImageError::InvalidKernelLength`] if `kernel` has zero dimensions, a mismatched
/// buffer length, or no active taps, [`ImageError::InvalidImageSize`] if `src` and `dst` sizes
/// do not match, or [`ImageError`] from padding/device dispatch.
pub fn close<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    validate_kernel(kernel)?;
    let mut temp_img = Image::from_size_val(src.size(), T::default())?;
    dilate(src, &mut temp_img, kernel, padding_mode, constant_value)?;
    erode(&temp_img, dst, kernel, padding_mode, constant_value)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphology::kernels::*;

    #[test]
    fn test_box_kernel() -> Result<(), ImageError> {
        let kernel = Kernel::try_new(KernelShape::Box { size: 3 })?;
        assert_eq!(kernel.width(), 3);
        assert_eq!(kernel.height(), 3);
        assert!(kernel.data().iter().all(|&x| x == 1));
        Ok(())
    }

    #[test]
    fn test_cross_kernel() -> Result<(), ImageError> {
        let kernel = Kernel::try_new(KernelShape::Cross { size: 3 })?;
        let data = kernel.data();
        // center row
        assert_eq!(data[3], 1);
        assert_eq!(data[4], 1);
        assert_eq!(data[5], 1);
        // center column
        assert_eq!(data[1], 1);
        assert_eq!(data[7], 1);
        // corners
        assert_eq!(data[0], 0);
        Ok(())
    }

    #[test]
    fn test_ellipse_kernel() -> Result<(), ImageError> {
        let kernel = Kernel::try_new(KernelShape::Ellipse {
            width: 5,
            height: 5,
        })?;
        assert_eq!(kernel.width(), 5);
        assert_eq!(kernel.height(), 5);
        // center
        assert_eq!(kernel.data()[12], 1);
        Ok(())
    }

    #[test]
    fn test_kernel_padding() -> Result<(), ImageError> {
        let kernel = Kernel::try_new(KernelShape::Box { size: 5 })?;
        let (pad_h, pad_w) = kernel.pad();
        assert_eq!(pad_h, 2);
        assert_eq!(pad_w, 2);
        Ok(())
    }

    #[test]
    fn test_dilate_3x3() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 3,
            height: 3,
        };
        let data = vec![0u8, 0, 0, 0, 255, 0, 0, 0, 0];
        let src = Image::new(size, data)?;
        let mut dst = Image::new(size, vec![0u8; 9])?;

        let kernel = Kernel::try_new(KernelShape::Box { size: 3 })?;
        dilate(&src, &mut dst, &kernel, PaddingMode::Constant, [0])?;
        let result = dst.as_slice();

        assert!(
            result.iter().all(|&x| x == 255),
            "All pixels should be 255 after dilation"
        );
        Ok(())
    }

    #[test]
    fn test_erode_3x3() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 3,
            height: 3,
        };
        let src = Image::new(size, vec![255u8; 9])?;
        let mut dst = Image::new(size, vec![0u8; 9])?;

        let kernel = Kernel::try_new(KernelShape::Box { size: 3 })?;
        erode(&src, &mut dst, &kernel, PaddingMode::Constant, [0])?;
        let result = dst.as_slice();

        assert_eq!(result[4], 255, "Center pixel should survive erosion");
        assert_eq!(
            result[0], 0,
            "Corner pixel should be eroded due to zero padding"
        );
        Ok(())
    }

    #[test]
    fn test_open_remove_noise() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };
        let mut data = vec![0u8; 25];
        data[6] = 255;

        let src = Image::new(size, data)?;
        let mut dst = Image::new(size, vec![0u8; 25])?;

        let kernel = Kernel::try_new(KernelShape::Box { size: 3 })?;
        open(&src, &mut dst, &kernel, PaddingMode::Constant, [0])?;
        let result = dst.as_slice();

        assert!(
            result.iter().all(|&x| x == 0),
            "Opening should remove the isolated noise pixel"
        );
        Ok(())
    }

    #[test]
    fn test_close_fill_hole() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 5,
            height: 5,
        };
        let mut data = vec![0u8; 25];
        for y in 1..=3 {
            for x in 1..=3 {
                data[y * 5 + x] = 255;
            }
        }
        data[12] = 0;

        let src = Image::new(size, data)?;
        let mut dst = Image::new(size, vec![0u8; 25])?;

        let kernel = Kernel::try_new(KernelShape::Box { size: 3 })?;
        close(&src, &mut dst, &kernel, PaddingMode::Constant, [0])?;
        let result = dst.as_slice();

        assert_eq!(
            result[12], 255,
            "Closing should fill the hole in the center"
        );
        assert_eq!(result[6], 255);
        assert_eq!(result[18], 255);
        Ok(())
    }

    #[test]
    fn test_kernel_zero_sized_or_empty() {
        assert!(matches!(
            Kernel::try_new(KernelShape::Box { size: 0 }),
            Err(ImageError::InvalidKernelLength(0, 0))
        ));
        assert!(matches!(
            Kernel::try_new(KernelShape::Cross { size: 0 }),
            Err(ImageError::InvalidKernelLength(0, 0))
        ));
        assert!(matches!(
            Kernel::try_new(KernelShape::Ellipse {
                width: 0,
                height: 5
            }),
            Err(ImageError::InvalidKernelLength(0, 5))
        ));
        assert!(matches!(
            Kernel::try_new(KernelShape::Ellipse {
                width: 5,
                height: 0
            }),
            Err(ImageError::InvalidKernelLength(5, 0))
        ));
        assert!(matches!(
            try_box_kernel(0),
            Err(ImageError::InvalidKernelLength(0, 0))
        ));
        assert!(matches!(
            try_cross_kernel(0),
            Err(ImageError::InvalidKernelLength(0, 0))
        ));
        assert!(matches!(
            try_ellipse_kernel(0, 5),
            Err(ImageError::InvalidKernelLength(0, 5))
        ));
        assert!(matches!(
            try_ellipse_kernel(5, 0),
            Err(ImageError::InvalidKernelLength(5, 0))
        ));
    }

    #[test]
    fn test_kernel_overflow() {
        assert!(matches!(
            Kernel::try_new(KernelShape::Box { size: usize::MAX }),
            Err(ImageError::InvalidKernelLength(usize::MAX, usize::MAX))
        ));
        assert!(matches!(
            Kernel::try_new(KernelShape::Ellipse {
                width: usize::MAX,
                height: 2
            }),
            Err(ImageError::InvalidKernelLength(usize::MAX, 2))
        ));
        assert!(matches!(
            try_box_kernel(usize::MAX),
            Err(ImageError::InvalidKernelLength(usize::MAX, usize::MAX))
        ));
        assert!(matches!(
            try_ellipse_kernel(usize::MAX, 2),
            Err(ImageError::InvalidKernelLength(usize::MAX, 2))
        ));
    }

    #[test]
    #[allow(deprecated)]
    #[should_panic(expected = "Invalid kernel length")]
    fn test_kernel_new_zero_panics() {
        let _ = Kernel::new(KernelShape::Box { size: 0 });
    }

    #[test]
    #[allow(deprecated)]
    #[should_panic(expected = "Invalid kernel length")]
    fn test_box_kernel_zero_panics() {
        box_kernel(0);
    }

    #[test]
    #[allow(deprecated)]
    #[should_panic(expected = "Invalid kernel length")]
    fn test_cross_kernel_zero_panics() {
        cross_kernel(0);
    }

    #[test]
    #[allow(deprecated)]
    #[should_panic(expected = "Invalid kernel length")]
    fn test_ellipse_kernel_zero_width_panics() {
        ellipse_kernel(0, 5);
    }

    #[test]
    #[allow(deprecated)]
    #[should_panic(expected = "Invalid kernel length")]
    fn test_ellipse_kernel_zero_height_panics() {
        ellipse_kernel(5, 0);
    }

    #[test]
    #[allow(deprecated)]
    #[should_panic(expected = "Invalid kernel length")]
    fn test_box_kernel_overflow_panics() {
        box_kernel(usize::MAX);
    }

    #[test]
    fn test_ellipse_kernel_1x1_identity() -> Result<(), ImageError> {
        let kernel = Kernel::try_new(KernelShape::Ellipse {
            width: 1,
            height: 1,
        })?;
        assert_eq!(kernel.width(), 1);
        assert_eq!(kernel.height(), 1);
        assert_eq!(kernel.data(), &[1]);
        assert_eq!(kernel.pad(), (0, 0));

        let size = ImageSize {
            width: 2,
            height: 2,
        };
        let src = Image::new(size, vec![10u8, 20, 30, 40])?;
        let mut dst_dilate = Image::new(size, vec![0u8; 4])?;
        let mut dst_erode = Image::new(size, vec![0u8; 4])?;

        dilate(&src, &mut dst_dilate, &kernel, PaddingMode::Constant, [0])?;
        erode(&src, &mut dst_erode, &kernel, PaddingMode::Constant, [0])?;

        assert_eq!(dst_dilate.as_slice(), src.as_slice());
        assert_eq!(dst_erode.as_slice(), src.as_slice());
        Ok(())
    }

    #[test]
    fn test_dilate_erode_invalid_kernel() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 3,
            height: 3,
        };
        let src = Image::new(size, vec![255u8; 9])?;
        let mut dst = Image::new(size, vec![0u8; 9])?;

        // Zero-tap kernel with no active elements
        let zero_tap_kernel = Kernel {
            data: vec![0u8; 9],
            width: 3,
            height: 3,
        };
        assert!(!zero_tap_kernel.is_valid());

        assert!(matches!(
            dilate(&src, &mut dst, &zero_tap_kernel, PaddingMode::Constant, [0]),
            Err(ImageError::InvalidKernelLength(3, 3))
        ));
        assert!(matches!(
            erode(&src, &mut dst, &zero_tap_kernel, PaddingMode::Constant, [0]),
            Err(ImageError::InvalidKernelLength(3, 3))
        ));
        assert!(matches!(
            open(&src, &mut dst, &zero_tap_kernel, PaddingMode::Constant, [0]),
            Err(ImageError::InvalidKernelLength(3, 3))
        ));
        assert!(matches!(
            close(&src, &mut dst, &zero_tap_kernel, PaddingMode::Constant, [0]),
            Err(ImageError::InvalidKernelLength(3, 3))
        ));

        // Mismatched buffer length
        let mismatched_len_kernel = Kernel {
            data: vec![1u8; 4],
            width: 3,
            height: 3,
        };
        assert!(!mismatched_len_kernel.is_valid());
        assert!(matches!(
            dilate(
                &src,
                &mut dst,
                &mismatched_len_kernel,
                PaddingMode::Constant,
                [0]
            ),
            Err(ImageError::InvalidKernelLength(3, 3))
        ));

        // Zero-sized kernel
        let zero_sized_kernel = Kernel {
            data: vec![],
            width: 0,
            height: 0,
        };
        assert!(matches!(
            dilate(
                &src,
                &mut dst,
                &zero_sized_kernel,
                PaddingMode::Constant,
                [0]
            ),
            Err(ImageError::InvalidKernelLength(0, 0))
        ));
        assert!(matches!(
            erode(
                &src,
                &mut dst,
                &zero_sized_kernel,
                PaddingMode::Constant,
                [0]
            ),
            Err(ImageError::InvalidKernelLength(0, 0))
        ));

        Ok(())
    }
}
