use super::box_u8::{self, Extremum};
use super::kernels::Kernel;
use crate::padding::{spatial_padding, Padding2D, PaddingMode};
use crate::parallel::prelude::*;
use kornia_image::{Image, ImageError, ImageSize};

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
/// Ok(()) on success.
///
/// # Errors
///
/// * [`ImageError::InvalidKernelLength`] if `kernel` is empty (it has a zero
///   side). `dst` is not modified.
/// * [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size.
/// * [`ImageError::MixedResidency`] if one image is on the host and the other on
///   a CUDA device.
/// * [`ImageError::DeviceMismatch`] if the images are on different CUDA devices.
/// * [`ImageError::Cuda`] if CUDA images are not `u8`, have more than 4 channels
///   or an empty side, if the structuring element is too large for the device
///   kernel, or if the driver fails.
pub fn dilate<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    kernel.check_not_empty()?;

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

    if box_u8::try_filter(&padded, dst, kernel, Extremum::Max) {
        return Ok(());
    }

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
/// Ok(()) on success.
///
/// # Errors
///
/// * [`ImageError::InvalidKernelLength`] if `kernel` is empty (it has a zero
///   side). `dst` is not modified.
/// * [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size.
/// * [`ImageError::MixedResidency`] if one image is on the host and the other on
///   a CUDA device.
/// * [`ImageError::DeviceMismatch`] if the images are on different CUDA devices.
/// * [`ImageError::Cuda`] if CUDA images are not `u8`, have more than 4 channels
///   or an empty side, if the structuring element is too large for the device
///   kernel, or if the driver fails.
pub fn erode<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    kernel.check_not_empty()?;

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

    if box_u8::try_filter(&padded, dst, kernel, Extremum::Min) {
        return Ok(());
    }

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
/// The intermediate result is a temporary image allocated on every call: host
/// memory for host images, device memory on the source's stream for CUDA images.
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
/// Ok(()) on success.
///
/// # Errors
///
/// * [`ImageError::InvalidKernelLength`] if `kernel` is empty (it has a zero
///   side). `dst` is not modified.
/// * [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size.
/// * [`ImageError::MixedResidency`] if one image is on the host and the other on
///   a CUDA device.
/// * [`ImageError::DeviceMismatch`] if the images are on different CUDA devices.
/// * [`ImageError::Cuda`] if CUDA images are not `u8`, have more than 4 channels
///   or an empty side, if the structuring element is too large for the device
///   kernel, or if the driver fails.
pub fn open<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    kernel.check_not_empty()?;

    // See `dilate` — same device routing; the temporary below is host memory.
    #[cfg(feature = "cuda")]
    if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
        return super::cuda::open_close_device(
            src,
            dst,
            kernel,
            padding_mode,
            constant_value,
            crate::cuda::morphology::MorphOp::Erode,
        );
    }

    let mut temp_img = Image::from_size_val(src.size(), T::default())?;
    erode(src, &mut temp_img, kernel, padding_mode, constant_value)?;
    dilate(&temp_img, dst, kernel, padding_mode, constant_value)?;
    Ok(())
}

/// Closing: dilation followed by erosion.
///
/// Fills small holes and smooths object boundaries.
///
/// The intermediate result is a temporary image allocated on every call: host
/// memory for host images, device memory on the source's stream for CUDA images.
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
/// Ok(()) on success.
///
/// # Errors
///
/// * [`ImageError::InvalidKernelLength`] if `kernel` is empty (it has a zero
///   side). `dst` is not modified.
/// * [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size.
/// * [`ImageError::MixedResidency`] if one image is on the host and the other on
///   a CUDA device.
/// * [`ImageError::DeviceMismatch`] if the images are on different CUDA devices.
/// * [`ImageError::Cuda`] if CUDA images are not `u8`, have more than 4 channels
///   or an empty side, if the structuring element is too large for the device
///   kernel, or if the driver fails.
pub fn close<T: Copy + Default + Send + Sync + Ord + 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError> {
    kernel.check_not_empty()?;

    // See `dilate` — same device routing; the temporary below is host memory.
    #[cfg(feature = "cuda")]
    if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
        return super::cuda::open_close_device(
            src,
            dst,
            kernel,
            padding_mode,
            constant_value,
            crate::cuda::morphology::MorphOp::Dilate,
        );
    }

    let mut temp_img = Image::from_size_val(src.size(), T::default())?;
    dilate(src, &mut temp_img, kernel, padding_mode, constant_value)?;
    erode(&temp_img, dst, kernel, padding_mode, constant_value)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphology::kernels::KernelShape;

    #[test]
    fn test_box_kernel() {
        let kernel = Kernel::new(KernelShape::Box { size: 3 });
        assert_eq!(kernel.width(), 3);
        assert_eq!(kernel.height(), 3);
        assert!(kernel.data().iter().all(|&x| x == 1));
    }

    #[test]
    fn test_cross_kernel() {
        let kernel = Kernel::new(KernelShape::Cross { size: 3 });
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
    }

    /// Exact masks: one centred run of ones per row, anchored at
    /// `Kernel::pad()`, halves rounded to even.
    #[test]
    #[rustfmt::skip]
    fn test_ellipse_kernel_matches_reference() {
        let cases: [(usize, usize, &[u8]); 7] = [
            (3, 3, &[
                0, 1, 0,
                1, 1, 1,
                0, 1, 0,
            ]),
            (5, 5, &[
                0, 0, 1, 0, 0,
                1, 1, 1, 1, 1,
                1, 1, 1, 1, 1,
                1, 1, 1, 1, 1,
                0, 0, 1, 0, 0,
            ]),
            (7, 7, &[
                0, 0, 0, 1, 0, 0, 0,
                0, 1, 1, 1, 1, 1, 0,
                1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1,
                0, 1, 1, 1, 1, 1, 0,
                0, 0, 0, 1, 0, 0, 0,
            ]),
            // Even size: anchored at (2, 2) like Kernel::pad().
            (4, 4, &[
                0, 0, 1, 0,
                1, 1, 1, 1,
                1, 1, 1, 1,
                1, 1, 1, 1,
            ]),
            // Non-square (width 5, height 3).
            (5, 3, &[
                0, 0, 1, 0, 0,
                1, 1, 1, 1, 1,
                0, 0, 1, 0, 0,
            ]),
            (1, 5, &[1, 1, 1, 1, 1]),
            (5, 1, &[0, 0, 1, 0, 0]),
        ];
        for (width, height, expected) in cases {
            let kernel = Kernel::new(KernelShape::Ellipse { width, height });
            assert_eq!(kernel.width(), width);
            assert_eq!(kernel.height(), height);
            assert_eq!(kernel.data(), expected, "ellipse {width}x{height}");
        }
    }

    #[test]
    fn test_ellipse_kernel_zero_size() {
        let kernel = Kernel::new(KernelShape::Ellipse {
            width: 0,
            height: 5,
        });
        assert!(kernel.data().is_empty());
    }

    /// An empty element is an error on every op and pixel type path (`u8` boxes
    /// have their own), and `dst` keeps its content instead of turning zero.
    #[test]
    fn empty_kernel_is_an_error_and_keeps_dst() -> Result<(), ImageError> {
        fn check<T: Copy + Default + Send + Sync + Ord + std::fmt::Debug + 'static>(
            src_value: T,
            dst_value: T,
        ) -> Result<(), ImageError> {
            let size = ImageSize {
                width: 5,
                height: 4,
            };
            let src = Image::<T, 2>::from_size_val(size, src_value)?;
            let mut dst = Image::<T, 2>::from_size_val(size, dst_value)?;
            let shapes = [
                KernelShape::Box { size: 0 },
                KernelShape::Cross { size: 0 },
                KernelShape::Ellipse {
                    width: 3,
                    height: 0,
                },
                KernelShape::Ellipse {
                    width: 0,
                    height: 3,
                },
            ];
            for shape in shapes {
                let kernel = Kernel::new(shape.clone());
                let sides = (kernel.width(), kernel.height());
                for (name, op) in [
                    ("dilate", dilate as fn(&_, &mut _, &_, _, _) -> _),
                    ("erode", erode),
                    ("open", open),
                    ("close", close),
                ] {
                    let result = op(
                        &src,
                        &mut dst,
                        &kernel,
                        PaddingMode::Replicate,
                        [src_value; 2],
                    );
                    assert!(
                        matches!(result, Err(ImageError::InvalidKernelLength(w, h)) if (w, h) == sides),
                        "{name} {shape:?}: got {result:?}"
                    );
                    assert!(
                        dst.as_slice().iter().all(|v| *v == dst_value),
                        "{name} {shape:?}: dst changed"
                    );
                }
            }
            Ok(())
        }
        check(200u8, 7)?;
        check(-200i16, 7)
    }

    /// Dilating one bright pixel must draw the kernel centred on that pixel
    /// (before the fix, the shape was shifted towards the bottom-right).
    /// Constant border, value 0.
    #[test]
    fn test_dilate_ellipse_is_centred() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 7,
            height: 7,
        };
        let mut data = vec![0u8; 49];
        data[3 * 7 + 3] = 255;
        let src = Image::new(size, data)?;
        let mut dst = Image::new(size, vec![0u8; 49])?;

        let kernel = Kernel::new(KernelShape::Ellipse {
            width: 5,
            height: 5,
        });
        dilate(&src, &mut dst, &kernel, PaddingMode::Constant, [0])?;

        #[rustfmt::skip]
        let expected: [u8; 49] = [
            0,   0,   0,   0,   0,   0, 0,
            0,   0,   0, 255,   0,   0, 0,
            0, 255, 255, 255, 255, 255, 0,
            0, 255, 255, 255, 255, 255, 0,
            0, 255, 255, 255, 255, 255, 0,
            0,   0,   0, 255,   0,   0, 0,
            0,   0,   0,   0,   0,   0, 0,
        ];
        assert_eq!(dst.as_slice(), &expected);
        Ok(())
    }

    #[test]
    fn test_kernel_padding() {
        let kernel = Kernel::new(KernelShape::Box { size: 5 });
        let (pad_h, pad_w) = kernel.pad();
        assert_eq!(pad_h, 2);
        assert_eq!(pad_w, 2);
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

        let kernel = Kernel::new(KernelShape::Box { size: 3 });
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

        let kernel = Kernel::new(KernelShape::Box { size: 3 });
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

        let kernel = Kernel::new(KernelShape::Box { size: 3 });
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

        let kernel = Kernel::new(KernelShape::Box { size: 3 });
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
}
