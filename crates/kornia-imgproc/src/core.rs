// reference: https://www.strchr.com/standard_deviation_in_one_pass
use crate::color::kernel_common::{check_host, check_host_pair};
use crate::parallel::prelude::*;
use kornia_image::{Image, ImageError};

/// Compute the mean and standard deviation of an image.
///
/// The mean and standard deviation are computed for each channel
/// of the image in one pass.
///
/// # Arguments
///
/// * `image` - The input image to compute the mean and standard deviation.
///
/// # Returns
///
/// A tuple containing the mean and standard deviation of the image.
/// The first element of the tuple is the standard deviation and the
/// second element is the mean.
///
/// # Panics
///
/// If `image` is in device memory.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::core::std_mean;
///
/// let image = Image::<u8, 3>::new(
///    ImageSize {
///      width: 2,
///      height: 2,
///  },
/// vec![0, 1, 2, 253, 254, 255, 128, 129, 130, 64, 65, 66],
/// ).unwrap();
///
/// let (std, mean) = std_mean(&image);
///
/// assert_eq!(std, [93.5183805462862, 93.5183805462862, 93.5183805462862]);
/// assert_eq!(mean, [111.25, 112.25, 113.25]);
/// ```
pub fn std_mean(image: &Image<u8, 3>) -> ([f64; 3], [f64; 3]) {
    let (sum, sq_sum) = image.as_slice().chunks_exact(3).fold(
        ([0f64; 3], [0f64; 3]),
        |(mut sum, mut sq_sum), pixel| {
            sum.iter_mut()
                .zip(pixel.iter())
                .for_each(|(s, &p)| *s += p as f64);
            sq_sum
                .iter_mut()
                .zip(pixel.iter())
                .for_each(|(s, &p)| *s += (p as f64).powi(2));
            (sum, sq_sum)
        },
    );

    let n = (image.width() * image.height()) as f64;
    let mean = [sum[0] / n, sum[1] / n, sum[2] / n];

    let variance = [
        (sq_sum[0] / n - mean[0].powi(2)).sqrt(),
        (sq_sum[1] / n - mean[1].powi(2)).sqrt(),
        (sq_sum[2] / n - mean[2].powi(2)).sqrt(),
    ];

    (variance, mean)
}

/// Perform a bitwise AND operation between two images using a mask.
///
/// The mask is a binary image where the value 0 is considered as False
/// and any other value is considered as True.
///
/// # Arguments
///
/// * `src1` - The first input image.
/// * `src2` - The second input image.
/// * `dst` - The output image.
/// * `mask` - The binary mask to apply to the image.
///
/// # Returns
///
/// The output image after applying the mask.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::core::bitwise_and;
///
/// let image = Image::<u8, 3>::new(
///    ImageSize {
///        width: 2,
///        height: 2,
///    },
///    vec![0, 1, 2, 253, 254, 255, 128, 129, 130, 64, 65, 66],
/// ).unwrap();
///
/// let mask = Image::<u8, 1>::new(
///    ImageSize {
///        width: 2,
///        height: 2,
///    },
///    vec![255, 0, 255, 0],
/// ).unwrap();
///
/// let mut output = Image::<u8, 3>::from_size_val(image.size(), 0).unwrap();
///
/// bitwise_and(&image, &image, &mut output, &mask).unwrap();
///
/// assert_eq!(output.size().width, 2);
/// assert_eq!(output.size().height, 2);
///
/// assert_eq!(output.as_slice(), &vec![0, 1, 2, 0, 0, 0, 128, 129, 130, 0, 0, 0]);
/// ```
pub fn bitwise_and<const C: usize>(
    src1: &Image<u8, C>,
    src2: &Image<u8, C>,
    dst: &mut Image<u8, C>,
    mask: &Image<u8, 1>,
) -> Result<(), ImageError> {
    if src1.size() != src2.size() {
        return Err(ImageError::InvalidImageSize(
            src1.cols(),
            src1.rows(),
            src2.cols(),
            src2.rows(),
        ));
    }

    if src1.size() != mask.size() {
        return Err(ImageError::InvalidImageSize(
            src1.cols(),
            src1.rows(),
            mask.cols(),
            mask.rows(),
        ));
    }

    if src1.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src1.cols(),
            src1.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    check_host_pair(src1, dst)?;
    check_host(src2)?;
    check_host(mask)?;

    // apply the mask to the image

    dst.as_slice_mut()
        .chunks_exact_mut(C)
        .zip(src1.as_slice().chunks_exact(C))
        .zip(src2.as_slice().chunks_exact(C))
        .zip(mask.as_slice().iter())
        .for_each(|(((dst_chunk, src1_chunk), src2_chunk), &mask_chunk)| {
            dst_chunk
                .iter_mut()
                .zip(src1_chunk.iter().zip(src2_chunk.iter()))
                .for_each(|(dst_pixel, (src1_pixel, src2_pixel))| {
                    *dst_pixel = if mask_chunk != 0 {
                        src1_pixel & src2_pixel
                    } else {
                        0
                    };
                });
        });

    Ok(())
}

/// Concatenates images from left to right into `dst`.
///
/// Source widths may differ. Images with zero columns are skipped, and columns
/// to the right of the last image keep their original values. An empty list
/// leaves the destination untouched.
///
/// With the `cuda` feature, all images must be on the host or share a CUDA
/// context. Copies run asynchronously on the source streams. Synchronize the
/// CUDA context before accessing unified memory from the CPU.
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] if any source height differs from
/// the destination height or the combined width exceeds the destination width.
/// Mixing host and device images returns [`ImageError::MixedResidency`].
/// Different CUDA devices return [`ImageError::DeviceMismatch`]. Incompatible
/// contexts on one device, storage errors and driver failures return [`ImageError::Cuda`].
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::core::hconcat;
///
/// let image1 = Image::<u8, 3>::new(
///     ImageSize {
///         width: 2,
///         height: 2,
///     },
///     vec![0, 1, 2, 253, 254, 255, 128, 129, 130, 64, 65, 66],
/// ).unwrap();
///
/// let image2 = Image::<u8, 3>::new(
///     ImageSize {
///         width: 2,
///         height: 2,
///     },
///     vec![128, 129, 130, 64, 65, 66, 253, 254, 255, 0, 1, 2],
/// ).unwrap();
///
/// let mut output = Image::<u8, 3>::from_size_val(
///     ImageSize {
///         width: 4,
///         height: 2,
///     },
///     0,
/// ).unwrap();
///
/// hconcat(vec![&image1, &image2], &mut output).unwrap();
/// ```
pub fn hconcat<const C: usize>(
    src: Vec<&Image<u8, C>>,
    dst: &mut Image<u8, C>,
) -> Result<(), ImageError> {
    // check that all images have the same height
    let mut count_cols = 0usize;
    for img in src.iter() {
        if img.rows() != dst.rows() {
            return Err(ImageError::InvalidImageSize(
                img.cols(),
                img.rows(),
                dst.cols(),
                dst.rows(),
            ));
        }
        count_cols = count_cols
            .checked_add(img.cols())
            .ok_or(ImageError::CastError)?;
    }

    if count_cols > dst.cols() {
        return Err(ImageError::InvalidImageSize(
            count_cols,
            dst.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    let dst_cols = kornia_tensor::tensor::checked_numel(&[dst.cols(), C])?;

    #[cfg(feature = "cuda")]
    {
        use crate::cuda::dispatch::{
            device_exec_for, device_slices, is_device, single_residency, untyped_device_err,
            Residency,
        };

        // Check every source, even a zero-width one, before issuing the first copy.
        let device = is_device(dst);
        if src.iter().any(|&img| {
            is_device(img) != device || (device && img.storage.backend() != dst.storage.backend())
        }) {
            return Err(ImageError::MixedResidency);
        }
        if !src.is_empty() && matches!(single_residency(dst)?, Residency::Device(_)) {
            use cudarc::driver::{sys, DevicePtr, DevicePtrMut};

            // Public tensor shapes can differ from the underlying allocation.
            let check_len = |img: &Image<u8, C>, name: &str| {
                let required = img.size().checked_len(C)?;
                let slice = img.as_cudaslice().ok_or_else(|| untyped_device_err(name))?;
                if slice.len() < required {
                    return Err(ImageError::InvalidChannelShape(slice.len(), required));
                }
                Ok(())
            };
            check_len(dst, "destination")?;
            let target = dst
                .cuda_stream()
                .ok_or_else(|| untyped_device_err("destination"))?;
            for &img in &src {
                check_len(img, "source")?;
                let source = img
                    .cuda_stream()
                    .ok_or_else(|| untyped_device_err("source"))?;
                if source.context().ordinal() != target.context().ordinal() {
                    return Err(ImageError::DeviceMismatch);
                }
                // Even on one GPU, events cannot be recorded in a different context.
                if source.context() != target.context() {
                    return Err(ImageError::Cuda(
                        "hconcat requires a shared CUDA context".into(),
                    ));
                }
            }

            let mut offset = 0;
            for img in src {
                let width = img.cols() * C;
                if width == 0 || img.rows() == 0 {
                    continue;
                }
                // Fence each source stream against the destination only when copying.
                let stream = img
                    .cuda_stream()
                    .ok_or_else(|| untyped_device_err("source"))?;
                let exec = device_exec_for(stream, &dst.0)?;
                let (input, output) = device_slices!(img, dst);
                exec.run(|stream| {
                    stream
                        .context()
                        .bind_to_thread()
                        .map_err(|e| ImageError::Cuda(e.to_string()))?;
                    let (src_ptr, _read) = input.device_ptr(stream);
                    let (dst_ptr, _write) = output.device_ptr_mut(stream);
                    let copy = sys::CUDA_MEMCPY2D {
                        srcXInBytes: 0,
                        srcY: 0,
                        srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        srcHost: std::ptr::null(),
                        srcDevice: src_ptr,
                        srcArray: std::ptr::null_mut(),
                        srcPitch: width,
                        dstXInBytes: offset,
                        dstY: 0,
                        dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
                        dstHost: std::ptr::null_mut(),
                        dstDevice: dst_ptr,
                        dstArray: std::ptr::null_mut(),
                        dstPitch: dst_cols,
                        WidthInBytes: width,
                        Height: img.rows(),
                    };
                    // SAFETY: Both disjoint u8 buffers cover rows * pitch, checked
                    // above. The checked width sum bounds offset + width by dstPitch.
                    // The shared context is current and both stream guards live
                    // through enqueue, ordering accesses to the two allocations.
                    unsafe { sys::cuMemcpy2DAsync_v2(&copy, stream.cu_stream()) }
                        .result()
                        .map_err(|e| ImageError::Cuda(e.to_string()))
                })?;
                offset += width;
            }
            return Ok(());
        }
    }
    for img in &src {
        check_host_pair(img, dst)?;
    }

    // Copy each source image into the destination image. 16-row chunks so
    // rayon spawns O(cores) tasks, not O(rows) — concat is pure memcpy so
    // per-row spawn overhead would otherwise dominate.
    const ROWS_PER_TASK: usize = 16;
    let mut offset = 0;
    for img in src {
        let img_cols = img.cols() * C;
        if img_cols == 0 {
            continue;
        }
        dst.as_slice_mut()
            .par_chunks_mut(ROWS_PER_TASK * dst_cols)
            .zip_eq(img.as_slice().par_chunks(ROWS_PER_TASK * img_cols))
            .for_each(|(dst_big, src_big)| {
                dst_big
                    .chunks_exact_mut(dst_cols)
                    .zip(src_big.chunks_exact(img_cols))
                    .for_each(|(dst_row, src_row)| {
                        dst_row[offset..offset + img_cols].copy_from_slice(src_row);
                    });
            });
        offset += img_cols;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use kornia_image::{Image, ImageError, ImageSize};

    #[test]
    fn test_std_mean() -> Result<(), ImageError> {
        let image = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![0, 1, 2, 253, 254, 255, 128, 129, 130, 64, 65, 66],
        )?;

        let std_expected = [93.5183805462862, 93.5183805462862, 93.5183805462862];
        let mean_expected = [111.25, 112.25, 113.25];

        let (std, mean) = super::std_mean(&image);
        assert_eq!(std, std_expected);
        assert_eq!(mean, mean_expected);
        Ok(())
    }

    #[test]
    fn test_bitwise_and() -> Result<(), ImageError> {
        let image = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![0, 1, 2, 253, 254, 255, 128, 129, 130, 64, 65, 66],
        )?;

        let mask = Image::<u8, 1>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![255, 0, 255, 0],
        )?;

        let mut output = Image::<u8, 3>::from_size_val(image.size(), 0)?;

        super::bitwise_and(&image, &image, &mut output, &mask)?;

        assert_eq!(output.size().width, 2);
        assert_eq!(output.size().height, 2);
        assert_eq!(output.num_channels(), 3);

        assert_eq!(
            output.as_slice(),
            vec![0, 1, 2, 0, 0, 0, 128, 129, 130, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn test_hconcat() -> Result<(), ImageError> {
        #[rustfmt::skip]
        let image1 = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![
                0, 1, 2,
                253, 254, 255,
                128, 129, 130,
                64, 65, 66,
            ]
        )?;

        #[rustfmt::skip]
        let image2 = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![
                128, 129, 130,
                64, 65, 66,
                253, 254, 255,
                0, 1, 2,
            ]
        )?;

        #[rustfmt::skip]
        let expected = vec![
            0, 1, 2, 253, 254, 255,
            128, 129, 130, 64, 65, 66,
            128, 129, 130, 64, 65, 66,
            253, 254, 255, 0, 1, 2,
        ];

        let mut output = Image::<u8, 3>::from_size_val(
            ImageSize {
                width: 4,
                height: 2,
            },
            0,
        )?;

        super::hconcat(vec![&image1, &image2], &mut output)?;

        assert_eq!(output.size().width, 4);
        assert_eq!(output.size().height, 2);
        assert_eq!(output.num_channels(), 3);

        assert_eq!(output.as_slice(), expected);
        Ok(())
    }

    #[test]
    fn hconcat_uses_preceding_widths_and_preserves_spare_columns() -> Result<(), ImageError> {
        let left = Image::<u8, 1>::new([2, 1].into(), vec![11, 12])?;
        let middle = Image::new([1, 1].into(), vec![21])?;
        let right = Image::new([2, 1].into(), vec![31, 32])?;
        let mut dst = Image::from_size_val([6, 1].into(), 99)?;

        super::hconcat(vec![&left, &middle, &right], &mut dst)?;

        assert_eq!(dst.as_slice(), &[11, 12, 21, 31, 32, 99]);
        Ok(())
    }

    #[test]
    fn hconcat_places_rgb_rows_at_pixel_boundaries() -> Result<(), ImageError> {
        let left = Image::<u8, 3>::new([1, 2].into(), vec![1, 2, 3, 4, 5, 6])?;
        let right = Image::new([2, 2].into(), (11..=22).collect())?;
        let mut dst = Image::from_size_val([4, 2].into(), 99)?;

        super::hconcat(vec![&left, &right], &mut dst)?;

        assert_eq!(
            dst.as_slice(),
            &[
                1, 2, 3, 11, 12, 13, 14, 15, 16, 99, 99, 99, 4, 5, 6, 17, 18, 19, 20, 21, 22, 99,
                99, 99,
            ]
        );
        Ok(())
    }

    #[test]
    fn hconcat_skips_zero_width_inputs() -> Result<(), ImageError> {
        let empty = Image::<u8, 1>::new([0, 1].into(), vec![])?;
        let pixel = Image::new([1, 1].into(), vec![7])?;
        let mut dst = Image::from_size_val([2, 1].into(), 99)?;

        super::hconcat(vec![&empty, &pixel, &empty, &pixel], &mut dst)?;
        assert_eq!(dst.as_slice(), &[7, 7]);

        let mut zero_width = Image::new([0, 1].into(), vec![])?;
        super::hconcat(vec![&empty], &mut zero_width)?;
        assert!(zero_width.as_slice().is_empty());
        Ok(())
    }

    #[test]
    fn hconcat_rejects_different_heights_before_writing() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new([1, 2].into(), vec![11, 12])?;
        let mut dst = Image::from_size_val([2, 1].into(), 99)?;

        assert!(matches!(
            super::hconcat(vec![&src], &mut dst),
            Err(ImageError::InvalidImageSize(..))
        ));
        assert_eq!(dst.as_slice(), &[99, 99]);
        Ok(())
    }

    #[test]
    fn hconcat_empty_and_overwide_inputs_leave_destination_intact() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::from_size_val([2, 2].into(), 7)?;
        let mut dst = Image::from_size_val([3, 2].into(), 99)?;
        super::hconcat(vec![], &mut dst)?;
        assert_eq!(dst.as_slice(), &[99; 6]);
        assert!(matches!(
            super::hconcat(vec![&src, &src], &mut dst),
            Err(ImageError::InvalidImageSize(4, 2, 3, 2))
        ));
        assert_eq!(dst.as_slice(), &[99; 6]);
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::hconcat;
    use crate::cuda::color::test_utils::{default_stream, separate_context};
    use cudarc::driver::CudaContext;
    use kornia_image::{Image, ImageError};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Compare each byte, including the spare column at the end of every row.
    fn check_rows<const C: usize>(right_width: usize) -> TestResult {
        let stream = default_stream();
        let other = stream.context().new_stream()?;
        let left = Image::<u8, C>::new([2, 3].into(), (1..).take(6 * C).collect())?;
        let right = Image::new(
            [right_width, 3].into(),
            (31..).take(right_width * 3 * C).collect(),
        )?;
        let mut expected = Image::from_size_val([3 + right_width, 3].into(), 99)?;
        let mut dst = expected.to_cuda(&stream)?;
        hconcat(vec![&left, &right], &mut expected)?;
        let a = left.to_cuda(&stream)?;
        let b = right.to_cuda(&other)?;
        hconcat(vec![&a, &b], &mut dst)?;
        assert_eq!(dst.to_host_owned()?.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn hconcat_rows_bit_exact() -> TestResult {
        for width in [1, 2, 3] {
            check_rows::<1>(width)?;
            check_rows::<3>(width)?;
        }
        Ok(())
    }

    #[test]
    fn hconcat_empty_and_zero_width() -> TestResult {
        let stream = default_stream();
        let a = Image::<u8, 1>::new([2, 1].into(), vec![11, 12])?.to_cuda(&stream)?;
        let b = Image::new([1, 1].into(), vec![21])?.to_cuda(&stream)?;
        let c = Image::new([2, 1].into(), vec![31, 32])?.to_cuda(&stream)?;
        let empty = Image::zeros_cuda([0, 1].into(), &stream)?;
        let mut dst = Image::from_size_val([6, 1].into(), 99)?.to_cuda(&stream)?;
        hconcat(vec![], &mut dst)?;
        assert_eq!(dst.to_host_owned()?.as_slice(), &[99; 6]);
        let host_empty = Image::new([0, 1].into(), vec![])?;
        assert!(matches!(
            hconcat(vec![&a, &host_empty], &mut dst),
            Err(ImageError::MixedResidency)
        ));
        assert_eq!(dst.to_host_owned()?.as_slice(), &[99; 6]);
        hconcat(vec![&a, &empty, &b, &c], &mut dst)?;
        assert_eq!(dst.to_host_owned()?.as_slice(), &[11, 12, 21, 31, 32, 99]);
        let mut zero = Image::zeros_cuda(empty.size(), &stream)?;
        hconcat(vec![&empty], &mut zero)?;
        Ok(())
    }

    #[test]
    fn hconcat_validates_all_inputs_before_copying() -> TestResult {
        let stream = default_stream();
        let host = Image::<u8, 1>::from_size_val([2, 2].into(), 7)?;
        let src = host.to_cuda(&stream)?;
        let mut cpu = Image::from_size_val([4, 2].into(), 99)?;
        let mut dst = cpu.to_cuda(&stream)?;
        let mut short = Image::zeros_cuda([1, 2].into(), &stream)?;
        short.0.shape[1] = 2;
        assert!(matches!(
            hconcat(vec![&src, &short], &mut dst),
            Err(ImageError::InvalidChannelShape(2, 4))
        ));
        let wrong = Image::zeros_cuda([1, 4].into(), &stream)?;
        assert!(matches!(
            hconcat(vec![&src, &wrong], &mut dst),
            Err(ImageError::InvalidImageSize(1, 4, 4, 2))
        ));
        assert!(matches!(
            hconcat(vec![&src, &src, &src], &mut dst),
            Err(ImageError::InvalidImageSize(6, 2, 4, 2))
        ));
        assert!(matches!(
            hconcat(vec![&src, &host], &mut dst),
            Err(ImageError::MixedResidency)
        ));
        assert!(matches!(
            hconcat(vec![&host, &src], &mut cpu),
            Err(ImageError::MixedResidency)
        ));
        assert_eq!(cpu.as_slice(), &[99; 8]);
        assert_eq!(dst.to_host_owned()?.as_slice(), cpu.as_slice());
        Ok(())
    }

    #[test]
    fn hconcat_rejects_another_context_before_copying() -> TestResult {
        let stream = default_stream();
        let other = separate_context().default_stream();
        let a = Image::<u8, 1>::zeros_cuda([1, 1].into(), &stream)?;
        let b = Image::zeros_cuda(a.size(), &other)?;
        let mut dst = Image::from_size_val([2, 1].into(), 99)?.to_cuda(&stream)?;
        assert!(matches!(
            hconcat(vec![&a, &b], &mut dst),
            Err(ImageError::Cuda(message)) if message.contains("context")
        ));
        assert_eq!(dst.to_host_owned()?.as_slice(), &[99, 99]);
        Ok(())
    }

    #[test]
    fn hconcat_rejects_another_device_when_available() -> TestResult {
        let stream = default_stream();
        if CudaContext::device_count()? < 2 {
            eprintln!("hconcat device mismatch requires two CUDA devices");
            return Ok(());
        }
        let other = CudaContext::new(1)?.default_stream();
        let a = Image::<u8, 1>::zeros_cuda([1, 1].into(), &stream)?;
        let b = Image::zeros_cuda(a.size(), &other)?;
        let mut dst = Image::from_size_val([2, 1].into(), 99)?.to_cuda(&stream)?;
        assert!(matches!(
            hconcat(vec![&a, &b], &mut dst),
            Err(ImageError::DeviceMismatch)
        ));
        assert_eq!(dst.to_host_owned()?.as_slice(), &[99, 99]);
        Ok(())
    }
}
