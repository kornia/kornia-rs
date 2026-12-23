use num_traits::Zero;
use std::cmp::PartialOrd;

use kornia_image::{Image, ImageError};

use crate::color::kernel_common::{check_size, par_strip_dispatch};
use crate::filter::box_sum::map_box_means;
use crate::histogram::compute_histogram;
use crate::parallel;

/// Number of levels of a `u8` pixel.
const NUM_LEVELS: usize = 256;

/// Images below this many bytes are thresholded on the calling thread. Waking
/// the workers can cost about a millisecond, longer than the comparison takes.
const SERIAL_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

/// Adaptive mean binary thresholding for grayscale `u8` images.
///
/// Compares each pixel with the rounded mean of its centred square window
/// minus an integer offset. Pixels strictly above the threshold become the
/// configured maximum; the rest become zero. Borders replicate the nearest
/// edge pixel, including when the window is larger than the image.
///
/// Reference: OpenCV `adaptiveThreshold` with `ADAPTIVE_THRESH_MEAN_C` and
/// `THRESH_BINARY`. This API accepts an integer offset and a `u8` maximum.
///
/// The mean is the exact window sum divided by the window area, rounded half
/// up.
///
/// Runs in O(width × height) for any window size, on the calling thread.
#[derive(Clone, Debug)]
pub struct AdaptiveThresholdMean {
    block_size: usize,
    offset: i16,
    max_value: u8,
}

impl AdaptiveThresholdMean {
    /// Validate a configuration.
    ///
    /// # Arguments
    ///
    /// * `block_size` - Odd window side in pixels, greater than one.
    /// * `offset` - Integer brightness offset subtracted from the rounded mean.
    /// * `max_value` - Output value for pixels above the local threshold.
    ///
    /// # Errors
    ///
    /// [`ImageError::InvalidKernelLength`] if the window is even, less than
    /// three, or too large for its sum and rounding term to fit in `u64`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_imgproc::threshold::AdaptiveThresholdMean;
    /// let threshold = AdaptiveThresholdMean::new(31, 10, 255)?;
    /// # Ok::<(), kornia_image::ImageError>(())
    /// ```
    pub fn new(block_size: usize, offset: i16, max_value: u8) -> Result<Self, ImageError> {
        let invalid_kernel = || ImageError::InvalidKernelLength(block_size, block_size);
        if block_size < 3 || block_size.is_multiple_of(2) {
            return Err(invalid_kernel());
        }
        (block_size as u64)
            .checked_mul(block_size as u64)
            .filter(|&area| {
                area.checked_mul(u64::from(u8::MAX))
                    .and_then(|v| v.checked_add(area / 2))
                    .is_some()
            })
            .ok_or_else(invalid_kernel)?;
        Ok(Self {
            block_size,
            offset,
            max_value,
        })
    }

    /// Apply this threshold.
    ///
    /// Empty host images succeed without writing output.
    ///
    /// # Arguments
    ///
    /// * `src` - Host-resident single-channel `u8` image.
    /// * `dst` - Host-resident output with the same dimensions as `src`.
    ///
    /// # Returns
    ///
    /// `Ok(())` with the binary image written to `dst`.
    ///
    /// # Errors
    ///
    /// * [`ImageError::InvalidImageSize`] if source and destination sizes differ.
    /// * [`ImageError::UnsupportedDevice`] if either image is in device or unified
    ///   memory. This check is present only with the `cuda` feature of this crate.
    ///
    /// # Panics
    ///
    /// * Without the `cuda` feature of this crate, a nonempty image in device
    ///   memory panics when the host reads it. A unified image runs on the host.
    /// * A nonempty `dst` with read-only storage panics when the result is written.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_image::{Image, ImageSize};
    /// use kornia_imgproc::threshold::AdaptiveThresholdMean;
    ///
    /// let size = ImageSize { width: 3, height: 3 };
    /// let src = Image::<u8, 1>::new(size, vec![200, 200, 200, 200, 40, 200, 200, 200, 200])?;
    /// let mut dst = Image::from_size_val(size, 0)?;
    /// let threshold = AdaptiveThresholdMean::new(3, 10, 255)?;
    /// threshold.apply(&src, &mut dst)?;
    /// assert_eq!(dst.as_slice(), &[255, 255, 255, 255, 0, 255, 255, 255, 255]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn apply(&self, src: &Image<u8, 1>, dst: &mut Image<u8, 1>) -> Result<(), ImageError> {
        check_size(src, dst)?;
        #[cfg(feature = "cuda")]
        if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
            return Err(ImageError::UnsupportedDevice);
        }

        // The clamp avoids overflow and changes no comparison with a `u8` mean.
        let offset = self.offset.clamp(-256, 256);
        let max_value = self.max_value;
        let classify = move |mean: u8, pixel: u8| {
            if i16::from(pixel) + offset > i16::from(mean) {
                max_value
            } else {
                0
            }
        };
        let kernel_size = (self.block_size, self.block_size);
        map_box_means(src, dst, kernel_size, classify);
        Ok(())
    }
}

/// Apply a binary threshold to an image.
///
/// # Arguments
///
/// * `src` - The input image of an arbitrary number of channels and type.
/// * `dst` - The output image of an arbitrary number of channels and type.
/// * `threshold` - The threshold value. Must be the same type as the image.
/// * `max_value` - The maximum value to use when the input value is greater than the threshold.
///
/// # Returns
///
/// The thresholded image with the same number of channels as the input image.
///
/// # Examples
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::threshold_binary;
///
/// let data = vec![100u8, 200, 50, 150, 200, 250];
/// let image = Image::<_, 1>::new(ImageSize { width: 2, height: 3 }, data).unwrap();
///
/// let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0).unwrap();
///
/// threshold_binary(&image, &mut thresholded, 100, 255).unwrap();
/// assert_eq!(thresholded.num_channels(), 1);
/// assert_eq!(thresholded.size().width, 2);
/// assert_eq!(thresholded.size().height, 3);
/// ```
pub fn threshold_binary<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    threshold: T,
    max_value: T,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    let num_pixels = src.cols() * src.rows();
    let kernel = move |src: &[T], dst: &mut [T], _: usize| {
        // Locals, so that a write to `dst` cannot change them. The loop then
        // compiles to SIMD instructions.
        let (threshold, max_value, zero) = (threshold, max_value, T::zero());
        for (dst_value, &src_value) in dst.iter_mut().zip(src) {
            *dst_value = if src_value > threshold {
                max_value
            } else {
                zero
            };
        }
    };
    let (src, dst) = (src.as_slice(), dst.as_slice_mut());
    if size_of_val(src) < SERIAL_THRESHOLD_BYTES {
        kernel(src, dst, num_pixels);
    } else {
        par_strip_dispatch(src, dst, num_pixels, C, 1, kernel);
    }

    Ok(())
}

/// Apply an inverse binary threshold to an image.
///
/// # Arguments
///
/// * `src` - The input image of an arbitrary number of channels and type.
/// * `dst` - The output image of an arbitrary number of channels and type.
/// * `threshold` - The threshold value. Must be the same type as the image.
/// * `max_value` - The maximum value to use when the input value is less than the threshold.
///
/// # Returns
///
/// The thresholded image with the same number of channels as the input image.
///
/// # Examples
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::threshold_binary_inverse;
///
/// let data = vec![100u8, 200, 50, 150, 200, 250];
/// let image = Image::<_, 1>::new(ImageSize { width: 2, height: 3 }, data).unwrap();
///
/// let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0).unwrap();
///
/// threshold_binary_inverse(&image, &mut thresholded, 100, 255).unwrap();
/// assert_eq!(thresholded.num_channels(), 1);
/// assert_eq!(thresholded.size().width, 2);
/// assert_eq!(thresholded.size().height, 3);
/// ```
pub fn threshold_binary_inverse<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    threshold: T,
    max_value: T,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    // run the thresholding operation in parallel
    parallel::par_iter_rows_val(src, dst, |src_pixel, dst_pixel| {
        *dst_pixel = if *src_pixel > threshold {
            T::zero()
        } else {
            max_value
        };
    });

    Ok(())
}

/// Apply a truncated threshold to an image.
///
/// # Arguments
///
/// * `src` - The input image of an arbitrary number of channels and type.
/// * `threshold` - The threshold value. Must be the same type as the image.
///
/// # Returns
///
/// The thresholded image with the same number of channels as the input image.
///
/// # Examples
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::threshold_truncate;
///
/// let data = vec![100u8, 200, 50, 150, 200, 250];
/// let image = Image::<_, 1>::new(ImageSize { width: 2, height: 3 }, data).unwrap();
///
/// let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0).unwrap();
///
/// threshold_truncate(&image, &mut thresholded, 150).unwrap();
/// assert_eq!(thresholded.num_channels(), 1);
/// assert_eq!(thresholded.size().width, 2);
/// assert_eq!(thresholded.size().height, 3);
/// ```
pub fn threshold_truncate<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    threshold: T,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    // run the thresholding operation in parallel
    parallel::par_iter_rows_val(src, dst, |src_pixel, dst_pixel| {
        *dst_pixel = if *src_pixel > threshold {
            threshold
        } else {
            *src_pixel
        };
    });

    Ok(())
}

/// Apply a threshold to an image, setting values below the threshold to zero.
///
/// # Arguments
///
/// * `src` - The input image of an arbitrary number of channels and type.
/// * `threshold` - The threshold value. Must be the same type as the image.
///
/// # Returns
///
/// The thresholded image with the same number of channels as the input image.
///
/// # Examples
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::threshold_to_zero;
///
/// let data = vec![100u8, 200, 50, 150, 200, 250];
/// let image = Image::<_, 3>::new(ImageSize { width: 2, height: 1 }, data).unwrap();
///
/// let mut thresholded = Image::<_, 3>::from_size_val(image.size(), 0).unwrap();
///
/// threshold_to_zero(&image, &mut thresholded, 150).unwrap();
/// assert_eq!(thresholded.num_channels(), 3);
/// assert_eq!(thresholded.size().width, 2);
/// assert_eq!(thresholded.size().height, 1);
/// ```
pub fn threshold_to_zero<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    threshold: T,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    // run the thresholding operation in parallel
    parallel::par_iter_rows_val(src, dst, |src_pixel, dst_pixel| {
        *dst_pixel = if *src_pixel > threshold {
            *src_pixel
        } else {
            T::zero()
        };
    });

    Ok(())
}

/// Apply a threshold to an image, setting values above the threshold to zero.
///
/// # Arguments
///
/// * `src` - The input image of an arbitrary number of channels and type.
/// * `threshold` - The threshold value. Must be the same type as the image.
///
/// # Returns
///
/// The thresholded image with the same number of channels as the input image.
///
/// # Examples
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::threshold_to_zero_inverse;
///
/// let data = vec![100u8, 200, 50, 150, 200, 250];
/// let image = Image::<_, 3>::new(ImageSize { width: 2, height: 1 }, data).unwrap();
///
/// let mut thresholded = Image::<_, 3>::from_size_val(image.size(), 0).unwrap();
///
/// threshold_to_zero_inverse(&image, &mut thresholded, 150).unwrap();
/// assert_eq!(thresholded.num_channels(), 3);
/// assert_eq!(thresholded.size().width, 2);
/// assert_eq!(thresholded.size().height, 1);
/// ```
pub fn threshold_to_zero_inverse<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    threshold: T,
) -> Result<(), ImageError>
where
    T: Copy + Send + Sync + PartialOrd + Zero,
{
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    // run the thresholding operation in parallel
    parallel::par_iter_rows_val(src, dst, |src_pixel, dst_pixel| {
        *dst_pixel = if *src_pixel > threshold {
            T::zero()
        } else {
            *src_pixel
        };
    });

    Ok(())
}

/// Apply a range threshold to an image.
///
/// # Arguments
///
/// * `src` - The input image of an arbitrary number of channels and type.
/// * `lower_bound` - The lower bound for each channel.
/// * `upper_bound` - The upper bound for each channel.
///
/// # Returns
///
/// The thresholded image with a single channel as byte values.
///
/// Precondition: the input image must have the same number of channels as the lower and upper bounds.
/// Precondition: the input image range must be 0-255.
///
/// # Examples
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::in_range;
///
/// let data = vec![100u8, 200, 50, 150, 200, 250];
///
/// let image = Image::<u8, 3>::new(
///    ImageSize {
///       width: 2,
///       height: 1,
///    },
///    data,
/// )
/// .unwrap();
///
/// let mut thresholded = Image::<u8, 1>::from_size_val(image.size(), 0).unwrap();
///
/// in_range(&image, &mut thresholded, &[100, 150, 0], &[200, 200, 200]).unwrap();
/// assert_eq!(thresholded.num_channels(), 1);
/// assert_eq!(thresholded.size().width, 2);
///
/// assert_eq!(thresholded.get_pixel(0, 0, 0).unwrap(), &255);
/// assert_eq!(thresholded.get_pixel(1, 0, 0).unwrap(), &0);
/// ```
pub fn in_range<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<u8, 1>,
    lower_bound: &[T; C],
    upper_bound: &[T; C],
) -> Result<(), ImageError>
where
    T: Clone + Send + Sync + PartialOrd + Zero,
{
    if src.size() != dst.size() {
        return Err(ImageError::InvalidImageSize(
            src.cols(),
            src.rows(),
            dst.cols(),
            dst.rows(),
        ));
    }

    // parallelize the operation by rows
    parallel::par_iter_rows(src, dst, |src_pixel, dst_pixel| {
        let mut is_in_range = true;
        src_pixel
            .iter()
            .zip(lower_bound.iter().zip(upper_bound.iter()))
            .for_each(|(src_val, (lower, upper))| {
                is_in_range &= src_val >= lower && src_val <= upper;
            });
        dst_pixel[0] = if is_in_range { 255 } else { 0 };
    });

    Ok(())
}

/// Compute the global threshold that best separates an image into two classes.
///
/// For each level `t`, the pixels split into a class `<= t` and a class `> t`.
/// The result is the level with the largest between-class variance
/// `w0 * w1 * (m0 - m1)^2`, where `w` is the share of pixels and `m` the mean
/// level of a class. The lowest level wins a tie.
///
/// Reference: N. Otsu, "A Threshold Selection Method from Gray-Level
/// Histograms", IEEE Transactions on Systems, Man, and Cybernetics, 1979.
///
/// # Arguments
///
/// * `src` - The input single-channel `u8` image.
///
/// # Returns
///
/// The threshold. Pixels strictly above it are the bright class. An empty or
/// constant image has no split and returns 0.
///
/// # Errors
///
/// Returns an error if the histogram of `src` cannot be computed.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::compute_otsu_threshold;
///
/// let size = ImageSize { width: 3, height: 2 };
/// let src = Image::<u8, 1>::new(size, vec![20, 20, 90, 90, 90, 90])?;
/// assert_eq!(compute_otsu_threshold(&src)?, 20);
/// # Ok::<(), kornia_image::ImageError>(())
/// ```
pub fn compute_otsu_threshold(src: &Image<u8, 1>) -> Result<u8, ImageError> {
    let mut hist = [0; NUM_LEVELS];
    compute_histogram(src, &mut hist, NUM_LEVELS)?;
    Ok(otsu_from_histogram(&hist))
}

/// Apply a binary threshold chosen by [`compute_otsu_threshold`].
///
/// # Arguments
///
/// * `src` - The input single-channel `u8` image, in host memory.
/// * `dst` - The output image, in host memory, with the same size as `src`.
/// * `max_value` - The output value for pixels strictly above the threshold.
///   All other pixels become 0.
///
/// # Returns
///
/// The threshold that was applied.
///
/// # Errors
///
/// * [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size.
/// * [`ImageError::UnsupportedDevice`] if an image is in device memory.
///
/// `dst` is not written when an error is returned.
///
/// # Example
///
/// ```
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::threshold::threshold_otsu;
///
/// let size = ImageSize { width: 3, height: 2 };
/// let src = Image::<u8, 1>::new(size, vec![20, 20, 90, 90, 90, 90])?;
/// let mut dst = Image::from_size_val(size, 0)?;
/// assert_eq!(threshold_otsu(&src, &mut dst, 255)?, 20);
/// assert_eq!(dst.as_slice(), &[0, 0, 255, 255, 255, 255]);
/// # Ok::<(), kornia_image::ImageError>(())
/// ```
pub fn threshold_otsu(
    src: &Image<u8, 1>,
    dst: &mut Image<u8, 1>,
    max_value: u8,
) -> Result<u8, ImageError> {
    check_size(src, dst)?;
    #[cfg(feature = "cuda")]
    if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
        return Err(ImageError::UnsupportedDevice);
    }

    let threshold = compute_otsu_threshold(src)?;
    threshold_binary(src, dst, threshold, max_value)?;
    Ok(threshold)
}

/// Level with the largest between-class variance, the lowest one on a tie.
/// Returns 0 when fewer than two levels hold pixels.
///
/// The class means update from level to level. The order of the floating-point
/// operations decides which of several equal splits wins, so keep it.
fn otsu_from_histogram(hist: &[usize; NUM_LEVELS]) -> u8 {
    let total: usize = hist.iter().sum();
    if total == 0 {
        return 0;
    }
    let scale = 1.0 / total as f64;
    let mean = scale
        * hist
            .iter()
            .enumerate()
            .map(|(level, &count)| level as f64 * count as f64)
            .sum::<f64>();

    // A class with a smaller share of the pixels than this counts as empty.
    let min_share = f64::from(f32::EPSILON);
    let (mut dark_share, mut dark_mean) = (0.0, 0.0);
    let (mut best_level, mut best_variance) = (0, 0.0);

    for (level, &count) in (0..=u8::MAX).zip(hist) {
        let share = count as f64 * scale;
        // Turn the mean back into a sum, so that this level can join it.
        dark_mean *= dark_share;
        dark_share += share;
        let bright_share = 1.0 - dark_share;
        if dark_share.min(bright_share) < min_share
            || dark_share.max(bright_share) > 1.0 - min_share
        {
            continue;
        }

        dark_mean = (dark_mean + f64::from(level) * share) / dark_share;
        let bright_mean = (mean - dark_share * dark_mean) / bright_share;
        let distance = dark_mean - bright_mean;
        let variance = dark_share * bright_share * distance * distance;
        if variance > best_variance {
            best_variance = variance;
            best_level = level;
        }
    }
    best_level
}

// TODO: triangle

#[cfg(test)]
mod tests {
    use super::AdaptiveThresholdMean;
    use kornia_image::{Image, ImageError, ImageSize};

    #[test]
    fn adaptive_mean_large_windows_and_wide_fallback() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 3,
            height: 2,
        };
        for value in [0, 128, 255] {
            let src = Image::<u8, 1>::from_size_val(size, value)?;
            let mut dst = Image::from_size_val(size, 99)?;
            // The last window is the largest that `new` accepts.
            for window in [4095, 4097, 1_000_001, 268_697_983] {
                for offset in [i16::MIN, -1, 0, 1, i16::MAX] {
                    AdaptiveThresholdMean::new(window, offset, 173)?.apply(&src, &mut dst)?;
                    assert_eq!(
                        dst.as_slice(),
                        &[if offset > 0 { 173 } else { 0 }; 6],
                        "value={value}, window={window}, offset={offset}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_large_windows_on_nonuniform_image() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 2,
            },
            vec![0, 100, 255, 240, 130, 5],
        )?;
        let mut dst = Image::from_size_val(src.size(), 99)?;
        for block_size in [4095, 4097, 1_000_001] {
            let radius = block_size / 2;
            let area = (block_size as u64).pow(2);
            // Count each source pixel's multiplicity in the replicated window,
            // independently of the production rolling and prefix sums.
            let multiplicity = |centre: usize, sample: usize, length: usize| {
                u64::from(sample >= centre.saturating_sub(radius) && sample <= centre + radius)
                    + if sample == 0 {
                        radius.saturating_sub(centre) as u64
                    } else {
                        0
                    }
                    + if sample == length - 1 {
                        (centre + radius).saturating_sub(length - 1) as u64
                    } else {
                        0
                    }
            };
            for offset in [-127, -7, 0, 9, 127] {
                AdaptiveThresholdMean::new(block_size, offset, 173)?.apply(&src, &mut dst)?;
                for y in 0..src.height() {
                    for x in 0..src.width() {
                        let mut sum = 0u64;
                        for sy in 0..src.height() {
                            for sx in 0..src.width() {
                                sum += u64::from(src.as_slice()[sy * src.width() + sx])
                                    * multiplicity(x, sx, src.width())
                                    * multiplicity(y, sy, src.height());
                            }
                        }
                        let mean = ((sum + area / 2) / area) as i32;
                        let expected = if i32::from(src.as_slice()[y * src.width() + x])
                            > mean - i32::from(offset)
                        {
                            173
                        } else {
                            0
                        };
                        assert_eq!(
                            dst.as_slice()[y * src.width() + x],
                            expected,
                            "window={block_size}, offset={offset}, ({x},{y})"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_opencv_reference() -> Result<(), ImageError> {
        // Generated with OpenCV 4.11.0:
        // cv2.adaptiveThreshold(src, 173, cv2.ADAPTIVE_THRESH_MEAN_C,
        //                       cv2.THRESH_BINARY, block_size, offset)
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 5,
                height: 4,
            },
            vec![
                195, 201, 204, 9, 210, 20, 170, 190, 199, 212, 5, 88, 150, 200, 223, 10, 65, 189,
                230, 240,
            ],
        )?;
        let cases = [
            (
                3,
                0,
                [
                    173, 173, 173, 0, 173, 0, 173, 173, 173, 173, 0, 0, 0, 0, 173, 0, 0, 173, 173,
                    173,
                ],
            ),
            (
                3,
                7,
                [
                    173, 173, 173, 0, 173, 0, 173, 173, 173, 173, 0, 0, 0, 173, 173, 0, 0, 173,
                    173, 173,
                ],
            ),
            (
                7,
                -3,
                [
                    173, 173, 173, 0, 173, 0, 173, 173, 173, 173, 0, 0, 0, 173, 173, 0, 0, 173,
                    173, 173,
                ],
            ),
        ];
        let mut dst = Image::from_size_val(src.size(), 0)?;
        for (block_size, offset, expected) in cases {
            AdaptiveThresholdMean::new(block_size, offset, 173)?.apply(&src, &mut dst)?;
            assert_eq!(
                dst.as_slice(),
                expected,
                "block={block_size}, offset={offset}"
            );
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_opencv_reference_bright_means() -> Result<(), ImageError> {
        // OpenCV divides u8 box sums for windows of at most 256 pixels with a
        // fixed-point multiplier. Bright window means are where a low-precision
        // multiplier rounds down. This input has window means above 245, and
        // each case has pixels that a 16-bit multiplier classifies differently.
        //
        // Generated with OpenCV 4.11.0 and confirmed with OpenCV 5.1.0:
        // cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        //                       cv2.THRESH_BINARY, block_size, offset)
        // Bit x of row y is set when OpenCV writes 255 at (x, y).
        const SIDE: usize = 16;
        const SEED: u32 = 2251;
        const MIN_PIXEL: u32 = 240;
        let mut state = SEED;
        let pixels = (0..SIDE * SIDE)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
                (MIN_PIXEL + (state >> 16) % (256 - MIN_PIXEL)) as u8
            })
            .collect();
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: SIDE,
                height: SIDE,
            },
            pixels,
        )?;
        let cases: [(usize, i16, [u16; SIDE]); 4] = [
            (
                5,
                -1,
                [
                    0x1746, 0xfc1b, 0x4c86, 0x0183, 0x44e2, 0x9831, 0x4e0d, 0x5e17, 0x0051, 0x4650,
                    0x146b, 0x7d26, 0x8428, 0x6659, 0x4233, 0x5159,
                ],
            ),
            (
                7,
                -1,
                [
                    0x3746, 0xfc1b, 0x5c8e, 0x1101, 0x44e2, 0x9c11, 0xce0d, 0x5e17, 0x0051, 0x4650,
                    0x146b, 0x7d26, 0x8028, 0x6659, 0x4233, 0x5159,
                ],
            ),
            (
                11,
                -1,
                [
                    0x1746, 0x7f1b, 0x5c9e, 0x1107, 0x44e2, 0x9c11, 0x4e0d, 0x5e17, 0x2051, 0x4e50,
                    0x146b, 0x7d26, 0x8028, 0x6658, 0x4233, 0x5159,
                ],
            ),
            (
                15,
                -1,
                [
                    0x1746, 0x7f1b, 0x5c9e, 0x1187, 0x44e2, 0x9c11, 0x4e0d, 0x5e17, 0x2051, 0x4e10,
                    0x146b, 0x7d26, 0x8000, 0x6658, 0x4223, 0x51d9,
                ],
            ),
        ];
        let mut dst = Image::from_size_val(src.size(), 0)?;
        for (block_size, offset, rows) in cases {
            AdaptiveThresholdMean::new(block_size, offset, 255)?.apply(&src, &mut dst)?;
            for (y, row) in rows.iter().enumerate() {
                for x in 0..SIDE {
                    let expected = if (row >> x) & 1 == 1 { 255 } else { 0 };
                    assert_eq!(
                        dst.as_slice()[y * SIDE + x],
                        expected,
                        "block={block_size}, offset={offset}, ({x},{y})"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_matches_direct_window_sum() -> Result<(), ImageError> {
        for (width, height) in [(1, 1), (1, 9), (9, 1), (2, 3), (13, 17), (33, 5), (64, 3)] {
            let src = Image::<u8, 1>::new(
                ImageSize { width, height },
                (0..width * height)
                    .map(|i| ((i * 73 + i / 3 * 11) % 256) as u8)
                    .collect(),
            )?;
            let mut dst = Image::from_size_val(src.size(), 0)?;
            for block_size in [3, 5, 31] {
                for offset in [i16::MIN, -7, 0, 9, i16::MAX] {
                    AdaptiveThresholdMean::new(block_size, offset, 201)?.apply(&src, &mut dst)?;
                    let radius = block_size as isize / 2;
                    for y in 0..height {
                        for x in 0..width {
                            let mut sum = 0u64;
                            for dy in -radius..=radius {
                                for dx in -radius..=radius {
                                    let sy =
                                        (y as isize + dy).clamp(0, height as isize - 1) as usize;
                                    let sx =
                                        (x as isize + dx).clamp(0, width as isize - 1) as usize;
                                    sum += u64::from(src.as_slice()[sy * width + sx]);
                                }
                            }
                            let area = (block_size * block_size) as u64;
                            let mean = ((sum + area / 2) / area) as i32;
                            let expected = if i32::from(src.as_slice()[y * width + x])
                                > mean - i32::from(offset)
                            {
                                201
                            } else {
                                0
                            };
                            assert_eq!(
                                dst.as_slice()[y * width + x],
                                expected,
                                "{width}x{height}, block={block_size}, offset={offset}, ({x},{y})"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_offsets_at_the_ends_of_the_pixel_range() -> Result<(), ImageError> {
        const SIDE: usize = 31;
        let size = ImageSize {
            width: SIDE,
            height: SIDE,
        };
        let centre = SIDE * SIDE / 2;
        // One pixel is too few to change the mean.
        for (background, pixel, offset, expected) in [
            (255, 0, 255, 0),
            (255, 0, 256, 173),
            (0, 255, -254, 173),
            (0, 255, -255, 0),
        ] {
            let mut pixels = vec![background; SIDE * SIDE];
            pixels[centre] = pixel;
            let src = Image::<u8, 1>::new(size, pixels)?;
            let mut dst = Image::from_size_val(size, 99)?;
            AdaptiveThresholdMean::new(SIDE, offset, 173)?.apply(&src, &mut dst)?;
            assert_eq!(dst.as_slice()[centre], expected, "offset={offset}");
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_uniform_and_empty() -> Result<(), ImageError> {
        for value in [0, 128, 255] {
            let src = Image::<u8, 1>::from_size_val(
                ImageSize {
                    width: 3,
                    height: 2,
                },
                value,
            )?;
            let mut dst = Image::from_size_val(src.size(), 99)?;
            for (offset, max_value, expected) in
                [(0, 255, 0), (1, 173, 173), (-1, 255, 0), (1, 0, 0)]
            {
                AdaptiveThresholdMean::new(31, offset, max_value)?.apply(&src, &mut dst)?;
                assert!(dst.as_slice().iter().all(|&p| p == expected));
            }
        }
        for (width, height) in [(0, 0), (0, 3), (3, 0)] {
            let src = Image::<u8, 1>::from_size_val(ImageSize { width, height }, 0)?;
            let mut dst = Image::from_size_val(src.size(), 0)?;
            AdaptiveThresholdMean::new(3, 0, 255)?.apply(&src, &mut dst)?;
            assert!(dst.as_slice().is_empty());
        }
        Ok(())
    }

    #[test]
    fn adaptive_mean_rejects_invalid_arguments_without_writing() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::from_size_val(
            ImageSize {
                width: 3,
                height: 2,
            },
            100,
        )?;
        for block_size in [0, 1, 2, 4, usize::MAX] {
            assert!(matches!(
                AdaptiveThresholdMean::new(block_size, 0, 255),
                Err(ImageError::InvalidKernelLength(_, _))
            ));
        }
        let mut wrong_shape = Image::from_size_val(
            ImageSize {
                width: 2,
                height: 3,
            },
            99,
        )?;
        assert!(matches!(
            AdaptiveThresholdMean::new(3, 0, 255)?.apply(&src, &mut wrong_shape),
            Err(ImageError::InvalidImageSize(..))
        ));
        assert_eq!(wrong_shape.as_slice(), &[99; 6]);
        Ok(())
    }

    #[test]
    fn adaptive_mean_preserves_strokes_across_lighting_gradient() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 60,
            height: 15,
        };
        let src = Image::<u8, 1>::new(
            size,
            (0..size.width * size.height)
                .map(|i| {
                    let x = i % size.width;
                    let paper = 90 + x as u8 * 2;
                    if x % 10 == 5 {
                        paper - 40
                    } else {
                        paper
                    }
                })
                .collect(),
        )?;
        let mut dst = Image::from_size_val(size, 0)?;
        AdaptiveThresholdMean::new(9, 10, 255)?.apply(&src, &mut dst)?;
        for (i, &pixel) in dst.as_slice().iter().enumerate() {
            assert_eq!(pixel, if i % size.width % 10 == 5 { 0 } else { 255 });
        }
        Ok(())
    }

    #[test]
    fn threshold_binary() -> Result<(), ImageError> {
        let data = vec![100u8, 200, 50, 150, 200, 250];
        let data_expected = [0u8, 255, 0, 255, 255, 255];
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 2,
                height: 3,
            },
            data,
        )?;

        let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0)?;

        super::threshold_binary(&image, &mut thresholded, 100, 255)?;

        assert_eq!(thresholded.num_channels(), 1);
        assert_eq!(thresholded.size().width, 2);
        assert_eq!(thresholded.size().height, 3);

        assert_eq!(thresholded.as_slice(), data_expected);

        Ok(())
    }

    #[test]
    fn threshold_binary_inverse() -> Result<(), ImageError> {
        let data = vec![100u8, 200, 50, 150, 200, 250];
        let data_expected = [255u8, 0, 255, 0, 0, 0];
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 2,
                height: 3,
            },
            data,
        )?;

        let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0)?;

        super::threshold_binary_inverse(&image, &mut thresholded, 100, 255)?;

        assert_eq!(thresholded.num_channels(), 1);
        assert_eq!(thresholded.size().width, 2);
        assert_eq!(thresholded.size().height, 3);

        assert_eq!(thresholded.as_slice(), data_expected);

        Ok(())
    }

    #[test]
    fn threshold_truncate() -> Result<(), ImageError> {
        let data = vec![100u8, 200, 50, 150, 200, 250];
        let data_expected = [100u8, 150, 50, 150, 150, 150];
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 2,
                height: 3,
            },
            data,
        )?;

        let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0)?;

        super::threshold_truncate(&image, &mut thresholded, 150)?;

        assert_eq!(thresholded.num_channels(), 1);
        assert_eq!(thresholded.size().width, 2);
        assert_eq!(thresholded.size().height, 3);

        assert_eq!(thresholded.as_slice(), data_expected);

        Ok(())
    }

    #[test]
    fn threshold_to_zero() -> Result<(), ImageError> {
        let data = vec![100u8, 200, 50, 150, 200, 250];
        let data_expected = [0u8, 200, 0, 0, 200, 250];
        let image = Image::<_, 3>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            data,
        )?;

        let mut thresholded = Image::<_, 3>::from_size_val(image.size(), 0)?;

        super::threshold_to_zero(&image, &mut thresholded, 150)?;

        assert_eq!(thresholded.num_channels(), 3);
        assert_eq!(thresholded.size().width, 2);
        assert_eq!(thresholded.size().height, 1);

        assert_eq!(thresholded.as_slice(), data_expected);

        Ok(())
    }

    #[test]
    fn threshold_to_zero_inverse() -> Result<(), ImageError> {
        let data = vec![100u8, 200, 50, 150, 200, 250];
        let data_expected = [100u8, 0, 50, 150, 0, 0];
        let image = Image::<_, 3>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            data,
        )?;

        let mut thresholded = Image::<_, 3>::from_size_val(image.size(), 0)?;

        super::threshold_to_zero_inverse(&image, &mut thresholded, 150)?;

        assert_eq!(thresholded.num_channels(), 3);
        assert_eq!(thresholded.size().width, 2);
        assert_eq!(thresholded.size().height, 1);

        assert_eq!(thresholded.as_slice(), data_expected);

        Ok(())
    }

    #[test]
    fn test_threshold_binary_equal_to_threshold() -> Result<(), ImageError> {
        // The implementation uses strict `>` (not `>=`), so a pixel whose value
        // exactly equals the threshold is treated as NOT exceeding it and maps to
        // zero rather than max_val.  Pin that boundary behaviour here.
        let data = vec![100u8, 101, 99];
        let image = Image::<_, 1>::new(
            ImageSize {
                width: 3,
                height: 1,
            },
            data,
        )?;

        let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0)?;

        super::threshold_binary(&image, &mut thresholded, 100, 255)?;

        // 100 == threshold → 0 (not strictly greater)
        // 101 >  threshold → 255
        // 99  <  threshold → 0
        assert_eq!(thresholded.as_slice(), &[0u8, 255, 0]);

        Ok(())
    }

    #[test]
    fn test_in_range() -> Result<(), ImageError> {
        let data = vec![100u8, 200, 50, 150, 200, 250];
        let image = Image::<_, 3>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            data,
        )?;

        let mut thresholded = Image::<u8, 1>::from_size_val(image.size(), 0)?;

        super::in_range(&image, &mut thresholded, &[100, 150, 0], &[200, 200, 200])?;

        assert_eq!(thresholded.num_channels(), 1);
        assert_eq!(thresholded.size().width, 2);
        assert_eq!(thresholded.size().height, 1);

        assert_eq!(thresholded.get([0, 0, 0]), Some(&255));
        assert_eq!(thresholded.get([0, 1, 0]), Some(&0));

        Ok(())
    }

    /// One-row image with `count` pixels of each `(value, count)` pair.
    fn row_from_runs(runs: &[(u8, usize)]) -> Result<Image<u8, 1>, ImageError> {
        let data: Vec<u8> = runs
            .iter()
            .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
            .collect();
        Image::new([data.len(), 1].into(), data)
    }

    #[test]
    fn otsu_picks_reference_threshold() -> Result<(), ImageError> {
        let cases: &[(&[(u8, usize)], u8)] = &[
            // Equal splits at several levels.
            (&[(0, 1), (100, 1), (200, 1)], 100),
            (&[(0, 1), (50, 1), (100, 1), (150, 1), (200, 1)], 100),
            // Empty levels between the classes.
            (&[(50, 10), (200, 10)], 50),
            (&[(10, 90), (240, 10)], 10),
            (&[(0, 8), (255, 8)], 0),
            (&[(127, 5), (128, 5)], 127),
            // Two groups of several levels.
            (
                &[(40, 10), (50, 30), (60, 10), (180, 5), (200, 20), (220, 5)],
                60,
            ),
            // One level, so no split.
            (&[(0, 16)], 0),
            (&[(77, 16)], 0),
            (&[(255, 16)], 0),
        ];
        for &(runs, expected) in cases {
            let src = row_from_runs(runs)?;
            assert_eq!(super::compute_otsu_threshold(&src)?, expected, "{runs:?}");

            let mut dst = Image::from_size_val(src.size(), 99)?;
            assert_eq!(super::threshold_otsu(&src, &mut dst, 200)?, expected);
            let binary: Vec<u8> = src
                .as_slice()
                .iter()
                .map(|&v| if v > expected { 200 } else { 0 })
                .collect();
            assert_eq!(dst.as_slice(), binary, "{runs:?}");
        }
        Ok(())
    }

    /// The incremental means must select a level whose variance, computed
    /// directly from the class counts and sums, is the maximum.
    #[test]
    fn otsu_maximizes_between_class_variance() -> Result<(), ImageError> {
        for seed in 0..50_usize {
            let data: Vec<u8> = (0..64 * 48)
                .map(|i| {
                    let noise = (i * i * 31 + i * (seed * 2 + 7)) % 61;
                    let base = if i % (seed + 2) == 0 { 150 } else { seed };
                    (base + noise) as u8
                })
                .collect();
            let variance = |level: u8| {
                let (mut n0, mut s0, mut n1, mut s1) = (0.0, 0.0, 0.0, 0.0);
                for &v in &data {
                    if v <= level {
                        n0 += 1.0;
                        s0 += f64::from(v);
                    } else {
                        n1 += 1.0;
                        s1 += f64::from(v);
                    }
                }
                if n0 == 0.0 || n1 == 0.0 {
                    return 0.0;
                }
                let distance: f64 = s0 / n0 - s1 / n1;
                n0 * n1 * distance * distance
            };
            let max = (0..=u8::MAX).map(variance).fold(0.0, f64::max);
            let src = Image::<u8, 1>::new([64, 48].into(), data.clone())?;
            let selected = variance(super::compute_otsu_threshold(&src)?);
            assert!(
                selected >= max * (1.0 - 1e-12),
                "seed {seed}: {selected} < {max}"
            );
        }
        Ok(())
    }

    /// More pixels than the threaded path needs, with three channels.
    #[test]
    fn threshold_binary_large_image_matches_per_value_rule() -> Result<(), ImageError> {
        let size = [2503, 2381].into();
        let data: Vec<u8> = (0..2503 * 2381 * 3).map(|i| (i * 7 % 251) as u8).collect();
        let expected: Vec<u8> = data.iter().map(|&v| if v > 90 { 200 } else { 0 }).collect();
        let src = Image::<u8, 3>::new(size, data)?;
        let mut dst = Image::from_size_val(size, 99)?;
        super::threshold_binary(&src, &mut dst, 90, 200)?;
        assert!(dst.as_slice() == expected);
        Ok(())
    }

    #[test]
    fn otsu_accepts_empty_images() -> Result<(), ImageError> {
        for size in [[0, 5], [5, 0], [0, 0]] {
            let src = Image::<u8, 1>::new(size.into(), vec![])?;
            let mut dst = Image::new(size.into(), vec![])?;
            assert_eq!(super::threshold_otsu(&src, &mut dst, 255)?, 0);
        }
        Ok(())
    }

    #[test]
    fn otsu_rejects_size_mismatch_without_writing() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::from_size_val([3, 2].into(), 9)?;
        let mut dst = Image::from_size_val([2, 3].into(), 99)?;
        assert!(matches!(
            super::threshold_otsu(&src, &mut dst, 255),
            Err(ImageError::InvalidImageSize(3, 2, 2, 3))
        ));
        assert_eq!(dst.as_slice(), &[99; 6]);
        Ok(())
    }
}
