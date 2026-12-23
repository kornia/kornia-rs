//! Exact box sum and box mean of grayscale `u8` images.

use kornia_image::{Image, ImageError};
use num_traits::{AsPrimitive, PrimInt, WrappingAdd, WrappingSub};

use crate::color::kernel_common::check_size;
use crate::scratch::with_scratch;

/// Largest window area for which every sum of `u8` pixels fits in `u32`.
const MAX_SUM_AREA: u64 = u32::MAX as u64 / 255;

// Up to these areas, the sum plus rounding term fits in each type.
const MAX_U16_AREA: u64 = u16::MAX as u64 / 256;
const MAX_U32_AREA: u64 = u32::MAX as u64 / 256;
const MAX_U64_AREA: u64 = u64::MAX / 256;

/// Rows of sums up to this length are kept on the stack.
const STACK_WIDTH: usize = 2048;

/// Sums the window centred on each pixel of a grayscale `u8` image.
///
/// Borders replicate the edge pixels. Runs in O(width × height) for any window
/// size, on the calling thread.
///
/// # Arguments
///
/// * `src` - Input image.
/// * `dst` - Output image, with the size of `src`.
/// * `kernel_size` - Odd window sides, `(kernel_x, kernel_y)`.
///
/// # Errors
///
/// `dst` is not modified on error.
///
/// * [`ImageError::InvalidImageSize`] if the sizes of `src` and `dst` differ.
/// * [`ImageError::UnsupportedDevice`] if an image is in device memory.
/// * [`ImageError::InvalidKernelLength`] if a window side is even or zero, or if
///   the window has more than 16 843 009 pixels (the limit of a `u32` sum).
///
/// # Panics
///
/// If `dst` is not empty and its storage is read-only.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::filter::box_sum_u8;
///
/// let size = ImageSize { width: 4, height: 1 };
/// let src = Image::<u8, 1>::new(size, vec![3, 5, 2, 7])?;
/// let mut dst = Image::<u32, 1>::from_size_val(size, 0)?;
/// box_sum_u8(&src, &mut dst, (3, 1))?;
/// // The first window reads the edge pixel twice: 3 + 3 + 5.
/// assert_eq!(dst.as_slice(), &[11, 10, 14, 16]);
/// # Ok::<(), kornia_image::ImageError>(())
/// ```
pub fn box_sum_u8(
    src: &Image<u8, 1>,
    dst: &mut Image<u32, 1>,
    kernel_size: (usize, usize),
) -> Result<(), ImageError> {
    check_args(src, dst, kernel_size, MAX_SUM_AREA)?;
    map_box_sums(src, dst, kernel_size, |sum: u32, _| sum);
    Ok(())
}

/// Averages the window centred on each pixel of a grayscale `u8` image.
///
/// The mean is exact, rounded half up, unlike [`box_blur_u8`](super::box_blur_u8).
/// Arguments, borders and running time are as for [`box_sum_u8`].
///
/// # Errors
///
/// As for [`box_sum_u8`], but the window can have any area below 2^56 pixels.
///
/// # Panics
///
/// If `dst` is not empty and its storage is read-only.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::filter::box_mean_u8;
///
/// let size = ImageSize { width: 4, height: 1 };
/// let src = Image::<u8, 1>::new(size, vec![3, 5, 2, 7])?;
/// let mut dst = Image::<u8, 1>::from_size_val(size, 0)?;
/// box_mean_u8(&src, &mut dst, (3, 1))?;
/// // The window sums are 11, 10, 14 and 16.
/// assert_eq!(dst.as_slice(), &[4, 3, 5, 5]);
/// # Ok::<(), kornia_image::ImageError>(())
/// ```
pub fn box_mean_u8(
    src: &Image<u8, 1>,
    dst: &mut Image<u8, 1>,
    kernel_size: (usize, usize),
) -> Result<(), ImageError> {
    check_args(src, dst, kernel_size, MAX_U64_AREA)?;
    map_box_means(src, dst, kernel_size, |mean, _| mean);
    Ok(())
}

/// Writes `f(mean, pixel)` for each pixel, with the mean rounded half up.
/// Both sides must be odd, and `255 * area + area / 2` must be below `u64::MAX`.
pub(crate) fn map_box_means<D>(
    src: &Image<u8, 1>,
    dst: &mut Image<D, 1>,
    kernel_size: (usize, usize),
    f: impl Fn(u8, u8) -> D,
) {
    let area = kernel_size.0 as u64 * kernel_size.1 as u64;
    if area == 1 {
        // The reciprocal of 1 does not fit.
        map_box_sums(src, dst, kernel_size, move |_: u16, pixel| f(pixel, pixel));
    } else if area > MAX_U32_AREA {
        let mean = mean_from_u64(area);
        map_box_sums(src, dst, kernel_size, move |sum, pixel| f(mean(sum), pixel));
    } else if area > MAX_U16_AREA {
        let mean = mean_from_u32(area);
        map_box_sums(src, dst, kernel_size, move |sum, pixel| f(mean(sum), pixel));
    } else {
        let mean = mean_from_u16(area);
        map_box_sums(src, dst, kernel_size, move |sum, pixel| f(mean(sum), pixel));
    }
}

fn check_args<D>(
    src: &Image<u8, 1>,
    dst: &Image<D, 1>,
    (kernel_x, kernel_y): (usize, usize),
    max_area: u64,
) -> Result<(), ImageError> {
    check_size(src, dst)?;
    if !src.storage.domain().is_host_accessible() || !dst.storage.domain().is_host_accessible() {
        return Err(ImageError::UnsupportedDevice);
    }
    (kernel_x as u64)
        .checked_mul(kernel_y as u64)
        // The area is odd only if both sides are.
        .filter(|&area| area % 2 == 1 && area <= max_area)
        .map(|_| ())
        .ok_or(ImageError::InvalidKernelLength(kernel_x, kernel_y))
}

/// Returns a function from a window sum to its mean.
/// `area` must be odd and in `3..=MAX_U16_AREA`.
fn mean_from_u16(area: u64) -> impl Fn(u16) -> u8 {
    let (reciprocal, bias, shift) = reciprocal(area, u16::BITS);
    let (reciprocal, bias) = (reciprocal as u16, bias as u16);
    move |sum| {
        let high = (u32::from(sum + bias) * u32::from(reciprocal)) >> 16;
        (high as u16 >> shift) as u8
    }
}

/// As [`mean_from_u16`], for `area` in `3..=MAX_U32_AREA`.
fn mean_from_u32(area: u64) -> impl Fn(u32) -> u8 {
    let (reciprocal, bias, shift) = reciprocal(area, u32::BITS);
    let (reciprocal, bias) = (reciprocal as u32, bias as u32);
    move |sum| {
        let high = (u64::from(sum + bias) * u64::from(reciprocal)) >> 32;
        (high as u32 >> shift) as u8
    }
}

/// As [`mean_from_u16`], for any larger `area`.
fn mean_from_u64(area: u64) -> impl Fn(u64) -> u8 {
    let (reciprocal, bias, shift) = reciprocal(area, u64::BITS);
    move |sum| {
        let high = (u128::from(sum + bias) * u128::from(reciprocal)) >> 64;
        (high as u64 >> shift) as u8
    }
}

/// Returns `(reciprocal, bias, shift)` such that `(sum + area / 2) / area` equals
/// `((sum + bias) * reciprocal) >> (bits + shift)`, for odd `area` above 1.
fn reciprocal(area: u64, bits: u32) -> (u64, u64, u32) {
    let shift = area.ilog2();
    let scale = 1u128 << (bits + shift);
    let reciprocal = (scale + u128::from(area / 2)) / u128::from(area);
    // A reciprocal that was rounded down needs one more in the sum to stay exact.
    let rounded_down = reciprocal * u128::from(area) < scale;
    (reciprocal as u64, area / 2 + u64::from(rounded_down), shift)
}

/// Writes `f(sum, pixel)` for each pixel. `S` must hold every window sum.
fn map_box_sums<S, D>(
    src: &Image<u8, 1>,
    dst: &mut Image<D, 1>,
    (kernel_x, kernel_y): (usize, usize),
    f: impl Fn(S, u8) -> D,
) where
    S: PrimInt + WrappingAdd + WrappingSub + Default + 'static,
    u8: AsPrimitive<S>,
    usize: AsPrimitive<S>,
{
    let (width, height) = (src.width(), src.height());
    if width == 0 || height == 0 {
        return;
    }
    let (radius_x, radius_y) = (kernel_x / 2, kernel_y / 2);
    // Beyond `width`, a larger radius only adds copies of the edge columns.
    let pad = radius_x.min(width);
    let copies: S = (radius_x - pad).as_();
    let len = width + 2 * pad;
    let row = |y: usize| &src.as_slice()[y * width..][..width];
    // `move` captures `f` by value, which is faster for small windows.
    with_scratch::<S, { 2 * STACK_WIDTH + 1 }, _>(2 * len + 1, move |scratch| {
        let (columns, prefix) = scratch.split_at_mut(len);

        // Column sums of the first row, with the edge rows repeated outside the image.
        for y in 0..=radius_y.min(height - 1) {
            let above = if y == 0 { radius_y } else { 0 };
            let below = if y == height - 1 { radius_y - y } else { 0 };
            let count: S = (above + 1 + below).as_();
            for (column, &pixel) in columns[pad..].iter_mut().zip(row(y)) {
                *column = *column + pixel.as_() * count;
            }
        }

        for (y, output) in dst.as_slice_mut().chunks_exact_mut(width).enumerate() {
            if y > 0 {
                let leaving = row(y.saturating_sub(radius_y + 1));
                let entering = row((y + radius_y).min(height - 1));
                for ((column, &old), &new) in columns[pad..].iter_mut().zip(leaving).zip(entering) {
                    *column = *column - old.as_() + new.as_();
                }
            }
            let (first, last) = (columns[pad], columns[pad + width - 1]);
            columns[..pad].fill(first);
            columns[pad + width..].fill(last);
            let output = output.iter_mut().zip(row(y));
            // Direct sums are faster for 3 and 5 columns. Width 1 lacks the padding for 5.
            if kernel_x == 3 {
                for ((out, &pixel), &[a, b, c]) in output.zip(columns.array_windows()) {
                    *out = f(a + b + c, pixel);
                }
            } else if kernel_x == 5 && pad == 2 {
                for ((out, &pixel), &[a, b, c, d, e]) in output.zip(columns.array_windows()) {
                    *out = f(a + b + c + d + e, pixel);
                }
            } else {
                // Prefix sums may wrap, but their differences stay exact.
                let mut total = S::zero();
                for (sum, column) in prefix[1..].iter_mut().zip(columns.iter()) {
                    total = total.wrapping_add(column);
                    *sum = total;
                }
                // Not `(first + last) * copies`: `first + last` can overflow.
                let outside = first * copies + last * copies;
                let ends = &prefix[2 * pad + 1..];
                for (((out, &pixel), end), start) in output.zip(ends).zip(prefix.iter()) {
                    *out = f(end.wrapping_sub(start) + outside, pixel);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests;
