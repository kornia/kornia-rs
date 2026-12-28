use crate::color::kernel_common::{check_host, check_host_dst, check_host_pair};
use crate::parallel::prelude::*;
use kornia_image::{Image, ImageError, ImageSize};

/// A border type for the spatial padding.
#[derive(Debug, Clone, Copy)]
pub enum PaddingMode {
    /// This border type fills the border with a single, constant color value.
    ///
    /// Example: ...d c b a | 0 0 0 0...
    Constant,

    /// This border type takes the outermost row or column of pixels and repeats it into the padded region.
    ///
    /// Example: ...d c b a | a a a a...
    Replicate,

    /// This border type reflects the pixel values at the boundary, starting with the pixel 'next' to the edge.
    ///
    /// Example: ...d c b a | b c d e...
    Reflect101,

    /// This border type reflects the pixel values at the boundary, starting with the edge pixel itself.
    ///
    /// Example: ...d c b a | a b c d...
    Reflect,

    /// This border type wraps the content from the opposite side to fill the border.
    ///
    /// Example: ...d c b a | w x y z...
    Wrap,
}
impl PaddingMode {
    #[inline]
    fn reflect(i: isize, len: usize) -> usize {
        if len == 1 {
            return 0;
        }
        // The edge is repeated, so -1 maps to 0. Avoid negating isize::MIN.
        let x = i.unsigned_abs() - usize::from(i < 0);
        if x < len {
            return x;
        }
        // Here len <= x <= isize::MAX, so the period fits in usize.
        let period = 2 * len;
        let x = x % period;
        x.min(period - 1 - x)
    }

    #[inline]
    fn reflect101(i: isize, len: usize) -> usize {
        if len == 1 {
            return 0;
        }
        let x = i.unsigned_abs();
        if x < len {
            return x;
        }
        let period = 2 * (len - 1);
        let x = x % period;
        x.min(period - x)
    }

    #[inline]
    fn wrap(i: isize, len: usize) -> usize {
        ((i % len as isize + len as isize) % len as isize) as usize
    }

    /// Maps index `i` to a valid index i.e. within `[0, len)` according to the padding mode.
    ///
    /// - `Replicate`: clamp to edge
    /// - `Reflect`: mirror including edge
    /// - `Reflect101`: mirror excluding edge
    /// - `Wrap`: circular wrap
    /// - `Constant`: returns 0 (not used directly)
    ///
    /// # Arguments
    /// - `i`: The (possibly out-of-range) coordinate index.
    /// - `len`: The length of the dimension. It must be nonzero.
    ///
    /// # Returns
    /// A valid mapped index within `[0, len)`.
    #[inline]
    pub fn map_index(&self, i: isize, len: usize) -> usize {
        match self {
            PaddingMode::Replicate => i.clamp(0, len as isize - 1) as usize,
            PaddingMode::Reflect => Self::reflect(i, len),
            PaddingMode::Reflect101 => Self::reflect101(i, len),
            PaddingMode::Wrap => Self::wrap(i, len),
            PaddingMode::Constant => 0,
        }
    }

    /// Applies the selected padding mode to fill image borders in `new_data`.
    ///
    /// # Arguments
    /// - `new_data`: Target image buffer (already containing the original image in the center).
    /// - `old_width`, `old_height`: Both dimensions of the original image must be nonzero.
    /// - `new_width`, `new_height`: Dimensions of the padded image.
    /// - `padding`: `left`, `right`, `top` and `bottom` padding extents in pixels.
    ///
    /// # Notes
    /// - [`PaddingMode::Constant`] is assumed to be already applied when initializing `new_data`.
    /// - Other modes (`Replicate`, `Reflect`, `Reflect101`, `Wrap`) will fill the outer border areas.
    pub fn apply_padding<T: Copy + Send + Sync, const C: usize>(
        &self,
        new_data: &mut [T],
        old_width: usize,
        old_height: usize,
        new_width: usize,
        new_height: usize,
        padding: &Padding2D,
    ) {
        if let PaddingMode::Constant = self {
            return; // already filled
        }

        let top = padding.top;
        let bottom = padding.bottom;
        let left = padding.left;
        let right = padding.right;
        let row_stride = new_width * C;

        const ROWS_PER_TASK: usize = 16;
        let chunk_elems = ROWS_PER_TASK * row_stride;

        // top
        {
            let (top_section, rest) = new_data.split_at_mut(top * row_stride);

            top_section
                .par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(chunk_idx, dst_chunk)| {
                    let row_base = chunk_idx * ROWS_PER_TASK;
                    dst_chunk
                        .chunks_exact_mut(row_stride)
                        .enumerate()
                        .for_each(|(dr, dst_row)| {
                            let y = row_base + dr;
                            let src_y = self.map_index(y as isize - top as isize, old_height);
                            let src_row = &rest[src_y * row_stride..(src_y + 1) * row_stride];
                            dst_row.copy_from_slice(src_row);
                        });
                });
        }

        // bottom
        {
            let split_point = (new_height - bottom) * row_stride;
            let (rest, bottom_section) = new_data.split_at_mut(split_point);

            bottom_section
                .par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(chunk_idx, dst_chunk)| {
                    let row_base = chunk_idx * ROWS_PER_TASK;
                    dst_chunk
                        .chunks_exact_mut(row_stride)
                        .enumerate()
                        .for_each(|(dr, dst_row)| {
                            let idx = row_base + dr;
                            let y = new_height - bottom + idx;
                            let src_y = self.map_index(y as isize - top as isize, old_height);
                            let src_start = (src_y + top) * row_stride;
                            let src_row = &rest[src_start..src_start + row_stride];
                            dst_row.copy_from_slice(src_row);
                        });
                });
        }

        // Map only the side borders, once for all rows. Bound scratch space even for wide borders.
        const BATCH: usize = 1024;
        let mut columns = (0..left).chain(new_width - right..new_width);
        for start in (0..left + right).step_by(BATCH) {
            let count = (left + right - start).min(BATCH);
            crate::scratch::with_scratch::<(usize, usize), BATCH, _>(count, |offsets| {
                for (pair, x) in offsets.iter_mut().zip(&mut columns) {
                    let src_x = self.map_index(x as isize - left as isize, old_width);
                    *pair = ((left + src_x) * C, x * C);
                }
                new_data.par_chunks_mut(chunk_elems).for_each(|dst_chunk| {
                    for row in dst_chunk.chunks_exact_mut(row_stride) {
                        for &(src, dst) in offsets.iter() {
                            row.copy_within(src..src + C, dst);
                        }
                    }
                });
            });
        }
    }
}

/// Represents 2D padding with top, bottom, left, and right values (in pixels).
pub struct Padding2D {
    /// Amount of padding to add on the top side.
    pub top: usize,
    /// Amount of padding to add on the bottom side.
    pub bottom: usize,
    /// Amount of padding to add on the left side.
    pub left: usize,
    /// Amount of padding to add on the right side.
    pub right: usize,
}
impl Padding2D {
    /// Validates that a new image size correctly matches the expected dimensions
    /// after applying this padding to an existing image.
    ///
    /// # Arguments
    /// - `old_size`: The original image size before padding.
    /// - `new_size`: The resulting image size after padding.
    ///
    /// # Returns
    /// - `true` if the `new_size` width and height are equal to
    ///   `old_size.width + left + right` and `old_size.height + top + bottom`, respectively.
    /// - `false` otherwise.
    ///
    /// # Example
    /// ```rust
    /// use kornia_image::ImageSize;
    /// use kornia_imgproc::padding::Padding2D;
    /// let padding = Padding2D { top: 1, bottom: 1, left: 2, right: 2 };
    /// let old_size = ImageSize { width: 4, height: 4 };
    /// let new_size = ImageSize { width: 8, height: 6 };
    ///
    /// assert!(padding.validate_size(old_size, new_size));
    /// ```
    pub fn validate_size(&self, old_size: ImageSize, new_size: ImageSize) -> bool {
        new_size.width == old_size.width + self.left + self.right
            && new_size.height == old_size.height + self.top + self.bottom
    }
}

/// Creates a new image with spatial padding applied to reach target size,
/// centering the original image and using the specified fill value and type.
///
/// An image is empty if its width or height is zero. A correctly sized empty
/// `dst` needs no work in any mode. For an empty `src`, [`PaddingMode::Constant`]
/// fills the entire destination with `constant_value`.
///
/// # Arguments
///
/// * `src` - The source image to pad.
/// * `dst` - The destination image where the padded output will be stored.
/// * `padding` - The amount of padding (in pixels) for all four sides defined in [`Padding2D`] (top, bottom, left, right).
/// * `padding_mode` - The type of border handling to use defined in [`PaddingMode`] (e.g., Constant, Replicate, Reflect, Reflect101, Wrap).
/// * `constant_value` - The pixel value used for constant padding, specified as an array of length `C` (one value per channel).
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] and leaves `dst` unchanged if:
/// - The destination size does not match the padded source size.
/// - `src` is empty, `dst` is nonempty, and the mode is not [`PaddingMode::Constant`].
///
/// For a nonempty `dst`, these errors also leave `dst` unchanged:
/// - [`ImageError::UnsupportedDevice`] if `dst` or a nonempty `src` is in device memory.
/// - [`ImageError::ReadOnlyDestination`] if `dst` is read-only.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::padding::{PaddingMode, Padding2D, spatial_padding};
///
/// // Create a 2x2 RGB image filled with 1s
/// let src = Image::<u8, 3>::new(
///     ImageSize { width: 2, height: 2 },
///     vec![1u8; 2 * 2 * 3],
/// ).unwrap();
///
/// // Create destination image
/// let mut dst = Image::<u8, 3>::new(
///     ImageSize { width: 4, height: 4 },
///     vec![0u8; 4 * 4 * 3],
/// ).unwrap();
///
/// // Apply 1-pixel constant padding with black (0) border
/// spatial_padding(
///     &src,
///     &mut dst,
///     Padding2D { top: 1, bottom: 1, left: 1, right: 1 },
///     PaddingMode::Constant,
///     [0u8; 3],
/// ).unwrap();
///
/// // The resulting image should now be 4x4 in size
/// assert_eq!(dst.size().width, 4);
/// assert_eq!(dst.size().height, 4);
/// ```
pub fn spatial_padding<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    padding: Padding2D,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError>
where
    T: Copy + Default + Send + Sync,
{
    if !padding.validate_size(src.size(), dst.size()) {
        return Err(ImageError::InvalidImageSize(
            dst.width(),
            dst.height(),
            src.width() + padding.left + padding.right,
            src.height() + padding.top + padding.bottom,
        ));
    }

    let old_width = src.width();
    let old_height = src.height();
    let new_width = dst.width();
    let new_height = dst.height();

    if new_width == 0 || new_height == 0 {
        return Ok(());
    }

    let src_empty = old_width == 0 || old_height == 0;
    if src_empty && !matches!(padding_mode, PaddingMode::Constant) {
        return Err(ImageError::InvalidImageSize(old_width, old_height, 1, 1));
    }
    // A zero-channel pixel has no samples to fill or copy.
    if C == 0 {
        return Ok(());
    }

    // The constant fill does not read an empty `src`.
    if !src_empty {
        check_host(src)?;
    }
    check_host_dst(dst)?;

    let new_data = dst.as_slice_mut();
    // Other modes overwrite the entire border after the center is copied.
    if matches!(padding_mode, PaddingMode::Constant) {
        new_data
            .chunks_exact_mut(C)
            .for_each(|chunk| chunk.copy_from_slice(&constant_value));
        if src_empty {
            return Ok(());
        }
    }

    // copy old image data as center of new image data
    let new_stride = new_width * C;
    let old_stride = old_width * C;

    for (src_row, dst_row) in src
        .as_slice()
        .chunks_exact(old_stride)
        .zip(new_data.chunks_exact_mut(new_stride).skip(padding.top))
    {
        let start = padding.left * C;
        dst_row[start..start + old_stride].copy_from_slice(src_row);
    }

    padding_mode.apply_padding::<T, C>(
        new_data, old_width, old_height, new_width, new_height, &padding,
    );

    Ok(())
}

/// Pads an image to a square by adding symmetric padding, centering the source image.
///
/// The output side length is the maximum of the source width and height.
/// When the difference between dimensions is odd, the extra pixel goes to the bottom or right.
/// If the source is already square, it is copied unchanged.
///
/// # Arguments
///
/// * `src` - The source image to pad.
/// * `dst` - The destination image where the padded output will be stored.
///   Must have square dimensions equal to `max(src.width(), src.height())`.
/// * `padding_mode` - The type of border handling to use (e.g., Constant, Replicate).
/// * `constant_value` - The pixel value used for constant padding.
///
/// # Errors
///
/// Returns an error if:
/// - The source image has zero width or zero height.
/// - The destination image is not square.
/// - The destination size does not equal `max(src.width(), src.height())`.
/// - An image is in device memory ([`ImageError::UnsupportedDevice`]).
/// - The destination image is read-only ([`ImageError::ReadOnlyDestination`]).
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::padding::{PaddingMode, pad_to_square};
///
/// // Create a 3x2 RGB image
/// let src = Image::<u8, 3>::new(
///     ImageSize { width: 3, height: 2 },
///     vec![1u8; 3 * 2 * 3],
/// ).unwrap();
///
/// // Create a 3x3 destination (max of width and height)
/// let mut dst = Image::<u8, 3>::new(
///     ImageSize { width: 3, height: 3 },
///     vec![0u8; 3 * 3 * 3],
/// ).unwrap();
///
/// pad_to_square(&src, &mut dst, PaddingMode::Constant, [0u8; 3]).unwrap();
///
/// assert_eq!(dst.width(), 3);
/// assert_eq!(dst.height(), 3);
/// ```
pub fn pad_to_square<T, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
    padding_mode: PaddingMode,
    constant_value: [T; C],
) -> Result<(), ImageError>
where
    T: Copy + Default + Send + Sync,
{
    let src_width = src.width();
    let src_height = src.height();

    if src_width == 0 || src_height == 0 {
        return Err(ImageError::InvalidImageSize(src_width, src_height, 1, 1));
    }

    let side = src_width.max(src_height);

    if dst.width() != side || dst.height() != side {
        return Err(ImageError::InvalidImageSize(
            dst.width(),
            dst.height(),
            side,
            side,
        ));
    }

    if src_width == src_height {
        check_host_pair(src, dst)?;
        dst.as_slice_mut().copy_from_slice(src.as_slice());
        return Ok(());
    }

    let pad_horizontal = side - src_width;
    let pad_vertical = side - src_height;

    let left = pad_horizontal / 2;
    let right = pad_horizontal - left;
    let top = pad_vertical / 2;
    let bottom = pad_vertical - top;

    let padding = Padding2D {
        top,
        bottom,
        left,
        right,
    };

    spatial_padding(src, dst, padding, padding_mode, constant_value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::{Image, ImageError, ImageSize};

    #[test]
    fn reflection_matches_repeated_folding() {
        for len in 1isize..=8 {
            for i in -50..=50 {
                for (mode, edge) in [(PaddingMode::Reflect, 1), (PaddingMode::Reflect101, 0)] {
                    // Keep the old one-reflection-at-a-time mapping as the oracle.
                    let mut j = i;
                    if len == 1 {
                        j = 0;
                    }
                    while j < 0 || j >= len {
                        j = if j < 0 {
                            -j - edge
                        } else {
                            2 * (len - 1) + edge - j
                        };
                    }
                    assert_eq!(
                        mode.map_index(i, len as usize),
                        j as usize,
                        "{mode:?} {i} {len}"
                    );
                }
            }
        }
    }

    #[test]
    fn map_index_at_signed_limits() {
        for (mode, min, max) in [
            (PaddingMode::Reflect, 0, 0),
            (PaddingMode::Reflect101, 2, 1),
            (PaddingMode::Replicate, 0, 3),
            (PaddingMode::Wrap, 0, 3),
            (PaddingMode::Constant, 0, 0),
        ] {
            assert_eq!(mode.map_index(isize::MIN, 4), min);
            assert_eq!(mode.map_index(isize::MAX, 4), max);
        }
        assert_eq!(
            PaddingMode::Reflect.map_index(isize::MAX, usize::MAX),
            isize::MAX as usize
        );
        assert_eq!(
            PaddingMode::Reflect101.map_index(isize::MIN, usize::MAX),
            isize::MIN.unsigned_abs()
        );
    }

    #[test]
    fn asymmetric_rgb_borders() -> Result<(), ImageError> {
        let src = Image::<u8, 3>::new([2, 2].into(), (0..12).collect())?;
        for mode in [
            PaddingMode::Reflect,
            PaddingMode::Reflect101,
            PaddingMode::Wrap,
            PaddingMode::Replicate,
        ] {
            for (left, right) in [(0, 5), (4, 0), (1025, 1026)] {
                let padding = Padding2D {
                    left,
                    right,
                    top: 8,
                    bottom: 9,
                };
                let width = left + 2 + right;
                let mut dst = Image::from_size_val([width, 19].into(), 255)?;
                spatial_padding(&src, &mut dst, padding, mode, [0; 3])?;
                for (i, pixel) in dst.as_slice().chunks_exact(3).enumerate() {
                    let x = mode.map_index((i % width) as isize - left as isize, 2);
                    let y = mode.map_index((i / width) as isize - 8, 2);
                    let start = (y * 2 + x) * 3;
                    assert_eq!(pixel, &src.as_slice()[start..start + 3]);
                }
            }
        }
        Ok(())
    }

    // helper functions
    fn make_src_2x2_rgb() -> Result<Image<u8, 3>, ImageError> {
        Image::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        )
    }

    fn make_dst_4x4_rgb() -> Result<Image<u8, 3>, ImageError> {
        Image::new(
            ImageSize {
                width: 4,
                height: 4,
            },
            vec![0u8; 48],
        )
    }

    const PAD_1: Padding2D = Padding2D {
        top: 1,
        bottom: 1,
        left: 1,
        right: 1,
    };

    const EMPTY_SIZES: [[usize; 2]; 3] = [[0, 2], [2, 0], [0, 0]];

    #[test]
    fn test_spatial_padding_empty_destination() -> Result<(), ImageError> {
        const NO_PADDING: Padding2D = Padding2D {
            top: 0,
            bottom: 0,
            left: 0,
            right: 0,
        };
        for size in EMPTY_SIZES {
            let src = Image::<u8, 1>::new(size.into(), vec![])?;
            let mut dst = Image::new(size.into(), vec![])?;
            for mode in [
                PaddingMode::Constant,
                PaddingMode::Replicate,
                PaddingMode::Reflect,
                PaddingMode::Reflect101,
                PaddingMode::Wrap,
            ] {
                spatial_padding(&src, &mut dst, NO_PADDING, mode, [7])?;
            }
        }
        Ok(())
    }

    #[test]
    fn test_spatial_padding_empty_source_constant() -> Result<(), ImageError> {
        for [width, height] in EMPTY_SIZES {
            let src = Image::<u8, 3>::new([width, height].into(), vec![])?;
            let mut dst = Image::from_size_val([width + 2, height + 2].into(), 0)?;
            spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Constant, [7, 8, 9])?;
            assert_eq!(dst.as_slice(), [7, 8, 9].repeat(dst.width() * dst.height()));
        }
        Ok(())
    }

    #[test]
    fn test_spatial_padding_empty_source_zero_channels() -> Result<(), ImageError> {
        let src = Image::<u8, 0>::new([0, 2].into(), vec![])?;
        let mut dst = Image::new([2, 4].into(), vec![])?;
        spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Constant, [])?;
        assert!(matches!(
            spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Replicate, []),
            Err(ImageError::InvalidImageSize(0, 2, 1, 1))
        ));
        Ok(())
    }

    #[test]
    fn test_spatial_padding_empty_source_preserves_destination_on_error() -> Result<(), ImageError>
    {
        for [width, height] in EMPTY_SIZES {
            let src = Image::<u8, 1>::new([width, height].into(), vec![])?;
            for mode in [
                PaddingMode::Replicate,
                PaddingMode::Reflect,
                PaddingMode::Reflect101,
                PaddingMode::Wrap,
            ] {
                let mut dst = Image::from_size_val([width + 2, height + 2].into(), 42)?;
                let result = spatial_padding(&src, &mut dst, PAD_1, mode, [7]);
                assert!(matches!(result, Err(ImageError::InvalidImageSize(..))));
                assert!(dst.as_slice().iter().all(|&v| v == 42));
            }
        }
        Ok(())
    }

    #[test]
    fn test_spatial_padding_validates_size_before_empty_destination() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new([0, 2].into(), vec![])?;
        let mut dst = Image::new([0, 2].into(), vec![])?;
        // Both 0×2 and 0×4 have zero pixels, but only 0×4 has the padded shape.
        let padding = Padding2D {
            left: 0,
            right: 0,
            ..PAD_1
        };
        let result = spatial_padding(&src, &mut dst, padding, PaddingMode::Constant, [7]);
        assert!(matches!(
            result,
            Err(ImageError::InvalidImageSize(0, 2, 0, 4))
        ));
        Ok(())
    }

    #[test]
    fn test_spatial_padding_constant() -> Result<(), ImageError> {
        let src = make_src_2x2_rgb()?;
        let mut dst = make_dst_4x4_rgb()?;

        spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Constant, [9, 9, 9])?;

        let d = dst.as_slice();

        // corners
        assert_eq!(&d[0..3], &[9, 9, 9]);
        assert_eq!(&d[45..48], &[9, 9, 9]);

        // top edge
        assert_eq!(&d[3..6], &[9, 9, 9]);

        // actual image
        assert_eq!(&d[15..18], &[1, 1, 1]);
        assert_eq!(&d[30..33], &[4, 4, 4]);

        Ok(())
    }

    #[test]
    fn test_spatial_padding_one_row_without_bottom_padding() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 1,
                height: 1,
            },
            vec![3],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 1,
            },
            vec![0; 3],
        )?;

        spatial_padding(
            &src,
            &mut dst,
            Padding2D {
                top: 0,
                bottom: 0,
                left: 1,
                right: 1,
            },
            PaddingMode::Constant,
            [7],
        )?;

        assert_eq!(dst.as_slice(), &[7, 3, 7]);
        Ok(())
    }

    #[test]
    fn test_spatial_padding_multi_row_without_bottom_padding() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![1, 2, 3, 4],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 4,
                height: 2,
            },
            vec![0; 8],
        )?;

        spatial_padding(
            &src,
            &mut dst,
            Padding2D {
                top: 0,
                bottom: 0,
                left: 1,
                right: 1,
            },
            PaddingMode::Constant,
            [9],
        )?;

        assert_eq!(dst.as_slice(), &[9, 1, 2, 9, 9, 3, 4, 9]);
        Ok(())
    }

    #[test]
    fn test_spatial_padding_top_without_bottom_padding() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 1,
                height: 1,
            },
            vec![3],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 2,
            },
            vec![0; 6],
        )?;

        spatial_padding(
            &src,
            &mut dst,
            Padding2D {
                top: 1,
                bottom: 0,
                left: 1,
                right: 1,
            },
            PaddingMode::Constant,
            [7],
        )?;

        assert_eq!(dst.as_slice(), &[7, 7, 7, 7, 3, 7]);
        Ok(())
    }

    #[test]
    fn test_spatial_padding_rgb_without_bottom_padding() -> Result<(), ImageError> {
        let src = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            vec![1, 2, 3, 4, 5, 6],
        )?;
        let mut dst = Image::<u8, 3>::new(
            ImageSize {
                width: 4,
                height: 1,
            },
            vec![0; 12],
        )?;

        spatial_padding(
            &src,
            &mut dst,
            Padding2D {
                top: 0,
                bottom: 0,
                left: 1,
                right: 1,
            },
            PaddingMode::Constant,
            [9, 8, 7],
        )?;

        assert_eq!(dst.as_slice(), &[9, 8, 7, 1, 2, 3, 4, 5, 6, 9, 8, 7]);
        Ok(())
    }

    #[test]
    fn test_spatial_padding_modes_without_bottom_padding() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            vec![3, 5],
        )?;
        for (mode, expected) in [
            (PaddingMode::Constant, [7, 3, 5, 7]),
            (PaddingMode::Replicate, [3, 3, 5, 5]),
            (PaddingMode::Reflect, [3, 3, 5, 5]),
            (PaddingMode::Reflect101, [5, 3, 5, 3]),
            (PaddingMode::Wrap, [5, 3, 5, 3]),
        ] {
            let mut dst = Image::<u8, 1>::new(
                ImageSize {
                    width: 4,
                    height: 1,
                },
                vec![0; 4],
            )?;
            spatial_padding(
                &src,
                &mut dst,
                Padding2D {
                    top: 0,
                    bottom: 0,
                    left: 1,
                    right: 1,
                },
                mode,
                [7],
            )?;
            assert_eq!(dst.as_slice(), expected);
        }

        Ok(())
    }

    #[test]
    fn test_spatial_padding_right_only_and_no_padding() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            vec![3, 5],
        )?;
        let mut right_only = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 1,
            },
            vec![0; 3],
        )?;
        spatial_padding(
            &src,
            &mut right_only,
            Padding2D {
                top: 0,
                bottom: 0,
                left: 0,
                right: 1,
            },
            PaddingMode::Constant,
            [7],
        )?;
        assert_eq!(right_only.as_slice(), &[3, 5, 7]);

        let mut no_padding = Image::<u8, 1>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            vec![0; 2],
        )?;
        spatial_padding(
            &src,
            &mut no_padding,
            Padding2D {
                top: 0,
                bottom: 0,
                left: 0,
                right: 0,
            },
            PaddingMode::Constant,
            [7],
        )?;
        assert_eq!(no_padding.as_slice(), &[3, 5]);
        Ok(())
    }

    #[test]
    fn test_spatial_padding_replicate() -> Result<(), ImageError> {
        let src = make_src_2x2_rgb()?;
        let mut dst = make_dst_4x4_rgb()?;

        spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Replicate, [0, 0, 0])?;

        let d = dst.as_slice();

        // corners
        assert_eq!(&d[0..3], &[1, 1, 1]);
        assert_eq!(&d[45..48], &[4, 4, 4]);

        // edges
        assert_eq!(&d[3..6], &[1, 1, 1]);
        assert_eq!(&d[21..24], &[2, 2, 2]);

        Ok(())
    }

    #[test]
    fn test_spatial_padding_reflect101() -> Result<(), ImageError> {
        let src = make_src_2x2_rgb()?;
        let mut dst = make_dst_4x4_rgb()?;

        spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Reflect101, [0, 0, 0])?;

        let d = dst.as_slice();

        // corners
        assert_eq!(&d[0..3], &[4, 4, 4]);
        assert_eq!(&d[9..12], &[3, 3, 3]);

        // top edge
        assert_eq!(&d[3..6], &[3, 3, 3]);

        // actual image
        assert_eq!(&d[15..18], &[1, 1, 1]);

        Ok(())
    }

    #[test]
    fn test_spatial_padding_reflect() -> Result<(), ImageError> {
        let src = make_src_2x2_rgb()?;
        let mut dst = make_dst_4x4_rgb()?;

        spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Reflect, [0, 0, 0])?;

        let d = dst.as_slice();

        // corners
        assert_eq!(&d[0..3], &[1, 1, 1]);
        assert_eq!(&d[9..12], &[2, 2, 2]);

        // edges
        assert_eq!(&d[6..9], &[2, 2, 2]);
        assert_eq!(&d[39..42], &[3, 3, 3]);

        Ok(())
    }

    #[test]
    fn test_spatial_padding_wrap() -> Result<(), ImageError> {
        let src = make_src_2x2_rgb()?;
        let mut dst = make_dst_4x4_rgb()?;

        spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Wrap, [0, 0, 0])?;

        let d = dst.as_slice();

        // corners
        assert_eq!(&d[0..3], &[4, 4, 4]);
        assert_eq!(&d[9..12], &[3, 3, 3]);
        assert_eq!(&d[36..39], &[2, 2, 2]);
        assert_eq!(&d[45..48], &[1, 1, 1]);

        // edges
        assert_eq!(&d[12..15], &[2, 2, 2]);

        Ok(())
    }

    #[test]
    fn test_spatial_padding_dst_size_mismatch() -> Result<(), ImageError> {
        let src = make_src_2x2_rgb()?;
        let mut dst = Image::<u8, 3>::new(
            ImageSize {
                width: 3,
                height: 4,
            },
            vec![0u8; 36],
        )?;

        let res = spatial_padding(&src, &mut dst, PAD_1, PaddingMode::Replicate, [0, 0, 0]);
        assert!(res.is_err());

        Ok(())
    }

    #[test]
    fn test_spatial_padding_larger_than_image_replicate() -> Result<(), ImageError> {
        let src = Image::<u8, 3>::new(
            ImageSize {
                width: 1,
                height: 1,
            },
            vec![7, 7, 7],
        )?;

        let padding = Padding2D {
            top: 3,
            bottom: 3,
            left: 4,
            right: 4,
        };

        let mut dst = Image::<u8, 3>::new(
            ImageSize {
                width: 9,
                height: 7,
            },
            vec![0u8; 189],
        )?;

        spatial_padding(&src, &mut dst, padding, PaddingMode::Replicate, [0, 0, 0])?;

        for px in dst.as_slice().chunks_exact(3) {
            assert_eq!(px, &[7, 7, 7]);
        }

        Ok(())
    }

    #[test]
    fn test_spatial_padding_larger_than_image_wrap() -> Result<(), ImageError> {
        let src = Image::<u8, 3>::new(
            ImageSize {
                width: 1,
                height: 1,
            },
            vec![5, 5, 5],
        )?;

        let padding = Padding2D {
            top: 2,
            bottom: 2,
            left: 2,
            right: 2,
        };

        let mut dst = Image::<u8, 3>::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0u8; 75],
        )?;

        spatial_padding(&src, &mut dst, padding, PaddingMode::Wrap, [0, 0, 0])?;

        for px in dst.as_slice().chunks_exact(3) {
            assert_eq!(px, &[5, 5, 5]);
        }

        Ok(())
    }

    #[test]
    fn test_pad_to_square_wide() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 4,
                height: 2,
            },
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 4,
                height: 4,
            },
            vec![0; 16],
        )?;

        pad_to_square(&src, &mut dst, PaddingMode::Constant, [9])?;

        assert_eq!(
            dst.as_slice(),
            &[9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9]
        );
        Ok(())
    }

    #[test]
    fn test_pad_to_square_tall() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 2,
                height: 4,
            },
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 4,
                height: 4,
            },
            vec![0; 16],
        )?;

        pad_to_square(&src, &mut dst, PaddingMode::Constant, [9])?;

        assert_eq!(
            dst.as_slice(),
            &[9, 1, 2, 9, 9, 3, 4, 9, 9, 5, 6, 9, 9, 7, 8, 9]
        );
        Ok(())
    }

    #[test]
    fn test_pad_to_square_already_square() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 3,
            },
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 3,
            },
            vec![0; 9],
        )?;

        pad_to_square(&src, &mut dst, PaddingMode::Constant, [0])?;

        assert_eq!(dst.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        Ok(())
    }

    #[test]
    fn test_pad_to_square_odd_difference() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 5,
                height: 2,
            },
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0; 25],
        )?;

        pad_to_square(&src, &mut dst, PaddingMode::Constant, [0])?;

        assert_eq!(
            dst.as_slice(),
            &[0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn test_pad_to_square_zero_sized_source() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 0,
                height: 5,
            },
            vec![],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0; 25],
        )?;

        let res = pad_to_square(&src, &mut dst, PaddingMode::Constant, [0]);
        assert!(res.is_err());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_wrong_dst() -> Result<(), ImageError> {
        let src = Image::<u8, 1>::new(
            ImageSize {
                width: 3,
                height: 2,
            },
            vec![1, 2, 3, 4, 5, 6],
        )?;
        let mut dst = Image::<u8, 1>::new(
            ImageSize {
                width: 4,
                height: 4,
            },
            vec![0; 16],
        )?;

        let res = pad_to_square(&src, &mut dst, PaddingMode::Constant, [0]);
        assert!(res.is_err());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_rgb() -> Result<(), ImageError> {
        let src = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 1,
            },
            vec![1, 2, 3, 4, 5, 6],
        )?;
        let mut dst = Image::<u8, 3>::new(
            ImageSize {
                width: 2,
                height: 2,
            },
            vec![0; 12],
        )?;

        pad_to_square(&src, &mut dst, PaddingMode::Constant, [7, 8, 9])?;

        assert_eq!(dst.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 8, 9]);
        Ok(())
    }
}
