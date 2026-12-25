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
        let len = len as isize;
        let mut i = i;
        while i < 0 || i >= len {
            if i < 0 {
                i = -i - 1;
            } else if i >= len {
                i = 2 * len - i - 1;
            }
        }
        i as usize
    }

    #[inline]
    fn reflect101(i: isize, len: usize) -> usize {
        if len == 1 {
            return 0;
        }
        let len = len as isize;
        let mut i = i;
        while i < 0 || i >= len {
            if i < 0 {
                i = -i;
            } else if i >= len {
                i = 2 * len - i - 2;
            }
        }
        i as usize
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
    /// - `len`: The valid length of the dimension.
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
    /// - `old_width`, `old_height`: Dimensions of the original image.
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

        new_data.par_chunks_mut(chunk_elems).for_each(|dst_chunk| {
            dst_chunk.chunks_exact_mut(row_stride).for_each(|row| {
                // left
                for x in 0..left {
                    let src_x = self.map_index(x as isize - left as isize, old_width);
                    let src_idx = (left + src_x) * C;
                    let dst_idx = x * C;
                    row.copy_within(src_idx..src_idx + C, dst_idx);
                }

                // right
                for x in (new_width - right)..new_width {
                    let src_x = self.map_index(x as isize - left as isize, old_width);
                    let src_idx = (left + src_x) * C;
                    let dst_idx = x * C;
                    row.copy_within(src_idx..src_idx + C, dst_idx);
                }
            });
        });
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
/// Returns an error if the size of `dst` does not match with the expected size
/// i.e. after applying padding specified in argument `padding` on `src`.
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

    let old_data = src.as_slice();
    let new_data = dst.as_slice_mut();

    match padding_mode {
        // if constant padding, fill with constant value
        PaddingMode::Constant => {
            new_data
                .chunks_exact_mut(C)
                .for_each(|chunk| chunk.copy_from_slice(&constant_value));
        }
        _ => {
            new_data.fill(T::default());
        }
    }

    // copy old image data as center of new image data
    let new_stride = new_width * C;
    let old_stride = old_width * C;

    for (src_row, dst_row) in old_data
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

/// Pads an image to a square, centring the original image.
///
/// The side of the output is `max(width, height)` of `src`. The padding is split
/// evenly on both sides of the shorter axis. When the difference is odd, the extra
/// pixel goes to the bottom (height) or the right (width). An image that is
/// already square is copied through unchanged.
///
/// # Arguments
///
/// * `src` - The source image to pad.
/// * `dst` - The destination image. It must be `max(width, height)` pixels on each side.
/// * `padding_mode` - The border handling defined in [`PaddingMode`].
/// * `constant_value` - The pixel value used for [`PaddingMode::Constant`].
///
/// # Errors
///
/// Returns [`ImageError::InvalidImageSize`] if `src` has a zero width or height, or if
/// `dst` is not a square of side `max(src.width(), src.height())`.
///
/// # Example
///
/// ```rust
/// use kornia_image::{Image, ImageSize};
/// use kornia_imgproc::padding::{pad_to_square, PaddingMode};
///
/// let src = Image::<u8, 1>::new(ImageSize { width: 4, height: 2 }, (1..=8).collect()).unwrap();
/// let mut dst = Image::<u8, 1>::new(ImageSize { width: 4, height: 4 }, vec![0u8; 16]).unwrap();
///
/// pad_to_square(&src, &mut dst, PaddingMode::Constant, [9u8]).unwrap();
/// assert_eq!(dst.as_slice(), &[9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9]);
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
    if src.width() == 0 || src.height() == 0 {
        return Err(ImageError::InvalidImageSize(
            src.width(),
            src.height(),
            1,
            1,
        ));
    }

    let side = src.width().max(src.height());
    let diff_w = side - src.width();
    let diff_h = side - src.height();

    let padding = Padding2D {
        top: diff_h / 2,
        bottom: diff_h - diff_h / 2,
        left: diff_w / 2,
        right: diff_w - diff_w / 2,
    };

    spatial_padding(src, dst, padding, padding_mode, constant_value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::{Image, ImageError, ImageSize};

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
}

#[cfg(test)]
mod pad_to_square_tests {
    use super::*;
    use kornia_image::{Image, ImageError, ImageSize};

    fn img(w: usize, h: usize, data: Vec<u8>) -> Result<Image<u8, 1>, ImageError> {
        Image::new(
            ImageSize {
                width: w,
                height: h,
            },
            data,
        )
    }

    #[test]
    fn test_pad_to_square_landscape() -> Result<(), ImageError> {
        let src = img(4, 2, vec![1, 2, 3, 4, 5, 6, 7, 8])?;
        let mut dst = img(4, 4, vec![0; 16])?;
        pad_to_square(&src, &mut dst, PaddingMode::Constant, [9])?;
        let expected: Vec<u8> = vec![9, 9, 9, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9];
        assert_eq!(dst.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_portrait_odd_difference() -> Result<(), ImageError> {
        let src = img(2, 5, (1..=10).collect())?;
        let mut dst = img(5, 5, vec![0; 25])?;
        pad_to_square(&src, &mut dst, PaddingMode::Constant, [99])?;
        let row0: Vec<u8> = vec![99, 1, 2, 99, 99];
        assert_eq!(&dst.as_slice()[0..5], row0.as_slice());
        let row4: Vec<u8> = vec![99, 9, 10, 99, 99];
        assert_eq!(&dst.as_slice()[20..25], row4.as_slice());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_odd_difference_landscape() -> Result<(), ImageError> {
        let src = img(5, 2, (1..=10).collect())?;
        let mut dst = img(5, 5, vec![0; 25])?;
        pad_to_square(&src, &mut dst, PaddingMode::Constant, [9])?;
        let top: Vec<u8> = vec![9; 5];
        assert_eq!(&dst.as_slice()[0..5], top.as_slice());
        let first: Vec<u8> = vec![1, 2, 3, 4, 5];
        assert_eq!(&dst.as_slice()[5..10], first.as_slice());
        let bottom: Vec<u8> = vec![9; 10];
        assert_eq!(&dst.as_slice()[15..25], bottom.as_slice());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_already_square() -> Result<(), ImageError> {
        let src = img(2, 2, vec![1, 2, 3, 4])?;
        let mut dst = img(2, 2, vec![0; 4])?;
        pad_to_square(&src, &mut dst, PaddingMode::Constant, [9])?;
        assert_eq!(dst.as_slice(), src.as_slice());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_wrong_dst_size() -> Result<(), ImageError> {
        let src = img(4, 2, vec![0; 8])?;
        let mut dst = img(5, 5, vec![0; 25])?;
        let res = pad_to_square(&src, &mut dst, PaddingMode::Constant, [0]);
        assert!(matches!(res, Err(ImageError::InvalidImageSize(..))));
        Ok(())
    }

    #[test]
    fn test_pad_to_square_one_wide_replicate() -> Result<(), ImageError> {
        let src = img(1, 3, vec![1, 2, 3])?;
        let mut dst = img(3, 3, vec![0; 9])?;
        pad_to_square(&src, &mut dst, PaddingMode::Replicate, [0])?;
        let expected: Vec<u8> = vec![1, 1, 1, 2, 2, 2, 3, 3, 3];
        assert_eq!(dst.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_rgb_constant_and_replicate() -> Result<(), ImageError> {
        let size = ImageSize {
            width: 1,
            height: 2,
        };
        let src = Image::<u8, 3>::new(size, vec![1, 2, 3, 4, 5, 6])?;
        let out = ImageSize {
            width: 2,
            height: 2,
        };

        let mut dst = Image::<u8, 3>::new(out, vec![0; 12])?;
        pad_to_square(&src, &mut dst, PaddingMode::Constant, [10, 20, 30])?;
        let expected: Vec<u8> = vec![1, 2, 3, 10, 20, 30, 4, 5, 6, 10, 20, 30];
        assert_eq!(dst.as_slice(), expected.as_slice());

        let mut dst = Image::<u8, 3>::new(out, vec![0; 12])?;
        pad_to_square(&src, &mut dst, PaddingMode::Replicate, [0, 0, 0])?;
        let expected: Vec<u8> = vec![1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6];
        assert_eq!(dst.as_slice(), expected.as_slice());
        Ok(())
    }

    #[test]
    fn test_pad_to_square_one_wide_all_non_constant_modes() -> Result<(), ImageError> {
        let src = img(1, 3, vec![1, 2, 3])?;
        for mode in [
            PaddingMode::Replicate,
            PaddingMode::Reflect,
            PaddingMode::Reflect101,
            PaddingMode::Wrap,
        ] {
            let mut dst = img(3, 3, vec![0; 9])?;
            pad_to_square(&src, &mut dst, mode, [0])?;
            let expected: Vec<u8> = vec![1, 1, 1, 2, 2, 2, 3, 3, 3];
            assert_eq!(dst.as_slice(), expected.as_slice(), "mode {:?}", mode);
        }
        Ok(())
    }

    #[test]
    fn test_pad_to_square_zero_sized_source() -> Result<(), ImageError> {
        for (w, h) in [(0, 3), (3, 0), (0, 0)] {
            let src = img(w, h, vec![])?;
            let mut dst = img(3, 3, vec![0; 9])?;
            let res = pad_to_square(&src, &mut dst, PaddingMode::Constant, [9]);
            assert!(matches!(res, Err(ImageError::InvalidImageSize(..))));
            assert!(dst.as_slice().iter().all(|&v| v == 0));
        }
        Ok(())
    }

    #[test]
    fn test_pad_to_square_same_pixel_count_wrong_shape() -> Result<(), ImageError> {
        let src = img(4, 2, vec![1; 8])?;
        let mut dst = img(2, 8, vec![0; 16])?;
        let res = pad_to_square(&src, &mut dst, PaddingMode::Constant, [9]);
        assert!(matches!(res, Err(ImageError::InvalidImageSize(2, 8, 4, 4))));
        assert!(dst.as_slice().iter().all(|&v| v == 0));
        Ok(())
    }

    #[test]
    fn test_pad_to_square_modes_differ_on_wide_border() -> Result<(), ImageError> {
        let src = img(3, 6, (1..=18).collect())?;
        let cases: [(PaddingMode, [u8; 6], [u8; 6]); 5] = [
            (
                PaddingMode::Constant,
                [99, 1, 2, 3, 99, 99],
                [99, 16, 17, 18, 99, 99],
            ),
            (
                PaddingMode::Replicate,
                [1, 1, 2, 3, 3, 3],
                [16, 16, 17, 18, 18, 18],
            ),
            (
                PaddingMode::Reflect,
                [1, 1, 2, 3, 3, 2],
                [16, 16, 17, 18, 18, 17],
            ),
            (
                PaddingMode::Reflect101,
                [2, 1, 2, 3, 2, 1],
                [17, 16, 17, 18, 17, 16],
            ),
            (
                PaddingMode::Wrap,
                [3, 1, 2, 3, 1, 2],
                [18, 16, 17, 18, 16, 17],
            ),
        ];
        for (mode, first, last) in cases {
            let mut dst = img(6, 6, vec![0; 36])?;
            pad_to_square(&src, &mut dst, mode, [99])?;
            assert_eq!(&dst.as_slice()[0..6], first.as_slice(), "mode {:?}", mode);
            assert_eq!(&dst.as_slice()[30..36], last.as_slice(), "mode {:?}", mode);
        }
        Ok(())
    }

    #[test]
    fn test_pad_to_square_landscape_all_modes_columns() -> Result<(), ImageError> {
        let src = img(6, 3, (1..=18).collect())?;
        let cases: [(PaddingMode, [u8; 6], [u8; 6]); 5] = [
            (
                PaddingMode::Constant,
                [99, 1, 7, 13, 99, 99],
                [99, 6, 12, 18, 99, 99],
            ),
            (
                PaddingMode::Replicate,
                [1, 1, 7, 13, 13, 13],
                [6, 6, 12, 18, 18, 18],
            ),
            (
                PaddingMode::Reflect,
                [1, 1, 7, 13, 13, 7],
                [6, 6, 12, 18, 18, 12],
            ),
            (
                PaddingMode::Reflect101,
                [7, 1, 7, 13, 7, 1],
                [12, 6, 12, 18, 12, 6],
            ),
            (
                PaddingMode::Wrap,
                [13, 1, 7, 13, 1, 7],
                [18, 6, 12, 18, 6, 12],
            ),
        ];
        for (mode, first, last) in cases {
            let mut dst = img(6, 6, vec![0; 36])?;
            pad_to_square(&src, &mut dst, mode, [99])?;
            let col0: Vec<u8> = (0..6).map(|r| dst.as_slice()[r * 6]).collect();
            let col5: Vec<u8> = (0..6).map(|r| dst.as_slice()[r * 6 + 5]).collect();
            assert_eq!(col0.as_slice(), first.as_slice(), "mode {:?}", mode);
            assert_eq!(col5.as_slice(), last.as_slice(), "mode {:?}", mode);
        }
        Ok(())
    }

    #[test]
    fn test_pad_to_square_pad_exceeds_source_rows() -> Result<(), ImageError> {
        let src = img(2, 8, (1..=16).collect())?;
        let cases: [(PaddingMode, [u8; 8], [u8; 8]); 5] = [
            (
                PaddingMode::Constant,
                [99, 99, 99, 1, 2, 99, 99, 99],
                [99, 99, 99, 15, 16, 99, 99, 99],
            ),
            (
                PaddingMode::Replicate,
                [1, 1, 1, 1, 2, 2, 2, 2],
                [15, 15, 15, 15, 16, 16, 16, 16],
            ),
            (
                PaddingMode::Reflect,
                [2, 2, 1, 1, 2, 2, 1, 1],
                [16, 16, 15, 15, 16, 16, 15, 15],
            ),
            (
                PaddingMode::Reflect101,
                [2, 1, 2, 1, 2, 1, 2, 1],
                [16, 15, 16, 15, 16, 15, 16, 15],
            ),
            (
                PaddingMode::Wrap,
                [2, 1, 2, 1, 2, 1, 2, 1],
                [16, 15, 16, 15, 16, 15, 16, 15],
            ),
        ];
        for (mode, first, last) in cases {
            let mut dst = img(8, 8, vec![0; 64])?;
            pad_to_square(&src, &mut dst, mode, [99])?;
            assert_eq!(&dst.as_slice()[0..8], first.as_slice(), "mode {:?}", mode);
            assert_eq!(&dst.as_slice()[56..64], last.as_slice(), "mode {:?}", mode);
        }
        Ok(())
    }

    #[test]
    fn test_pad_to_square_pad_exceeds_source_columns() -> Result<(), ImageError> {
        let src = img(8, 2, (1..=16).collect())?;
        let cases: [(PaddingMode, [u8; 8], [u8; 8]); 5] = [
            (
                PaddingMode::Constant,
                [99, 99, 99, 1, 9, 99, 99, 99],
                [99, 99, 99, 8, 16, 99, 99, 99],
            ),
            (
                PaddingMode::Replicate,
                [1, 1, 1, 1, 9, 9, 9, 9],
                [8, 8, 8, 8, 16, 16, 16, 16],
            ),
            (
                PaddingMode::Reflect,
                [9, 9, 1, 1, 9, 9, 1, 1],
                [16, 16, 8, 8, 16, 16, 8, 8],
            ),
            (
                PaddingMode::Reflect101,
                [9, 1, 9, 1, 9, 1, 9, 1],
                [16, 8, 16, 8, 16, 8, 16, 8],
            ),
            (
                PaddingMode::Wrap,
                [9, 1, 9, 1, 9, 1, 9, 1],
                [16, 8, 16, 8, 16, 8, 16, 8],
            ),
        ];
        for (mode, first, last) in cases {
            let mut dst = img(8, 8, vec![0; 64])?;
            pad_to_square(&src, &mut dst, mode, [99])?;
            let col0: Vec<u8> = (0..8).map(|r| dst.as_slice()[r * 8]).collect();
            let col7: Vec<u8> = (0..8).map(|r| dst.as_slice()[r * 8 + 7]).collect();
            assert_eq!(col0.as_slice(), first.as_slice(), "mode {:?}", mode);
            assert_eq!(col7.as_slice(), last.as_slice(), "mode {:?}", mode);
        }
        Ok(())
    }
}
