// NOTE: Consider whether to place these utilities under a more general-purpose crate,
// such as kornia-linalg, or another location we decide on later.

use kornia_image::{Image, ImageSize};

/// Calculates the total number of tiles needed to cover an image of the given size,
/// including partial tiles at the edges.
///
/// # Arguments
///
/// * `size` - The size of the image.
/// * `tile_size` - The size of each tile.
///
/// # Returns
///
/// A `Point2d` representing the number of tiles along the x and y axes.
#[cfg(test)]
pub(crate) fn find_total_tiles(size: ImageSize, tile_size: usize) -> Point2d {
    Point2d {
        x: size.width.div_ceil(tile_size),
        y: size.height.div_ceil(tile_size),
    }
}

/// Calculates the number of full tiles that fit within an image of the given size.
///
/// # Arguments
///
/// * `size` - The size of the image.
/// * `tile_size` - The size of each tile.
///
/// # Returns
///
/// A `Point2d` representing the number of full tiles along the x and y axes.
pub(crate) fn find_full_tiles(size: ImageSize, tile_size: usize) -> Point2d {
    Point2d {
        x: size.width / tile_size,
        y: size.height / tile_size,
    }
}

/// A 'Point2d' struct that can be used to represent a point in 2D space.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Point2d<T = usize> {
    /// The x-coordinate of the point.
    pub x: T,
    /// The y-coordinate of the point.
    pub y: T,
}

impl From<Point2d<f32>> for kornia_algebra::Vec2F32 {
    fn from(p: Point2d<f32>) -> Self {
        Self::new(p.x, p.y)
    }
}

impl From<kornia_algebra::Vec2F32> for Point2d<f32> {
    fn from(v: kornia_algebra::Vec2F32) -> Self {
        Self { x: v.x, y: v.y }
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
/// Represents a pixel that can be white, black, or skipped.
pub enum Pixel {
    /// A white pixel.
    White = 255,
    /// A black pixel.
    Black = 0,
    /// A pixel to be skipped.
    #[default]
    Skip = 127,
}

impl PartialEq<u8> for Pixel {
    fn eq(&self, other: &u8) -> bool {
        *self as u8 == *other
    }
}

/// Returns the interpolated value for a given floating-point pixel coordinate in a grayscale image.
///
/// # Arguments
///
/// * `src` - The source grayscale image.
/// * `p` - The position in the image, where the centre of pixel (0, 0) is (0.5, 0.5).
///
/// # Returns
///
/// The interpolated pixel value, or `None` if `p` is outside the area between the outermost pixel centres.
// TODO: Make interpolate function in kornia-imgproc generic and use that instead
pub(crate) fn value_for_pixel(src: &Image<u8, 1>, p: kornia_algebra::Vec2F32) -> Option<f32> {
    let src_slice = src.as_slice();

    // On a pixel centre `ceil` gives the same pixel as `floor`, so the last column and row can be
    // sampled there.
    let (px, py) = (p.x - 0.5, p.y - 0.5);

    let x1 = px.floor() as isize;
    let x2 = px.ceil() as isize;
    let x = px - x1 as f32;

    let y1 = py.floor() as isize;
    let y2 = py.ceil() as isize;
    let y = py - y1 as f32;

    if x1 < 0 || x2 >= src.width() as isize || y1 < 0 || y2 >= src.height() as isize {
        return None;
    }

    let x1 = x1 as usize;
    let x2 = x2 as usize;

    let y1 = y1 as usize;
    let y2 = y2 as usize;

    Some(
        src_slice[y1 * src.width() + x1] as f32 * (1.0 - x) * (1.0 - y)
            + src_slice[y1 * src.width() + x2] as f32 * x * (1.0 - y)
            + src_slice[y2 * src.width() + x1] as f32 * (1.0 - x) * y
            + src_slice[y2 * src.width() + x2] as f32 * x * y,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::Mat3F32;

    #[test]
    fn test_pixel_value() {
        let white = Pixel::White;
        let black = Pixel::Black;
        let skip = Pixel::Skip;

        assert_eq!(white, 255);
        assert_eq!(black, 0);
        assert_eq!(skip, 127);
    }

    #[test]
    fn test_find_total_tiles() {
        let size = ImageSize {
            width: 101,
            height: 257,
        };

        let tiles = find_total_tiles(size, 4);
        let expected = Point2d { x: 26, y: 65 };

        assert_eq!(tiles, expected)
    }

    #[test]
    fn test_find_full_tiles() {
        let size = ImageSize {
            width: 101,
            height: 257,
        };

        let tiles = find_full_tiles(size, 4);
        let expected = Point2d { x: 25, y: 64 };

        assert_eq!(tiles, expected)
    }

    #[test]
    fn test_matrix_mul() {
        #[rustfmt::skip]
        let a = Mat3F32::from_cols_array(&[
            12.0, 3.0, 9.0, // col 0
            8.0, 17.0, 8.0, // col 1
            4.0, 14.0, 10.0, // col 2
        ]);

        #[rustfmt::skip]
        let b = Mat3F32::from_cols_array(&[
            5.0, 6.0, 7.0, // col 0
            19.0, 15.0, 8.0, // col 1
            3.0, 9.0, 16.0, // col 2
        ]);

        #[rustfmt::skip]
        let expected = Mat3F32::from_cols_array(&[
            136.0, 215.0, 163.0, // col 0
            380.0, 424.0, 371.0, // col 1
            172.0, 386.0, 259.0, // col 2
        ]);

        let mul = a * b;
        assert_eq!(mul, expected);
    }

    #[test]
    fn test_value_for_pixel() -> Result<(), Box<dyn std::error::Error>> {
        let src = crate::fixtures::tag_image()?;

        // At the centre of a pixel the sample is that pixel.
        for (x, y, expected) in [
            (15.5, 15.5, 255.0),
            (3.5, 15.5, 0.0),
            (13.5, 8.5, 0.0),
            (26.5, 1.5, 255.0),
        ] {
            let p = kornia_algebra::Vec2F32::new(x, y);
            assert_eq!(value_for_pixel(&src, p), Some(expected), "at {p:?}");
        }

        Ok(())
    }

    #[test]
    fn value_for_pixel_blends_around_pixel_centres() -> Result<(), Box<dyn std::error::Error>> {
        let size = kornia_image::ImageSize {
            width: 3,
            height: 2,
        };
        #[rustfmt::skip]
        let src = Image::<u8, 1>::new(size, vec![
            10, 20, 40,
            50, 90, 170,
        ])?;

        for (x, y, expected) in [
            // The first and the last pixel centre.
            (0.5, 0.5, Some(10.0)),
            (2.5, 1.5, Some(170.0)),
            // Halfway between two centres: (10 + 20) / 2 and (20 + 90) / 2.
            (1.0, 0.5, Some(15.0)),
            (1.5, 1.0, Some(55.0)),
            // 3/4 of the way to the second column, 1/4 to the second row:
            // 3/4 * (10 / 4 + 20 * 3/4) + 1/4 * (50 / 4 + 90 * 3/4).
            (1.25, 0.75, Some(33.125)),
            // Outside the area between the outermost centres.
            (0.25, 0.5, None),
            (0.5, 0.25, None),
            (2.75, 0.5, None),
            (0.5, 1.75, None),
        ] {
            let p = kornia_algebra::Vec2F32::new(x, y);
            assert_eq!(value_for_pixel(&src, p), expected, "at {p:?}");
        }

        Ok(())
    }
}
