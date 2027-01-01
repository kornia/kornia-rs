use crate::color::kernel_common::check_host_dst;
use kornia_image::{Image, ImageError};

/// Draws a line on an image inplace.
///
/// The line is rasterised with the integer Bresenham algorithm (J. E. Bresenham, "Algorithm for
/// computer control of a digital plotter", IBM Systems Journal, 1965) in its 8-connected form,
/// the same connectivity as OpenCV's `cv::line` with `LINE_8`. For every step along the major
/// axis it draws a single span (O(T)) of `thickness` pixels perpendicular to the line's dominant
/// direction.
///
/// The endpoints are normalised so that the line is always walked from the smaller `x` to the
/// larger `x` (`p0` and `p1` are swapped when `p0.0 > p1.0`), so the result does not depend on
/// the order of `p0` and `p1`: `draw_line(a, b)` and `draw_line(b, a)` set the same pixels.
/// Vertical lines (equal `x`) are not swapped; they are symmetric anyway.
///
/// With `thickness == 1` the output follows OpenCV's `cv2.line` with `LINE_8`, but the match is
/// approximate: it is not guaranteed to be pixel-identical for every segment. Thick lines
/// (`thickness > 1`) use a different, axis-aligned span and are not meant to match OpenCV's
/// thick-line rasteriser.
///
/// # Arguments
///
/// * `img` - The image to draw on.
/// * `p0` - The start point of the line as a tuple of (x, y).
/// * `p1` - The end point of the line as a tuple of (x, y).
/// * `color` - The color of the line as an array of `C` elements.
/// * `thickness` - The thickness of the line.
///
/// # Errors
///
/// * [`ImageError::UnsupportedDevice`] if `img` is in device memory.
/// * [`ImageError::ReadOnlyDestination`] if `img` is read-only. Clone it to get a writable image.
pub fn draw_line<const C: usize>(
    img: &mut Image<u8, C>,
    p0: (i64, i64),
    p1: (i64, i64),
    color: [u8; C],
    thickness: usize,
) -> Result<(), ImageError> {
    if thickness == 0 {
        return Ok(());
    }
    check_host_dst(img)?;
    draw_line_unchecked(img, p0, p1, color, thickness);
    Ok(())
}

/// The drawing loop of [`draw_line`]. The caller checks that the CPU can write `img`.
///
/// It does not return a `Result`, because that makes the loop slower.
fn draw_line_unchecked<const C: usize>(
    img: &mut Image<u8, C>,
    p0: (i64, i64),
    p1: (i64, i64),
    color: [u8; C],
    thickness: usize,
) {
    // Walk the line from the smaller x to the larger x, as OpenCV does, so that the
    // result is independent of the order of the endpoints (Bresenham's rounding of the
    // error term is not symmetric).
    let (p0, p1) = if p0.0 > p1.0 { (p1, p0) } else { (p0, p1) };
    let (mut x0, mut y0) = p0;
    let (x1, y1) = p1;

    // Calculate deltas
    let dx = if x0 > x1 { x0 - x1 } else { x1 - x0 };
    let dy = if y0 > y1 { y0 - y1 } else { y1 - y0 };

    // Calculate steps
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };

    // Initialize error
    let mut err = if dx > dy { dx } else { -dy } / 2;
    let mut err2;

    //if line is horizontal-like (dx > dy), draw vertical strips (Vary Y).
    //if line is vertical-like (dy >= dx), draw horizontal strips (Vary X).
    let horizontal_like = dx > dy;

    // Cache dimensions to avoid calling functions in the hot loop
    let img_cols = img.cols() as i64;
    let img_rows = img.rows() as i64;
    let slice = img.as_slice_mut();

    let t_int = thickness as i64;
    let t_offset = t_int / 2;

    loop {
        // Span Drawing O(T)
        for k in 0..t_int {
            //calculate the pixels based on orientation
            let (x, y) = if horizontal_like {
                //if line is horizontal, do vertical span
                (x0, y0 + k - t_offset)
            } else {
                //if line is vertical/diagonal, do horizontal span
                (x0 + k - t_offset, y0)
            };

            //check the bounds
            if x >= 0 && x < img_cols && y >= 0 && y < img_rows {
                let ux = x as usize;
                let uy = y as usize;
                let u_cols = img_cols as usize;

                let pixel_index = (uy * u_cols + ux) * C;

                for (i, &c) in color.iter().enumerate() {
                    if let Some(p) = slice.get_mut(pixel_index + i) {
                        *p = c;
                    }
                }
            }
        }

        //end condition
        if x0 == x1 && y0 == y1 {
            break;
        }

        // Bresenham step. `err` starts at half the major delta, so it is
        // compared as is; doubling it as well would step both axes too early.
        err2 = err;
        if err2 > -dx {
            err -= dy;
            x0 += sx;
        }
        if err2 < dy {
            err += dx;
            y0 += sy;
        }
    }
}

/// Draws a polygon on an image inplace.
///
/// # Arguments
///
/// * `img` - The image to draw on.
/// * `points` - A slice of points representing the vertices of the polygon in order.
/// * `color` - The color of the polygon lines as an array of `C` elements.
/// * `thickness` - The thickness of the polygon lines.
///
/// # Errors
///
/// * [`ImageError::UnsupportedDevice`] if `img` is in device memory.
/// * [`ImageError::ReadOnlyDestination`] if `img` is read-only. Clone it to get a writable image.
pub fn draw_polygon<const C: usize>(
    img: &mut Image<u8, C>,
    points: &[(i64, i64)],
    color: [u8; C],
    thickness: usize,
) -> Result<(), ImageError> {
    if points.len() < 3 || thickness == 0 {
        return Ok(());
    }
    check_host_dst(img)?;

    let num_points = points.len();

    for i in 0..num_points {
        let start = points[i];
        // mod to close the polygon
        let end = points[(i + 1) % num_points];
        draw_line_unchecked(img, start, end, color, thickness);
    }

    Ok(())
}

/// Draws a colored polygon on an image inplace.
///
/// Uses the scanline-fill algorithm.
///
/// # Arguments
///
/// * `img` - The image to draw on.
/// * `points` - A slice of points representing the vertices of the polygon inn order.
/// * `color` - The color filled in the polygon drawn.
/// * `line_color` - The color of the pen used to draw the polygon.
/// * `thickness` - The thickness of the polygon lines.
///
/// # Errors
///
/// * [`ImageError::UnsupportedDevice`] if `img` is in device memory.
/// * [`ImageError::ReadOnlyDestination`] if `img` is read-only. Clone it to get a writable image.
pub fn draw_filled_polygon<const C: usize>(
    img: &mut Image<u8, C>,
    points: &[(i64, i64)],
    fill_color: [u8; C],
    line_color: [u8; C],
    thickness: usize,
) -> Result<(), ImageError> {
    let n = points.len();
    if n < 3 {
        return Ok(());
    }
    check_host_dst(img)?;

    // adding edges to edge list.
    let mut edges = Vec::with_capacity(n);
    let mut max_y = i64::MIN;
    let mut min_y = i64::MAX;
    for i in 0..n {
        let (x0, y0) = points[i];
        let (x1, y1) = points[(i + 1) % n];
        edges.push((x0, y0, x1, y1));

        // bounds for y to find range of scanlines
        if y0 < min_y {
            min_y = y0;
        }
        if y0 > max_y {
            max_y = y0;
        }
    }

    let mut x_intersections = Vec::with_capacity(n);

    // for each scanline
    for y in min_y..=max_y {
        x_intersections.clear();
        for &(x0, y0, x1, y1) in &edges {
            // checking if the scanline intersects the edges.
            if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                // finding the intersection with linear interpolation
                let x = x0 as f64
                    + (y as f64 - y0 as f64) * (x1 as f64 - x0 as f64) / (y1 as f64 - y0 as f64);
                x_intersections.push(x);
            }
        }

        // sort the intersections by x coordinate
        x_intersections.sort_by(|a, b| a.total_cmp(b));

        // filling the region between intersections with color
        for pair in x_intersections.chunks(2) {
            if let [x_start, x_end] = pair {
                let xs = x_start.ceil() as i64;
                let xe = x_end.floor() as i64;
                for x in xs..=xe {
                    if x >= 0 && x < img.cols() as i64 && y >= 0 && y < img.rows() as i64 {
                        let base = (y * img.cols() as i64 + x) * C as i64;
                        let pixel_slice = &mut img.as_slice_mut()[base as usize..base as usize + C];
                        pixel_slice.copy_from_slice(&fill_color);
                    }
                }
            }
        }
    }

    // drawing the polygon outline
    draw_polygon(img, points, line_color, thickness)
}

#[cfg(test)]
mod tests {
    use super::{draw_filled_polygon, draw_line, draw_polygon};
    use kornia_image::{Image, ImageError, ImageSize};

    #[test]
    fn test_draw_line() -> Result<(), ImageError> {
        let mut img = Image::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0; 25],
        )?;

        draw_line(&mut img, (0, 0), (4, 4), [255], 1)?;

        #[rustfmt::skip]
        assert_eq!(
            img.as_slice(),
            vec![
                255, 0, 0, 0, 0,
                0, 255, 0, 0, 0,
                0, 0, 255, 0, 0,
                0, 0, 0, 255, 0,
                0, 0, 0, 0, 255
            ]
        );
        Ok(())
    }

    #[test]
    fn test_draw_line_matches_opencv_line8() -> Result<(), ImageError> {
        // Expected pixels from OpenCV 5.1.0:
        // cv2.line(img, p0, p1, 255, 1, cv2.LINE_8) on a 7x5 zero image.
        let cases = [
            ((4, 0), (0, 4), vec![(4, 0), (3, 1), (2, 2), (1, 3), (0, 4)]),
            ((4, 4), (0, 0), vec![(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]),
            (
                (1, 0),
                (6, 3),
                vec![(1, 0), (2, 1), (3, 1), (4, 2), (5, 2), (6, 3)],
            ),
        ];

        for (p0, p1, expected) in cases {
            let mut img = Image::<u8, 1>::from_size_val(
                ImageSize {
                    width: 7,
                    height: 5,
                },
                0,
            )?;
            draw_line(&mut img, p0, p1, [255], 1)?;

            let mut want = vec![0u8; 7 * 5];
            for (x, y) in expected {
                want[y * 7 + x] = 255;
            }
            assert_eq!(img.as_slice(), want.as_slice(), "{p0:?} -> {p1:?}");
        }
        Ok(())
    }

    #[test]
    fn test_draw_line_matches_opencv_line8_asymmetric_segments() -> Result<(), ImageError> {
        // Expected pixels from OpenCV 5.1.0: cv2.line(img, p0, p1, 255, 1, cv2.LINE_8) on a 7x5
        // zero image. cv2.line gives the same pixels for (p0, p1) and (p1, p0), while the
        // Bresenham loop alone picks different pixels on a tie depending on the walk direction.
        let cases = [
            (
                (0, 0),
                (6, 3),
                vec![(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2), (6, 3)],
            ),
            (
                (6, 0),
                (0, 3),
                vec![(0, 3), (1, 3), (2, 2), (3, 2), (4, 1), (5, 1), (6, 0)],
            ),
            ((2, 0), (0, 4), vec![(0, 3), (0, 4), (1, 1), (1, 2), (2, 0)]),
            ((3, 0), (0, 4), vec![(0, 4), (1, 2), (1, 3), (2, 1), (3, 0)]),
            ((4, 0), (1, 4), vec![(1, 4), (2, 2), (2, 3), (3, 1), (4, 0)]),
        ];

        for (a, b, expected) in cases {
            let mut want = vec![0u8; 7 * 5];
            for (x, y) in expected {
                want[y * 7 + x] = 255;
            }
            // both endpoint orders must give the OpenCV pixels
            for (p0, p1) in [(a, b), (b, a)] {
                let mut img = Image::<u8, 1>::from_size_val(
                    ImageSize {
                        width: 7,
                        height: 5,
                    },
                    0,
                )?;
                draw_line(&mut img, p0, p1, [255], 1)?;
                assert_eq!(img.as_slice(), want.as_slice(), "{p0:?} -> {p1:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_draw_line_is_symmetric_in_endpoints() -> Result<(), ImageError> {
        // draw(a, b) == draw(b, a) for every segment of a 9x9 image, thin and thick.
        let size = ImageSize {
            width: 9,
            height: 9,
        };
        for thickness in [1, 2, 3] {
            for (x0, y0, x1, y1) in (0..9i64).flat_map(|x0| {
                (0..9i64).flat_map(move |y0| {
                    (0..9i64).flat_map(move |x1| (0..9i64).map(move |y1| (x0, y0, x1, y1)))
                })
            }) {
                let mut ab = Image::<u8, 1>::from_size_val(size, 0)?;
                let mut ba = Image::<u8, 1>::from_size_val(size, 0)?;
                draw_line(&mut ab, (x0, y0), (x1, y1), [255], thickness)?;
                draw_line(&mut ba, (x1, y1), (x0, y0), [255], thickness)?;
                assert_eq!(
                    ab.as_slice(),
                    ba.as_slice(),
                    "({x0}, {y0}) <-> ({x1}, {y1}) thickness {thickness}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_draw_polygon() -> Result<(), ImageError> {
        let mut img = Image::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0; 25],
        )?;

        let points: [(i64, i64); 3] = [(0, 0), (0, 3), (4, 0)];
        draw_polygon(&mut img, &points, [255], 1)?;

        #[rustfmt::skip]
        assert_eq!(
            img.as_slice(),
            vec![
                255, 255, 255, 255, 255,
                255, 0, 0, 255, 0,
                255, 255, 255, 0, 0,
                255, 0, 0, 0, 0,
                0, 0, 0, 0, 0
            ]
        );
        Ok(())
    }

    #[test]
    fn test_draw_filled_polygon() -> Result<(), ImageError> {
        let mut img = Image::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0; 25],
        )?;

        let points: [(i64, i64); 3] = [(0, 0), (0, 3), (4, 0)];
        draw_filled_polygon(&mut img, &points, [150], [255], 1)?;

        #[rustfmt::skip]
        assert_eq!(
            img.as_slice(),
            vec![
                255, 255, 255, 255, 255,
                255, 150, 150, 255, 0,
                255, 255, 255, 0, 0,
                255, 0, 0, 0, 0,
                0, 0, 0, 0, 0
            ]
        );
        Ok(())
    }

    #[test]
    fn test_draw_filled_single_pixel_width() -> Result<(), ImageError> {
        let mut img = Image::new(
            ImageSize {
                width: 5,
                height: 5,
            },
            vec![0; 25],
        )?;

        let points: [(i64, i64); 3] = [(0, 0), (3, 0), (4, 0)];
        draw_filled_polygon(&mut img, &points, [150], [255], 1)?;

        #[rustfmt::skip]
        assert_eq!(
            img.as_slice(),
            vec![
                255, 255, 255, 255, 255,
                0, 0, 0, 0, 0,
                0, 0, 0, 0, 0,
                0, 0, 0, 0, 0,
                0, 0, 0, 0, 0
            ]
        );
        Ok(())
    }

    #[test]
    fn test_line_strict_endpoint_boundary() {
        let mut img = Image::<u8, 1>::from_size_val([10, 10].into(), 0).unwrap();

        // Draw horizontal line (2,5) -> (7,5), thickness 5
        draw_line(&mut img, (2, 5), (7, 5), [255], 5).unwrap();

        let slice = img.as_slice();
        for y in 0..10 {
            // Check bounds: x=1 (left) and x=8 (right) must be 0
            assert_eq!(slice[y * 10 + 1], 0, "Overshoot left at (1, {})", y);
            assert_eq!(slice[y * 10 + 8], 0, "Overshoot right at (8, {})", y);
        }
    }

    #[test]
    fn test_line_perpendicular_precision() {
        let mut img = Image::<u8, 1>::from_size_val([20, 20].into(), 0).unwrap();

        // Draw horizontal line at y=10 with thickness 4. Should occupy y=[8..11].
        draw_line(&mut img, (5, 10), (15, 10), [255], 4).unwrap();

        let slice = img.as_slice();
        for x in 5..=15 {
            // Verify strict width: y=7 and y=13 rows must be 0
            assert_eq!(slice[7 * 20 + x], 0, "Line too wide at x={}, y=7", x);
            assert_eq!(slice[13 * 20 + x], 0, "Line too wide at x={}, y=13", x);
        }
    }

    #[test]
    fn test_diagonal_flat_cap() {
        let mut img = Image::<u8, 1>::from_size_val([20, 20].into(), 0).unwrap();

        // Diagonal line (0,0) -> (10,10), thickness 6
        draw_line(&mut img, (0, 0), (10, 10), [255], 6).unwrap();

        let slice = img.as_slice();
        // Verify span-based cap: no vertical overshoot at (10,11) or corner overshoot at (11,11)
        assert_eq!(slice[11 * 20 + 10], 0, "Vertical overshoot at (10, 11)");
        assert_eq!(slice[11 * 20 + 11], 0, "Corner overshoot at (11, 11)");
    }
}
