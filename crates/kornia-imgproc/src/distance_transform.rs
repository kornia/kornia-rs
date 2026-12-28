use crate::parallel::prelude::*;
use crate::parallel::{par_row_chunks, par_rows_exact_mut};
use kornia_image::{Image, ImageError, ImageSize};

/// Squared distance of a background pixel before the transform; finite, so the
/// difference of two of them is 0 and not NaN.
const INF: f64 = 1e20;

pub(crate) fn euclidean_distance(x1: Vec<f32>, x2: Vec<f32>) -> f32 {
    ((x1[0] - x2[0]).powi(2) + (x1[1] - x2[1]).powi(2)).sqrt()
}

/// NOTE: only for testing, extremely slow
pub fn distance_transform_vanilla(image: &Image<f32, 1>) -> Result<Image<f32, 1>, ImageError> {
    crate::color::kernel_common::check_host(image)?;
    let mut output = vec![0.0f32; image.width() * image.height()];
    let slice = image.as_slice();

    for y in 0..image.height() {
        for x in 0..image.width() {
            let mut min_distance = f32::MAX;
            for j in 0..image.height() {
                for i in 0..image.width() {
                    if slice[j * image.width() + i] > 0.0 {
                        let distance =
                            euclidean_distance(vec![x as f32, y as f32], vec![i as f32, j as f32]);
                        if distance < min_distance {
                            min_distance = distance;
                        }
                    }
                }
            }
            output[y * image.width() + x] = min_distance;
        }
    }

    Image::new(image.size(), output)
}

/// Executor for computing the Euclidean Distance Transform.
///
/// This struct maintains internal buffers that can be reused across multiple
/// calls to avoid the overhead of frequent memory allocations.
pub struct DistanceTransformExecutor {
    grid: Vec<f32>,
    scratch: Vec<f32>,
}
impl Default for DistanceTransformExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl DistanceTransformExecutor {
    /// Creates a new `DistanceTransformExecutor` with empty buffers.
    pub fn new() -> Self {
        Self {
            grid: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Computes the Euclidean Distance Transform of a binary image.
    ///
    /// # Arguments
    ///
    /// * `image` - Input image. Pixels with a value greater than zero are foreground.
    ///
    /// # Returns
    ///
    /// An image of the same size holding the distance from each pixel to the
    /// nearest foreground pixel. An image with zero width or height returns an
    /// empty image of the same size.
    ///
    /// If the image has no foreground pixels, every output value is `1e10`
    /// (not `f32::MAX` as in [`distance_transform_vanilla`]). Each 1D pass is
    /// computed in `f64`, and squared distances are stored in `f32` between the
    /// passes. `f32` represents every integer up to `2^24` exactly, so stored
    /// squared distances can lose integer precision once
    /// `(width - 1)^2 + (height - 1)^2 > 2^24` (from 2898×2898 for square images).
    /// The final square root can also round below this bound.
    ///
    /// # Errors
    ///
    /// Returns an error if the output image cannot be created.
    pub fn execute(&mut self, image: &Image<f32, 1>) -> Result<Image<f32, 1>, ImageError> {
        crate::color::kernel_common::check_host(image)?;
        let width = image.width();
        let height = image.height();
        let num_pixels = width * height;

        // Resize internal workspace if the image dimensions have changed.
        if self.grid.len() != num_pixels {
            self.grid.resize(num_pixels, 0.0);
            self.scratch.resize(num_pixels, 0.0);
        }

        let src_slice = image.as_slice();

        // Parallelize over rows and fuse binary-to-INF conversion with the transform.
        // The 1D pass runs in f64 so intersections stay exact above 2^24; rows are
        // stored back as f32 because f64 buffers were ~20-40% slower at 7680x4320.
        // Two candidates whose f32-rounded values tie differ by at most one f32
        // step, so a different pick in the column pass stays within output rounding.
        par_rows_exact_mut(&mut self.grid, width)
            .zip(par_row_chunks(src_slice, width, 1))
            .for_each_init(
                || {
                    (
                        vec![0.0; width],
                        vec![0.0; width],
                        vec![0usize; width],
                        vec![0.0; width + 1],
                    )
                },
                |(f, d, v, z), (grid_row, src_row)| {
                    for (i, &val) in src_row.iter().enumerate() {
                        f[i] = if val > 0.0 { 0.0 } else { INF };
                    }
                    distance_transform_1d(f, d, v, z);
                    for (dst, &val) in grid_row.iter_mut().zip(d.iter()) {
                        *dst = val as f32;
                    }
                },
            );

        transpose_map(&self.grid, &mut self.scratch, width, height, |x| x);

        par_rows_exact_mut(&mut self.scratch, height).for_each_init(
            || {
                (
                    vec![0.0; height],
                    vec![0.0; height],
                    vec![0usize; height],
                    vec![0.0; height + 1],
                )
            },
            |(f, d, v, z), row| {
                for (dst, &val) in f.iter_mut().zip(row.iter()) {
                    *dst = val as f64;
                }
                distance_transform_1d(f, d, v, z);
                for (dst, &val) in row.iter_mut().zip(d.iter()) {
                    *dst = val as f32;
                }
            },
        );

        // create a fresh vector for the final Image to be returned.
        let mut final_data = vec![0.0f32; num_pixels];
        transpose_map(&self.scratch, &mut final_data, height, width, |x| x.sqrt());

        Image::new(ImageSize { width, height }, final_data)
    }
}

/// 1D Parabolic Distance Transform (Safe Rust)
fn distance_transform_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }

    let mut k = 0;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        loop {
            let r = v[k];
            let numerator = (f[q] - f[r]) + (q as f64 - r as f64) * (q as f64 + r as f64);
            let denominator = 2.0 * (q as f64 - r as f64);
            let s = numerator / denominator;

            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    k = 0;
    for (q, d_val) in d.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let r = v[k];
        let dist = q as f64 - r as f64;
        *d_val = dist * dist + f[r];
    }
}

/// Generic Parallel Transpose with Mapper
fn transpose_map<F>(src: &[f32], dst: &mut [f32], width: usize, height: usize, op: F)
where
    F: Fn(f32) -> f32 + Sync + Send,
{
    par_rows_exact_mut(dst, height)
        .enumerate()
        .for_each(|(x, dst_row)| {
            for y in 0..height {
                dst_row[y] = op(src[y * width + x]);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_image::{Image, ImageSize};

    #[test]
    fn test_accuracy_vs_vanilla() -> Result<(), ImageError> {
        let width = 20;
        let height = 20;
        let mut data = vec![0.0; width * height];
        data[45] = 1.0;
        data[102] = 1.0;
        data[300] = 1.0;

        let image = Image::<f32, 1>::new(ImageSize { width, height }, data)?;
        let expected = distance_transform_vanilla(&image)?;

        let mut executor = DistanceTransformExecutor::new();
        let actual = executor.execute(&image)?;

        for i in 0..actual.as_slice().len() {
            let diff = (expected.as_slice()[i] - actual.as_slice()[i]).abs();
            assert!(diff < 1e-4);
        }
        Ok(())
    }

    #[test]
    fn distance_transform_smoke() -> Result<(), ImageError> {
        let image = Image::<f32, 1>::new(
            ImageSize {
                width: 3,
                height: 4,
            },
            vec![
                0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
        )?;

        let mut executor = DistanceTransformExecutor::new();
        let output = executor.execute(&image)?;

        assert_eq!(output.size().width, 3);
        assert_eq!(output.size().height, 4);
        assert_eq!(output.as_slice()[2], 0.0);

        Ok(())
    }

    /// Exact distances from integer squared distances, by brute force over `foreground`.
    fn exact_distances(size: ImageSize, foreground: &[(usize, usize)]) -> Vec<f32> {
        let pixels = (0..size.height).flat_map(|y| (0..size.width).map(move |x| (x, y)));
        pixels
            .map(|(x, y)| {
                let nearest = foreground
                    .iter()
                    .map(|&(fx, fy)| x.abs_diff(fx).pow(2) + y.abs_diff(fy).pow(2))
                    .min()
                    .unwrap_or(0);
                (nearest as f64).sqrt() as f32
            })
            .collect()
    }

    #[test]
    fn distance_transform_long_rows_and_columns_match_exact() -> Result<(), ImageError> {
        // 5000 is past 4096, where `q * q` no longer fits the f32 mantissa. The
        // adjacent pairs put a parabola intersection halfway between two pixels.
        const LONG: usize = 5000;
        let along = [0, 1, 4097, 4098, 4099, LONG - 2, LONG - 1];

        for (width, height) in [(LONG, 1), (1, LONG), (LONG, 3), (3, LONG)] {
            let size = ImageSize { width, height };
            // One dense mask, one sparse mask with squared distances above 2^24.
            for positions in [&along[..], &along[..1]] {
                let foreground: Vec<(usize, usize)> = positions
                    .iter()
                    .map(|&p| if width == LONG { (p, 0) } else { (0, p) })
                    .collect();
                let mut data = vec![0.0; width * height];
                for &(x, y) in &foreground {
                    data[y * width + x] = 1.0;
                }

                let output = DistanceTransformExecutor::new().execute(&Image::new(size, data)?)?;
                let expected = exact_distances(size, &foreground);
                for (i, (&got, &want)) in output.as_slice().iter().zip(&expected).enumerate() {
                    // Storing the squared distance in f32 costs at most one step.
                    let tolerance = want * f32::EPSILON;
                    assert!(
                        (got - want).abs() <= tolerance,
                        "{width}x{height}, {} foreground, ({}, {}): got {got}, want {want}",
                        foreground.len(),
                        i % width,
                        i / width,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn distance_transform_foreground_is_zero_past_4096() -> Result<(), ImageError> {
        for (width, height) in [(4200, 1), (1, 4200), (4200, 2), (2, 4200)] {
            let image = Image::<f32, 1>::from_size_val(ImageSize { width, height }, 1.0)?;
            let output = DistanceTransformExecutor::new().execute(&image)?;
            let first_bad = output.as_slice().iter().position(|&d| d != 0.0);
            assert_eq!(first_bad, None, "{width}x{height}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "allocates about 400 MB; run it after changing distance_transform_1d"]
    fn distance_transform_foreground_is_zero_past_2_pow_23() -> Result<(), ImageError> {
        // Neighbours q and q - 1 sum to more than 2^24 here, so `q + r` itself
        // needs more than an f32 mantissa.
        const WIDTH: usize = (1 << 23) + 6;
        let size = ImageSize {
            width: WIDTH,
            height: 1,
        };
        let output = DistanceTransformExecutor::new().execute(&Image::from_size_val(size, 1.0)?)?;
        assert_eq!(output.as_slice().iter().position(|&d| d != 0.0), None);
        Ok(())
    }

    #[test]
    fn distance_transform_empty_image() -> Result<(), ImageError> {
        let mut executor = DistanceTransformExecutor::new();

        for (width, height) in [(0, 5), (5, 0), (0, 0)] {
            let image = Image::<f32, 1>::new(ImageSize { width, height }, vec![])?;
            let result = executor.execute(&image);
            assert!(
                result.is_ok(),
                "case {width}x{height}: got {:?}",
                result.as_ref().err()
            );
            let output = result?;
            assert_eq!(output.width(), width, "case {width}x{height}");
            assert_eq!(output.height(), height, "case {width}x{height}");
            assert!(output.as_slice().is_empty(), "case {width}x{height}");
        }

        Ok(())
    }
}
