use crate::parallel::prelude::*;
use crate::parallel::{par_row_chunks, par_rows_exact_mut};
use kornia_image::{Image, ImageError, ImageSize};

const INF: f64 = 1e20;

pub(crate) fn euclidean_distance(x1: Vec<f32>, x2: Vec<f32>) -> f32 {
    ((x1[0] - x2[0]).powi(2) + (x1[1] - x2[1]).powi(2)).sqrt()
}

/// NOTE: only for testing, extremely slow
pub fn distance_transform_vanilla(image: &Image<f32, 1>) -> Result<Image<f32, 1>, ImageError> {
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
    z[0] = -INF;
    z[1] = INF;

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
                z[k + 1] = INF;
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

    #[test]
    fn distance_transform_foreground_is_zero_at_large_sizes() -> Result<(), ImageError> {
        let mut executor = DistanceTransformExecutor::new();

        // Common video resolutions, plus single rows/columns longer than 4096 px.
        let sizes = [
            (1920, 1080),
            (2048, 1080),
            (3840, 2160),
            (4096, 2160),
            (7680, 4320),
            (4200, 1),
            (1, 4200),
        ];

        let mut failures = Vec::new();
        for (width, height) in sizes {
            // The first row and the first column are foreground, so every pixel
            // in them must have distance 0. This exercises both the row pass and
            // the column pass over their full length.
            let mut image = Image::<f32, 1>::from_size_val(ImageSize { width, height }, 0.0)?;
            let data = image.as_slice_mut();
            data[..width].fill(1.0);
            for y in 0..height {
                data[y * width] = 1.0;
            }

            let output = executor.execute(&image)?;
            let out = output.as_slice();

            let bad_row: Vec<usize> = (0..width).filter(|&x| out[x] != 0.0).collect();
            let bad_col: Vec<usize> = (0..height).filter(|&y| out[y * width] != 0.0).collect();
            if !bad_row.is_empty() || !bad_col.is_empty() {
                failures.push(format!(
                    "{width}x{height}: {} pixels in row 0 and {} in column 0 have a non-zero \
                     distance (first x = {:?}, first y = {:?})",
                    bad_row.len(),
                    bad_col.len(),
                    bad_row.first(),
                    bad_col.first(),
                ));
            }
        }

        assert!(failures.is_empty(), "\n{}", failures.join("\n"));

        Ok(())
    }

    #[test]
    fn distance_transform_foreground_is_zero_beyond_f32_integer_range() -> Result<(), ImageError> {
        // q + r exceeds 2^24 here, where f32 can no longer represent every integer.
        let width = 8_388_614;
        let image = Image::<f32, 1>::from_size_val(ImageSize { width, height: 1 }, 1.0)?;

        let output = DistanceTransformExecutor::new().execute(&image)?;

        let bad: Vec<usize> = (0..width)
            .filter(|&x| output.as_slice()[x] != 0.0)
            .collect();
        assert!(
            bad.is_empty(),
            "{} foreground pixels have a non-zero distance (first x = {:?})",
            bad.len(),
            bad.first()
        );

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
