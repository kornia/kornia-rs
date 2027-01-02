use kornia_image::ImageError;

/// Most entries a kernel can hold: the size limit of its `Vec<u8>`.
const MAX_KERNEL_LEN: usize = isize::MAX as usize;

/// Shapes of morphological `Kernels`.
///
/// Defines the geometry of the kernel used in morphological operations.
/// All kernels are centered at their geometric center.
#[derive(Debug, Clone)]
pub enum KernelShape {
    /// A rectangular box structuring element.
    ///
    /// All pixels within the box are included in the morphological operation.
    Box {
        /// `size` - The side length of the square kernel (size x size).
        size: usize,
    },

    /// A cross (plus) shaped structuring element.
    ///
    /// Only pixels along the horizontal and vertical center lines are included,
    /// forming a plus/cross pattern.
    Cross {
        /// `size` - The side length of the square cross kernel (size x size).
        size: usize,
    },

    /// An ellipse (or circle) shaped structuring element.
    ///
    /// Each row holds one run of ones centred on the kernel anchor (see
    /// [`ellipse_kernel`]).
    Ellipse {
        /// * `width` - The width of the ellipse.
        width: usize,
        /// * `height` - The height of the ellipse.
        height: usize,
    },
}

/// A morphological structuring element.
///
/// The kernel defines the neighborhood structure used in morphological operations
/// (dilate, erode, open, close). It stores a binary mask where 1 indicates pixels
/// included in the operation and 0 indicates excluded pixels.
///
/// # Arguments
///
/// * `data` - A flat vector containing the kernel values (0 or 1).
/// * `width` - The width of the kernel in pixels.
/// * `height` - The height of the kernel in pixels.
///
/// # Example
///
/// ```rust
/// use kornia_imgproc::morphology::{Kernel, KernelShape};
///
/// // Create a 3x3 box kernel
/// let kernel = Kernel::new(KernelShape::Box { size: 3 });
/// assert_eq!(kernel.width(), 3);
/// assert_eq!(kernel.height(), 3);
/// assert_eq!(kernel.pad(), (1, 1));
/// ```
pub struct Kernel {
    data: Vec<u8>,
    width: usize,
    height: usize,
}

impl Kernel {
    /// Create a morphological kernel from a shape, refusing one with a zero
    /// side.
    ///
    /// Prefer this over [`Kernel::new`] when the size is an input, not a
    /// constant.
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape of the kernel (Box, Cross, or Ellipse).
    ///
    /// # Returns
    ///
    /// A [`Kernel`] with at least one active entry.
    ///
    /// # Errors
    ///
    /// [`ImageError::InvalidKernelLength`] with the width and height if a side
    /// is 0 or if `width * height` exceeds `isize::MAX`.
    ///
    /// A size within that limit can still be too large to allocate, which
    /// aborts the process instead of returning an error. Bound an untrusted
    /// size before calling this.
    ///
    /// # Example
    ///
    /// ```rust
    /// use kornia_imgproc::morphology::{Kernel, KernelShape};
    ///
    /// let kernel = Kernel::try_new(KernelShape::Cross { size: 3 })?;
    /// assert_eq!(kernel.data(), &[0, 1, 0, 1, 1, 1, 0, 1, 0]);
    /// assert!(Kernel::try_new(KernelShape::Cross { size: 0 }).is_err());
    /// # Ok::<(), kornia_image::ImageError>(())
    /// ```
    pub fn try_new(shape: KernelShape) -> Result<Self, ImageError> {
        let (width, height) = match shape {
            KernelShape::Box { size } | KernelShape::Cross { size } => (size, size),
            KernelShape::Ellipse { width, height } => (width, height),
        };
        match width.checked_mul(height) {
            Some(1..=MAX_KERNEL_LEN) => Ok(Self::new(shape)),
            _ => Err(ImageError::InvalidKernelLength(width, height)),
        }
    }

    /// Create a morphological kernel from a shape.
    ///
    /// A zero side gives an empty kernel, which the morphological operations
    /// refuse; [`Kernel::try_new`] reports it here instead.
    ///
    /// # Arguments
    ///
    /// * `shape` - The shape of the kernel (Box, Cross, or Ellipse).
    ///
    /// # Returns
    ///
    /// A [`Kernel`] struct with the appropriate data.
    pub fn new(shape: KernelShape) -> Self {
        match shape {
            KernelShape::Box { size } => box_kernel(size),
            KernelShape::Cross { size } => cross_kernel(size),
            KernelShape::Ellipse { width, height } => ellipse_kernel(width, height),
        }
    }

    /// Get a reference to the kernel data.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Get the width of the kernel.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Get the height of the kernel.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Get the padding for the kernel (offset from center).
    pub fn pad(&self) -> (usize, usize) {
        (self.height / 2, self.width / 2)
    }

    /// Refuses a kernel with no active entry: the minimum or maximum over an
    /// empty neighborhood is undefined, so there is no correct output to write.
    pub(super) fn check_not_empty(&self) -> Result<(), ImageError> {
        if self.data.contains(&1) {
            Ok(())
        } else {
            Err(ImageError::InvalidKernelLength(self.width, self.height))
        }
    }
}

/// Create a box structuring element.
///
/// # Arguments
///
/// * `size` - The size of the kernel (size x size).
///
/// # Returns
///
/// A [`Kernel`] filled with 1s. If `size` is 0, the kernel is empty.
pub fn box_kernel(size: usize) -> Kernel {
    let data = vec![1u8; size * size];
    Kernel {
        data,
        width: size,
        height: size,
    }
}

/// Create a cross structuring element.
///
/// # Arguments
///
/// * `size` - The size of the kernel (size x size).
///
/// # Returns
///
/// A [`Kernel`] with 1s along the horizontal and vertical center lines. If
/// `size` is 0, the kernel is empty.
pub fn cross_kernel(size: usize) -> Kernel {
    let mut data = vec![0u8; size * size];
    let mid = size / 2;

    // fill horizontal line
    for j in 0..size {
        data[mid * size + j] = 1;
    }

    // fill vertical line
    for i in 0..size {
        data[i * size + mid] = 1;
    }

    Kernel {
        data,
        width: size,
        height: size,
    }
}

/// Create an ellipse structuring element.
///
/// Each row `i` is filled with one run of ones centred on the anchor column
/// `width / 2`. Its half-length is `round(c * sqrt(1 - (dy / r)^2))`, with
/// `r = height / 2`, `c = width / 2`, `dy = i - r` and halves rounded to even.
/// The centre is the same `(height / 2, width / 2)` anchor that
/// [`Kernel::pad`] uses. Odd sizes are symmetric about it, so dilate and erode
/// do not shift the image. Even sizes cannot be: an even height puts one more
/// row above the anchor than below it, and an even width one more column left
/// of it than right of it, except in a one-row kernel, which is the anchor
/// cell alone.
///
/// # Arguments
///
/// * `width` - The width of the ellipse.
/// * `height` - The height of the ellipse.
///
/// # Returns
///
/// A [`Kernel`] with 1s inside the ellipse. If `width` or `height` is 0, the
/// kernel is empty.
pub fn ellipse_kernel(width: usize, height: usize) -> Kernel {
    let mut data = vec![0u8; width * height];
    if width == 0 || height == 0 {
        return Kernel {
            data,
            width,
            height,
        };
    }

    // Anchor column and vertical radius (integer division).
    let c = width / 2;
    let r = (height / 2) as f64;
    // A 1-row kernel has r = 0; 1/r^2 is taken as 0, which leaves one centre cell.
    let inv_r2 = if r > 0.0 { 1.0 / (r * r) } else { 0.0 };

    for (i, row) in data.chunks_exact_mut(width).enumerate() {
        let dy = i as f64 - r;
        // |dy| <= r for every row, so the square root is real and dx is in 0..=c.
        // Halves round to even.
        let dx = (c as f64 * ((r * r - dy * dy) * inv_r2).sqrt()).round_ties_even() as usize;
        let start = c.saturating_sub(dx);
        let end = (c + dx + 1).min(width);
        row[start..end].fill(1);
    }

    Kernel {
        data,
        width,
        height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::morphology::{dilate, erode};
    use crate::padding::PaddingMode;
    use kornia_image::Image;

    fn shapes(width: usize, height: usize) -> [KernelShape; 3] {
        [
            KernelShape::Box { size: width },
            KernelShape::Cross { size: width },
            KernelShape::Ellipse { width, height },
        ]
    }

    #[test]
    fn try_new_matches_new() -> Result<(), ImageError> {
        for side in 1..=6 {
            for shape in shapes(side, 7 - side) {
                let kernel = Kernel::try_new(shape.clone())?;
                let expected = Kernel::new(shape.clone());
                assert_eq!(kernel.data(), expected.data(), "{shape:?}");
                assert_eq!(
                    (kernel.width(), kernel.height()),
                    (expected.width(), expected.height()),
                    "{shape:?}"
                );
                // No active entry would make `dilate` refuse a kernel that
                // `try_new` accepted.
                assert!(kernel.check_not_empty().is_ok(), "{shape:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn ellipse_1x1_is_identity() -> Result<(), ImageError> {
        let kernel = Kernel::try_new(KernelShape::Ellipse {
            width: 1,
            height: 1,
        })?;
        assert_eq!(kernel.data(), &[1]);
        let src = Image::<u8, 1>::new([3, 2].into(), vec![5, 0, 255, 9, 200, 1])?;
        for op in [dilate, erode] {
            let mut dst = Image::<u8, 1>::from_size_val([3, 2].into(), 7)?;
            op(&src, &mut dst, &kernel, PaddingMode::Constant, [100])?;
            assert_eq!(dst.as_slice(), src.as_slice());
        }
        Ok(())
    }

    #[test]
    fn try_new_refuses_zero_sides_and_overflow() {
        let half_bits = 1 << (usize::BITS / 2);
        // Wraps to 0, wraps to a small count, and fits `usize` but not a `Vec`.
        let too_long = [half_bits, usize::MAX, half_bits - 1];
        let sides = too_long.into_iter().chain([0]).map(|side| (side, side));
        for (width, height) in sides {
            for shape in shapes(width, height) {
                let result = Kernel::try_new(shape.clone());
                assert!(
                    matches!(&result, Err(ImageError::InvalidKernelLength(w, h)) if (*w, *h) == (width, height)),
                    "{shape:?}"
                );
            }
        }
        for (width, height) in [(0, 5), (5, 0), (2, usize::MAX)] {
            let result = Kernel::try_new(KernelShape::Ellipse { width, height });
            assert!(
                matches!(&result, Err(ImageError::InvalidKernelLength(w, h)) if (*w, *h) == (width, height)),
                "ellipse {width}x{height}"
            );
        }
    }

    /// A constructor gives a kernel with sides but no active entry only if
    /// `width * height` wraps (overflow checks off); the ops must refuse any
    /// such kernel.
    #[test]
    fn all_zero_kernel_is_refused() -> Result<(), ImageError> {
        let kernel = Kernel {
            data: vec![0; 9],
            width: 3,
            height: 3,
        };
        let src = Image::<u8, 1>::from_size_val([4, 4].into(), 200)?;
        let mut dst = Image::<u8, 1>::from_size_val([4, 4].into(), 7)?;
        for op in [dilate, erode] {
            let result = op(&src, &mut dst, &kernel, PaddingMode::Replicate, [0]);
            assert!(matches!(result, Err(ImageError::InvalidKernelLength(3, 3))));
            assert!(dst.as_slice().iter().all(|&v| v == 7));
        }
        Ok(())
    }
}
