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
    /// Matches OpenCV's `MORPH_ELLIPSE`: each row holds one run of ones
    /// centred on the kernel anchor (see [`ellipse_kernel`]).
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
    /// Create a morphological kernel from a shape.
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
}

/// Create a box structuring element.
///
/// # Arguments
///
/// * `size` - The size of the kernel (size x size).
///
/// # Returns
///
/// A [`Kernel`] filled with 1s.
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
/// A [`Kernel`] with 1s along the horizontal and vertical center lines.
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
/// Matches OpenCV's `getStructuringElement(MORPH_ELLIPSE, (width, height))`
/// cell for cell. Each row `i` is filled with one run of ones centred on the
/// anchor column `width / 2`. Its half-length is
/// `round(c * sqrt(1 - (dy / r)^2))`, with `r = height / 2`,
/// `c = width / 2` and `dy = i - r`. The centre is the same
/// `(height / 2, width / 2)` anchor that [`Kernel::pad`] uses. Odd sizes are
/// symmetric about it, so dilate and erode do not shift the image. Even sizes
/// cannot be, as in OpenCV: an even height puts one more row above the anchor
/// than below it, and an even width one more column left of it than right of
/// it, except in a one-row kernel, which is the anchor cell alone.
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

    // Anchor column and vertical radius (integer division, as in OpenCV).
    let c = width / 2;
    let r = (height / 2) as f64;
    // A 1-row kernel has r = 0; OpenCV uses 0 here, which leaves one centre cell.
    let inv_r2 = if r > 0.0 { 1.0 / (r * r) } else { 0.0 };

    for (i, row) in data.chunks_exact_mut(width).enumerate() {
        let dy = i as f64 - r;
        // |dy| <= r for every row, so the square root is real and dx is in 0..=c.
        // OpenCV's cvRound rounds halves to even.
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
