//! Filter operations
//!
//! This module provides filter operations for image processing.

/// Filter kernels
pub mod kernels;

#[cfg(feature = "cuda")]
mod cuda;

/// Filter operations
mod ops;
pub use ops::*;

/// Separable filter operations
mod separable_filter;
pub use separable_filter::*;

/// Bilateral filter (byte-exact with cv2 without Intel IPP, bar rare isolated
/// pixels; see module docs).
pub mod bilateral;
pub use bilateral::bilateral_filter;

/// Median blur (cv2/VPI-byte-exact).
pub mod median;
pub use median::{median_blur, MedianBlur};

/// Integral image (Summed Area Table).
pub mod integral;
pub use integral::{integral_image_f32, integral_image_u8};

/// Laplacian filter.
pub mod laplacian;
pub use laplacian::laplacian_u8;

/// Separable Scharr derivatives.
mod scharr;
pub use scharr::scharr_spatial_gradient_separable_f32;
