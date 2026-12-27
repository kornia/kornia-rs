//! Filter operations
//!
//! With `cuda`, [`separable_filter`] runs arbitrary horizontal and vertical
//! taps on `f32` images already in device or unified memory.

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

/// Bilateral filter (see module docs).
pub mod bilateral;
pub use bilateral::bilateral_filter;

/// Median blur.
pub mod median;
pub use median::{median_blur, MedianBlur};

/// Exact box sum and box mean.
pub(crate) mod box_sum;
pub use box_sum::{box_mean_u8, box_sum_u8};

/// Integral image (Summed Area Table).
pub mod integral;
pub use integral::{integral_image_f32, integral_image_u8};

/// Laplacian filter.
pub mod laplacian;
pub use laplacian::laplacian_u8;

/// Fused gradient magnitude of a separable kernel pair.
mod gradient_magnitude;

/// Separable Scharr derivatives.
mod scharr;
pub use scharr::scharr_spatial_gradient_separable_f32;
