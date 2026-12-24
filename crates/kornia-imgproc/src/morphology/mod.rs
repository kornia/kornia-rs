//! Morphological operations
//!
//! This module provides morphological operations for image processing.

/// Morphological kernels
pub mod kernels;
pub use kernels::*;

/// Box-kernel `u8` fast path of `dilate` and `erode`.
mod box_u8;

/// Morphological operations
mod ops;
pub use ops::*;

/// Label-boundary erosion
mod label_boundaries;
pub use label_boundaries::{erode_label_boundaries, LabelPixel};

#[cfg(feature = "cuda")]
mod cuda;
