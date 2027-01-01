#![deny(missing_docs)]
#![doc = env!("CARGO_PKG_DESCRIPTION")]
//!
//! # Features
//!
//! - `rayon` (default): data-parallel CPU kernels on the rayon pool. Without
//!   it every CPU kernel runs on the calling thread, computes the same result,
//!   and rayon leaves the dependency tree. With `cuda`, device-resident images
//!   still run on the GPU.
//! - `metal` (Apple targets): run `color::gray_from_rgb` on Metal-backed `u8` images
//!   and bilinear `warp::warp_affine` on Metal-backed 3-channel `f32` images.
//!
//! # Image memory
//!
//! The CPU kernels need images in host-accessible memory and a writable destination. If
//! an image does not have this, a function that returns a `Result` gives one of these
//! errors, in addition to the errors in its own documentation:
//!
//! - [`ImageError::UnsupportedDevice`](kornia_image::ImageError::UnsupportedDevice): the
//!   function has no GPU kernel for an image in device memory, or the build does not
//!   have the GPU feature. Copy the image to the host first.
//! - [`ImageError::ReadOnlyDestination`](kornia_image::ImageError::ReadOnlyDestination):
//!   the destination borrows read-only memory, for example an Arrow buffer or a camera
//!   frame. Use [`Image::is_readonly`](kornia_image::Image::is_readonly) to find this
//!   before the call.
//!
//! This memory check accepts an image without pixels, because there is nothing to access.
//! A function can still reject such an image, or panic, for a different reason.
//! A module with its own error type wraps the `ImageError` or has an equivalent variant.
//!
//! A function that does not return a `Result` panics instead, and
//! [`interpolate_pixel`](interpolation::interpolate_pixel) also panics. The documentation
//! of these functions says so.

// New in Rust 1.98; moving to `as_chunks` is a separate change.
#![allow(clippy::chunks_exact_to_as_chunks)]

/// One-line residency arm: run `$body(stream)` on the device when the pair
/// is device-resident, else fall through to the CPU path below the call.
/// Defined at crate root (not inside the cfg-gated `cuda` module) so
/// non-CUDA builds can still see the macro — its expansion is what gates.
#[macro_export]
#[doc(hidden)]
macro_rules! __try_device {
    ($src:expr, $dst:expr, $body:expr) => {
        #[cfg(feature = "cuda")]
        if let $crate::cuda::dispatch::Residency::Device(exec) =
            $crate::cuda::dispatch::pair_residency($src, $dst)?
        {
            return exec.run($body);
        }
    };
}
/// One-line residency arm (see [`__try_device`]).
pub(crate) use crate::__try_device as try_device;

/// Dispatch a Metal pair and let host pairs continue to the CPU path.
#[macro_export]
#[doc(hidden)]
macro_rules! __try_metal {
    ($src:expr, $dst:expr, |$ctx:ident| $body:expr) => {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let $crate::metal::dispatch::Residency::Metal($ctx) =
            $crate::metal::dispatch::pair_residency($src, $dst)?
        {
            return $body;
        }
    };
}
pub(crate) use crate::__try_metal as try_metal;

#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub(crate) mod metal;

/// image undistortion module.
pub mod calibration;

/// Canny edge detection module.
pub mod canny;

/// contrast-limited adaptive histogram equalization (CLAHE) module.
pub mod clahe;

/// color transformations module.
pub mod color;

/// connected-component labeling module.
pub mod connected_components;

/// image basic operations module.
pub mod core;

/// image cropping module.
pub mod crop;

/// depth-image filtering: flying-pixel detection and removal.
pub mod depth;

/// image padding module.
pub mod padding;

// NOTE: not ready yet
// pub mod distance_transform;

/// utilities to draw on images.
pub mod draw;

/// image enhancement module.
pub mod enhance;

/// feature detection module.
pub mod features;

/// image filtering module.
pub mod filter;

/// image morphology module.
pub mod morphology;

/// image flipping module.
pub mod flip;

/// compute image histogram module.
pub mod histogram;
#[cfg(test)]
mod histogram_tests;

/// Hough transform for straight lines.
pub mod hough;

/// utilities for interpolation.
pub mod interpolation;

/// module containing parallelization utilities.
pub mod parallel;

/// runtime CPU feature probe shared by SIMD-dispatching kernels.
pub mod simd;

mod scratch;

#[cfg(test)]
mod host_check_tests;

/// image processing metrics module.
pub mod metrics;

/// operations to normalize images.
pub mod normalize;

/// utility functions for resizing images.
pub mod resize;

/// Image → model-input preprocessing (resize + pad + normalize to CHW f32).
///
/// CPU by default; the `cudarc` feature adds a fused GPU kernel path (build with
/// [`preprocess::PreprocessorBuilder::build_cuda`]). See [`preprocess::Preprocessor`].
pub mod preprocess;

/// operations to threshold images.
pub mod threshold;
#[cfg(test)]
mod threshold_tests;

/// image geometric transformations module.
pub mod warp;

/// Pyramid operations
pub mod pyramid;

/// distance transform
pub mod distance_transform;

/// optical flow module
pub mod optical_flow_pyr_lk;

#[cfg(test)]
pub(crate) mod test_fixtures;

/// contours
pub mod contours;

pub mod approx_poly_dp;

/// CUDA-accelerated image processing kernels (native NVRTC path).
///
/// Enabled by the `cuda` feature.
#[cfg(feature = "cuda")]
pub mod cuda;
