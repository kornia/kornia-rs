//! Shared Metal buffers for [`Image`] on macOS 15.0 or later (iOS 18.0 or later).
//!
//! Metal images report `MemoryDomain::Device { id: 0 }` to gate host access.
//! Calling `as_slice` or `as_slice_mut` panics even though the buffer is shared.
//! Use [`Image::metal_host_view`] or [`Image::metal_host_view_mut`] to wait for
//! pending work before borrowing pixels.
//!
//! A failed command permanently blocks host access to all images on that context,
//! including its clones. Create a new context with [`MetalContext::system_default`]
//! and re-upload the original host image with [`Image::to_metal`].
//!
//! # Example
//!
//! ```no_run
//! use kornia_image::{Image, ImageSize, metal::MetalContext};
//!
//! let ctx = MetalContext::system_default()?;
//! let size = ImageSize { width: 2, height: 1 };
//! let host = Image::<u8, 3>::new(size, vec![1, 2, 3, 4, 5, 6])?;
//! let device = host.to_metal(&ctx)?;
//! assert_eq!(device.metal_host_view()?, host.as_slice());
//! let copy = device.metal_to_host()?;
//! assert_eq!(copy.as_slice(), host.as_slice());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::{Image, ImageError, ImageSize};
use kornia_tensor::MetalError;
pub use kornia_tensor::{MetalContext, MetalElement};

/// Maps a tensor-level Metal error into [`ImageError`], preserving shape and layout errors.
fn metal_err(err: MetalError) -> ImageError {
    match err {
        MetalError::Tensor(te) => ImageError::InvalidImageShape(te),
        other => ImageError::Metal(other.to_string()),
    }
}

impl<T: MetalElement, const C: usize> Image<T, C> {
    /// Copies a contiguous host image into a new shared Metal buffer.
    ///
    /// # Arguments
    ///
    /// * `ctx` - Context that will own the new buffer.
    ///
    /// # Returns
    ///
    /// A Metal image with the same size and interleaved channel order.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidImageShape`] for overflow or invalid layout,
    /// [`ImageError::InvalidChannelShape`] for a channel mismatch, or
    /// [`ImageError::Metal`] if allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if the source buffer is inaccessible to the host.
    pub fn to_metal(&self, ctx: &MetalContext) -> Result<Image<T, C>, ImageError> {
        Image::try_from(self.0.to_metal(ctx).map_err(metal_err)?)
    }

    /// Allocates a zero-filled Metal image.
    ///
    /// # Arguments
    ///
    /// * `size` - Width and height in pixels. Either dimension may be zero.
    /// * `ctx` - Context that will own the new buffer.
    ///
    /// # Returns
    ///
    /// A contiguous Metal image with shape `[height, width, C]`.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::InvalidImageShape`] if the element or byte count
    /// overflows, or [`ImageError::Metal`] if allocation fails.
    pub fn zeros_metal(size: ImageSize, ctx: &MetalContext) -> Result<Image<T, C>, ImageError> {
        let shape = [size.height, size.width, C];
        Image::try_from(kornia_tensor::zeros_metal::<T, 3>(shape, ctx).map_err(metal_err)?)
    }

    /// Waits for pending work and copies the pixels to host memory.
    ///
    /// # Arguments
    ///
    /// * `self` - A contiguous Metal image.
    ///
    /// # Returns
    ///
    /// An independent host image with the same size and pixel values.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::metal_host_view`] errors and returns
    /// [`ImageError::InvalidChannelShape`] if the channel count differs from `C`.
    pub fn metal_to_host(&self) -> Result<Image<T, C>, ImageError> {
        Image::try_from(self.0.metal_to_host().map_err(metal_err)?)
    }

    /// Borrows the shared pixels without copying after pending work completes.
    ///
    /// # Arguments
    ///
    /// * `self` - A contiguous Metal image.
    ///
    /// # Returns
    ///
    /// A slice in row, column, channel order.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Metal`] for non-Metal storage or a failed command,
    /// or [`ImageError::InvalidImageShape`] for overflow or invalid layout.
    pub fn metal_host_view(&self) -> Result<&[T], ImageError> {
        self.0.metal_host_view().map_err(metal_err)
    }

    /// Exclusively borrows the shared pixels after pending work completes.
    ///
    /// # Arguments
    ///
    /// * `self` - A writable, contiguous Metal image.
    ///
    /// # Returns
    ///
    /// A mutable slice in row, column, channel order. Writes update the
    /// shared buffer directly.
    ///
    /// # Errors
    ///
    /// As for [`Self::metal_host_view`], plus [`ImageError::Metal`] for read-only storage.
    pub fn metal_host_view_mut(&mut self) -> Result<&mut [T], ImageError> {
        self.0.metal_host_view_mut().map_err(metal_err)
    }

    /// Looks up the buffer's context without waiting for pending work.
    ///
    /// # Arguments
    ///
    /// * `self` - An image on any backend.
    ///
    /// # Returns
    ///
    /// The owning context for a Metal buffer, or `None` for other storage.
    ///
    /// # Errors
    ///
    /// This lookup is infallible.
    pub fn metal_context(&self) -> Option<&MetalContext> {
        self.0.metal_context()
    }
}
