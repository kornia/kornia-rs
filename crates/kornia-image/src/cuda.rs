//! CUDA device-memory integration for [`Image`].
//!
//! This module is enabled by the `cudarc` feature flag. It provides
//! [`Image::to_cuda`], which uploads a host-backed image to a new
//! device-resident [`Image`] via a host-to-device copy.
//!
//! # Example
//!
//! ```no_run
//! # #[cfg(feature = "cuda")]
//! # {
//! use kornia_image::color_spaces::Rgb8;
//! use cudarc::driver::CudaContext;
//! use std::sync::Arc;
//!
//! let rgb = Rgb8::from_size_val(
//!     kornia_image::ImageSize { width: 2, height: 2 },
//!     0u8,
//! ).unwrap();
//!
//! let ctx = CudaContext::new(0).unwrap();
//! let stream = ctx.default_stream();
//! // Typed device-resident image (stays Rgb8):
//! let dev = rgb.to_cuda(&stream).unwrap();
//! let _back = dev.to_host(&stream).unwrap();
//! # }
//! ```

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, ValidAsZeroBits};

use crate::error::ImageError;
use crate::image::{Image, ImageSize};

impl<T, const C: usize> Image<T, C>
where
    T: DeviceRepr + ValidAsZeroBits + Clone + Default + 'static,
{
    /// Upload this image to a new **device-resident `Image`** (H2D copy) on
    /// `stream`.
    ///
    /// The entire contiguous `H × W × C` byte buffer is copied host→device in a
    /// single `clone_htod` call. The result keeps the `Image<T, C>` type (backed
    /// by a typed `CudaResource<T>`, so `as_cudaslice::<T>()` / `cuda_stream()`
    /// work on it), so device images flow through the same typed APIs as host
    /// ones (e.g. residency-aware color conversion). To get the underlying
    /// device `Tensor` instead, use `image.0.to_cuda(stream)`.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on CUDA failure.
    pub fn to_cuda(&self, stream: &Arc<CudaStream>) -> Result<Image<T, C>, ImageError> {
        let dev = self
            .0
            .to_cuda(stream)
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(dev)
    }

    /// Upload this host image into a new **unified-memory** image (H2D memcpy
    /// into a `cudaMallocManaged` buffer). Mirrors [`Self::to_cuda`] for the
    /// unified memory domain; the result is accessible from both the CPU and
    /// any GPU kernel on `stream` without a second explicit copy. The call waits
    /// for the copy and for all work queued on `stream`. See
    /// [`kornia_tensor::zeros_cuda_unified`] for when the CPU may access it.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on allocation or copy failure.
    pub fn to_cuda_unified(&self, stream: &Arc<CudaStream>) -> Result<Image<T, C>, ImageError> {
        let dev = self
            .0
            .to_cuda_unified(stream)
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(dev)
    }

    /// Allocate a zero-initialised **device-resident `Image`** of `size` on `stream`.
    ///
    /// The backing storage is a typed `CudaResource<T>` (allocated via
    /// [`kornia_tensor::zeros_cuda`]), so `as_cudaslice::<T>()` and
    /// `cuda_stream()` work on the result. Device images intended for
    /// kernel dispatch must be created through this or
    /// [`to_cuda`](Self::to_cuda) — the raw `CudaAllocator` path
    /// stores untyped `CudaResource<u8>` and will not downcast for `T ≠ u8`.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on CUDA allocation failure.
    pub fn zeros_cuda(
        size: ImageSize,
        stream: &Arc<CudaStream>,
    ) -> Result<Image<T, C>, ImageError> {
        let dev = kornia_tensor::zeros_cuda::<T, 3>([size.height, size.width, C], stream)
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(dev)
    }

    /// Allocate an **uninitialized** device-resident image — [`Self::zeros_cuda`]
    /// without the zeroing memset. The fast path for a destination a kernel will
    /// fully overwrite (e.g. a color conversion that writes every output pixel).
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on CUDA allocation failure.
    ///
    /// # Safety
    ///
    /// The image's device memory is uninitialized; the caller MUST fully write
    /// every pixel before any read. See [`kornia_tensor::uninit_cuda`].
    pub unsafe fn uninit_cuda(
        size: ImageSize,
        stream: &Arc<CudaStream>,
    ) -> Result<Image<T, C>, ImageError> {
        // SAFETY: forwarded to the caller — the returned image must be fully
        // written before it is read.
        let dev =
            unsafe { kornia_tensor::uninit_cuda::<T, 3>([size.height, size.width, C], stream) }
                .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(dev)
    }

    /// Allocate a zero-initialised host `Image` in **page-locked (pinned)**
    /// memory — an ordinary host image for every CPU path, but H2D/D2H copies
    /// against it are direct DMA. Allocate once and reuse (`cuMemHostAlloc`
    /// page-locks and is too expensive for a frame loop).
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on allocation failure.
    pub fn zeros_pinned(
        size: ImageSize,
        ctx: &Arc<cudarc::driver::CudaContext>,
    ) -> Result<Image<T, C>, ImageError> {
        let t = kornia_tensor::zeros_pinned::<T, 3>([size.height, size.width, C], ctx)
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(t)
    }

    /// Allocate a zero-initialized **unified-memory** image (host + device
    /// accessible without explicit copies, e.g. for Jetson or fine-grained UVM
    /// workflows).
    ///
    /// Mirrors [`Self::zeros_cuda`] / [`Self::zeros_pinned`] for the unified
    /// memory domain, and takes the same `stream` argument as `zeros_cuda`: the
    /// image carries it so residency dispatch can route the image to a CUDA
    /// kernel without an explicit upload. The call waits for all work queued on
    /// `stream`. See [`kornia_tensor::zeros_cuda_unified`] for when the CPU may
    /// access it.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on allocation failure.
    pub fn zeros_cuda_unified(
        size: ImageSize,
        stream: &Arc<CudaStream>,
    ) -> Result<Image<T, C>, ImageError> {
        let t = kornia_tensor::zeros_cuda_unified::<T, 3>([size.height, size.width, C], stream)
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(t)
    }

    /// Copy this device-resident image back to a new, owned host image using
    /// the image's **own carried stream** (no stream parameter to get wrong).
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on CUDA failure or if the image is not
    /// device-backed.
    pub fn to_host_owned(&self) -> Result<Image<T, C>, ImageError> {
        let host = self
            .0
            .to_host_owned()
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(host)
    }

    /// D2H-copy this device-resident image directly into a caller-provided host
    /// slice (its own carried stream, synchronized before returning) — avoiding
    /// the extra allocation + copy that [`Self::to_host_image`] performs when the
    /// caller already owns the destination buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on CUDA failure, a `dst`-length mismatch, or
    /// if the image is not device-backed.
    pub fn to_host_into(&self, dst: &mut [T]) -> Result<(), ImageError> {
        self.0
            .to_host_into(dst)
            .map_err(|e| ImageError::Cuda(e.to_string()))
    }

    /// Copy this device-resident image back to a new host-backed `Image` (D2H).
    ///
    /// Synchronizes `stream` before returning so the host data is valid.
    ///
    /// # Errors
    ///
    /// Returns [`ImageError::Cuda`] on CUDA failure or if the image is not
    /// device-backed by a typed `CudaResource<T>`.
    pub fn to_host_image(&self, stream: &Arc<CudaStream>) -> Result<Image<T, C>, ImageError> {
        let host = self
            .0
            .to_host(stream)
            .map_err(|e| ImageError::Cuda(e.to_string()))?;
        Image::try_from(host)
    }

    /// Borrow the underlying device `CudaSlice<T>` for this image.
    ///
    /// Returns `None` if the image is not backed by a typed `CudaResource<T>`.
    /// Delegates to [`kornia_tensor::Tensor::as_cudaslice`].
    pub fn as_cudaslice(&self) -> Option<&CudaSlice<T>> {
        self.0.as_cudaslice()
    }

    /// Mutably borrow the underlying device `CudaSlice<T>` for this image.
    ///
    /// Returns `None` if the image is not backed by a typed `CudaResource<T>`.
    /// Delegates to [`kornia_tensor::Tensor::as_cudaslice_mut`].
    pub fn as_cudaslice_mut(&mut self) -> Option<&mut CudaSlice<T>> {
        self.0.as_cudaslice_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    /// A zero width or height gives a zero-element device tensor. Its storage
    /// pointer must still be non-null, as `NonNull` requires (#1390).
    #[test]
    fn zeros_cuda_with_zero_width_or_height() -> Result<(), Box<dyn std::error::Error>> {
        let stream = CudaContext::new(0)?.default_stream();
        for size in [
            ImageSize {
                width: 0,
                height: 4,
            },
            ImageSize {
                width: 4,
                height: 0,
            },
        ] {
            let image = Image::<f32, 3>::zeros_cuda(size, &stream)?;
            assert!(!image.0.as_ptr().is_null());
            assert_eq!(image.size(), size);
            assert_eq!(image.to_host_owned()?.size(), size);
        }
        Ok(())
    }
}
