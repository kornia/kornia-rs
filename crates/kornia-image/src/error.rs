use alloc::string::String;

/// An error type for the image module.
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum ImageError {
    /// Error when the pixels type are not compatible.
    #[error("Incompatible pixel types")]
    IncompatiblePixelTypes,

    /// Error when the image size is not initialized.
    #[error("Image data is not initialized")]
    ImageDataNotInitialized,

    /// Error when the image data is not contiguous.
    #[error("Image data is not contiguous")]
    ImageDataNotContiguous,

    /// Error when the image shape is not valid.
    #[error(transparent)]
    InvalidImageShape(#[from] kornia_tensor::TensorError),

    /// Error when the image size is not valid.
    #[error("Invalid image size ({0}, {1}) mismatch ({2}, {3})")]
    InvalidImageSize(usize, usize, usize, usize),

    /// Error when channel and shape are not valid.
    #[error("Data length ({0}) does not match the image size ({1})")]
    InvalidChannelShape(usize, usize),

    /// Error when the cast operation fails.
    #[error("Failed to cast image data")]
    CastError,

    /// Error when the channel index is out of bounds.
    #[error("Channel index {0} is out of bounds {1}")]
    ChannelIndexOutOfBounds(usize, usize),

    /// Error when pixel index is out of bounds.
    #[error("Pixel coordinate ({0}, {1}) is out of bounds ({2}, {3})")]
    PixelIndexOutOfBounds(usize, usize, usize, usize),

    /// Error when the number of bins is invalid.
    #[error("Invalid number of bins {0}")]
    InvalidHistogramBins(usize),

    /// Error when the cannot compute the determinant.
    #[error("Cannot compute the determinant: matrix is singular")]
    CannotComputeDeterminant,

    /// Error when the kernel length is invalid.
    #[error("Invalid kernel length {0} and {1}")]
    InvalidKernelLength(usize, usize),

    /// Error when the sigma value is invalid.
    #[error("Invalid sigma values {0} and {1}")]
    InvalidSigmaValue(f32, f32),

    /// A threshold argument is NaN or negative.
    #[error("invalid threshold `{name}` = {value}: must be non-negative and not NaN")]
    InvalidThreshold {
        /// Name of the offending argument.
        name: &'static str,
        /// The value that was passed.
        value: f32,
    },

    /// Error when the channel count is unsupported.
    #[error("Unsupported channel count {0}")]
    UnsupportedChannelCount(usize),

    /// Error when interpolation mode is unsupported.
    #[error("Unsupported interpolation mode: {0:?}")]
    UnsupportedInterpolation(crate::image::InterpolationMode),

    /// No direct kernel exists for this color-space pair.
    #[error("no direct {from:?}->{to:?} color conversion; convert via Rgb")]
    UnsupportedColorConversion {
        /// The source color space.
        from: crate::color_spaces::ColorSpace,
        /// The target color space.
        to: crate::color_spaces::ColorSpace,
    },

    /// A `DynImage` was tagged with a color space that does not match the
    /// expected space when recovering a typed wrapper.
    #[error("cannot recover DynImage tagged {got:?} as {expected:?}")]
    ColorSpaceMismatch {
        /// The color space the caller expected.
        expected: crate::color_spaces::ColorSpace,
        /// The color space the `DynImage` was actually tagged with.
        got: crate::color_spaces::ColorSpace,
    },

    /// The operation is not supported on device memory.
    ///
    /// Copy the buffer to host first before attempting this operation.
    #[error("operation not supported on device memory; copy to host first")]
    UnsupportedDevice,

    /// The destination image borrows read-only memory, so the operation cannot write it.
    #[error("destination image is read-only; clone it to get a writable image")]
    ReadOnlyDestination,

    /// Source and destination images have different memory residency
    /// (one host, one device). Operations require both operands on the same
    /// side; there is no implicit transfer.
    #[error("source and destination have different residency (host vs device)")]
    MixedResidency,

    /// A CUDA driver / kernel error occurred while executing a device operation.
    #[error("CUDA error: {0}")]
    Cuda(String),

    /// A Metal device, queue, buffer, or kernel error occurred while executing a device operation.
    #[error("Metal error: {0}")]
    Metal(String),

    /// A device-only entry point received a host-resident image. A caller ROUTING bug,
    /// deliberately distinct from [`ImageError::Cuda`] (genuine driver / nvrtc failures):
    /// a demote-to-CPU policy must be able to tell "CUDA broke" from "you handed the
    /// device path a host frame", or the fallback silently masks the routing bug.
    #[error(
        "expected a device-resident image (upload with `to_cuda`, or allocate with \
         `zeros_cuda`)"
    )]
    HostResident,

    /// Source and destination device images live on different CUDA devices.
    /// (Different streams on the same device are supported — the dispatch
    /// layer orders them with event fences.)
    #[error(
        "source and destination device images are on different CUDA devices; \
         move both to one device"
    )]
    DeviceMismatch,

    /// The pixel format (dtype) of the buffer does not match what was expected.
    #[error("pixel format mismatch: expected {expected:?}, got {got:?}")]
    DtypeMismatch {
        /// The pixel format the caller expected.
        expected: crate::image::PixelFormat,
        /// The pixel format the buffer was actually tagged with.
        got: crate::image::PixelFormat,
    },

    /// A radius is larger than an operation supports for the image size.
    #[error("radius {radius} exceeds the supported maximum {max} for this image")]
    RadiusTooLarge {
        /// The requested radius.
        radius: usize,
        /// The largest radius the operation supports.
        max: usize,
    },

    /// A DLPack tensor had an invalid or unsupported shape (e.g. ndim != 3, non-positive dim).
    #[cfg(feature = "dlpack")]
    #[error("dlpack shape error: {0}")]
    DlpackShapeError(String),
}

#[cfg(test)]
mod tests {
    use super::ImageError;

    #[test]
    fn metal_error_display() {
        assert_eq!(
            ImageError::Metal("oom".into()).to_string(),
            "Metal error: oom"
        );
    }
}
