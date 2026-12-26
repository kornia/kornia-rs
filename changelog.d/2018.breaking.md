With the `cuda` feature, `kornia_imgproc::flip::horizontal_flip` treats images in unified memory like device images, as `resize` does; it used to flip them on the CPU.

- `u8` images with 1, 3 or 4 channels are flipped on the GPU, and the call returns before the GPU is done. Call `CudaContext::synchronize` before the CPU reads the result or reuses `src`.
- Other pixel types return `ImageError::UnsupportedDevice`, other channel counts `ImageError::UnsupportedChannelCount`, and a unified `u8` image paired with a host image `ImageError::MixedResidency`. Copy the images to the host first to flip them on the CPU.
