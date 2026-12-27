`kornia_imgproc::flip::vertical_flip` now needs a `'static` pixel type, as `horizontal_flip` does: generic code that calls it must add that bound to its own `T`. With the `cuda` feature, it also treats images in unified memory like device images, as `horizontal_flip` and `resize` do; it used to flip them on the CPU.

- `u8` images are flipped on the GPU, and the call returns before the GPU is done. Call `CudaContext::synchronize` before the CPU reads the result or reuses `src`.
- Other pixel types return `ImageError::UnsupportedDevice`, and a unified `u8` image paired with a host image `ImageError::MixedResidency`. Copy the images to the host first to flip them on the CPU.
