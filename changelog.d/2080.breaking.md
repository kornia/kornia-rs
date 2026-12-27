`kornia_imgproc::filter::separable_filter` now requires `T: 'static` for runtime pixel type selection. Generic callers should add `'static` to their pixel type bounds.

With the `cuda` feature, `f32` images in device or unified memory run on the GPU. Call `CudaContext::synchronize` before the CPU reads a unified `dst` or reuses a unified `src`. Other pixel types in unified memory now return `ImageError::UnsupportedDevice`. Mixed host and device pairs return `ImageError::MixedResidency`.
