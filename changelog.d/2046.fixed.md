`morphology::dilate` and `morphology::erode` now return `ImageError::Cuda` for CUDA images with more than 4 channels. They panicked before.
