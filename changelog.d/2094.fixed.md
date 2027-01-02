`morphology::dilate`, `erode`, `open` and `close` now return `ImageError::InvalidKernelLength` for an empty structuring element (a zero side) and leave `dst` unchanged, on the CPU and on CUDA. They returned `Ok(())` and filled `dst` with zeros before. `launch_morphology_u8_cuda` likewise refuses an empty tap list.

In Python, `imgproc.dilate` and `imgproc.erode` raise `ValueError` for a `size` with a zero side or with more entries than a kernel can hold (`isize::MAX`).
