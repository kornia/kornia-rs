`bilateral_filter` now returns `ImageError::InvalidSigmaValue` and leaves the output image untouched when either sigma is NaN.
