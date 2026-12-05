`normalize_min_max` no longer fills the output with NaN when every pixel of the input has the same value: the output is set to `min`, as OpenCV `cv2.normalize` with `NORM_MINMAX` does.
