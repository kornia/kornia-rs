`meshgrid_from_fn` and `StereoRectifier::from_calib` now return errors when a map
cannot be allocated. Python's `StereoRectifier` raises `MemoryError` in this case.
Stereo rectification also keeps the mean of very large finite focal lengths finite.
