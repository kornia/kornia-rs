`scharr` on host `f32` images returns `ImageError::InvalidImageSize` when `src` and `dst` differ in size, instead of writing into `dst` anyway.
