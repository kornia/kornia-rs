`gaussian_blur` on `f32` images now leaves a one-tap axis unchanged when sigma
is zero. `gaussian_kernel_1d(1, 0.0)` now returns `[1.0]` instead of `[NaN]`.
