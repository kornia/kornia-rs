The optional `kornia-imgproc` `metal` feature dispatches `gray_from_rgb` on
Metal-backed `u8` images to a Metal kernel with the same Q14 rounding as the CPU.
