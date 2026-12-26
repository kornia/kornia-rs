`kornia-imgproc` now handles empty images in `spatial_padding` without panicking
or hanging. A correctly sized empty destination succeeds in every mode. For an
empty source and nonempty destination, constant padding fills the output and
other modes return an error without changing it.
