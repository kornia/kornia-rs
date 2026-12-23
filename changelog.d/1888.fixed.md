`VideoWriter::write` now lays RGB and GRAY8 frames out at GStreamer's row stride. Frames
whose width is not a multiple of 4 were pushed with tightly packed rows, while GStreamer reads
rows padded to 4 bytes: `videoconvert` dropped every such frame with a warning, so a
`VideoWriter::new` file at, e.g., 854x480 ended up without them, and raw pipelines stored
sheared pictures. A frame of another size than the writer's now returns
`StreamCaptureError::InvalidImageFormat` instead of being pushed.
