The low-level CUDA launcher for RGB8 sepia now returns an error for a zero
pixel count. Callers should skip the launch when the count is zero. The
image-level sepia function continues to accept matching empty CUDA images.
