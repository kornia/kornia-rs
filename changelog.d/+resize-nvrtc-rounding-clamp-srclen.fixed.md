- CUDA `resize`'s nearest-neighbor kernel now rounds coordinates with
  `roundf` instead of `+ 0.5` then truncating, matching the CPU's `round()`
  exactly at source widths/heights at or beyond `2^23` (previously off by
  one pixel at that scale).
- CUDA `resize`'s bilinear kernel (and the fused bilinear+normalize kernel)
  now clamp the cast source index to `src_w - 1` / `src_h - 1` after the
  cast, not only before it, fixing a one-past-the-end read at source
  dimensions at or beyond `2^24`.
- Same-size CUDA `resize` calls (bilinear and nearest) now short-circuit to
  a device-to-device copy before any coordinate math, fixing both an
  out-of-bounds read at destination dimensions at or beyond `2^24` and a
  loss of bit-exactness (including of `-0.0`) at any size.
- All five CUDA `resize` launchers (bilinear, nearest, bilinear+normalize,
  bicubic, Lanczos) now validate `src`'s length against the requested size,
  not only `dst`'s.
