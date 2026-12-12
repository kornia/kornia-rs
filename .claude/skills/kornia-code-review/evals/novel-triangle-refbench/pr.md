Title: feat(imgproc): add triangle threshold

Fixes #9995 (issue text: "Implement the triangle automatic threshold (OpenCV THRESH_TRIANGLE) for u8 grayscale images (see TODO in threshold.rs).")

Adds `threshold_triangle`, which builds the histogram with `compute_histogram`, picks the triangle threshold the way OpenCV's `getThreshVal_Triangle_8u` does (one-bin tail widening, mirrored when the long tail is left of the peak, final `thresh - 1`), and applies `threshold_binary`. Returns the threshold.

Tests: `triangle_matches_opencv` pins thresholds generated with OpenCV 4.8.0 (`cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)`) on three fixtures: peak left, peak right (the mirrored branch) and a skewed ramp. It also checks every output pixel. `triangle_constant_image` covers a one-bin histogram. A doctest covers the public example.

```text
$ cargo test -p kornia-imgproc --lib triangle
2 passed
$ cargo test -p kornia-imgproc --doc threshold_triangle
1 passed
```

Bench: new `triangle` group in `bench_threshold` (`--features opencv_bench`), 640x480 and 1920x1080, `RAYON_NUM_THREADS=1`, Jetson Orin.

```text
triangle/kornia/640x480     time: [865.64 µs 869.69 µs 873.72 µs]
triangle/kornia/1920x1080   time: [5.6797 ms 5.6857 ms 5.6918 ms]
```

AI disclosure:
- Agent + version: Claude Code 2.1
- Model: claude-sonnet-5-5
- Effort level: medium
- Skills applied: kornia-coding-style, kornia-api-flavor, kornia-code-review
- Human vs AI part: human wrote the issue and reviewed the diff; agent wrote the code, tests and bench

## Self-review
```text
Verdict: approve
§0 — no finding — one concern, matches #9995 — [measured]
§0b — no finding — histogram via compute_histogram, binary pass via threshold_binary, reference (Zack et al. 1977, OpenCV THRESH_TRIANGLE) named in the rustdoc — [measured]
§3 — no finding — new op, new bench group in bench_threshold — [measured]
§4 — no finding — thresholds pinned from OpenCV 4.8.0, mirrored branch and one-bin histogram covered — [measured]
Reuse searches:
  $ rg -n 'pub fn compute_histogram|pub fn threshold_binary<' crates/kornia-imgproc/src
  crates/kornia-imgproc/src/histogram.rs:43:pub fn compute_histogram(
  crates/kornia-imgproc/src/threshold.rs:488:pub fn threshold_binary<T, const C: usize>(
  Both are used.
Skill gaps: none
```
