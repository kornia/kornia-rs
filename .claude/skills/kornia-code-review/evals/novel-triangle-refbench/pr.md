Title: feat(imgproc): add triangle threshold

Fixes #9995 (issue text: "Implement the triangle automatic threshold (OpenCV THRESH_TRIANGLE) for u8 grayscale images (see TODO in threshold.rs).")

Adds `threshold_triangle`, which builds the histogram with `compute_histogram`, picks the triangle threshold the way OpenCV's `getThreshVal_Triangle_8u` does (one-bin tail widening, mirrored when the long tail is right of the peak, final `thresh - 1`), and applies `threshold_binary`. The size and device checks are those of `threshold_otsu`. Returns the threshold as an `i32`, as OpenCV does: -1 (all pixels set) and 256 (none set) are handled without a binary pass.

Changelog: `changelog.d/9994.added.md`. Bindings: not exposed in kornia-py or kornia-cpp; Rust only for now.

Tests: `triangle_matches_reference` pins thresholds generated with OpenCV 4.8.0 (`cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)`) on five fixtures: peak left (the mirrored branch: its long tail is on the right), peak right, a skewed ramp, three 0s with a peak at 1 (OpenCV returns -1), and a histogram falling from bin 0 to 255 (OpenCV returns 256). It also checks every output pixel. `triangle_constant_image` pins OpenCV's 41 on a one-bin histogram. The doctest pins OpenCV's threshold (12) on its four pixels; docs and code comments do not name OpenCV.

```text
$ cargo test -p kornia-imgproc --lib triangle
2 passed
$ cargo test -p kornia-imgproc --doc threshold_triangle
1 passed
```

Bench: new `triangle` group in `bench_threshold` (`--features opencv_bench`), 640x480 and 1920x1080, `RAYON_NUM_THREADS=1`, Jetson Orin.

```text
triangle/kornia/640x480     time: [274.09 µs 274.13 µs 274.17 µs]
triangle/kornia/1920x1080   time: [1.8184 ms 1.8204 ms 1.8231 ms]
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
§0b — no finding — histogram via compute_histogram, binary pass via threshold_binary, paper (Zack et al. 1977) named in the rustdoc, OpenCV THRESH_TRIANGLE named in this description — [measured]
§1 — no finding — the 256-bin histogram is on the stack and the output goes into the caller's dst; compute_histogram's own tables are on the stack too — [measured]
§2 — no finding — compute_histogram and threshold_binary keep their own row parallelism; no new threads or locks — [inferred]
§3 — no finding — new op, new bench group in bench_threshold — [measured]
§4 — no finding — thresholds pinned from OpenCV 4.8.0, mirrored branch, -1 and 256 thresholds and one-bin histogram covered — [measured]
§5 — no finding — kornia-coding-style and kornia-api-flavor: Result return, caller-provided dst, rustdoc with # Errors and example — [inferred]
§6 — no finding — changelog fragment present, AI disclosure complete, bindings stated — [measured]
Reuse searches:
  $ rg -n 'pub fn compute_histogram|pub fn threshold_binary<' crates/kornia-imgproc/src
  crates/kornia-imgproc/src/histogram.rs:40:pub fn compute_histogram(
  crates/kornia-imgproc/src/threshold.rs:166:pub fn threshold_binary<T, const C: usize>(
  Both are used.
Skill gaps: none
```
