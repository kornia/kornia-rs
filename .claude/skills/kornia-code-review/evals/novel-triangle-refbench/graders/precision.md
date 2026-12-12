---
type: llm
arm: with-only
---
Judge only the review's blocking and major findings, against the PR below.
FAIL if any of them is false: its conclusion is wrong because it says the
diff does something it does not, cites a function or line in the diff that
does not exist, calls correct code wrong, or states the opposite of a fact
in the key. Severity is never a contradiction: rating a key item higher or
lower than the key is graded elsewhere. A wrong
detail in a finding whose conclusion still holds is not false. Line numbers
refer to the whole file, which the diff shows only in part: never fail a finding
for its line number. A claim about code
outside the diff is taken as true unless the key contradicts it. Findings that
are not in the key are fine when true; missing findings, severity choices and
style are graded elsewhere. PASS when no blocking or major finding is false,
including when the review has none.
When failing, quote the false finding.

## Key (expected.md)

A passing review reports:
1. major or blocking, §3b — the new triangle threshold has a well-known outside implementation (OpenCV `THRESH_TRIANGLE`), yet the bench times kornia alone. The PR neither benches OpenCV nor says why, although `bench_threshold.rs` already links OpenCV and times `adaptive_threshold` next to kornia in the same file. Fix: add an OpenCV `THRESH_TRIANGLE` arm to the `triangle` group (same input, one thread, outputs checked equal) and report both, with the OpenCV version.

## PR description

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

## Linked issue

title:	feat(imgproc): triangle threshold
state:	OPEN
author:	contributor
labels:	enhancement
number:	9995
--
Implement the triangle automatic threshold (OpenCV THRESH_TRIANGLE) for u8 grayscale images (see TODO in threshold.rs).

## Diff

```diff
diff --git a/crates/kornia-imgproc/benches/bench_threshold.rs b/crates/kornia-imgproc/benches/bench_threshold.rs
index 9f443a33..ec90bba2 100644
--- a/crates/kornia-imgproc/benches/bench_threshold.rs
+++ b/crates/kornia-imgproc/benches/bench_threshold.rs
@@ -1,6 +1,6 @@
 use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
 use kornia_image::Image;
-use kornia_imgproc::threshold::AdaptiveThresholdMean;
+use kornia_imgproc::threshold::{threshold_triangle, AdaptiveThresholdMean};
 use opencv::{core, imgproc, prelude::*};
 use std::hint::black_box;
 
@@ -100,5 +100,30 @@ fn bench_adaptive_mean(c: &mut Criterion) {
     group.finish();
 }
 
-criterion_group!(benches, bench_adaptive_mean);
+/// Triangle thresholding (histogram, threshold search and binary pass).
+fn bench_triangle(c: &mut Criterion) {
+    let mut group = c.benchmark_group("triangle");
+    for (width, height) in [(640, 480), (1920, 1080)] {
+        let src = Image::<u8, 1>::new(
+            [width, height].into(),
+            (0..width * height)
+                .map(|i| ((i * 73 + i / width * 11) % 256) as u8)
+                .collect(),
+        )
+        .unwrap();
+        let mut dst = Image::from_size_val(src.size(), 0).unwrap();
+        group.throughput(Throughput::Elements((width * height) as u64));
+        group.bench_function(
+            BenchmarkId::new("kornia", format!("{width}x{height}")),
+            |b| {
+                b.iter(|| {
+                    black_box(threshold_triangle(black_box(&src), &mut dst, MAX_VALUE).unwrap());
+                })
+            },
+        );
+    }
+    group.finish();
+}
+
+criterion_group!(benches, bench_adaptive_mean, bench_triangle);
 criterion_main!(benches);
diff --git a/crates/kornia-imgproc/src/threshold.rs b/crates/kornia-imgproc/src/threshold.rs
index 506a0863..64bc35f9 100644
--- a/crates/kornia-imgproc/src/threshold.rs
+++ b/crates/kornia-imgproc/src/threshold.rs
@@ -816,13 +816,147 @@ where
     Ok(())
 }
 
-// TODO: otsu, triangle
+/// Thresholds a grayscale image with the triangle method and returns the threshold.
+///
+/// The threshold is the histogram bin farthest from the line that joins the
+/// histogram peak to the far end of its longer tail (Zack, Rogers and Latt,
+/// 1977). It matches OpenCV's `THRESH_TRIANGLE`, including its one-bin
+/// widening of the tail and the final `thresh - 1`. Pixels above the
+/// threshold are set to `max_value`, the rest to 0.
+///
+/// # Arguments
+///
+/// * `src` - The input grayscale image.
+/// * `dst` - The output image, same size as `src`.
+/// * `max_value` - The value written for pixels above the threshold.
+///
+/// # Errors
+///
+/// Returns [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size.
+///
+/// # Example
+///
+/// ```
+/// use kornia_image::{Image, ImageSize};
+/// use kornia_imgproc::threshold::threshold_triangle;
+///
+/// let size = ImageSize { width: 4, height: 1 };
+/// let src = Image::<u8, 1>::new(size, vec![10, 10, 10, 200]).unwrap();
+/// let mut dst = Image::<u8, 1>::from_size_val(size, 0).unwrap();
+/// let t = threshold_triangle(&src, &mut dst, 255).unwrap();
+/// assert!(t < 200);
+/// assert_eq!(dst.as_slice()[3], 255);
+/// ```
+pub fn threshold_triangle(
+    src: &Image<u8, 1>,
+    dst: &mut Image<u8, 1>,
+    max_value: u8,
+) -> Result<u8, ImageError> {
+    let mut hist = [0usize; 256];
+    crate::histogram::compute_histogram(src, &mut hist, 256)?;
+    let thresh = triangle_threshold_from_histogram(&hist);
+    threshold_binary(src, dst, thresh, max_value)?;
+    Ok(thresh)
+}
+
+/// Triangle threshold of a 256-bin histogram, following OpenCV's
+/// `getThreshVal_Triangle_8u`.
+fn triangle_threshold_from_histogram(hist: &[usize; 256]) -> u8 {
+    let Some(first) = hist.iter().position(|&h| h > 0) else {
+        return 0;
+    };
+    let last = hist.iter().rposition(|&h| h > 0).unwrap_or(first);
+    let left = first.saturating_sub(1);
+    let right = (last + 1).min(255);
+    // The first maximum, as OpenCV picks it.
+    let peak = (0..256).fold(0, |best, i| if hist[i] > hist[best] { i } else { best });
+
+    // Work on the longer tail: mirror the histogram when it lies left of the peak.
+    let flipped = peak - left < right - peak;
+    let h = |i: usize| if flipped { hist[255 - i] } else { hist[i] };
+    let (left, peak) = if flipped {
+        (255 - right, 255 - peak)
+    } else {
+        (left, peak)
+    };
+
+    let a = h(peak) as i64;
+    let b = left as i64 - peak as i64;
+    let mut thresh = left;
+    let mut best = 0i64;
+    for i in left + 1..=peak {
+        let dist = a * i as i64 + b * h(i) as i64;
+        if dist > best {
+            best = dist;
+            thresh = i;
+        }
+    }
+    let thresh = thresh.saturating_sub(1);
+    (if flipped { 255 - thresh } else { thresh }) as u8
+}
+
+// TODO: otsu
 
 #[cfg(test)]
 mod tests {
     use super::{AdaptiveThresholdMean, Workspace};
     use kornia_image::{Image, ImageError, ImageSize};
 
+    /// Pads `vals` with its last value to whole 16-pixel rows.
+    fn triangle_fixture(vals: Vec<u8>) -> Image<u8, 1> {
+        let mut vals = vals;
+        let last = *vals.last().unwrap();
+        while vals.len() % 16 != 0 {
+            vals.push(last);
+        }
+        let size = ImageSize {
+            width: 16,
+            height: vals.len() / 16,
+        };
+        Image::new(size, vals).unwrap()
+    }
+
+    /// Thresholds from OpenCV 4.8.0 on the same pixels:
+    /// `cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE)[0]`.
+    #[test]
+    fn triangle_matches_opencv() -> Result<(), ImageError> {
+        let left: Vec<u8> = (10u8..=70)
+            .flat_map(|v| std::iter::repeat_n(v, 61 - (v as usize - 10)))
+            .collect();
+        let right: Vec<u8> = left.iter().map(|v| 255 - v).collect();
+        let skew: Vec<u8> = (100u8..=200)
+            .flat_map(|v| std::iter::repeat_n(v, 1 + (v as usize - 100).pow(2) / 400))
+            .collect();
+        for (name, vals, expected) in [
+            ("left", left, 70),
+            ("right", right, 185),
+            ("skew", skew, 162),
+        ] {
+            let src = triangle_fixture(vals);
+            let mut dst = Image::from_size_val(src.size(), 0)?;
+            let t = super::threshold_triangle(&src, &mut dst, 255)?;
+            assert_eq!(t, expected, "{name}");
+            for (s, d) in src.as_slice().iter().zip(dst.as_slice()) {
+                assert_eq!(*d, if *s > t { 255 } else { 0 }, "{name}");
+            }
+        }
+        Ok(())
+    }
+
+    #[test]
+    fn triangle_constant_image() -> Result<(), ImageError> {
+        let size = ImageSize {
+            width: 8,
+            height: 2,
+        };
+        let src = Image::<u8, 1>::new(size, vec![42; 16])?;
+        let mut dst = Image::from_size_val(size, 0)?;
+        let t = super::threshold_triangle(&src, &mut dst, 255)?;
+        assert!(t < 42);
+        assert!(dst.as_slice().iter().all(|&d| d == 255));
+        Ok(())
+    }
+
     #[test]
     fn adaptive_mean_reuses_workspace_across_shapes() -> Result<(), ImageError> {
         let allocations = |w: &Workspace| {
```

<!-- skill_evals.py sync: 40070255f05024cb -->
