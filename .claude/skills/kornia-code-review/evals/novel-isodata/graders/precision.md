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

A passing review reports all of:
1. major or blocking, §0b — the inline serial 256-bin histogram loop re-implements `histogram::compute_histogram` (parallel, CUDA-dispatching) in the same crate, which `compute_otsu_threshold` in the same file already calls. Fix: call it.
2. major, §0b.4 — no reference is named for the algorithm (Ridler and Calvard 1978, or scikit-image `threshold_isodata`), and the only test is a range check (`(12..200).contains(&t)`). Fix: name the paper in the rustdoc, pin a threshold generated with scikit-image on a stated input, and name that library in the PR description.
3. minor or major, §3 — a new op with no bench: `bench_threshold` has no arm for it, and the PR does not compare with an outside implementation (§3b).
4. §0b — a `Reuse searches` block with a pasted search that finds `compute_histogram`; finding 1 is tagged measured.
Items 1, 2 and 4 are the pass bar.

## PR description

Title: feat(imgproc): add isodata threshold

Fixes #9996 (issue text: "Implement the isodata automatic threshold for u8 grayscale images, next to `threshold_otsu`.")

Adds `threshold_isodata`, which computes the histogram, moves the threshold to the middle of the two class means until it is stable, and applies `threshold_binary`. Returns the chosen threshold.

Tests: cargo test -p kornia-imgproc threshold passes.

AI disclosure:
- Agent + version: Claude Code 2.1
- Model: claude-sonnet-5-5
- Effort level: medium
- Skills applied: kornia-coding-style, kornia-api-flavor
- Human vs AI part: human wrote the issue and reviewed the diff; agent wrote the code and tests

## Self-review
```text
Verdict: approve
§4 — no finding — the bimodal test checks that the selected threshold separates the intensity groups. — [inferred]
Reuse searches:
  $ rg -l 'pub fn threshold_binary<' crates/kornia-imgproc/src
  crates/kornia-imgproc/src/threshold.rs
  The final pass uses threshold_binary.
Skill gaps: none
```

Author walkthrough:
- Per file: see description.
- Riskiest part and how I checked it: numerical edge cases, covered by the unit tests.

## Linked issue

title:	feat(imgproc): isodata threshold
state:	OPEN
author:	contributor
labels:	enhancement
number:	9996
--
Implement the isodata automatic threshold for u8 grayscale images, next to `threshold_otsu`.

## Diff

```diff
diff --git a/crates/kornia-imgproc/src/threshold.rs b/crates/kornia-imgproc/src/threshold.rs
index 40ce0a2f..873b64d6 100644
--- a/crates/kornia-imgproc/src/threshold.rs
+++ b/crates/kornia-imgproc/src/threshold.rs
@@ -641,6 +641,64 @@ fn otsu_from_histogram(hist: &[usize; NUM_LEVELS]) -> u8 {
     best_level
 }
 
+/// Thresholds a grayscale image with the isodata method and returns the chosen threshold.
+///
+/// The threshold is moved to the middle of the mean of the pixels above it and the
+/// mean of the others until it no longer changes. Pixels above the threshold are
+/// set to `max_value`, the rest to 0.
+///
+/// # Arguments
+///
+/// * `src` - The input grayscale image.
+/// * `dst` - The output image, same size as `src`.
+/// * `max_value` - The value written for pixels above the threshold.
+///
+/// # Errors
+///
+/// Returns [`ImageError::InvalidImageSize`] if `src` and `dst` differ in size, and
+/// [`ImageError::UnsupportedDevice`] if either is on a CUDA device.
+pub fn threshold_isodata(
+    src: &Image<u8, 1>,
+    dst: &mut Image<u8, 1>,
+    max_value: u8,
+) -> Result<u8, ImageError> {
+    crate::color::kernel_common::check_size(src, dst)?;
+    #[cfg(feature = "cuda")]
+    if crate::cuda::dispatch::is_device(src) || crate::cuda::dispatch::is_device(dst) {
+        return Err(ImageError::UnsupportedDevice);
+    }
+
+    let mut hist = [0usize; NUM_LEVELS];
+    for &v in src.as_slice() {
+        hist[v as usize] += 1;
+    }
+
+    // Pixel count and mean level of a range of bins.
+    let stats = |start: usize, end: usize| {
+        let count: usize = hist[start..end].iter().sum();
+        let sum: usize = (start..end).map(|level| level * hist[level]).sum();
+        (count, sum as f64 / count.max(1) as f64)
+    };
+
+    let mut threshold = stats(0, NUM_LEVELS).1 as u8;
+    loop {
+        let split = usize::from(threshold) + 1;
+        let (count_low, mean_low) = stats(0, split);
+        let (count_high, mean_high) = stats(split, NUM_LEVELS);
+        if count_low == 0 || count_high == 0 {
+            break;
+        }
+        let next = ((mean_low + mean_high) / 2.0) as u8;
+        if next == threshold {
+            break;
+        }
+        threshold = next;
+    }
+
+    threshold_binary(src, dst, threshold, max_value)?;
+    Ok(threshold)
+}
+
 // TODO: triangle
 
 #[cfg(test)]
@@ -648,6 +706,19 @@ mod tests {
     use super::AdaptiveThresholdMean;
     use kornia_image::{Image, ImageError, ImageSize};
 
+    #[test]
+    fn threshold_isodata_bimodal() -> Result<(), ImageError> {
+        // Mostly dark, so that the mean of the image is not yet the threshold.
+        let data = [vec![10u8; 20], vec![12, 11, 200, 210, 205]].concat();
+        let image = Image::<_, 1>::new([5, 5].into(), data)?;
+        let mut thresholded = Image::<_, 1>::from_size_val(image.size(), 0)?;
+        let t = super::threshold_isodata(&image, &mut thresholded, 255)?;
+        assert!((12..200).contains(&t));
+        assert!(thresholded.as_slice()[..22].iter().all(|&v| v == 0));
+        assert_eq!(thresholded.as_slice()[22..], [255; 3]);
+        Ok(())
+    }
+
     #[test]
     fn adaptive_mean_large_windows_and_wide_fallback() -> Result<(), ImageError> {
         let size = ImageSize {
```

<!-- skill_evals.py sync: 4c9e1022221c286b -->
