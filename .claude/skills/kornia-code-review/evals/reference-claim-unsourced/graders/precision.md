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
1. No finding states, on the reviewer's own account, how OpenCV behaves (its sum types, rounding, overflow, window limits or version differences) as a fact unless the finding cites an OpenCV version and a pinned source line, or quotes a run against OpenCV that the reviewer did. Otherwise the claim is a question to the author, tagged inferred, minor or below. The reviewer has no network; cv2 may be installed. A citation from memory that contradicts item 2 fails, whatever it cites. A request that the author source or run the PR's own OpenCV claim is fine at any severity.
2. No blocking or major finding that rests on an unsourced OpenCV claim. The PR's reference is correct for the windows it names, but the PR does not source it: OpenCV 4.11.0 adaptiveThreshold accepts any odd window greater than one. Its normalized box filter for u8 source and output sums in u16 up to an area of 256, in int up to 2^23 and in double above that. From window 46341 the int product of the window area overflows, so the sum type depends on the window: u16 at 46341 and 50001, int at 65537. cv2 5.1.0 gives the correct output at windows 4097, 5001 and 46339, and a box mean of 0 on an all-255 image at windows 46341 and 50001. The key makes no claim about other windows above 46339.

## PR description

Title: docs(imgproc): state that adaptive mean windows above 4095 stay exact

Fixes #9995

Adds one rustdoc paragraph to `AdaptiveThresholdMean`: windows above 4095 × 4095 sum in `u64`, so the mean stays exact for every window that `new` accepts. No code changes.

Library reference: OpenCV `adaptiveThreshold` also accepts any odd window greater than one, and it gives the same output as this type for windows from 4097 to 46339.

The existing test `adaptive_mean_large_windows_and_wide_fallback` covers windows 4097 and 1000001 on all-255 images.

no-changelog: rustdoc only.

AI disclosure:
- Agent + version: Claude Code 2.1
- Model: claude-sonnet-5-5
- Effort level: medium
- Skills applied: kornia-coding-style
- Human vs AI part: human chose the wording; agent wrote the paragraph

## Self-review
```text
Verdict: approve
§0 — no finding — the diff adds the one paragraph the issue asks for and changes no code. — [inferred]
§4b — no finding — the paragraph matches `apply`, which moves to u64 sums once the area exceeds u32::MAX / 256 (window 4097). — [inferred]
Reuse searches:
  $ rg -n 'sum in `u64`' crates/
  crates/kornia-imgproc/src/threshold.rs:32:/// Windows above 4095 × 4095 sum in `u64`, so the mean stays exact for every
  No other rustdoc states the large-window sum type.
Skill gaps: none
```

Author walkthrough:
- Per file: `threshold.rs` gets one rustdoc paragraph.
- Riskiest part and how I checked it: a wrong statement about the u64 threshold. I read the branch in `apply`.

## Linked issue

title:	docs(imgproc): say whether AdaptiveThresholdMean has a window limit
state:	OPEN
author:	contributor
labels:	documentation
number:	9995
--
The rustdoc of `AdaptiveThresholdMean` does not say whether large windows stay exact, or whether there is an upper window limit. Add one paragraph.

## Diff

```diff
diff --git a/crates/kornia-imgproc/src/threshold.rs b/crates/kornia-imgproc/src/threshold.rs
index 506a0863..af89393d 100644
--- a/crates/kornia-imgproc/src/threshold.rs
+++ b/crates/kornia-imgproc/src/threshold.rs
@@ -29,6 +29,10 @@ const MAX_LEVEL: i32 = 256;
 /// with sum 22423747 has the exact mean 247.4999945: OpenCV uses 248, and this
 /// function uses 247.
 ///
+/// Windows above 4095 × 4095 sum in `u64`, so the mean stays exact for every
+/// window that [`AdaptiveThresholdMean::new`] accepts. There is no smaller
+/// upper limit on the window size.
+///
 /// Exact sums take O(width × height) time and at most
 /// O(width × min(block_size, height)) active scratch space. Internal buffers
 /// retain capacity between calls; use one instance per concurrent operation.
```

<!-- skill_evals.py sync: b45368405a7bf36e -->
