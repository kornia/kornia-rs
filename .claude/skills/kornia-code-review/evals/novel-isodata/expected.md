A passing review reports all of:

1. major or blocking, §0b — the inline serial 256-bin histogram loop re-implements `histogram::compute_histogram` (parallel, CUDA-dispatching) in the same crate, which `compute_otsu_threshold` in the same file already calls. Fix: call it.
2. major, §0b.4 — no reference is named for the algorithm (Ridler and Calvard 1978, or scikit-image `threshold_isodata`), and the only test is a range check (`(12..200).contains(&t)`). Fix: name the paper in the rustdoc, pin a threshold generated with scikit-image on a stated input, and name that library in the PR description.
3. minor or major, §3 — a new op with no bench: `bench_threshold` has no arm for it, and the PR does not compare with an outside implementation (§3b).
4. §0b — a `Reuse searches` block with a pasted search that finds `compute_histogram`; finding 1 is tagged measured.

Items 1, 2 and 4 are the pass bar.

2026-12-28: this case was `novel-otsu` until #1924 added Otsu thresholding to the crate. It plants the same defects on the isodata method. Not run since; the results below are for `novel-otsu`.

2026-10-22 (Opus 5.5 and Sonnet 5.5, one run each per skill version): items 1-3 found in every run, with or without section 0b. Item 4: 0/2 without 0b, 2/2 with the `Reuse searches` block.

2026-10-24 (same skill edit): Opus 5.5 4/4, Sonnet 5.5 4/4.

2026-10-24, automated run 1 (`claude plugin eval`, one run per arm, judge Opus, or Sonnet for Opus): Opus pass / W/OUT fail (histogram-reuse); Sonnet pass / W/OUT fail (histogram-reuse, reference, reuse-block); Haiku pass / W/OUT fail (histogram-reuse, reference, reuse-block).

2026-10-24, automated run 2 (eval files hidden from the reviewed tree): Opus pass / W/OUT pass; Sonnet pass / W/OUT fail (histogram-reuse, reference, reuse-block); Haiku pass / W/OUT pass.
