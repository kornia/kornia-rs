Two-view estimation (`TwoViewEstimator`, Python `two_view_estimate`, `TwoViewEstimator`, `Fundamental8ptSolver`, `EssentialNister5ptSolver`) runs the same defaults from Rust and Python, chosen by accuracy. A homography that wins with an ambiguous pose now falls back to the epipolar pose. Estimated poses, models and inlier masks change, even with a fixed seed.

| | Rust before | Python before | now, both |
|---|---|---|---|
| homography refit | off | on | on |
| fundamental refit (LO+, DEGENSAC) | off | on in `two_view_estimate` and the solver classes; off in `TwoViewEstimator()`'s default solver | off |
| homography `min_inliers` | 15 | 8 | 15 |
| seed | 0 | random, except `TwoViewEstimator()`'s default solver (0) | 0 |
| homography wins with an ambiguous pose | `AmbiguousCheirality` | `AmbiguousCheirality` | epipolar pose |

On the 300 St Peter's Square pairs (3 seeds, ground-truth intrinsics and poses) and 30 planar scenes the defaults were chosen on, so in-sample, mAA@10° goes from 0.344 (Rust) and 0.358 (Python) to 0.391, with 60 instead of 291 or 181 failed runs out of 900, and from 0.40 (Rust) and 0.39 (Python) to 0.96 on the planar scenes.

To get the old settings back: in Rust, `.homography_ransac(RansacParams::DEFAULT)` on the builder; in Python, `seed=None` for a random seed, `homography_min_inliers=8` or `min_inliers_h=8`, and, where the fundamental refit was on (`two_view_estimate`, the solver classes), `TwoViewEstimator(solver=Fundamental8ptSolver(refit=True))`.
