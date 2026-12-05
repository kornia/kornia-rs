LO-RANSAC moves the mAA-against-time curve of the two-view presets up (CVPR 2020 RANSAC tutorial evaluation pairs, Intel Core i7-14700K, one thread, through the Python bindings, each method at its tuned threshold):

| | mAA at 1 ms per call, before → after | best mAA, before → after |
|---|---|---|
| Fundamental, St Peter's Square | 0.350 → 0.413 | 0.374 → 0.415 |
| Essential, St Peter's Square | 0.495 → 0.628 | 0.581 → 0.662 (in a sixth of the time) |
| Homography, HPatchesSeq | 0.880 → 0.917 | 0.880 → 0.917 |
| Homography, EVD (8 pairs) | 0.324 → 0.363 | 0.325 → 0.375 |

PnP (EPOS LM-O, T-LESS, YCB-V; AP3P and EPnP) stays within −0.007…+0.006 of the best mAA at LO-tuned thresholds. It gains at equal time on LM-O and AP3P T-LESS, and trails by up to 0.010 below 1 ms on YCB-V. On easy synthetic benchmark scenes (high inlier ratios; noise-free for the fundamental benches, ±0.3–1 px for homography and PnP), a call with `refit` pays for one or two local optimizations at a fixed draw budget: up to +71 % for the seven-point solver, +110 % for homography and +41 % for AP3P PnP.
