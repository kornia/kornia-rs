LO-RANSAC moves the mAA-against-time curve of the two-view presets up (CVPR 2020 RANSAC tutorial evaluation pairs, Intel Core i7-14700K, one thread, through the Python bindings, each method at its tuned threshold):

| | mAA at 1 ms per call, before → after | best mAA, before → after |
|---|---|---|
| Fundamental, St Peter's Square | 0.350 → 0.413 | 0.374 → 0.415 |
| Essential, St Peter's Square | 0.495 → 0.628 | 0.581 → 0.662 (in a sixth of the time) |
| Homography, HPatchesSeq | 0.870 → 0.910 | 0.880 → 0.917 |
| Homography, EVD (8 pairs) | 0.249 → 0.237 | 0.325 → 0.375 |

PnP (EPOS LM-O, T-LESS, YCB-V, AP3P and EPnP) moves within −0.007…+0.006 of the best mAA at LO-tuned thresholds, and up at equal time on LM-O and T-LESS. On easy noise-free synthetic scenes, where a minimal model already fits every inlier, a call with `refit` costs one local optimization more than before: up to +71 % (seven-point), +54 % (homography) and +41 % (AP3P PnP) at a fixed draw budget.
