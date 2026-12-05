LO-RANSAC moves the mAA-against-time curve of every two-view preset up (CVPR 2020 RANSAC tutorial evaluation pairs, Intel Core i7-14700K, one thread, through the Python bindings, each method at its tuned threshold):

| | mAA at 1 ms per call, before → after | best mAA, before → after |
|---|---|---|
| Fundamental, St Peter's Square | 0.350 → 0.414 | 0.374 → 0.415 |
| Essential, St Peter's Square | 0.495 → 0.622 | 0.581 → 0.669 (at a third of the time) |
| Homography, HPatchesSeq | 0.870 → 0.901 | 0.880 → 0.917 |

PnP (EPOS LM-O, T-LESS, YCB-V) stays within ±0.01 mAA at equal time.
