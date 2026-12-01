CPU SIFT (`sift_detect_and_compute`, Python `Sift` on host images) is about 11x faster single-threaded on x86_64 and scales with threads instead of slowing down. It now has runtime-dispatched AVX2+FMA kernels for the blur, extrema prefilter, orientation and descriptor; before, x86 ran scalar code that called libm's software `fmaf` for every blur tap. Parallel work is now split only as far as each task pays for its thread wake-up, and the row and column blur passes are fused per strip of rows. Output is bit-identical to the previous x86 build. On an i7-14700K, 752x480 at `fo=-1` with 2515 keypoints:

| threads | before | after | OpenCV 5.0 |
|---|---|---|---|
| 1 | 570 ms | 50 ms | 69 ms |
| 28 (default pool) | 106 ms | 17 ms | 21 ms |

The workspace also holds 11 full-resolution planes instead of 15 (about 63 MB instead of 87 MB at that size).
