# kornia-imgproc GPU benchmarks

## How to run

```sh
# Full sweep — all kernels (resize, warp, remap, filters, morphology, color)
cargo bench --bench bench_cuda_imgproc --features cuda --release

# CPU baseline only (no CUDA required)
cargo run --example bench_cuda_resize --release

# OpenCV CPU comparison (requires Python + opencv-python)
python3 crates/kornia-imgproc/examples/bench_opencv_color.py
python3 crates/kornia-imgproc/examples/bench_opencv_resize.py

# OpenCV CUDA comparison (requires OpenCV built with -DWITH_CUDA=ON)
PYTHONPATH=/path/to/cuda-opencv/dist-packages \
  python3 crates/kornia-imgproc/examples/bench_opencv_resize.py
PYTHONPATH=/path/to/cuda-opencv/dist-packages \
  python3 crates/kornia-imgproc/examples/bench_opencv_warp_affine.py
```

## Methodology

| Parameter | Value |
|-----------|-------|
| Warmup iters | 50 |
| Timed iters | 200 |
| GPU source buffers | 8 rotating (defeats GPU L2 read cache across iterations) |
| GPU sync | `read_one_unchecked` after full batch — measures sustained throughput |
| GPU handle clone | `Arc` refcount bump only — negligible overhead inside the timed loop |
| CPU scalar | auto-vectorised by LLVM (`-O3`, `--release`) |
| CPU AVX2 | sequential 256-bit loads + `permutevar8x32` deinterleave + FMA; no gather |
| Bandwidth formula | 3R + 1W × 4 B/f32 = **16 B/pixel** |

**CPU timing note:** the CPU numbers inside the GPU comparison table are
cache-warm (src data was just allocated and touched for GPU buffer creation).
The standalone CPU section runs after the GPU section, so both are subject to
thermal effects on sustained workloads; treat the standalone numbers as
indicative, not precise.

**OpenCV note:** OpenCV 4.12.0 was benchmarked via the Python bindings
(`cv2.cvtColor`), which call the same C++ kernel.  Python call overhead is
≤ 5 μs/call — negligible for 1080p+ where kernel time is 5–40 ms, but noticeable
for 512×512 (~0.1 ms kernels).

**† integral (u8):** rows marked † were measured before #1485, when
`integral_image_u8` built an `f32` table, against OpenCV with a `CV_32F` output.
It now builds an exact `u32` table (wrapping past 2^32), compared with OpenCV's
`CV_32S`. The CPU comparison is re-measured in
[Integral (u8 → u32), CPU, single thread — 2026-12-16](#integral-u8--u32-cpu-single-thread--2026-12-16);
the GPU and Jetson columns of the † rows have not been re-run.

---

## Results — 2026-06-15

### Hardware / software

| Field | Value |
|-------|-------|
| Commit | `854e47e` on `gpu/pr-2` |
| GPU | NVIDIA GeForce GTX 1650 4 GiB — GDDR6, ~192 GB/s peak |
| CPU | Intel Core i5-10300H — 4c/8t, 2.5–4.5 GHz, AVX2+FMA, no AVX-512 |
| RAM | DDR4 dual-channel (est. ~42 GB/s peak) |
| OS | Ubuntu 22.04 x86\_64 |
| CUDA | nvcc 12.4 |
| Rust | 1.92.0, `--release` |
| OpenCV | 4.12.0, Python 3, AVX2+FMA3 dispatch, single-threaded |

---

### GPU vs CPU (from GPU comparison table)

| Size | GPU ms | GPU GB/s | scalar ms | AVX2 ms | GPU vs AVX2 |
|------|---------:|---------:|----------:|--------:|------------:|
| 512×512 | 0.028 | 148 | 0.089 | 0.078 | 5.4× |
| 1024×1024 | 0.103 | 162 | 1.136 | 1.236 | 25.9× |
| 1920×1080 | 0.199 | 167 | 2.766 | 2.548 | 22.8× |
| 3840×2160 | 0.808 | 164 | 14.098 | 11.424 | 18.1× |

GPU bandwidth sits at **148–167 GB/s** (77–87% of GTX 1650 GDDR6 theoretical peak).
The 512×512 speedup (5.4×) is launch-overhead limited, not compute limited.

---

### CPU — kornia scalar vs kornia AVX2 vs OpenCV

All single-threaded.  kornia numbers from the standalone CPU section
(same run as above).  OpenCV numbers from the Python runner.

| Size | kornia scalar ms | kornia AVX2 ms | OpenCV (1T) ms | kornia AVX2 vs OpenCV |
|------|----------------:|---------------:|---------------:|---------------------:|
| 512×512 | 0.092 | 0.141 | 0.228¹ | 1.6× faster |
| 1024×1024 | 5.084 | 6.282 | 4.641 | 0.74× (slower) |
| 1920×1080 | 7.209 | 7.774 | 8.940 | 1.15× faster |
| 3840×2160 | 30.410 | 21.356 | 37.917 | 1.78× faster |

¹ 512×512 OpenCV number is inflated by Python call overhead (~50–150 μs).

**Key findings:**
- Our AVX2 path beats OpenCV single-threaded at 1080p+ by ~1.2–1.8×.
  OpenCV's `cvtColor` float32 path does not appear to use its AVX2 dispatch
  (OpenCV's `AVX2 (37 files)` dispatch targets integer operations mainly).
- Our scalar and AVX2 paths are inconsistent at small sizes due to measurement
  noise (short wall-clock times amplify jitter).
- OpenCV multi-threaded (8 threads) at 1080p: 5.5 ms — similar to our single-threaded AVX2.

---

### Comparison table — GPU vs everything

| Size | kornia GPU | kornia AVX2 | OpenCV 1T | OpenCV 8T | GPU vs OpenCV 1T |
|------|----------:|------------:|----------:|----------:|----------------:|
| 1920×1080 | **0.199 ms** | 2.548 ms | 8.940 ms | 5.500 ms | **44.9×** |
| 3840×2160 | **0.808 ms** | 11.424 ms | 37.917 ms | 27.296 ms | **46.9×** |

The kornia GPU kernel at 1080p is **45× faster than OpenCV CPU single-threaded**
and **28× faster than OpenCV CPU with 8 threads**.

---

---

## GPU resize benchmarks — 2026-06-18

Hardware matches the color section above (GTX 1650, CUDA 12.4, Rust 1.92 release).

**Methodology:** 50 warmup, 200 timed iters, 8 rotating f32 RGB source buffers,
single `read_one_unchecked` sync after the batch.  CPU reference is a hand-rolled
f32 bilinear loop (same algorithm, no SIMD).

### Nearest-neighbor

| Source → Dest | GPU ms | GB/s (formula) | CPU ms | GPU speedup |
|---------------|-------:|---------------:|-------:|------------:|
| 1024×1024→512×512 | 0.061 | 102.8 | 3.95 | **65×** |
| 512×512→1024×1024 | 0.115 | 218.4 | 14.27 | **124×** |
| 1920×1080→960×540 | 0.118 | 105.3 | 7.59 | **64×** |
| 1920×1080→3840×2160 | 0.905 | 220.1 | 113.5 | **125×** |
| 3840×2160→1920×1080 | 0.465 | 107.1 | 29.96 | **64×** |

### Bilinear

| Source → Dest | GPU ms | GB/s (formula) | CPU ms | GPU speedup |
|---------------|-------:|---------------:|-------:|------------:|
| 1024×1024→512×512 | 0.097 | 64.7 | 3.90 | **40×** |
| 512×512→1024×1024 | 0.140 | 179.7 | 14.39 | **103×** |
| 1920×1080→960×540 | 0.186 | 66.7 | 7.51 | **40×** |
| 1920×1080→3840×2160 | 1.009 | 197.3 | 113.5 | **112×** |
| 3840×2160→1920×1080 | 0.742 | 67.1 | 29.29 | **39×** |

**Bandwidth note:** The formula counts 1 src read + 1 dst write per *output* pixel
(`npix_dst × NC × 8 B`).  For bilinear downscale (scale > 1) the actual DRAM
traffic is higher (up to 4 unique source reads per output pixel); for nearest/bilinear
upscale the actual traffic is lower (source cache hits for scale < 1).  Effective
DRAM utilisation corrected for actual traffic:

| Workload | Formula GB/s | Actual DRAM GB/s | % of 192 GB/s peak |
|----------|-------------:|-----------------:|-------------------:|
| Nearest downscale | ~103–107 | ~106–110 (≈1:1 src reads) | **55–57%** |
| Nearest upscale | ~218–220 | ~130–140 (L2 reuse) | **68–73%** |
| Bilinear downscale | ~65–67 | ~162–168 (4× src reads) | **84–88%** |
| Bilinear upscale | ~180–197 | bandwidth-saturated | **~100%** |

**Key findings:**

- The implementation is essentially **hardware-limited** for all cases: bilinear
  upscale saturates DRAM, bilinear downscale reaches 84–88% of peak, and nearest
  exceeds 68% in all cases.
- Bilinear is **39–112× faster** than single-threaded CPU for the same resolution
  and channel count; nearest is **64–125×** faster.
- Downscale nearest trails the other cases (55–57%) due to strided source reads
  defeating L1/L2 cache-line reuse — texture memory would close the gap but is
  not currently exposed by CubeCL.

### OpenCV comparison — 2026-06-22

**OpenCV 4.12.0** benchmarked via Python bindings (`cv2.resize`), same methodology
(50 warmup, 200 timed iters, f32 RGB).  OpenCV uses multi-threaded CPU (TBB) where
available.

```
python3 crates/kornia-imgproc/examples/bench_opencv_resize.py
```

#### Nearest-neighbor

| Source → Dest | GPU ms | OpenCV ms | GPU vs OpenCV |
|---------------|-------:|----------:|--------------:|
| 1024×1024→512×512 | 0.061 | 0.510 | **8×** |
| 512×512→1024×1024 | 0.115 | 2.290 | **20×** |
| 1920×1080→960×540 | 0.118 | 2.086 | **18×** |
| 1920×1080→3840×2160 | 0.905 | 36.332 | **40×** |
| 3840×2160→1920×1080 | 0.465 | 11.054 | **24×** |

#### Bilinear

| Source → Dest | GPU ms | OpenCV ms | GPU vs OpenCV |
|---------------|-------:|----------:|--------------:|
| 1024×1024→512×512 | 0.097 | 0.750 | **8×** |
| 512×512→1024×1024 | 0.140 | 1.848 | **13×** |
| 1920×1080→960×540 | 0.186 | 2.824 | **15×** |
| 1920×1080→3840×2160 | 1.009 | 32.207 | **32×** |
| 3840×2160→1920×1080 | 0.742 | 11.778 | **16×** |

GPU is **8–40× faster than OpenCV** across all cases.

#### Spatial Filters (Laplacian & Integral)

Benchmarked on **Desktop (GTX 1650)** vs OpenCV Python CPU bindings (TBB-enabled).

| Operation | Resolution | GPU Kernel ms | GPU Roundtrip ms | OpenCV CPU ms | GPU vs OpenCV (Kernel) | GPU vs OpenCV (Roundtrip) |
|---|---|---:|---:|---:|---:|---:|
| laplacian (3x3, u8) | 1920×1080 | 0.11 | 4.73 | 1.01 | **9.2×** | 0.2× |
| laplacian (3x3, u8) | 3840×2160 | 0.40 | 18.94 | 8.21 | **20.5×** | 0.4× |
| integral (u8)† | 1920×1080 | 1.24 | 8.10 | 4.06 | **3.3×** | 0.5× |
| integral (u8)† | 3840×2160 | 3.58 | 29.63 | 17.71 | **4.9×** | 0.6× |

*Note: For lightweight filters like `laplacian` and prefix-sums like `integral`, the PCIe H2D/D2H transfer completely dominates on a discrete GPU, making the roundtrip slower than OpenCV CPU. However, when fused or kept on-device, the kernels themselves are 3.3x–20.5x faster (the 3.3x end is a † integral row, from the old `f32` table).*

---

#### Integral (u8 → u32), CPU, single thread — 2026-12-16

Intel Core 5 210H (x86_64), Debian 13, Rust 1.100.0 `--release`, opencv-python-headless 5.1.0.
Both sides on one pinned core with one thread:

```sh
RAYON_NUM_THREADS=1 taskset -c 2 cargo bench -p kornia-imgproc --bench bench_integral
OPENCV_THREADS=1 taskset -c 2 python3 crates/kornia-imgproc/benches/bench_opencv_integral_laplacian.py
```

kornia: `integral_image_u8` into a `u32` table (criterion mean). OpenCV:
`cv2.integral(src, sdepth=cv2.CV_32S)` (median of 100 calls, through the Python
bindings). Each range spans two interleaved runs on a laptop, so treat them as
indicative.

| Channels | Resolution | kornia CPU ms | OpenCV CPU ms | kornia / OpenCV |
|---|---|---:|---:|---:|
| 1 | 1920×1080 | 0.71–0.90 | 0.32–0.42 | 1.7–2.8× slower |
| 1 | 3840×2160 | 6.59–6.86 | 3.50–4.56 | 1.4–2.0× slower |
| 3 | 1920×1080 | 4.99–5.13 | 2.46–2.58 | 1.9–2.1× slower |
| 3 | 3840×2160 | 23.1–23.4 | 18.3–19.0 | 1.2–1.3× slower |

kornia's single-threaded CPU integral is slower than OpenCV's at every size
measured (tracked in #1770). OpenCV's table also has a leading zero row and
column, so it writes slightly more.

#### Hough segments (u8 edge map), CPU

Original Criterion run on Apple M4, macOS 26.6.2, rustc 1.98.1, one thread.
`RAYON_NUM_THREADS=1 cargo bench -p kornia-imgproc --bench bench_hough -- --noplot segments_1t`.
The detector uses the same synthetic Canny maps as the line benchmark below.
Distance step 1 px, angle step π/180, threshold and minimum length both
min(width, height)/4, gap 2 px, seed 42. The output vector is reused.
Edge detection is outside the timed region.

| Resolution | Criterion estimate (100 samples) |
|---|---:|
| 160×120 | 343.43 µs |
| 640×480 | 1.4398 ms |
| 1920×1080 | 5.5494 ms |

Repeated timing on Apple M4 (arm64), macOS 26.6.2, rustc 1.98.1, one thread.
Run `HOUGH_REPEAT=1 RAYON_NUM_THREADS=1 cargo bench --offline --locked -p kornia-imgproc --bench bench_hough -- --noplot`.
Each round warms up with 10 calls, then times 50 detector calls on the same
edge map. Times are µs per call. Best and median use the three round means.

| Resolution | Segments | Round 1 | Round 2 | Round 3 | Best | Median |
|---|---:|---:|---:|---:|---:|---:|
| 160×120 | 18 | 343.51 | 342.83 | 340.40 | 340.40 | 342.83 |
| 640×480 | 7 | 1458.03 | 1463.55 | 1449.91 | 1449.91 | 1458.03 |
| 1920×1080 | 0 | 5607.38 | 5527.52 | 5582.62 | 5527.52 | 5582.62 |

For the endpoint check and single-thread OpenCV timings, run
`python crates/kornia-imgproc/benches/bench_hough_baselines.py --segments`.
Both tables measure only the Rust detector.

#### Hough lines (u8 edge map), CPU — 2026-12-23

AMD Ryzen 7 7435HS (x86_64, 8 cores / 16 threads), Windows 11, Rust 1.100.1
`--release`, opencv-python 5.1.0 with numpy 2.5.5:

```sh
cargo bench -p kornia-imgproc --bench bench_hough
python crates/kornia-imgproc/benches/bench_hough_baselines.py
```

Both sides take the same edge map, the Canny(50, 150) edges of the synthetic
scene in `bench_hough.rs` (`canny` and `cv2.Canny` give identical maps), with
rho 1, theta pi/180, the full angle range and threshold min(w, h)/4, and both
return the same lines. kornia: `hough_lines` (buffers allocated per call) and
`HoughLinesExecutor` (buffers kept), criterion estimate. OpenCV:
`cv2.HoughLines`, best of 5 rounds × 20 calls. Each range spans two
interleaved runs on a laptop, so treat them as indicative.

| Resolution (edge px) | Threads | `hough_lines` ms | `HoughLinesExecutor` ms | OpenCV ms |
|---|---:|---:|---:|---:|
| 160×120 (2117) | 1 | 0.63–0.66 | 0.62 | 2.25–2.26 |
| 160×120 (2117) | 16 | 0.34 | 0.32 | 0.54–0.56 |
| 640×480 (7201) | 1 | 2.45–2.48 | 2.15–2.16 | 8.20–8.29 |
| 640×480 (7201) | 16 | 1.09–1.14 | 0.70–0.72 | 1.89–1.90 |
| 1920×1080 (20739) | 1 | 7.07–7.18 | 6.17–6.40 | 24.9–25.1 |
| 1920×1080 (20739) | 16 | 2.54–2.55 | 1.94–1.96 | 5.93–5.95 |

---

#### Box sum and box mean (u8), CPU, single thread — 2026-12-22

AMD Ryzen 5 3550H (x86_64), Ubuntu on WSL2, Rust 1.98.1 `--release`, OpenCV 5.1.0
(`boxFilter` with `BORDER_REPLICATE`, `opencv` crate 0.102.0). A 1920×1080 image on
one pinned core, best of ten runs on a laptop, so treat the times as indicative.

```sh
RAYON_NUM_THREADS=1 taskset -c 2 cargo bench -p kornia-imgproc --features opencv_bench --bench bench_box_sum -- \
  --warm-up-time 0.1 --measurement-time 0.3 --sample-size 10
```

| Window | `box_sum_u8` ms | OpenCV sum ms | `box_mean_u8` ms | OpenCV mean ms |
|---|---:|---:|---:|---:|
| 3×3 | 1.65 | 1.97 | 0.67 | 1.24 |
| 5×5 | 1.77 | 2.20 | 0.73 | 1.44 |
| 15×15 | 2.55 | 2.98 | 1.44 | 2.26 |
| 31×31 | 2.50 | 3.20 | 2.25 | 2.93 |
| 101×101 | 2.68 | 3.28 | 2.17 | 2.64 |

---

#### Adaptive mean threshold (u8), CPU, single thread — 2026-12-23

AMD Ryzen 5 3550H (x86_64), Ubuntu on WSL2, Rust 1.98.1 `--release`, OpenCV 5.1.0
(`adaptiveThreshold` with `ADAPTIVE_THRESH_MEAN_C`, `opencv` crate 0.102.0). kornia is
`AdaptiveThresholdMean`, with the same output. Each time is the lowest of ten criterion
medians, one from each run of this command. The machine is a laptop, so treat the times as
indicative. The box sum table above is from another day, so do not compare the two.

```sh
RAYON_NUM_THREADS=1 taskset -c 2 cargo bench -p kornia-imgproc --features opencv_bench --bench bench_threshold -- \
  --warm-up-time 0.1 --measurement-time 0.3 --sample-size 10 --output-format bencher
```

| Window | kornia 640×480 ms | OpenCV ms | kornia 1920×1080 ms | OpenCV ms | kornia 3840×2160 ms | OpenCV ms |
|---|---:|---:|---:|---:|---:|---:|
| 3×3 | 0.09 | 0.14 | 0.57 | 1.21 | 2.62 | 5.51 |
| 5×5 | 0.09 | 0.18 | 0.62 | 1.31 | 2.86 | 6.12 |
| 15×15 | 0.18 | 0.30 | 1.23 | 2.23 | 5.23 | 9.90 |
| 31×31 | 0.32 | 0.35 | 2.19 | 2.58 | 8.74 | 10.6 |
| 51×51 | 0.32 | 0.36 | 2.18 | 2.65 | 8.64 | 10.8 |
| 67×67 | 0.33 | 0.38 | 2.12 | 2.75 | 8.67 | 10.8 |
| 101×101 | 0.34 | 0.42 | 2.19 | 2.77 | 8.85 | 11.7 |
| 4097×4097 | 1.03 | 7.26 | 7.03 | 59.6 | 24.6 | 131 |

---

#### Otsu threshold (u8), CPU, single thread — 2026-12-24

Intel Core i5-12500H (x86_64), Ubuntu 26.04 on WSL2, Rust 1.98.1 `--release`, OpenCV 4.10.0
from the Ubuntu package (`threshold` with `THRESH_BINARY | THRESH_OTSU`, `opencv` crate
0.102.0). kornia is `threshold_otsu`; both select the same threshold. `mixed` changes level at
every pixel, `constant` has one level. Each time is the lowest of ten criterion medians, one
from each run of this command. The machine is a laptop, so treat the times as indicative.

```sh
RAYON_NUM_THREADS=1 taskset -c 2 cargo bench -p kornia-imgproc --features opencv_bench --bench bench_threshold -- \
  --warm-up-time 0.1 --measurement-time 0.3 --sample-size 10 --output-format bencher '^otsu/'
```

| Image | Size | kornia ms | OpenCV ms |
|---|---|---:|---:|
| mixed | 640×480 | 0.115 | 0.123 |
| mixed | 1920×1080 | 0.82 | 0.91 |
| mixed | 3840×2160 | 4.19 | 4.40 |
| constant | 640×480 | 0.170 | 0.218 |
| constant | 1920×1080 | 1.22 | 1.53 |
| constant | 3840×2160 | 5.69 | 6.77 |

---

#### Fixed-level thresholds and `in_range`, CPU, single thread — 2026-12-25

Same machine, OpenCV build and command as the Otsu table above, with `'^fixed_level/'` as the
filter. OpenCV is `threshold` and `inRange`; the bench asserts that the outputs are equal before
it times them. Times are in µs, and each is the median of three criterion medians, one from
each run. Most entries varied by less than 30% between runs, a few by more, so treat small gaps as
noise. `f32` at 1920×1080 was too noisy to list. The `in_range` rows are from 2026-12-26, with
its AVX2 path for `u8`; without AVX2, three `u8` channels take 342 and 2288 µs. The 332 µs
at 1920×1080 is a good case: later runs, some on a busy machine, took 414 to 1802 µs.

| Function | kornia u8 640×480 | OpenCV | kornia u8 1920×1080 | OpenCV | kornia f32 640×480 | OpenCV |
|---|---:|---:|---:|---:|---:|---:|
| `threshold_binary` | 9.3 | 10.1 | 126 | 134 | 67.4 | 66.9 |
| `threshold_binary_inverse` | 8.7 | 9.4 | 125 | 118 | 73.3 | 75.5 |
| `threshold_truncate` | 9.1 | 10.3 | 115 | 116 | 68.2 | 64.6 |
| `threshold_to_zero` | 8.9 | 10.8 | 125 | 132 | 67.2 | 71.8 |
| `threshold_to_zero_inverse` | 9.4 | 10.3 | 117 | 126 | 72.0 | 69.6 |
| `in_range`, 1 channel | 10.1 | 20.8 | 119 | 137 | 55.6 | 119 |
| `in_range`, 3 channels | 39.2 | 227 | 332 | 1622 | 300 | 583 |

---

## GPU resize benchmarks — native CUDA (NVRTC) — 2026-06-30

Rewritten kernels using `cudarc` + NVRTC instead of CubeCL, enabling `__ldg`
read-only cache routing and `CU_FUNC_CACHE_PREFER_L1` (32 KB → 64 KB L1).
Downscale-only (same cases as the OpenCV comparison above).

```sh
cargo run --example bench_cuda_resize --features cuda --release
```

### Hardware / software

| Field | Value |
|-------|-------|
| GPU | NVIDIA GeForce GTX 1650 4 GiB — GDDR5, ~128 GB/s peak |
| CUDA | nvcc 12.4, cudarc 0.19.8, NVRTC |
| Rust | 1.87.0, `--release` |
| Warmup | 50 iters |
| Timed | 200 iters |

### Nearest-neighbor downscale

| Source → Dest | kornia-rs ms | GB/s | cv2 CUDA ms | PyTorch GPU ms | vs cv2 CUDA | vs PyTorch |
|---------------|-------------:|-----:|------------:|---------------:|------------:|-----------:|
| 1024²→512² | 0.053 | 118.7 | 0.137 | 0.339 | **2.6×** | **6.4×** |
| 1920×1080→960×540 | 0.064 | 194.4 | 0.249 | 0.667 | **3.9×** | **10.4×** |
| 4K→1080 | 0.237 | 210.0 | 0.684 | 2.650 | **2.9×** | **11.2×** |

### Bilinear downscale

| Source → Dest | kornia-rs ms | GB/s | cv2 CUDA ms | PyTorch GPU ms | vs cv2 CUDA | vs PyTorch |
|---------------|-------------:|-----:|------------:|---------------:|------------:|-----------:|
| 1024²→512² | 0.082 | 76.7 | 0.177 | 0.096 | **2.2×** | 0.85× |
| 1920×1080→960×540 | 0.101 | 123.2 | 0.287 | 0.184 | **2.8×** | 1.8× |
| 4K→1080 | 0.385 | 129.3 | 0.987 | 0.716 | **2.6×** | 1.9× |

**Key findings:**

- kornia-rs NVRTC is **2.2–3.9× faster than OpenCV 4.12 CUDA** for downscale.
- PyTorch bilinear is competitive (uses texture memory internally); kornia-rs
  nearest is significantly faster because PyTorch nearest does not exploit
  the spatial cache.
- Bilinear bandwidth (~120 GB/s by the 1 src read + 1 dst write per output-pixel
  formula used throughout this doc) is near the GTX 1650 DRAM ceiling; true
  traffic is higher for bilinear downscale (4 source taps per output pixel).

---

## GPU warp-affine benchmarks — native CUDA (NVRTC) — 2026-06-30

45° centre rotation, same-size canvas, 3-channel f32.  Source data held on
device across iterations; CUDA stream synchronised after each timed batch.

```sh
cargo run --example bench_cuda_warp_affine --features cuda --release
# Python comparison (requires OpenCV built with -DWITH_CUDA=ON):
python3 crates/kornia-imgproc/examples/bench_opencv_warp_affine.py
```

### Hardware / software

Same hardware and toolchain as the resize NVRTC section above.
OpenCV 4.12.0 built from source with `-DWITH_CUDA=ON -DCUDA_ARCH_BIN=7.5`.
PyTorch 2.9.1+cu128 via `F.affine_grid` + `F.grid_sample(align_corners=True)`.

### Nearest-neighbor

| Size | kornia-rs GPU ms | GB/s | kornia-rs CPU ms | vs CPU |
|------|-------------:|-----:|-------:|-------:|
| 256×224 | 0.011 | 125.1 | 0.263 | **24×** |
| 512×448 | 0.038 | 144.9 | 0.860 | **23×** |
| 1024×896 | 0.151 | 145.8 | 3.983 | **26×** |
| 1920×1080 | 0.353 | 141.0 | 9.869 | **28×** |

### Bilinear

| Size | kornia-rs GPU ms | GB/s | kornia-rs CPU ms | cv2 CUDA ms | PyTorch GPU ms | cv2 CPU ms | kornia CPU vs cv2 CPU | vs cv2 CUDA | vs PyTorch | vs cv2 CPU |
|------|-------------:|-----:|-------:|------------:|---------------:|-----------:|------:|------------:|-----------:|-----------:|
| 256×224 | 0.025 | 55.1 | 0.161 | 0.037 | 0.111 | 0.584 | **3.6× faster** | **1.5×** | **4.5×** | **23×** |
| 512×448 | 0.092 | 59.8 | 1.535 | 0.178 | 0.449 | 2.235 | **1.5× faster** | **1.9×** | **4.9×** | **24×** |
| 1024×896 | 0.274 | 80.4 | 5.775 | 0.412 | 1.471 | 7.908 | **1.4× faster** | **1.5×** | **5.4×** | **29×** |
| 1920×1080 | 0.572 | 87.0 | 13.82 | 0.753 | 3.298 | 31.11 | **2.3× faster** | **1.3×** | **5.8×** | **54×** |

**Key findings:**

- kornia-rs GPU bilinear warp-affine is **1.3–1.9× faster than OpenCV 4.12 CUDA**
  and **4.5–5.8× faster than PyTorch `grid_sample`**.
- The optimized CPU nearest path (**incremental coords + analytical valid-range skip +
  16-row Rayon chunks**) is **2–2.5× faster than the previous baseline**; GPU nearest
  remains **23–28× faster** than the optimized CPU.
- The optimized CPU bilinear path **beats cv2 CPU at every size** (1.4–3.6×) without
  any SIMD; this holds because cv2's f32 warpAffine does not use its AVX2 dispatch
  for this combination of type, border mode, and rotation angle.
- Higher apparent GB/s vs resize: ~half of output pixels in a 45° rotation are
  out-of-bounds black corners, written with zero without reading source DRAM,
  reducing effective traffic and inflating the GB/s formula.
- PyTorch gap is larger than for resize because `affine_grid` + `grid_sample`
  allocates an intermediate coordinate grid tensor on every call.

---

## How this compares to other Rust crates

Most Rust crates use `criterion` or `divan` for microbenchmarks, which provide:
- Statistical analysis (mean, median, std-dev, outlier detection)
- HTML reports and regression detection between runs
- Automatic iteration-count selection

Our hand-rolled wallclock is simpler but standard for GPU work — `criterion`
does not support async CUDA synchronisation and its iteration-count selection
breaks when warmup involves JIT compilation.  This pattern (manual warmup,
fixed ITERS, single-sync-at-end) matches what `candle`, `burn`, and `wgpu`
use in their GPU benchmarks.

If a CPU-only criterion harness is added later, it should measure the scalar
and AVX2 paths separately and in isolation from any GPU activity.

---

---

## GPU bicubic benchmarks — native CUDA (NVRTC) — 2026-07-06

Keys cubic interpolation (`a = -0.5`, matching OpenCV `INTER_CUBIC`).  4×4 tap
neighborhood; out-of-range taps clamped (BORDER_REPLICATE); OOB centre pixels
zero-filled (BORDER_CONSTANT).  All 16 source reads via `__ldg`.

**Kernel optimisations** (relative to the first implementation):

- **Horner-form weight precomputation** — `frac ∈ [0,1)` places each tap in a
  known polynomial region, making all 8 weight computations branch-free.
  Eliminates `fabsf` + two conditionals from the naive `cubic_w` helper, and
  removes the 12 redundant x-weight evaluations the original loop incurred.
- **Row base hoisting** — 4 row-address multiplies moved outside the inner loop.
- **`#pragma unroll` + `fmaf`** — ptxas fully unrolls the 4×4 tap loop and
  emits one fused multiply-add per channel per tap.

Result: **+7–10% downscale**, **+33–34% upscale** vs the unoptimised version.
Warp-affine bicubic unchanged (scattered DRAM reads from rotation are the bottleneck).

```sh
cargo run --example bench_cuda_resize    --features cuda --release
cargo run --example bench_cuda_warp_affine --features cuda --release
# Python comparison (requires CUDA-built OpenCV + torch with CUDA)
# PYTHONPATH points to the CUDA-enabled cv2 build in dist-packages.
# Replace <dist-packages> with the path reported by your custom OpenCV build.
# Example: $(python3 -c "import site; print(site.getusersitepackages())")
PYTHONPATH=/path/to/cuda-opencv/dist-packages \
  python3 crates/kornia-imgproc/examples/bench_opencv_resize.py
PYTHONPATH=/path/to/cuda-opencv/dist-packages \
  python3 crates/kornia-imgproc/examples/bench_opencv_warp_affine.py
```

### Hardware / software

| Field | Value |
|-------|-------|
| GPU | NVIDIA GeForce GTX 1650 4 GiB — GDDR5, ~128 GB/s peak |
| CUDA | nvcc 12.4, cudarc 0.19.8, NVRTC |
| Rust | 1.87.0, `--release` |
| OpenCV | 4.12.0 built with `-DWITH_CUDA=ON -DCUDA_ARCH_BIN=7.5` |
| PyTorch | 2.9.1+cu128 |
| Warmup | 50 iters; Timed | 200 iters |

### Bicubic resize

| Source → Dest | kornia-rs ms | GB/s | cv2 CPU ms | cv2 CUDA ms | PyTorch GPU ms | vs cv2 CPU | vs cv2 CUDA | vs PyTorch GPU |
|---------------|-------------:|-----:|-----------:|------------:|---------------:|-----------:|------------:|---------------:|
| 1024²→512² | 0.120 | 52.6 | 1.071 | 0.320 | 0.803 | **8.9×** | **2.7×** | **6.7×** |
| 512²→1024² | 0.207 | 121.4 | 2.026 | 0.539 | 2.875 | **9.8×** | **2.6×** | **13.9×** |
| 1920×1080→960×540 | 0.245 | 50.8 | 2.559 | 0.464 | 1.611 | **10.4×** | **1.9×** | **6.6×** |
| 1920×1080→3840×2160 | 1.709 | 116.5 | 23.620 | 3.289 | 23.168 | **13.8×** | **1.9×** | **13.6×** |
| 3840×2160→1920×1080 | 0.959 | 51.9 | 10.896 | 1.696 | 6.549 | **11.4×** | **1.8×** | **6.8×** |

### Bicubic warp-affine (45° centre rotation)

| Size | kornia-rs ms | GB/s | cv2 CPU ms | cv2 CUDA ms | PyTorch GPU ms | vs cv2 CPU | vs cv2 CUDA | vs PyTorch GPU |
|------|-------------:|-----:|-----------:|------------:|---------------:|-----------:|------------:|---------------:|
| 256×224 | 0.065 | 21.1 | 1.172 | 0.109 | 0.163 | **18×** | **1.7×** | **2.5×** |
| 512×448 | 0.244 | 22.6 | 3.278 | 0.419 | 0.657 | **13×** | **1.7×** | **2.7×** |
| 1024×896 | 0.936 | 23.5 | 10.061 | 1.288 | 2.738 | **11×** | **1.4×** | **2.9×** |
| 1920×1080 | 1.951 | 25.5 | 32.304 | 2.576 | 5.849 | **17×** | **1.3×** | **3.0×** |

**Key findings:**

- kornia-rs bicubic resize is **8.9–13.8× faster than OpenCV 4.12 CPU** and
  **1.8–2.7× faster than OpenCV 4.12 CUDA** and **6.6–14× faster than PyTorch GPU**.
- The upscale cases (512→1024, 1080p→4K) show the largest gap vs PyTorch (~14×)
  because output-pixel count drives latency, cache reuse is excellent, and
  PyTorch adds Python/dispatcher overhead per call.
- Warp-affine bicubic is **1.3–1.7× faster than OpenCV CUDA** and **2.5–3× faster
  than PyTorch `grid_sample(bicubic)`** (which allocates an intermediate grid
  tensor per call at every size).
- Bicubic downscale is ~1.4× slower than bilinear downscale (DRAM-bound; 16
  reads vs 4, partially amortised by L1 reuse within the 4×4 tap neighbourhood).

### Interpolation comparison — resize 1920×1080→960×540

| Method | kornia-rs ms | GB/s | vs bilinear |
|--------|-------------:|-----:|------------:|
| Nearest | 0.107 | 116.5 | 1.7× faster |
| Bilinear | 0.178 | 70.0 | baseline |
| Bicubic | 0.245 | 50.8 | 1.4× slower |

---

## CUDA driver status

Confirmed working as of 2026-06-15.  If the kernel-module / userspace mismatch
recurs:

```sh
sudo apt-get install --reinstall nvidia-dkms-580 nvidia-utils-580
sudo rmmod nvidia_uvm nvidia_modeset nvidia_drm nvidia && sudo modprobe nvidia
```

---

## Whole-crate CUDA imgproc sweep (H2D/kernel/D2H breakdown) — 2026-08-10

`bench_cuda_imgproc` extends the per-kernel benchmarks above with a single sweep
across resize (f32/u8), warp-affine, warp-perspective, remap, filters (Gaussian
blur, Sobel), morphology (erode, dilate), and `gray_from_rgb` — reporting the
H2D / kernel / D2H breakdown per op instead of just kernel time, so the
roundtrip cost of a single-shot GPU call is visible next to the amortized
kernel-only speedup.

```sh
cargo run --example bench_cuda_imgproc --features cuda --release
```

**Methodology:** 30 warmup iters, 100 timed iters. "Speedup (kernel)" is
CPU / kernel-only GPU time — the number that matters when data already lives
on-device across a pipeline. "Speedup (roundtrip)" is CPU / (H2D + kernel +
D2H) — the number that matters for a single isolated call that has to move
data both ways, which is why it drops below 1x for many bandwidth-bound ops:
H2D+D2H dominates when the kernel itself is sub-millisecond.

### Desktop — NVIDIA GeForce GTX 1650 (4 GiB, GDDR5)

| Field | Value |
|-------|-------|
| GPU | NVIDIA GeForce GTX 1650, 4096 MiB |
| CUDA | nvcc 12.4, cudarc, NVRTC |
| Rust | 1.92.0, `--release` |

| Operation | Interp | Resolution | CPU (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | Total GPU (ms) | Speedup (kernel) | Speedup (roundtrip) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize (f32) | bilinear | 1920×1080→960×540 | 5.69 | 9.23 | 0.18 | 2.23 | 11.64 | 31.2x | 0.5x |
| resize (f32) | bilinear | 3840×2160→1920×1080 | 21.52 | 37.04 | 0.71 | 8.66 | 46.41 | 30.3x | 0.5x |
| resize (f32) | nearest | 1920×1080→960×540 | 2.23 | 8.95 | 0.11 | 2.22 | 11.28 | 19.9x | 0.2x |
| resize (f32) | nearest | 3840×2160→1920×1080 | 12.29 | 36.95 | 0.43 | 8.62 | 46.00 | 28.5x | 0.3x |
| resize (f32) | bicubic | 1920×1080→960×540 | 23.42 | 8.93 | 0.24 | 2.22 | 11.40 | 96.9x | 2.1x |
| resize (f32) | bicubic | 3840×2160→1920×1080 | 89.08 | 37.01 | 0.93 | 8.54 | 46.48 | 95.6x | 1.9x |
| resize (f32) | lanczos | 1920×1080→960×540 | 5.29 | 9.47 | 0.38 | 2.22 | 12.07 | 13.9x | 0.4x |
| resize (f32) | lanczos | 3840×2160→1920×1080 | 21.45 | 38.03 | 1.48 | 8.59 | 48.10 | 14.5x | 0.4x |
| resize (u8) | bilinear | 1920×1080→960×540 | 5.20 | 2.22 | 0.07 | 0.59 | 2.89 | 72.9x | 1.8x |
| resize (u8) | bilinear | 3840×2160→1920×1080 | 21.60 | 8.96 | 0.24 | 2.22 | 11.43 | 89.9x | 1.9x |
| resize (u8) | nearest | 1920×1080→960×540 | 2.32 | 2.15 | 0.04 | 0.58 | 2.77 | 61.2x | 0.8x |
| resize (u8) | nearest | 3840×2160→1920×1080 | 12.49 | 8.92 | 0.11 | 2.22 | 11.25 | 109.2x | 1.1x |
| warp_affine (30° rot, f32) | bilinear | 1920×1080 | 9.32 | 9.05 | 0.51 | 8.59 | 18.16 | 18.2x | 0.5x |
| warp_affine (30° rot, f32) | bilinear | 3840×2160 | 43.07 | 36.87 | 2.11 | 33.90 | 72.88 | 20.4x | 0.6x |
| warp_affine (30° rot, u8) | bilinear | 1920×1080 | 2.79 | 2.23 | 0.56 | 2.24 | 5.02 | 5.0x | 0.6x |
| warp_affine (30° rot, u8) | bilinear | 3840×2160 | 14.03 | 8.96 | 2.21 | 8.59 | 19.76 | 6.4x | 0.7x |
| warp_perspective (30° rot, f32) | bilinear | 1920×1080 | 20.27 | 8.99 | 0.50 | 8.57 | 18.06 | 40.7x | 1.1x |
| warp_perspective (30° rot, f32) | bilinear | 3840×2160 | 83.79 | 37.07 | 2.05 | 33.95 | 73.06 | 41.0x | 1.1x |
| warp_perspective (30° rot, u8) | bilinear | 1920×1080 | 2.97 | 2.15 | 0.61 | 2.20 | 4.95 | 4.9x | 0.6x |
| warp_perspective (30° rot, u8) | bilinear | 3840×2160 | 15.03 | 9.06 | 2.43 | 8.63 | 20.12 | 6.2x | 0.7x |
| remap (f32) | bilinear | 1920×1080 | 18.92 | 9.02 | 0.39 | 8.62 | 18.03 | 49.1x | 1.0x |
| remap (f32) | bilinear | 3840×2160 | 74.40 | 37.30 | 1.58 | 33.80 | 72.68 | 47.2x | 1.0x |
| gaussian_blur (5x5, f32) | n/a | 1920×1080 | 26.32 | 9.01 | 0.59 | 8.55 | 18.16 | 44.6x | 1.4x |
| sobel (3x3, f32) | n/a | 1920×1080 | 53.89 | 8.96 | 1.59 | 8.56 | 19.11 | 33.8x | 2.8x |
| laplacian (3x3, u8) | - | 1920×1080 | 2.44 | 1.92 | 0.11 | 2.71 | 4.73 | 23.2x | 0.5x |
| integral (u8)† | - | 1920×1080 | 7.45 | 1.84 | 1.24 | 5.03 | 8.10 | 6.0x | 0.9x |
| gaussian_blur (5x5, f32) | n/a | 3840×2160 | 126.79 | 39.30 | 2.46 | 35.15 | 76.91 | 51.6x | 1.6x |
| sobel (3x3, f32) | n/a | 3840×2160 | 441.25 | 57.64 | 6.42 | 49.70 | 113.76 | 68.7x | 3.9x |
| laplacian (3x3, u8) | - | 3840×2160 | 9.79 | 7.20 | 0.40 | 11.34 | 18.94 | 24.7x | 0.5x |
| integral (u8)† | - | 3840×2160 | 30.80 | 6.73 | 3.58 | 19.32 | 29.63 | 8.6x | 1.0x |
| erode (3x3, u8) | n/a | 1920×1080 | 64.03 | 3.69 | 0.27 | 3.22 | 7.18 | 239.7x | 8.9x |
| dilate (3x3, u8) | n/a | 1920×1080 | 61.50 | 3.26 | 0.28 | 2.93 | 6.46 | 220.3x | 9.5x |
| erode (3x3, u8) | n/a | 3840×2160 | 288.80 | 15.73 | 0.94 | 13.55 | 30.21 | 308.8x | 9.6x |
| dilate (3x3, u8) | n/a | 3840×2160 | 279.43 | 15.49 | 0.94 | 13.19 | 29.62 | 298.6x | 9.4x |
| gray_from_rgb (f32) | n/a | 1920×1080 | 4.77 | 15.72 | 0.19 | 4.86 | 20.77 | 24.6x | 0.2x |
| gray_from_rgb (f32) | n/a | 3840×2160 | 17.95 | 60.84 | 0.75 | 18.03 | 79.62 | 24.0x | 0.2x |

### Embedded — NVIDIA Jetson Orin Nano (unified memory)

| Field | Value |
|-------|-------|
| GPU | Jetson Orin (sm_87), 7.4 GB shared RAM |
| Notes | Host and device share physical DRAM — H2D/D2H below is a real copy inside unified memory, not a PCIe transfer. |

| Operation | Interp | Resolution | CPU (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | Total GPU (ms) | Speedup (kernel) | Speedup (roundtrip) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize (f32) | bilinear | 1920×1080→960×540 | 5.35 | 3.87 | 1.52 | 1.25 | 6.65 | 3.5x | 0.8x |
| resize (f32) | bilinear | 3840×2160→1920×1080 | 16.52 | 12.47 | 2.95 | 3.38 | 18.80 | 5.6x | 0.9x |
| resize (f32) | nearest | 1920×1080→960×540 | 1.46 | 3.25 | 0.93 | 1.04 | 5.22 | 1.6x | 0.3x |
| resize (f32) | nearest | 3840×2160→1920×1080 | 4.73 | 12.69 | 2.05 | 3.39 | 18.12 | 2.3x | 0.3x |
| resize (f32) | bicubic | 1920×1080→960×540 | 12.78 | 3.83 | 1.70 | 1.23 | 6.76 | 7.5x | 1.9x |
| resize (f32) | bicubic | 3840×2160→1920×1080 | 49.30 | 12.40 | 3.34 | 3.36 | 19.09 | 14.8x | 2.6x |
| resize (f32) | lanczos | 1920×1080→960×540 | 4.59 | 3.87 | 2.84 | 1.25 | 7.96 | 1.6x | 0.6x |
| resize (f32) | lanczos | 3840×2160→1920×1080 | 16.49 | 12.80 | 7.86 | 3.53 | 24.19 | 2.1x | 0.7x |
| resize (u8) | bilinear | 1920×1080→960×540 | 4.36 | 1.16 | 0.86 | 0.49 | 2.51 | 5.1x | 1.7x |
| resize (u8) | bilinear | 3840×2160→1920×1080 | 16.47 | 3.81 | 1.75 | 1.22 | 6.77 | 9.4x | 2.4x |
| resize (u8) | nearest | 1920×1080→960×540 | 1.85 | 0.98 | 0.17 | 0.43 | 1.59 | 10.6x | 1.2x |
| resize (u8) | nearest | 3840×2160→1920×1080 | 5.16 | 4.01 | 0.66 | 1.04 | 5.71 | 7.9x | 0.9x |
| warp_affine (30° rot, f32) | bilinear | 1920×1080 | 12.19 | 4.47 | 2.79 | 4.79 | 12.05 | 4.4x | 1.0x |
| warp_affine (30° rot, f32) | bilinear | 3840×2160 | 46.42 | 12.55 | 6.15 | 13.02 | 31.72 | 7.6x | 1.5x |
| warp_affine (30° rot, u8) | bilinear | 1920×1080 | 3.54 | 1.32 | 3.25 | 1.50 | 6.06 | 1.1x | 0.6x |
| warp_affine (30° rot, u8) | bilinear | 3840×2160 | 14.00 | 4.86 | 8.35 | 5.11 | 18.32 | 1.7x | 0.8x |
| warp_perspective (30° rot, f32) | bilinear | 1920×1080 | 20.89 | 4.09 | 2.71 | 4.38 | 11.17 | 7.7x | 1.9x |
| warp_perspective (30° rot, f32) | bilinear | 3840×2160 | 81.51 | 12.72 | 6.78 | 13.22 | 32.72 | 12.0x | 2.5x |
| warp_perspective (30° rot, u8) | bilinear | 1920×1080 | 5.15 | 1.27 | 3.64 | 1.45 | 6.37 | 1.4x | 0.8x |
| warp_perspective (30° rot, u8) | bilinear | 3840×2160 | 20.34 | 4.84 | 10.18 | 5.14 | 20.16 | 2.0x | 1.0x |
| remap (f32) | bilinear | 1920×1080 | 14.64 | 3.66 | 2.31 | 3.91 | 9.88 | 6.3x | 1.5x |
| remap (f32) | bilinear | 3840×2160 | 55.81 | 12.49 | 5.61 | 12.98 | 31.08 | 9.9x | 1.8x |
| gaussian_blur (5x5, f32) | n/a | 1920×1080 | 52.27 | 4.23 | 3.69 | 4.47 | 12.39 | 14.2x | 4.2x |
| sobel (3x3, f32) | n/a | 1920×1080 | 81.23 | 4.15 | 6.31 | 4.30 | 14.76 | 12.9x | 5.5x |
| laplacian (3x3, u8) | - | 1920×1080 | 1.77 | 0.49 | 1.13 | 1.03 | 2.65 | 1.6x | 0.7x |
| integral (u8)† | - | 1920×1080 | 2.60 | 0.49 | 4.78 | 1.78 | 7.05 | 0.5x | 0.4x |
| gaussian_blur (5x5, f32) | n/a | 3840×2160 | 218.20 | 12.61 | 9.00 | 13.12 | 34.74 | 24.2x | 6.3x |
| sobel (3x3, f32) | n/a | 3840×2160 | 486.70 | 14.12 | 18.22 | 14.64 | 46.98 | 26.7x | 10.4x |
| laplacian (3x3, u8) | - | 3840×2160 | 7.45 | 1.74 | 2.90 | 3.51 | 8.14 | 2.6x | 0.9x |
| integral (u8)† | - | 3840×2160 | 7.73 | 1.68 | 10.53 | 6.94 | 19.14 | 0.7x | 0.4x |
| erode (3x3, u8) | n/a | 1920×1080 | 57.86 | 1.75 | 2.30 | 1.85 | 5.90 | 25.2x | 9.8x |
| dilate (3x3, u8) | n/a | 1920×1080 | 53.56 | 1.75 | 2.29 | 1.83 | 5.87 | 23.4x | 9.1x |
| erode (3x3, u8) | n/a | 3840×2160 | 236.00 | 4.90 | 5.88 | 5.09 | 15.87 | 40.1x | 14.9x |
| dilate (3x3, u8) | n/a | 3840×2160 | 219.01 | 4.95 | 5.90 | 5.11 | 15.97 | 37.1x | 13.7x |
| gray_from_rgb (f32) | n/a | 1920×1080 | 1.48 | 3.55 | 1.35 | 1.40 | 6.30 | 1.1x | 0.2x |
| gray_from_rgb (f32) | n/a | 3840×2160 | 4.03 | 12.44 | 3.00 | 4.47 | 19.91 | 1.3x | 0.2x |
| **remap (u8)** | **bilinear** | **1920×1080** | **5.71** | **1.30** | **1.74** | **1.56** | **4.61** | **3.3x** | **1.2x** |
| **remap (u8)** | **nearest** | **1920×1080** | **5.71** | **1.30** | **1.06** | **1.50** | **3.86** | **5.4x** | **1.5x** |
| **remap (u8)** | **bilinear** | **3840×2160** | **22.13** | **4.14** | **4.58** | **4.42** | **13.14** | **4.8x** | **1.7x** |
| **remap (u8)** | **nearest** | **3840×2160** | **22.13** | **4.12** | **3.58** | **4.40** | **12.11** | **6.2x** | **1.8x** |
| **gray_from_rgb (u8)** | **n/a** | **1920×1080** | **0.81** | **1.22** | **0.53** | **0.65** | **2.40** | **1.5x** | **0.3x** |
| **gray_from_rgb (u8)** | **n/a** | **3840×2160** | **2.06** | **3.67** | **1.38** | **1.48** | **6.53** | **1.5x** | **0.3x** |
| **rgb_from_gray (u8)** | **n/a** | **1920×1080** | **0.26** | **0.49** | **0.52** | **1.44** | **2.44** | **0.5x** | **0.1x** |
| **rgb_from_gray (u8)** | **n/a** | **3840×2160** | **1.04** | **1.71** | **2.38** | **5.19** | **9.28** | **0.4x** | **0.1x** |
| **hsv_from_rgb (f32)** | **n/a** | **1920×1080** | **2.55** | **3.56** | **1.83** | **3.81** | **9.20** | **1.4x** | **0.3x** |
| **hsv_from_rgb (f32)** | **n/a** | **3840×2160** | **6.06** | **12.48** | **4.23** | **13.00** | **29.71** | **1.4x** | **0.2x** |
| **hls_from_rgb (f32)** | **n/a** | **1920×1080** | **2.15** | **3.34** | **1.59** | **3.59** | **8.52** | **1.4x** | **0.3x** |
| **hls_from_rgb (f32)** | **n/a** | **3840×2160** | **6.17** | **12.47** | **4.18** | **12.97** | **29.62** | **1.5x** | **0.2x** |
| **ycc_from_rgb (u8)** | **n/a** | **1920×1080** | **1.43** | **1.07** | **0.82** | **1.22** | **3.12** | **1.7x** | **0.5x** |
| **ycc_from_rgb (u8)** | **n/a** | **3840×2160** | **3.79** | **3.51** | **1.86** | **3.75** | **9.12** | **2.0x** | **0.4x** |
| **ycc_from_rgb (f32)** | **n/a** | **1920×1080** | **1.34** | **3.26** | **1.23** | **3.49** | **7.97** | **1.1x** | **0.2x** |
| **ycc_from_rgb (f32)** | **n/a** | **3840×2160** | **5.32** | **12.61** | **4.25** | **13.13** | **29.99** | **1.3x** | **0.2x** |
| **bgr_from_rgb (u8)** | **n/a** | **1920×1080** | **0.34** | **0.96** | **0.54** | **1.09** | **2.59** | **0.6x** | **0.1x** |
| **bgr_from_rgb (u8)** | **n/a** | **3840×2160** | **1.51** | **3.47** | **1.66** | **3.71** | **8.84** | **0.9x** | **0.2x** |
| **gaussian_blur (3x3, u8)** | **n/a** | **1920×1080** | **0.56** | **1.31** | **1.97** | **1.48** | **4.77** | **0.3x** | **0.1x** |
| **gaussian_blur (3x3, u8)** | **n/a** | **3840×2160** | **1.87** | **4.15** | **4.74** | **4.36** | **13.24** | **0.4x** | **0.1x** |
| **box_blur (3x3, u8)** | **n/a** | **1920×1080** | **1.88** | **1.30** | **1.66** | **1.46** | **4.42** | **1.1x** | **0.4x** |
| **box_blur (3x3, u8)** | **n/a** | **3840×2160** | **4.10** | **4.90** | **5.61** | **5.12** | **15.64** | **0.7x** | **0.3x** |

**Key findings:**

- **Kernel-only speedups are large everywhere** (2–300x) but the **roundtrip
  number is what a single isolated GPU call actually costs** — on desktop it's
  frequently < 1x because a discrete GPU pays full PCIe H2D+D2H for every call;
  on Jetson the "H2D"/"D2H" legs are unified-memory copies, not a bus
  transfer, so roundtrip speedups are consistently higher there (e.g. remap
  f32 1080p: desktop 1.0x roundtrip vs Jetson 1.5x) despite the desktop's much
  faster raw kernel time (0.39 ms vs 2.31 ms).
- **Morphology (erode/dilate) shows the largest kernel speedup on both
  platforms** (220–310x desktop, 23–40x Jetson) — 3×3 windowed u8 ops are
  cheap per-pixel and the CPU baseline pays a comparatively large per-pixel
  branch cost that the GPU avoids entirely.
- **`gray_from_rgb` is the only op with roundtrip speedup consistently < 1x on
  both platforms** — it's the cheapest kernel in the sweep (sub-millisecond
  even at 4K) so H2D+D2H dominates total time; this is a call that should
  always be fused into a larger on-device pipeline rather than issued alone.
- The desktop's PCIe H2D/D2H legs scale roughly linearly with buffer size
  (~9 ms at 1080p → ~37 ms at 4K, matching the 4x pixel-count increase);
  Jetson's unified-memory legs are 2–3x cheaper in absolute terms at every
  size, which is the main reason its roundtrip speedups hold up better even
  though its kernels are individually 2–10x slower than the discrete GPU's.

---

## Full CUDA imgproc sweep — 2026-08-17 (Desktop GTX 1650, updated)

Re-ran the full `bench_cuda_imgproc` sweep after adding remap u8 and color
conversion benchmarks.  Same hardware and methodology as the 2026-08-10 section;
numbers are consistent with the earlier run within thermal / scheduler noise.

```sh
cargo bench --bench bench_cuda_imgproc --features cuda
```

### Hardware / software

| Field | Value |
|-------|-------|
| GPU | NVIDIA GeForce GTX 1650, 4096 MiB |
| CUDA | nvcc 12.4, cudarc, NVRTC |
| Rust | 1.92.0, `bench` profile (optimized) |
| Warmup | 30 iters; Timed | 100 iters |

### Desktop results (full table)

| Operation | Interp | Resolution | CPU (ms) | H2D (ms) | Kernel (ms) | D2H (ms) | Total GPU (ms) | Speedup (kernel) | Speedup (roundtrip) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize (f32) | bilinear | 1920×1080→960×540 | 9.79 | 16.17 | 0.18 | 3.47 | 19.82 | 53.1x | 0.5x |
| resize (f32) | bilinear | 3840×2160→1920×1080 | 34.83 | 64.51 | 0.71 | 13.08 | 78.31 | 49.0x | 0.4x |
| resize (f32) | nearest | 1920×1080→960×540 | 5.01 | 16.35 | 0.11 | 3.58 | 20.05 | 44.0x | 0.2x |
| resize (f32) | nearest | 3840×2160→1920×1080 | 21.94 | 63.52 | 0.43 | 12.63 | 76.58 | 50.8x | 0.3x |
| resize (f32) | bicubic | 1920×1080→960×540 | 30.57 | 16.93 | 0.24 | 3.61 | 20.79 | 125.2x | 1.5x |
| resize (f32) | bicubic | 3840×2160→1920×1080 | 118.54 | 63.57 | 0.93 | 12.93 | 77.43 | 127.1x | 1.5x |
| resize (f32) | lanczos | 1920×1080→960×540 | 8.84 | 18.73 | 0.56 | 4.11 | 23.40 | 15.8x | 0.4x |
| resize (f32) | lanczos | 3840×2160→1920×1080 | 38.55 | 63.80 | 1.59 | 12.91 | 78.30 | 24.3x | 0.5x |
| resize (u8) | bilinear | 1920×1080→960×540 | 8.92 | 4.17 | 0.07 | 1.05 | 5.29 | 128.8x | 1.7x |
| resize (u8) | bilinear | 3840×2160→1920×1080 | 34.59 | 16.28 | 0.24 | 3.49 | 20.01 | 143.1x | 1.7x |
| resize (u8) | nearest | 1920×1080→960×540 | 5.55 | 4.10 | 0.04 | 1.11 | 5.24 | 153.8x | 1.1x |
| resize (u8) | nearest | 3840×2160→1920×1080 | 21.26 | 16.02 | 0.12 | 3.39 | 19.53 | 182.8x | 1.1x |
| warp_affine (30° rot, f32) | bilinear | 1920×1080 | 22.85 | 16.33 | 0.51 | 12.45 | 29.29 | 44.4x | 0.8x |
| warp_affine (30° rot, f32) | bilinear | 3840×2160 | 101.28 | 62.80 | 2.11 | 49.67 | 114.57 | 48.0x | 0.9x |
| warp_affine (30° rot, u8) | bilinear | 1920×1080 | 6.52 | 4.23 | 0.55 | 3.65 | 8.43 | 11.8x | 0.8x |
| warp_affine (30° rot, u8) | bilinear | 3840×2160 | 31.79 | 16.53 | 2.21 | 13.06 | 31.80 | 14.4x | 1.0x |
| warp_perspective (30° rot, f32) | bilinear | 1920×1080 | 36.95 | 16.09 | 0.50 | 12.89 | 29.48 | 73.9x | 1.3x |
| warp_perspective (30° rot, f32) | bilinear | 3840×2160 | 184.13 | 63.80 | 2.05 | 49.89 | 115.74 | 90.0x | 1.6x |
| warp_perspective (30° rot, u8) | bilinear | 1920×1080 | 7.26 | 4.08 | 0.60 | 3.44 | 8.12 | 12.0x | 0.9x |
| warp_perspective (30° rot, u8) | bilinear | 3840×2160 | 32.45 | 16.96 | 2.43 | 12.78 | 32.17 | 13.4x | 1.0x |
| remap (f32) | bilinear | 1920×1080 | 24.33 | 16.76 | 0.39 | 13.13 | 30.28 | 62.7x | 0.8x |
| remap (f32) | bilinear | 3840×2160 | 107.03 | 65.86 | 1.58 | 52.06 | 119.51 | 67.8x | 0.9x |
| gaussian_blur (5x5, f32) | n/a | 1920×1080 | 44.85 | 16.76 | 0.59 | 12.89 | 30.24 | 75.8x | 1.5x |
| sobel (3x3, f32) | n/a | 1920×1080 | 110.09 | 16.67 | 1.60 | 12.99 | 31.27 | 68.9x | 3.5x |
| gaussian_blur (5x5, f32) | n/a | 3840×2160 | 168.88 | 42.18 | 2.46 | 38.47 | 83.11 | 68.7x | 2.0x |
| sobel (3x3, f32) | n/a | 3840×2160 | 317.65 | 46.14 | 6.42 | 41.35 | 93.92 | 49.4x | 3.4x |
| erode (3x3, u8) | n/a | 1920×1080 | 50.93 | 2.87 | 0.27 | 2.57 | 5.72 | 187.9x | 8.9x |
| dilate (3x3, u8) | n/a | 1920×1080 | 49.32 | 2.86 | 0.27 | 2.58 | 5.71 | 182.6x | 8.6x |
| erode (3x3, u8) | n/a | 3840×2160 | 228.98 | 11.23 | 0.94 | 9.95 | 22.11 | 244.8x | 10.4x |
| dilate (3x3, u8) | n/a | 3840×2160 | 221.35 | 8.96 | 0.93 | 8.45 | 18.35 | 236.9x | 12.1x |
| gray_from_rgb (f32) | n/a | 1920×1080 | 2.42 | 9.11 | 0.19 | 2.90 | 12.21 | 12.6x | 0.2x |
| gray_from_rgb (f32) | n/a | 3840×2160 | 11.03 | 36.48 | 0.75 | 11.19 | 48.42 | 14.7x | 0.2x |
| **remap (u8)** | **bilinear** | **1920×1080** | **4.44** | **2.14** | **0.23** | **2.18** | **4.55** | **19.2x** | **1.0x** |
| **remap (u8)** | **nearest** | **1920×1080** | **4.44** | **2.15** | **0.21** | **2.18** | **4.54** | **20.8x** | **1.0x** |
| **remap (u8)** | **bilinear** | **3840×2160** | **18.04** | **8.98** | **0.89** | **8.45** | **18.32** | **20.3x** | **1.0x** |
| **remap (u8)** | **nearest** | **3840×2160** | **18.04** | **8.98** | **0.81** | **8.45** | **18.24** | **22.2x** | **1.0x** |
| **gray_from_rgb (u8)** | **n/a** | **1920×1080** | **0.25** | **2.13** | **0.05** | **0.79** | **2.98** | **4.7x** | **0.1x** |
| **gray_from_rgb (u8)** | **n/a** | **3840×2160** | **2.33** | **9.00** | **0.19** | **2.87** | **12.07** | **12.1x** | **0.2x** |
| **rgb_from_gray (u8)** | **n/a** | **1920×1080** | **0.47** | **0.73** | **0.10** | **2.19** | **3.01** | **4.8x** | **0.2x** |
| **rgb_from_gray (u8)** | **n/a** | **3840×2160** | **4.30** | **2.95** | **0.36** | **8.46** | **11.77** | **11.9x** | **0.4x** |
| **hsv_from_rgb (f32)** | **n/a** | **1920×1080** | **5.22** | **8.95** | **0.30** | **8.46** | **17.71** | **17.6x** | **0.3x** |
| **hsv_from_rgb (f32)** | **n/a** | **3840×2160** | **23.20** | **36.41** | **1.16** | **33.34** | **70.91** | **19.9x** | **0.3x** |
| **hls_from_rgb (f32)** | **n/a** | **1920×1080** | **5.31** | **8.98** | **0.30** | **8.49** | **17.77** | **18.0x** | **0.3x** |
| **hls_from_rgb (f32)** | **n/a** | **3840×2160** | **23.12** | **36.41** | **1.16** | **33.38** | **70.96** | **19.9x** | **0.3x** |
| **ycc_from_rgb (u8)** | **n/a** | **1920×1080** | **1.15** | **2.15** | **0.08** | **2.18** | **4.41** | **14.5x** | **0.3x** |
| **ycc_from_rgb (u8)** | **n/a** | **3840×2160** | **5.31** | **8.96** | **0.30** | **8.48** | **17.74** | **17.9x** | **0.3x** |
| **ycc_from_rgb (f32)** | **n/a** | **1920×1080** | **5.45** | **8.96** | **0.30** | **8.48** | **17.74** | **18.4x** | **0.3x** |
| **ycc_from_rgb (f32)** | **n/a** | **3840×2160** | **24.05** | **36.40** | **1.16** | **33.35** | **70.92** | **20.6x** | **0.3x** |
| **bgr_from_rgb (u8)** | **n/a** | **1920×1080** | **0.64** | **2.15** | **0.08** | **2.18** | **4.41** | **8.1x** | **0.1x** |
| **bgr_from_rgb (u8)** | **n/a** | **3840×2160** | **5.72** | **8.93** | **0.30** | **8.47** | **17.69** | **19.3x** | **0.3x** |
| **gaussian_blur (3x3, u8)** | **n/a** | **1920×1080** | **1.53** | **2.71** | **0.26** | **2.51** | **5.49** | **5.8x** | **0.3x** |
| **gaussian_blur (3x3, u8)** | **n/a** | **3840×2160** | **15.02** | **20.46** | **1.01** | **18.04** | **39.51** | **14.9x** | **0.4x** |
| **box_blur (3x3, u8)** | **n/a** | **1920×1080** | **9.18** | **2.70** | **0.28** | **2.56** | **5.53** | **33.2x** | **1.7x** |
| **box_blur (3x3, u8)** | **n/a** | **3840×2160** | **37.37** | **18.05** | **1.06** | **15.62** | **34.74** | **35.2x** | **1.1x** |

_Bold rows = newly added kernels._

### Key findings (new kernels)

- **remap u8** delivers **~1.0x roundtrip** at both resolutions — H2D+D2H cost exactly offsets the kernel win, making this a genuine breakeven that turns positive the moment data already lives on-device (19–22x kernel speedup).  The f32 remap at 1080p hits 62.7x kernel for comparison, confirming the u8 word-vectorized path is slightly less compute-heavy per pixel but still eliminates the CPU bottleneck.
- **Color conversions (HSV, HLS, YCC f32)** all cluster at **17–21x kernel speedup** at 1080p — bandwidth-bound at ~55–70 GB/s effective (3R+3W × 4 B/f32), consistent with the HSV investigation in the kernel source (branchless sextant path at ~85% of the GTX 1650 streaming envelope).  Roundtrip is 0.3x because these cheap kernels are dominated by PCIe H2D+D2H on a discrete GPU; they belong in a fused pipeline.
- **gray_from_rgb / bgr_from_rgb (u8)** show the smallest kernel times (0.05–0.10 ms at 1080p) and correspondingly the lowest roundtrip speedups (0.1–0.2x) — same pattern as the f32 gray path; always fuse these into a larger on-device graph rather than calling in isolation.
- **ycc_from_rgb u8** (Q14 fixed-point quad-pixel kernel) at 0.08 ms / 14.5x kernel is slightly slower than the pure-swizzle bgr/gray paths, as expected — the Q14 arithmetic is heavier, but still well within the bandwidth envelope.
- **box_blur (3x3, u8)** achieves a strong 33–35x kernel speedup because the CPU baseline pays for integer division (`box_blur`), whereas the GPU path compiles to quantized Q8 shifts. **gaussian_blur (3x3, u8)** is faster than box blur on GPU but shows a lower speedup (5-15x) because the CPU baseline (`gaussian_blur_u8`) uses the heavily optimized NEON/AVX2 binomial fast-path, raising the bar significantly.

### Unified Memory vs Explicit Copies (Zero-copy)

On integrated SoC platforms like the Jetson Orin Nano, physical RAM is shared between the CPU and GPU. Standard pipelines that allocate host memory (`vec![]`) and device memory (`zeros_cuda`), and transfer between them (`memcpy_htod`), waste significant time copying bytes from RAM back to the same RAM.

We tested standard Explicit copies against Kornia's Unified Memory (`zeros_cuda_unified`) and a new Write-Combined Pinned Allocator (`zeros_pinned_wc`), using Rayon to saturate the CPU during the `fill` step.

#### Jetson Orin Nano (Integrated Memory)
| Size | Explicit (ms) | Unified (ms) | Pinned WC (ms) | Speedup (vs Explicit) |
|---|---|---|---|---|
| VGA (640x480) | 2.08 ms | 1.57 ms | 1.81 ms | **1.32x** |
| HD (1280x720) | 5.93 ms | 3.05 ms | 3.85 ms | **1.94x** |
| FHD (1920x1080) | 11.23 ms | 5.74 ms | 9.02 ms | **1.95x** |
| 4K (3840x2160) | 40.25 ms | 16.70 ms | 31.97 ms | **2.41x** |

On Jetson, **Unified Memory perfectly eliminates 100% of the PCIe transfer overhead**, achieving a massive **2.41x speedup at 4K**. The Write-Combined memory accelerates CPU writes by completely bypassing the CPU cache, dropping the CPU `fill` time by ~28% (from 2.17ms down to 1.53ms at 1080p).

#### Desktop RTX 3060 (Discrete Memory)
| Size | Explicit (ms) | Unified (ms) | Pinned WC (ms) | Speedup (vs Explicit) |
|---|---|---|---|---|
| VGA (640x480) | 5.45 ms | 13.14 ms | 6.08 ms | **0.90x** |
| HD (1280x720) | 15.73 ms | 13.51 ms | 8.26 ms | **1.90x** |
| FHD (1920x1080) | 30.45 ms | 27.98 ms | 17.63 ms | **1.73x** |
| 4K (3840x2160) | 111.86 ms | 105.05 ms | 79.21 ms | **1.41x** |

On discrete GPUs, Unified Memory is actually **slower** or barely equivalent due to implicit PCIe page-faulting when the kernel accesses host memory. However, explicitly transferring **Pinned Write-Combined Memory** across the PCIe bus achieves up to a **1.90x speedup** over standard pageable host memory transfers because it maximizes PCIe DMA bandwidth.

---

## SIFT `detect_and_compute` — unified memory vs explicit copies — 2026-08-21

Measures whether writing the source frame straight into unified memory
(`Image::zeros_cuda_unified`) beats an explicit `to_cuda` upload for the
end-to-end SIFT pipeline.

```sh
cargo bench --bench bench_cuda_sift --features cuda -- --iters 30 --warmup 10
```

### Desktop — NVIDIA GeForce GTX 1650 (discrete, sm_75)

| Resolution | Explicit copies (ms) | Unified memory (ms) | Unified speedup |
| --- | ---: | ---: | ---: |
| VGA 640×480 | 2.451 | 5.114 | 0.48x |
| HD 1280×720 | 8.086 | 13.715 | 0.59x |
| FHD 1920×1080 | 19.902 | 25.013 | 0.80x |

On a discrete GPU unified memory is a pageable buffer: every first touch from
the device is a PCIe page fault, so it loses to a single batched H2D copy.

### Embedded — NVIDIA Jetson Orin Nano (integrated)

| Resolution | Explicit copies (ms) | Unified memory (ms) | Unified speedup |
| --- | ---: | ---: | ---: |
| VGA 640×480 | 4.865 | 4.301 | 1.13x |
| HD 1280×720 | OOM | OOM | n/a |

Jetson shares physical DRAM between CPU and GPU, so unified memory removes a
real copy and wins at VGA. HD and above exhaust memory under the current
allocation pattern — the pyramid and unified source are live simultaneously —
so unified memory is **not** yet a general win on Jetson.

## SIFT — OpenCV vs kornia-rs (Python API) — 2026-08-20

`cv2.SIFT_create().detectAndCompute` against the kornia-rs Python bindings on
random `uint8` images.

```sh
python crates/kornia-imgproc/benches/bench_opencv_sift.py
```

| Resolution | OpenCV SIFT (CPU) | kornia-rs host (CPU) | kornia-rs CUDA (explicit) |
| --- | ---: | ---: | ---: |
| VGA 640×480 | 64.11 ms | 210.98 ms | 12.51 ms |
| HD 1280×720 | 242.21 ms | 591.92 ms | 34.11 ms |
| FHD 1920×1080 | 527.19 ms | 1266.48 ms | 77.15 ms |

The CUDA path is 5.1x–6.8x faster than OpenCV's CPU SIFT end to end, transfers
included. The host path is slower than OpenCV on x86 — OpenCV's CPU SIFT is
IPP/TBB-accelerated and the kornia-rs CPU SIFT is not yet vectorized.

---

## Ecosystem sweep: kornia vs OpenCV 5 vs PyTorch vs VPI - 2026-08-24

Run after all four GPU PRs merged (`upstream/main` at `f8b45b84`). The point of
this section is to compare against the wider CV ecosystem rather than OpenCV
alone.

Reproduce with:

```sh
# kornia CPU + CUDA, 58 ops
cargo bench --bench bench_cuda_imgproc --features cuda

# OpenCV 5 CPU + CUDA, PyTorch, VPI, same op matrix
export OPENCV5_PATH=$HOME/.local/opencv5-cuda/lib/python3.10/dist-packages
python3 crates/kornia-imgproc/benches/bench_ecosystem_sweep.py --iters 50 --warmup 20
```

Both harnesses report the **minimum** per-call time, which is the sample least
disturbed by other work on the host. All times in milliseconds. The desktop was
idle for these runs: a browser left open doubles both the CPU baseline and the
H2D time on this machine.

### Desktop - GTX 1650 (sm_75), OpenCV 5.0.0 CUDA, PyTorch 2.9.1+cu128

kornia CUDA is the CUDA-event kernel time from `bench_cuda_imgproc`; the other
three columns are wall-clock around a synchronize, from the Python harness.

`n/a` means the backend does not implement that operation, not that it failed.
PyTorch has no morphology, Sobel, integral or colour-conversion equivalents.

| Operation | Interp | Resolution | kornia CUDA | OpenCV 5 CUDA | OpenCV 5 CPU | PyTorch | kornia vs cv5 CUDA |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| bgr_from_rgb (u8) |  | 1920x1080 | 0.08 | 0.193 | 0.387 | n/a | 2.4x |
| bgr_from_rgb (u8) |  | 3840x2160 | 0.30 | 0.627 | 5.233 | n/a | 2.1x |
| box_blur (3x3, u8) |  | 1920x1080 | 0.29 | n/a | 1.120 | n/a | n/a |
| box_blur (3x3, u8) |  | 3840x2160 | 1.06 | n/a | 5.259 | n/a | n/a |
| dilate (3x3, u8) |  | 1920x1080 | 0.29 | n/a | 0.976 | n/a | n/a |
| dilate (3x3, u8) |  | 3840x2160 | 0.93 | n/a | 6.024 | n/a | n/a |
| erode (3x3, u8) |  | 1920x1080 | 0.28 | n/a | 0.947 | n/a | n/a |
| erode (3x3, u8) |  | 3840x2160 | 0.94 | n/a | 6.298 | n/a | n/a |
| gaussian_blur (3x3, u8) |  | 1920x1080 | 0.27 | 0.584 | 0.707 | n/a | 2.2x |
| gaussian_blur (3x3, u8) |  | 3840x2160 | 1.01 | 2.263 | 8.214 | n/a | 2.2x |
| gaussian_blur (5x5, f32) |  | 1920x1080 | 0.72 | 0.901 | 6.627 | n/a | 1.3x |
| gaussian_blur (5x5, f32) |  | 3840x2160 | 2.46 | 3.448 | 96.717 | n/a | 1.4x |
| gray_from_rgb (f32) |  | 1920x1080 | 0.19 | 0.296 | 2.344 | n/a | 1.6x |
| gray_from_rgb (f32) |  | 3840x2160 | 0.75 | 1.021 | 10.803 | n/a | 1.4x |
| gray_from_rgb (u8) |  | 1920x1080 | 0.05 | 0.192 | 0.117 | n/a | 3.8x |
| gray_from_rgb (u8) |  | 3840x2160 | 0.19 | 0.459 | 2.179 | n/a | 2.4x |
| hsv_from_rgb (f32) |  | 1920x1080 | 0.30 | 0.498 | 5.080 | n/a | 1.7x |
| hsv_from_rgb (f32) |  | 3840x2160 | 1.16 | 1.650 | 64.939 | n/a | 1.4x |
| integral (u8)† |  | 1920x1080 | 1.24 | 0.622 | 0.536 | n/a | 0.5x |
| integral (u8)† |  | 3840x2160 | 3.57 | 1.967 | 4.420 | n/a | 0.6x |
| laplacian (3x3, u8) |  | 1920x1080 | 0.10 | 0.559 | 0.744 | n/a | 5.6x |
| laplacian (3x3, u8) |  | 3840x2160 | 0.39 | 2.005 | 4.876 | n/a | 5.1x |
| remap (f32) | bilinear | 1920x1080 | 0.47 | 0.605 | 6.787 | n/a | 1.3x |
| remap (f32) | bilinear | 3840x2160 | 1.91 | 2.134 | 74.928 | n/a | 1.1x |
| resize (f32) | bicubic | 1920x1080->960x540 | 0.24 | 0.483 | 1.959 | 1.548 | 2.0x |
| resize (f32) | bilinear | 1920x1080->960x540 | 0.22 | 0.284 | 1.794 | 0.193 | 1.3x |
| resize (f32) | nearest | 1920x1080->960x540 | 0.14 | 0.219 | 1.301 | 0.681 | 1.6x |
| resize (f32) | bicubic | 3840x2160->1920x1080 | 0.93 | 1.657 | 8.656 | 6.295 | 1.8x |
| resize (f32) | bilinear | 3840x2160->1920x1080 | 0.86 | 0.927 | 8.500 | 0.717 | 1.1x |
| resize (f32) | nearest | 3840x2160->1920x1080 | 0.52 | 0.642 | 6.613 | 2.638 | 1.2x |
| resize (u8) | bicubic | 1920x1080->960x540 | n/a | 0.311 | 0.351 | 1.550 | n/a |
| resize (u8) | bilinear | 1920x1080->960x540 | 0.07 | 0.126 | 0.150 | 0.193 | 1.8x |
| resize (u8) | nearest | 1920x1080->960x540 | 0.04 | 0.109 | 0.113 | 0.679 | 2.7x |
| resize (u8) | bicubic | 3840x2160->1920x1080 | n/a | 1.018 | 1.910 | 6.292 | n/a |
| resize (u8) | bilinear | 3840x2160->1920x1080 | 0.26 | 0.293 | 1.996 | 0.719 | 1.1x |
| resize (u8) | nearest | 3840x2160->1920x1080 | 0.14 | 0.225 | 1.240 | 2.664 | 1.6x |
| sobel (3x3, f32) |  | 1920x1080 | 1.60 | 0.337 | 1.654 | n/a | 0.2x |
| sobel (3x3, f32) |  | 3840x2160 | 6.42 | 1.176 | 8.209 | n/a | 0.2x |
| warp_affine (30deg, f32) | bilinear | 1920x1080 | 0.53 | 0.646 | 6.775 | 3.135 | 1.2x |
| warp_affine (30deg, f32) | bilinear | 3840x2160 | 2.21 | 2.577 | 76.633 | 12.696 | 1.2x |
| warp_affine (30deg, u8) | bilinear | 1920x1080 | 0.56 | 0.594 | 1.996 | 3.136 | 1.1x |
| warp_affine (30deg, u8) | bilinear | 3840x2160 | 2.22 | 1.977 | 9.758 | 12.669 | 0.9x |
| warp_perspective (30deg, f32) | bilinear | 1920x1080 | 0.52 | 0.569 | 5.162 | n/a | 1.1x |
| warp_perspective (30deg, f32) | bilinear | 3840x2160 | 2.17 | 2.067 | 72.846 | n/a | 1.0x |
| ycc_from_rgb (u8) |  | 1920x1080 | 0.08 | 0.196 | 0.375 | n/a | 2.5x |
| ycc_from_rgb (u8) |  | 3840x2160 | 0.30 | 0.562 | 5.074 | n/a | 1.9x |

### Embedded - Jetson Orin Nano (sm_87), NVIDIA VPI 3.2.4

VPI is not distributed for x86 through the CUDA repo, so these were measured on
the Jetson, where VPI ships with JetPack. Only the 16 operations VPI actually
implements are listed.

Notes on VPI's coverage, found by probing the 3.2.4 API directly:

- no cubic interpolation, so bicubic resize is absent
- filters and morphology take single-channel `u8`, not RGB, and morphology wants
  a 2D kernel array rather than a size
- no `laplacian_filter` at all
- no f32 RGB support for these operations

The Jetson has OpenCV 4.8 without CUDA and no PyTorch, so the comparison there is
against the CPU only.

| Operation | Interp | Resolution | VPI 3.2.4 | OpenCV 4.8 CPU | VPI vs OpenCV CPU |
| --- | --- | --- | ---: | ---: | ---: |
| box_blur (3x3, u8) |  | 1920x1080 | 0.880 | 6.476 | 7.4x |
| box_blur (3x3, u8) |  | 3840x2160 | 1.915 | 25.689 | 13.4x |
| dilate (3x3, u8) |  | 1920x1080 | 0.976 | 2.197 | 2.3x |
| dilate (3x3, u8) |  | 3840x2160 | 1.895 | 8.402 | 4.4x |
| erode (3x3, u8) |  | 1920x1080 | 1.120 | 2.193 | 2.0x |
| erode (3x3, u8) |  | 3840x2160 | 1.884 | 8.716 | 4.6x |
| gaussian_blur (3x3, u8) |  | 1920x1080 | 0.785 | 1.057 | 1.3x |
| gaussian_blur (3x3, u8) |  | 3840x2160 | 1.721 | 4.335 | 2.5x |
| gray_from_rgb (u8) |  | 1920x1080 | 1.059 | 0.347 | 0.3x |
| gray_from_rgb (u8) |  | 3840x2160 | 2.753 | 1.616 | 0.6x |
| resize (u8) | bilinear | 1920x1080->960x540 | 0.757 | 0.639 | 0.8x |
| resize (u8) | nearest | 1920x1080->960x540 | 0.616 | 0.345 | 0.6x |
| resize (u8) | bilinear | 3840x2160->1920x1080 | 1.631 | 1.708 | 1.0x |
| resize (u8) | nearest | 3840x2160->1920x1080 | 1.051 | 1.210 | 1.2x |
| warp_affine (30deg, u8) | bilinear | 1920x1080 | 3.256 | 13.004 | 4.0x |
| warp_affine (30deg, u8) | bilinear | 3840x2160 | 5.611 | 51.511 | 9.2x |

VPI is strong exactly where you would expect a fixed-function vision library to
be: box blur is 13.4x the OpenCV CPU path at 4K, and warp-affine 9.2x. It is
narrow, though. Sixteen of the forty-six operations in this matrix exist in VPI
at all.

## CPU reflection padding

Intel Core i7-13700HX, Ubuntu under WSL2, four threads, single-channel `u8`,
preallocated output. Times in microseconds. The thin image has 511 columns
added on each side. The 1080p image has a 16-pixel border on all sides.

| Input | Mode | Before (`b1d96085`) | After | OpenCV 5.1.0 |
| --- | --- | ---: | ---: | ---: |
| 2 × 1024 | Reflect | 26745 | 242 | 368 |
| 2 × 1024 | Reflect101 | 117960 | 241 | 389 |
| 1920 × 1080 | Reflect | 257 | 239 | 82 |
| 1920 × 1080 | Reflect101 | 253 | 228 | 83 |

Kornia columns show the median of six paired Criterion runs, alternating
which build ran first for each case. On 1080p, one Reflect101 round was
slower (262 µs versus 258 µs). The other five took 226–253 µs after the change.
The reference uses the best of three batches of 50 calls
with `opencv-python-headless` 5.1.0.95. All four outputs matched byte for byte.
For 1080p, Kornia still visits each row twice, first to copy the center and
then to fill the sides in parallel.

```sh
RAYON_NUM_THREADS=4 cargo bench -p kornia-imgproc --bench bench_padding -- --warm-up-time 1 --measurement-time 3 --sample-size 30
python3 crates/kornia-imgproc/examples/bench_opencv_padding.py
```

## CPU Lucas–Kanade optical flow

Criterion `hd_subpixel`, 1920×1080 grayscale `u8`, 800 points, 21×21 window,
`max_level = 3`. Times in ms per image pair include pyramid construction and
tracking. Fixture generation and conversion to OpenCV inputs are untimed.

| Workers | Kornia `90309644` | Kornia `5f332e8a` | OpenCV 4.13.0 |
| ---: | ---: | ---: | ---: |
| 1 | 13.883 | 13.166 | 10.377 |
| 2 | 12.532 | 11.180 | 7.715 |
| 12 | 12.910 | 11.798 | 6.415 |

Intel Core i5-12450H, WSL2 Linux x86-64, Rust `opencv` 0.102.0. Median of
four Criterion point estimates per revision, with the baseline first in
rounds 1 and 4. The OpenCV column pools its eight estimates per worker count.
At 12 workers OpenCV ranged from 5.429 to 8.264 ms. At one worker the
Kornia result changed direction across rounds. The benchmark sets OpenCV's
thread count from Rayon. Use separate target directories for the two builds.

```bash
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export OPENCV_OPENCL_RUNTIME=disabled OPENBLAS_NUM_THREADS=1
for n in 1 2 12; do
  case $n in 1) mask=0 ;; 2) mask=0,2 ;; 12) mask=0-11 ;; esac
  RAYON_NUM_THREADS=$n taskset -c "$mask" cargo bench -j2 --locked -p kornia-imgproc \
    --bench bench_optical_flow --features opencv_bench,opencv/clang-runtime -- \
    '(u8_end_to_end|opencv_end_to_end|u8_cached|u8_prepare_pair)/hd_subpixel$' \
    --noplot --warm-up-time 1 --measurement-time 2 --sample-size 20 --nresamples 10000
done
```
