# cuda-oxide kernels: parity and throughput

One row per kernel (and arch), plus a short section. Method:
[`docs/cuda-oxide.md`](cuda-oxide.md). Roadmap: #1135.

| Kernel | Arch | Byte-exact vs CPU | GPU 4K (ms) | CPU 4K (ms) | vs main's NVRTC (4K) |
|---|---|---|---:|---:|---:|
| `gray_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.346 | 1.24-2.29 | 0.999 min, 0.998 median (clocks locked) |
| `sepia_from_rgb_u8` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.3884–0.3888 | 1.8053–2.0072 | 1.034× median time (unlocked) |
| `sepia_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.514 | 2.74-2.76 | 1.000 min, 0.999 median (clocks locked) |
| `bgr_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | yes (also sm_89 RTX 2000 Ada) | 0.514 | 1.23-1.27 | 1.001 min, 1.000 median (clocks locked) |
| `apply_colormap_u8` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.193 | 1.21-1.35 (1 thread) | 0.631 min, 0.631 median (clocks unlocked; 0.92 on 2026-12-09) |
| `apply_colormap_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.362 | not recorded | 0.39 median (clocks locked) |
| `rgb_from_rgba_u8` | sm_121 (RTX Spark N1X), PTX sm_75 | yes | 0.219-0.223 | 1.85-1.97 (20 threads) | 1.005 min, 0.998 median (unlocked; 0.575 median at 1080p) |
| `rgb_from_rgba_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.599 | not recorded | 0.70 median (clocks locked) |
| `rgb_from_bgra_u8` | sm_121 (RTX Spark N1X), PTX sm_75 | yes | 0.219-0.220 | 1.83-1.94 (20 threads) | 1.005 min, 0.992 median (unlocked; 0.571 median at 1080p) |
| `rgb_from_bgra_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.599-0.600 | not recorded | 0.70 median (clocks locked) |
| `rgba_from_rgb_u8` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.335-0.336 | 2.15-4.88 (20 threads) | not measured |
| `rgba_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | pending (yes on GPU Sim) | | | |
| `bgra_from_rgb_u8` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.335-0.336 | 1.97-3.64 (20 threads) | not measured |
| `bgra_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | pending (yes on GPU Sim) | | | |
| `horizontal_flip_u8_c1`, `_c3`, `_c4` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.096 (0.017 from L2), 0.287, 0.385 | 1.90, 3.43, 3.35 (16 threads) | new op, no kernel on main |
| `horizontal_flip_u8_c1`, `_c3`, `_c4` | sm_87 (Orin), PTX sm_75 | yes | 0.300 (4 px/thread, before #2083), 0.517, 0.687 | not recorded | new op, no kernel on main |
| `vertical_flip_u8` (1, 3, 4 channels) | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.096 (0.017 from L2), 0.288, 0.384 | 1.55, 2.80, 3.52 (16 threads) | new op, no kernel on main |
| `vertical_flip_u8` (1, 3, 4 channels) | sm_87 (Orin), PTX sm_75 | yes | 0.179, 0.520, 0.692 | not recorded | new op, no kernel on main |
| `adjust_brightness_f32` | sm_87 (Orin), PTX sm_75 | yes | 0.891-0.894 | 1.57-1.61 (6 threads) | new op, no kernel on main |
| `warp_affine_u8_nearest_c1`, `_c3`, `_c4` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.101, 0.445, 0.532 | not recorded | 0.97, 1.00, 1.00 median (unlocked) |
| `warp_affine_u8_nearest_c1`, `_c3`, `_c4` | sm_87 (Orin), PTX sm_75 | yes | 0.921, 1.155, 1.413 | not recorded | 0.98, 0.97, 0.96 min (unlocked) |
| `warp_affine_u8_bilinear_c1`, `_c3`, `_c4` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.504, 0.649, 0.785 | not recorded | 0.99, 0.99, 1.02 median (unlocked) |
| `hamming_nearest_two` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.478 (4096 x 4096 descriptors, whole call) | 9.59 (the same, 4 threads) | new op, no kernel on main |

## System

| | |
|---|---|
| Date | 2026-10-25 (locked-clock A/B at the PR head); earlier sittings 2026-10-14/16/24 |
| Machine | Jetson Orin Nano Engineering Reference Developer Kit Super (ga10b, sm_87) |
| L4T / CUDA / driver | R36.4.3 / 12.6.68 / 540.4.0 |
| Power mode | MAXN_SUPER (nvpmodel 2) |
| GPU clocks | locked with `jetson_clocks` for the 2026-10-25 A/B (GPU 1020 MHz, CPU 1728 MHz); earlier sittings unlocked (DVFS 306-1020 MHz) |
| rustc | 1.98.0 (kornia), nightly-2026-10-11 (kornia-oxide-kernels) |
| cuda-oxide / llc | NVIDIA/cuda-rust `6d47ae4` / nightly llvm-tools LLVM 23.1.3 (the 2026-10-14 sitting: NVlabs `f819f23` / LLVM 21.1.8) |

## `gray_from_rgb_u8`

OpenCV Q14 (`(4899 R + 9617 G + 1868 B + 8192) >> 14`), 4 px/thread: three u32
loads, one u32 store, byte tail. Replaces main's NVRTC kernel of the same name.

- **Parity:** `gray_from_rgb_u8_bit_exact` (n = 1..8, 1023, 851, 640x480,
  1920x1080+3 with a sentinel past `npixels`; images 1x1, 1x7, 7x1, 1x4099,
  4099x1, 33x17, 255x3, 1025x1, 1919x1081, 4K) and
  `gray_from_rgb_u8_degenerate_npixels`. Changing one weight (4899 -> 4900)
  fails it at n = 1023.
- **Throughput, 2026-10-14 sittings** (`benches/bench_cuda_oxide.rs`, 3 sittings; GPU kernel time, CPU = 6
  threads, NEON): 4K GPU 0.3467-0.3474 ms (95.6 GB/s, 1020 MHz, spread <=4.5%)
  vs CPU 1.45-1.71 ms; 1080p GPU 0.091 ms vs CPU 0.55-0.59 ms. 320x240 is
  launch-bound and the governor sits at 306 MHz for some sittings: do not quote.
- **vs main's NVRTC kernel, clocks locked** (`orin-test-bench.sh --base
  origin/main --cycles 4`, 2026-10-25, GPU 1020 MHz; head `593063b` vs main
  `5dcada0`, separate target dirs, binaries alternated). Min / median of the 4
  cycle minima, ms:

  | | head | main | head/main |
  |---|---:|---:|---:|
  | 3840x2160 | 0.3461 / 0.3468 | 0.3464 / 0.3475 | 0.999 / 0.998 |
  | 1920x1080 | 0.0908 / 0.0910 | 0.0909 / 0.0912 | 0.999 / 0.997 |
  | 320x240 | 0.0054 / 0.0055 | 0.0055 / 0.0056 | launch-bound |

  Per-run medians at 320x240: head 0.0057-0.0058, main 0.0056-0.0058. The run
  before (`e401290`) had head 0.0075 there in all 4 cycles with equal minima:
  `launch_map` called `device_ptr` twice more per launch for the alignment
  check, and each call waits on and records cudarc sync events. `593063b` takes
  each pointer once.
- **Same, clocks unlocked** (2026-10-24; head
  arm = `b67222b` before a test-only `mut` fix and `% 4` -> `is_multiple_of`,
  vs main `5dcada0`; separate target dirs, binaries alternated): 4K min 0.3459 vs 0.3470 ms, median of the 4 cycle minima
  0.3471 vs 0.3475 ms (0.997 min, 0.999 median); per-cycle spread <=5.1%, clock 714-1020 MHz.
  1080p and 320x240 swing with the governor (306-1020 MHz): not quoted.
- **First sitting** (2026-10-14, NVlabs `f819f23`, nightly-2026-04-03): 4K
  min 0.3464 vs 0.3469 ms (0.999).
- **After the bump to `6d47ae4`** (device-only crate, `CUDA_OXIDE_NO_FMA=1`,
  2026-10-16, clocks unlocked): parity tests pass; same loads/stores (three
  u32 + byte tail), slightly shorter index math (PTX ISA 6.3, sm_75); 4K GPU min 0.3462 ms / median 0.3467 ms (95.8
  GB/s, spread 0.2%), 1080p 0.133 ms at a 306-1020 MHz clock: unchanged.
- **After the bump to cuda-oxide v0.5.0** (`32b93c1`, stable 1.99.1, LLVM
  23.1.1, 2026-12-03, clocks locked, GPU 1020 MHz): the `gray_from_rgb_u8`
  PTX is instruction-identical to `6d47ae4`'s (14 registers, no stack) and
  parity tests pass. Rerun of `bench_cuda_oxide` against main (`1ccf397`),
  separate target dirs, binaries alternated, 3 cycles; min / median of the
  cycle minima, ms:

  | | head | main | head/main (median) |
  |---|---:|---:|---:|
  | 3840x2160 | 0.3601 / 0.3606 | 0.3548 / 0.3582 | 1.007 |
  | 1920x1080 | 0.0940 / 0.0942 | 0.0918 / 0.0929 | 1.014 |
  | 320x240 | 0.0055 / 0.0055 | 0.0054 / 0.0055 | launch-bound |

  Same code, so the gap is noise. Build with `nvcc` on `PATH`: without it
  cudarc binds the latest CUDA API and the 12.6 driver lacks
  `cuEventElapsedTime_v2`.
- **Variants tried, not kept** (same sittings, byte-exact): 1 px/thread is
  2.19x slower at 4K (0.761 ms) and 2.1x at 1080p; 8 px/thread (three u64 or
  six u32 loads, all loads first) is 0.99x at 4K and 0.99-1.00x at 1080p,
  under the 10% bar. 4 px/thread already streams at ~96 GB/s.

## `sepia_from_rgb_u8`

Each thread reads and writes three aligned words for four RGB pixels. The final
one to three pixels use byte accesses. The cuda-oxide and forced NVRTC tests
compare the Q8 transform with the public CPU function byte for byte.

On an RTX 4050 Laptop GPU (WSL, CUDA 12.6), `bench_cuda_oxide` ran the same
harness on `3cd1124` and the port, in base/head/head/base order. The two 4K
GPU medians were 0.3756 and 0.3760 ms for NVRTC and 0.3884 and 0.3888 ms for
cuda-oxide. The minima overlapped within 0.001 ms. Clocks were unlocked.

In a separate 4K color-twist comparison, the median was 0.2913 ms for the
cuda-oxide entry and 0.2826 ms for NPP 12.3.1. The maximum output difference
was one intensity level.

### Jetson Orin Nano Super, locked clocks

In the [maintainer's Orin run](https://github.com/kornia/kornia-rs/pull/1726#issuecomment-7805940323)
on 2026-12-17, all 13 cuda-oxide entries passed parity on sm_87. Both the
sepia kernel and the forced NVRTC fallback matched the CPU byte for byte.

The GPU clock was locked at 1020 MHz in `MAXN_SUPER` mode. The command
`scripts/cuda-oxide/orin-test-bench.sh --base origin/main --cycles 4`
used `main` at `535d82ce` as the NVRTC baseline. The maintainer merged that
revision into `8245dfd5` locally for the cuda-oxide run.
Each timing pair gives the minimum and median of the four cycle minima in ms.

| `sepia_from_rgb_u8` | head (oxide) | main (NVRTC) | head/main |
|---|---:|---:|---:|
| 3840x2160 | 0.5143 / 0.5144 | 0.5145 / 0.5147 | 1.000 / 0.999 |
| 1920x1080 | 0.1329 / 0.1329 | 0.1329 / 0.1329 | 1.000 / 1.000 |
| 320x240 | 0.0071 / 0.0071 | 0.0071 / 0.0071 | launch-bound |

At 4K the GPU sustained 96.7 GB/s. The CPU took 2.74–2.76 ms with six NEON
threads. The 4K median was within the 2% regression limit.

## `bgr_from_rgb_u8`

R and B swap (a pure byte permutation, also BGR -> RGB), 4 px/thread: three
u32 loads, three u32 stores, byte tail. Replaces main's NVRTC kernel of the
same name.

- **Parity:** `bgr_from_rgb_u8_bit_exact` (n = 1..8, 1023, 851, 640x480,
  1920x1080+3 with a sentinel past `3 * npixels`; images 1x1, 1x7, 7x1,
  1x4099, 4099x1, 33x17, 255x3, 1025x1, Rgb8 -> Bgr8 and Bgr8 -> Rgb8), `bgr_from_rgb_u8_degenerate_npixels`,
  `bgr_from_rgb_u8_nvrtc_fallback_bit_exact`,
  `bgr_from_rgb_u8_kernel_selection` and `bgr_from_rgb_u8_misaligned_alias`.
  Mutation check: writing `r0` where `b0` goes fails `bgr_from_rgb_u8_bit_exact`
  at n = 4 (the first full-word path).
- **Codegen:** `ptxas -v -arch=sm_87`: 16 registers, 0 bytes stack, 0 spills.
- **vs main's NVRTC kernel, clocks locked** (`orin-test-bench.sh --base
  origin/main --cycles 4`, 2026-12-17, Jetson Orin Nano Super, MAXN_SUPER, GPU
  1020 MHz; head `ea889e49` vs main `535d82ce`, separate target dirs, binaries
  alternated). Min / median of the 4 cycle minima, ms:

  | | head | main | head/main |
  |---|---:|---:|---:|
  | 3840x2160 | 0.5138 / 0.5142 | 0.5134 / 0.5141 | 1.001 / 1.000 |
  | 1920x1080 | 0.1325 / 0.1326 | 0.1325 / 0.1327 | 1.000 / 0.999 |
  | 320x240 | 0.0059 / 0.0060 | 0.0060 / 0.0060 | launch-bound |

  4K moves 96.8 GB/s; CPU (6 threads, NEON) 1.23-1.27 ms. All 13 oxide
  entries pass their parity tests on sm_87 in the same run.
- **Laptop A/B** (RTX 2000 Ada laptop, sm_89, driver 596.58, WSL2, clocks
  unlocked): `bench_cuda_oxide` built at this branch and at main (`d7a5d160`,
  NVRTC) with the same bench file, binaries alternated, 5 cycles; best time
  per arm, ms. At 4K both arms jump between ~0.241 and ~0.281 with the clock
  state, so medians are not comparable here.

  | | branch | main | branch/main |
  |---|---:|---:|---:|
  | 3840x2160 | 0.2407 | 0.2410 | 0.999 |
  | 1920x1080 | 0.0165 | 0.0166 | 0.994 |
  | 320x240 | 0.0056 | 0.0054 | launch-bound |

  A later rerun of the branch arm gave 4K 0.2412 ms and 1080p 0.0166 ms.
  The 1080p row moves ~750 GB/s, above this
  GPU's 256 GB/s DRAM peak, so it is served from the 32 MB L2; only 4K is
  DRAM-bound. The cross-library comparison on the PR rotates 8 source
  buffers, hence its slower 1080p time.

- **Against NPP and VPI** (same laptop): one process loads the shipped
  `kernels.ptx` and launches `bgr_from_rgb_u8` with kornia's grid, next to
  `nppiSwapChannels_8u_C3R_Ctx` (CUDA 13.2) and VPI 3.2.4
  `vpiSubmitConvertImageFormat` (CUDA backend). Timing as
  `bench_cuda_color_conversions` (8 rotating sources, batches of 20), the
  three arms rotated each cycle so they share the clock state; all three
  outputs byte-checked. Median of 9 cycles, ms; two runs:

  | | kornia | NPP | VPI |
  |---|---:|---:|---:|
  | 640x480 | 0.0123 / 0.0106 | 0.0156 / 0.0129 | 0.0238 / 0.0203 |
  | 1280x720 | 0.0132 / 0.0193 | 0.0320 / 0.0226 | 0.0269 / 0.0208 |
  | 1920x1080 | 0.0338 / 0.0332 | 0.0558 / 0.0562 | 0.0551 / 0.0496 |
  | 3840x2160 | 0.2463 / 0.2826 | 0.2583 / 0.2931 | 0.2654 / 0.3069 |

  The harness launches the PTX entry directly, not through
  `launch_bgr_from_rgb_u8`; its source and command are on #1660. The
  launcher costs nothing measurable at 4K: nsys on `bench_cuda_color_conversions`
  (which goes through it) shows 1.5 us between back-to-back kernels in a
  batch. Time the libraries in one process: the same nsys runs give a 4K
  kernel of 212.8 us and 237.0 us with the memory clock at 7801 and 7001 MHz,
  about 11%, more than the 4K gap between the libraries.

## `apply_colormap_u8`

Gray8 -> RGB8 through the colormap's 256 LUT words (packed `0x00BBGGRR` on the
host by `device_lut`), 4 px/thread: one u32 index load, four LUT words, three
u32 stores, byte tail. Replaces main's NVRTC kernel of the same name (1
px/thread, three byte stores), which stays, unchanged, as the fallback. When
`src` or `dst` is not 4-byte aligned (a DLPack slice at an odd offset), each
thread goes byte by byte over 4 pixels one block stride apart.

- **Parity:** `apply_colormap_u8_bit_exact` (indices 0..=255 under Jet,
  Viridis, Turbo and Twilight; n = 1..8, 255, 256, 257, 1023, 640x480 and
  1920x1080+3 with a sentinel past `3 * npixels`; images 1x1, 1x7, 7x1,
  1x4099, 4099x1, 33x17, 255x3 and 1919x1081 through device
  `apply_colormap`), `apply_colormap_u8_degenerate_npixels` (zero and
  overflowing counts return `Err`), `apply_colormap_u8_shape_mismatch`,
  `apply_colormap_u8_nvrtc_fallback_bit_exact`,
  `apply_colormap_u8_kernel_selection`, `apply_colormap_u8_misaligned_alias`
  (`src`/`dst` offsets (1, 0), (0, 1), (3, 2) and (2, 0), 2,085 pixels, both
  kernels, sentinels around `dst`) and `apply_colormap_u8_orders_streams` (the
  launch waits for a write of `src` queued on a second stream, and a read of
  `dst` on a third waits for the launch).
  Using pixel 2's LUT word for pixel 3 in the word path, or writing G into B
  in the byte path, fails `_bit_exact`; taking the word path for unaligned
  buffers faults (`CUDA_ERROR_MISALIGNED_ADDRESS`). With real PTX on sm_75 or
  newer, `_bit_exact` first checks that the launcher's selector returns the
  cuda-oxide kernel, so a failed module load can't pass as parity.
- **Codegen:** `ptxas -arch=<arch> -v` (CUDA 13.5) on `kernels.ptx`, entry
  `apply_colormap_u8`, for sm_75, sm_87 and sm_89: 22 registers, 0 bytes stack
  frame, 0 bytes spill stores and loads.
- **System:** RTX 4050 Laptop GPU (sm_89, 6 GB, on AC), driver 620.85.02, CUDA
  13.5, clocks unlocked; CPU arm i7-13620H, AVX2, 1 thread. NVML samples on
  the colormap rows of a 16-run session that day (`7893acb`): SM clock
  1470-2130 MHz (10th to 90th percentile), enforced power limit 40-46 W, with
  the power cap and thermal slowdown active for part of the runs.
- **Jetson Orin, clocks locked** (`orin-test-bench.sh --base origin/main
  --cycles 4`, 2026-12-18, sm_87, MAXN_SUPER, GPU 1020 MHz; head `8f947934` vs
  main's NVRTC kernel, separate target dirs, binaries alternated). Median of
  the 4 cycle minima, ms:

  | | head | main | head/main |
  |---|---:|---:|---:|
  | 3840x2160 | 0.3620 | 0.9183 | 0.39 |
  | 1920x1080 | 0.0956 | 0.2345 | 0.41 |
  | 320x240 | 0.0069 | 0.0083 | 0.83 |

  The unchanged `gray_from_rgb_u8` and `bgr_from_rgb_u8` rows of the same runs
  are at 1.00. All 14 oxide entries pass their parity tests on sm_87 in the
  same run.
- **vs main's NVRTC kernel, clocks unlocked** (`orin-test-bench.sh --base
  origin/main --cycles 16`, 2026-12-17; head `a81aa5e1` vs main `32f51904`,
  separate target dirs, binaries alternated). Min / median of the 16 cycle
  minima, ms:

  | | head | main | head/main |
  |---|---:|---:|---:|
  | 3840x2160 | 0.1923 / 0.1926 | 0.3049 / 0.3050 | 0.631 / 0.631 |
  | 1920x1080 | 0.0330 / 0.0330 | 0.0655 / 0.0656 | 0.504 / 0.503 |
  | 320x240 | 0.0042 / 0.0043 | 0.0051 / 0.0052 | 0.824 / 0.827 |

  The bench header names `oxide` for head's colormap kernel and `NVRTC
  fallback` for main's. The unchanged `gray_from_rgb_u8` and `bgr_from_rgb_u8`
  rows are within 0.4% of main's at 4K and 1080p. All 14 oxide entries pass
  their parity tests on sm_89 in the same run.
- **Unaligned slices.** `src` and `dst` one byte into a larger allocation,
  through the public launchers of `a81aa5e1` and main, 8 interleaved runs,
  fastest of 10 rounds of 100 launches. Median of the 8 run minima, ms (main;
  ratio):

  | offsets (`src`, `dst`) | 3840x2160 | 1920x1080 | 320x240 |
  |---|---:|---:|---:|
  | (1, 0) | 0.2507 (0.3063; 0.82) | 0.0499 (0.0625; 0.80) | 0.0052 (0.0052; 1.00) |
  | (0, 1) | 0.2588 (0.3113; 0.83) | 0.0600 (0.0650; 0.92) | 0.0054 (0.0053; 1.02) |
  | (1, 1) | 0.2535 (0.3108; 0.82) | 0.0538 (0.0624; 0.86) | 0.0053 (0.0053; 1.00) |

  With each thread on 4 pixels in a row instead, as in the word path, these
  took 0.89-0.92 ms at 4K (6 runs). Loading all four pixels before the first
  store is not a clear gain: against the kernel above, 0.89-1.04x at 4K but
  1.06-1.15x at 1080p (6 runs).
- **The 4K ratio depends on this laptop's state.** On 2026-12-09 the same
  comparison (`823a292` vs main `505e2df`) gave 0.191 vs 0.207 ms at 4K (0.92)
  and 0.0113 vs 0.0235 ms at 1080p (0.48), with 4K minima in two groups. Both
  sides of it were rebuilt and interleaved in one session on 2026-12-17 (16
  runs) with `7893acb` and main `149add3`. In that session `c5fa6d8` and
  `7893acb` were within 0.1% of each other at 4K and 1080p, and so were the two
  mains: 0.63 and 0.50. So the code on neither side changed speed; the machine
  did, for a cause not established. This kernel was faster in every session,
  by about 2x at 1080p; with locked clocks, on the Orin, it is 0.39x at 4K.
- **vs NPP and OpenCV CUDA.** NPP 13.2.0 `nppiLUTPalette_8u24u_C1R_Ctx` and
  OpenCV 5.1.0 `cv::cuda` (Arch package `opencv-cuda` 5.1.0-4), with the
  palette set to the public CPU `apply_colormap` output (Jet) for the 256x1
  image 0..=255. Each is a separate binary with this bench's protocol, timing
  the calls between CUDA events on a user stream, and its output is checked
  byte for byte against the palette. OpenCV has no CUDA `applyColorMap`, and
  its CUDA `LookUpTable` rejects a 3-channel table on a 1-channel source, so
  its arm is `cvtColor(COLOR_GRAY2RGB)` and then the LUT. The binaries were
  interleaved with this bench (`a81aa5e1`) over 8 runs, rotating the order.
  Median of the 8 run minima, ms; the factor is this kernel's time over the
  library's:

  | | this kernel | NPP | OpenCV CUDA, GRAY2RGB + LUT | its LUT step alone |
  |---|---:|---:|---:|---:|
  | 3840x2160 | 0.1923 | 0.2565 (0.75x) | 0.9204 (0.21x) | 0.6060 (0.32x) |
  | 1920x1080 | 0.0332 | 0.0654 (0.51x) | 0.2237 (0.15x) | 0.1552 (0.21x) |
  | 320x240 | 0.0043 | 0.0073 (0.59x) | 0.0158 (0.27x) | 0.0099 (0.43x) |

  The last column times the LUT on a source that already has 3 channels.
  Three 1-channel LUTs and a `merge` are slower (1.170 ms at 4K), and rows
  padded to 256 bytes change OpenCV's times by less than 1%.
- **vs OpenCV on the CPU** 5.1.0 (`opencv-python-headless`), on the same
  input with the same protocol in Python; both operations' outputs equal the
  CPU path's (in BGR order). Fastest cycle, ms, 1 thread / 16 threads: `applyColorMap`
  (allocates its output) 4.04 / 0.80 at 4K, 1.09 / 0.29 at 1080p, 0.169 /
  0.152 at 320x240; `LUT` on a 3-channel input into a preallocated `dst`
  9.60 / 1.55, 2.38 / 0.38, 0.087 / 0.087. kornia's CPU path (1 thread), over
  the 8 library-comparison runs: 1.22-1.26, 0.27-0.28, 0.010.

## `rgb_from_rgba_u8` and `rgb_from_bgra_u8`

4->3 channel strip (drop alpha; `bgra` also swaps R and B), 4 px/thread: aligned full quads do four `u32` loads (16 bytes), `w.swap_bytes() >> 8` for BGRA so R, G, and B sit in the low three bytes, and three `u32` stores (12 RGB bytes, dropping the top byte). For the final partial quad, or when `src` or `dst` is not 4-byte aligned (an odd-offset DLPack slice), threads fall back to a byte path (stride 1 for an aligned tail, or block-stride over 4 pixels when unaligned, as in `apply_colormap_u8`, with no early return on `q` before the branch so threads past the last quad still handle their unaligned pixels). Replaces main's 1 px/thread NVRTC kernels as default while keeping them as fallbacks; the `_bg_` alpha-blend variants remain on NVRTC (#1591).

- **Codegen (`ptxas -v`, `sm_75`/`sm_87`/`sm_89`):** both `rgb_from_rgba_u8` and `rgb_from_bgra_u8` use 14 registers, 0 bytes stack frame, and 0 spill stores/loads.
- **Parity:** `rgb_from_rgba_u8_bit_exact`, `rgb_from_bgra_u8_bit_exact`, `*_nvrtc_fallback_bit_exact`, `rgb_from_rgba_u8_degenerate_npixels`, `rgb_from_rgba_u8_kernel_selection`, `rgb_from_rgba_u8_misaligned_alias`, `rgb_from_rgba_u8_orders_streams`, and `rgb_from_rgba_u8_shape_and_residency` pass against public CPU `rgb_from_rgba` / `rgb_from_bgra`; `orin-test-bench.sh` passes all 17 PTX entries on `sm_121`, and maintainer Orin (`sm_87`) tests pass sizes, tails, all 16 offset pairs, forced fallback, and error cases.
- **vs main's NVRTC on Jetson Orin (`sm_87`, MAXN_SUPER, GPU clocks locked at 1020 MHz):** `scripts/cuda-oxide/orin-test-bench.sh --base origin/main --cycles 6` (base `2a26e203`; best cycle minimum / median of cycle medians, ms):

  | Kernel | Size | head (oxide) | main (NVRTC) | head/main |
  |---|---|---:|---:|---:|
  | `rgb_from_rgba_u8` | 1920x1080 | 0.1538 / 0.1542 | 0.2191 / 0.2196 | 0.70 |
  | `rgb_from_rgba_u8` | 3840x2160 | 0.5988 / 0.5993 | 0.8577 / 0.8593 | 0.70 |
  | `rgb_from_bgra_u8` | 1920x1080 | 0.1539 / 0.1542 | 0.2196 / 0.2202 | 0.70 |
  | `rgb_from_bgra_u8` | 3840x2160 | 0.5990 / 0.5997 | 0.8604 / 0.8611 | 0.70 |

  Unchanged kernels stayed within 0.3% of `main` in the same run.
- **vs main's NVRTC on RTX Spark N1X (`sm_121`, driver 621.14, CUDA 13.5, clocks unlocked):** `scripts/cuda-oxide/orin-test-bench.sh --base upstream/main --cycles 5` (base `eec7cfcd`, head `8e9d958f`; separate target dirs, binaries alternated; best cycle minimum / median of cycle medians, ms; 320x240 is launch-bound and omitted):

  | Kernel | Size | head (oxide) | main (NVRTC) | head/main |
  |---|---|---:|---:|---:|
  | `rgb_from_rgba_u8` | 3840x2160 | 0.2191 / 0.2230 | 0.2180 / 0.2234 | 1.005 / 0.998 |
  | `rgb_from_rgba_u8` | 1920x1080 | 0.0127 / 0.0276 | 0.0172 / 0.0480 | 0.738 / 0.575 |
  | `rgb_from_bgra_u8` | 3840x2160 | 0.2190 / 0.2200 | 0.2179 / 0.2218 | 1.005 / 0.992 |
  | `rgb_from_bgra_u8` | 1920x1080 | 0.0125 / 0.0274 | 0.0187 / 0.0480 | 0.668 / 0.571 |

  At 4K (~58 MB read+write) both paths saturate DRAM bandwidth (~265 GB/s); at 1080p unlocked clocks alternate between a boosted state (~0.013 ms oxide vs ~0.017-0.019 ms NVRTC) and a base state (~0.027-0.028 ms oxide vs ~0.048 ms NVRTC), with oxide faster in both states.
- **External GPU baselines (VPI / OpenCV CUDA / NPP):** VPI, OpenCV CUDA, and NPP were not measured.

## `rgba_from_rgb_u8` and `bgra_from_rgb_u8`

3->4 channel expansion (append alpha 255; `bgra` also swaps R and B), the inverse of `rgb_from_rgba_u8` with the same 4 px/thread layout: aligned full quads do three `u32` loads (12 RGB bytes) and four `u32` stores. The final partial quad, and every pixel when `src` or `dst` is not 4-byte aligned, take the byte path described there. The 1 px/thread NVRTC kernels of the same names remain as fallbacks.

- **Codegen (`ptxas -v`, `sm_87`):** `rgba_from_rgb_u8` uses 16 registers and `bgra_from_rgb_u8` 14; both have a 0-byte stack frame and no spills.
- **Parity:** `rgba_from_rgb_u8_bit_exact`, `bgra_from_rgb_u8_bit_exact`, `*_nvrtc_fallback_bit_exact`, `expand_u8_misaligned_alias` and `expand_u8_degenerate_npixels` pass on GPU Sim against the public CPU `rgba_from_rgb` / `bgra_from_rgb`. All but the forced-fallback tests also pass on an RTX 4050 Laptop (`sm_89`), whose driver rejects the PTX that NVRTC emits (see below).
- **Throughput on RTX 4050 Laptop (`sm_89`, driver 610.62, CUDA 13.5, clocks unlocked):** one `bench_cuda_oxide` run at `74cde3a`, 2026-12-29 (min / median of the cycle minima, ms, with their spread; CPU: 20 threads):

  | Kernel | Size | GPU | GPU spread | CPU | CPU spread |
  |---|---|---:|---:|---:|---:|
  | `rgba_from_rgb_u8` | 320x240 | 0.0104 / 0.0116 | 24.0% | 0.0665 / 0.0938 | 186.7% |
  | `rgba_from_rgb_u8` | 1920x1080 | 0.1315 / 0.1957 | 49.2% | 1.0530 / 1.2982 | 42.8% |
  | `rgba_from_rgb_u8` | 3840x2160 | 0.3351 / 0.3359 | 0.4% | 2.1531 / 4.8757 | 132.7% |
  | `bgra_from_rgb_u8` | 320x240 | 0.0102 / 0.0106 | 59.7% | 0.0495 / 0.0534 | 50.0% |
  | `bgra_from_rgb_u8` | 1920x1080 | 0.1036 / 0.1240 | 70.6% | 0.9399 / 0.9740 | 15.1% |
  | `bgra_from_rgb_u8` | 3840x2160 | 0.3348 / 0.3360 | 34.4% | 1.9738 / 3.6364 | 148.8% |

  The 4K GPU minimum and median agree within 0.4% (173 GB/s). The smaller sizes and the CPU times vary too much to compare with other runs.
- **vs main's NVRTC:** not measured. Driver 610.62 rejects the PTX that CUDA 13.5 NVRTC emits (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`), so main's kernels do not run on this laptop. The Orin cells above are left for a run of `scripts/cuda-oxide/orin-test-bench.sh --base origin/main`.
- **External GPU baselines (VPI / OpenCV CUDA / NPP):** not measured for this kernel. [`benchmark-cuda-color-conversions.md`](benchmark-cuda-color-conversions.md) has VPI times for `rgba_from_rgb_u8` next to the NVRTC kernel.

## `horizontal_flip_u8_c1`, `_c3` and `_c4`

Mirror each row of a u8 image in blocks of 32x4 threads, 8 px/thread with 1 channel and 4 with 3
or 4. When both buffers are 4-byte aligned (and, for 1 and 3 channels, the width is a multiple of
4), a thread copies two words, three words or one word per pixel, else bytes. The words of the
3-channel path are adjacent; elsewhere, what a thread copies is one block stride apart. New op: the
NVRTC fallback is new too. It copies the same units with 1 channel, and 1 px/thread with 3 or 4.

- **Codegen:** `ptxas -v -arch=sm_87`: 36, 36 and 40 registers, 0 bytes stack, 0 spills.
- **Against NPP 12.4.1** (`nppiMirror_8u_C{1,3,4}R_Ctx`; RTX 4050 Laptop, driver 581.57, WSL2,
  clocks unlocked): one process launches `kernels.ptx` with the launcher's grid and NPP in turn
  on the same buffers, and compares their outputs. 100 launches between CUDA events, best of 5
  rounds, median of 9 cycles, ms, kornia / NPP; the script is in #2018, for the 1-channel rows in
  the pull request for #2083. With 1 pair of buffers, images that fit stay in the L2 cache; with 8
  pairs in turn, the data comes from memory (12 to 24 pairs take as long). The 1-channel rows are
  medians of four runs of 2026-12-28:

  | Channels | Pairs | 1920x1080 | 1918x1080 | 3840x2160 |
  |---:|---:|---:|---:|---:|
  | 1 | 1 | 0.0084 / 0.0214 | 0.0106 / 0.0210 | 0.0168 / 0.0756 |
  | 1 | 8 | 0.0219 / 0.0360 | 0.0225 / 0.0365 | 0.0959 / 0.1385 |
  | 3 | 1 | 0.0122 / 0.0265 | 0.0232 / 0.0297 | 0.2869 / 0.2784 |
  | 3 | 8 | 0.0714 / 0.0727 | 0.0694 / 0.0716 | 0.2873 / 0.2781 |
  | 4 | 1 | 0.0165 / 0.0218 | 0.0180 / 0.0240 | 0.3849 / 0.3745 |
  | 4 | 8 | 0.0958 / 0.0932 | 0.0946 / 0.0905 | 0.3854 / 0.3745 |

  From memory, these kernels move 172-190 GB/s of a 192 GB/s peak at every size. Copies with
  1 px/thread were up to 6% faster there with 3 and 4 channels, but slower from the cache: at
  least 1.2 times as long, and 4.5 times with 1 channel at 3840x2160.
- **8 instead of 4 px/thread with 1 channel** (#2083), same method and GPU, 1080p and 4K: 0.75 to
  0.87 times as long from the cache if the width is a multiple of 4, else 0.96 to 1.00 times. From
  memory, which 4 px/thread already used fully, as long if the rows start on a 128-byte line, else
  up to 1.04 times.
- **Jetson Orin** (`sm_87`, MAXN_SUPER, clocks not locked, main at `9efdb1c0`): 4K GPU time, median
  of three runs of `bench_cuda_oxide`. With 1 channel, `horizontal_flip` still moved 4 px/thread:

  | Channels | `horizontal_flip`, ms | GB/s | `vertical_flip`, ms | GB/s |
  |---:|---:|---:|---:|---:|
  | 1 | 0.300 | 55 | 0.179 | 93 |
  | 3 | 0.517 | 96 | 0.520 | 96 |
  | 4 | 0.687 | 97 | 0.692 | 96 |
- `bench_cuda_oxide` agrees where memory is the limit: fastest cycle 0.288 and 0.385 ms at 4K
  with 3 and 4 channels. Its other GPU times are not quoted: this GPU clocks down while the CPU
  arm runs and takes 0.2-0.4 s to recover, longer than a GPU arm.

## `vertical_flip_u8`

Reverse the order of the rows of a u8 image with any number of channels, 8 bytes/thread in
blocks of 32x4. When both buffers and the row length in bytes are multiples of 4, a thread
copies two words, when they are even, four half-words, else bytes. These units are one block
stride apart. New op: the NVRTC fallback, which copies the same units, is new too.

- **Codegen:** `ptxas -v -arch=sm_87`: 36 registers, 0 bytes stack, 0 spills.
- **Against NPP 12.4.1** (`nppiMirror_8u_C{1,3,4}R_Ctx`), measured like the horizontal flips
  above, ms, kornia / NPP; the script is in the pull request that added the kernel:

  | Channels | Pairs | 1920x1080 | 1918x1080 | 1919x1080 | 3840x2160 |
  |---:|---:|---:|---:|---:|---:|
  | 1 | 1 | 0.0082 / 0.0223 | 0.0105 / 0.0211 | 0.0107 / 0.0212 | 0.0166 / 0.0761 |
  | 1 | 8 | 0.0222 / 0.0359 | 0.0225 / 0.0364 | 0.0225 / 0.0365 | 0.0958 / 0.1388 |
  | 3 | 1 | 0.0120 / 0.0264 | 0.0182 / 0.0297 | 0.0237 / 0.0300 | 0.2879 / 0.2781 |
  | 3 | 8 | 0.0718 / 0.0713 | 0.0701 / 0.0715 | 0.0702 / 0.0715 | 0.2875 / 0.2781 |
  | 4 | 1 | 0.0170 / 0.0219 | 0.0188 / 0.0240 | 0.0192 / 0.0250 | 0.4018 / 0.3884 |
  | 4 | 8 | 0.0960 / 0.0932 | 0.0938 / 0.0905 | 0.0939 / 0.0906 | 0.3841 / 0.3777 |
- **Bytes per thread:** 4 take as long as 8 from memory and up to 1.5 times as long from the
  cache. 16 need a 16-byte stack frame; they take about as long as 8 when the row length is
  even, and 1.3 to 4.0 times as long when it is odd.

## `adjust_brightness_f32`

The brightness cases use one f32 channel, factor 0.25 and clipping enabled.
They check the output against the CPU before timing and count eight bytes per
value read and written. The parity tests compare NaNs by classification and
all other values by bits, including signed zero.

- **Parity on Orin (2026-12-27, `1f130e0f`):** the four `adjust_brightness_f32` CUDA tests pass,
  with the cuda-oxide kernel and with the NVRTC fallback.
- **Against the CPU on Orin** (`sm_87`, MAXN_SUPER, clocks unlocked, other builds running on the
  machine): `bench_cuda_oxide` run three times. Fastest cycle of each run, ms:

  | Size | GPU | CPU (6 threads) | CPU / GPU | GPU clock seen (MHz) |
  |---|---:|---:|---:|---:|
  | 320x240 | 0.0220-0.0221 | 0.0184-0.0186 | 0.8 | 306 |
  | 1920x1080 | 0.2273-0.2279 | 0.4059-0.4733 | 1.8-2.1 | 306-1020 |
  | 3840x2160 | 0.8909-0.8940 | 1.5675-1.6115 | 1.8 | 1020 |

  At 320x240 the GPU stayed at its lowest clock, so that row does not show what the kernel can do.
  At 4K the kernel moves 74 GB/s; `gray_from_rgb_u8` moved 95-96 GB/s in the same runs.

## `warp_affine_u8_nearest_c1`, `_c3` and `_c4`

Per-pixel f32 coordinate, bounds test and rounded index of the CPU path, 1 px/thread in blocks of
32x8. Replaces main's NVRTC kernels of the same names, which stay as the fallback.

- **Codegen:** `ptxas -v -arch=sm_87`: 14, 18 and 14 registers, 0 bytes stack, 0 spills.
- **Against main's NVRTC kernels** (2026-12-27, RTX 4050 Laptop, driver clocks): this bench built at
  `823c32a0` and at the port, cut to these rows with the CPU timed once, six alternating runs each.
  Median of the runs' medians, ms, NVRTC / cuda-oxide:

  | Channels | 1920x1080 | 3840x2160 |
  |---:|---:|---:|
  | 1 | 0.0275 / 0.0268 | 0.1058 / 0.1028 |
  | 3 | 0.0422 / 0.0406 | 0.4572 / 0.4559 |
  | 4 | 0.0536 / 0.0527 | 0.5429 / 0.5414 |

- **On Orin** (2026-12-27, `sm_87`, MAXN_SUPER, clocks not locked, `62102f63` against `0568db82`):
  the row in the table above is the minimum over the cycles, median of six alternating runs each.
- **Not measured:** other libraries.

## `warp_affine_u8_bilinear_c1`, `_c3` and `_c4`

Valid span and Q16 coordinate of the CPU path, once per row in shared memory, then a Q10 sample,
1 px/thread. Replaces main's NVRTC kernels of the same names, which stay as the fallback.

- **Codegen:** `ptxas -v -arch=sm_87`: 24, 29 and 33 registers, 0 bytes stack, 0 spills, the same as
  main's.
- **Against main's NVRTC kernels** (2026-12-28, RTX 4050 Laptop, driver clocks): as for nearest,
  with main at `b345e3b6` and a rotation by 30 degrees. Median of the runs' medians, ms,
  NVRTC / cuda-oxide:

  | Channels | 1920x1080 | 3840x2160 |
  |---:|---:|---:|
  | 1 | 0.1281 / 0.1277 | 0.5087 / 0.5037 |
  | 3 | 0.1452 / 0.1454 | 0.6575 / 0.6490 |
  | 4 | 0.1699 / 0.1731 | 0.7711 / 0.7853 |

- **Not measured:** Jetson Orin and other libraries.

## `hamming_nearest_two`

The nearest and the second nearest of a set of 32-byte descriptors for each one of another set, by
Hamming distance. One warp per descriptor: each lane scans every 32nd candidate, then five shuffles
merge the lanes. New op: the NVRTC fallback is new too.

- **Codegen:** `ptxas -v -arch=sm_87`: 62 registers, 0 bytes stack, 0 spills.
- **Whole calls of `HammingMatcher::match_descriptors`** (2026-12-29, RTX 4050 Laptop, WSL2, driver
  clocks) against `match_descriptors` on an i7-13620H: `bench_hamming_match`, wall clock, both sets
  of the given size and on the GPU, cross-check and ratio test on, median of three runs. The last
  columns split the call, timed with a `synchronize` after the kernels; ms:

  | Descriptors | CPU, 1 / 4 threads | GPU, whole call | Kernels | Download | Filters (CPU) |
  |---:|---:|---:|---:|---:|---:|
  | 512 | 0.626 / 0.335 | 0.075 | 0.037 | 0.027 | 0.002 |
  | 1024 | 2.36 / 0.744 | 0.100 | 0.056 | 0.028 | 0.004 |
  | 4096 | 37.5 / 9.59 | 0.478 | 0.402 | 0.074 | 0.013 |
  | 16384 | not measured | 6.44 | 6.10 | 0.252 | 0.158 |
- **One thread per descriptor** instead of one warp took 5.8 times as long with 1024 descriptors
  and 2.0 times with 4096 (kernel time): it kept too few threads busy.
- **OpenCV 5.1.0** (`BFMatcher`, cross-check, same mutual pairs) on the same CPU, 1 / 4 threads:
  2.73 / 0.71, 10.5 / 2.70 and 167 / 41.7 ms. Not measured: Jetson Orin.
