# cuda-oxide kernels: parity and throughput

One row per kernel (and arch), plus a short section. Method:
[`docs/cuda-oxide.md`](cuda-oxide.md). Roadmap: #1135.

| Kernel | Arch | Byte-exact vs CPU | GPU 4K (ms) | CPU 4K (ms) | vs main's NVRTC (4K) |
|---|---|---|---:|---:|---:|
| `gray_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.346 | 1.24-2.29 | 0.999 min, 0.998 median (clocks locked) |
| `sepia_from_rgb_u8` | sm_89 (RTX 4050 Laptop), PTX sm_75 | yes | 0.3884–0.3888 | 1.8053–2.0072 | 1.034× median time (unlocked) |
| `sepia_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | yes | 0.514 | 2.74-2.76 | 1.000 min, 0.999 median (clocks locked) |
| `bgr_from_rgb_u8` | sm_87 (Orin), PTX sm_75 | yes (also sm_89 RTX 2000 Ada) | 0.514 | 1.23-1.27 | 1.001 min, 1.000 median (clocks locked) |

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
