# TSDF fusion: kornia-rs vs Open3D VoxelBlockGrid on Replica

`kornia_3d::tsdf` (`CudaTsdfVolume`, `TsdfVolume` with the `Simd` kernel)
against Open3D's tensor `VoxelBlockGrid` on CUDA and on the CPU, on two Replica scenes at
2 cm and 5 cm voxels. Tools: [`examples/tsdf_replica`](../examples/tsdf_replica)
and [`scripts/tsdf`](../scripts/tsdf).

## Setup

| | |
|---|---|
| Date | 2026-12-04 |
| Machine | Jetson Orin Nano Engineering Reference Developer Kit Super (ga10b, sm_87), 7.4 GB unified memory |
| L4T / JetPack / CUDA | R36.4.3 / 6.2 / 12.6 |
| Power mode | MAXN_SUPER (nvpmodel 2) |
| GPU clock | 1020 MHz (cur = max), checked before every run and after the last one |
| rustc | 1.99.1, release build, `--features cuda` |
| Code | kornia-rs `main` with #1605 (raycast range map); accuracy rows with #1609 (no weight cap) |
| Open3D | 0.20.0+b6c5e19, CUDA build |
| Dataset | Replica `room0` and `office0` (NICE-SLAM layout), 1200x680, first 2000 frames |

Config "Row M", both sides: truncation 4 voxels, depth max 7 m, colour
fused, mesh weight threshold 1. Differences:

| | kornia-rs | Open3D |
|---|---|---|
| Block | 8³ voxels | 16³ voxels |
| Voxel storage | tsdf `f32`, weight `u16`, colour `u8` x3 + `u8` weight | tsdf, weight, colour all `f32` |
| Depth range (integrate) | [0.1, 7) m | (0, 7) m; `integrate` has no minimum, 0.1 m applies to its raycast only. No valid depth pixel is below 0.1 m in either scene's 2000 frames (2026-11-15 count) |
| Weight cap | accuracy: none (`u16::MAX`, not reached in 2000 frames); timing tables: 64 (the cap only clamps). Colour weight capped at 16 | none (colour too) |
| Principal point | Replica's cx/cy - 0.5 (599.0, 339.0), pixel centres at integers | Replica's cx/cy (599.5, 339.5) with a truncating `int(u)` projection, which is the same projection |
| Raycast | every block; depth, vertex, normal, colour | last frame's frustum blocks; depth, normal, colour |
| Timing scope | mesh and raycast include the copy to host | device time, plus the copy to host timed apart (`.cpu()`) |

## Protocol

* 2000 frames per run, the first 5 left out of the statistics.
* Frames are decoded one at a time outside the timer.
* Integrate is sync-bracketed: our `integrate` uploads depth and colour,
  integrates and returns after a stream sync; Open3D's call is bracketed by
  explicit syncs and includes its H2D and block allocation.
* Mesh: one cold and 3 warm full extractions after the last frame.
* Raycast: the frame-1999 view, 5 untimed calls then 50 timed (20 on the
  CPU).
* Order per cell: ours cuda, Open3D cuda, three cycles interleaved, then
  ours simd and Open3D CPU once each. No compiler or cargo process ran
  during the sitting. CPU runs use all 6 cores (a 6-thread rayon pool for
  ours, Open3D's default threading).
* Reported: the min over the 3 cycles of the median. The p95 is from that
  same cycle, with its range over cycles in brackets. Open3D mesh to host is
  device time + D2H per cycle, then the min; its raycast to host is timed
  per call. Cycle-to-cycle spread of the integrate medians: at most 1.6% on
  both sides; Open3D's mesh medians spread 2.6-4.2%.
* Background during runs: unrelated idle services (~15% of one core);
  1-minute load average 1.7-7.7, mostly the benchmarks' own threads.

## Timing (ms, medians)

GPU. kornia-rs times include the copy to host; Open3D is given to host and,
in brackets, its device time:

| Cell | Backend | Integrate | Integrate p95 | Mesh full, warm | Raycast | Volume MB | Blocks | Triangles |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| room0 2 cm | kornia-rs | **2.63** | **2.98** [2.95-2.98] | **21.2** | **10.4** | **142.9** | 12326 | 792297 |
| | Open3D | 3.85 | 4.93 [4.93-5.07] | 32.9 (18.5) | 24.5 (13.8) | 273.4 | 2143 | 789019 |
| room0 5 cm | kornia-rs | **2.06** | **2.13** [2.13-2.16] | **3.9** | **9.6** | **43.3** | 2033 | 130936 |
| | Open3D | 2.55 | 2.94 [2.86-2.94] | 7.4 (4.6) | 20.6 (10.4) | 78.1 | 340 | 130125 |
| office0 2 cm | kornia-rs | **2.30** | **2.50** [2.50-2.52] | **13.2** | **10.1** | **87.3** | 7133 | 460545 |
| | Open3D | 3.13 | 3.80 [3.80-4.10] | 21.1 (13.6) | 25.9 (16.2) | 156.3 | 1216 | 458461 |
| office0 5 cm | kornia-rs | **1.95** | **2.04** [2.04-2.05] | **2.3** | **8.1** | 41.8 | 1114 | 79228 |
| | Open3D | 2.32 | 2.53 [2.53-2.67] | 5.7 (3.9) | 21.8 (10.9) | **39.1** | 216 | 74205 |

Open3D's mesh to host is device time + `.cpu()` per cycle, then the min;
its raycast to host is timed per call with `.cpu()` of each map, then the
min, and the bracket is the min device time. `ray_cast` returns new device
tensors, so each `.cpu()` also allocates new host memory (about 4.7 ms per
9.8 MB map in these runs); its API has no output buffer to reuse. Ours
copies into reused `RaycastMaps`. Our raycast columns (GPU and CPU) are
from a later sitting than the rest of the table (the range-map change
touches only the raycast), at a 1-minute load average of 4-10 from
unrelated builds: GPU room0 2 cm is the min over 3 interleaved cycles, every
other cell one run. On the device alone (nsys kernel time) our room0 2 cm
raycast is 6.4 ms (range map 0.19 ms + march 6.20 ms) against Open3D's
13.8 ms. Volume MB: ours is `memory_bytes()` (with the device index and
scratch); Open3D's is hash capacity x voxel bytes.
Block counts are not comparable (8³ vs 16³).

CPU, 6 cores:

| Cell | Backend | Integrate | Integrate p95 | Mesh full, warm | Raycast |
|---|---|---:|---:|---:|---:|
| room0 2 cm | kornia-rs | **11.6** | **15.6** | **260** | 94 |
| | Open3D | 35.3 | 50.7 | 325 | **88** |
| room0 5 cm | kornia-rs | **5.6** | **7.2** | **41.7** | 128 |
| | Open3D | 11.7 | 17.8 | 44.9 | **83** |
| office0 2 cm | kornia-rs | **8.2** | **12.4** | **155** | 115 |
| | Open3D | 21.8 | 37.5 | 182 | **95** |
| office0 5 cm | kornia-rs | **4.7** | **6.2** | **23.9** | 117 |
| | Open3D | 8.9 | 14.5 | 26.7 | **78** |

Integrate ratio, Open3D / ours: GPU 1.47 / 1.24 / 1.37 / 1.19, CPU 3.0 /
2.1 / 2.6 / 1.9 (room0 2 cm, room0 5 cm, office0 2 cm, office0 5 cm).
Integrate max over all frames: GPU ours 3.6-23.2 ms, Open3D 5.9-22.8 ms;
CPU ours 11.8-34.2 ms, Open3D 44.8-69.4 ms. Cold full mesh (min over
cycles): ours 24.4 / 4.4 / 15.4 / 2.9 ms, Open3D 127 / 72 / 106 / 76 ms
(its first call carries one-off setup).

Peak device memory (drop in free unified memory, system-wide) swung up to
10x between cycles of one config (room0 2 cm: ours 26-277 MB, Open3D
129-696 MB), so it is not ranked here.

## Accuracy

`scripts/tsdf/score_mesh.py` against the Replica ground-truth mesh: 200k
samples per mesh, GT culled to what frames 0-1999 see (`--cull-to-frustum`;
86.7% of room0 and 78.3% of office0 kept), 5 cm threshold. Distances in cm.
The `surf` columns use point-to-surface distances. Our CUDA mesh is scored;
the CUDA and simd paths are tested bit-identical, so the simd mesh scores
the same (compared byte for byte in the capped sitting).

| Cell | | Accuracy | Completeness | Precision % | Recall % | F-score % | Accuracy surf | Completeness surf |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| room0 2 cm | kornia-rs | 1.487 | 1.391 | 99.75 | 99.79 | 99.77 | 0.090 | 0.101 |
| | Open3D | 1.484 | 1.392 | 99.80 | 99.80 | 99.80 | 0.087 | 0.100 |
| room0 5 cm | kornia-rs | 1.824 | 1.545 | 96.65 | 98.81 | 97.72 | 0.455 | 0.339 |
| | Open3D | 1.801 | 1.548 | 96.80 | 98.86 | 97.82 | 0.448 | 0.347 |
| office0 2 cm | kornia-rs | 1.189 | 1.053 | 99.81 | 99.86 | 99.84 | 0.129 | 0.129 |
| | Open3D | 1.187 | 1.060 | 99.83 | 99.83 | 99.83 | 0.128 | 0.133 |
| office0 5 cm | kornia-rs | 1.663 | 1.316 | 95.29 | 98.23 | 96.74 | 0.656 | 0.486 |
| | Open3D | 1.678 | 1.302 | 95.09 | 98.37 | 96.70 | 0.677 | 0.473 |

Our rows are from a later sitting with the weight cap lifted from 64 to
`u16::MAX`, matching Open3D's uncapped weight (the cap only clamps, so
integrate cost should not change, by that argument rather than a same-sitting
A/B; the timing tables above were run with the cap at 64). With the cap
at 64, surface accuracy was 0.100 / 0.513 / 0.133 / 0.674 cm (room0 2 cm,
room0 5 cm, office0 2 cm, office0 5 cm): the cap explains most of the
earlier gap to Open3D. Lifting it made office0 completeness slightly worse
(5 cm 1.307 -> 1.316 cm, surface 0.472 -> 0.486; 2 cm surface 0.126 ->
0.129).

With Replica's published principal point taken as is (pixel centres half a
pixel off), our surface accuracy at 2 cm was 1.7-3.1x worse (room0 0.267,
office0 0.214 cm); the principal-point row above is what closes most of it.

## Where kornia-rs loses or ties

* **CPU raycast:** 1.1-1.5x slower than Open3D's CPU raycast (94 / 128 /
  115 / 117 ms against 88 / 83 / 95 / 78 ms). Ours was measured under a
  1-minute load average of 4-7 from unrelated builds, Open3D's on a quiet
  board, so the gap is an upper bound; in one quiet sitting at room0 2 cm
  the two were level (88-90 vs 88 ms). The range map took ours from 229 to
  94 ms at room0 2 cm. Each ray's march is still a serial chain of
  dependent loads; interleaving rays per thread is the next step.
* **Accuracy:** Open3D's point accuracy is better in 3 cells, by at most
  0.003 cm at 2 cm and 0.023 cm at room0 5 cm; its F-score is higher at
  room0 (by 0.03 and 0.10 points). Surface accuracy is worse in 3 cells:
  0.090 vs 0.087 cm (room0 2 cm), 0.455 vs 0.448 cm (room0 5 cm), 0.129 vs
  0.128 cm (office0 2 cm). Completeness is worse at office0 5 cm (1.316 vs
  1.302 cm; surface 0.486 vs 0.473) and surface completeness at room0 2 cm
  (0.101 vs 0.100 cm, within rounding). Open3D's precision is higher in 3
  cells (by at most 0.15 points, room0 5 cm) and its recall in 3 (by at most
  0.14 points, office0 5 cm).
* **Volume memory, office0 5 cm:** 41.8 vs 39.1 MB.

## Not compared

* nvblox v0.0.10 ran Row M in a 2026-11-15 sitting (not this PR's data, not
  interleaved), so it is not in the table. At 2 cm its colour meshing runs
  out of memory on this board (`cudaMallocAsync` in the marching-cubes
  scratch): room0 fails both incremental and full meshing, office0 fails
  incremental meshing at frame 1256 (the full mesh completes).
* VDBFusion is CPU-only, single-threaded and fuses no colour (about 0.8 s
  per frame at room0 2 cm, 2026-11-15 sitting); not timed here.
* InfiniTAM: not run (a 50-frame pilot in an earlier sitting only).
* Incremental meshing, submaps and the multi-camera path have no
  head-to-head row.

## Reproduce

```bash
REPLICA=/path/to/Replica    # NICE-SLAM layout, see examples/tsdf_replica
PY_O3D=python3              # Python with an Open3D CUDA build
PY_SCORE=python3            # Python with open3d, numpy and scipy
export PATH=/usr/local/cuda/bin:$PATH
sudo nvpmodel -m 2 && sudo jetson_clocks

# kernels first (toolchain in docs/cuda-oxide.md), then the binary
cargo run --release -p kornia-oxide-kernels --example build_ptx
cargo build --release -p tsdf_replica --features cuda
B=target/release/tsdf_replica

# one cell; block counts: room0 3500 (2 cm) / 1000 (5 cm), office0 2000 / 500
S=room0 V=0.02 BC=3500
for c in 1 2 3; do
  $B --scene $REPLICA/$S --voxel $V --backend cuda \
    --out ${S}_${V}_cuda_c$c.json --ply ${S}_${V}_cuda.ply
  $PY_O3D scripts/tsdf/bench_open3d_vbg.py --scene $REPLICA/$S --voxel $V \
    --device CUDA:0 --block-count $BC --out ${S}_${V}_o3d_c$c.json --ply ${S}_${V}_o3d.ply
done
$B --scene $REPLICA/$S --voxel $V --backend simd --raycast-reps 20 \
  --out ${S}_${V}_simd.json --ply ${S}_${V}_simd.ply
$PY_O3D scripts/tsdf/bench_open3d_vbg.py --scene $REPLICA/$S --voxel $V \
  --device CPU:0 --block-count $BC --raycast-reps 20 --out ${S}_${V}_o3d_cpu.json

# accuracy
for m in ${S}_${V}_cuda.ply ${S}_${V}_o3d.ply; do
  $PY_SCORE scripts/tsdf/score_mesh.py $m --gt $REPLICA/${S}_mesh.ply \
    --cull-to-frustum --traj $REPLICA/$S/traj.txt --frames 0:2000
done
```

Each JSON carries `integrate_e2e_ms` (median, p95, max), `mesh_full_warm_ms`,
`mesh_full_cold_ms`, `raycast.ms`, `blocks`, `mesh_triangles` and
`volume_memory_mb`; Open3D's also carries `raycast.ms_to_host`,
`open3d.mesh_d2h_ms` and
`open3d.hash_capacity_end` (equal to `--block-count` in every run here, so
it never rehashed).
