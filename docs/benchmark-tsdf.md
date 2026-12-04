# TSDF fusion: kornia-rs vs Open3D VoxelBlockGrid on Replica

`kornia_3d::tsdf` (`CudaTsdfVolume`, `TsdfVolume` with the `Simd` kernel)
against Open3D's tensor `VoxelBlockGrid` on CUDA, on two Replica scenes at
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
| Code | #1568 before merge (tables), re-checked on `main` at `896a762c`; plus this PR's example |
| Open3D | 0.20.0+b6c5e19, CUDA build |
| Dataset | Replica `room0` and `office0` (NICE-SLAM layout), 1200x680, first 2000 frames |

The tables come from #1568 before its final review round. A check on
merged `main` (`896a762c`, one cycle per cell, ours CUDA only) gave
integrate, mesh and raycast medians within 1.7% of the values below.

Config "Row M", both sides: truncation 4 voxels, depth max 7 m, colour
fused, mesh weight threshold 1. Differences:

| | kornia-rs | Open3D |
|---|---|---|
| Block | 8³ voxels | 16³ voxels |
| Voxel storage | tsdf `f32`, weight `u16`, colour `u8` x3 + `u8` weight | tsdf, weight, colour all `f32` |
| Depth range (integrate) | [0.1, 7) m | (0, 7) m; `integrate` has no minimum, 0.1 m applies to its raycast only. No valid depth pixel is below 0.1 m in either scene's 2000 frames (2026-11-15 count) |
| Weight cap | 64 | none |
| Raycast | every block; depth, vertex, normal, colour; to host | last frame's frustum blocks; depth, normal, colour; stays on device |
| Mesh timing | includes the D2H copy | device only; D2H timed apart |

## Protocol

* 2000 frames per run, the first 5 left out of the statistics.
* Frames are decoded one at a time outside the timer.
* Integrate is sync-bracketed: our `integrate` uploads depth and colour,
  integrates and returns after a stream sync; Open3D's call is bracketed by
  explicit syncs and includes its H2D and block allocation.
* Mesh: one cold and 3 warm full extractions after the last frame.
* Raycast: the frame-1999 view, 5 untimed calls then 50 timed (5 for simd).
* Order per cell: ours cuda, Open3D cuda, three cycles interleaved, then
  ours simd once. No compiler or cargo process ran during the sitting.
* Reported: the min over the 3 cycles of the median. The p95 is from that
  same cycle, with its range over cycles in brackets. Open3D mesh to host is
  device time + D2H per cycle, then the min. Cycle-to-cycle spread of the
  integrate medians: ±1% ours, ±2.5% Open3D.
* Background during runs: unrelated idle services (~15% of one core);
  1-minute load average 1.3-4.0, mostly the benchmarks' own decode threads.

## Timing (ms, medians)

| Cell | Backend | Integrate | Integrate p95 | Mesh full, warm, to host | Raycast | Volume MB | Blocks | Triangles |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| room0 2 cm | ours cuda | 2.625 | 2.97 [2.97-2.99] | 21.51 | 16.62 | 142.9 | 12379 | 792414 |
| | Open3D cuda | 3.848 | 5.03 [5.03-5.05] | 31.94 (18.57 + 13.37) | 13.34 | 273.4 | 2143 | 789019 |
| | ours simd | 11.81 | 16.01 | 272.7 | 1298 ¹ | n/a ² | 12379 | 792414 |
| room0 5 cm | ours cuda | 2.063 | 2.15 [2.15-2.17] | 3.91 | 9.82 | 43.3 | 2033 | 130633 |
| | Open3D cuda | 2.550 | 2.92 [2.92-3.06] | 7.45 (4.66 + 2.78) | 9.69 | 78.1 | 340 | 130125 |
| | ours simd | 5.70 | 7.45 | 43.6 | 654 ¹ | n/a ² | 2033 | 130633 |
| office0 2 cm | ours cuda | 2.297 | 2.50 [2.50-2.53] | 13.06 | 14.60 | 87.3 | 7158 | 460012 |
| | Open3D cuda | 3.065 | 3.69 [3.69-3.87] | 21.04 (13.59 + 7.45) | 15.94 | 156.3 | 1216 | 458461 |
| | ours simd | 7.95 | 10.64 | 162.0 | 971 ¹ | n/a ² | 7158 | 460012 |
| office0 5 cm | ours cuda | 1.954 | 2.04 [2.03-2.05] | 2.35 | 8.94 | 41.8 | 1121 | 78705 |
| | Open3D cuda | 2.350 | 2.63 [2.60-2.71] | 5.67 (3.88 + 1.79) | 10.58 | 39.1 | 216 | 74205 |
| | ours simd | 4.80 | 6.31 | 25.0 | 520 ¹ | n/a ² | 1121 | 78705 |

Open3D mesh: total (device + D2H). Volume MB: ours is `memory_bytes()`
(with the device index and scratch); Open3D's is hash capacity x voxel bytes.
Block counts are not comparable (8³ vs 16³).

¹ The CPU raycast runs on one thread.
² The simd run reports the reserved CPU pool (81.0 MB in every cell), not the
live blocks.

Integrate ratio, Open3D / ours: 1.47 (room0 2 cm), 1.24 (room0 5 cm), 1.33
(office0 2 cm), 1.20 (office0 5 cm). Integrate max over all frames: ours
3.6-22.8 ms (one 22.8 ms frame in room0 2 cm, cycle 1), Open3D 6.4-26.7 ms.
Cold full mesh: ours 25 / 4.6 / 15.5 / 3.0 ms, Open3D 134-441 / 74-81 /
101-142 / 73 ms (its first call carries one-off setup).

Peak device memory (drop in free unified memory, system-wide) swung 3-5x
between cycles of one config (room0 2 cm: ours 55-297 MB, Open3D 145-654 MB),
so it is not ranked here.

## Accuracy

`scripts/tsdf/score_mesh.py` against the Replica ground-truth mesh: 200k
samples per mesh, GT culled to what frames 0-1999 see (`--cull-to-frustum`;
86.7% of room0 and 78.3% of office0 kept), 5 cm threshold. Distances in cm.
The `surf` columns use point-to-surface distances. Our CUDA mesh is scored;
at 50 frames it is byte-identical to the simd mesh.

| Cell | | Accuracy | Completeness | Precision % | Recall % | F-score % | Accuracy surf | Completeness surf |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| room0 2 cm | ours | 1.516 | 1.423 | 99.69 | 99.73 | 99.71 | 0.267 | 0.273 |
| | Open3D | 1.487 | 1.394 | 99.80 | 99.73 | 99.77 | 0.086 | 0.105 |
| room0 5 cm | ours | 1.890 | 1.580 | 96.18 | 98.66 | 97.40 | 0.637 | 0.479 |
| | Open3D | 1.799 | 1.550 | 96.86 | 98.77 | 97.81 | 0.447 | 0.352 |
| office0 2 cm | ours | 1.203 | 1.069 | 99.80 | 99.85 | 99.82 | 0.214 | 0.209 |
| | Open3D | 1.187 | 1.059 | 99.83 | 99.84 | 99.83 | 0.128 | 0.133 |
| office0 5 cm | ours | 1.691 | 1.315 | 95.19 | 98.30 | 96.72 | 0.719 | 0.526 |
| | Open3D | 1.674 | 1.304 | 95.11 | 98.34 | 96.70 | 0.673 | 0.474 |

## Where kornia-rs loses or ties

* **Raycast, room0:** 16.62 vs 13.34 ms at 2 cm (25% slower) and 9.82 vs
  9.69 ms at 5 cm (a tie). Ours does more work (every block, one more map,
  D2H) and returns valid depth for 99.8-100% of pixels vs Open3D's
  96-98.5%, but room0 2 cm is still a loss.
* **Accuracy:** Open3D is closer in every point-to-point distance
  (accuracy, completeness) by 0.01-0.09 cm and has the higher F-score in 3
  of 4 cells (office0 5 cm: 96.72 vs 96.70). Surface accuracy and
  completeness are 1.6-3.1x worse at 2 cm (room0 3.1x / 2.6x, office0
  1.7x / 1.6x). The gap is already there at 50 frames, which is below the
  weight cap, so the cap does not explain it. Triangle counts match within
  0.3-6.1%, so the gap is in where the vertices sit. The cause is not yet
  known.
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
$B --scene $REPLICA/$S --voxel $V --backend simd --raycast-reps 5 \
  --out ${S}_${V}_simd.json --ply ${S}_${V}_simd.ply

# accuracy
for m in ${S}_${V}_cuda.ply ${S}_${V}_o3d.ply; do
  $PY_SCORE scripts/tsdf/score_mesh.py $m --gt $REPLICA/${S}_mesh.ply \
    --cull-to-frustum --traj $REPLICA/$S/traj.txt --frames 0:2000
done
```

Each JSON carries `integrate_e2e_ms` (median, p95, max), `mesh_full_warm_ms`,
`mesh_full_cold_ms`, `raycast.ms`, `blocks`, `mesh_triangles` and
`volume_memory_mb`; Open3D's also carries `open3d.mesh_d2h_ms` and
`open3d.hash_capacity_end` (equal to `--block-count` in every run here, so
it never rehashed).
