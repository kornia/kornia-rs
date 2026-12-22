# LiDAR odometry: kornia-rs vs open_karto (2D) and KISS-ICP (3D)

Odometry built from `kornia_3d` primitives, against the reference
implementation each one follows, on public datasets:

* **2D**: [`examples/lidar2d_odometry`](../examples/lidar2d_odometry)
  (`registration::correlative_match`, `LikelihoodGrid2d`, `align_to_map`)
  against open_karto's `Mapper` with loop closing off, on the five Freiburg
  CARMEN logs.
* **3D**: [`examples/lidar_odometry`](../examples/lidar_odometry)
  (`lidar::Scan` deskew, `voxel::VoxelPointMap`, `registration::align_to_map`
  with `AdaptiveThreshold`) against KISS-ICP's C++ core, on KITTI.

Both are odometry only: no loop closing, no global optimisation. Harnesses
and scorers: [`scripts/lidar`](../scripts/lidar).

## Setup

| | |
|---|---|
| Date | 2026-12-08 |
| Machine | Jetson Orin Nano Engineering Reference Developer Kit Super, 6 Cortex-A78AE cores, 7.4 GB |
| L4T / JetPack | R36.4.3 / 6.2 |
| Power mode | MAXN_SUPER (nvpmodel 2) |
| rustc | 1.99.1, release build |
| Code | kornia-rs `main` at 4e00aca4, examples built with their default `rayon` feature; the 3D 1-thread run uses the example built without it |
| References | open_karto 1.2.3 (`-O2`); KISS-ICP 1.3.0 C++ core (CMake `Release`, its bundled Eigen, Sophus, tsl-robin-map and TBB) |
| Scoring | 2D: Kümmerle et al. 2009 relations; 3D: `kiss_icp.metrics` 1.3.0 |

CPU only. The box was shared. The 1-minute load average stayed between
1.3 and 4.6 during the runs, with the peaks right after KISS-ICP's 6-thread
runs. Runs on the two sides are interleaved,
so both see the same background, and the tables report the best cycle
with the range over cycles.

## 2D: `lidar2d_odometry` vs open_karto

### Data

The Freiburg benchmark logs `intel.clf`, `aces.clf`, `fr079.clf`,
`mit-csail.clf` and `mit-killian.clf`, with their `.relations` files, from
Kümmerle et al., "On measuring the accuracy of SLAM algorithms" (2009).

### Pipelines

Both sides run Karto's sequential front end at its defaults:
* a travel gate of 0.2 m or 0.175 rad of odometry;
* a correlative search over a 0.3 m square and ±20° of yaw (2° steps, then
  0.2°), at 1 cm cells with a 3 cm smear;
* a 70-scan, 20 m running buffer;
* near-chain fusion.

Our matcher reproduces open_karto's `MatchScan`. A unit test,
`matches_open_karto`, checks its pose and covariance against open_karto
to within 1e-9.

The example adds two steps on top of Karto's pipeline:
* a coarse-to-fine planar map ICP refinement of each match (5 cm, then 1 cm);
* matching of the scans the travel gate skips, against a grid of the buffer.
  These scans are never added to the map. Karto gives them odometry.

`--no-track-skipped --icp-kernel 0` runs the Karto pipeline alone.

### Protocol

* The travel gate's distance is perturbed from 0.181 to 0.219 m in 0.002 m
  steps: 20 runs per log, identical on both sides. The trajectories are
  chaotic in this setting, so one run per log cannot rank two odometers.
* Errors are the mean over all relations. Each side's figure is the mean
  over the 20 runs. Δ is ours minus Karto, paired per run, ± one standard
  error; "lower" counts the runs where ours is lower.
* Timing is at 0.2 m: 5 interleaved runs per log; the table gives the best
  run, with the range over the 5 in brackets. The time
  is the total over all scans divided by the number of scans matched.
  * Ours includes the skipped scans it matches.
  * Karto's is its time in `Mapper::Process`.
  * Ours runs with rayon on 6 cores; Karto is single-threaded.
  * Each rep runs ours, then Karto, in a fixed order; the order was not
    alternated.

### Results

| log | translation m, ours / Karto | Δ (ours lower) | rotation deg, ours / Karto | Δ (ours lower) | ms per matched scan, ours / Karto |
|---|---|---|---|---|---|
| intel | **0.165** / 0.172 | −0.007 ± 0.007 (12/20) | **0.80** / 1.17 | −0.37 ± 0.04 (20/20) | **7.1** [7.1-7.3] / 18.9 [18.9-19.4] |
| aces | **0.078** / 0.084 | −0.006 ± 0.004 (14/20) | **0.45** / 0.78 | −0.33 ± 0.01 (20/20) | **8.3** [8.3-8.4] / 14.3 [14.3-14.7] |
| mit-csail | **0.074** / 0.078 | −0.004 ± 0.005 (11/20) | **0.51** / 1.03 | −0.52 ± 0.01 (20/20) | **9.8** [9.8-9.8] / 18.6 [18.6-19.0] |
| mit-killian | **0.627** / 1.114 | −0.49 ± 0.06 (20/20) | **0.78** / 1.25 | −0.47 ± 0.04 (20/20) | **6.8** [6.8-6.9] / 10.5 [10.5-10.8] |
| fr079 | 2.307 / **2.253** | +0.05 ± 0.23 (11/20) | **5.59** / 5.97 | −0.38 ± 0.70 (14/20) | **13.7** [13.7-13.9] / 35.8 [35.8-36.7] |

Accuracy is from the run after responses were divided by the full beam
count (#1658); later changes keep the poses byte-identical. The timings are
from the sitting above.

Ours is lower on every log and both metrics but fr079 translation, a tie
(+0.05 ± 0.23 m, lower in 11 of 20 runs). The clear gains:
* rotation on four logs;
* mit-killian translation, which roughly halves.

The other translation gaps, and fr079's rotation gap, are within one to two
standard errors.

Ours is 1.54x (mit-killian) to 2.66x (intel) faster per matched scan on
all five logs; on every log the slowest of our 5 runs beats Karto's fastest.

Matching the skipped scans gives most of the rotation gain: at 0.2 m, aces
drops from 0.74 to 0.42 deg. The ICP refinement gives the mit-killian
translation gain.

### Differences

* **Out-of-grid points.** open_karto indexes the correlation grid with a
  flat index, so a point past a row's end wraps into the next row and is
  scored. Ours treats it as off the grid. With that wrap emulated, a replay
  of Karto's per-scan inputs on intel gave identical poses for all 3319
  sequential matches.

## 3D: `lidar_odometry` vs KISS-ICP

### Data

KITTI raw `2011_09_30_drive_0027` (KITTI odometry sequence 07), 1101 scans.
Points, per-point times and ground truth come from KISS-ICP's own
`KITTIRawDataset` loader; [the example's README](../examples/lidar_odometry)
shows the conversion.

### Pipelines

Both sides run KISS-ICP's default configuration:
* constant-velocity deskew;
* 1.0 m voxels and a 100 m max range;
* two downsampling passes, at 0.5 and 1.5 voxels;
* 20 points per map voxel;
* the adaptive threshold;
* point-to-point ICP with a Geman-McClure kernel, 500 iterations at most,
  converging at 1e-4.

The stages and their order match. The two do not give bit-identical
trajectories: our downsampling keeps the first point per voxel in a fixed
hash-table order, KISS-ICP's in its own. That order matters, because a sorted
order biases the second, coarser downsampling pass towards one voxel edge.
Single runs of `examples/lidar_odometry`. The last two rows come from local
edits that re-order `first_per_voxel`'s output (scan order, or ascending key as
`voxel_downsample` returns); no flag reproduces them:

| first-point order | drift % | ATE m |
|---|---:|---:|
| hash table (`first_per_voxel`) | 0.749 | 0.412 |
| input (scan) order | 0.79 | not recorded |
| ascending key (`voxel_downsample`) | 0.835 | 0.520 |

### Protocol

* 3 cycles. In each cycle, in this fixed order (not alternated): ours on all
  cores (rayon), KISS-ICP on all cores, ours on 1 thread, KISS-ICP on 1
  thread (its thread limit, passed to TBB, set to 1).
* Ours on 1 thread is the example built without rayon
  (`--no-default-features`). With rayon on and `RAYON_NUM_THREADS=1` it was
  within about 5 % of that when measured in #1697, which runs the example's
  loop on a rayon worker (#1662).
* Time is the per-scan total of the four stages (deskew, voxelize, align,
  map update); the totals cover the same work on both sides. It excludes
  reading the scan from disk.
* Reported: the min over the 3 cycles of the median, with the range over
  cycles in brackets. Accuracy is deterministic: all runs of a side gave the
  same scores. Ours gave byte-identical poses on all cores and on 1 thread;
  KISS-ICP's all-core pose files differ in their last digits between runs.

### Results

| | KITTI drift % | rotation drift deg/m | ATE m | ms per scan, all cores | ms per scan, 1 thread |
|---|---:|---:|---:|---:|---:|
| kornia-rs | 0.7493 | 0.00377 | **0.412** | **8.41** [8.41-10.24] | **17.39** [17.39-17.70] |
| KISS-ICP 1.3.0 | **0.7487** | **0.00372** | 0.436 | 35.36 [35.36-35.65] | 107.80 [107.80-112.38] |

Accuracy is a near tie:
* the KITTI drift is equal to three significant figures;
* our rotation drift is 1.4% higher;
* our ATE is 5.6% lower.

Ours is 4.2x faster on all cores and 6.2x faster on one thread. It is
2.0x faster on one thread than KISS-ICP is on six. Our first all-core run,
the sitting's first, was slower (10.24 ms, every stage slower); the cause
was not isolated.

Stage medians, all cores, ms, ours / KISS-ICP, from each side's best cycle:

| deskew + downsample | align | map update |
|---:|---:|---:|
| 3.63 / 10.83 | 3.22 / 21.89 | 1.48 / 2.41 |

Deskew and downsampling share a column: ours fuses deskew with the
half-voxel downsample (#1682), so its deskew timer covers both and its
voxelize timer (0.19 ms) only the 1.5-voxel pass; KISS-ICP's deskew is
3.90 ms and its two downsampling passes 6.93 ms.

### Limits

* **One sequence.** More KITTI raw drives (odometry 00-10, about 43 GB of
  scans) are a follow-up.
* **Absolute numbers versus papers.** Papers report KISS-ICP at about
  0.32 % on raw sequence 07 (for example Burnett et al. 2024,
  arXiv:2402.06174), against 0.749 % here. A likely cause:
  * since v1.2.2, KISS-ICP deskews each sweep to its end time, and both
    sides here follow 1.3.0;
  * the KITTI raw ground truth is stamped at mid-sweep;
  * the paper-era code deskewed to mid-sweep.

  Checked by scoring the saved poses against the ground truth moved to
  sweep end: pose i interpolated halfway to pose i+1 on SE(3) (the last
  pose held):

  | | drift % | rotation drift deg/m | ATE m |
  |---|---:|---:|---:|
  | kornia-rs | 0.4126 | 0.00259 | **0.319** |
  | KISS-ICP | **0.4120** | **0.00252** | 0.349 |

  Shifting the ground truth by half a frame and scoring it against itself
  alone gives 0.55 % drift and 0.275 m ATE. The tables above keep KISS-ICP's
  convention, which is the same on both sides, so the comparison holds. The
  remaining gap to the published 0.32 % may come from the ground-truth
  source; not checked.

## Reproduce

2D (one log; repeat for the others):

```bash
cargo build --release -p lidar2d_odometry
g++ -O2 -std=c++14 -DNDEBUG -I<open_karto>/include <open_karto>/src/Karto.cpp \
  <open_karto>/src/Mapper.cpp scripts/lidar/karto_odometry.cpp \
  -lboost_thread -lboost_system -lpthread -o karto_odometry
mkdir -p ours karto
for mt in $(LC_ALL=C seq 0.181 0.002 0.219); do
  target/release/lidar2d_odometry --log intel.clf --out ours/poses_$mt.txt --min-travel $mt
  ./karto_odometry intel.clf karto/poses_$mt.txt $mt 0.175
done
python3 scripts/lidar/score_relations.py intel.relations ours karto
# Timing at 0.2 m: both print ms per matched scan on their last line.
for rep in 1 2 3 4 5; do
  target/release/lidar2d_odometry --log intel.clf --out /tmp/o.txt --min-travel 0.2
  ./karto_odometry intel.clf /tmp/k.txt 0.2 0.175
done
```

3D:

```bash
cargo build --release -p lidar_odometry
cmake -S scripts/lidar -B build -DKISS_ICP_DIR=<kiss-icp>/cpp/kiss_icp && cmake --build build -j2
mkdir -p ours kiss ours_1t kiss_1t
target/release/lidar_odometry --scans kitti07_xyzt --out ours
build/kiss_icp_odometry kitti07_xyzt kiss 1101 0
build/kiss_icp_odometry kitti07_xyzt kiss_1t 1101 1
for run in ours kiss kiss_1t; do
  python3 scripts/lidar/score_kitti.py kitti07_xyzt/gt_poses.npy $run
done
# One thread for ours: the example without rayon.
cargo build --release -p lidar_odometry --no-default-features
target/release/lidar_odometry --scans kitti07_xyzt --out ours_1t
python3 scripts/lidar/score_kitti.py kitti07_xyzt/gt_poses.npy ours_1t
```
