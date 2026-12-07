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
| Date | 2026-12-06 |
| Machine | Jetson Orin Nano Engineering Reference Developer Kit Super, 6 Cortex-A78AE cores, 7.4 GB |
| L4T / JetPack | R36.4.3 / 6.2 |
| Power mode | MAXN_SUPER (nvpmodel 2) |
| rustc | 1.99.1, release build |
| Code | kornia-rs `main` at d7a5d160, examples built with their default `rayon` feature (same library code) |
| References | open_karto 1.2.3 (`-O2`); KISS-ICP 1.3.0 C++ core (CMake `Release`, its bundled Eigen, Sophus, tsl-robin-map and TBB) |
| Scoring | 2D: Kümmerle et al. 2009 relations; 3D: `kiss_icp.metrics` 1.3.0 |

CPU only. The box was shared: other work kept the 1-minute load average
between 1.4 and 7.7 during the runs. Runs on the two sides are interleaved,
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
| intel | **0.165** / 0.172 | −0.007 ± 0.007 (12/20) | **0.80** / 1.17 | −0.37 ± 0.04 (20/20) | **10.5** [10.5-11.1] / 20.0 [20.0-20.6] |
| aces | **0.078** / 0.084 | −0.006 ± 0.004 (14/20) | **0.45** / 0.78 | −0.33 ± 0.01 (20/20) | **11.6** [11.6-11.8] / 15.2 [15.2-15.9] |
| mit-csail | **0.074** / 0.078 | −0.004 ± 0.005 (11/20) | **0.51** / 1.03 | −0.52 ± 0.01 (20/20) | **18.4** [18.4-19.3] / 20.5 [20.5-20.9] |
| mit-killian | **0.627** / 1.114 | −0.49 ± 0.06 (20/20) | **0.78** / 1.25 | −0.47 ± 0.04 (20/20) | **9.0** [9.0-9.3] / 11.1 [11.1-11.5] |
| fr079 | 2.307 / **2.253** | +0.05 ± 0.23 (11/20) | **5.59** / 5.97 | −0.38 ± 0.70 (14/20) | **26.4** [26.4-27.7] / 37.7 [37.7-39.8] |

Accuracy is from the run after responses were divided by the full beam
count (#1658); the timings are from the sitting above, and that change does
not move them.

Ours is lower on every log and both metrics but fr079 translation, a tie
(+0.05 ± 0.23 m, lower in 11 of 20 runs). The clear gains:
* rotation on four logs;
* mit-killian translation, which roughly halves.

The other translation gaps, and fr079's rotation gap, are within one to two
standard errors.

Ours is 1.23x (mit-killian) to 1.90x (intel) faster per matched scan on
the other four logs. On mit-csail the lead (1.11x) is smaller than Karto's
own spread between sittings on this shared box, so we make no speed claim
there.

Matching the skipped scans gives most of the rotation gain: at 0.2 m, aces
drops from 0.74 to 0.42 deg. The ICP refinement gives the mit-killian
translation gain.

### Differences

* **Response normalisation.** open_karto divides a match's response by
  every beam, including out-of-range ones. Ours divides by the kept points,
  and rescales the response for Karto's near-chain admission test.
  * The search and the tie choice agree.
  * Karto's covariance band (best − 0.1) can admit a different set of
    candidates on logs with many max-range returns.
  * Tracked in #1658.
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
* 20 points per map voxel;
* the adaptive threshold;
* point-to-point ICP with a Geman-McClure kernel, 500 iterations at most,
  converging at 1e-4.

The stages and their order match. The two do not give bit-identical
trajectories: our downsampling keeps the first point per voxel in a fixed
hash-table order, KISS-ICP's in its own.

### Protocol

* 3 cycles. In each cycle, in this fixed order (not alternated): ours on all
  cores (rayon), KISS-ICP on all cores, ours on 1 thread, KISS-ICP on 1
  thread (its thread limit, passed to TBB, set to 1).
* The 1-thread column is from an earlier sitting, run the same way, with the
  example built without rayon (`--no-default-features`). KISS-ICP's
  1-thread time in that sitting is used too, so the column compares like
  with like. With rayon on and `RAYON_NUM_THREADS=1` it was slower
  (53.5 ms) until the example ran its loop on a rayon worker (#1662); it
  is now within about 5 % of the build without rayon.
* Time is the per-scan total of the four stages (deskew, voxelize, align,
  map update), timed the same way on both sides. It excludes reading the
  scan from disk.
* Reported: the min over the 3 cycles of the median, with the range over
  cycles in brackets. Accuracy is deterministic: all runs of a side gave the
  same trajectory.

### Results

| | KITTI drift % | rotation drift deg/m | ATE m | ms per scan, all cores | ms per scan, 1 thread |
|---|---:|---:|---:|---:|---:|
| kornia-rs | 0.7493 | 0.00377 | **0.412** | **22.8** [22.8-35.6] | **28.3** [28.3-30.6] |
| KISS-ICP 1.3.0 | **0.7487** | **0.00372** | 0.436 | 35.2 [35.2-35.4] | 108.3 [108.3-110.4] |

Accuracy is a near tie:
* the KITTI drift is equal to three significant figures;
* our rotation drift is 1.4% higher;
* our ATE is 5.6% lower.

Ours is 1.5x faster on all cores and 3.8x faster on one thread. It is
faster on one thread than KISS-ICP is on six. The first cycle ran under a
load of 3.9, hence the wide bracket on our all-core time.

Stage medians, all cores, ms, ours / KISS-ICP, from each side's best cycle:

| deskew | voxelize | align | map update |
|---:|---:|---:|---:|
| 3.58 / 3.86 | 7.89 / 6.83 | 9.09 / 21.82 | 2.00 / 2.30 |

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
