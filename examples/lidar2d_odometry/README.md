# lidar2d_odometry

![Intel lab: the map built from the scans, our trajectory (orange) and the current scan (cyan)](intel.gif)

2D scan-matching odometry built from kornia-3d primitives. Steps 1 and 3
follow open_karto's Mapper with loop closing off; steps 2 and 4 are added:

1. Each scan that moved far enough (0.2 m or 0.175 rad of odometry) is matched
   with `registration::correlative_match` against a `LikelihoodGrid2d` of the
   last 70 matched scans (at most 20 m apart, `registration::facing_points`
   only), as Karto's sequential matcher does.
2. The match is refined with planar map ICP (`registration::align_to_map`),
   a 5 cm pass then a 1 cm pass.
3. As Karto's `AddEdges` does, earlier passes near the scan ("near chains")
   are matched too, and the pose is the covariance-weighted mean of every
   accepted match (`CorrelativeResult::covariance`).
4. Scans the travel gate skips are matched, with a small window, against a
   grid of the buffer built once at the last matched pose, instead of riding
   odometry; they are never added to the map.

## Data

CARMEN logs (`FLASER` lines with odometry), for example the Freiburg
benchmark logs (`intel.clf`, `aces.clf`, `fr079.clf`, `mit-csail.clf`,
`mit-killian.clf`) and their `.relations` files from Kümmerle et al., "On
measuring the accuracy of SLAM algorithms" (2009).

## Run

```bash
cargo run --release -p lidar2d_odometry -- \
  --log intel.clf --out /tmp/intel.txt --relations intel.relations
```

`--out` holds one `timestamp x y yaw` row per scan. With `--relations` the run
prints the mean translation and rotation error over the relations.
`--no-track-skipped --icp-kernel 0` gives the Karto pipeline alone.

Logs whose wheel odometry jumps past the default `0.15 m` / `20°` search box
(such as reverse segments in `fr079`) can enable the opt-in wide fallback search
(`--fallback-min-resp`, `--fallback-window` default `0.75 m`, `--fallback-angle`
default `30°`, `--fallback-min-gain` default `0.05`) and ICP gating flags
(`--icp-min-resp`, `--icp-max-shift`, `--icp-max-rot`; `0` disables the four
threshold/cap guards by default):

```bash
cargo run --release -p lidar2d_odometry -- \
  --log fr079.clf --out /tmp/fr079.txt --relations fr079.relations \
  --fallback-min-resp 0.48 --fallback-window 0.75 --fallback-angle 30 \
  --icp-min-resp 0.35 --icp-max-shift 0.10 --icp-max-rot 3
```

`--viz <dir>` also writes a viewer dataset (every scan at its pose, thinned to
5 cm, every Nth scan with `--viz-every`, default 20, and the poses), written
after the run. [`scripts/lidar/viz`](../../scripts/lidar/viz) turns it into a
top-down page or a GIF:

```bash
cargo run --release -p lidar2d_odometry -- --log intel.clf --out /tmp/intel.txt --viz /tmp/intel
python3 scripts/lidar/viz/make_page.py /tmp/intel /tmp/intel.html
```

## Results

Freiburg logs, Kümmerle relations, 20 runs per log with the travel gate
perturbed (`--min-travel` 0.181 to 0.219 m, step 0.002) against open_karto's
Mapper (loop closing off) at the same settings. Errors are the mean over the
20 runs; Δ is ours minus Karto paired per run, ± one standard error; "wins"
counts the runs where ours is lower. Speed is the best of five interleaved
runs at 0.2 m, total time per matched scan (skipped scans included), on a
Jetson Orin Nano Super (6 cores; ours with rayon, Karto single-threaded).
Full protocol and the 3D comparison: [docs/benchmark-lidar.md](../../docs/benchmark-lidar.md).

| log | translation, m: ours / Karto | Δ (wins) | rotation, deg: ours / Karto | Δ (wins) | ms/matched: ours / Karto |
|---|---|---|---|---|---|
| intel | 0.165 / 0.172 | −0.007 ± 0.007 (12/20) | 0.80 / 1.17 | −0.37 ± 0.04 (20/20) | 7.1 / 18.9 |
| aces | 0.078 / 0.084 | −0.006 ± 0.004 (14/20) | 0.45 / 0.78 | −0.33 ± 0.01 (20/20) | 8.3 / 14.3 |
| mit-csail | 0.074 / 0.078 | −0.004 ± 0.005 (11/20) | 0.51 / 1.03 | −0.52 ± 0.01 (20/20) | 9.8 / 18.6 |
| mit-killian | 0.627 / 1.114 | −0.49 ± 0.06 (20/20) | 0.78 / 1.25 | −0.47 ± 0.04 (20/20) | 6.8 / 10.5 |
| fr079 | 2.307 / 2.253 | +0.05 ± 0.23 (11/20) | 5.59 / 5.97 | −0.38 ± 0.70 (14/20) | 13.7 / 35.8 |

Ours is lower on every log and metric but fr079 translation, a tie (+0.05
± 0.23 m, lower in 11 of 20 runs). Rotation on four logs and mit-killian
translation are clear; fr079 rotation and the other translation gaps are
within one or two standard errors.
Matching the scans the travel gate skips gives most of the rotation gain
(aces at 0.2 m: 0.74 to 0.42 deg); the ICP refinement gives mit-killian's
translation gain.
