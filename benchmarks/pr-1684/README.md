# Auto refinement measurements for [PR 1684](https://github.com/kornia/kornia-rs/pull/1684)

The release bindings use the estimator code at [d229d95f](https://github.com/kornia/kornia-rs/commit/d229d95fc8fe3d495b99a71d3b66a96991fa392d). The two modes run through the public API with the same inputs, seed and requested draw cap. These files are kept off the source branch.

## Read or redraw the figures

Run `python plot.py` next to `curves.csv` with Python 3.10 or later. No datasets or extra packages are needed. Each dot or square is a measured setting. At time t, each step gives the maximum panel score among tested settings with mean time ≤ t. A line starts at the cheapest available setting. The rightmost step can reuse any cheaper setting. A step never interpolates across a change of policy. Labels mark the largest draw cap in each reduced band. The PoseBench detail repeats the same held-out points with AUC ≥ 0.74.

- [Held-out records](held.svg)
- [Development records](dev.svg)
- [Panel means](curves.csv) and [per-dataset means](scenes.csv)

`draws` is the requested limit. Adaptive stopping can use fewer. Auto bands start at zero and increase at each switch. Full always uses the last band. `records` counts examples and `units` counts distinct grouping keys within datasets. `us` averages the fastest of three calls per record. `median_us` averages their medians. Each PnP dataset has equal weight for both time and score. All other panels average records. A single seed and one machine cannot establish a universal crossover. Timing includes Python conversion and excludes data loading and evaluation.

## Which records were held out?

The cutoffs were chosen with access to the earlier evaluation panels. Those panels are marked development here. We kept the schedules fixed for this check and excluded the original tuning and evaluation records. Images, scenes and nearby video frames can recur. The two splits differ in scene coverage. Compare the two modes within a panel.

- E and F share 600 new St Peter’s Square pairs. Exclude the original 300 tuning and 600 evaluation pairs, then take 600 by SHA-256 order of `1684/` plus the key.
- H uses Yorkminster HEB pair bucket 3. The original split used 0 for tuning and 1–2 for evaluation. HPatches and the eight EVD records have no new split here. EVD is only in the CSV files.
- PoseBench keeps up to 200 more non-tuning queries per scene after the original cap of 400, in the loader’s hash order. Heads, Stairs and GreatCourt contribute 200 each and StMarysChurch contributes 45.
- EPOS uses training records after removing every frame seen in tuning or validation. Take 300 records each for T-LESS and YCB-V by the same SHA-256 order. No LM-O frames remain. The 600 object records cover 332 frames.

## Metrics and rerun

E and seven-point F use pose mAA over 1–10 degrees with thresholds of 0.75 and 0.5 px respectively. H uses reprojection mAA over log-spaced 1–20 px tolerances, with a 16 px fit threshold. HEB scores ground-truth correspondences and HPatches scores visible pixels. AP3P uses 4 px with SPRT disabled. PoseBench averages normalized camera-position recall AUC at 0.1, 1 and 5 m. EPOS averages success at paired rotation and translation tolerances from 1°/1 cm through 10°/10 cm, taking the best ground-truth instance without symmetry correction. Solver failures count as misses.

To repeat measurement, build the release Python extension at the linked revision. The supplied driver depends on the #1463 benchmark environment and its datasets. It imports the frontier modules from `kornia-ai-docs/scratch/ransac-frontier` at `b411900b` and the `pydegensac/benchmarks` helpers at `a37f413b`. Those loaders and datasets must be available separately. Follow their dataset paths and add the frontier directory to PYTHONPATH. The driver pins thread pools, uses confidence 0.99999999 and seed 4, shuffles call order for each repeat, and checks identical results above each final cutoff.

```sh
mkdir -p results
python sweep.py results held-E held-F held-H held-P dev-E dev-F dev-H dev-P
cp plot.py results/
python results/plot.py
```

The driver keeps record identifiers in local compressed files. Only aggregate data are published here.
