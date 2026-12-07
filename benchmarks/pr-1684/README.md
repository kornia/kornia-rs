# Auto refinement measurements for [PR 1684](https://github.com/kornia/kornia-rs/pull/1684)

The F curves use [dd89adf5](https://github.com/kornia/kornia-rs/commit/dd89adf5da54304c27d8b63765fab6f9282b4904). All 43,200 individual pose errors match the earlier build across both modes and splits. E, H and AP3P retain their measurements at [d229d95f](https://github.com/kornia/kornia-rs/commit/d229d95fc8fe3d495b99a71d3b66a96991fa392d). The two modes run through the public API with the same inputs, seed and requested draw cap. These files are kept off the source branch.

## Read or redraw the figures

Run `python plot.py` next to `curves.csv` with Python 3.10 or later. No datasets or extra packages are needed. Each dot or square is a measured setting. At time t, each step gives the maximum panel score among tested settings with mean time ≤ t. A line starts at the cheapest available setting. The rightmost step can reuse any cheaper setting. A step never interpolates across a change of policy. Labels mark the largest draw cap in each reduced band. The PoseBench detail repeats the same held-out points with AUC ≥ 0.74.

- [Held-out records](held.svg)
- [Development records](dev.svg)
- [Panel means](curves.csv) and [per-dataset means](scenes.csv)

`draws` is the requested limit. Adaptive stopping can use fewer. Auto bands start at zero and increase at each switch. Full always uses the last band. `records` counts examples and `units` counts distinct grouping keys within datasets. `us` averages the fastest of three calls per record. `median_us` averages their medians. Each PnP dataset has equal weight for both time and score. All other panels average records. A single seed and one machine cannot establish a universal crossover. Timing includes Python conversion and excludes data loading and evaluation.

## Which records were held out?

The cutoffs were chosen with access to the earlier evaluation panels. Those panels are marked development here. The validation split (held in the CSV) excluded the original tuning and evaluation records. We froze the draw cutoffs before scoring it. We later reused its 600 F pairs when deciding to skip plane recovery through 150 draws. Treat F here as a regression check for that decision. Images, scenes and nearby video frames can recur. The two splits differ in scene coverage. Compare the two modes within a panel.

- E and F share 600 new St Peter’s Square pairs. Exclude the original 300 tuning and 600 evaluation pairs, then take 600 by SHA-256 order of `1684/` plus the key.
- H uses Yorkminster HEB pair bucket 3. The original split used 0 for tuning and 1–2 for evaluation. HPatches and the eight EVD records have no new split here. EVD is only in the CSV files.
- PoseBench keeps up to 200 more non-tuning queries per scene after the original cap of 400, in the loader’s hash order. Heads, Stairs and GreatCourt contribute 200 each and StMarysChurch contributes 45.
- EPOS uses training records after removing every frame seen in tuning or validation. Take 300 records each for T-LESS and YCB-V by the same SHA-256 order. No LM-O frames remain. The 600 object records cover 332 frames.

## Metrics and rerun

E and seven-point F use pose mAA over 1–10 degrees with thresholds of 0.75 and 0.5 px respectively. H uses reprojection mAA over log-spaced 1–20 px tolerances, with a 16 px fit threshold. HEB scores ground-truth correspondences and HPatches scores visible pixels. AP3P uses 4 px with SPRT disabled. PoseBench averages normalized camera-position recall AUC at 0.1, 1 and 5 m. EPOS averages success at paired rotation and translation tolerances from 1°/1 cm through 10°/10 cm, taking the best ground-truth instance without symmetry correction. Solver failures count as misses.

To repeat measurement, build the release Python extension at the revision for each model above. The supplied driver depends on the #1463 benchmark environment and its datasets. It imports the frontier modules from `kornia-ai-docs/scratch/ransac-frontier` at `b411900b` and the `pydegensac/benchmarks` helpers at `a37f413b`. Those loaders and datasets must be available separately. Follow their dataset paths and add the frontier directory to PYTHONPATH. The driver pins thread pools, uses confidence 0.99999999 and seed 4, shuffles call order for each repeat, and checks identical results above each final cutoff.

```sh
mkdir -p results
python sweep.py results held-E held-F held-H held-P dev-E dev-F dev-H dev-P
cp plot.py results/
python results/plot.py
```

The driver keeps record identifiers in local compressed files. Only aggregate data are published here.


## Why Auto skips DEGENSAC through 150 draws

The separate paired experiment in [degensac.csv](degensac.csv) toggled recovery in an instrumented build of d229d95f. The public sweep driver above measures the resulting schedules. It does not expose the experimental toggle. Fast uses capped fits, Final refines the winner and Full uses the default schedule.

The St Peter’s panels contain the 600 validation pairs (stp) and 400 additional pairs (dominant) selected for high plane support at 3 px. Reichstag and Sacré-Cœur each contribute 100 pairs. Both fit thresholds in this table are 0.5 px. The sweep uses three seeds and the Rust defaults control uses one. Budgets reuse pairs. F8 covers the two St Peter’s panels. The synthetic controls vary pixel noise.

Suffix 0 means off and 1 means on. The s columns give pose mAA and us gives mean microseconds. Differences use on minus off. The interval lo to hi uses 2,000 paired bootstrap samples over pairs, keeping seeds together. The checked column counts calls reaching the plane test, gate counts those with at least 75% plane support, and changed compares the final matrix and mask.

No real pair passed the plane test at these thresholds. At 100 draws, skipping it saved 5–12 µs across the tested solver and panel combinations. With precise synthetic matches (0.12 px noise), recovery improved Full at 25 draws from 0.5125 to 0.5465. Full retains recovery at every budget. Auto resumes Full at 151 requested draws.
