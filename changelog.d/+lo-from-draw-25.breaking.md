The fundamental, essential and PnP RANSAC presets run local optimization earlier, and the fundamental and essential ones on every new best minimal model (#1463). With `refit` (the default):

- `ransac_fundamental`, `ransac_fundamental_8point`, `ransac_essential_5pt`, `ransac_essential_5pt_normalized`, the fundamental arm of `TwoViewEstimator`, and Python `find_fundamental`, `find_essential`, `find_essential_normalized` start local optimization at draw `min(25, max_iterations)` (was `min(50, max_iterations)`) and locally optimize every minimal model that beats all earlier minimal models (was: only one with more inliers than any model optimized before).
- `solve_pnp_ransac` and `solve_pnp_ransac_normalized` (Rust and Python) start local optimization at draw `min(25, max_iterations)` (was `min(50, max_iterations)`).

Runs of at most 25 draws are unchanged. Seeded results of calls with more than 25 draws change.

Measured on the #1463 evaluation pairs, at the same threshold and budget. The setting was chosen on these pairs, so the differences are point estimates:

- Essential (0.75 px): pose mAA +0.016…+0.028 from 50 draws on, for 0.06–0.08 ms more per call. Default `find_essential`: 0.669 → 0.689 (paired 95 % CI of the difference +0.004…+0.037).
- Fundamental (0.5 px): +0.009…+0.030 from 50 draws on, for 0.06–0.08 ms. Default `find_fundamental`: 0.430 → 0.442 (CI −0.006…+0.031).
- PnP: within 0.006 either way on EPOS (LM-O, T-LESS, YCB-V; pose mAA) and PoseBench (7-Scenes, Cambridge Landmarks, ETH3D; position AUC), except AP3P on T-LESS at 50 draws (+0.012), for at most 0.03 ms on EPOS and 6 % on PoseBench.

The cost is larger on easy and on noise-free data. Local optimization now runs first at draw 25, on an earlier seed, and again on each later new best, where it ran once at draw 50 or when sampling stopped; and on exact matches, where all-inlier models tie on support, each residual tie-break is a new seed. On the synthetic scenes of `bench_fundamental` (500 matches, 200 seeds) a fundamental call takes 30 % and 55 % longer at 50 % and 80 % inliers without noise and 4 %, 9 % and 28 % longer at 20 %, 50 % and 80 % inliers with 0.5 px noise; an essential call 1–13 % longer; inlier counts are the same.

`ransac_homography` (`find_homography`) and the generic `ransac::run` driver keep draw 50 and the support rule: with the new trigger HPatchesSeq has the same mAA for 6–14 % more time from 100 draws, and HEB gains at most 0.006 for 3–33 % more.

**Migrate:** nothing to change in calling code. There is no switch for the previous trigger; `refit=False` still returns the best minimal-sample model without local optimization.
