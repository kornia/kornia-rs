`kornia-3d` RANSAC is now LO-RANSAC by default, with new default thresholds for the two-view presets (`#1463`):

- **`refit` means LO-RANSAC, and it is on by default.** Every minimal model that beats all earlier minimal models is locally optimized during sampling, from draw `min(50, max_iterations)` on; a model found earlier is optimized at that draw, or when sampling stops. Polished models replace the incumbent only if they score strictly better, and the adaptive stopping bound tightens with their support. The local optimization per preset:
  - `ransac_fundamental` / `ransac_fundamental_8point`: five least-squares fits on random samples of 24 of the model's inliers, each followed by four eight-point refits annealed from 2× the threshold (was: LO+ threshold annealing once after sampling); DEGENSAC still runs once after sampling.
  - `ransac_essential_5pt` / `ransac_essential_5pt_normalized`: robust Levenberg–Marquardt in `(R, t)` on the Sampson error, Geman-McClure loss of width three times the model's inlier noise scale (`refit` used to be ignored).
  - `ransac_homography`: four DLT refits annealed from 4× the threshold, at most 512 inliers each (was: one DLT on the final inliers).
  - `solve_pnp_ransac` / `solve_pnp_ransac_normalized`: Huber Levenberg–Marquardt on at most 128 correspondences within 1.5 thresholds of the pose, before the existing final refit and polish.
  - The generic `ransac::run` / `run_with_rng`: `Estimator::refit` on the inliers of every new best minimal model (in addition to `lo_every`).

  `RansacParams::DEFAULT.refit` is now `true` (was `false`), and so are the Python defaults of `find_fundamental`, `Fundamental7ptSolver`, `Fundamental8ptSolver` and `EssentialNister5ptSolver`; `TwoViewEstimator` runs LO-RANSAC in both arms. `min_inliers` applies to the returned, polished model, so a call whose best minimal model fell short of it can now succeed. Seeded results change for every call with `refit`.
- **Default thresholds** (Python `kornia_rs.k3d`): `find_fundamental` `ransac_threshold` 1.0 → 0.5 px, `find_essential` 1.0 → 0.5 px, `find_essential_normalized` 0.001 → 0.0005, `find_homography` 3.0 → 4.0 px; Rust `RansacParams::DEFAULT_NORMALIZED.threshold` 1e-3 → 5e-4. They are the best LO-RANSAC thresholds on the tuning pairs of the CVPR 2020 RANSAC tutorial; `RansacParams::DEFAULT` (and so `TwoViewEstimator`) keeps 1 px.

**Migrate:** pass `refit: false` (Python `refit=False`) for plain RANSAC, and an explicit threshold to keep the previous one.
