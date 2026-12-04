RANSAC model-consistency, stopping, SPRT, and Python binding fixes (`#1463`):

- `kornia_3d::pnp::solve_pnp_ransac` with `distortion: Some(...)` now undistorts image points once up front (via `kornia_imgproc::calibration::distortion::undistort_normalized_point_iter`) for minimal and linear pinhole solves while scoring, SPRT, LM refinement, and RMSE evaluate exact distorted reprojection error, fixing distortion model consistency for both EPnP and AP3P.
- `kornia_3d::pnp::solve_pnp_ransac` now accepts 3-point AP3P inputs with `refine: true`, runs incumbent-based final LM polish (matching the former Python post-RANSAC polish), and uses the exact without-replacement `f64` adaptive iteration cap (`AdaptiveCap`).
- Standalone `kornia_3d::pose::ransac_homography` no longer stops early after 200 draws without improvement (stagnation remains scoped to `TwoViewEstimator`'s model-selection homography arm).
- `kornia_3d::ransac::run` and `run_with_rng` now pass `consensus.threshold()` to the SPRT verifier when present instead of `RansacConfig::inlier_threshold`, preventing silent threshold divergence.
- Python `kornia_rs.k3d.solve_pnp_ransac` now delegates directly to `kornia_3d::pnp::solve_pnp_ransac`, releases the GIL via `py.detach`, validates element stride alignment before `as_array()`, and treats `seed=None` as a random seed rather than `0`.
