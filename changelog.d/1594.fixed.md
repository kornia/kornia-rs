RANSAC results describe the model they return.

- `ransac_homography` with `refit`: the DLT refit is scored on all matches and kept only if it has more inliers, or as many with a lower residual sum; `inliers`, `inlier_count` and `score` are then the refit's. They used to stay those of the four-point winner. This also applies to Python `find_homography(method=8)`.
- `TwoViewEstimator` no longer fails when its homography RANSAC finds no model; the homography then cannot win and the epipolar pose is returned.
- `pnp::solve_pnp_ransac` with `refine`: an applied refit returns its own `inliers`, and `reproj_rmse` is computed over them. They used to be the minimal-sample pose's.
- Python `k3d.solve_pnp_ransac` returns the inlier mask of the pose it returns. It used to run a Levenberg–Marquardt polish after RANSAC and return the mask of the pose before it; the pose itself is unchanged. That polish now runs inside `ransac::run` and `run_with_rng` for `EPnPEstimator` and `AP3PEstimator`, so Rust callers get it too, with the inliers recounted for the polished pose. It matters on coplanar points, where the EPnP refit fails, and with exactly four inliers, where no refit runs.
