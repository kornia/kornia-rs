RANSAC results now always describe the model they return.

- `ransac_homography` with `refit`: the DLT refit is scored on all matches and kept only if it has more inliers, or as many with a lower residual sum; `inliers`, `inlier_count` and `score` are then the refit's. They used to stay those of the four-point winner. This also applies to Python `find_homography(method=8)`, `TwoViewEstimator` and `two_view_estimate`.
- `TwoViewEstimator` with the homography `refit` on (always in Python `TwoViewEstimator` and `two_view_estimate`; off in the Rust builder's default): the corrected homography inlier count can now pass the homography-versus-fundamental test on non-planar pairs, and the estimate then fails with `AmbiguousCheirality` where it used to return the fundamental-matrix pose. On 300 St Peter's Square pairs with 3 seeds each, 20 of 900 runs changed this way. Falling back to the fundamental matrix in that case is a follow-up.
- `pnp::solve_pnp_ransac` with `refine`: an applied refit returns its own `inliers`, and `reproj_rmse` is computed over them. They used to be the minimal-sample pose's.
- Python `k3d.solve_pnp_ransac` no longer runs an LM polish after RANSAC. The polish replaced the pose but kept the inlier mask of the pose before it, so the returned inliers did not describe the returned pose. The driver's EPnP+LM refit over the inliers, kept only if it does not lose inliers, remains. Where the polish did work this refit does not, the returned pose is now less accurate:
  - on planar points (markers, boards): median rotation error 0.36° → 3.3° with EPnP and 0.24° → 0.68° with AP3P (100 points, 25 outliers, 0.7 px noise);
  - with exactly four EPnP inliers, where no refit runs and the minimal EPnP pose is returned.

  Non-planar scenes with more than four inliers are unaffected. Refinement is revisited in phase 2 of #1463.
