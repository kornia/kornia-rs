RANSAC results now always describe the model they return.

- `ransac_homography` with `refit`: the DLT refit is scored on all matches and kept only if it has more inliers, or as many with a lower residual sum; `inliers`, `inlier_count` and `score` are then the refit's. They used to stay those of the four-point winner. This also applies to Python `find_homography(method=8)`, `TwoViewEstimator` and `two_view_estimate`, and can change whether `TwoViewEstimator` picks H or F.
- `pnp::solve_pnp_ransac` with `refine`: an applied refit returns its own `inliers`, and `reproj_rmse` is computed over them. They used to be the minimal-sample pose's.
- Python `k3d.solve_pnp_ransac` no longer runs an unchecked LM polish after RANSAC that replaced the pose but kept the pre-LM mask. The driver's EPnP+LM refit over the inliers, kept only if it does not lose support, remains; with exactly four EPnP inliers, where there is no refit, the pose is now the minimal EPnP pose.
