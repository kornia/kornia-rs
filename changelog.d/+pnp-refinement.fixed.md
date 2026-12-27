Both PnP refiners report `InvalidInput` for non-finite image points or camera intrinsics and `RefinementFailed` for solver failures.
`refine_pose_lm` returns `CheiralityCheckFailed` when no point has positive depth for the final reprojection RMSE.
