`bundle_adjust_schur` now uses the right derivative of the depth residual for rotated cameras.
Solves with depth measurements could stop at poses that were not a minimum of the cost.
