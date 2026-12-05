`kornia-3d` RANSAC can draw every sample from a caller-supplied `rand::Rng`,
for example a replay RNG seeded once per run: `ransac_fundamental_with_rng`,
`ransac_fundamental_8point_with_rng`, `ransac_essential_5pt_with_rng`,
`ransac_essential_5pt_normalized_with_rng`, `ransac_homography_with_rng`,
`solve_pnp_ransac_with_rng`, `solve_pnp_ransac_normalized_with_rng` and
`TwoViewEstimator::estimate_with_rng`. The seeded functions return the same
results as before.

`kornia-tensor`, `kornia-image`, `kornia-imgproc` and `kornia-3d` have a
default `rayon` feature: without it they run on the calling thread, return
the same values, and drop rayon (faer's included) from the dependency tree.
`kornia-tensor` and `kornia-image` also have a default `std` feature and build
with `core` + `alloc` without it. A crate that depends on them with
`default-features = false` now gets the serial build; add
`features = ["rayon"]` (and `"std"` for tensor and image) to keep the previous
behaviour.
