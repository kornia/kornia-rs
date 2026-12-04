Normalized RANSAC presets, unified termination diagnostics, and Python bindings added as part of `#1463` RANSAC consolidation:

- `kornia_3d::ransac::TerminationReason` (`InsufficientSamples`, `FullSupport`, `ConfidenceReached`, `Stagnation`, `MaxIterations`), reported on `ransac::RansacResult`, `pose::RansacResult`, and `pnp::PnPRansacResult` along with `num_iterations`.
- `kornia_3d::pose::ransac_essential_5pt_normalized` and `pose::RansacParams::DEFAULT_NORMALIZED` (`threshold: 1e-3`) for normalized-coordinate 5-point essential RANSAC.
- `kornia_3d::pnp::solve_pnp_ransac_normalized`, `pnp::RansacParams::DEFAULT` / `DEFAULT_NORMALIZED`, `pnp::Refinement::Polished`, and `PnPRansacResult::{inlier_mask, num_iterations, termination_reason}`.
- Python `kornia_rs.k3d.find_essential`, `kornia_rs.k3d.find_essential_normalized`, `kornia_rs.k3d.solve_pnp_ransac_normalized`, `solve_pnp_ransac(..., refine=)`, and `find_homography(..., confidence=, refit=)`.
