`kornia_3d::pnp::rig::ransac_lifted_ap3p` now returns `PnPError::InvalidInput`
for negative or non-finite pixel thresholds. Zero remains valid.
