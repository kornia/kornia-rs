`kornia_3d::pnp::rig::PrefixSampler` is now private. For rig pose estimation,
use `ransac_lifted_ap3p`, which checks that the hypothesis camera has enough
matches for a full sample.
