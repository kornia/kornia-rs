//! Registration algorithms (e.g. ICP).

use kornia_algebra::{Mat6F64, Vec6F64};

mod icp_vanilla;
pub use icp_vanilla::*;

mod ops;

mod point_to_plane;
pub use point_to_plane::{icp_point_to_plane, PointToPlaneError};

mod rgbd;
pub use rgbd::*;

mod icp;
pub use icp::{
    icp_projective_plane, icp_projective_plane_with, Association, DepthNoise, IcpKernel,
    IcpPlaneCriteria, IcpPlaneResult, IcpWorkspace, PosePrior, RotationPrior,
    DEFAULT_DEGENERACY_RTOL, HYBRID_SWITCH_NORM, MAX_BILINEAR_DEPTH_JUMP,
};

#[cfg(test)]
mod synth;

mod map_icp;
pub use map_icp::{align_to_map, AdaptiveThreshold, MapIcpParams, MapIcpResult};

mod correlative;
pub use correlative::{
    correlative_match, facing_points, CorrelativeError, CorrelativeParams, CorrelativeResult,
    LikelihoodGrid2d, MAX_COORD_CELLS, MAX_GRID_CELLS,
};

mod correlative_kernels;
mod correlative_refine;
pub use correlative_refine::{
    correlative_refine, CorrelativeRefineParams, CorrelativeRefineResult, CorrelativeRefineScratch,
};

/// Packed ICP normal equations: `JᵀJ` from its row-major upper triangle
/// (`acc[..21]`) and `Jᵀr` from `acc[21..27]`.
fn unpack_normal_equations(acc: &[f64]) -> (Mat6F64, Vec6F64) {
    let mut h = Mat6F64::zeros();
    let mut n = 0;
    for a in 0..6 {
        for b in a..6 {
            h[(a, b)] = acc[n];
            h[(b, a)] = acc[n];
            n += 1;
        }
    }
    (h, Vec6F64::from_fn(|a, _| acc[21 + a]))
}
