//! Perspective-n-Point (PnP) solvers and robust pose estimation.

/// EPnP solver implementation.
pub mod epnp;

/// RANSAC for robust PnP pose estimation.
pub mod ransac;

/// LM-based pose refinement.
pub mod refine;

/// LM pose refinement without distortion that does not allocate.
pub mod refine_analytic;

/// AP3P solver implementation.
pub mod ap3p;

/// P3P solver of Ding et al. (CVPR 2023).
pub mod p3p;

/// Upright two-point solver (UP2P) for a known vertical direction.
pub mod up2p;

/// Multi-camera rig pose from ray matches: AP3P lifted to the rig and generalized P3P, with RANSAC.
pub mod rig;

/// SQPnP: least-squares pose from all points, for flat targets that are small or noisy.
pub mod sqpnp;

mod ops;
mod reprojection;
#[cfg(test)]
mod tests_flat;
#[cfg(test)]
mod tests_refine;

pub use ap3p::{AP3PParams, AP3P};
pub use epnp::{EPnP, EPnPParams};
use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;
pub use p3p::P3P;
pub use ransac::{
    solve_pnp_ransac, solve_pnp_ransac_guided, solve_pnp_ransac_guided_with_rng,
    solve_pnp_ransac_normalized, solve_pnp_ransac_normalized_guided,
    solve_pnp_ransac_normalized_guided_with_rng, solve_pnp_ransac_normalized_with_rng,
    solve_pnp_ransac_with_rng, PnPRansacError, PnPRansacResult, RansacParams, Refinement,
};
pub use refine::{refine_pose_lm, LMRefineParams};
pub(crate) use refine_analytic::{minimize, pinhole_point_jacobian, pose_jacobian_rows};
pub use refine_analytic::{refine_pose_lm_analytic, refine_pose_lm_analytic_supports};
pub use sqpnp::SQPnP;
use thiserror::Error;
pub use up2p::UP2PParams;

/// Error types for PnP solvers.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PnPError {
    /// Invalid input data - insufficient correspondences for the specific solver.
    #[error("PnP solver requires {required} 2D-3D correspondences, got {actual}")]
    InsufficientCorrespondences {
        /// Minimum number of correspondences required by the solver.
        required: usize,
        /// Actual number of correspondences provided.
        actual: usize,
    },

    /// Invalid input data - mismatched array lengths with descriptive labels.
    #[error("Mismatched array lengths: {left_name} ({left_len}) != {right_name} ({right_len})")]
    MismatchedArrayLengths {
        /// Label for the left-hand slice.
        left_name: &'static str,
        /// Length of the left-hand slice.
        left_len: usize,
        /// Label for the right-hand slice.
        right_name: &'static str,
        /// Length of the right-hand slice.
        right_len: usize,
    },

    /// The input points, initial pose, camera intrinsics or refinement parameters are invalid.
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Pose refinement failed during setup, optimization or pose recovery.
    #[error("Pose refinement failed: {0}")]
    RefinementFailed(String),

    /// Singular value decomposition failed.
    #[error("SVD computation failed: {0}")]
    SvdFailed(String),

    /// All returned poses placed the points behind the camera.
    #[error("Cheirality check failed: all mathematically valid poses place the 3D points behind the camera lens.")]
    CheiralityCheckFailed,
}

/// Numeric tolerances used by linear algebra routines throughout the PnP pipeline.
#[derive(Debug, Clone)]
pub struct NumericTol {
    /// Tolerance for singular-value decomposition.
    pub svd: f32,
    /// Epsilon threshold for determinant / singular-value checks when deciding whether to fall back to a pseudo-inverse.
    pub eps: f32,
}

impl Default for NumericTol {
    fn default() -> Self {
        Self {
            svd: 1e-12,
            eps: 1e-12,
        }
    }
}

/// Result returned by any PnP solver.
///
/// The rotation matrix maps coordinates from the **world** frame to the
/// **camera** frame.
#[derive(Debug, Clone)]
pub struct PnPResult {
    /// Estimated rotation matrix.
    pub rotation: Mat3AF32,
    /// Estimated translation vector.
    pub translation: Vec3AF32,
    /// Rodrigues axis-angle representation of the rotation.
    pub rvec: Vec3AF32,
    /// Root-mean-square reprojection error in pixels (if computed).
    pub reproj_rmse: Option<f32>,
    /// Number of iterations taken (if applicable).
    pub num_iterations: Option<usize>,
    /// Whether the solver converged (if applicable).
    pub converged: Option<bool>,
}

/// Trait for PnP solvers.
pub trait PnPSolver {
    /// Solver-specific parameters.
    type Param;

    /// Solve for camera pose given 2D-3D correspondences.
    ///
    /// # Arguments
    /// - `world` – 3-D coordinates in the world frame.
    /// - `image` – Corresponding pixel coordinates.
    /// - `k` – Camera intrinsics matrix.
    /// - `distortion` – Optional camera distortion model (image-space).
    /// - `params` – Solver-specific parameters.
    fn solve(
        world: &[Vec3AF32],
        image: &[Vec2F32],
        k: &Mat3AF32,
        distortion: Option<&PolynomialDistortion>,
        params: &Self::Param,
    ) -> Result<PnPResult, PnPError>;
}

/// Enumeration of the Perspective-n-Point algorithms available in this module.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum PnPMethod {
    /// Efficient PnP solver with a user-supplied parameter object.
    EPnP(EPnPParams),
    /// Efficient PnP solver with the module's default parameters. Inside
    /// [`solve_pnp_ransac`] it solves the 4-point minimal samples without LM;
    /// with `refit` (the default) the winner is then polished by Huber
    /// Levenberg–Marquardt from the RANSAC pose. The optional periodic LO (`lo_every > 0`) refits the
    /// incumbent's inliers with linear EPnP followed by Levenberg–Marquardt
    /// from that pose, as for AP3P.
    EPnPDefault,
    /// Algebraic Perspective-3-Point solver with a user-supplied parameter object.
    AP3P(AP3PParams),
    /// Algebraic Perspective-3-Point solver with the module's default parameters.
    AP3PDefault,
    /// Perspective-3-Point solver of Ding et al. (CVPR 2023): AP3P's poses on
    /// well-posed samples, plus the roots AP3P's quartic misses on real ones,
    /// from a cubic instead of a quartic. It has no parameters.
    P3P,
    /// Upright two-point solver ([`up2p`]) for a vertical direction known in the
    /// world and camera frames, e.g. from an accelerometer. [`solve_pnp`] takes
    /// two matches, ignores `distortion` and returns the first of up to two poses.
    ///
    /// Inside [`solve_pnp_ransac`] a sample of two is likelier to hold only
    /// correct matches than a sample of three. Every sampled pose inherits the
    /// error of the vertical. Two steps can remove it, and both need at least four
    /// matches near the best pose: the refinement of [`RansacParams::refit`], and
    /// the periodic refit of [`RansacParams::lo_every`], which is kept only if it
    /// finds more inliers. The result may keep the full error unless
    /// [`PnPRansacResult::refinement`] is [`Refinement::Polished`]. With 20 or
    /// more correct matches this finds the pose about as often as [`Self::P3P`]
    /// for errors up to about 1°; above that prefer P3P. With only a few correct
    /// matches it finds the pose more often than P3P if the vertical is accurate,
    /// but P3P is safer from an error of about 0.5°. A wrong vertical is not an
    /// error, it gives a wrong pose with few inliers: check `inliers.len()`.
    ///
    /// Two matches alone can fit two poses, both with full support. RANSAC returns
    /// one of them, and the inlier count cannot tell them apart;
    /// [`up2p::solve_up2p_multi`] returns both.
    UP2P(UP2PParams),
}

/// Dispatch function that routes to the chosen PnP solver.
pub fn solve_pnp(
    world: &[Vec3AF32],
    image: &[Vec2F32],
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    method: PnPMethod,
) -> Result<PnPResult, PnPError> {
    match method {
        PnPMethod::EPnP(params) => EPnP::solve(world, image, k, distortion, &params),
        PnPMethod::EPnPDefault => EPnP::solve(world, image, k, distortion, &EPnPParams::default()),
        PnPMethod::AP3P(params) => AP3P::solve(world, image, k, distortion, &params),
        PnPMethod::AP3PDefault => AP3P::solve(world, image, k, distortion, &AP3PParams::default()),
        PnPMethod::P3P => P3P::solve(world, image, k, distortion, &()),
        PnPMethod::UP2P(params) => up2p::solve_up2p_multi(world, image, k, &params)?
            .into_iter()
            .next()
            .ok_or(PnPError::CheiralityCheckFailed),
    }
}
