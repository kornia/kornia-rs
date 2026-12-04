//! Concrete [`super::Estimator`] implementations for kornia-3d's geometric
//! solvers.
//!
//! Each estimator wraps a pure-math entry point (`fundamental_7point`,
//! `essential_5pt`, `homography_4pt2d`, `solve_epnp`) so the porting layer
//! supplies the trait plumbing that lets the
//! generic RANSAC driver reuse them.

mod ap3p;
mod epnp;
mod essential;
mod fundamental;
mod homography;

pub use ap3p::AP3PEstimator;
pub use epnp::EPnPEstimator;
pub use essential::EssentialEstimator;
pub use fundamental::{Fundamental8PointEstimator, FundamentalEstimator};
pub use homography::HomographyEstimator;

use kornia_algebra::{Mat3AF32, Vec2F32, Vec3AF32};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;

use crate::pnp::{refine_pose_lm, LMRefineParams, PnPResult};
use crate::ransac::Match2d3d;

/// Fewest inliers the PnP polish runs on: Levenberg–Marquardt needs more
/// residuals (two per point) than the pose has parameters (six).
const PNP_POLISH_MIN_INLIERS: usize = 4;
/// Levenberg–Marquardt iterations of the PnP polish.
const PNP_POLISH_MAX_ITERATIONS: usize = 20;
/// Cost change at which the PnP polish stops.
const PNP_POLISH_COST_TOLERANCE: f32 = 1e-6;

/// Levenberg–Marquardt from `(rotation, translation)` over `inliers`: the
/// [`super::Estimator::polish`] step of the PnP estimators. `None` below
/// [`PNP_POLISH_MIN_INLIERS`] inliers or when the solver fails.
fn polish_pnp_pose(
    k: &Mat3AF32,
    distortion: Option<&PolynomialDistortion>,
    rotation: &Mat3AF32,
    translation: &Vec3AF32,
    inliers: &[Match2d3d],
) -> Option<PnPResult> {
    if inliers.len() < PNP_POLISH_MIN_INLIERS {
        return None;
    }
    let world: Vec<Vec3AF32> = inliers
        .iter()
        .map(|s| Vec3AF32::new(s.object.x as f32, s.object.y as f32, s.object.z as f32))
        .collect();
    let image: Vec<Vec2F32> = inliers
        .iter()
        .map(|s| Vec2F32::new(s.image.x as f32, s.image.y as f32))
        .collect();
    let params = LMRefineParams::default()
        .with_max_iterations(PNP_POLISH_MAX_ITERATIONS)
        .with_cost_tolerance(PNP_POLISH_COST_TOLERANCE);
    refine_pose_lm(
        &world,
        &image,
        k,
        rotation,
        translation,
        distortion,
        &params,
    )
    .ok()
}

#[cfg(test)]
pub(crate) mod test_support {
    use kornia_algebra::{Mat3AF32, Vec2F64, Vec3AF32, Vec3F64};

    use crate::ransac::Match2d3d;

    /// A 5 × 4 lattice on the plane z = 0, projected without noise by a camera
    /// 4 m away and rotated 12° about y (f = 800 px, principal point (640, 480)).
    pub(crate) struct CoplanarScene {
        pub k: Mat3AF32,
        pub matches: Vec<Match2d3d>,
        pub rotation: Mat3AF32,
        pub translation: Vec3AF32,
    }

    impl CoplanarScene {
        pub(crate) fn new() -> Self {
            let k = Mat3AF32::from_cols(
                Vec3AF32::new(800.0, 0.0, 0.0),
                Vec3AF32::new(0.0, 800.0, 0.0),
                Vec3AF32::new(640.0, 480.0, 1.0),
            );
            let (s, c) = 12f32.to_radians().sin_cos();
            let rotation = Mat3AF32::from_cols(
                Vec3AF32::new(c, 0.0, -s),
                Vec3AF32::new(0.0, 1.0, 0.0),
                Vec3AF32::new(s, 0.0, c),
            );
            let translation = Vec3AF32::new(0.2, -0.1, 4.0);
            let mut matches = Vec::new();
            for i in 0..5 {
                for j in 0..4 {
                    let p = Vec3AF32::new(-1.0 + 0.5 * i as f32, -0.75 + 0.5 * j as f32, 0.0);
                    let pc = rotation * p + translation;
                    let u = 800.0 * pc.x / pc.z + 640.0;
                    let v = 800.0 * pc.y / pc.z + 480.0;
                    matches.push(Match2d3d::new(
                        Vec3F64::new(p.x as f64, p.y as f64, 0.0),
                        Vec2F64::new(u as f64, v as f64),
                    ));
                }
            }
            Self {
                k,
                matches,
                rotation,
                translation,
            }
        }

        /// The true pose turned 2° about x and moved 5 cm along x.
        pub(crate) fn disturbed_pose(&self) -> (Mat3AF32, Vec3AF32) {
            let (s, c) = 2f32.to_radians().sin_cos();
            let turn = Mat3AF32::from_cols(
                Vec3AF32::new(1.0, 0.0, 0.0),
                Vec3AF32::new(0.0, c, s),
                Vec3AF32::new(0.0, -s, c),
            );
            (
                turn * self.rotation,
                self.translation + Vec3AF32::new(0.05, 0.0, 0.0),
            )
        }

        /// Rotation error (degrees) and translation error (m) of a pose.
        pub(crate) fn pose_error(&self, rotation: &Mat3AF32, translation: &Vec3AF32) -> (f32, f32) {
            let trace: f32 = rotation
                .to_cols_array()
                .iter()
                .zip(self.rotation.to_cols_array())
                .map(|(a, b)| a * b)
                .sum();
            let angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
            let d = *translation - self.translation;
            (angle, (d.x * d.x + d.y * d.y + d.z * d.z).sqrt())
        }
    }
}
