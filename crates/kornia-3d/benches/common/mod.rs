//! Synthetic data shared by several bench targets. Each target compiles this
//! module separately and uses only part of it.
#![allow(dead_code)]

use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64, SO3F64};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::f64::consts::PI;

/// Focal length of both synthetic pinhole cameras (pixels).
pub const FOCAL_PX: f64 = 800.0;
/// Principal point x of both cameras (pixels). Outliers are drawn in a
/// `2·CX_PX × 2·CY_PX` box; inlier projections may fall outside it.
pub const CX_PX: f64 = 320.0;
/// Principal point y of both cameras (pixels).
pub const CY_PX: f64 = 240.0;
/// Camera 2 pose relative to camera 1, `p2 = R p1 + t`, with `R` a
/// rotation about the y axis.
const ROT_Y_RAD: f64 = 0.1;
const T_21: [f64; 3] = [0.5, 0.1, 0.2];

/// A sample of the standard normal distribution.
pub fn gaussian(rng: &mut StdRng) -> f64 {
    let radius = (-2.0 * rng.random_range(f64::MIN_POSITIVE..1.0).ln()).sqrt();
    radius * rng.random_range(-PI..PI).cos()
}

/// Matches between two calibrated views of a random 3D point cloud.
pub struct TwoViewScene {
    /// Points in view 1 (pixels).
    pub x1: Vec<Vec2F64>,
    /// Matching points in view 2 (pixels); the first `num_inliers` are true
    /// projections, the rest uniform random outliers.
    pub x2: Vec<Vec2F64>,
    /// Number of leading true matches.
    pub num_inliers: usize,
    /// Ground-truth fundamental matrix, `x2ᵀ F x1 = 0`.
    pub f: Mat3F64,
    /// Intrinsics shared by both cameras.
    pub k: Mat3F64,
}

/// Random 3D points in front of both cameras (seed 42), projected through
/// `K`. Matches with index `< n·inlier_ratio` are true projections with
/// uniform `±noise_px` noise in view 2; the rest are uniform random points in
/// view 2. With `noise_px == 0` no noise is drawn, so the RNG sequence and the
/// points do not depend on it.
pub fn two_view_scene(n: usize, inlier_ratio: f64, noise_px: f64) -> TwoViewScene {
    let mut rng = StdRng::seed_from_u64(42);
    let k = Mat3F64::from_cols(
        Vec3F64::new(FOCAL_PX, 0.0, 0.0),
        Vec3F64::new(0.0, FOCAL_PX, 0.0),
        Vec3F64::new(CX_PX, CY_PX, 1.0),
    );
    let r = SO3F64::exp(Vec3F64::new(0.0, ROT_Y_RAD, 0.0)).matrix();
    let t = Vec3F64::new(T_21[0], T_21[1], T_21[2]);
    let k_inv = k.inverse();
    let f = k_inv.transpose() * SO3F64::hat(t) * r * k_inv;

    let project = |p: Vec3F64| {
        let q = k * p;
        Vec2F64::new(q.x / q.z, q.y / q.z)
    };
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut num_inliers = 0;
    for i in 0..n {
        let p1 = Vec3F64::new(
            rng.random_range(-2.0..2.0),
            rng.random_range(-1.5..1.5),
            rng.random_range(3.0..8.0),
        );
        x1.push(project(p1));
        x2.push(if (i as f64) < n as f64 * inlier_ratio {
            num_inliers += 1;
            let q = project(r * p1 + t);
            if noise_px > 0.0 {
                Vec2F64::new(
                    q.x + rng.random_range(-noise_px..noise_px),
                    q.y + rng.random_range(-noise_px..noise_px),
                )
            } else {
                q
            }
        } else {
            Vec2F64::new(
                rng.random_range(0.0..2.0 * CX_PX),
                rng.random_range(0.0..2.0 * CY_PX),
            )
        });
    }
    TwoViewScene {
        x1,
        x2,
        num_inliers,
        f,
        k,
    }
}
