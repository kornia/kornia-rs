//! Shared correspondence sample types for custom [`super::Estimator`] impls.
//!
//! Using owned, named-field structs over tuples makes custom two-view and
//! 2D-3D estimator implementations explicit and self-documenting.

use kornia_algebra::{Vec2F64, Vec3F64};

/// One 2D-2D correspondence between two images.
///
/// Coordinate convention is defined by the [`super::Estimator`] consuming it
/// (pixel coordinates vs calibrated normalized coordinates `K⁻¹ · [x, y, 1]ᵀ`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match2d2d {
    /// Point in image 1.
    pub x1: Vec2F64,
    /// Point in image 2.
    pub x2: Vec2F64,
}

impl Match2d2d {
    /// Construct a 2D-2D match.
    #[inline]
    pub fn new(x1: Vec2F64, x2: Vec2F64) -> Self {
        Self { x1, x2 }
    }
}

/// One 3D-2D correspondence (world point ↔ image observation) for absolute pose
/// estimation (PnP).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match2d3d {
    /// 3D point in the world frame.
    pub object: Vec3F64,
    /// Image observation.
    pub image: Vec2F64,
}

impl Match2d3d {
    /// Construct a 3D-2D match.
    #[inline]
    pub fn new(object: Vec3F64, image: Vec2F64) -> Self {
        Self { object, image }
    }
}
