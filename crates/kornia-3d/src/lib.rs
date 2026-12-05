#![deny(missing_docs)]
#![doc = env!("CARGO_PKG_DESCRIPTION")]

/// Bundle adjustment solver.
pub mod ba;

/// Schur-complement bundle adjustment (dense reduced camera system).
pub mod ba_schur;

/// Float64 affine bundle adjustment with dense Schur elimination.
pub mod ba_affine;

/// Pinhole camera model with Brown-Conrady distortion and Kannala-Brandt fisheye model.
pub mod camera;

/// Depth images (`DepthImage`) to 3D: unprojection to point clouds and registration into another camera.
pub mod depth;

/// I/O utilities for reading and writing 3D data.
pub mod io;

/// LiDAR sweeps: per-point time, planar laser scans, deskew and multi-sensor merge.
pub mod lidar;

/// Linear algebra utilities.
pub mod linalg;

/// Indexed triangle meshes.
pub mod mesh;

/// Operations on 3D data processing.
pub mod ops;

/// Point cloud traits.
pub mod pointcloud;

/// Pose estimation algorithms.
pub mod pose;

/// Perspective-n-Point (PnP) solvers.
pub mod pnp;

/// SE(3) pose graph optimization (loop-closure backend).
pub mod pgo;

/// Data parallelism with or without rayon (the `rayon` feature).
mod parallel;

/// Generic RANSAC traits and config shared by all robust estimators.
pub mod ransac;

/// Registration algorithms.
pub mod registration;

/// Stereo geometry: rectification of non-row-aligned camera pairs.
pub mod stereo;

/// 3D transforms algorithms.
pub mod transforms;

/// Truncated signed distance fields: block-hashed volumes fused from
/// pinhole depth cameras, raycast and meshed with marching cubes.
pub mod tsdf;

/// Voxel grids: sparse hash grid, voxel downsampling and voxel density filtering.
pub mod voxel;
