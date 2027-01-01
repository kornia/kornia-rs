#![deny(missing_docs)]
#![doc = env!("CARGO_PKG_DESCRIPTION")]
//!
//! # Features
//!
//! - `rayon` (default): data-parallel kernels on the rayon pool, faer's
//!   included. Without it every operation runs on the calling thread, computes
//!   the same result, and rayon leaves the dependency tree. Call a loop of
//!   kernels from a pool worker (e.g. inside `rayon::scope`): called from
//!   another thread, each call sleeps that thread while the pool works, and
//!   the CPU governor may lower the clock (2x slower on one rayon thread on a
//!   Jetson Orin).
//! - `serde`: `Serialize` and `Deserialize` for [`camera::Camera`], its model
//!   types and [`pose::Pose3d`]. Each of the two documents its stored form.
//!
//! # Reproducible RANSAC
//!
//! Each `rand`-seeded RANSAC entry point has a `_with_rng` twin that draws
//! every sample from a caller-supplied `rand::Rng` instead of
//! `RansacParams::random_seed`, for example a replay RNG seeded once per run:
//! [`pose::ransac_fundamental_with_rng`], [`pose::ransac_homography_with_rng`],
//! [`pnp::solve_pnp_ransac_with_rng`] and the others next to their seeded
//! functions. Seeded with `StdRng::seed_from_u64(s)`, each of these twins
//! returns what its seeded function returns for `random_seed: Some(s)`.
//!
//! [`pose::TwoViewEstimator::estimate_with_rng`] runs both arms from the
//! injected RNG too, through two child generators drawn from it, so it does
//! not return what `estimate` returns for the same seed value.
//! [`pnp::rig::ransac_lifted_ap3p`] has no twin: its explicit `u64` seed
//! drives its own splitmix64 stream, so it already replays without `rand`.

// New in Rust 1.98; moving to `as_chunks` is a separate change.
#![allow(clippy::chunks_exact_to_as_chunks)]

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

pub mod rolling_shutter;

/// Stereo geometry: rectification of non-row-aligned camera pairs.
pub mod stereo;

/// 3D transforms algorithms.
pub mod transforms;

/// Truncated signed distance fields: block-hashed volumes fused from
/// pinhole depth cameras, raycast and meshed with marching cubes.
pub mod tsdf;

/// Voxel grids: sparse hash grid, voxel downsampling and voxel density filtering.
pub mod voxel;
