# Kornia: kornia-3d

[![Crates.io](https://img.shields.io/crates/v/kornia-3d.svg)](https://crates.io/crates/kornia-3d)
[![Documentation](https://docs.rs/kornia-3d/badge.svg)](https://docs.rs/kornia-3d)
[![License](https://img.shields.io/crates/l/kornia-3d.svg)](https://github.com/kornia/kornia/blob/main/LICENSE)

> **3D computer vision and geometry library.**

## 🚀 Overview

`kornia-3d` focuses on processing 3D data, including point clouds and geometric transformations, and aims to encompass everything 3D, with a roadmap toward richer 3D and map representations for large-scale environments. It provides tools for loading 3D data, performing rigid body transformations, and solving geometric problems like Perspective-n-Point (PnP), point cloud registration, and large-scale mapping

## 🔑 Key Features

*   **Point Cloud I/O:** PLY read/write and PCD read support.
*   **Geometric Transforms:** Apply rigid body transformations (rotation + translation) to point clouds.
*   **Rigid Poses:** `pose::Pose3d` is a world-to-camera `(R, t)`. `Pose3d::rotation_defect` reports how far a composed rotation has drifted off SO(3), and `Pose3d::orthonormalized` projects it back to the nearest proper rotation; `Pose3d::inverse` assumes a rigid pose, `Pose3d::camera_centre` returns the camera position in the world frame, and `Pose3d` converts to and from `Mat4F64` (`from_matrix`/`to_matrix`/`From`), `SE3F64` (`From<SE3F64>`/`to_se3`), and quaternion–translation pairs (`from_quat_translation`/`to_quat_translation`).
*   **Serialization:** the optional `serde` feature implements `Serialize` and `Deserialize` for `camera::Camera`, `PinholeCamera`, `FisheyeCamera`, `Fisheye624Camera` and `pose::Pose3d` (translation `[x, y, z]` plus unit quaternion `[x, y, z, w]`).
*   **Lie Algebra Integration:** Built on `kornia-algebra` for robust SE(3) and SO(3) manipulations.
*   **Registration:** Algorithms like Iterative Closest Point (ICP) for aligning point clouds.
*   **Pose-Graph Optimization:** `pgo::pose_graph_optimize` solves SE(3) pose graphs in `f64` (analytic Jacobians, sparse Levenberg–Marquardt) and returns the cost before and after.
*   **Two-View RANSAC:** Seven-point minimal fundamental hypotheses (every real solution satisfying the oriented epipolar constraint, as in DEGENSAC) via `pose::ransac_fundamental` (`pose::ransac_fundamental_8point` retains the eight-point path), five-point essential RANSAC in pixels (`pose::ransac_essential_5pt`) and normalized coordinates (`pose::ransac_essential_5pt_normalized`), and homography RANSAC (`pose::ransac_homography`). With `refit` (default) every preset runs LO-RANSAC and then polishes its winner once, returning the polished model unless it loses the minimum support: fundamental by Cauchy Levenberg–Marquardt on the Sampson error within 4× the threshold, essential (whose local optimization is an inner RANSAC of linear eight-point fits refined by Levenberg–Marquardt in `(R, t)`) by Cauchy LM on its inliers, homography by one DLT on the matches within half the threshold, PnP by Huber LM within 1.5× the threshold. Default thresholds: 0.5 px fundamental (`RansacParams::DEFAULT`), 0.75 px essential (`RansacParams::DEFAULT_ESSENTIAL`), 16 px homography (`RansacParams::DEFAULT_HOMOGRAPHY`). `pose::RansacParams::confidence` is `f64` (default `0.999999` with 1000 iterations for fundamental and essential, `0.9999` with 2000 for `RansacParams::DEFAULT_HOMOGRAPHY`), adaptive caps use the exact without-replacement all-inlier probability, and every RANSAC result reports `num_iterations` and `ransac::TerminationReason`. `pose::TwoViewEstimator` runs the seven-point fundamental solver by default (`Fundamental8ptSolver` and `EssentialNister5ptSolver` are opt-in). Every `rand`-seeded RANSAC entry point, here and for PnP, has a `_with_rng` twin (`pose::ransac_fundamental_with_rng`, `pnp::solve_pnp_ransac_with_rng`, `pose::TwoViewEstimator::estimate_with_rng`, ...) that draws its samples from a caller-supplied `rand::Rng`, so runs replay from the caller's RNG state. `pnp::rig::ransac_lifted_ap3p` and `pnp::rig::ransac_gp3p` have none: their explicit `u64` seed already replays (their own splitmix64 stream, no `rand`).
*   **PROSAC sampling:** The standalone fundamental, essential, homography and PnP presets have `_guided` variants. Pass `ransac::Guidance` with `Sampling::Prosac(Default::default())` and `scores: None` for matches already sorted best first. For unsorted input, use `Scores::LowerIsBetter` for distances or `Scores::HigherIsBetter` for confidence. Masks retain input order. In Python, set `sampling=k3d.Sampling.prosac()` and optionally pass `scores` with `higher_is_better`. Homography RANSAC defaults to PROSAC when scores are supplied (`Sampling::Auto` in Rust, `sampling=None` with `method=8` in Python). Otherwise sampling defaults to uniform. Pure PROSAC uses a heuristic confidence bound.
*   **Budget-dependent refinement (opt-in):** Set `auto_refit: true` in `pose::RansacParams` or `pnp::RansacParams` (Python standalone estimators accept `auto_refit=True`). With refitting enabled, the requested `max_iterations` selects the schedule once, even if sampling stops early. E, F and H use two short fits at small budgets, then local optimization on the final winner. Both reduced F schedules skip DEGENSAC through 150 requested draws. Pinhole AP3P and P3P use two short Huber steps with increasing point caps. Larger budgets retain full refinement. Crossing a cutoff can change latency and accuracy abruptly. See each parameter type for the cutoffs.
*   **PnP Solvers:** Solve for camera pose given 3D-2D point correspondences (`pnp::solve_pnp`, `pnp::solve_pnp_ransac`, `pnp::solve_pnp_ransac_normalized`), with optional distortion, periodic local optimization every `lo_every` accepted hypotheses (a non-minimal linear EPnP refit on the inliers, then LM from that pose) and a final Huber LM polish of the winner on the correspondences within 1.5× the threshold; without distortion the LM steps use `pnp::refine_pose_lm_analytic`. `pnp::up2p::solve_up2p_multi` returns the up to two poses that fit two correspondences when the vertical direction is known in the world and camera frames, e.g. from an accelerometer; `pnp::PnPMethod::UP2P` runs it inside `pnp::solve_pnp_ransac`. `pnp::refine_pose_lm_analytic` refines a pose by LM without distortion and without allocating on a successful solve (Identity or Huber; `refine_pose_lm` remains the general solver). `pnp::rig::ransac_lifted_ap3p` solves a multi-camera rig's pose from `camera::Ray` matches: AP3P on one camera's rays, lifted to the rig and scored on every camera. `pnp::rig::ransac_gp3p` draws its triples from every camera and solves them by generalized P3P (`pnp::rig::gp3p`).
*   **Rolling-Shutter Cameras:** `rolling_shutter::Readout` gives the capture time of an image row, and `rolling_shutter::derotate_normalized` moves the matches of a frame to one time with a known rotation (e.g. from a gyro), for `pnp::solve_pnp_ransac_normalized`. `cargo run --release -p kornia-3d --example rolling_shutter_pnp -- dataset-seq1` compares the paths on a recording of TUM-RSVI.
    Use `rolling_shutter::refine_pose_velocity` to refine the pose and estimate translation during readout. `PoseVelocity::pose_at` returns the camera-to-world pose at a row time.
*   **Dense Linear Algebra:** `linalg::dense_llt::DenseLlt` is a reusable dense Cholesky factor on an explicit `faer::Par`, bit-identical to `Mat::llt` on the same parallelism. `linalg::schur::schur_complement` eliminates variables from a quadratic and returns the marginal prior with its gradient and cost.
*   **Dense Linear Algebra:** `linalg::dense_llt::DenseLlt` is a reusable dense Cholesky factor on an explicit `faer::Par`, bit-identical to `Mat::llt` on the same parallelism.
*   **Camera Models:** `camera::Fisheye624Camera` is Aria's radial-tangential thin-prism fisheye (projectaria-tools `FISHEYE624`), also as `Camera::Fisheye624`.
*   **Triangulation:** `pose::triangulate_matched_points_two_cameras` triangulates pairs seen by two different camera models, with optional per-pair reprojection thresholds per view.
*   **Depth Images:** `depth::DepthImage` (a `u16` / `f32` depth image with its `meter`, units per metre) with `to_pointcloud`, which unprojects it into a point cloud, and `register` / `register_into`, which reproject it into a second pinhole camera with a z-buffer and an optional splat. CUDA twins (`depth::CudaDepthProjector`, feature `cuda`) give identical results on device-resident depth images.
*   **TSDF fusion:** `tsdf::TsdfVolume` is a block-hashed truncated signed distance field (8³ blocks) that fuses several pinhole depth cameras (`u16` or `f32` depth, optional colour) in one step, with a scalar kernel and a `Simd` kernel (blocks in parallel inside a rayon pool, NEON per block on aarch64) that store identical bits. It raycasts depth, vertex, normal and colour maps of a pinhole view (also into the RGB-D ICP's `registration::RgbdPyramid`) and extracts marching-cubes meshes (`mesh::TriangleMesh`), in full or incrementally (changed blocks and their neighbours, every block after a `MeshParams` change). A warmed step or raycast allocates nothing while the volume and workspace capacity cover it (`TsdfVolume::reserve`, `TsdfWorkspace::reserve`). A warmed `update_mesh_cache` also needs the cache's capacity (`BlockMeshCache::with_capacity`; compaction moves rows in place); `extract_mesh_into` and `BlockMeshCache::write_into` need the output mesh's capacity. `tsdf::SubmapTsdf` maps several agents, each with a rig of sensors, into submaps over one shared voxel arena: each agent integrates into its own active submap, a per-agent `SpawnPolicy` starts new ones, within one `integrate_batch` call steps are applied in `(stamp, agent, sensor)` order, so any arrival order in that call gives the same bits (across calls an agent's non-increasing stamp is rejected with `StaleStamp`, and when agents compete for shared capacity the call boundaries can change the result), and a loop closure moves submaps rigidly (`set_submap_poses`) without re-integrating. Raycasts keep the nearest hit over the submaps and meshes come out in the world frame. With the `cuda` feature, `tsdf::CudaTsdfVolume` and `tsdf::CudaSubmapTsdf` keep the voxels on the GPU (cuda-oxide kernels, compute capability 7.5 or newer) and integrate, raycast and mesh (in full or incrementally) with bits identical to the CPU volume; warmed calls make no host allocation. Timings and mesh accuracy against Open3D on Replica: [`docs/benchmark-tsdf.md`](../../docs/benchmark-tsdf.md).
*   **Serial builds:** the default `rayon` feature runs the parallel kernels (and faer) on the rayon pool; with `default-features = false` they run on the calling thread with the same results and rayon leaves the dependency tree.
*   **Voxel Grids and Outlier Filters:** `voxel::VoxelGrid` is a sparse hash voxel grid with 6/18/26-neighbour iteration; `voxel::VoxelView` groups a cloud by voxel without copying it and reduces it to one point per voxel (`first` / `nearest` as a zero-copy `pointcloud::PointCloudView`, `centroids` as a new cloud) in a deterministic key order, `voxel::voxel_downsample` is the one-call owned form; `voxel::remove_sparse_voxels` drops points in voxels with few occupied neighbours. `PointCloud::select` gives a `PointCloudView` of the points at given indices. `pointcloud::filter` has radius and statistical outlier removal, which drop non-finite points (as PCL does), with a reusable `OutlierFilter` scratch for repeated calls. With the `cuda` feature, `voxel::CudaVoxelFilter` downsamples and counts voxel neighbours on the device with results identical to the CPU, in the same order; it needs a GPU of compute capability 7.0 (sm_70) or newer and reports `VoxelError::UnsupportedComputeCapability` on older ones, where the host `VoxelDownsampler` is the fallback. `voxel::VoxelPointMap` is the scan-to-map local map of KISS-ICP-style lidar odometry: capped, spaced points per voxel, distance eviction and a pruned 27-voxel nearest-point query.

### Affine cameras

`camera::AffineCamera` stores a float64 2×4 world-to-pixel matrix, with
analytical Jacobians for its eight additive coefficients and the 3D point.
It supports affine reconstruction and weak-perspective approximations without
imposing orthogonality or metric scale. Extrinsics are included in the matrix;
there is no unique optical centre or inverse projection.

### Affine bundle adjustment

`ba_affine::bundle_adjust_affine` jointly refines affine camera matrices and 3D
points in float64. It uses analytical Jacobians, vector-norm Cauchy loss and
Levenberg–Marquardt with Schur elimination of point blocks. Four noncoplanar
fixed points define the affine frame; when any point is free, each of the four
must be seen in at least two views with non-parallel viewing directions (the
directions cannot be checked before solving). Extra fixed points add geometric
constraints. Inputs must form one connected observation graph, with at least
four observations per camera and two views per free point. These visibility
checks are necessary, but do not guarantee local geometric identifiability.

The solver normalizes world coordinates internally and returns the original
coordinate frame, exact fixed points, costs and convergence statistics.
It targets few-camera, many-point problems: the reduced camera matrix is dense
(O(C²) storage and O(C³) factorization). It does not impose metric camera
constraints, optimize shared intrinsics, or mix camera types. Exhausting the
iteration budget, or the damping trials after some progress, returns the last
accepted state with `converged = false`. Reaching the numerical floor of the
cost counts as converged. Only exhausting the damping trials before any accepted
step, away from that floor, returns an error.

Run the deterministic four-camera, 10,000-point benchmark with:
`cargo bench -p kornia-3d --bench bench_affine_ba`.

## 📦 Installation

Add the following to your `Cargo.toml`:

```toml
[dependencies]
# Use the git revision until a release includes read_ply and write_ply_*.
kornia-3d = { git = "https://github.com/kornia/kornia-rs", package = "kornia-3d" }
```

## 🛠️ Usage

### Reading a Point Cloud

```rust
use kornia_3d::io::ply::read_ply;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The vertex layout is read from the header: ASCII or binary
    // little-endian, with optional colors and normals.
    let pc = read_ply("cloud.ply")?;
    println!("Loaded {} points", pc.len());
    if let Some(p) = pc.points().first() {
        println!("First point: {:?}", p);
    }
    Ok(())
}
```

`read_ply` skips unknown scalar properties, so OpenSplat's `f_dc_*` color
coefficients are not decoded; for a binary OpenSplat file, use `read_ply_binary`
with `PlyType::OpenSplat`. `read_ply_binary` supports only those fixed layouts;
for an ASCII or differently laid-out file, use `read_ply`. It reads fixed
records until EOF, so its file must not contain elements after `vertex`.

### Writing a Point Cloud

```rust
use kornia_3d::io::ply::write_ply_binary;
use kornia_3d::pointcloud::PointCloud;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cloud = PointCloud::new(
        vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
        Some(vec![[255, 0, 0], [0, 255, 0]]),
        Some(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    );
    write_ply_binary("cloud.ply", &cloud)?;
    Ok(())
}
```

Use `write_ply_ascii` for a text file. Colors and normals are optional; the
header declares only the properties present. Coordinates and normals are
written as `f32`, colors as `u8`.

## 🧩 Modules

*   **`io`**: Input/Output for 3D file formats.
*   **`lidar`**: LiDAR sweeps with per-point time, deskew (generic and constant-velocity), multi-lidar merge, 2D `LaserScan`.
*   **`linalg`**: Linear algebra utilities.
*   **`mesh`**: Indexed triangle meshes (`mesh::TriangleMesh`), written as binary PLY by `io::ply::write_ply_mesh`.
*   **`ops`**: Operations on 3D data processing.
*   **`pointcloud`**: Point cloud data structures and operations.
*   **`pnp`**: Perspective-n-Point solvers.
*   **`pose`**: Pose estimation algorithms.
*   **`registration`**: Point cloud alignment (ICP), and 2D scan matching on a likelihood grid: `correlative_match` searches its cells, `correlative_refine` refines the pose below a cell and returns its information.
*   **`transforms`**: Geometric transformations for 3D points.
*   **`tsdf`**: TSDF volumes and multi-agent submaps (CPU and CUDA), multi-camera depth integration, raycasting and marching cubes.

## 💡 Related Examples

You can find comprehensive examples in the `examples` folder of the repository:

*   [`pnp_demo`](../../examples/pnp_demo): Example of solving the Perspective-n-Point problem.
*   [`icp_registration`](../../examples/icp_registration): Point cloud registration using ICP.

## 🤝 Contributing

Contributions are welcome! This crate is part of the Kornia workspace. Please refer to the main repository for contribution guidelines.

## 📄 License

This crate is licensed under the Apache-2.0 License.
