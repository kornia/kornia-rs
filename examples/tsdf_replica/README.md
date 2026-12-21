# TSDF Replica benchmark

Fuses a Replica sequence into a `TsdfVolume` (CPU, `simd` or `scalar`
kernel) or a `CudaTsdfVolume` (`cuda`), then times full meshing and a
raycast of the last frame's view. It writes a JSON summary and an optional
PLY mesh. `scripts/tsdf/bench_open3d_vbg.py` times Open3D's
`VoxelBlockGrid` on the same frames and writes the same top-level fields.
`scripts/tsdf/score_mesh.py` scores any of the meshes against the
ground truth.

## Dataset

Replica in the NICE-SLAM layout:

```
Replica/
  cam_params.json        1200x680, fx=fy=600, cx=599.5, cy=339.5, depth scale 6553.5
  room0/traj.txt         one camera-to-world 4x4 per line, row-major, OpenCV axes
  room0/results/depth000000.png  frame000000.jpg ...
  room0_mesh.ply         ground-truth mesh
  office0/ ...  office0_mesh.ply
```

## Run

Config: truncation 4 voxels, depth range [0.1, 7) m, weight cap `u16::MAX`
(65535 updates, never reached in 2000 frames), colour, mesh weight
threshold 1. The camera uses cx, cy = 599.0, 339.0: Replica's
published values put pixel centres at half-integers, kornia's at integers. The full three-cycle protocol is in
[`docs/benchmark-tsdf.md`](../../docs/benchmark-tsdf.md#reproduce).

```bash
D=/path/to/Replica    # NICE-SLAM layout, see above
PY_O3D=python3        # Python with an Open3D CUDA build
PY_SCORE=python3      # Python with open3d, numpy and scipy

# CPU
cargo run --release -p tsdf_replica -- \
  --scene $D/room0 --voxel 0.02 --backend simd --out room0_simd.json --ply room0_simd.ply
# CUDA: build the kernels first (toolchain setup in docs/cuda-oxide.md)
export PATH=/usr/local/cuda/bin:$PATH
cargo run --release -p kornia-oxide-kernels --example build_ptx
cargo run --release -p tsdf_replica --features cuda -- \
  --scene $D/room0 --voxel 0.02 --backend cuda --out room0_cuda.json --ply room0_cuda.ply
# Open3D VoxelBlockGrid
$PY_O3D scripts/tsdf/bench_open3d_vbg.py \
  --scene $D/room0 --voxel 0.02 --device CUDA:0 --block-count 3500 --out room0_o3d.json --ply room0_o3d.ply
# accuracy / completeness against the ground truth
$PY_SCORE scripts/tsdf/score_mesh.py room0_cuda.ply --gt $D/room0_mesh.ply \
  --cull-to-frustum --traj $D/room0/traj.txt --frames 0:2000
```

`--block-count` is Open3D's initial hash capacity: 3500 / 1000 for room0 at
2 / 5 cm, 2000 / 500 for office0.

## What is timed

* Integrate: one frame per call, decode excluded, the first `--warm` frames
  dropped. `CudaTsdfVolume::integrate` uploads depth and colour, integrates
  and returns after a stream sync; Open3D is bracketed by explicit syncs.
* Mesh: one cold and `--mesh-reps` warm full extractions. Ours returns a host
  mesh, so CUDA timings include the D2H copy (`mesh_includes_d2h`); Open3D's
  stay on the device (its copy is `open3d.mesh_d2h_ms`).
* Raycast: the last frame's view, 5 untimed calls then `--raycast-reps`.
  Ours marches every block and returns host maps; Open3D marches the last
  frame's frustum blocks and returns device maps, timed with and without
  `.cpu()` (`raycast.ms_to_host`, `raycast.ms`). The CPU raycast runs its
  rows in parallel in the `--threads` pool, serially with `--threads 1`.
* Blocks are 8³ voxels here and 16³ in Open3D, so `blocks` counts differ.
  `volume_memory_mb` is ours `memory_bytes()` (on CUDA with index and
  scratch) and Open3D's hash capacity times its voxel bytes.
* `device_peak_delta_mb` is the drop in free device memory, sampled every 50
  frames and after each mesh and raycast call (system-wide on Jetson's
  unified memory).
