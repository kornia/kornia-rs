"""Open3D tensor VoxelBlockGrid baseline for examples/tsdf_replica.

One process times one (scene, voxel, device) run and writes a JSON with the
same top-level fields as the kornia-rs example. Frames are decoded one at a
time outside the timer. Integrate timer: sync -> depth/colour to device (H2D)
-> compute_unique_block_coordinates -> integrate (block allocation included)
-> sync. Mesh and ray_cast timers end on a sync with the result on the
device (D2H excluded; `mesh_d2h_ms` reports the mesh copy apart).

Config "Row M": truncation 4 voxels, depth range [0.1, 7) m, mesh weight
threshold 1, tsdf/weight/colour as float32, 16^3 voxel blocks. traj.txt
camera-to-world poses are used as-is (OpenCV axes); extrinsic = inv(c2w).
"""

import argparse
import ctypes
import json
import time

import numpy as np
import open3d as o3d
import open3d.core as o3c

TRUNC_VOXELS = 4.0
DEPTH_MIN = 0.1
DEPTH_MAX = 7.0
WEIGHT_THRESHOLD = 1.0
DEPTH_SCALE = 6553.5
BLOCK_RESOLUTION = 16
WIDTH, HEIGHT = 1200, 680
RAYCAST_WARM = 5
RANGE_MAP_DOWN = 8
MEMORY_EVERY = 50
CUDART = ("libcudart.so", "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so")


def load_cudart():
    for name in CUDART:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def stats(x):
    if len(x) == 0:
        return None
    x = np.asarray(x, float)
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), min=float(x.min()), max=float(x.max()),
                std=float(x.std()))


def main():
    """Run the sequence through Open3D's VoxelBlockGrid and print the JSON summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene directory holding traj.txt and results/")
    ap.add_argument("--voxel", type=float, default=0.02, help="voxel edge in metres")
    ap.add_argument("--device", default="CUDA:0", help="Open3D device, CUDA:0 or CPU:0")
    ap.add_argument("--block-count", type=int, required=True, help="initial hash map capacity (blocks)")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--warm", type=int, default=5, help="leading frames left out of the statistics")
    ap.add_argument("--mesh-reps", type=int, default=3, help="timed full meshes after the cold one")
    ap.add_argument("--raycast-reps", type=int, default=50)
    ap.add_argument("--out", required=True, help="summary JSON output")
    ap.add_argument("--ply", help="PLY output of the final mesh")
    a = ap.parse_args()

    dev = o3c.Device(a.device)
    is_cuda = a.device.startswith("CUDA")
    sync = o3c.cuda.synchronize if is_cuda else (lambda: None)
    rt = load_cudart() if is_cuda else None

    def free_bytes():
        if rt is None:
            return None
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        if rt.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t)) != 0:
            return None
        return f.value

    K = o3c.Tensor([[600.0, 0, 599.5], [0, 600.0, 339.5], [0, 0, 1]], o3c.float64)
    traj = np.loadtxt(f"{a.scene}/traj.txt").reshape(-1, 4, 4)
    if a.frames <= a.warm:
        raise SystemExit(f"--frames {a.frames} must exceed --warm {a.warm}")
    if traj.shape[0] < a.frames:
        raise SystemExit(f"{traj.shape[0]} poses for {a.frames} frames")

    # the context exists before the memory baseline: it is not the volume's
    if is_cuda:
        o3c.Tensor.zeros((1,), o3c.float32, dev)
        sync()
    free0 = free_bytes()
    free_min = [free0]

    def sample():
        f = free_bytes()
        if f is not None and free_min[0] is not None:
            free_min[0] = min(free_min[0], f)

    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32),
                                        ((1), (1), (3)), a.voxel, BLOCK_RESOLUTION, a.block_count, dev)
    e2e, decode = [], []
    fb = ext = None
    for i in range(a.frames):
        t = time.perf_counter()
        d = o3d.t.io.read_image(f"{a.scene}/results/depth{i:06d}.png")
        c = o3d.t.io.read_image(f"{a.scene}/results/frame{i:06d}.jpg")
        decode_ms = (time.perf_counter() - t) * 1e3
        ext = o3c.Tensor(np.linalg.inv(traj[i]), o3c.float64)
        sync()
        t = time.perf_counter()
        dd, cc = d.to(dev), c.to(dev)
        fb = vbg.compute_unique_block_coordinates(dd, K, ext, DEPTH_SCALE, DEPTH_MAX, TRUNC_VOXELS)
        vbg.integrate(fb, dd, cc, K, K, ext, DEPTH_SCALE, DEPTH_MAX, TRUNC_VOXELS)
        sync()
        ms = (time.perf_counter() - t) * 1e3
        if i >= a.warm:
            e2e.append(ms)
            decode.append(decode_ms)
        if i % MEMORY_EVERY == 0 or i + 1 == a.frames:
            sample()

    mesh_ms = []
    for _ in range(1 + a.mesh_reps):
        mesh = None
        sync()
        t = time.perf_counter()
        mesh = vbg.extract_triangle_mesh(WEIGHT_THRESHOLD)
        sync()
        mesh_ms.append((time.perf_counter() - t) * 1e3)
        sample()
    t = time.perf_counter()
    mcpu = mesh.cpu()
    d2h_ms = (time.perf_counter() - t) * 1e3
    nv = int(mcpu.vertex.positions.shape[0]) if "positions" in mcpu.vertex else 0
    nt = int(mcpu.triangle.indices.shape[0]) if "indices" in mcpu.triangle else 0
    del mesh
    if a.ply and nv > 0:
        lm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mcpu.vertex.positions.numpy().astype(np.float64)),
                                       o3d.utility.Vector3iVector(mcpu.triangle.indices.numpy().astype(np.int32)))
        if "colors" in mcpu.vertex:
            lm.vertex_colors = o3d.utility.Vector3dVector(np.clip(mcpu.vertex.colors.numpy().astype(np.float64), 0, 1))
        o3d.io.write_triangle_mesh(a.ply, lm, write_ascii=False, compressed=False, write_vertex_normals=False)
    del mcpu

    # one view at the last frame's pose, over the last frame's frustum blocks
    attrs = ["depth", "normal", "color"]
    ray_ms, ray_host_ms = [], []
    for k in range(RAYCAST_WARM + a.raycast_reps):
        sync()
        t = time.perf_counter()
        out = vbg.ray_cast(fb, K, ext, WIDTH, HEIGHT, attrs, DEPTH_SCALE, DEPTH_MIN, DEPTH_MAX,
                           WEIGHT_THRESHOLD, TRUNC_VOXELS, RANGE_MAP_DOWN)
        sync()
        t_dev = time.perf_counter()
        host = [out[name].cpu() for name in attrs]
        t_host = time.perf_counter()
        if k >= RAYCAST_WARM:
            ray_ms.append((t_dev - t) * 1e3)
            ray_host_ms.append((t_host - t) * 1e3)
        del host
        sample()
    valid = float((out["depth"].cpu().numpy() > 0).mean())
    del out

    hm = vbg.hashmap()
    voxel_bytes = BLOCK_RESOLUTION ** 3 * (4 + 4 + 12)
    peak = None if free0 is None or free_min[0] is None else (free0 - free_min[0]) / 2**20
    res = dict(
        library="open3d", backend=a.device, scene=a.scene, voxel_m=a.voxel, block_resolution=BLOCK_RESOLUTION,
        # integrate takes no depth minimum; DEPTH_MIN reaches only ray_cast
        params=dict(trunc_voxels=TRUNC_VOXELS, depth_max=DEPTH_MAX, depth_min=None, depth_min_raycast=DEPTH_MIN,
                    max_weight=None, mesh_weight_threshold=WEIGHT_THRESHOLD, color=True),
        threads=None, frames_integrated=a.frames, warmup_frames_discarded=a.warm,
        integrate_e2e_ms=stats(e2e), decode_ms_excluded=stats(decode),
        mesh_full_cold_ms=mesh_ms[0], mesh_full_warm_ms=stats(mesh_ms[1:]), mesh_includes_d2h=False,
        mesh_incremental_ms=None, mesh_incremental_every=0, mesh_vertices=nv, mesh_triangles=nt,
        raycast=dict(view=f"frame {a.frames - 1} pose, {WIDTH}x{HEIGHT}", attrs=attrs,
                     blocks="frustum of the last frame", includes_d2h=False,
                     warmup_calls_discarded=RAYCAST_WARM, ms=stats(ray_ms),
                     ms_to_host=stats(ray_host_ms) if is_cuda else None, valid_px_frac=valid),
        blocks=int(hm.size()), volume_memory_mb=hm.capacity() * voxel_bytes / 2**20,
        device_peak_delta_mb=peak,
        open3d=dict(version=o3d.__version__, block_count=a.block_count, hash_capacity_end=int(hm.capacity()),
                    mesh_d2h_ms=d2h_ms if is_cuda else None),
    )
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{a.scene} {a.device} voxel {a.voxel}: integrate median {res['integrate_e2e_ms']['median']:.2f} ms "
          f"| mesh warm {res['mesh_full_warm_ms']['median'] if a.mesh_reps else float('nan'):.1f} ms, {nt} tris "
          f"| raycast {res['raycast']['ms']['median'] if a.raycast_reps else float('nan'):.2f} ms | {res['blocks']} blocks")


if __name__ == "__main__":
    main()
