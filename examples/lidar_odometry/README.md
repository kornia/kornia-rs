# lidar_odometry

![KITTI 07: the map built from the scans, our trajectory (orange) and the current scan (cyan)](kitti07.gif)

KISS-ICP-style LiDAR odometry built from kornia-3d primitives: constant-velocity
deskew fused with the half-voxel downsample (`lidar::Scan::deskew_first_per_voxel`),
`voxel::first_per_voxel`, `voxel::VoxelPointMap` and `registration::align_to_map`
with `AdaptiveThreshold`. Each stage is timed; the deskew stage includes the
half-voxel downsample, and voxelize is the coarser second pass.

## Data

Scans are `NNNNNN.bin` files of `[x, y, z, t]` f64 rows. To make them from KITTI
raw (for example `2011_09_30_drive_0027`, odometry sequence 07) with the same
per-point times and ground truth that KISS-ICP uses (`pip install kiss-icp`):

```python
import sys
from pathlib import Path
import numpy as np
from kiss_icp.datasets.kitti_raw import KITTIRawDataset

root, seq, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
ds = KITTIRawDataset(root, seq)
for i in range(len(ds)):
    pts, ts = ds[i]
    np.hstack([pts, ts[:, None]]).astype(np.float64).tofile(out / f"{i:06d}.bin")
np.save(out / "gt_poses.npy", np.asarray(ds.gt_poses))
```

## Run

```bash
cargo run --release -p lidar_odometry -- --scans /path/to/xyzt --out /tmp/odom
```

`--overlap` adds each frame to the map on a helper thread while the next frame
is deskewed and voxelized: same poses, lower time per scan. Those timings are
not comparable with the serial KISS-ICP numbers in `docs/benchmark-lidar.md`.

Score `poses.txt` against `gt_poses.npy` with `kiss_icp.metrics`
(`sequence_error`, `absolute_trajectory_error`).

## View

`--viz <dir>` also writes a viewer dataset: the points each frame was aligned
with (one per 1.5 voxels), in the world frame and thinned to one per half
voxel across frames, every Nth of those scans (`--viz-every`, default 10) and
the poses. It is gathered outside the timed stages and leaves the
poses unchanged. [`scripts/lidar/viz`](../../scripts/lidar/viz) turns it into
a page to orbit in a browser, or a GIF:

```bash
cargo run --release -p lidar_odometry -- --scans kitti07_xyzt --out /tmp/odom --viz /tmp/viz
python3 scripts/lidar/viz/make_page.py /tmp/viz /tmp/kitti07.html --gt kitti07_xyzt/gt_poses.npy
```
