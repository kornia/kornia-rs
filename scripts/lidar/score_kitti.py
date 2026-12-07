"""Score a 3D odometry run against KITTI ground truth with KISS-ICP's metrics.

usage: score_kitti.py <gt_poses.npy> <run dir>

The run dir holds poses.txt (3x4 row-major pose per scan) and stages_ms.csv
(per-scan milliseconds of deskew, voxelize, align, map_update). Prints the
KITTI drift (% and deg/m), the absolute trajectory error, and the median
and mean total milliseconds per scan, as JSON. Needs `pip install kiss-icp`.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from kiss_icp.metrics import absolute_trajectory_error, sequence_error


def main():
    gt = np.load(sys.argv[1])
    run = Path(sys.argv[2])
    p = np.loadtxt(run / "poses.txt").reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(p), 1, 1))
    poses[:, :3, :] = p
    if len(poses) != len(gt):
        sys.exit(f"{run}: {len(poses)} poses for {len(gt)} ground-truth scans: incomplete run")
    drift, rot = sequence_error(gt, poses)
    ate_rot, ate = absolute_trajectory_error(gt, poses)
    stages = ["deskew", "voxelize", "align", "map_update"]
    rows = list(csv.DictReader(open(run / "stages_ms.csv")))
    total = [sum(float(r[k]) for k in stages) for r in rows]
    print(
        json.dumps(
            {
                "frames": len(poses),
                "drift_pct": drift,
                "rot_drift_deg_per_m": rot,
                "ate_m": ate,
                "ate_rad": ate_rot,
                "ms_median": statistics.median(total),
                "ms_mean": statistics.mean(total),
                **{k: statistics.median(float(r[k]) for r in rows) for k in stages},
            }
        )
    )


if __name__ == "__main__":
    main()
