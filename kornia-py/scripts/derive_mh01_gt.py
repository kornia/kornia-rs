"""Derive the camera-frame ground-truth relative pose for the MH_01 frame pair.

The EuRoC MH_01_easy dataset ships:
  - mav0/state_groundtruth_estimate0/data.csv — body-frame pose in world, at
    200 Hz, timestamped in ns since UNIX epoch. Columns:
      #timestamp, p_RS_R_{x,y,z}, q_RS_{w,x,y,z}, v_RS_R_{x,y,z},
      b_w_RS_S_{x,y,z}, b_a_RS_S_{x,y,z}
  - mav0/cam0/sensor.yaml — cam0 intrinsics + T_BS (cam0-to-body 4x4 transform).

Our test pair lives at timestamps 1403636633263555584 and 1403636634263555584.
The pose of camera 2 expressed in camera 1 is:

    T_C1_C2 = T_BS^-1 · T_WB(t1)^-1 · T_WB(t2) · T_BS

This script prints the derived pose and checks it against the Rust test's shared
fixture, crates/kornia-3d/tests/data/mh01_gt_pose.txt. The first three rows hold
the rotation in the estimator's X_cam2 = R X_cam1 + t convention. The last row
holds the unit direction of camera 2's centre in camera 1.

Usage:
    python kornia-py/scripts/derive_mh01_gt.py

Inputs expected at: tests/data/euroc_mh01_gt/{data.csv, sensor.yaml}
(both gitignored — see .gitignore entry). They are
machine_hall/MH_01_easy/MH_01_easy.zip:mav0/state_groundtruth_estimate0/data.csv
and :mav0/cam0/sensor.yaml inside machine_hall.zip (12.7 GB) of the EuRoC
record on the ETH Research Collection, https://doi.org/10.3929/ethz-b-000690084;
the old robotics.ethz.ch host no longer answers.
"""
from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "tests" / "data" / "euroc_mh01_gt"
GT_CSV = DATA_DIR / "data.csv"
SENSOR_YAML = DATA_DIR / "sensor.yaml"
POSE_FIXTURE = REPO_ROOT / "crates" / "kornia-3d" / "tests" / "data" / "mh01_gt_pose.txt"

T1 = 1403636633263555584
T2 = 1403636634263555584


def quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    """Hamilton convention, q = [w, x, y, z]."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0.0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def read_pose_at_timestamp(csv_path: Path, target_ts: int) -> np.ndarray:
    """Return 4x4 T_WB at the GT row closest to target_ts (ns)."""
    best_row = None
    best_diff = None
    with open(csv_path) as f:
        reader = csv.reader(f)
        header = next(reader)
        if not header[0].startswith("#"):
            raise ValueError(f"unexpected header: {header[0]!r}")
        for row in reader:
            ts = int(row[0])
            diff = abs(ts - target_ts)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_row = row
    if best_row is None:
        raise RuntimeError("empty csv")
    px, py, pz = (float(best_row[1]), float(best_row[2]), float(best_row[3]))
    qw, qx, qy, qz = (
        float(best_row[4]),
        float(best_row[5]),
        float(best_row[6]),
        float(best_row[7]),
    )
    R = quat_wxyz_to_rot(np.array([qw, qx, qy, qz], dtype=np.float64))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [px, py, pz]
    print(
        f"  ts={best_row[0]}  nearest Δ={best_diff} ns   "
        f"p=({px:+.4f},{py:+.4f},{pz:+.4f})  q=({qw:+.4f},{qx:+.4f},{qy:+.4f},{qz:+.4f})"
    )
    return T


def read_t_bs(yaml_path: Path) -> np.ndarray:
    """Parse `T_BS` 4x4 from sensor.yaml without needing pyyaml.

    The EuRoC sensor.yaml snippet looks like:

        T_BS:
          cols: 4
          rows: 4
          data: [0.0148655, -0.999881, 0.004140, ..., 0.0, 0.0, 0.0, 1.0]
    """
    text = yaml_path.read_text()
    # Grab the bracketed list after `T_BS:` ... `data:`.
    m = re.search(r"T_BS:\s*.*?data:\s*\[([^\]]+)\]", text, re.DOTALL)
    if not m:
        raise ValueError("T_BS data array not found in sensor.yaml")
    flat = [float(x) for x in re.split(r"[,\s]+", m.group(1).strip()) if x]
    if len(flat) != 16:
        raise ValueError(f"expected 16 elements in T_BS, got {len(flat)}")
    return np.array(flat, dtype=np.float64).reshape(4, 4)


def rotation_angle_deg(R: np.ndarray) -> float:
    cos_a = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    return math.degrees(math.acos(cos_a))


def t_dir_error_deg(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    """Signed: the inverse pose, whose camera centre points the other way, scores ~180°."""
    t_est = t_est / np.linalg.norm(t_est)
    t_gt = t_gt / np.linalg.norm(t_gt)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(t_est @ t_gt)))))


def main() -> int:
    if not GT_CSV.exists() or not SENSOR_YAML.exists():
        print(f"missing GT files under {DATA_DIR}", file=sys.stderr)
        print(
            "get them from machine_hall.zip of https://doi.org/10.3929/ethz-b-000690084:\n"
            "  machine_hall/MH_01_easy/MH_01_easy.zip -> mav0/state_groundtruth_estimate0/data.csv\n"
            "  machine_hall/MH_01_easy/MH_01_easy.zip -> mav0/cam0/sensor.yaml",
            file=sys.stderr,
        )
        return 1

    print(f"--- reading body poses at {T1} and {T2}")
    T_WB_1 = read_pose_at_timestamp(GT_CSV, T1)
    T_WB_2 = read_pose_at_timestamp(GT_CSV, T2)

    print(f"--- reading T_BS from {SENSOR_YAML.name}")
    T_BS = read_t_bs(SENSOR_YAML)
    print(f"T_BS =\n{T_BS}")

    # Camera-frame relative pose: T_C1_C2 = T_SB · T_BW1 · T_WB2 · T_BS
    # T_SB maps body coordinates to camera coordinates.
    T_SB = np.linalg.inv(T_BS)
    T_BW_1 = np.linalg.inv(T_WB_1)
    T_C1_C2 = T_SB @ T_BW_1 @ T_WB_2 @ T_BS

    R = T_C1_C2[:3, :3]
    t = T_C1_C2[:3, 3]

    angle = rotation_angle_deg(R)
    t_mag = float(np.linalg.norm(t))
    t_dir = t / t_mag

    print("\n==== derived GT ====")
    print(f"rotation angle:         {angle:8.4f}°")
    print(f"translation magnitude:  {t_mag:8.4f} m")
    print(f"translation direction:  [{t_dir[0]:+.4f}, {t_dir[1]:+.4f}, {t_dir[2]:+.4f}]")
    R_c2_c1 = R.T
    print(f"Derived {POSE_FIXTURE.name} contents:")
    np.savetxt(sys.stdout, np.vstack((R_c2_c1, t_dir)), fmt="%.7f")

    fixture = np.loadtxt(POSE_FIXTURE)
    if fixture.shape != (4, 3) or not np.isfinite(fixture).all():
        raise ValueError(f"{POSE_FIXTURE.name} must contain four rows of three finite values")
    r_fix = fixture[:3]
    if not np.allclose(r_fix.T @ r_fix, np.eye(3), atol=1e-4) or np.linalg.det(r_fix) <= 0:
        raise ValueError(f"{POSE_FIXTURE.name} rotation rows must form a proper rotation matrix")
    if np.linalg.norm(fixture[3]) == 0:
        raise ValueError(f"{POSE_FIXTURE.name} must contain a nonzero camera-centre direction")
    r_geo_err = rotation_angle_deg(r_fix.T @ R_c2_c1)
    t_err = t_dir_error_deg(t_dir, fixture[3])
    print(f"\n==== diff vs checked-in {POSE_FIXTURE.name} ====")
    print(f"rotation geodesic:      {r_geo_err:8.4f}°")
    print(f"translation dir angle:  {t_err:8.4f}°  (signed)")

    rotation_mismatch = r_geo_err > 0.2
    translation_mismatch = t_err > 2.0
    if rotation_mismatch:
        print("WARN: fixture rotation disagrees with derived GT by > 0.2°")
    if translation_mismatch:
        print("WARN: fixture translation direction disagrees with derived GT by > 2°")
    return int(rotation_mismatch or translation_mismatch)


if __name__ == "__main__":
    raise SystemExit(main())
