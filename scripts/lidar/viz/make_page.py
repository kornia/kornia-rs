#!/usr/bin/env python3
"""Pack a `--viz` directory from lidar_odometry or lidar2d_odometry into one
self-contained HTML viewer (three.js, loaded from a CDN).

    python3 make_page.py VIZ_DIR OUT.html [--gt gt_poses.npy] [--title TEXT]

`--gt` takes KITTI-style (N, 4, 4) poses, drawn beside ours (needs numpy).
"""

import argparse
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("viz", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--gt", type=Path)
    p.add_argument("--title", default="")
    a = p.parse_args()

    meta = json.loads((a.viz / "viz.json").read_text())
    data = {
        "meta": meta,
        "title": a.title or a.viz.name,
        "poses": b64(a.viz / "poses.f32"),
        "map": b64(a.viz / "map.f32"),
        "scans": b64(a.viz / "scans.f32"),
        "gt": None,
    }
    if a.gt:
        import numpy as np

        gt = np.load(a.gt)
        if meta["dims"] != 3:
            raise SystemExit("--gt is for 3D runs")
        if gt.ndim != 3 or gt.shape[1:] != (4, 4):
            raise SystemExit(f"--gt: want (N, 4, 4) poses, got {gt.shape}")
        if len(gt) != meta["poses"]:
            raise SystemExit(f"--gt has {len(gt)} poses, the run {meta['poses']}")
        gt = gt[:, :3, 3].astype("<f4")
        data["gt"] = base64.b64encode(gt.tobytes()).decode("ascii")

    page = (HERE / "viewer.html").read_text()
    marker = "/*DATA*/null"
    assert page.count(marker) == 1, "viewer.html has no data marker"
    # "<" escaped, so no string (a title, say) can close the <script>.
    a.out.write_text(page.replace(marker, json.dumps(data).replace("<", "\\u003c")))
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
