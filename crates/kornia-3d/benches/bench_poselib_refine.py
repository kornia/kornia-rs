"""Reference for bench_pnp's refine_pose_lm_analytic rows: PoseLib's pose refinement on the same
observations from the same start.

    pip install poselib==2.0.5 numpy
    KORNIA_REFINE_OBSERVATIONS=/tmp/refine.txt \
        cargo bench -p kornia-3d --bench bench_pnp -- '^refine_pose_lm_analytic/'
    OMP_NUM_THREADS=1 taskset -c 3 \
        python crates/kornia-3d/benches/bench_poselib_refine.py /tmp/refine.txt

The file holds the pinhole camera, the second camera's `side_from_primary`, and per case the
Huber scale in pixels (0 for L2), the start pose, kornia's refined pose (rotation rows,
translation) and iteration count, then one line per observation: camera index (0 primary,
1 second), world point, pixel. One-camera cases run `refine_absolute_pose`, two-camera cases
`refine_generalized_absolute_pose`, with the same loss (TRIVIAL for L2, HUBER at the same
scale) and PoseLib's default stopping rule. Each refined pose must agree with kornia's within
1e-6 (rotation angle in rad, translation). The time per call is on one thread and includes
Python call overhead.
"""

import sys
from timeit import repeat

import numpy as np
import poselib

print(poselib.__version__, np.__version__)


def pose(values):
    p = poselib.CameraPose()
    p.R = np.reshape(values[:9], (3, 3))
    p.t = np.array(values[9:12])
    return p


cases, camera, side = [], None, None
for line in open(sys.argv[1]):
    head, *rest = line.split()
    if head == "camera":
        fx, fy, cx, cy = map(float, rest)
        camera = {"model": "PINHOLE", "width": 1280, "height": 960, "params": [fx, fy, cx, cy]}
    elif head == "side_from_primary":
        side = pose([float(v) for v in rest])
    elif head == "case":
        v = [float(x) for x in rest[1:]]
        cases.append({"name": rest[0], "scale": v[0], "start": pose(v[1:13]),
                      "kornia": pose(v[13:25]), "iterations": int(v[25]), "obs": []})
    else:
        cases[-1]["obs"].append([float(head)] + [float(x) for x in rest])

assert cases, "no cases in the observation file"
worst = 0.0
for case in cases:
    obs = np.array(case["obs"])
    # PoseLib's default loss is Cauchy: name the least-squares loss for the L2 cases.
    options = {"loss_type": "TRIVIAL"}
    if case["scale"]:
        options = {"loss_type": "HUBER", "loss_scale": case["scale"]}
    if obs[:, 0].any():
        cams = [obs[:, 0] == k for k in (0, 1)]
        args = ([obs[c, 4:6] for c in cams], [obs[c, 1:4] for c in cams], case["start"],
                [poselib.CameraPose(), side], [camera, camera], options)
        refine = poselib.refine_generalized_absolute_pose
    else:
        args = (obs[:, 4:6], obs[:, 1:4], case["start"], camera, options)
        refine = poselib.refine_absolute_pose
    ref, info = refine(*args)
    ours = case["kornia"]
    # The chordal distance, which is the rotation angle to first order and keeps its digits
    # where arccos of the trace would not.
    dr = np.linalg.norm(ref.R @ ours.R.T - np.eye(3)) / np.sqrt(2)
    dt = np.linalg.norm(ref.t - ours.t)
    # `max` would hide a NaN gap.
    assert np.isfinite(dr) and np.isfinite(dt), (case["name"], dr, dt)
    worst = max(worst, dr, dt)
    times = repeat(lambda: refine(*args), number=20, repeat=50)
    per_call = [t / 20 * 1e6 for t in (min(times), np.median(times))]
    print(
        f"{case['name']:26s} iterations kornia {case['iterations']} poselib {info['iterations']}",
        f"| rotation {dr:.1e} rad, translation {dt:.1e}",
        "| per call: min {:.2f} us, median {:.2f} us".format(*per_call),
    )
print("worst gap", worst)
assert worst < 1e-6
