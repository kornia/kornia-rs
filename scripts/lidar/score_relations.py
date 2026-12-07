"""Paired Kümmerle et al. (2009) relations score of two 2D odometry runs.

usage: score_relations.py <relations> <ours_dir> <ref_dir>

Each dir holds poses_<min_travel>.txt files ("timestamp x y yaw" per scan),
one per travel-gate perturbation, with the same names in both dirs. Prints
each side's mean translation (m) and rotation (deg) error over the runs, and
the paired difference (ours - ref) with one standard error and the number of
runs where ours is lower.
"""

import bisect
import math
import statistics
import sys
from pathlib import Path


def load(path):
    rows = sorted(
        tuple(map(float, line.split()[:4])) for line in open(path) if len(line.split()) >= 4
    )
    return [r[0] for r in rows], rows


def find(ts, t):
    i = bisect.bisect_left(ts, t)
    near = [j for j in (i - 1, i) if 0 <= j < len(ts) and abs(ts[j] - t) < 1e-3]
    return min(near, key=lambda j: abs(ts[j] - t)) if near else None


def score(relations, path):
    """Mean translation and rotation error, and the indices of the relations matched."""
    ts, poses = load(path)
    et, er, used = [], [], []
    for n, r in enumerate(relations):
        i, j = find(ts, r[0]), find(ts, r[1])
        if i is None or j is None:
            continue
        a, b = poses[i], poses[j]
        c, s = math.cos(a[3]), math.sin(a[3])
        dx, dy = b[1] - a[1], b[2] - a[2]
        ex, ey, eyaw = c * dx + s * dy, -s * dx + c * dy, b[3] - a[3]
        et.append(math.hypot(ex - r[2], ey - r[3]))
        d = eyaw - r[7]
        er.append(abs(math.degrees(math.atan2(math.sin(d), math.cos(d)))))
        used.append(n)
    if not et:
        sys.exit(f"{path}: no relation matches a pose stamp")
    return statistics.mean(et), statistics.mean(er), used


def main():
    relations = [
        list(map(float, line.split())) for line in open(sys.argv[1]) if len(line.split()) >= 8
    ]
    ours_dir, ref_dir = Path(sys.argv[2]), Path(sys.argv[3])
    names = sorted(p.name for p in ours_dir.glob("poses_*.txt"))
    if len(names) < 2:
        sys.exit("need at least two runs per side")
    ours = [score(relations, ours_dir / n) for n in names]
    ref = [score(relations, ref_dir / n) for n in names]
    for n, o, r in zip(names, ours, ref):
        if o[2] != r[2]:
            sys.exit(f"{n}: ours and ref match different relations: not paired")
    print(f"{len(names)} runs, {len(ours[0][2])} of {len(relations)} relations matched")
    for k, unit in ((0, "m"), (1, "deg")):
        d = [o[k] - r[k] for o, r in zip(ours, ref)]
        se = statistics.stdev(d) / math.sqrt(len(d))
        print(
            f"{('translation', 'rotation')[k]:11s} ours {statistics.mean(o[k] for o in ours):.4f}"
            f" ref {statistics.mean(r[k] for r in ref):.4f} {unit}"
            f"  diff {statistics.mean(d):+.4f} +- {se:.4f}"
            f"  ours lower {sum(x < 0 for x in d)}/{len(d)}"
        )


if __name__ == "__main__":
    main()
