"""Reference for bench_rig's gp3p rows: PoseLib's generalized P3P on the same 1000 triples.

    pip install poselib==2.0.5 numpy
    KORNIA_GP3P_TRIPLES=/tmp/gp3p.txt cargo bench -p kornia-3d --bench bench_pnp -- '^rig'
    OMP_NUM_THREADS=1 taskset -c 2 \
        python crates/kornia-3d/benches/bench_poselib_gp3p.py /tmp/gp3p.txt

Each line of the file is one cross-camera triple of the bench (origins, directions, world
points), then kornia's gp3p poses (rotation rows, translation). Each triple's positive-depth
reference poses must pair one to one with kornia's within 1e-6. The time per 1000 calls is on
one thread and includes Python call overhead.
"""

import sys
from timeit import repeat

import numpy as np
import poselib

print(poselib.__version__, np.__version__)
triples, kornia = [], []
for line in open(sys.argv[1]):
    v = np.array(line.split(), dtype=float)
    triples.append(tuple(v[:27].reshape(3, 3, 3).transpose(1, 0, 2)))
    kornia.append([(r[:9].reshape(3, 3), r[9:]) for r in v[27:].reshape(-1, 12)])
if len(triples) != 1000:
    sys.exit(f"{sys.argv[1]}: expected 1000 triples, found {len(triples)}")


def reference(p, x, X):
    poses = [(q.R, q.t) for q in poselib.gp3p(p, x, X)]
    return [(R, t) for R, t in poses if min(np.einsum("ij,ij->i", X @ R.T + t - p, x)) > 0]


def match(ref, ours):
    """Largest gap when each reference pose takes the nearest kornia pose not yet taken."""
    if len(ref) != len(ours):
        return np.inf
    left, worst = list(ours), 0.0
    for R, t in ref:
        gaps = [max(abs(R - R2).max(), abs(t - t2).max()) for R2, t2 in left]
        k = int(np.argmin(gaps))
        worst = max(worst, gaps[k])
        del left[k]
    return worst


worst, n_ref, n_kornia = 0.0, 0, 0
for t, ours in zip(triples, kornia):
    ref = reference(*t)
    n_ref, n_kornia = n_ref + len(ref), n_kornia + len(ours)
    worst = max(worst, match(ref, ours))
print(len(triples), "triples:", n_ref, "positive-depth poses,", n_kornia, "from kornia")
print("worst gap between matched poses", worst)
assert worst < 1e-6

times = repeat(lambda: [poselib.gp3p(*t) for t in triples], number=1, repeat=200)
print("gp3p x1000: min", min(times) * 1e3, "ms, median", np.median(times) * 1e3, "ms")
