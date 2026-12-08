"""Real-correspondence replay for PR #1671 on x86: exact-result fingerprints
and per-call runtime of one kornia_rs build (selected by PYTHONPATH).

Cases (fixed seeds, the same on every build):
  h     find_homography (method=8, refit), HPatchesSeq test, 8 px, first N pairs
  f8    find_fundamental (8point), St Peter's eval pairs, SNN 0.8, 0.5 px, first N
  f7    find_fundamental (7point), same pairs
  ap3p  solve_pnp_ransac AP3P on EPOS val records (lmo, tless, ycbv), N each
  epnp  solve_pnp_ransac EPnP, same records
Each call runs REPS times; the minimum time is kept. The fingerprint hashes
the model, the mask and the returned statistics.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

FRONTIER = Path("/home/ducha/experiment-runs/kornia-rs-pr1611-x86-20261205/frontier")
sys.path.insert(0, str(FRONTIER))
import frontier as fr  # noqa: E402  (loads data helpers and kornia_rs)
from kornia_rs import k3d  # noqa: E402

_PP = os.environ.get("PYTHONPATH", "").split(os.pathsep)[0]
assert _PP and str(Path(fr.kornia_rs.__file__).resolve()).startswith(str(Path(_PP).resolve())), \
    f"kornia_rs loaded from {fr.kornia_rs.__file__}, expected under PYTHONPATH={_PP}"

CONF = 0.99999999


def fp(*parts):
    h = hashlib.sha256()
    for x in parts:
        if x is None:
            h.update(b"none")
        elif isinstance(x, (int, float, bool, str)):
            h.update(repr(x).encode())
        elif isinstance(x, (tuple, list)):
            h.update(fp(*x).encode())
        else:
            h.update(np.ascontiguousarray(np.asarray(x)).tobytes())
    return h.hexdigest()[:16]


def cases(n):
    out = []
    hp, _ = fr.load("hpseq")
    for i, p in enumerate(hp[:n]):
        out.append(("h", f"hpseq{i}", lambda p=p: k3d.find_homography(
            p["pts1"], p["pts2"], method=8, ransac_threshold=8.0, max_iterations=1000,
            seed=0, confidence=CONF, refit=True)))
    fp_pairs, _ = fr.load("e")
    for solver in ("8point", "7point"):
        for i, p in enumerate(fp_pairs[:n]):
            out.append(("f8" if solver == "8point" else "f7", f"stpeters{i}",
                        lambda p=p, s=solver: k3d.find_fundamental(
                            p["pts1"], p["pts2"], method=8, ransac_threshold=0.5,
                            max_iterations=1000, seed=0, solver=s, confidence=CONF)))
    for method in ("ap3p", "epnp"):
        meth = k3d.PnPSolverMethod.AP3P if method == "ap3p" else k3d.PnPSolverMethod.EPnP
        for ds in ("lmo", "tless", "ycbv"):
            names = (fr.PNP_DATA / f"epos_corr_{ds}_val.txt").read_text().split()[:n]
            for name in names:
                r = fr.load_pnp_record(fr.PNP_DATA / f"epos_corr_{ds}" / name)
                out.append((method, f"{ds}/{name}", lambda r=r, m=meth, th=fr.PNP_TH[method][ds]:
                            k3d.solve_pnp_ransac(r["world"], r["image"], r["K"], m, threshold=th,
                                                 max_iterations=1000, confidence=CONF, seed=0)))
    for i, p in enumerate(fp_pairs[:n]):
        out.append(("e", f"stpeters{i}", lambda p=p: k3d.find_essential(
            p["pts1"], p["pts2"], p["K1"], p["K2"], ransac_threshold=0.75,
            max_iterations=1000, seed=0, confidence=CONF)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()
    todo = cases(args.n)
    so = next(Path(fr.kornia_rs.__file__).parent.glob("kornia_rs*.so"))
    with open(args.out, "a") as f:
        for kind, name, call in todo:
            try:
                res = call()  # warm-up and fingerprint
            except Exception as ex:  # a raised error is itself part of the fingerprint
                res = ("ERR", f"{type(ex).__name__}: {ex}")
            best = float("inf")
            for _ in range(args.reps if args.reps > 1 else 0):
                t0 = time.perf_counter()
                try:
                    call()
                except Exception:
                    pass
                best = min(best, time.perf_counter() - t0)
            if best == float("inf"):
                best = 0.0
            f.write(json.dumps({"label": args.label, "kind": kind, "case": name,
                                "fp": fp(res), "parts": [fp(x) for x in res] if isinstance(res, (tuple, list)) else None,
                                "draft": os.environ.get("KORNIA_RANSAC_DRAFT"), "t": best, "so": so.name}) + "\n")


if __name__ == "__main__":
    main()
