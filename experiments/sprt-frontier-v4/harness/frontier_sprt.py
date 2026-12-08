"""mAA-against-time sweeps of the SPRT verifier arms through the kornia_rs bindings.

One process measures one configuration (panel, arm, SNN cut, threshold, seed,
protocol, split, subset) over its budgets and appends one JSONL row per
(pair, budget). Adapted from the guided-sampling harness
(~/experiment-runs/kornia-rs-guided-sampling-20261207/frontier/frontier_sampling.py).

Panels: f, e (St Peter's), evd, hpseq (method=8 homography),
pnp-<ap3p|epnp>-<lmo|tless|ycbv> (EPOS correspondences).

Loading rules: one mask cuts points, SNN cuts apply only to St Peter's and EVD,
and every SNN level is cut from the unfiltered pair.

Arms (D6, via KORNIA_RANSAC_DRAFT, set before kornia_rs is imported):
  none, wald, wald-fast, cm08, cm08-std, asprt, asprt-corr, asprt-timed
Protocols:
  runtime  confidence 0.99999999, budgets as given
  fixed    the draft `fixed_draws` knob: every run makes exactly `budget` draws
  preset   the presets' default confidence and budget (budgets ignored)
Subsets: all, or low (F/E: SNN 0.9; PnP: records with 5-15 % GT inliers).

Failures: ValueError "failed to find ..." / "no model recovered" (or k3d.RansacFailureError) -> "failed",
any other ValueError -> "rejected"; both count as metrics.FAIL_ERR and are timed.
Any other exception aborts the run.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = Path("/home/ducha/dev/pydegensac/benchmarks")
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(HERE))

RUNTIME_CONF = 0.99999999
ALL_BUDGETS = (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000)
PNP_DATASETS = ("lmo", "tless", "ycbv")
DEFAULT_TH = {"f": 0.5, "e": 0.75, "evd": 16.0, "hpseq": 16.0}
PNP_TH = {"epnp": {"lmo": 6.0, "ycbv": 4.0, "tless": 6.0},
          "ap3p": {"lmo": 4.0, "ycbv": 3.0, "tless": 4.0}}
PRESET = {  # (confidence, budget) of the library presets
    "f": (0.999999, 1000), "e": (0.999999, 1000),
    "evd": (0.9999, 2000), "hpseq": (0.9999, 2000), "pnp": (0.9999, 1000),
}
ARM_FLAGS = {
    "none": [],
    "wald": ["verifier=wald"],
    "wald-fast": ["verifier=wald-fast"],
    "cm08": ["verifier=cm08", "sprt_term=corrected"],
    "cm08-std": ["verifier=cm08"],
    "asprt": ["verifier=asprt"],
    "asprt-corr": ["verifier=asprt", "sprt_term=corrected"],
    "asprt-timed": ["verifier=asprt-timed"],
}
ARMS = tuple(ARM_FLAGS)
LOW_RATIO = (0.05, 0.15)
LOW_TAU = 6.0
LOW_COUNTS = {"lmo": 31, "tless": 204, "ycbv": 44}  # eval split


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snn", type=float, help="SNN cut (St Peter's, EVD only)")
    ap.add_argument("--th", type=float, help="inlier threshold (default: LO-tuned)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="runtime", choices=["runtime", "fixed", "preset"])
    ap.add_argument("--split", default="eval", choices=["tune", "eval"])
    ap.add_argument("--subset", default="all", choices=["all", "low"])
    ap.add_argument("--budgets", help="comma-separated (default: all)")
    ap.add_argument("--max-pairs", type=int, help="smoke test: first N pairs only")
    return ap.parse_args()


ARGS = parse_args()
_flags = list(ARM_FLAGS[ARGS.arm])
if _flags and ARGS.protocol == "fixed":
    _flags.append("fixed_draws")
elif ARGS.protocol == "fixed":
    _flags = ["fixed_draws"]
if _flags:
    os.environ["KORNIA_RANSAC_DRAFT"] = ",".join(_flags)
else:
    os.environ.pop("KORNIA_RANSAC_DRAFT", None)

import data  # noqa: E402
import metrics  # noqa: E402
import kornia_rs  # noqa: E402
from kornia_rs import k3d  # noqa: E402
import score_auc  # noqa: E402

# The venv also has an editable kornia_rs: make sure the PYTHONPATH wheel is used.
_site = os.environ.get("PYTHONPATH", "").split(os.pathsep)[0]
assert _site and Path(kornia_rs.__file__).resolve().is_relative_to(Path(_site).resolve()), \
    f"kornia_rs loaded from {kornia_rs.__file__}, not from PYTHONPATH {_site}"
SO_PATH = next(Path(kornia_rs.__file__).parent.glob("kornia_rs*.so"))
SO_SHA = hashlib.sha256(SO_PATH.read_bytes()).hexdigest()[:16]
_FAILURE = tuple(c for c in (getattr(k3d, "RansacFailureError", None),) if c)


def pnp_parts(panel):
    _, method, ds = panel.split("-")
    return method, ds


def pnp_best_instance_ratio(k, poses, rows, tau=LOW_TAU):
    """Share of tentatives within tau px under the best single GT instance."""
    image, world = rows[:, 0:2], rows[:, 2:5]
    best = 0.0
    for P in poses:
        cam = world @ P[:, :3].T + P[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            proj = cam @ k.T
            uv = proj[:, :2] / proj[:, 2:3]
        err = np.linalg.norm(uv - image, axis=1)
        err[~np.isfinite(err) | (cam[:, 2] <= 0)] = np.inf
        best = max(best, float(np.mean(err <= tau)))
    return best


def load(panel, split, snn, subset="all"):
    if panel.startswith("pnp-"):
        _, ds = pnp_parts(panel)
        recs, n_low = [], 0
        for name in score_auc.pnp_names(ds, split):
            k, poses, rows = score_auc.load_pnp_raw(score_auc.PNP_DATA / f"epos_corr_{ds}" / name)
            if len(rows) == 0:
                continue
            if subset == "low":
                q = pnp_best_instance_ratio(k, poses, rows)
                if not (LOW_RATIO[0] <= q <= LOW_RATIO[1]):
                    continue
            recs.append({"name": name, "K": k, "poses": poses,
                         "image": np.ascontiguousarray(rows[:, 0:2], np.float64),
                         "world": np.ascontiguousarray(rows[:, 2:5], np.float64)})
        if subset == "low" and split == "eval":
            assert len(recs) == LOW_COUNTS[ds], (ds, len(recs), LOW_COUNTS[ds])
        return recs
    if panel in ("e", "f"):
        pairs = []
        for p in data.iter_pairs_f(keys=score_auc.f_keys(split)):
            keep = p["scores"] <= (snn if snn is not None else np.inf)
            for key in ("pts1", "pts2", "scores"):
                p[key] = np.ascontiguousarray(p[key][keep])
            pairs.append(p)
        return pairs
    dataset = {"evd": "EVD", "hpseq": "HPatchesSeq"}[panel]
    if snn is not None and dataset != "EVD":
        raise SystemExit("an SNN cut applies to St Peter's and EVD only")
    pairs = []
    for p in data.iter_pairs_h(dataset, "val" if split == "tune" else "test"):
        if snn is not None:
            keep = p["scores"] <= snn
            for key in ("pts1", "pts2", "scores"):
                p[key] = np.ascontiguousarray(p[key][keep])
        pairs.append(p)
    return pairs


def call(panel, p, budget, conf, th, seed):
    common = dict(max_iterations=budget, seed=seed, confidence=conf)
    if panel.startswith("pnp-"):
        method, _ = pnp_parts(panel)
        meth = k3d.PnPSolverMethod.AP3P if method == "ap3p" else k3d.PnPSolverMethod.EPnP
        out = k3d.solve_pnp_ransac(p["world"], p["image"], p["K"], meth, threshold=th, **common)
        R, t, mask = out[0], out[1], out[2]
        return (np.asarray(R, np.float64), np.asarray(t, np.float64).reshape(3)), mask
    if panel == "e":
        return k3d.find_essential(p["pts1"], p["pts2"], p["K1"], p["K2"],
                                  ransac_threshold=th, **common)[:2]
    if panel == "f":
        return k3d.find_fundamental(p["pts1"], p["pts2"], method=8, ransac_threshold=th,
                                    min_inliers=8, solver="7point", **common)[:2]
    return k3d.find_homography(p["pts1"], p["pts2"], method=8, ransac_threshold=th,
                               **common)[:2]


def pnp_error(p, model):
    """max(rotation deg, translation cm) to the closest GT instance (mm units)."""
    if model is None:
        return metrics.FAIL_ERR
    R, t = model
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        return metrics.FAIL_ERR
    best = metrics.FAIL_ERR
    for P in p["poses"]:
        cos = np.clip((np.trace(R @ P[:, :3].T) - 1) / 2, -1, 1)
        err = max(np.degrees(np.arccos(cos)), np.linalg.norm(t - P[:, 3]) / 10.0)
        best = min(best, float(err))
    return best


def error(panel, p, model, mask):
    if panel.startswith("pnp-"):
        return pnp_error(p, model)
    if model is None or mask is None:
        return metrics.FAIL_ERR
    mask = np.asarray(mask).reshape(-1).astype(bool)
    if panel in ("e", "f"):
        if mask.sum() < 5 or not np.all(np.isfinite(model)):
            return metrics.FAIL_ERR
        F = model if panel == "f" else np.linalg.inv(p["K2"]).T @ model @ np.linalg.inv(p["K1"])
        return metrics.pose_error(F, p["pts1"][mask], p["pts2"][mask], p["K1"], p["K2"],
                                  p["R1"], p["R2"], p["T1"], p["T2"])
    if mask.sum() < 4:
        return metrics.FAIL_ERR
    return metrics.reprojection_error(p["shape1"], p["shape2"], p["H_gt"], model)


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array)).tobytes()).hexdigest()[:16]


def model_hash(panel, model):
    if panel.startswith("pnp-"):
        return sha(np.concatenate([model[0].ravel(), model[1].ravel()]))
    return sha(np.asarray(model, np.float64))


def main():
    a = ARGS
    panel = a.panel
    key = "pnp" if panel.startswith("pnp-") else panel
    if panel.startswith("pnp-"):
        method, ds = pnp_parts(panel)
        th = a.th if a.th is not None else PNP_TH[method][ds]
    else:
        th = a.th if a.th is not None else DEFAULT_TH[panel]
    snn = a.snn
    if snn is None and panel in ("f", "e"):
        snn = 0.9 if a.subset == "low" else 0.8
    if a.subset == "low" and panel in ("evd", "hpseq"):
        raise SystemExit(f"{panel} has no low subset")
    pairs = load(panel, a.split, snn, a.subset)
    if a.max_pairs:
        pairs = pairs[:a.max_pairs]
    if a.protocol == "preset":
        conf, budgets = PRESET[key][0], (PRESET[key][1],)
    else:
        conf = RUNTIME_CONF
        budgets = tuple(int(b) for b in a.budgets.split(",")) if a.budgets else ALL_BUDGETS
    expected = len(budgets) * len(pairs)
    if a.out.exists():
        done = 0
        for line in a.out.read_text().splitlines():
            try:
                json.loads(line)
                done += 1
            except ValueError:
                pass
        if done == expected:
            print(f"SKIP {a.out.name}: already holds the complete {expected} rows", flush=True)
            return
        print(f"RERUN {a.out.name}: {done} of {expected} rows, truncating", flush=True)
    for p in pairs[:3]:  # untimed warm-up
        try:
            call(panel, p, 100, conf, th, a.seed)
        except ValueError:
            pass
    base = {"panel": panel, "arm": a.arm, "snn": snn, "th": th, "seed": a.seed,
            "protocol": a.protocol, "split": a.split, "subset": a.subset,
            "draft": os.environ.get("KORNIA_RANSAC_DRAFT", ""), "so": SO_PATH.name, "so_sha": SO_SHA}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for budget in budgets:
            errs, times = [], []
            for p in pairs:
                model = mask = None
                msg = None
                k3d._draft_sprt_stats()  # clear
                t0 = time.perf_counter()
                try:
                    model, mask = call(panel, p, budget, conf, th, a.seed)
                    status = "ok"
                except _FAILURE as e:
                    status, msg = "failed", str(e)
                except ValueError as e:
                    # R19: "no model recovered" (PnP) is a RANSAC failure too.
                    failed = "failed to find" in str(e) or "no model recovered" in str(e)
                    status, msg = ("failed" if failed else "rejected"), str(e)
                elapsed = time.perf_counter() - t0
                stats = k3d._draft_sprt_stats()
                err = error(panel, p, model, mask) if status == "ok" else metrics.FAIL_ERR
                errs.append(err)
                times.append(elapsed)
                row = dict(base, budget=budget, pair=p["name"], status=status, msg=msg,
                           err=None if not np.isfinite(err) else float(err), time_s=elapsed,
                           model_hash=model_hash(panel, model) if status == "ok" else None,
                           mask_hash=sha(np.asarray(mask, np.uint8)) if status == "ok" else None,
                           stats=stats, n=len(p["image"] if panel.startswith("pnp-") else p["pts1"]))
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            if panel.startswith("pnp-"):
                maa = metrics.maa(errs, list(range(1, 11)), strict=False)
            elif panel in ("e", "f"):
                maa = metrics.maa_f(errs)
            else:
                maa = metrics.maa_h(errs)
            print(f"{a.arm} {panel} budget {budget}: mAA {maa:.4f}, "
                  f"{1e3 * np.mean(times):.3f} ms/call", flush=True)


if __name__ == "__main__":
    main()
