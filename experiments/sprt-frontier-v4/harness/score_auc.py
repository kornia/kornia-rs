"""AUC of the per-correspondence scores for ranking ground-truth inliers first.

Two-view panels use the labels of pydegensac's check_scores.py (3 px: Sampson
distance to the GT fundamental for St Peter's, transfer under H_gt for H).
PnP panels label a tentative an inlier when its reprojection error under any
GT instance of the record (K, R|t) is at most 6 px; the candidate scores are
the three EPOS confidences in 0-based columns 7, 8 and 9 of a tentative row.

    python score_auc.py --split tune               # writes auc.json (frozen choice)
    python score_auc.py --split eval --frozen auc.json

AUC = P(a random inlier ranks before a random outlier) in the stated
orientation; 0.5 is no information.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

BENCH = Path("/home/ducha/dev/pydegensac/benchmarks")
sys.path.insert(0, str(BENCH))
import check_scores as cs  # noqa: E402
import data  # noqa: E402

PNP_DATA = Path("/home/ducha/experiment-runs/kornia-rs-pr1611-x86-20261205/data-pnp")
PNP_DATASETS = ("lmo", "tless", "ycbv")
PNP_LABEL_PX = 6.0
PNP_COLUMNS = (7, 8, 9)


def f_keys(split):
    tune, ev = data.split_keys(data.pair_keys_f(), 300, 600, 0)
    return tune if split == "tune" else ev


def pnp_names(ds, split):
    """The record names of a split: val for eval; train records whose frame is
    not in val (300 at most, seeded) for tune, as in frontier_lo.py."""
    names = (PNP_DATA / f"epos_corr_{ds}_val.txt").read_text().split()
    if split == "eval":
        return names
    val_frames = {n.split("_")[0] for n in names}
    train = (PNP_DATA / f"epos_corr_{ds}_train.txt").read_text().split()
    train = [n for n in train if n.split("_")[0] not in val_frames]
    rng = np.random.default_rng(0)
    return sorted(rng.permutation(train)[:300].tolist()) if len(train) > 300 else train


def load_pnp_raw(path):
    """K, GT poses (3x4) and the raw tentative rows of one EPOS record."""
    lines = path.read_text().split("\n")
    k = np.array([float(x) for x in " ".join(lines[1:4]).split()]).reshape(3, 3)
    n_poses = int(lines[4])
    poses = [np.array([float(x) for x in " ".join(lines[5 + 3 * i:8 + 3 * i]).split()]).reshape(3, 4)
             for i in range(n_poses)]
    m = int(lines[5 + 3 * n_poses])
    start = 6 + 3 * n_poses
    rows = np.loadtxt(lines[start:start + m], ndmin=2) if m else np.zeros((0, 10))
    return k, poses, rows


def pnp_inliers(k, poses, rows):
    image, world = rows[:, 0:2], rows[:, 2:5]
    best = np.full(len(rows), np.inf)
    for pose in poses:
        cam = world @ pose[:, :3].T + pose[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            proj = cam @ k.T
            uv = proj[:, :2] / proj[:, 2:3]
        err = np.linalg.norm(uv - image, axis=1)
        err[~np.isfinite(err) | (cam[:, 2] <= 0)] = np.inf
        best = np.minimum(best, err)
    return best <= PNP_LABEL_PX


def mean_auc(pairs):
    """Mean AUC (lower-is-better orientation) over (scores, labels) pairs."""
    aucs = [cs._auc_lower_is_better(s, inl) for s, inl in pairs]
    aucs = [a for a in aucs if a is not None]
    return (float(np.mean(aucs)) if aucs else None), len(aucs)


def two_view(split):
    out = {}
    pairs = list(data.iter_pairs_f(keys=f_keys(split)))
    for cut in (None, 0.8, 0.85, 0.9):
        sel = []
        for p in pairs:
            keep = np.ones(len(p["scores"]), bool) if cut is None else p["scores"] <= cut
            inl = cs._f_inliers(p)
            sel.append((p["scores"][keep], inl[keep]))
        auc, n = mean_auc(sel)
        out[f"st_peters snn<={cut}"] = {"auc_lower_is_better": auc, "pairs": n}
    for ds in data.H_DATASETS:
        h_split = "val" if split == "tune" else "test"
        sel = [(p["scores"], cs._h_inliers(p)) for p in data.iter_pairs_h(ds, h_split)]
        auc, n = mean_auc(sel)
        out[f"H {ds}"] = {"auc_lower_is_better": auc, "pairs": n}
    return out


def pnp(split):
    out = {}
    for ds in PNP_DATASETS:
        per_col = {c: [] for c in PNP_COLUMNS}
        for name in pnp_names(ds, split):
            k, poses, rows = load_pnp_raw(PNP_DATA / f"epos_corr_{ds}" / name)
            if len(rows) == 0:
                continue
            inl = pnp_inliers(k, poses, rows)
            for c in PNP_COLUMNS:
                # Confidences: higher is better, so rank by the negation.
                per_col[c].append((-rows[:, c], inl))
        out[ds] = {}
        for c in PNP_COLUMNS:
            auc, n = mean_auc(per_col[c])
            out[ds][f"col{c} higher_is_better"] = {"auc": auc, "records": n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tune", "eval"], required=True)
    ap.add_argument("--frozen", type=Path, help="auc.json of the tune run (eval only)")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("auc.json"))
    args = ap.parse_args()
    report = {"split": args.split, "two_view": two_view(args.split), "pnp": pnp(args.split)}
    if args.split == "tune":
        # Freeze one column for all PnP datasets: the best mean AUC over them.
        means = {c: np.mean([report["pnp"][ds][f"col{c} higher_is_better"]["auc"]
                             for ds in PNP_DATASETS]) for c in PNP_COLUMNS}
        best = max(means, key=means.get)
        report["frozen"] = {"pnp_column": int(best), "pnp_higher_is_better": True,
                            "mean_auc_tune": float(means[best])}
        args.out.write_text(json.dumps(report, indent=1))
    else:
        frozen = json.loads(args.frozen.read_text())["frozen"]
        report["frozen"] = frozen
        args.out.with_name("auc_eval.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
