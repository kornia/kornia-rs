"""Reproduce PR 1684 curves using the #1463 frontier dataset loaders."""

import common
import csv, gzip, hashlib, random, sys, time
from pathlib import Path
import cv2, h5py, numpy as np, pandas as pd
import panel_e as e, panel_f as f, panel_h as h, panel_heb as heb
import panel_posebench as pb, panel_pnp as ep, epos, heb_errors, run
from kornia_rs import k3d

OUT = Path(sys.argv[1])
SEED = 4
GRIDS = {
    "E": [1, 3, 5, 6, 8, 10, 15, 20, 21, 25, 35, 50, 75, 100],
    "F": [1, 3, 5, 10, 15, 25, 35, 40, 50, 51, 60, 75, 100, 125, 150, 151, 200, 250],
    "H": [
        1,
        5,
        10,
        25,
        50,
        75,
        100,
        101,
        150,
        200,
        300,
        400,
        600,
        800,
        1000,
        1001,
        1500,
        2000,
    ],
    "P": [
        1,
        3,
        5,
        10,
        15,
        25,
        26,
        40,
        50,
        75,
        100,
        101,
        125,
        150,
        200,
        250,
        251,
        400,
        600,
    ],
}
CUT = {"E": [5, 20], "F": [50, 150], "H": [100, 1000], "P": [25, 100, 250]}


def order(key):
    return hashlib.sha256(("1684/" + key).encode()).digest()


def datasets(model, held):
    if model in ("E", "F"):
        if not held:
            yield "St Peter", f.records("eval")[f.SUBSET]
            return
        used = set().union(*f._split_keys())
        keys = sorted(set(f.data.pair_keys_f()) - used, key=order)[:600]
        assert not used.intersection(keys)
        yield (
            "St Peter",
            [
                dict(r, key=r["name"], unit=r["name"])
                for r in f.data.iter_pairs_f(keys=keys)
            ],
        )
    elif model == "H":
        if not held:
            yield from h.records("eval").items()
            yield from heb.records("eval").items()
            return
        with h5py.File(heb.PATH, "r") as src:
            rows = []
            for key in sorted(src):
                if not key.startswith("corr_"):
                    continue
                unit = heb._pair_of(key[5:])
                if heb._bucket(unit) == 3:
                    rows.append(dict(key=key[5:], unit=unit, corr=src[key][()]))
            yield "Yorkminster", rows
    else:
        for ds in pb.DATASETS:
            if held:
                assert pb.EVAL_CAP == 400
                prev = {r["unit"] for r in pb._records(ds, "eval")}
                pb.EVAL_CAP = 0
                pb._records.cache_clear()
                rows = [r for r in pb._records(ds, "eval") if r["unit"] not in prev][
                    :200
                ]
                pb.EVAL_CAP = 400
                pb._records.cache_clear()
                assert all(
                    pb._bucket(r["unit"]) % 5 and r["unit"] not in prev for r in rows
                )
            else:
                rows = pb._records(ds, "eval")
            if rows:
                yield ds, rows
        for ds in epos.SETS:
            val = epos.list_names(ds, "val")
            if held:
                blocked = {epos.frame_of(ds, x) for x in val + epos.tune_names(ds)}
                names = [
                    x
                    for x in epos.list_names(ds, "train")
                    if epos.frame_of(ds, x) not in blocked
                ]
                names = sorted(names, key=order)[:300]
                assert not blocked.intersection(epos.frame_of(ds, x) for x in names)
            else:
                names = val
            if names:
                yield ds, epos.load(ds, names)


def panel(m, ds):
    if m == "P":
        return "EPOS" if ds in epos.SETS else "PoseBench"
    return ds if m == "H" else m


def setup(m, ds, r):
    if m == "P":
        score = (
            (lambda R, t, *_: epos.pose_err(r, R, t))
            if ds in epos.SETS
            else (lambda R, t, *_: pb.pose_errors(r, R, t.ravel())[0])
        )
        return (
            k3d.solve_pnp_ransac,
            (r["world"], r["image"], r["K"]),
            dict(method=k3d.PnPSolverMethod.AP3P, threshold=4.0, use_sprt=False),
            score,
        )
    if ds == "Yorkminster":
        c = r["corr"]
        obs = c[c[:, 8] < heb.SNN]
        gt = c[c[:, 9].astype(bool)].astype(float)
        x, y = [np.ascontiguousarray(obs[:, i : i + 2], float) for i in (0, 2)]
        score = lambda M, mask: (
            heb_errors.reprojection_error(gt[:, :2], gt[:, 2:4], M)
            if len(gt) >= 2
            else np.inf
        )
    else:
        x, y, _ = run._filter(r, None if m == "H" else f.SNN_RATIO)
        if m == "E":
            return (
                k3d.find_essential,
                (x, y, r["K1"], r["K2"]),
                dict(min_inliers=5, ransac_threshold=0.75),
                lambda M, mask: e._score(r, M, mask.astype(bool), x, y),
            )
        if m == "F":
            return (
                k3d.find_fundamental,
                (x, y),
                dict(method=8, solver="7point", min_inliers=7, ransac_threshold=0.5),
                lambda M, mask: run._score_f(r, M, mask.astype(bool), x, y),
            )
        height, width = r["shape1"]
        truth = r["H_gt"]
        vis = cv2.warpPerspective(
            np.ones((height, width), np.float32), truth, tuple(r["shape2"][::-1])
        )
        vis = cv2.warpPerspective(vis, np.linalg.inv(truth), (width, height)) > 0
        xy = np.argwhere(vis)[:, ::-1].astype(np.float32).reshape(-1, 1, 2)
        gt = cv2.perspectiveTransform(xy, truth.astype(np.float32))

        def score(M, mask):
            if mask.sum() < 4:
                return np.inf
            dx, dy = cv2.split(gt - cv2.perspectiveTransform(xy, M.astype(np.float32)))
            return cv2.mean(cv2.magnitude(dx, dy))[0]

    return (
        k3d.find_homography,
        (x, y),
        dict(method=8, min_inliers=4, ransac_threshold=16.0),
        score,
    )


def measure(m, split):
    rng = random.Random(1684)
    jobs = [(n, auto) for n in GRIDS[m] for auto in (False, True)]
    dest = OUT / f"{split}-{m}.csv.gz"
    with gzip.open(str(dest) + ".tmp", "wt", compresslevel=2, newline="") as out:
        w = csv.writer(out)
        w.writerow(
            "split model panel ds key unit mode draws band err us median_us".split()
        )
        for ds, records in datasets(m, split == "held"):
            print(time.ctime(), split, m, ds, len(records), flush=True)
            for i, r in enumerate(records):
                if i and i % 500 == 0:
                    print(time.ctime(), i, flush=True)
                solve, args, kw, score = setup(m, ds, r)
                kw.update(seed=SEED, confidence=common.CONF, refit=True)
                times = {j: [] for j in jobs}
                errors = {}
                cache = {}
                ident = {}
                for rep in range(3):
                    rng.shuffle(jobs)
                    for n, auto in jobs:
                        t = time.perf_counter_ns()
                        try:
                            res = solve(*args, max_iterations=n, auto_refit=auto, **kw)
                        except (RuntimeError, ValueError) as exc:
                            if not any(
                                x in str(exc).lower()
                                for x in (
                                    "ransac failed",
                                    "no model",
                                    "insufficient inliers",
                                    "too few inliers",
                                )
                            ):
                                raise
                            res = None
                        times[n, auto].append((time.perf_counter_ns() - t) / 1000)
                        if rep:
                            continue
                        sig = (
                            None
                            if res is None
                            else tuple(np.asarray(x).tobytes() for x in res)
                        )
                        if sig not in cache:
                            cache[sig] = np.inf if res is None else score(*res)
                        errors[n, auto] = cache[sig]
                        if n > CUT[m][-1]:
                            assert ident.setdefault(n, sig) == sig
                for (n, auto), ts in times.items():
                    band = sum(n > x for x in CUT[m]) if auto else len(CUT[m])
                    w.writerow(
                        [
                            split,
                            m,
                            panel(m, ds),
                            ds,
                            r["key"],
                            r["unit"],
                            "Auto" if auto else "Full",
                            n,
                            band,
                            errors[n, auto],
                            min(ts),
                            np.median(ts),
                        ]
                    )
    Path(str(dest) + ".tmp").rename(dest)


def summarize():
    metrics = {
        "E": e.maa,
        "F": f.maa,
        "Yorkminster": heb.maa,
        "PoseBench": pb.maa,
        "EPOS": ep.maa,
    }
    rows = []
    for path in sorted(OUT.glob("*-?.csv.gz")):
        d = pd.read_csv(path)
        assert not d.err.isna().any()
        for key, g in d.groupby(
            ["split", "model", "panel", "ds", "mode", "draws", "band"]
        ):
            assert g.key.is_unique
            rows.append(
                [
                    *key,
                    len(g),
                    g.unit.nunique(),
                    metrics.get(key[2], h.maa)(g.err.values),
                    g.us.mean(),
                    g.median_us.mean(),
                ]
            )
    a = pd.DataFrame(
        rows,
        columns="split model panel ds mode draws band records units score us median_us".split(),
    )
    a.to_csv(OUT / "scenes.csv", index=False)
    b = a.groupby(
        ["split", "model", "panel", "mode", "draws", "band"], as_index=False
    ).agg(dict(records="sum", units="sum", score="mean", us="mean", median_us="mean"))
    b.to_csv(OUT / "curves.csv", index=False)
    print(b.groupby(["split", "panel"])[["records", "units"]].first(), flush=True)


if __name__ == "__main__":
    for job in sys.argv[2:]:
        split, m = job.split("-")
        measure(m, split)
        summarize()
    if len(sys.argv) == 2:
        summarize()
