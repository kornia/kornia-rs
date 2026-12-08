"""Analyse the SPRT-variant frontier runs (stages runtime, fixed, preset, low, noise).

    python analyze.py [--stage runtime=res/smoke ...] [--relaxed] [--out res/summary.json]

Reads res/<stage>/*.jsonl (never writes there). Writes summary.json and prints tables.
Aggregation rules (also in the task-11a report):
  * cell = (panel, arm, seed, protocol, subset, budget): mAA over all pairs (failed/rejected
    rows count as metrics.FAIL_ERR), median time per pair (ms).
  * frontier point per (panel, arm, budget) = mean over seeds of the cell mAA and of the cell
    median time; maa_min/maa_max = per-seed spread of the cell mAA.
  * interpolation: linear in log(time) between neighbouring frontier points
    sorted by time; null outside [t_min, t_max] of the arm (no extrapolation).
  * a file is "complete" when every budget of the stage's expected set is present and all
    budgets hold the same row count (--relaxed drops the budget-set requirement).
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ducha/dev/pydegensac/benchmarks")
import metrics  # noqa: E402

HERE = Path(__file__).resolve().parent
STAGES = ["runtime", "fixed", "preset", "low", "noise"]
EXPECTED_BUDGETS = {
    "runtime": {10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000},
    "fixed": {10, 100, 1000}, "low": {100, 1000, 10000}, "noise": {100, 1000}, "preset": None,
}
ARM_ORDER = ["none", "wald", "wald-fast", "cm08", "cm08-std", "asprt", "asprt-corr", "asprt-timed"]
MAIN_ARMS = ["none", "cm08", "asprt", "wald-fast"]
SPRT_ARMS = ["wald", "wald-fast", "cm08", "cm08-std", "asprt", "asprt-corr", "asprt-timed"]
PANELS = ["f", "e", "evd", "hpseq", "pnp-ap3p-lmo", "pnp-ap3p-tless", "pnp-ap3p-ycbv",
          "pnp-epnp-lmo", "pnp-epnp-tless", "pnp-epnp-ycbv"]


def maa(panel, errs):
    errs = [metrics.FAIL_ERR if e is None else e for e in errs]
    if panel.startswith("pnp-"):
        return metrics.maa(errs, list(range(1, 11)), strict=False)
    if panel in ("e", "f"):
        return metrics.maa_f(errs)
    return metrics.maa_h(errs)


def check_unique(rows, where=""):
    keys = collections.Counter((r["panel"], r["arm"], r["seed"], r["protocol"],
                                r.get("subset"), r["budget"], r["pair"]) for r in rows)
    dup = [k for k, v in keys.items() if v != 1]
    assert not dup, f"{where}: {len(dup)} duplicated keys (panel,arm,seed,protocol,subset,budget,pair), e.g. {dup[:3]}"


def load_stage(stage, d, relaxed):
    """Rows of the complete files of a stage dir; skipped (incomplete) files are listed."""
    rows, skipped = [], []
    for f in sorted(Path(d).glob("*.jsonl")):
        rs = []
        for line in f.read_text().splitlines():
            try:
                rs.append(json.loads(line))
            except ValueError:
                pass
        if not rs:
            skipped.append(f.name)
            continue
        per_b = collections.Counter(r["budget"] for r in rs)
        exp = EXPECTED_BUDGETS.get(stage)
        ok = len(set(per_b.values())) == 1 and (relaxed or exp is None or set(per_b) == exp)
        if ok:
            rows.extend(rs)
        else:
            skipped.append(f.name)
    return rows, skipped


def cells(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["panel"], r["arm"], r["seed"], r["protocol"], r.get("subset"), r["budget"])].append(r)
    out = {}
    for k, rs in g.items():
        st = collections.Counter(r["status"] for r in rs)
        draws = [r["stats"]["draws"] for r in rs if r.get("stats") and r["stats"].get("draws") is not None]
        out[k] = {"maa": maa(k[0], [r["err"] for r in rs]),
                  "med_ms": 1e3 * float(np.median([r["time_s"] for r in rs])),
                  "n": len(rs), "failed": st.get("failed", 0), "rejected": st.get("rejected", 0),
                  "mean_draws": float(np.mean(draws)) if draws else None}
    return out


def frontiers(cl):
    """{(panel, arm): [point,...]} sorted by budget; seeds averaged."""
    g = collections.defaultdict(list)
    for (panel, arm, seed, proto, sub, b), c in cl.items():
        g[(panel, arm, b)].append(c)
    fr = collections.defaultdict(list)
    for (panel, arm, b), cs in g.items():
        m = [c["maa"] for c in cs]
        fr[(panel, arm)].append({"budget": b, "seeds": len(cs), "maa": float(np.mean(m)),
                                 "maa_min": float(min(m)), "maa_max": float(max(m)),
                                 "ms": float(np.mean([c["med_ms"] for c in cs]))})
    for v in fr.values():
        v.sort(key=lambda p: p["budget"])
    return fr


def interp(points, t):
    """mAA at time t, linear in log(time) between neighbouring points sorted by time; None outside the range."""
    pts = sorted((p["ms"], p["maa"]) for p in points)
    if t is None or not pts or t < pts[0][0] or t > pts[-1][0]:
        return None
    for (t0, y0), (t1, y1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return y0 if t1 == t0 else y0 + (y1 - y0) * (math.log(t) - math.log(t0)) / (math.log(t1) - math.log(t0))
    return pts[0][1]  # single point exactly at t


def equal_time(fr, budgets=None):
    out = {}
    for panel in PANELS:
        base = {p["budget"]: p for p in fr.get((panel, "none"), [])}
        targets = {f"t_none_b{b}": base[b]["ms"] for b in (100, 1000) if b in base}
        arms = {}
        for arm in ARM_ORDER:
            pts = fr.get((panel, arm))
            if not pts:
                continue
            if budgets:
                pts = [p for p in pts if p["budget"] in budgets]
            arms[arm] = {"frontier": pts,
                         "maa_at": {k: interp(pts, t) for k, t in targets.items()},
                         "best_maa": max(p["maa"] for p in pts) if pts else None}
        if arms:
            out[panel] = {"targets_ms": targets, "arms": arms}
    return out


def pooled(rows):
    """{(panel, arm, budget): aggregate over all seeds}: mean of per-seed mAA, median time over all
    pairs of all seeds, summed failed/rejected counts and summed denominators, seed list."""
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["panel"], r["arm"], r["budget"])].append(r)
    out = {}
    for k, rs in g.items():
        per_seed = collections.defaultdict(list)
        for r in rs:
            per_seed[r["seed"]].append(r)
        st = collections.Counter(r["status"] for r in rs)
        draws = [r["stats"]["draws"] for r in rs if r.get("stats") and r["stats"].get("draws") is not None]
        out[k] = {"maa": float(np.mean([maa(k[0], [r["err"] for r in v]) for v in per_seed.values()])),
                  "med_ms": 1e3 * float(np.median([r["time_s"] for r in rs])),
                  "n": len(rs), "failed": st.get("failed", 0), "rejected": st.get("rejected", 0),
                  "mean_draws": float(np.mean(draws)) if draws else None, "seeds": sorted(per_seed)}
    return out


def fixed_table(rows):
    pl = pooled(rows)
    out = {}
    for (panel, arm, b), c in pl.items():
        out.setdefault(panel, {}).setdefault(arm, {"seeds": c["seeds"]})[str(b)] = c["maa"]
    for panel, arms in out.items():
        for arm, d in arms.items():
            d["diff_vs_none"] = {b: (d[b] - arms["none"][b]) if b in arms.get("none", {}) else None
                                 for b in d if b not in ("seeds", "diff_vs_none")}
    return out


def preset_table(rows):
    out = {}
    for (panel, arm, b), c in pooled(rows).items():
        out.setdefault(panel, {})[arm] = dict(c, budget=b)
    return out


def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None


def stats_summary(rows):
    g = collections.defaultdict(list)
    for r in rows:
        if r.get("stats") and r["arm"] != "none":
            g[(r["panel"], r["arm"])].append(r)

    def summ(rs):
        s = [r["stats"] for r in rs]
        mv = sum(x["models_verified"] for x in s)
        is_a = rs[0]["arm"].startswith("asprt")
        w = [x for x in s if x.get("warmup_done")] if is_a else s  # asprt: ε, δ, A, λ̂, m_s, t_M only after warm-up
        a = [x["a"] for x in w if x.get("a") is not None]
        o = {"n_warmup_unfinished": len(s) - len(w) if is_a else None, "n_post_warmup": len(w) if is_a else None,"n_runs": len(s),
             "points_per_model": sum(x["points_evaluated"] for x in s) / mv if mv else None,
             "sprt_rej_frac": sum(x["sprt_rejections"] for x in s) / mv if mv else None,
             "bound_rej_frac": sum(x["bound_rejections"] for x in s) / mv if mv else None,
             "tests_designed_mean": float(np.mean([x["tests_designed"] for x in s])),
             "eps_median": med([x.get("epsilon") for x in w]),
             "delta_median": med([x.get("delta") for x in w]),
             "a_median": med(a), "a_inf_frac": float(np.mean([math.isinf(v) for v in a])) if a else None}
        if is_a:
            o["gate_inactive_frac"] = float(np.mean([not x["active"] for x in s if x.get("active") is not None] or [float("nan")]))
            o["warmup_done_frac"] = float(np.mean([bool(x["warmup_done"]) for x in s if x.get("warmup_done") is not None] or [float("nan")]))
            o["lambda_hat_median"] = med([x.get("lambda_hat") for x in w])
            o["m_s_median"] = med([x.get("m_s") for x in w])
            o["t_m_median"] = med([x.get("t_m") for x in w])
        return o

    return {f"{p}|{a}": {"all_budgets": summ(rs), "budget_1000": summ([r for r in rs if r["budget"] == 1000]) if any(r["budget"] == 1000 for r in rs) else None}
            for (p, a), rs in sorted(g.items())}


NOISE_PANELS = ("hpseq", "pnp-ap3p-lmo")


def noise_ratio(noise_rows, runtime_rows):
    """Ratio of median time per pair, noise / runtime, for arm none, seed 0, protocol runtime, subset all,
    on the pairs present in both row sets."""
    def sel(rows):
        g = collections.defaultdict(dict)
        for r in rows or []:
            if (r["panel"] in NOISE_PANELS and r["arm"] == "none" and r["seed"] == 0
                    and r["protocol"] == "runtime" and r.get("subset") == "all"):
                g[(r["panel"], r["budget"])][r["pair"]] = r["time_s"]
        return g
    nz, rt = sel(noise_rows), sel(runtime_rows)
    out = {}
    for key in sorted(nz):
        common = sorted(set(nz[key]) & set(rt.get(key, {})))
        o = {"n_noise": len(nz[key]), "n_runtime": len(rt.get(key, {})), "n_common": len(common),
             "noise_ms": None, "runtime_ms": None, "ratio": None}
        if common:
            o["noise_ms"] = 1e3 * float(np.median([nz[key][p] for p in common]))
            o["runtime_ms"] = 1e3 * float(np.median([rt[key][p] for p in common]))
            o["ratio"] = o["noise_ms"] / o["runtime_ms"]
        out[f"{key[0]}|b{key[1]}"] = o
    return out


# ---------------------------------------------------------------- printing
def f(x, w=7, p=4):
    return f"{'-':>{w}}" if x is None else f"{x:>{w}.{p}f}"


def print_equal_time(title, et):
    print(f"\n##### {title}")
    for panel, d in et.items():
        t = d["targets_ms"]
        print(f"\n== {panel}   targets (none): " + ", ".join(f"b{k.rsplit('_b',1)[1]}={v:.3f}ms" for k, v in t.items()))
        print(f"{'arm':<12}{'seeds':>5} {'mAA@t100':>9} {'mAA@t1000':>10} {'best':>7}  spread(min..max) at b100 / b1000")
        for arm, a in d["arms"].items():
            fr = {p["budget"]: p for p in a["frontier"]}
            sp = " / ".join(f"{fr[b]['maa_min']:.4f}..{fr[b]['maa_max']:.4f}" if b in fr else "-" for b in (100, 1000))
            ns = max(p["seeds"] for p in a["frontier"])
            print(f"{arm:<12}{ns:>5} {f(a['maa_at'].get('t_none_b100'), 9)} {f(a['maa_at'].get('t_none_b1000'), 10)} "
                  f"{f(a['best_maa'])}  {sp if arm in MAIN_ARMS else ''}")


def print_fixed(t):
    print("\n##### fixed stage: mAA per arm (diff vs none)")
    for panel, arms in t.items():
        print(f"\n== {panel}")
        for arm, d in sorted(arms.items(), key=lambda kv: ARM_ORDER.index(kv[0]) if kv[0] in ARM_ORDER else 99):
            cells_ = []
            for b in ("10", "100", "1000"):
                if b in d:
                    df = d["diff_vs_none"].get(b)
                    cells_.append(f"b{b}: {d[b]:.4f} ({'-' if df is None else format(df, '+.4f')})")
                else:
                    cells_.append(f"b{b}: -")
            print(f"{arm:<12}" + "  ".join(cells_) + f"  seeds {d['seeds']}")


def print_preset(t):
    print("\n##### preset stage")
    for panel, arms in t.items():
        print(f"\n== {panel}")
        print(f"{'arm':<12}{'budget':>7} {'mAA':>7} {'med ms':>8} {'draws':>8} {'failed':>9} {'rejected':>9}")
        for arm in ARM_ORDER:
            c = arms.get(arm)
            if c:
                print(f"{arm:<12}{c['budget']:>7} {c['maa']:>7.4f} {c['med_ms']:>8.3f} {f(c['mean_draws'], 8, 1)} "
                      f"{c['failed']:>4}/{c['n']:<4} {c['rejected']:>4}/{c['n']:<4} seeds {c['seeds']}")


def print_stats(title, st):
    print(f"\n##### {title}: SPRT stats (pooled over all budgets and seeds)")
    print(f"{'panel|arm':<26}{'runs':>6} {'pts/mdl':>8} {'sprtRej':>8} {'bndRej':>7} {'tests':>6} {'eps':>6} {'delta':>7} {'A med':>9} {'Ainf':>5}"
          f" | {'off':>5} {'warm':>5} {'lam':>7} {'m_s':>7} {'t_m':>8} | warm-up-unfinished (excluded from eps/delta/A/lam/m_s/t_m)")
    for k, d in st.items():
        s = d["all_budgets"]
        line = (f"{k:<26}{s['n_runs']:>6} {f(s['points_per_model'], 8, 1)} {f(s['sprt_rej_frac'], 8, 3)} {f(s['bound_rej_frac'], 7, 3)} "
                f"{f(s['tests_designed_mean'], 6, 2)} {f(s['eps_median'], 6, 3)} {f(s['delta_median'], 7, 4)} {f(s['a_median'], 9, 1)} {f(s['a_inf_frac'], 5, 2)}")
        if "gate_inactive_frac" in s:
            line += f" | {f(s['gate_inactive_frac'], 5, 2)} {f(s['warmup_done_frac'], 5, 2)} {f(s['lambda_hat_median'], 7, 2)} {f(s['m_s_median'], 7, 2)} {f(s['t_m_median'], 8, 1)} | unf {s['n_warmup_unfinished']}/{s['n_runs']}"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="append", default=[], metavar="STAGE=DIR",
                    help="override a stage directory, e.g. runtime=res/smoke (repeatable)")
    ap.add_argument("--stage-dir", dest="stage", action="append", help="alias of --stage")
    ap.add_argument("--stages", default=",".join(STAGES), help="stages to analyse")
    ap.add_argument("--relaxed", action="store_true",
                    help="accept files whose budget set differs from the stage's (smoke data)")
    ap.add_argument("--no-provenance", action="store_true", help="smoke data only: allow rows without so_sha")
    ap.add_argument("--out", type=Path, default=HERE / "res" / "summary.json")
    args = ap.parse_args()
    dirs = {s: HERE / "res" / s for s in STAGES}
    for kv in args.stage:
        s, d = kv.split("=", 1)
        dirs[s] = Path(d)
    summary = {"stage_dirs": {s: str(d) for s, d in dirs.items()}, "skipped_incomplete": {}, "provenance": {}}
    data, missing = {}, []
    for s in args.stages.split(","):
        if not dirs[s].is_dir():
            missing.append(s)
            continue
        rows, skipped = load_stage(s, dirs[s], args.relaxed)
        summary["skipped_incomplete"][s] = skipped
        if not rows:
            missing.append(s)
            continue
        check_unique(rows, s)
        bad = sum(1 for r in rows if not r.get("so_sha"))
        if bad and not args.no_provenance:
            raise SystemExit(f"PROVENANCE FAILURE: stage {s}: {bad} of {len(rows)} rows lack so_sha (use --no-provenance on smoke data only)")
        shas = sorted({str(r.get("so_sha")) for r in rows})
        summary["provenance"][s] = shas
        if len(shas) > 1 and not (args.no_provenance and shas == ["None"]):
            raise SystemExit(f"PROVENANCE FAILURE: stage {s} mixes so_sha values {shas}")
        data[s] = (rows, cells(rows))
        print(f"[{s}] {len(rows)} rows from {dirs[s]}; skipped incomplete files: {len(skipped)}; so_sha {shas}")
    for s in missing:
        print(f"[{s}] MISSING (no complete data)")
    summary["missing_stages"] = missing

    if "runtime" in data:
        fr = frontiers(data["runtime"][1])
        et = equal_time(fr)
        summary["runtime_equal_time"] = et
        print_equal_time("runtime: equal-time comparison", et)
        summary["runtime_sprt_stats"] = stats_summary(data["runtime"][0])
        print_stats("runtime", summary["runtime_sprt_stats"])
    if "fixed" in data:
        summary["fixed"] = fixed_table(data["fixed"][0])
        print_fixed(summary["fixed"])
    if "preset" in data:
        summary["preset"] = preset_table(data["preset"][0])
        print_preset(summary["preset"])
    if "low" in data:
        fr = frontiers(data["low"][1])
        et = equal_time(fr, budgets={100, 1000, 10000})
        summary["low_equal_time"] = et
        print_equal_time("low: equal-time comparison (budgets 100,1000,10000)", et)
        summary["low_sprt_stats"] = stats_summary(data["low"][0])
        print_stats("low", summary["low_sprt_stats"])
    if "noise" in data:
        nr = noise_ratio(data["noise"][0], data.get("runtime", (None, None))[0])
        summary["noise"] = nr
        print("\n##### noise (1 worker) vs runtime (8 workers), none, median time per pair")
        for k, v in nr.items():
            print(f"{k:<22} noise {f(v['noise_ms'], 8, 4)} ms  runtime {f(v['runtime_ms'], 8, 4)} ms  ratio {f(v['ratio'], 6, 3)}  pairs common {v['n_common']} (noise {v['n_noise']}, runtime {v['n_runtime']})")
    print("\n##### provenance (so_sha per stage)")
    for s, v in summary["provenance"].items():
        print(f"{s:<8} {v}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
