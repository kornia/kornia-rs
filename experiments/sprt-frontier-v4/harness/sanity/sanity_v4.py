"""Sanity checks and extra diagnostics, v4 copy (adds the wald-fast arm and v4 chunked-walk constants; v3 sections kept)
of sanity_v3.py, itself a copy of sanity.py (read-only on the results dir;
reuses analyze.py's loaders).

    python sanity_11b/sanity_v4.py [--res frontier/res] [--consts v4|v3|v1] > ../logs/task11b-v4-sanity.txt

Differences from sanity.py (v1):
  * --res picks the results dir (summary.json is read from it); --consts picks the calibrated
    per-point costs: v3 = calib2 medians (logs/calib2-tables.txt, used by v2 and v3), v1 = the
    v1 SprtCosts docs (logs/calib-tables.txt run 2/3 values).
  * review finding I3: the fixed-b1000 walk-share accounting reports the share with the idle
    (calibration) per-point walk cost and with that cost scaled by this run's measured
    8-worker / 1-worker noise factor (median of the noise stage's 4 cells; min/max bracket too).
    It also prints an upper bound of none's scoring saving on the rejected models
    (rejected models x N x idle batch ns/pt x load factor) for reference.
  * pairing check (I7): same-model fraction and mAA difference against none at fixed draws for
    asprt and cm08; paired per-pair bootstrap CI of the fixed-draw mAA difference.
  * paired-seed equal-time deltas (arm seed s at none seed s's b100 / b1000 time).
  * HPatchesSeq pair 19 (v_azzola_1_6, n 1395) per arm, seed and budget.
  * corrected vs standard time ratio with the same seed (seed 0 / seed 0), not 3-seed mean vs seed 0.
Sections kept from v1: (a) none seed 0 vs the guided-sampling cp1 U arm; mean N; (c) points per
verified model vs N; equal-budget time/mAA ratios; draws; (d) equal-time deltas vs none's seed
spread; failures; none's error on pairs where SPRT arms fail; fixed-draw sample-stream agreement and
per-draw time; A-SPRT warm-up and gate; corrected vs standard termination; low EPnP scenes.
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np

E = Path("/home/ducha/experiment-runs/kornia-rs-sprt-20261208")
G = Path("/home/ducha/experiment-runs/kornia-rs-guided-sampling-20261207")
sys.path.insert(0, str(E / "frontier"))
import analyze as A  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--res", type=Path, default=E / "frontier/res")
_ap.add_argument("--consts", choices=["v4", "v3", "v1"], default="v4")
_args = _ap.parse_args()
RES = _args.res
# per-problem idle calibration: (walk ns/pt, batch ns/pt, walk_ratio)
CONSTS = {
    # v4: chunked SIMD walk (panels f=F7, e=E5, h=H4, ap3p=AP3P, epnp=EPnP)
    "v4": {"f": (0.569, 0.656, 0.87), "e": (0.565, 0.670, 0.84), "h": (0.591, 0.699, 0.85),
           "ap3p": (0.452, 0.407, 1.11), "epnp": (0.480, 0.413, 1.16)},
    "v3": {"f": (3.199, 1.073, 2.98), "e": (3.062, 0.943, 3.25), "h": (2.489, 0.964, 2.58),
           "ap3p": (3.949, 0.426, 9.27), "epnp": (3.848, 0.413, 9.32)},
    "v1": {"f": (3.817, 1.093, 3.49), "e": (3.560, 0.962, 3.70), "h": (2.820, 0.953, 2.96),
           "ap3p": (4.182, 0.414, 10.10), "epnp": (4.067, 0.418, 9.73)},
}[_args.consts]
def _prob(p):
    return "h" if p in ("evd", "hpseq") else "ap3p" if "ap3p" in p else "epnp" if "epnp" in p else p
WALK_NS = {p: CONSTS[_prob(p)][0] for p in A.PANELS}
BATCH_NS = {p: CONSTS[_prob(p)][1] for p in A.PANELS}
ARMS = A.ARM_ORDER[1:]
stage_rows = {s: A.load_stage(s, RES / s, False)[0] for s in ("runtime", "fixed", "low")}
rt = stage_rows["runtime"]
cl = A.cells(rt)
fr = A.frontiers(cl)
summary = json.loads((RES / "summary.json").read_text())
print(f"results dir {RES}; consts {_args.consts}; so_sha {summary.get('provenance')}")
_nf = [1.0 / v["ratio"] for v in summary.get("noise", {}).values() if v.get("ratio")]
LOAD = float(np.median(_nf)) if _nf else float("nan")
LOAD_MIN, LOAD_MAX = (min(_nf), max(_nf)) if _nf else (float("nan"), float("nan"))
print(f"8-worker / 1-worker time factor (noise stage): median {LOAD:.3f}, range {LOAD_MIN:.3f}..{LOAD_MAX:.3f}, cells "
      + ", ".join(f"{k} {1.0 / v['ratio']:.3f}" for k, v in summary.get("noise", {}).items() if v.get("ratio")))

# ---- (a)
print("#### (a) none seed 0 (this run) vs guided-sampling cp1 U (seed 0, base b7cdedf8)")
u = collections.defaultdict(dict)
for f in sorted((G / "frontier/res").glob("cp1.jsonl.*")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r["arm"] == "U":
            u[(r["panel"], r["budget"])][r["pair"]] = r
mine, cfg, ucfg = collections.defaultdict(dict), {}, {}
for r in rt:
    if r["arm"] == "none" and r["seed"] == 0:
        mine[(r["panel"], r["budget"])][r["pair"]] = r
        cfg[r["panel"]] = (r["th"], r["snn"])
for (p, b), d in u.items():
    r = next(iter(d.values()))
    ucfg[p] = (r["th"], r["snn"])
print("config (th, snn) identical:", all(cfg[p] == ucfg.get(p) for p in A.PANELS))
print(f"{'panel':<16}{'b':>6} {'n':>5} {'mAA none':>9} {'mAA U':>8} {'d mAA':>8} {'ms none':>8} {'ms U':>7} {'ratio':>6} {'same model':>10}")
for p in A.PANELS:
    for b in (100, 1000):
        m, uu = mine.get((p, b), {}), u.get((p, b), {})
        common = sorted(set(m) & set(uu))
        if not common:
            continue
        mm = A.maa(p, [m[k]["err"] for k in common]); um = A.maa(p, [uu[k]["err"] for k in common])
        tm = 1e3 * np.median([m[k]["time_s"] for k in common]); tu = 1e3 * np.median([uu[k]["time_s"] for k in common])
        same = np.mean([m[k]["model_hash"] == uu[k]["model_hash"] for k in common])
        print(f"{p:<16}{b:>6} {len(common):>5} {mm:>9.4f} {um:>8.4f} {mm-um:>+8.4f} {tm:>8.3f} {tu:>7.3f} {tm/tu:>6.2f} {same:>10.3f}")

# ---- N
N = collections.defaultdict(list)
for r in rt:
    if r["arm"] == "none" and r["seed"] == 0 and r["budget"] == 10:
        N[r["panel"]].append(r["n"])
meanN = {p: float(np.mean(v)) for p, v in N.items()}
print("\nmean / median N per panel:", {p: (round(meanN[p]), round(float(np.median(N[p])))) for p in A.PANELS})

# ---- (c)
print("\n#### (c) points per verified model vs N (runtime stage; 'active' = asprt warm-up done and gate on at the end, cm08 >= 1 SPRT rejection)")
print(f"{'panel|arm':<26}{'N':>6} {'pts/mdl':>8} {'/N':>6} {'b1000':>7} {'/N':>6} {'active':>7} {'act pts/mdl':>11} {'/N':>6} {'batch-N/mdl':>11}")
g = collections.defaultdict(list)
for r in rt:
    if r.get("stats") and r["arm"] != "none":
        g[(r["panel"], r["arm"])].append(r)
WR = {p: CONSTS[_prob(p)][2] for p in A.PANELS}
def ppm(sel):
    mv = sum(r["stats"]["models_verified"] for r in sel); pe = sum(r["stats"]["points_evaluated"] for r in sel)
    return pe / mv if mv else float("nan")
for p in A.PANELS:
    for arm in ("cm08", "cm08-std", "asprt", "wald-fast"):
        rs = g.get((p, arm), [])
        allp, b1k = ppm(rs), ppm([r for r in rs if r["budget"] == 1000])
        act = ([r for r in rs if r["stats"]["warmup_done"] and r["stats"]["active"]] if arm.startswith("asprt")
               else [r for r in rs if r["stats"]["active"]] if arm == "wald-fast"  # active = current test can reject, no warm-up
               else [r for r in rs if r["stats"]["sprt_rejections"] > 0])
        ap = ppm(act)
        print(f"{p+'|'+arm:<26}{meanN[p]:>6.0f} {allp:>8.1f} {allp/meanN[p]:>6.3f} {b1k:>7.1f} {b1k/meanN[p]:>6.3f} {len(act)/len(rs):>7.2f} {ap:>11.1f} {ap/meanN[p]:>6.3f} {allp*WR[p]/meanN[p]:>11.2f}")

# ---- equal budget
print("\n#### runtime: arm/none median-ms ratio and mAA diff at equal budget, b100 / b1000 (seed means)")
for p in A.PANELS:
    base = {q["budget"]: q for q in fr[(p, "none")]}
    t_, m_ = [], []
    for arm in ARMS:
        pts = {q["budget"]: q for q in fr.get((p, arm), [])}
        t_.append(f"{arm}:{pts[100]['ms']/base[100]['ms']:.2f}/{pts[1000]['ms']/base[1000]['ms']:.2f}")
        m_.append(f"{arm}:{pts[100]['maa']-base[100]['maa']:+.4f}/{pts[1000]['maa']-base[1000]['maa']:+.4f}")
    print(f"{p:<16} ms  " + " ".join(t_)); print(f"{'':<16} mAA " + " ".join(m_))

print("\n#### runtime: mean draws (stats.draws; none not instrumented) at b100 / b1000 / b10000")
dr = collections.defaultdict(list)
for r in rt:
    if r.get("stats"):
        dr[(r["panel"], r["arm"], r["budget"])].append(r["stats"]["draws"])
for p in A.PANELS:
    print(f"{p:<16}", " ".join(f"{arm}:" + "/".join(f"{np.mean(dr[(p, arm, b)]):.0f}" for b in (100, 1000, 10000))
                             for arm in ("cm08", "cm08-std", "asprt", "wald-fast", "asprt-corr", "asprt-timed")))

# ---- (d)
for stage in ("runtime_equal_time", "low_equal_time"):
    print(f"\n#### (d) {stage}: delta = arm - none at none's b100 / b1000 time (seed-mean, log-time interpolation);"
          " spread = none per-seed max-min at that budget; * beats, ! loses beyond spread; 'slower' = arm's fastest point is slower")
    beats, loses, total = [], 0, 0
    for p, d in summary[stage].items():
        nf = {q["budget"]: q for q in d["arms"]["none"]["frontier"]}
        print(p)
        for k, b in (("t_none_b100", 100), ("t_none_b1000", 1000)):
            n = d["arms"]["none"]["maa_at"][k]; sp = nf[b]["maa_max"] - nf[b]["maa_min"]
            cells_ = []
            for arm in ARMS:
                a = d["arms"].get(arm)
                if not a:
                    continue
                v = a["maa_at"][k]
                if v is None:
                    cells_.append(f"{arm}:slower"); continue
                total += 1
                dl = v - n; tag = ""
                if dl > sp:
                    tag = "*"; beats.append((p, b, arm, round(dl, 4), round(sp, 4)))
                elif -dl > sp:
                    tag = "!"; loses += 1
                cells_.append(f"{arm}:{dl:+.4f}{tag}")
            print(f"  t{b:<5} none {n:.4f} spread {sp:.4f}  " + " ".join(cells_))
    print(f"BEATS beyond spread: {beats}; LOSES beyond spread: {loses} of {total} interpolable cells")
    # per-arm tally of the same test
    tally = collections.defaultdict(lambda: [0, 0, 0, 0])  # beats, loses, within, slower
    for p, d in summary[stage].items():
        nf = {q["budget"]: q for q in d["arms"]["none"]["frontier"]}
        for k, b in (("t_none_b100", 100), ("t_none_b1000", 1000)):
            n = d["arms"]["none"]["maa_at"][k]; sp = nf[b]["maa_max"] - nf[b]["maa_min"]
            for arm in ARMS:
                a = d["arms"].get(arm)
                if not a:
                    continue
                v = a["maa_at"][k]
                if v is None:
                    tally[arm][3] += 1
                elif v - n > sp:
                    tally[arm][0] += 1
                elif n - v > sp:
                    tally[arm][1] += 1
                else:
                    tally[arm][2] += 1
    print("  per arm (beats / loses / within / slower):", {a: tuple(v) for a, v in tally.items()})

# ---- paired-seed equal-time deltas (I7 pairs every SPRT arm's samples with none's at the same seed)
for stage_name, stage_key, buds in (("runtime", "runtime", None), ("low", "low", {100, 1000, 10000})):
    rows_ = stage_rows[stage_key]
    pcl = A.cells(rows_)
    per = collections.defaultdict(list)  # (panel, arm, seed) -> points
    for (panel, arm, seed, proto, sub, b), c in pcl.items():
        if buds and b not in buds:
            continue
        per[(panel, arm, seed)].append({"budget": b, "ms": c["med_ms"], "maa": c["maa"]})
    print(f"\n#### paired-seed equal-time deltas, {stage_name}: arm seed s minus none seed s at none seed s's b100 / b1000 time"
          " (3-seed arms: mean [min..max] over seeds; + all seeds > 0, - all seeds < 0; single-seed arms: seed 0)")
    cons = collections.Counter()
    for p in A.PANELS:
        if (p, "none", 0) not in per:
            continue
        out = []
        for arm in ARMS:
            for b in (100, 1000):
                ds, slow = [], 0
                for s in (0, 1, 2):
                    if (p, arm, s) not in per:
                        continue
                    nb = {q["budget"]: q for q in per[(p, "none", s)]}
                    v = A.interp(per[(p, arm, s)], nb[b]["ms"])
                    if v is None:
                        slow += 1
                    else:
                        ds.append(v - nb[b]["maa"])
                if not ds and not slow:
                    continue
                if not ds:
                    out.append(f"{arm}@t{b}:slower"); cons[(arm, "slower")] += 1; continue
                tag = "+" if len(ds) > 1 and min(ds) > 0 and not slow else "-" if len(ds) > 1 and max(ds) < 0 and not slow else ""
                if tag:
                    cons[(arm, tag)] += 1
                cons[(arm, "cells")] += 1
                rng = f"[{min(ds):+.4f}..{max(ds):+.4f}]" if len(ds) > 1 else ""
                out.append(f"{arm}@t{b}:{np.mean(ds):+.4f}{rng}{tag}{' slow' + str(slow) if slow else ''}")
        print(f"{p:<16}", " ".join(out))
    print("  consistent-sign cells per arm:", dict(sorted(cons.items())))

# ---- failures
for stage in ("runtime", "low"):
    rows = stage_rows[stage]
    c, n = collections.Counter(), collections.Counter()
    for r in rows:
        k = (r["panel"], r["arm"], r["budget"]); n[k] += 1
        c[k] += r["status"] != "ok"
    print(f"\n#### {stage}: failed+rejected runs at b100/b1000/b10000 (pooled over seeds) of n per budget")
    for p in A.PANELS:
        line = [f"{arm}:" + "/".join(str(c[(p, arm, b)]) for b in (100, 1000, 10000)) + f" of {n[(p, arm, 1000)]}"
                for arm in A.ARM_ORDER if n[(p, arm, 1000)]]
        if line:
            print(f"{p:<16}", "  ".join(line))
    none = {(r["panel"], r["seed"], r["budget"], r["pair"]): r for r in rows if r["arm"] == "none"}
    print(f"  pairs where cm08/wald/wald-fast fail: share that none solves (err <= 10 deg/cm or 20 px)")
    for p in A.PANELS:
        lim = 20 if p in ("evd", "hpseq") else 10
        for arm in ("cm08", "wald", "wald-fast"):
            for b in (100, 1000):
                fl = [r for r in rows if r["panel"] == p and r["arm"] == arm and r["budget"] == b and r["status"] != "ok"]
                if len(fl) < 5:
                    continue
                ne = [none[(p, r["seed"], b, r["pair"])]["err"] for r in fl]
                ok = sum(e is not None and e <= lim for e in ne)
                print(f"  {p:<16}{arm:<6} b{b:<5} failed {len(fl):>4}; none solves {ok} ({ok/len(fl):.2f})")

# ---- fixed draws
fx = stage_rows["fixed"]
h, st, t = collections.defaultdict(dict), {}, collections.defaultdict(list)
for r in fx:
    h[(r["panel"], r["arm"], r["budget"])][r["pair"]] = r["model_hash"]
    t[(r["panel"], r["arm"], r["budget"])].append(r["time_s"])
    if r.get("stats"):
        st[(r["panel"], r["arm"], r["budget"], r["pair"])] = r["stats"]
print("\n#### fixed draws: same-model fraction between arms (shared sample stream?), median-time ratio to none")
print(f"{'panel':<16}{'b':>5}  asprt~none asprt~wald asprt~cm08 wald~cm08 wf~none | none ms  wald/cm08/asprt/wald-fast time ratio")
for p in A.PANELS:
    for b in (10, 100, 1000):
        def same(a1, a2):
            d1, d2 = h[(p, a1, b)], h[(p, a2, b)]
            cc = set(d1) & set(d2)
            return np.mean([d1[k] == d2[k] for k in cc])
        nm = 1e3 * np.median(t[(p, "none", b)])
        rs = [1e3 * np.median(t[(p, a, b)]) / nm for a in ("wald", "cm08", "asprt", "wald-fast")]
        print(f"{p:<16}{b:>5}  {same('asprt','none'):>10.3f} {same('asprt','wald'):>10.3f} {same('asprt','cm08'):>10.3f} {same('wald','cm08'):>9.3f} {same('wald-fast','none'):>7.3f} | {nm:>7.3f}  {rs[0]:.2f}/{rs[1]:.2f}/{rs[2]:.2f}/{rs[3]:.2f}")
print("\n#### fixed draws, pairing: same-model fraction vs none, mAA diff vs none, paired per-pair bootstrap 95% CI of the diff (2000 resamples)")
errs = collections.defaultdict(dict)
for r in fx:
    errs[(r["panel"], r["arm"], r["budget"])][r["pair"]] = r["err"]
def pair_score(p, e):
    return A.maa(p, [e])
rng_bs = np.random.default_rng(12345)
print(f"{'panel':<16}{'b':>5}  " + "  ".join(f"{a+': same  dmAA  [CI95]  better/worse':<44}" for a in ("cm08", "asprt", "wald", "wald-fast")))
for p in A.PANELS:
    for b in (10, 100, 1000):
        cells_ = []
        for arm in ("cm08", "asprt", "wald", "wald-fast"):
            dn, da = errs[(p, "none", b)], errs[(p, arm, b)]
            cc = sorted(set(dn) & set(da))
            same = np.mean([h[(p, arm, b)][k] == h[(p, "none", b)][k] for k in cc])
            sn = np.array([pair_score(p, dn[k]) for k in cc]); sa = np.array([pair_score(p, da[k]) for k in cc])
            dpp = sa - sn
            bs = [dpp[rng_bs.integers(0, len(dpp), len(dpp))].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells_.append(f"{arm}: {same:5.3f} {dpp.mean():+.4f} [{lo:+.4f},{hi:+.4f}] {int((dpp > 0).sum())}/{int((dpp < 0).sum())}")
        print(f"{p:<16}{b:>5}  " + "  ".join(f"{c:<44}" for c in cells_))

print("\n#### fixed b1000: extra mean time over none vs predicted walk time (points evaluated x calibrated walk ns/point)")
print(f"  I3: 'share' uses the idle (1-process calibration) walk ns/pt; 'share@load' scales it by the measured 8w/1w factor "
      f"{LOAD:.3f} (bracket {LOAD_MIN:.3f}..{LOAD_MAX:.3f}). 'none-save<=' is an upper bound of none's scoring of the rejected "
      "models (SPRT+bound rejections x N x idle batch ns/pt x load), not subtracted from the shares.")
shares = collections.defaultdict(list)
for p in A.PANELS:
    tn = 1e3 * np.mean(t[(p, "none", 1000)])
    nmean = np.mean([r["n"] for r in fx if r["panel"] == p and r["arm"] == "none" and r["budget"] == 1000])
    for arm in ("cm08", "asprt", "wald-fast"):
        ss = [s for (pp, a, bb, _), s in st.items() if pp == p and a == arm and bb == 1000]
        extra = 1e3 * np.mean(t[(p, arm, 1000)]) - tn
        mv = np.mean([x["models_verified"] for x in ss]); pe = np.mean([x["points_evaluated"] for x in ss])
        rej = np.mean([x["sprt_rejections"] + x["bound_rejections"] for x in ss])
        wm = pe * WALK_NS[p] * 1e-6
        save = rej * nmean * BATCH_NS[p] * 1e-6 * LOAD
        sh = wm / extra if extra > 0 else float("nan")
        shl = wm * LOAD / extra if extra > 0 else float("nan")
        shl_lo = wm * LOAD_MIN / extra if extra > 0 else float("nan")
        shl_hi = wm * LOAD_MAX / extra if extra > 0 else float("nan")
        if extra > 0 and p != "evd":
            shares[arm].append((p, sh, shl))
        print(f"  {p+'|'+arm:<22} extra {extra:>7.3f} ms  models/call {mv:>6.0f}  points/call {pe:>8.0f}  walk {wm:>6.3f} ms  "
              f"share {sh:>5.2f}  share@load {shl:>5.2f} ({shl_lo:.2f}..{shl_hi:.2f})  none-save<= {save:>6.3f} ms")
for arm, v in shares.items():
    a1 = [x[1] for x in v]; a2 = [x[2] for x in v]
    print(f"  {arm} (EVD excluded): share median {np.median(a1):.2f} range {min(a1):.2f}..{max(a1):.2f}; "
          f"share@load median {np.median(a2):.2f} range {min(a2):.2f}..{max(a2):.2f}")
allv = [x for v in shares.values() for x in v]
print(f"  all arms (EVD excluded): share median {np.median([x[1] for x in allv]):.2f} range {min(x[1] for x in allv):.2f}..{max(x[1] for x in allv):.2f}; "
      f"share@load median {np.median([x[2] for x in allv]):.2f} range {min(x[2] for x in allv):.2f}..{max(x[2] for x in allv):.2f}")

# ---- A-SPRT warm-up and gate
print("\n#### asprt warm-up done fraction by budget (runtime)")
wg = collections.defaultdict(list)
for r in rt:
    if r["arm"] == "asprt" and r.get("stats"):
        wg[(r["panel"], r["budget"])].append(r["stats"])
bs = sorted(A.EXPECTED_BUDGETS["runtime"])
print(f"{'panel':<16}" + "".join(f"{b:>7}" for b in bs) + "   gate-off among warm-up-done (all budgets / b1000)")
for p in A.PANELS:
    def off(sel):
        dn = [x for x in sel if x["warmup_done"]]
        return np.mean([not x["active"] for x in dn]) if dn else float("nan")
    allr = [x for b in bs for x in wg[(p, b)]]
    print(f"{p:<16}" + "".join(f"{np.mean([x['warmup_done'] for x in wg[(p, b)]]):>7.2f}" for b in bs)
          + f"   {off(allr):.2f} / {off(wg[(p, 1000)]):.2f}")
lw = collections.defaultdict(list)
for r in stage_rows["low"]:
    if r["arm"] == "asprt" and r.get("stats"):
        lw[r["panel"]].append(r["stats"])
print("low: asprt warm-up done / gate-off among done:",
      {p: (round(float(np.mean([x["warmup_done"] for x in v])), 2),
           round(float(np.mean([not x["active"] for x in v if x["warmup_done"]])), 2)) for p, v in lw.items()})

# ---- corrected vs standard
print("\n#### corrected vs standard termination, seed 0: same-model fraction, fraction of runs with more draws")
hh, dd = collections.defaultdict(dict), collections.defaultdict(dict)
for r in rt:
    if r["seed"] == 0 and r["arm"] in ("cm08", "cm08-std", "asprt", "asprt-corr"):
        hh[(r["panel"], r["arm"], r["budget"])][r["pair"]] = r["model_hash"]
        dd[(r["panel"], r["arm"], r["budget"])][r["pair"]] = r["stats"]["draws"]
for p in A.PANELS:
    out = []
    for a1, a2 in (("cm08", "cm08-std"), ("asprt-corr", "asprt")):
        for b in (1000, 10000):
            x, y = hh[(p, a1, b)], hh[(p, a2, b)]
            cc = set(x) & set(y)
            out.append(f"{a1}/{a2} b{b}: same {np.mean([x[k] == y[k] for k in cc]):.2f} longer {np.mean([dd[(p, a1, b)][k] > dd[(p, a2, b)][k] for k in cc]):.2f}")
    print(f"{p:<16}", " | ".join(out))

print("\n#### corrected vs standard: median-time ratio with the same seed (seed 0 / seed 0) and mean draws, b1000 / b10000")
tt = collections.defaultdict(list)
for r in rt:
    if r["seed"] == 0 and r["arm"] in ("cm08", "cm08-std", "asprt", "asprt-corr"):
        tt[(r["panel"], r["arm"], r["budget"])].append(r["time_s"])
rat = collections.defaultdict(list)
for p in A.PANELS:
    out = []
    for a1, a2 in (("cm08", "cm08-std"), ("asprt-corr", "asprt")):
        for b in (1000, 10000):
            r_ = np.median(tt[(p, a1, b)]) / np.median(tt[(p, a2, b)])
            rat[(a1, b)].append((p, r_))
            d1 = np.mean(list(dd[(p, a1, b)].values())); d2 = np.mean(list(dd[(p, a2, b)].values()))
            out.append(f"{a1}/{a2} b{b}: time {r_:.2f}x draws {d1:.0f}/{d2:.0f}")
    print(f"{p:<16}", " | ".join(out))
for k, v in rat.items():
    xs = [x[1] for x in v]
    print(f"  {k[0]} b{k[1]}: range {min(xs):.2f}..{max(xs):.2f} (min {min(v, key=lambda x: x[1])[0]}, max {max(v, key=lambda x: x[1])[0]})")

# ---- HPatchesSeq pair 19
P19 = "v_azzola_1_6"
print(f"\n#### HPatchesSeq pair 19 ({P19}): status / err per arm and seed at b100 / b1000 / b10000 (runtime)")
p19 = collections.defaultdict(dict)
for r in rt:
    if r["panel"] == "hpseq" and r["pair"] == P19:
        p19[(r["arm"], r["seed"])][r["budget"]] = r
for (arm, seed), d in sorted(p19.items()):
    n_ = next(iter(d.values()))["n"]
    cells_ = []
    for b in (100, 1000, 10000):
        r = d.get(b)
        s = r.get("stats") or {}
        cells_.append(f"b{b}: {r['status']} err {('%.2f' % r['err']) if r['err'] is not None else '-'}"
                      + (f" draws {s.get('draws')} sprtRej {s.get('sprt_rejections')}/{s.get('models_verified')} eps {s.get('epsilon', 0):.3f} A {s.get('a', 0):.1f}" if s else ""))
    print(f"  {arm:<12}{seed} n {n_}  " + " | ".join(cells_))

# ---- HPatchesSeq cm08 failures by budget (runtime + fixed)
print("\n#### HPatchesSeq: cm08 / cm08-std no-model runs (runtime, pooled seeds) and fixed-draw no-model runs")
for arm in ("cm08", "cm08-std", "asprt", "wald", "wald-fast"):
    c = collections.Counter(); n = collections.Counter()
    for r in rt:
        if r["panel"] == "hpseq" and r["arm"] == arm:
            n[r["budget"]] += 1; c[r["budget"]] += r["status"] != "ok"
    print(f"  runtime {arm:<9}", " ".join(f"b{b}:{c[b]}/{n[b]}" for b in sorted(n)))
for arm in ("none", "cm08", "asprt", "wald", "wald-fast"):
    c = collections.Counter(); n = collections.Counter()
    for r in fx:
        if r["panel"] == "hpseq" and r["arm"] == arm:
            n[r["budget"]] += 1; c[r["budget"]] += r["status"] != "ok"
    print(f"  fixed   {arm:<9}", " ".join(f"b{b}:{c[b]}/{n[b]}" for b in sorted(n)))

# ---- low EPnP scenes
print("\n#### low EPnP: scenes solved (err <= 10) per arm and seed at b1000")
for panel in ("pnp-epnp-lmo", "pnp-epnp-ycbv"):
    by = collections.defaultdict(dict)
    for r in stage_rows["low"]:
        if r["panel"] == panel and r["budget"] == 1000:
            by[(r["arm"], r["seed"])][r["pair"]] = r["err"]
    print(panel, {f"{a}/{s}": sum(e is not None and e <= 10 for e in d.values()) for (a, s), d in sorted(by.items())})
