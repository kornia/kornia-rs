"""v1 / v2 / v3 / v4 comparison of the key metrics (read-only; reads res-v1, res-v2, res-v3, res summary.json and fixed rows).
wald-fast exists only in v4; missing arm/version cells print "n/a".

    python sanity_11b/compare_versions_v4.py > ../logs/task11b-v4-compare.txt
"""
import collections, json, sys
from pathlib import Path
import numpy as np
E = Path("/home/ducha/experiment-runs/kornia-rs-sprt-20261208")
sys.path.insert(0, str(E / "frontier"))
import analyze as A  # noqa: E402
V = {"v1": E / "frontier/res-v1", "v2": E / "frontier/res-v2", "v3": E / "frontier/res-v3", "v4": E / "frontier/res"}
S = {v: json.loads((d / "summary.json").read_text()) for v, d in V.items()}
ARMS = A.ARM_ORDER[1:]
print("provenance:", {v: s["provenance"]["runtime"] for v, s in S.items()})

print("\n## equal-time delta vs none (seed means), t100 / t1000, per version")
for p in A.PANELS:
    for arm in ARMS:
        cells = []
        for v, s in S.items():
            d = s["runtime_equal_time"][p]
            if arm not in d["arms"]:
                cells.append(f"{v} n/a"); continue
            n = d["arms"]["none"]["maa_at"]; a = d["arms"][arm]["maa_at"]
            f = lambda k: "slower" if a[k] is None else f"{a[k]-n[k]:+.4f}"
            cells.append(f"{v} {f('t_none_b100')}/{f('t_none_b1000')}")
        print(f"{p:<16}{arm:<12}" + "   ".join(cells))

print("\n## wald (decisions bit-identical across versions?) and none: equal-budget mAA identical? max |delta change| of wald equal-time deltas")
mx = []
for p in A.PANELS:
    for arm in ("none", "wald"):
        fr = {v: {q["budget"]: q for q in s["runtime_equal_time"][p]["arms"][arm]["frontier"]} for v, s in S.items()}
        same = all(abs(fr["v1"][b]["maa"] - fr[v][b]["maa"]) < 1e-12 for v in ("v2", "v3", "v4") for b in fr["v1"])
        tr = [fr[v][1000]["ms"] / fr["v1"][1000]["ms"] for v in ("v2", "v3", "v4")]
        print(f"  {p:<16}{arm:<6} mAA identical at every budget: {same}; b1000 time v2/v1 {tr[0]:.2f} v3/v1 {tr[1]:.2f} v4/v1 {tr[2]:.2f}")
    for k in ("t_none_b100", "t_none_b1000"):
        ds = []
        for v, s in S.items():
            d = s["runtime_equal_time"][p]
            w = d["arms"]["wald"]["maa_at"][k]; n = d["arms"]["none"]["maa_at"][k]
            if w is not None:
                ds.append(w - n)
        if len(ds) == 4:
            mx.append((max(ds) - min(ds), p, k))
mx.sort(reverse=True)
print("  wald equal-time delta max-min over v1..v4 (timing noise only): top", [(round(a, 4), p, k) for a, p, k in mx[:6]],
      "median", round(float(np.median([a for a, _, _ in mx])), 4))

print("\n## equal-budget (runtime) time ratio arm/none at b1000 (seed means), per version")
for p in A.PANELS:
    out = []
    for arm in ARMS:
        r = []
        for v, s in S.items():
            fr = s["runtime_equal_time"][p]["arms"]
            if arm not in fr:
                r.append("n/a"); continue
            nb = {q["budget"]: q for q in fr["none"]["frontier"]}; ab = {q["budget"]: q for q in fr[arm]["frontier"]}
            r.append(f"{ab[1000]['ms']/nb[1000]['ms']:.2f}")
        out.append(f"{arm}:" + "/".join(r))
    print(f"{p:<16}" + "  ".join(out))

print("\n## fixed draws: mAA diff vs none (10/100/1000) and median time ratio at 1000, per version")
for p in A.PANELS:
    for arm in ("wald", "cm08", "asprt", "wald-fast"):
        cells = []
        for v, s in S.items():
            if arm not in s["fixed"][p]:
                cells.append(f"{v} n/a"); continue
            d = s["fixed"][p][arm]["diff_vs_none"]
            cells.append(f"{v} " + "/".join(f"{d[b]:+.4f}" for b in ("10", "100", "1000")))
        print(f"{p:<16}{arm:<7}" + "   ".join(cells))
tm = collections.defaultdict(list)
for v, d in V.items():
    for f in (d / "fixed").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["budget"] == 1000:
                tm[(v, r["panel"], r["arm"])].append(r["time_s"])
def _tr(v, p, a):
    return f"{np.median(tm[(v, p, a)]) / np.median(tm[(v, p, 'none')]):.2f}" if tm.get((v, p, a)) else "n/a"
print("time ratio arm/none at 1000 fixed draws (wald/cm08/asprt/wald-fast), per version:")
for p in A.PANELS:
    print(f"  {p:<16}" + "   ".join(f"{v} " + "/".join(_tr(v, p, a) for a in ("wald", "cm08", "asprt", "wald-fast")) for v in V))
print("none median ms per call at 1000 fixed draws per version, and v4 none / v3 none:")
for p in A.PANELS:
    ms = {v: 1e3 * np.median(tm[(v, p, "none")]) for v in V}
    print(f"  {p:<16}" + " ".join(f"{v} {ms[v]:.3f}" for v in V) + f"   v4/v3 {ms['v4']/ms['v3']:.3f}")
print("absolute ms per call at 1000 fixed draws v3 -> v4 (v4/v3) for wald/cm08/asprt:")
for p in A.PANELS:
    print(f"  {p:<16}" + "  ".join(f"{a}: {1e3*np.median(tm[('v3', p, a)]):.3f}->{1e3*np.median(tm[('v4', p, a)]):.3f} ({np.median(tm[('v4', p, a)])/np.median(tm[('v3', p, a)]):.2f})" for a in ("wald", "cm08", "asprt")))

print("\n## low: equal-time delta vs none t100 / t1000 and best, per version (main arms)")
for p in S["v4"]["low_equal_time"]:
    for arm in ("cm08", "cm08-std", "asprt", "wald", "wald-fast"):
        cells = []
        for v, s in S.items():
            d = s["low_equal_time"][p]
            if arm not in d["arms"]:
                cells.append(f"{v} n/a"); continue
            n = d["arms"]["none"]["maa_at"]; a = d["arms"][arm]["maa_at"]
            f = lambda k: "slower" if a[k] is None else f"{a[k]-n[k]:+.4f}"
            cells.append(f"{v} {f('t_none_b100')}/{f('t_none_b1000')} best {d['arms'][arm]['best_maa']:.4f} (none {d['arms']['none']['best_maa']:.4f})")
        print(f"{p:<16}{arm:<9}" + "   ".join(cells))

print("\n## preset: mAA (time ratio to none) per version")
for p in A.PANELS:
    for v, s in S.items():
        d = s["preset"][p]; n = d["none"]
        print(f"  {p:<16}{v} none {n['maa']:.4f} {n['med_ms']:.3f}ms  " + "  ".join(
            f"{a}:{d[a]['maa']-n['maa']:+.4f}({d[a]['med_ms']/n['med_ms']:.2f}x,f{d[a]['failed']})" for a in ARMS if a in d))
