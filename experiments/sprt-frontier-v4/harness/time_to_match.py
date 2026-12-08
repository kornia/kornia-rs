"""Time an arm needs to reach `none`'s seed-mean mAA at none's budget b (log-time interpolation along the
arm's seed-mean frontier, first crossing). ratio = t_arm / t_none(b); < 1 means the arm gets there faster.
'<=x' : the arm's first (cheapest) point already reaches the target, so the ratio is at most x.
'n/r' : the arm never reaches the target.
    python time_to_match.py [res/summary.json]"""
import json, math, sys
s = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "res/summary.json"))
ARMS = ["cm08", "asprt", "wald-fast", "wald", "cm08-std", "asprt-corr", "asprt-timed"]

def t_reach(pts, target):
    pts = sorted(pts, key=lambda p: p["budget"])
    if pts[0]["maa"] >= target:
        return pts[0]["ms"], True
    for a, b in zip(pts, pts[1:]):
        if a["maa"] < target <= b["maa"]:
            w = (target - a["maa"]) / (b["maa"] - a["maa"])
            return math.exp(math.log(a["ms"]) + w * (math.log(b["ms"]) - math.log(a["ms"]))), False
    return None, False

for stage in ("runtime_equal_time", "low_equal_time"):
    print(f"#### {stage}: t_arm / t_none to reach none's seed-mean mAA at none's budget b")
    budgets = (100, 1000) if stage.startswith("runtime") else (100, 1000, 10000)
    for panel, d in s[stage].items():
        base = {p["budget"]: p for p in d["arms"]["none"]["frontier"]}
        cells = []
        for b in budgets:
            if b not in base:
                continue
            tgt, tn = base[b]["maa"], base[b]["ms"]
            row = []
            for arm in ARMS:
                if arm not in d["arms"]:
                    continue
                t, first = t_reach(d["arms"][arm]["frontier"], tgt)
                row.append(f"{arm}:{'n/r' if t is None else ('<=' if first else '') + f'{t / tn:.2f}'}")
            cells.append(f"  b{b:<5} none {tgt:.4f} @ {tn:.3f} ms  " + "  ".join(row))
        print(panel); print("\n".join(cells))
    print()
