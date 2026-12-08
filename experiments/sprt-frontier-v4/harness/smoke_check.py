"""Smoke checks per (panel, arm): counts, median time at each budget, points per
verified model, warmup_done fraction, and the brief's pass/fail checks.

    python smoke_check.py res/smoke/*.jsonl
"""
import collections
import json
import sys

import numpy as np

FINITE = ("models_verified", "points_evaluated", "epsilon", "delta", "m_s", "t_m", "draws")
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
cells = collections.defaultdict(list)
for r in rows:
    cells[(r["panel"], r["arm"])].append(r)
panels = list(dict.fromkeys(r["panel"] for r in rows))
arms = list(dict.fromkeys(r["arm"] for r in rows))
print(f"{'panel':<15}{'arm':<12}{'rows':>5}{'fail':>5}{'rej':>4}{'t@100ms':>9}{'t@1000ms':>10}"
      f"{'pts@100':>8}{'pts@1000':>9}{'N/4':>7}{'warm@100':>9}{'warm@1000':>10}  checks")
problems = []
for panel in panels:
    for arm in arms:
        rs = cells.get((panel, arm), [])
        if not rs:
            continue
        failed = sum(r["status"] == "failed" for r in rs)
        rej = sum(r["status"] == "rejected" for r in rs)
        t = {b: 1e3 * np.median([r["time_s"] for r in rs if r["budget"] == b] or [np.nan])
             for b in (100, 1000)}
        st = [r["stats"] for r in rs if r["stats"]]
        def pts_per_model(budget):
            ss = [r["stats"] for r in rs if r["stats"] and r["budget"] == budget]
            mv = sum(s["models_verified"] for s in ss)
            return sum(s["points_evaluated"] for s in ss) / mv if mv else float("nan")
        ppm, ppm1k = pts_per_model(100), pts_per_model(1000)
        n4 = np.mean([r["n"] for r in rs]) / 4
        warm = {b: (np.mean([bool(r["stats"]["warmup_done"]) for r in rs
                              if r["budget"] == b and r["stats"]] or [np.nan]))
                for b in (100, 1000)}
        checks = []
        if arm == "none":
            if st:
                checks.append("none-has-stats")
        elif arm == "wald":
            if st:
                checks.append("wald-has-stats(unexpected)")  # legacy verifier: no draft stats
        else:
            if not st:
                checks.append("no-stats")
            for s in st:
                if not all(isinstance(s[k], (int, float)) and np.isfinite(s[k]) for k in FINITE):
                    checks.append("nonfinite-stats")
                    break
            if arm in ("cm08", "asprt") and panel in ("f", "hpseq", "evd") and not ppm1k < n4:
                checks.append("pts@1000>=N/4")
            if arm == "asprt" and not (warm[1000] >= 0.95):
                checks.append("warmup@1000<0.95")
        problems += [(panel, arm, c) for c in checks]
        print(f"{panel:<15}{arm:<12}{len(rs):>5}{failed:>5}{rej:>4}{t[100]:>9.3f}{t[1000]:>10.3f}"
              f"{ppm:>8.1f}{ppm1k:>9.1f}{n4:>7.0f}{warm[100]:>9.2f}{warm[1000]:>10.2f}  {','.join(checks) or 'ok'}")
print("\nproblems:", problems or "none")
