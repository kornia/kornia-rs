"""compare_replay.py JSONL LABEL_A LABEL_B [...]: per-kind identical/total of fingerprints
across the given labels (first row per label+case; rows beyond the first are ignored)."""
import json, sys, collections
recs = [json.loads(l) for l in open(sys.argv[1])]
labels = sys.argv[2:]
fps = collections.defaultdict(dict); parts = {}
for r in recs:
    k = (r["kind"], r["case"])
    if r["label"] in labels and r["label"] not in fps[k]:
        fps[k][r["label"]] = r["fp"]; parts[(k, r["label"])] = r.get("parts")
bykind = collections.defaultdict(list)
for k in fps: bykind[k[0]].append(k)
bad = []
print(f"{'kind':<5} {'identical/total':>16}   labels={labels}")
for kind in ["h","f8","f7","e","ap3p","epnp"]:
    keys = bykind.get(kind, [])
    ok = [k for k in keys if all(l in fps[k] for l in labels) and len({fps[k][l] for l in labels}) == 1]
    print(f"{kind:<5} {len(ok):>7}/{len(keys):<8}")
    bad += [k for k in keys if k not in ok]
for k in bad[:3]:
    print("DIFF", k, {l: fps[k].get(l) for l in labels}, {l: parts.get((k, l)) for l in labels})
sys.exit(1 if bad else 0)
