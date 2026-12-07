"""Render the PR figures from curves.csv using Python's standard library."""

import csv, math
from pathlib import Path
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root / "curves.csv").open()))
navy = "#152940"
gray = "#455970"
teal = "#00796f"
rust = "#bb4a15"
titles = {
    "E": ("E   ·   St Peter’s Square", "Pose mAA", "pairs", [5, 20]),
    "F": ("F   ·   St Peter’s Square", "Pose mAA", "pairs", [50, 150]),
    "PoseBench": ("AP3P   ·   PoseBench", "Position AUC", "queries", [25, 100, 250]),
    "EPOS": ("AP3P   ·   EPOS", "Pose mAA", "records", [25, 100, 250]),
    "Yorkminster": ("H   ·   Yorkminster", "Reprojection mAA", "records", [100, 1000]),
    "HPatchesSeq": ("H   ·   HPatches", "Reprojection mAA", "pairs", [100, 1000]),
}


def label(x, y, s, size=17, color=navy, weight=400, anchor="start", extra=""):
    out.append(
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" {extra}>{escape(str(s))}</text>'
    )


def line(x, y, u, v, color="#d9e1e9", width=1):
    out.append(
        f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" stroke="{color}" stroke-width="{width}"/>'
    )


def mark(x, y, auto):
    if auto:
        out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.1" fill="{teal}" stroke="white" stroke-width="0.9"/>'
        )
    else:
        out.append(
            f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="white" stroke="{rust}" stroke-width="2"/>'
        )


def chart(split, panel, left, top, zoom=False):
    data = [r for r in rows if r["split"] == split and r["panel"] == panel]
    if not data:
        if split == "held" and panel == "HPatchesSeq":
            return
        raise ValueError((split, panel))
    title, metric, unit, cuts = titles[panel]
    if zoom:
        title = "PoseBench   ·   Detail"
        metric = "Position AUC ≥ 0.74"
        data = [r for r in data if float(r["score"]) >= 0.74]
    label(left, top, title, 23, navy, 700)
    label(
        left, top + 26, f"{metric}   ·   {int(data[0]['records']):,} {unit}", 17, gray
    )
    x0, x1 = left + 55, left + 462
    y0, y1 = top + 50, top + 275
    xs = [float(r["us"]) for r in data]
    ys = [float(r["score"]) for r in data]
    a, b = math.log10(min(xs)), math.log10(max(xs))
    a, b = a - 0.055 * (b - a), b + 0.055 * (b - a)
    step = next(
        z
        for z in [0.005, 0.01, 0.02, 0.04, 0.05, 0.1, 0.15, 0.2, 0.25]
        if z >= (max(ys) - min(ys)) / 5
    )
    c, d = min(ys) - step * 0.35, max(ys) + step * 0.45
    X = lambda t: x0 + (math.log10(t) - a) / (b - a) * (x1 - x0)
    Y = lambda s: y1 - (s - c) / (d - c) * (y1 - y0)
    ticks = [
        k * 10**j
        for j in range(5)
        for k in (1, 2, 3, 5, 7)
        if a <= math.log10(k) + j <= b
    ]
    last = -100
    for t in ticks:
        x = X(t)
        if x - last < 51:
            continue
        last = x
        line(x, y0, x, y1, "#e9eef3")
        label(x, y1 + 23, t, 16, gray, anchor="middle")
    for k in range(math.ceil(c / step), math.floor(d / step) + 1):
        y = Y(k * step)
        line(x0, y, x1, y)
        label(x0 - 9, y + 5, f"{k * step:.2f}", 16, gray, anchor="end")
    line(x0, y1, x1, y1, "#8393a4")
    pts = [
        (X(float(r["us"])), Y(float(r["score"])), r["mode"] == "Auto", int(r["draws"]))
        for r in data
    ]
    segments = []
    for auto, color in [(False, rust), (True, teal)]:
        best = y1 + 1
        path = ""
        for x, y, m, n in sorted(pts):
            if m != auto or y >= best:
                continue
            if path:
                path += f"H{x:.1f}V{y:.1f}"
                segments.extend([(prev, best, x, best), (x, y, x, best)])
            else:
                path = f"M{x:.1f} {y:.1f}"
            prev, best = x, y
        segments.append((prev, best, x1, best))
        dash = 'stroke-dasharray="7 4"' if auto else ""
        out.append(
            f'<path d="{path}H{x1:.1f}" fill="none" stroke="{color}" stroke-width="2.6" {dash}/>'
        )
    for x, y, m, n in sorted(pts, key=lambda p: p[2]):
        mark(x, y, m)
    occupied = []
    for x, y, m, n in pts:
        if not m or n not in cuts:
            continue
        out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="none" stroke="{teal}" stroke-width="1.6"/>'
        )
        w = len(str(n)) * 5.4 + 5

        def cost(u, v):
            if u - w < x0 or u + w > x1 or v - 10 < y0 or v + 10 > y1:
                return 1e6
            score = math.hypot(u - x, v - y)
            score += sum(
                200 for i, j, *_ in pts if abs(i - u) < w + 6 and abs(j - v) < 17
            )
            score += sum(
                80
                for i, j, k, l in segments
                if u + w > i and u - w < k and v + 13 > j and v - 13 < l
            )
            score += sum(
                500
                for i, j, h in occupied
                if abs(i - u) < w + h + 3 and abs(j - v) < 25
            )
            return score

        u, v = min(
            (
                (x + i, y + j)
                for i in range(-80, 81, 5)
                for j in range(-60, 61, 5)
                if math.hypot(i, j) >= 29
            ),
            key=lambda p: cost(*p),
        )
        occupied.append((u, v, w))
        line(x + (u - x) * 0.25, y + (v - y) * 0.25, u, v, teal, 1.2)
        label(
            u,
            v + 6,
            n,
            18,
            teal,
            700,
            "middle",
            'stroke="white" stroke-width="5" paint-order="stroke"',
        )
        label(u, v + 6, n, 18, teal, 700, "middle")


for split, title in [
    ("held", "Validation records (reused for F recovery)"),
    ("dev", "Records used during development"),
]:
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="1200" viewBox="0 0 1040 1200">',
        f"<title>{title} | RANSAC refinement</title>",
        '<rect width="1040" height="1200" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]
    label(32, 43, title, 28, navy, 700)
    for x, auto, name in [(687, True, "Auto"), (842, False, "Full (default)")]:
        line(x, 35, x + 38, 35, teal if auto else rust, 3)
        mark(x + 19, 35, auto)
        label(x + 48, 42, name, 19, navy, 700)
    label(
        32,
        80,
        "Mean time per call in µs (log scale)  ·  Higher scores are better  ·  Each marker is a tested draw budget",
        19,
        gray,
    )
    label(
        32,
        109,
        "Steps show the best measured score within the time limit. Labels give the last draw budget in each Auto band.",
        18,
        gray,
    )
    for i, p in enumerate(titles):
        chart(split, p, 32 + 504 * (i % 2), 161 + 347 * (i // 2))
    if split == "held":
        chart(split, "PoseBench", 536, 855, zoom=True)
    label(520, 1180, "Mean time per call (µs, log scale)", 19, navy, 700, "middle")
    out.append("</g></svg>")
    (root / f"{split}.svg").write_text("\n".join(out) + "\n")
