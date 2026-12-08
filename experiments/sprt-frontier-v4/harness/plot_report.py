"""Report-quality mAA-vs-time figures, in the imc2021-simple paper style.

    python plot_report.py [--summary res/summary.json] [--out report_figs]

Style follows imc2021-simple/examples/paper_pareto_style.py (PAPER_RC, CVPR text width 6.875 in,
drawn at printed size so point sizes are final): thin curves, markers carry the colour and are sized
by RANSAC budget, faint grid, no top/right spines, legend and a key row under the plot. Fonts are
one step larger than PAPER_RC. At most two panels per row, so each panel stays large.

Writes PDF + 300-dpi PNG:
  frontier_twoview   F, E, EVD, HPatchesSeq (2x2)          none / cm08 / asprt / wald-fast / wald
  frontier_pnp       LM-O, T-LESS, YCB-V x AP3P, EPnP (3x2)
  low_twoview        low-inlier F, E (1x2)
  low_pnp            low-inlier PnP (3x2)
  ablations_twoview  none / cm08 / cm08-std / asprt / asprt-corr / asprt-timed, seed 0 (paired)
  ablations_pnp

Colours: `none` (baseline) in near-black; the SPRT arms take the first three categorical slots of the
dataviz reference palette (validated all-pairs, light mode: CVD dE >= 12.6, normal-vision dE >= 23.0);
ablations share their parent's hue and differ by dash and marker. Each arm has its own marker shape
(two hues are below 3:1 contrast on white).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
WIDTH = 6.875  # CVPR \textwidth, as in imc2021-simple

INK, INK_2 = "#1a1a1a", "#555555"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

# arm -> (label, color, marker, dash, line width, zorder)
ARMS = {
    "none": ("No SPRT (baseline)", INK, "o", "-", 1.25, 6),
    "cm08": ("Chum–Matas 2008 SPRT", BLUE, "^", "-", 1.0, 5),
    "asprt": ("VSAC A-SPRT", ORANGE, "s", "-", 1.0, 4),
    "wald-fast": ("Wald SPRT, fast walk", AQUA, "D", "-", 1.0, 3),
    "wald": ("Wald SPRT (kornia today)", AQUA, "h", (0, (3.2, 1.8)), 1.0, 2),
    "cm08-std": ("CM08, standard stop", BLUE, "v", (0, (3.2, 1.8)), 1.0, 4),
    "asprt-corr": ("A-SPRT, corrected stop", ORANGE, "X", (0, (3.2, 1.8)), 1.0, 3),
    "asprt-timed": ("A-SPRT, measured $t_M$", ORANGE, "P", (0, (1.0, 1.4)), 1.0, 3),
}
MAIN = ("none", "cm08", "asprt", "wald-fast", "wald")
ABLATIONS = ("none", "cm08", "cm08-std", "asprt", "asprt-corr", "asprt-timed")

TITLES = {
    "f": ("Fundamental · St Peter's", 600), "e": ("Essential · St Peter's", 600),
    "evd": ("Homography · EVD", 8), "hpseq": ("Homography · HPatchesSeq", 145),
    "pnp-ap3p-lmo": ("AP3P · LM-O", 296), "pnp-ap3p-tless": ("AP3P · T-LESS", 865),
    "pnp-ap3p-ycbv": ("AP3P · YCB-V", 824), "pnp-epnp-lmo": ("EPnP · LM-O", 296),
    "pnp-epnp-tless": ("EPnP · T-LESS", 865), "pnp-epnp-ycbv": ("EPnP · YCB-V", 824),
}
LOW_N = {"f": 600, "e": 600, "pnp-ap3p-lmo": 31, "pnp-ap3p-tless": 204, "pnp-ap3p-ycbv": 44,
         "pnp-epnp-lmo": 31, "pnp-epnp-tless": 204, "pnp-epnp-ycbv": 44}
TWOVIEW = ("f", "e", "evd", "hpseq")
PNP = ("pnp-ap3p-lmo", "pnp-epnp-lmo", "pnp-ap3p-tless", "pnp-epnp-tless",
       "pnp-ap3p-ycbv", "pnp-epnp-ycbv")
KEY_BUDGETS = (10, 100, 1000, 10000)

# imc2021-simple PAPER_RC, fonts one step larger.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9.5,
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#333333", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.grid": True, "grid.alpha": .18, "grid.linewidth": .5, "grid.color": "#000000",
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": .5, "ytick.minor.width": .5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 5,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.handletextpad": .5,
    "legend.columnspacing": 1.4, "legend.labelspacing": .3,
    "savefig.dpi": 300, "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
})


def marker_size(budget):
    """Marker diameter (pt), one step per decade of RANSAC budget: 10 -> 2.8, 10000 -> 6.4."""
    return 2.8 + 1.2 * math.log10(max(budget, 10) / 10)


def seed_frontiers(stage_dir, seed=0):
    """Frontiers built from one seed only (paired arms, like-for-like), in summary.json's shape."""
    sys.path.insert(0, str(HERE))
    import analyze as A  # noqa: E402
    rows, _ = A.load_stage("runtime", stage_dir, False)
    fr = A.frontiers(A.cells([r for r in rows if r["seed"] == seed]))
    et = {}
    for (panel, arm), pts in fr.items():
        et.setdefault(panel, {"arms": {}})["arms"][arm] = {"frontier": pts}
    return et


def draw_arm(ax, frontier, arm, band):
    _, color, marker, dash, lw, z = ARMS[arm]
    pts = sorted(frontier, key=lambda p: p["budget"])
    xs, ys = [p["ms"] for p in pts], [p["maa"] for p in pts]
    if band and arm == "none" and max(p["seeds"] for p in pts) > 1:
        ax.fill_between(xs, [p["maa_min"] for p in pts], [p["maa_max"] for p in pts],
                        color=color, alpha=.11, lw=0, zorder=1)
    ax.plot(xs, ys, color=color, lw=lw, ls=dash, alpha=.85, solid_capstyle="round",
            dash_capstyle="round", zorder=z)
    for p, x, y in zip(pts, xs, ys):
        ax.plot([x], [y], ls="none", marker=marker, ms=marker_size(p["budget"]), mfc=color,
                mec="white", mew=.5, zorder=z + .5)


def style_axis(ax):
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    subs = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0) if hi / lo < 8 else (1.0, 2.0, 5.0)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4, steps=[1, 2, 5, 10]))
    ticks = ax.get_yticks()
    step = ticks[1] - ticks[0] if len(ticks) > 1 else .1
    digits = 3 if step < .0095 else 2
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _, d=digits: f"{y:.{d}f}"))
    ax.set_axisbelow(True)


def legends(fig, arms, band, y_top):
    """Arm legend, then a key row (budget marker sizes, seed band), as in imc2021."""
    arm_handles = [Line2D([], [], color=ARMS[a][1], lw=ARMS[a][4] + .2, ls=ARMS[a][3],
                          marker=ARMS[a][2], ms=5, mfc=ARMS[a][1], mec="white", mew=.5,
                          label=ARMS[a][0]) for a in arms]
    ncol = 2 if len(arm_handles) <= 4 else 3
    leg = fig.legend(handles=arm_handles, loc="upper center", bbox_to_anchor=(.5, y_top), ncol=ncol)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    key = [Line2D([], [], ls="none", marker="o", ms=marker_size(b), mfc="#9a9a9a", mec="white",
                  mew=.5, label=f"{b:,}") for b in KEY_BUDGETS]
    if band:
        key.append(Patch(facecolor=INK, alpha=.15, lw=0, label="baseline, 3-seed min–max"))
    fig.legend(handles=key, loc="upper center", ncol=len(key), fontsize=8.5,
               bbox_to_anchor=(.5, bb.y0 - .004), handlelength=1.0, columnspacing=1.3,
               title="marker size = RANSAC budget (draws)", title_fontsize=8.5)


def figure(et, panels, arms, out, rows, cols, height, n_of, band=True, note=None):
    panels = [p for p in panels if p in et]
    legend_in = 1.1  # inches under the panels for the two-row legend + key
    if note:
        legend_in += .2
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, height), squeeze=False)
    for i, (ax, panel) in enumerate(zip(axes.ravel(), panels)):
        for arm in arms:
            a = et[panel]["arms"].get(arm)
            if a and a["frontier"]:
                draw_arm(ax, a["frontier"], arm, band)
        style_axis(ax)
        title, n = TITLES[panel][0], n_of(panel)
        t = ax.set_title(title, loc="left")
        ax.annotate(f"  n = {n}", xy=(1, 0), xycoords=t, ha="left", va="bottom",
                    fontsize=9, color=INK_2, fontweight="normal")
        r, c = divmod(i, cols)
        if c == 0:
            ax.set_ylabel("mAA")
        if r == rows - 1:
            ax.set_xlabel("Median time per call (ms, log)")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    bottom = legend_in / height
    fig.tight_layout(rect=(0, bottom, 1, 1), h_pad=1.4, w_pad=1.6)
    legends(fig, arms, band, bottom - .002)
    if note:
        fig.text(.5, .006, note, ha="center", va="bottom", fontsize=8.5, color=INK_2, style="italic")
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"))
    plt.close(fig)
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=HERE / "res" / "summary.json")
    ap.add_argument("--out", type=Path, default=HERE / "report_figs")
    args = ap.parse_args()
    s = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    rt, low = s["runtime_equal_time"], s["low_equal_time"]
    full_n = lambda p: TITLES[p][1]  # noqa: E731
    low_n = lambda p: LOW_N[p]  # noqa: E731
    figure(rt, TWOVIEW, MAIN, args.out / "frontier_twoview", 2, 2, 6.4, full_n)
    figure(rt, PNP, MAIN, args.out / "frontier_pnp", 3, 2, 8.6, full_n)
    figure(low, ("f", "e"), MAIN, args.out / "low_twoview", 1, 2, 3.7, low_n)
    figure(low, PNP, MAIN, args.out / "low_pnp", 3, 2, 8.6, low_n)
    s0 = seed_frontiers(args.summary.parent / "runtime")
    note = "All arms seed 0, so the SPRT arms share the baseline's minimal samples (paired)."
    figure(s0, TWOVIEW, ABLATIONS, args.out / "ablations_twoview", 2, 2, 6.8, full_n,
           band=False, note=note)
    figure(s0, PNP, ABLATIONS, args.out / "ablations_pnp", 3, 2, 9.0, full_n,
           band=False, note=note)


if __name__ == "__main__":
    main()
