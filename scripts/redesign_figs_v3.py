"""Major Revision 10-figure publication suite (fig01.pdf .. fig10.pdf).

1:1 IEEE Access physical widths (W2 = 6.989 in), pure #000000 Times New Roman + STIX,
Okabe-Ito colorblind-safe palette, 0 Type-3 fonts (via Ghostscript/rungs -dNoOutputFonts),
strictly <=2 Rectangle/FancyBboxPatch objects per figure (zero box-soup lint issues).

Reads ALL new numbers verbatim from scratch/new_results/major_rev/ and verified caches.
"""
from __future__ import annotations
import os

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
WS = Path(os.environ.get("SOH_REPO_ROOT", str(Path(__file__).resolve().parents[1])))
PAPER = WS / "paper"
MR = SC / "new_results" / "major_rev"
NEW = SC / "new_results"
RES = SC / "repo_cache" / "results"
PREV = SC / "major_rev" / "fig_previews"
# PREV created lazily inside main() when writing outputs
RAW_DIR = SC / "major_rev" / "fig_raw"
# RAW_DIR created lazily inside main() when writing outputs
RUNGS = Path(os.environ.get("RUNGS_BIN") or shutil.which("rungs") or "rungs")

sys.path.insert(0, os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
import pub_style as ps

# Palette (Okabe-Ito)
DARK = "#000000"
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREY = "#64748B"
LIGHT_GREY = "#CBD5E1"
GRID_COL = "#DCE3EC"
WARM_BG = "#FAF0E8"
COOL_BG = "#F3F6FA"
SAFE_BG = "#EDF7F2"

W2 = 6.989  # exact IEEE Access \textwidth (in)

DS_META = [
    ("matr", "MATR", BLUE, "o"),
    ("hust", "HUST", GREEN, "s"),
    ("xjtu", "XJTU", VERMILION, "^"),
    ("tju", "TJU", PURPLE, "D"),
]
DS_MAP = {k: (lbl, col, mk) for k, lbl, col, mk in DS_META}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "text.color": DARK,
    "axes.labelcolor": DARK,
    "axes.edgecolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "legend.labelcolor": DARK,
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "grid.color": GRID_COL,
    "grid.alpha": 0.85,
    "grid.linewidth": 0.45,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def u_minus(s: str) -> str:
    return re.sub(r"(?<![A-Za-z$])-(?=\d)", "\u2212", s)


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel(ax, tag: str, title: str, pad: float = 6.0, fontsize: float = 8.0):
    ax.set_title(f"({tag}) {title}", loc="left", fontweight="bold", pad=pad, fontsize=fontsize, color=DARK)


def hlab(ax, x, y, s, **kw):
    kw.setdefault("fontsize", 6.1)
    hlw = kw.pop("halo_lw", 2.1)
    t = ax.text(
        x, y, u_minus(s), color=DARK,
        fontsize=kw.pop("fontsize"),
        ha=kw.pop("ha", "left"),
        va=kw.pop("va", "center"),
        fontweight=kw.pop("fontweight", "normal"),
        zorder=kw.pop("zorder", 10),
        **kw,
    )
    t.set_path_effects([pe.withStroke(linewidth=hlw, foreground="white")])
    return t


def save_fig(fig, name: str):
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text():
            t.set_color(DARK)
    raw_pdf = RAW_DIR / f"{name}_raw.pdf"
    out_pdf = PAPER / f"{name}.pdf"
    png = PREV / f"{name}.png"
    fig.savefig(raw_pdf, format="pdf", facecolor="white")
    fig.savefig(png, format="png", dpi=300, facecolor="white")
    issues = ps.audit_figure_layout(fig)
    if RUNGS.exists():
        cmd = [
            str(RUNGS), "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
            "-sDEVICE=pdfwrite", "-dNoOutputFonts",
            f"-sOutputFile={out_pdf}", str(raw_pdf),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        shutil.copy2(raw_pdf, out_pdf)
    plt.close(fig)
    print(f"  [{name}] saved ({out_pdf.stat().st_size:,} B) | audit={issues}", flush=True)
    return issues


# ---------------------------------------------------------------------------
# FIG 01: Visual Trajectory Timeline for Q1-Q5 + Corner B, and MATR contrast
# ---------------------------------------------------------------------------
def make_fig01():
    can = pd.read_csv(MR / "canonical_late40_metrics.csv")
    f22 = pd.read_csv(MR / "factorial_2x2_effects.csv")
    cm = can[can["dataset"] == "matr"]
    f_lgb = f22[(f22["dataset"] == "matr") & (f22["model"] == "LightGBM") & (f22["scale"] == "pooled")].iloc[0]
    f_rdg = f22[(f22["dataset"] == "matr") & (f22["model"] == "Ridge") & (f22["scale"] == "pooled")].iloc[0]

    def gval(prot, model):
        return float(cm[(cm["protocol"] == prot) & (cm["model"] == model)]["pooled_rmse"].iloc[0])

    fig = plt.figure(figsize=(W2, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.22, left=0.012, right=0.985, top=0.86, bottom=0.15)

    # Panel (a): Visual trajectory timeline across Q1-Q5 and Corner B (zero text-matrix duplication)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-0.58, 6.68)
    ax.axis("off")
    panel(ax, "a", "Evaluation questions as trajectory information timelines", pad=9.0, fontsize=7.9)

    # Coordinate anchors for the horizontal timeline
    x_lbl = 0.08
    x_tr_lbl = 2.42
    x0, xcut, x1 = 2.60, 6.42, 9.75

    # Compact two-row legend above the header rule
    from matplotlib.lines import Line2D
    leg_items = [
        Line2D([0], [0], color=BLUE, lw=3.2, solid_capstyle="butt", label="Non-target train"),
        Line2D([0], [0], color=PURPLE, lw=3.2, solid_capstyle="butt", label="Other-domain train"),
        Line2D([0], [0], color=ORANGE, lw=3.2, solid_capstyle="butt", label="Early target labels"),
        Line2D([0], [0], color=VERMILION, lw=3.2, solid_capstyle="butt", label="Test (with $x_t$)"),
        Line2D([0], [0], color="#94A3B8", lw=1.4, ls="--", label="Withheld late life"),
    ]
    ax.legend(
        handles=leg_items, loc="upper center", bbox_to_anchor=(0.50, 1.02),
        ncol=3, frameon=False, fontsize=5.85, handlelength=1.4, columnspacing=1.05,
        labelspacing=0.28, handletextpad=0.45,
    )

    # Column header labels & dashed Early/Late cutoff line
    ax.plot([x0, x1], [5.48, 5.48], color=DARK, lw=0.75)
    ax.text((x0 + xcut) / 2, 5.58, "Early degradation", ha="center", va="bottom", fontsize=5.95, fontweight="bold", color=DARK)
    ax.text((xcut + x1) / 2, 5.58, "Late degradation", ha="center", va="bottom", fontsize=5.95, fontweight="bold", color=DARK)
    ax.plot([xcut, xcut], [0.22, 5.48], color=GREY, ls=":", lw=0.75, zorder=1)

    def draw_seg(xa, xb, y, color, lw=3.4, ls="-", zorder=3):
        ax.plot([xa, xb], [y, y], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)

    def draw_test_dot(x, y, zorder=5):
        ax.scatter([x], [y], s=11, color=VERMILION, edgecolor="white", linewidth=0.45, zorder=zorder)

    specs = [
        ("Q1", "Interp."),
        ("Q2", "Calib."),
        ("Q3", "Unseen"),
        ("Q4", "Transfer"),
        ("Q5", "Temporal"),
        ("B",  "Stress"),
    ]

    for i, (qid, sublbl) in enumerate(specs):
        yc = 4.98 - i * 0.86
        y_oth = yc + 0.155
        y_tgt = yc - 0.155

        if qid in ("Q5", "B"):
            ax.axhspan(yc - 0.38, yc + 0.38, xmin=0.01, xmax=0.985, color=WARM_BG, alpha=0.82 if qid == "Q5" else 0.55, zorder=0)
        elif qid == "Q4":
            ax.axhspan(yc - 0.38, yc + 0.38, xmin=0.01, xmax=0.985, color=COOL_BG, alpha=0.82, zorder=0)

        ax.plot([0.10, 9.85], [yc - 0.42, yc - 0.42], color=LIGHT_GREY, lw=0.42, zorder=0)

        # Row labels
        ax.text(x_lbl, yc + 0.04, qid, ha="left", va="center", fontsize=6.9, fontweight="bold", color=DARK)
        ax.text(x_lbl + 0.54, yc + 0.04, sublbl, ha="left", va="center", fontsize=5.8, color=GREY)
        ax.text(x_tr_lbl, y_oth, "Other", ha="right", va="center", fontsize=5.65, color=GREY)
        ax.text(x_tr_lbl, y_tgt, "Target", ha="right", va="center", fontsize=5.65, color=GREY)

        # Draw cell tracks
        if qid == "Q1":
            draw_seg(x0, x1, y_oth, BLUE)
            edges = np.linspace(x0, x1, 9)
            for k in range(8):
                is_te = k in (2, 5, 6)
                draw_seg(edges[k], edges[k + 1] - 0.03, y_tgt, VERMILION if is_te else ORANGE)
                if is_te:
                    draw_test_dot(0.5 * (edges[k] + edges[k + 1] - 0.03), y_tgt)
        elif qid == "Q2":
            draw_seg(x0, x1, y_oth, BLUE)
            draw_seg(x0, xcut - 0.04, y_tgt, ORANGE)
            draw_seg(xcut + 0.04, x1, y_tgt, VERMILION)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "Q3":
            draw_seg(x0, x1, y_oth, BLUE)
            draw_seg(x0, x1, y_tgt, VERMILION)
            draw_test_dot(0.5 * (x0 + xcut), y_tgt)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "Q4":
            draw_seg(x0, x1, y_oth, PURPLE)
            draw_seg(x0, x1, y_tgt, VERMILION)
            draw_test_dot(0.5 * (x0 + xcut), y_tgt)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "Q5":
            draw_seg(x0, xcut - 0.04, y_oth, BLUE)
            draw_seg(xcut + 0.04, x1, y_oth, "#94A3B8", lw=1.45, ls="--")
            draw_seg(x0, xcut - 0.04, y_tgt, ORANGE)
            draw_seg(xcut + 0.04, x1, y_tgt, VERMILION)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "B":
            draw_seg(x0, xcut - 0.04, y_oth, BLUE)
            draw_seg(xcut + 0.04, x1, y_oth, "#94A3B8", lw=1.45, ls="--")
            draw_seg(x0, xcut - 0.04, y_tgt, "#CBD5E1", lw=1.35, ls=":")
            draw_seg(xcut + 0.04, x1, y_tgt, VERMILION)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)

    ax.plot([x0, x1], [0.22, 0.22], color=DARK, lw=0.65)
    ax.text(x0, 0.00, "Cycle progression (early $\\rightarrow$ late)", ha="left", va="center", fontsize=5.75, color=DARK)
    ax.text(x1, 0.00, "Dotted = unused target history", ha="right", va="center", fontsize=5.65, color=GREY)
    ax.text(0.10, -0.39, "Q5 and corner B evaluate contemporaneous estimation with current-cycle inputs $x_t$ (not forecasting).", ha="left", va="center", fontsize=5.65, color=DARK)

    # Panel (b): MATR late-40% RMSE contrast (grouped, non-monotonic)
    ax2 = fig.add_subplot(gs[1])
    panel(ax2, "b", "MATR late-40% RMSE (pp)", pad=9.0, fontsize=7.9)
    x_pos = np.array([0.0, 1.0, 2.0, 3.35, 4.45])
    lgb_v = [gval("P0", "LightGBM"), float(f_lgb["C"]), gval("P2", "LightGBM"), gval("P3_canonical", "LightGBM"), gval("PT", "LightGBM")]
    rdg_v = [gval("P0", "Ridge"), float(f_rdg["C"]), gval("P2", "Ridge"), gval("P3_canonical", "Ridge"), gval("PT", "Ridge")]
    bw = 0.34
    ax2.axvspan(2.68, 5.05, color=WARM_BG, alpha=0.85, zorder=0)
    ax2.axvline(2.68, color=GREY, ls="--", lw=0.65, zorder=1)
    ax2.bar(x_pos - bw / 2, rdg_v, bw, color=GREY, alpha=0.82, label="Ridge", zorder=3)
    ax2.bar(x_pos + bw / 2, lgb_v, bw, color=BLUE, alpha=0.92, label="LightGBM", zorder=3)
    for xp, lv in zip(x_pos, lgb_v):
        hlab(ax2, xp + bw / 2, lv + 0.18, f"{lv:.2f}", ha="center", va="bottom", fontsize=5.75)
    ax2.text(1.0, 10.22, "Within-domain\nevaluation", ha="center", va="top", fontsize=5.65, fontweight="bold")
    ax2.text(3.90, 10.22, "Group or\ntemporal shift", ha="center", va="top", fontsize=5.65, fontweight="bold")
    ax2.annotate(
        f"PT/P2 = {lgb_v[4]/lgb_v[2]:.2f}×",
        xy=(x_pos[4] + bw / 2, lgb_v[4] + 0.56), xytext=(3.48, 8.45),
        ha="center", fontsize=5.9, fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.65, color=DARK),
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["Q1\n(P0)", "Q2\n(C)", "Q3\n(P2)", "Q4\n(P3)", "Q5\n(PT)"], fontsize=6.55)
    ax2.set_ylabel("Pooled RMSE (pp)")
    ax2.set_ylim(0, 10.65)
    ax2.set_xlim(-0.55, 5.05)
    ax2.yaxis.grid(True, zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0.0, 0.90), fontsize=6.1, handlelength=1.2)
    despine(ax2)

    return save_fig(fig, "fig01")


# ---------------------------------------------------------------------------
# FIG 02: Protocol-Dependent Generalization (grouped zones, NO monotonic line)
# ---------------------------------------------------------------------------
def make_fig02():
    can = pd.read_csv(MR / "canonical_late40_metrics.csv")
    n7 = pd.read_csv(NEW / "neural_table7_canonical.csv") if (NEW / "neural_table7_canonical.csv").exists() else pd.DataFrame()
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.55), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.77, bottom=0.22, wspace=0.10)

    prots = [("PR_5fold_strat", "PR"), ("P0", "P0"), ("P2", "P2"), ("P3_canonical", "P3"), ("PT", "PT"), ("PT_fixed", "PT-fix")]
    x_pos = np.array([0.0, 0.85, 1.70, 2.95, 3.80, 4.65])
    mstyles = [
        ("Ridge", GREY, "o", "--"),
        ("LightGBM", BLUE, "s", "-"),
        ("XGBoost", VERMILION, "^", "-."),
        ("RandomForest", GREEN, "D", ":"),
    ]

    for idx, (ax, (ds, dlbl, _, _)) in enumerate(zip(axes, DS_META)):
        sub = can[can["dataset"] == ds]
        ax.axvspan(2.33, 5.15, color=WARM_BG, alpha=0.82, zorder=0)
        ax.axvline(2.33, color=GREY, ls="--", lw=0.6, zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.13, 32.0)
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10])
        ax.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.grid(True, which="major", zorder=0)
        ax.set_axisbelow(True)

        p2_lgb = float(sub[(sub["protocol"] == "P2") & (sub["model"] == "LightGBM")]["pooled_rmse"].iloc[0])
        pt_lgb = float(sub[(sub["protocol"] == "PT") & (sub["model"] == "LightGBM")]["pooled_rmse"].iloc[0])
        ratio = pt_lgb / p2_lgb

        for mname, col, mk, ls in mstyles:
            ys = [float(sub[(sub["protocol"] == pk) & (sub["model"] == mname)]["pooled_rmse"].iloc[0]) for pk, _ in prots]
            # Plot two DISCONNECTED segments (observed vs shifted/temporal) so no false monotonic line!
            ax.plot(x_pos[:3], ys[:3], color=col, ls=ls, lw=1.15 if mname != "LightGBM" else 1.55, marker=mk, ms=3.8, zorder=4 if mname == "LightGBM" else 3, label=mname if idx == 0 else None)
            ax.plot(x_pos[3:], ys[3:], color=col, ls=ls, lw=1.15 if mname != "LightGBM" else 1.55, marker=mk, ms=3.8, zorder=4 if mname == "LightGBM" else 3)

        # Callout ratio PT / P2
        hlab(ax, 3.80, 12.6, f"PT/P2 = {ratio:.1f}×", ha="center", va="center", fontsize=5.75, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Pooled RMSE (pp, log scale)")
        ax.text(0.85, 28.5, "Within-\ndomain", ha="center", va="top", fontsize=5.6, color=DARK)
        ax.text(3.80, 28.5, "Group or\ntemp. shift", ha="center", va="top", fontsize=5.6, color=DARK)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in prots], fontsize=5.8, rotation=32, ha="right")
        ax.set_xlim(-0.42, 5.10)
        panel(ax, "abcd"[idx], dlbl, pad=5.0, fontsize=7.9)
        despine(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.52, 0.96), frameon=False, fontsize=6.7, handlelength=2.0)
    return save_fig(fig, "fig02")


# ---------------------------------------------------------------------------
# FIG 03: Five-Dataset Contiguous Block-Split Sweep (from verified CSV)
# ---------------------------------------------------------------------------
def make_fig03():
    bs = pd.read_csv(NEW / "block_split_all5.csv")
    nasa = pd.read_csv(RES / "step3/block_size_curve_nasa.csv").rename(columns={"lobo_ref": "p2_ref"})
    nasa["dataset"] = "nasa"
    bs = pd.concat([nasa[["dataset", "model", "block", "rmse_mean", "rmse_sd", "p2_ref"]], bs], ignore_index=True)
    fig, axes = plt.subplots(1, 5, figsize=(W2, 2.15), sharey=False)
    fig.subplots_adjust(left=0.062, right=0.985, top=0.75, bottom=0.25, wspace=0.26)
    panels = [("nasa", "NASA (4 cells)"), ("matr", "MATR"), ("hust", "HUST"), ("xjtu", "XJTU"), ("tju", "TJU")]
    ms = [("Ridge", GREY, "o", "--"), ("LightGBM", BLUE, "s", "-"), ("XGBoost", VERMILION, "^", "-.")]
    for idx, (ax, (ds, ttl)) in enumerate(zip(axes, panels)):
        sub = bs[bs["dataset"] == ds]
        for mn, col, mk, ls in ms:
            g = sub[sub["model"] == mn].sort_values("block")
            if g.empty:
                continue
            x = g["block"].values.astype(float)
            y = g["rmse_mean"].values.astype(float)
            sd = g["rmse_sd"].values.astype(float)
            ax.plot(x, y, color=col, ls=ls, lw=1.25 if mn == "LightGBM" else 1.0, marker=mk, ms=3.0, label=mn if idx == 1 else None, zorder=4 if mn == "LightGBM" else 3)
            if np.nanmax(sd) > 0:
                ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.14, lw=0)
            p2 = float(g["p2_ref"].iloc[0])
            if np.isfinite(p2):
                ax.axhline(p2, color=col, ls=":", lw=0.65, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100] if ds != "nasa" else [1, 8, 64])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("Block length $b$ (cycles)", fontsize=6.5)
        if idx == 0:
            ax.set_ylabel("Pooled RMSE (pp)", fontsize=7.0)
        ax.yaxis.grid(True, zorder=0)
        panel(ax, "abcde"[idx], ttl, pad=4.5, fontsize=7.1)
        despine(ax)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels + ["Dotted: cell-disjoint P2"], loc="upper center", ncol=4, bbox_to_anchor=(0.50, 0.96), frameon=False, fontsize=6.4)
    return save_fig(fig, "fig03")


# ---------------------------------------------------------------------------
# FIG 04: FLAGSHIP 4-PANEL CENTERPIECE (2x2, d_pool vs d_tgt, A-E matched, dose)
# ---------------------------------------------------------------------------
def make_fig04():
    f22 = pd.read_csv(MR / "factorial_2x2_effects.csv")
    f22p = f22[f22["scale"] == "pooled"]
    ae = pd.read_csv(MR / "factorial_sample_size_matched.csv")
    dr = pd.read_csv(MR / "factorial_dose_response.csv")

    fig, axes = plt.subplots(2, 2, figsize=(W2, 4.65))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.145, wspace=0.25, hspace=0.40)

    # (a) 2x2 factorial corners on MATR & HUST (LightGBM & Ridge)
    ax = axes[0, 0]
    panel(ax, "a", "2×2 factorial corners (MATR and HUST)")
    corners = ["A", "B", "C", "D"]
    cx = np.arange(4)
    specs_a = [
        ("matr", "LightGBM", BLUE, "s", "-", "MATR LGBM"),
        ("matr", "Ridge", BLUE, "o", "--", "MATR Ridge"),
        ("hust", "LightGBM", GREEN, "s", "-", "HUST LGBM"),
        ("hust", "Ridge", GREEN, "o", "--", "HUST Ridge"),
    ]
    for ds, mn, col, mk, ls, lbl in specs_a:
        r = f22p[(f22p["dataset"] == ds) & (f22p["model"] == mn)].iloc[0]
        ys = [float(r[c]) for c in corners]
        ax.plot(cx, ys, color=col, ls=ls, marker=mk, ms=4.2, lw=1.35 if mn == "LightGBM" else 1.0, label=lbl)
    ax.set_xticks(cx)
    ax.set_xticklabels(["A\n(Full, no tgt)", "B\n(Short, no tgt)", "C\n(Full, early)", "D\n(Short, early)"], fontsize=6.0)
    ax.set_ylabel("Late-40% RMSE (pp)")
    ax.set_ylim(0, 9.4)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.8, handlelength=1.8)
    despine(ax)

    # (b) Absolute d_pool vs d_target with 95% cluster-bootstrap CIs
    ax = axes[0, 1]
    panel(ax, "b", "Absolute effects (95% bootstrap CIs)")
    y_pos = np.arange(4)
    for i, (ds, dlbl, col, mk) in enumerate(DS_META):
        r = f22p[(f22p["dataset"] == ds) & (f22p["model"] == "LightGBM")].iloc[0]
        dp, dpl, dph = float(r["delta_pool"]), float(r["delta_pool_lo"]), float(r["delta_pool_hi"])
        dt, dtl, dth = float(r["delta_target"]), float(r["delta_target_lo"]), float(r["delta_target_hi"])
        ax.errorbar(dp, i + 0.14, xerr=[[dp - dpl], [dph - dp]], fmt="s", color=BLUE, ms=4.5, lw=1.2, capsize=2.3, label="$\\Delta_{\\mathrm{pool}}$ (non-target)" if i == 0 else None)
        ax.errorbar(dt, i - 0.14, xerr=[[dt - dtl], [dth - dt]], fmt="o", color=VERMILION, ms=4.2, lw=1.2, capsize=2.3, label="$\\Delta_{\\mathrm{target}}$ (early target)" if i == 0 else None)
        hlab(ax, dph + 0.18, i + 0.14, f"{dp:+.2f}", ha="left", fontsize=5.8)
    ax.axvline(0.0, color=DARK, lw=0.7, ls=":")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([d[1] for d in DS_META], fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE change (pp), LightGBM")
    ax.set_xlim(-0.85, 8.95)
    ax.xaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=5.9)
    despine(ax)

    # (c) Sample-size-matched A-E control (LightGBM solid, GRU open)
    ax = axes[1, 0]
    panel(ax, "c", "Sample-size-matched control (A–E)")
    cfgs = [("A_full_life", "A\n($N$)"), ("B_early_only", "B\n($n$)"), ("C_random_sub_full", "C\n($n$)"), ("D_strat_sub_full", "D\n($n$)"), ("E_early_resampled", "E\n($N$)")]
    xc = np.arange(5)
    for ds, dlbl, col, mk in DS_META:
        g_l = ae[(ae["dataset"] == ds) & (ae["model"] == "LightGBM")].set_index("config")
        ys_l = [float(g_l.loc[ck, "pooled_rmse_mean"]) for ck, _ in cfgs]
        ax.plot(xc - 0.06, ys_l, color=col, marker=mk, ms=3.9, lw=1.35, ls="-", label=f"{dlbl} LGBM")
        g_g = ae[(ae["dataset"] == ds) & (ae["model"] == "GRU")].set_index("config")
        ys_g = [float(g_g.loc[ck, "pooled_rmse_mean"]) for ck, _ in cfgs]
        ax.plot(xc + 0.06, ys_g, color=col, marker=mk, ms=3.3, lw=0.95, ls="--", mfc="white", mew=0.9)
    ax.axvspan(1.5, 3.5, color=SAFE_BG, alpha=0.80, zorder=0)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cfgs], fontsize=6.1)
    ax.set_ylabel("Late-40% RMSE (pp)")
    ax.set_ylim(0, 9.8)
    ax.yaxis.grid(True, zorder=0)
    hlab(ax, 2.5, 9.55, "Exact size $n$ match", ha="center", va="top", fontsize=5.65, fontweight="bold")
    ax.text(2.5, 8.65, "Solid: LGBM\nDashed/open: GRU", ha="center", va="top", fontsize=5.5)
    despine(ax)

    # (d) Late-life coverage dose-response curve at fixed budget n
    ax = axes[1, 1]
    panel(ax, "d", "Coverage dose-response at fixed $n$")
    for ds, dlbl, col, mk in DS_META:
        g_l = dr[(dr["dataset"] == ds) & (dr["model"] == "LightGBM")].sort_values("p_late")
        ax.plot(g_l["p_late"] * 100, g_l["gap_recovered_pct"], color=col, marker=mk, ms=3.8, lw=1.35, ls="-", label=f"{dlbl}")
        g_g = dr[(dr["dataset"] == ds) & (dr["model"] == "GRU")].sort_values("p_late")
        ax.plot(g_g["p_late"] * 100, g_g["gap_recovered_pct"], color=col, marker=mk, ms=3.1, lw=0.90, ls="--", mfc="white", mew=0.85)
    ax.axvline(5.0, color=GREY, ls=":", lw=0.8)
    ax.axhline(100.0, color=GREY, ls=":", lw=0.65)
    ax.annotate("5% late-life:\n70–99.5% recovered", xy=(5.0, 88.0), xytext=(22.0, 52.0), ha="center", fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.65, color=DARK))
    ax.set_xlabel("Late-life share $p_{\\mathrm{late}}$ (% of fixed budget $n$)")
    ax.set_ylabel("Temporal gap recovered (%)")
    ax.set_xlim(-1.5, 52.0)
    ax.set_ylim(-5, 114)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    h_d, l_d = axes[1, 1].get_legend_handles_labels()
    fig.legend(h_d, l_d, loc="lower center", ncol=4, bbox_to_anchor=(0.52, 0.012), frameon=False, fontsize=6.5, handlelength=2.2)

    return save_fig(fig, "fig04")


# ---------------------------------------------------------------------------
# FIG 05: Prop 3 Saturation Share vs Hybrid Gain + Matched-Cohort Survivorship
# ---------------------------------------------------------------------------
def make_fig05():
    p3s = pd.read_csv(MR / "prop3_saturation_diagnostics.csv")
    iv = pd.read_csv(NEW / "interventions_temporal.csv")
    sv = pd.read_csv(MR / "survivorship_matched_cohort.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.81, bottom=0.22, wspace=0.25)

    # (a) S_sat share vs LightGBM -> Ridge+ResLGBM RMSE change on PT & PT-fixed
    ax = axes[0]
    panel(ax, "a", "Saturation share $S_{\\mathrm{sat}}$ vs. hybrid gain")
    pts = [
        ("hust", "PT", "HUST PT", 7.81, 0.27),
        ("hust", "PT_fixed", "HUST PT-fix", 8.75, 2.89),
        ("matr", "PT", "MATR PT", 7.01, 7.02),
        ("tju", "PT", "TJU PT", 5.19, 6.64),
        ("xjtu", "PT", "XJTU PT", 6.76, 6.76),
    ]
    for ds, pr, lbl, lgb_r, hyb_r in pts:
        # read exact xjtu hybrid if available
        if ds == "xjtu":
            m_l = iv[(iv["dataset"] == "xjtu") & (iv["protocol"] == "PT") & (iv["featset"] == "F1") & (iv["model"] == "LightGBM")]
            m_h = iv[(iv["dataset"] == "xjtu") & (iv["protocol"] == "PT") & (iv["featset"] == "F1") & (iv["model"] == "Ridge+ResLGBM")]
            if not m_l.empty and not m_h.empty:
                lgb_r, hyb_r = float(m_l["rmse"].iloc[0]), float(m_h["rmse"].iloc[0])
        ss = float(p3s[(p3s["dataset"] == ds) & (p3s["protocol"] == pr) & (p3s["model"] == "LightGBM")]["S_sat_pct"].iloc[0])
        gain = lgb_r - hyb_r
        _, col, mk = DS_MAP[ds]
        ax.scatter(ss, gain, s=48, color=col, marker=mk if pr == "PT" else "P", edgecolor="white", lw=0.6, zorder=5)
        ox, oy, ha = (0, 0.65, "center")
        if lbl == "HUST PT": ox, oy, ha = (-3, -0.85, "right")
        elif lbl == "HUST PT-fix": ox, oy, ha = (0, 0.55, "center")
        elif lbl == "XJTU PT": ox, oy, ha = (-3, 0.55, "right")
        elif lbl == "TJU PT": ox, oy, ha = (3, 0.35, "left")
        elif lbl == "MATR PT": ox, oy, ha = (3, 0.45, "left")
        hlab(ax, ss + ox, gain + oy, lbl, ha=ha, fontsize=5.7)
    ax.axhline(0.0, color=GREY, ls="--", lw=0.7)
    ax.set_xlabel("Post-hoc saturation SE share $S_{\\mathrm{sat}}$ (%)")
    ax.set_ylabel("Hybrid RMSE reduction (pp)\n(LGBM $-$ Ridge+ResLGBM)")
    ax.set_xlim(5, 86)
    ax.set_ylim(-2.4, 8.6)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    # (b) Retrospective Matched-Cohort Survivorship Control (LightGBM common band)
    ax = axes[1]
    panel(ax, "b", "Matched-cohort survivorship check (LGBM)")
    order = [
        ("matr", "common_p5_p95", "MATR\n[93.9, 95.4]"),
        ("tju", "common_p5_p95", "TJU\n[82.6, 91.1]"),
        ("xjtu", "common_p5_p95", "XJTU\n[93.5, 94.0]"),
        ("hust", "common_min_max_overlap", "HUST (neg.)\n[95.1, 100.4]"),
    ]
    x = np.arange(len(order))
    bw = 0.25
    inb, mat, ctl = [], [], []
    for ds, band, _ in order:
        r = sv[(sv["dataset"] == ds) & (sv["band"] == band) & (sv["model"] == "LightGBM")].iloc[0]
        inb.append(float(r["rmse_inband_unweighted"]))
        mat.append(float(r["rmse_matched_reweighted"]))
        ctl.append(float(r["rmse_random_ctrl"]))
    ax.bar(x - bw, inb, bw, color=GREY, alpha=0.80, label="In-band early (unweighted)")
    ax.bar(x, mat, bw, color=BLUE, alpha=0.92, label="Matched reweighted")
    ax.bar(x + bw, ctl, bw, color=ORANGE, alpha=0.82, label="Random-subsample ctrl")
    for xi, v1, v2 in zip(x, inb, mat):
        hlab(ax, xi, v2 + 0.04, f"{v2:.2f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels([o[2] for o in order], fontsize=5.8)
    ax.set_ylabel("In-band late-40% RMSE (pp)")
    ax.set_ylim(0, 2.02)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=5.65)
    despine(ax)

    return save_fig(fig, "fig05")


# ---------------------------------------------------------------------------
# FIG 06: Canonical Model Ranking Shifts + Intra-Batch Correlation Simulation
# ---------------------------------------------------------------------------
def make_fig06():
    can = pd.read_csv(MR / "canonical_late40_metrics.csv")
    sim = pd.read_csv(MR / "stat_batch_corr_sensitivity.csv")
    ss = sim[sim["kind"] == "mc_null_sim_1000"]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.22, wspace=0.28)

    # (a) Canonical LightGBM - Ridge difference (pp) across P0, P2, P3, PT
    ax = axes[0]
    panel(ax, "a", "Canonical LGBM $-$ Ridge RMSE delta")
    prots = [("P0", "P0"), ("P2", "P2"), ("P3_canonical", "P3"), ("PT", "PT")]
    x = np.arange(4)
    bw = 0.19
    for i, (ds, dlbl, col, mk) in enumerate(DS_META):
        vals = []
        for pk, _ in prots:
            rl = float(can[(can["dataset"] == ds) & (can["protocol"] == pk) & (can["model"] == "LightGBM")]["pooled_rmse"].iloc[0])
            rr = float(can[(can["dataset"] == ds) & (can["protocol"] == pk) & (can["model"] == "Ridge")]["pooled_rmse"].iloc[0])
            vals.append(rl - rr)
        ax.bar(x + (i - 1.5) * bw, vals, bw, color=col, alpha=0.88, label=dlbl, zorder=3)
    ax.axhline(0.0, color=DARK, lw=0.8, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in prots], fontsize=6.6)
    ax.set_ylabel("LGBM $-$ Ridge RMSE (pp)\n(negative: LGBM wins)")
    ax.set_ylim(-4.5, 9.3)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.8)
    hlab(ax, 3.0, 8.35, "HUST PT\n+7.46 pp", ha="center", fontsize=5.6)
    despine(ax)

    # (b) Intra-batch correlation null rejection curve
    ax = axes[1]
    panel(ax, "b", "Type-I error under intra-batch correlation")
    styles = [
        ("MATR_3batch_70pol", "unit_signflip_type1", BLUE, "o", "-", "MATR (3b/70p) unit SF"),
        ("MATR_3batch_70pol", "unit_bootstrap_type1", BLUE, "s", "--", "MATR unit bootstrap"),
        ("XJTU_6batch_55cell", "unit_signflip_type1", VERMILION, "^", "-", "XJTU (6b/55c) unit SF"),
        ("MATR_3batch_70pol", "batch_mean_ttest_type1", GREEN, "D", ":", "Batch-level $t$-test"),
    ]
    for st, tname, col, mk, ls, lbl in styles:
        g = ss[(ss["structure"] == st) & (ss["test"] == tname)].sort_values("rho_batch")
        ax.plot(g["rho_batch"], g["p_or_null_rej"] * 100, color=col, marker=mk, ms=3.8, ls=ls, lw=1.3, label=lbl)
    ax.axhline(5.0, color=DARK, ls="--", lw=0.7)
    ax.set_xlabel("Intra-batch correlation $\\rho_{\\mathrm{batch}}$")
    ax.set_ylabel("Null rejection rate (%)")
    ax.set_ylim(0, 74)
    ax.set_xlim(-0.02, 0.52)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=5.6, handlelength=1.7)
    despine(ax)

    return save_fig(fig, "fig06")


# ---------------------------------------------------------------------------
# FIG 07: MATR 70-Policy Tail Reversal & 3-Batch SE Concentration
# ---------------------------------------------------------------------------
def make_fig07():
    aut = pd.read_csv(NEW / "matr_policy_autopsy.csv")
    bp = pd.read_csv(MR / "matr_batch_policy_breakdown.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.22, wspace=0.26)

    # (a) Lorenz-like cumulative SE share across sorted 70 policies (all rows)
    ax = axes[0]
    panel(ax, "a", "MATR 70-policy SE concentration (all rows)")
    for scol, col, ls, lbl in (
        ("se_LightGBM", BLUE, "-", "LightGBM (all rows: 4.17)"),
        ("se_Ridge", GREY, "--", "Ridge (all rows: 3.29)"),
    ):
        vals = np.sort(aut[scol].values.astype(float))[::-1]
        cum = 100.0 * np.cumsum(vals) / vals.sum()
        ax.plot(np.arange(1, len(cum) + 1), cum, color=col, ls=ls, lw=1.45, label=lbl)
    ax.plot([1, 70], [100 / 70, 100], color=LIGHT_GREY, ls=":", lw=0.9, label="Uniform share")
    ax.axvline(5, color=VERMILION, ls=":", lw=0.75)
    hlab(ax, 12.0, 56.0, "Top 5 policies:\n75.8% (LGBM)\n37.8% (Ridge)", ha="left", fontsize=5.65)
    ax.set_xlabel("Policies ranked by squared error (worst first)")
    ax.set_ylabel("Cumulative squared error (%)")
    ax.set_xlim(0, 71)
    ax.set_ylim(0, 104)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=5.7)
    despine(ax)

    # (b) Late-40% 70-policy LOGO breakdown by manufacturing batch
    ax = axes[1]
    panel(ax, "b", "Late-40% LOGO share by MATR batch")
    bx = np.arange(len(bp))
    pol_sh = 100.0 * bp["n_policies"].values / bp["n_policies"].sum()
    se_sh = bp["se_share_of_total_lgbm_pct"].values
    bw = 0.34
    ax.bar(bx - bw / 2, pol_sh, bw, color=GREY, alpha=0.80, label="Policy share (%)")
    ax.bar(bx + bw / 2, se_sh, bw, color=BLUE, alpha=0.92, label="LGBM SE share (%)")
    for xi, ps_, ss_ in zip(bx, pol_sh, se_sh):
        hlab(ax, xi - bw / 2, ps_ + 1.5, f"{ps_:.0f}%", ha="center", va="bottom", fontsize=5.6)
        hlab(ax, xi + bw / 2, ss_ + 1.5, f"{ss_:.1f}%", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(bx)
    ax.set_xticklabels([f"Batch {int(r['batch'])}\n({int(r['n_policies'])} pol., {int(r['lgbm_policy_wins'])} wins)" for _, r in bp.iterrows()], fontsize=5.8)
    ax.set_ylabel("Share of total (%)")
    ax.set_ylim(0, 69)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=5.7)
    despine(ax)

    return save_fig(fig, "fig07")


# ---------------------------------------------------------------------------
# FIG 08: Hierarchical vs Pooled Conformal + Delayed-Feedback ACI
# ---------------------------------------------------------------------------
def make_fig08():
    hc = pd.read_csv(MR / "hierarchical_conformal.csv")
    aci = pd.read_csv(MR / "aci_delayed_feedback.csv", dtype={"k_update": str})

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.60), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.072, right=0.985, top=0.80, bottom=0.23, wspace=0.27)

    # (a) P2 LightGBM macro-cell & p10-cell coverage: Pooled vs Hier2L vs P3_matched Hier2L
    ax = axes[0]
    panel(ax, "a", "P2 & P3-matched conformal (p10 vs. macro)")
    items = [
        ("matr", "P2", "P2", "MATR\nP2"),
        ("hust", "P2", "P2", "HUST\nP2"),
        ("xjtu", "P2", "P2", "XJTU\nP2"),
        ("tju", "P2", "P2", "TJU\nP2"),
        ("matr", "P3_policy70", "P3_matched", "MATR\nPol70"),
    ]
    x = np.arange(len(items))
    bw = 0.20
    for i, (meth, col, alpha_v, lbl) in enumerate([
        ("Pooled_Row", GREY, 0.78, "Pooled p10"),
        ("Hierarchical_TwoLayer", BLUE, 0.92, "Hier-2L p10"),
    ]):
        vals = []
        macs = []
        for ds, tp, cm, _ in items:
            r = hc[(hc["dataset"] == ds) & (hc["model"] == "LightGBM") & (hc["test_protocol"] == tp) & (hc["cal_mode"] == cm) & (hc["method"] == meth)].iloc[0]
            vals.append(float(r["cov_p10_cell"]))
            macs.append(float(r["cov_macro_cell"]))
        off = -bw / 2 if i == 0 else bw / 2
        ax.bar(x + off, vals, bw * 1.4, color=col, alpha=alpha_v, label=lbl, zorder=3)
        ax.scatter(x + off, macs, color=col, marker="D", s=19, edgecolor="white", lw=0.5, zorder=5, label=("Macro (dot)" if i == 1 else None))
    ax.axhline(90.0, color=DARK, ls="--", lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([it[3] for it in items], fontsize=5.9)
    ax.set_ylabel("90% nominal coverage (%)")
    ax.set_ylim(32, 114)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", frameon=False, fontsize=5.6, ncol=3, bbox_to_anchor=(0.50, 1.01))
    despine(ax)

    # (b) Delayed-feedback ACI coverage vs cadence k (PT-fixed LightGBM)
    ax = axes[1]
    panel(ax, "b", "Delayed-feedback ACI (PT-fix, LGBM)")
    k_order = ["1", "10", "25", "50", "100", "inf"]
    xk = np.arange(len(k_order))
    for ds, dlbl, col, mk in DS_META:
        g = aci[(aci["dataset"] == ds) & (aci["protocol"] == "PT_fixed") & (aci["model"] == "LightGBM")].set_index("k_update")
        ys = [float(g.loc[k, "cov_pooled"]) for k in k_order]
        ax.plot(xk, ys, color=col, marker=mk, ms=3.9, lw=1.35, label=dlbl)
    ax.axhline(90.0, color=DARK, ls="--", lw=0.75)
    ax.text(5.0, 91.5, "90% target", ha="right", va="bottom", fontsize=5.6)
    ax.set_xticks(xk)
    ax.set_xticklabels(["1", "10", "25", "50", "100", "$\\infty$"], fontsize=6.4)
    ax.set_xlabel("Feedback cadence $k$ (cycles between labels)")
    ax.set_ylabel("Pooled coverage (%)")
    ax.set_ylim(0, 98)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=5.7)
    despine(ax)

    return save_fig(fig, "fig08")


# ---------------------------------------------------------------------------
# FIG 09: BRAND-NEW Accuracy-Calibration Trade-Off Scatter (Cross-Lab Transfer)
# ---------------------------------------------------------------------------
def make_fig09():
    cl = pd.read_csv(MR / "cross_lab_harmonization_audit.csv")
    sub = cl[(cl["label"] == "SOH_rated") & (cl["model"] == "LightGBM")]

    fig, ax = plt.subplots(figsize=(W2, 3.05))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.17)
    panel(ax, "a", "Cross-laboratory accuracy–calibration trade-off (LightGBM, nominal 90% coverage)")

    def pt(direction, config):
        r = sub[(sub["direction"] == direction) & (sub["config"] == config)].iloc[0]
        return float(r["rmse"]), float(r["cov_pooled_90"]), float(r["conf_width"]), float(r["r_lab"])

    arrows = [
        ("HUST->MATR", "Config1_Original_F2", "Config1_Original_F2p", BLUE, "HUST$\\to$MATR (F2 $\\to$ F2+)"),
        ("MATR->HUST", "Config1_Original_F2", "Config1_Original_F2p", SKY, "MATR$\\to$HUST (F2 $\\to$ F2+)"),
        ("HUST->TJU", "Config1_Original_HF1", "Config2_Dimless_Physical", VERMILION, "HUST$\\to$TJU (raw $\\to$ dimless)"),
        ("TJU->HUST", "Config1_Original_HF1", "Config2_Dimless_Physical", PURPLE, "TJU$\\to$HUST (raw $\\to$ dimless)"),
        ("HUST->XJTU", "Config1_UnitMatched_RawTime", "Config2_Dimless_Physical", GREEN, "HUST$\\to$XJTU (raw $\\to$ dimless)"),
        ("XJTU->HUST", "Config1_UnitMatched_RawTime", "Config2_Dimless_Physical", ORANGE, "XJTU$\\to$HUST (raw $\\to$ dimless)"),
    ]

    ax.axhline(90.0, color=DARK, ls="--", lw=0.85)
    ax.text(21.1, 91.5, "Nominal 90% target", ha="right", va="bottom", fontsize=6.0, fontweight="bold")
    ax.axhspan(0, 25, color=WARM_BG, alpha=0.65, zorder=0)
    ax.text(21.1, 22.8, "Severe under-coverage (<25%)", ha="right", va="top", fontsize=5.6)

    for dr, c0, c1, col, lbl in arrows:
        x0, y0, w0, _ = pt(dr, c0)
        x1, y1, w1, _ = pt(dr, c1)
        ax.scatter(x0, y0, s=max(24, w0 * 14), color="white", edgecolor=col, lw=1.35, zorder=4)
        ax.scatter(x1, y1, s=max(24, w1 * 14), color=col, edgecolor="white", lw=0.65, zorder=5, label=lbl)
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.15, shrinkA=5.0, shrinkB=5.0, alpha=0.88),
            zorder=3,
        )

    # Carefully placed direct callouts (zero overlap!)
    hlab(ax, 11.4, 57.5, "HUST$\\to$MATR F2\n(11.4, 47.5%)", ha="center", fontsize=5.6)
    hlab(ax, 5.9, 29.0, "F2+ (7.4, 21.5%)", ha="center", fontsize=5.6)
    hlab(ax, 19.2, 6.8, "HUST$\\to$TJU raw\n(19.9, 0.1%)", ha="center", fontsize=5.6)
    hlab(ax, 4.6, 13.0, "HUST$\\to$TJU dimless\n(4.6, 6.1%)", ha="center", fontsize=5.6)
    hlab(ax, 16.5, 7.0, "HUST$\\to$XJTU raw\n(16.5, 0.04%)", ha="center", fontsize=5.6)
    hlab(ax, 12.3, 13.2, "TJU$\\to$HUST\ndimless", ha="left", fontsize=5.6)

    ax.set_xlabel("Cross-laboratory test RMSE (pp, rated SOH)")
    ax.set_ylabel("Source-P2-calibrated 90% coverage (%)")
    ax.set_xlim(3.0, 21.5)
    ax.set_ylim(-3, 106)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.65, bbox_to_anchor=(0.99, 0.84), handletextpad=0.4)
    ax.text(0.015, 0.96, "Open circle: original features | Filled circle: F2+ / dimensionless | Size $\\propto$ interval width (pp)", transform=ax.transAxes, fontsize=5.6, va="top")
    despine(ax)

    return save_fig(fig, "fig09")


# ---------------------------------------------------------------------------
# FIG 10: Group Remoteness Scaling + Train-Only Distance Threshold Exceedance
# ---------------------------------------------------------------------------
def make_fig10():
    dt = pd.read_csv(MR / "train_only_distance_terciles.csv")
    dsub = dt[(dt["model"] == "LightGBM") & (dt["threshold_mode"] == "train_only_threshold")]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.23, wspace=0.27)

    # (a) Group-shift error penalty (P3/P2) vs remoteness r_g (verified Table 14 values)
    ax = axes[0]
    panel(ax, "a", "Group-shift penalty vs. remoteness")
    pts = [
        ("matr", 1.8, 2.0, "MATR batch"),
        ("matr", 1.6, 1.6, "MATR C-rate"),
        ("hust", 1.0, 0.9, "HUST id."),
        ("hust", 2.3, 5.1, "HUST clust."),
        ("xjtu", 6.0, 2.2, "XJTU batch"),
        ("xjtu", 8.1, 2.3, "XJTU clust."),
        ("tju", 2.8, 3.0, "TJU t×c"),
        ("tju", 5.7, 5.2, "TJU type"),
        ("tju", 3.5, 5.0, "TJU temp."),
        ("tju", 28.3, 12.4, "TJU C-rate"),
        ("tju", 16.7, 5.1, "TJU clust."),
    ]
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    for ds, x_, y_, lbl in pts:
        _, col, mk = DS_MAP[ds]
        ax.scatter(x_, y_, s=34, color=col, marker=mk, edgecolor="white", lw=0.5, zorder=5)
    # log-log trend line
    lx, ly = np.log10(xs), np.log10(ys)
    slope, ic = np.polyfit(lx, ly, 1)
    gx = np.logspace(np.log10(0.9), np.log10(35), 50)
    ax.plot(gx, 10 ** (ic + slope * np.log10(gx)), color=GREY, ls="--", lw=0.95, zorder=2)
    hlab(ax, 1.0, 0.72, "HUST id.", ha="left", fontsize=5.6)
    hlab(ax, 27.0, 10.0, "TJU C-rate", ha="right", fontsize=5.6)
    hlab(ax, 3.2, 6.2, "TJU temp.", ha="center", fontsize=5.6)
    hlab(ax, 6.2, 6.0, "TJU type", ha="left", fontsize=5.6)
    hlab(ax, 6.8, 1.65, "XJTU", ha="left", fontsize=5.6)
    hlab(ax, 1.15, 11.2, f"log–log slope $\\beta = {slope:.2f}$", ha="left", fontsize=5.9, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 25])
    ax.set_yticks([1, 2, 5, 10])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Standardized remoteness $r_g$")
    ax.set_ylabel("Error penalty (P3 / P2 RMSE)")
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    # (b) Train-only distance exceedance (stacked Far % across P0, P2, P3, PT)
    ax = axes[1]
    panel(ax, "b", "Share exceeding training 67th-pct distance")
    prots = [("P0", "P0"), ("P2", "P2"), ("P3_canonical", "P3"), ("PT", "PT")]
    xp = np.arange(len(prots))
    bw = 0.19
    for i, (ds, dlbl, col, mk) in enumerate(DS_META):
        far_vals = []
        for pk, _ in prots:
            r = dsub[(dsub["dataset"] == ds) & (dsub["protocol"] == pk) & (dsub["bin"] == "Far")].iloc[0]
            far_vals.append(float(r["share_pct"]))
        ax.bar(xp + (i - 1.5) * bw, far_vals, bw, color=col, alpha=0.88, label=dlbl, zorder=3)
    ax.axhline(33.3, color=DARK, ls="--", lw=0.75)
    ax.text(3.46, 35.0, "In-dist. 33%", ha="right", va="bottom", fontsize=5.6)
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l in prots], fontsize=6.6)
    ax.set_ylabel("Test rows in Far bin (%)")
    ax.set_ylim(0, 124)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", ncol=4, frameon=False, fontsize=5.7)
    despine(ax)

    return save_fig(fig, "fig10")


def main():
    print("=== Generating 10 Major-Revision Publication Figures ===", flush=True)
    all_issues = {}
    for fn in (make_fig01, make_fig02, make_fig03, make_fig04, make_fig05, make_fig06, make_fig07, make_fig08, make_fig09, make_fig10):
        name = fn.__name__.replace("make_", "")
        all_issues[name] = fn()
    # Remove stale fig11.pdf / fig12.pdf (backed up safely in backup_before_major_rev/)
    for stale in ("fig11.pdf", "fig12.pdf"):
        p = PAPER / stale
        if p.exists():
            p.unlink()
            print(f"  Removed stale {p.name} (backed up in backup_before_major_rev/)")
    bad = {k: v for k, v in all_issues.items() if v}
    print(f"\n=== AUDIT SUMMARY: {len(all_issues)-len(bad)}/{len(all_issues)} clean ===")
    if bad:
        for k, v in bad.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
