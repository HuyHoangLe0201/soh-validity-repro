"""Revision 16 standalone update for Figure 1 (paper/fig01.pdf ONLY).

Changes:
  - Orange legend label: "Early target labels" -> "Observed target labels"
    (accurate for Q1 post-test yellow segments as well as Q2/Q5 early segments).
  - Q3 row subtitle: "Unseen" -> "Unseen cell" (clear distinction from Q4/Q5 while
    keeping clean horizontal clearance to "Other"/"Target").
Does NOT touch any other figure file.
"""
from __future__ import annotations
import os

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
MR = SC / "new_results" / "major_rev"
PREV = SC / "qa_review_r16"
# PREV created lazily inside main() when writing outputs
sys.path.insert(0, str(SC / "major_rev"))
import redesign_figs_v3 as V3

V3.PREV = PREV

DARK = V3.DARK
BLUE = V3.BLUE
VERMILION = V3.VERMILION
PURPLE = V3.PURPLE
ORANGE = V3.ORANGE
GREY = V3.GREY
LIGHT_GREY = V3.LIGHT_GREY
WARM_BG = V3.WARM_BG
COOL_BG = V3.COOL_BG
W2 = V3.W2
panel = V3.panel
hlab = V3.hlab
despine = V3.despine
save_fig = V3.save_fig


def make_fig01_r16():
    can = pd.read_csv(MR / "canonical_late40_metrics.csv")
    f22 = pd.read_csv(MR / "factorial_2x2_effects.csv")
    cm = can[can["dataset"] == "matr"]
    f_lgb = f22[(f22["dataset"] == "matr") & (f22["model"] == "LightGBM") & (f22["scale"] == "pooled")].iloc[0]
    f_rdg = f22[(f22["dataset"] == "matr") & (f22["model"] == "Ridge") & (f22["scale"] == "pooled")].iloc[0]

    def gval(prot, model):
        return float(cm[(cm["protocol"] == prot) & (cm["model"] == model)]["pooled_rmse"].iloc[0])

    fig = plt.figure(figsize=(W2, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.22, left=0.012, right=0.985, top=0.86, bottom=0.15)

    # Panel (a): Visual trajectory timeline across Q1-Q5 and Corner B
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-0.58, 6.68)
    ax.axis("off")
    panel(ax, "a", "Evaluation questions as trajectory information timelines", pad=9.0, fontsize=7.9)

    # Slightly widened left label region so "Unseen cell" has generous clearance from "Other"/"Target"
    x_lbl = 0.08
    x_tr_lbl = 2.66
    x0, xcut, x1 = 2.82, 6.52, 9.75

    leg_items = [
        Line2D([0], [0], color=BLUE, lw=3.2, solid_capstyle="butt", label="Non-target train"),
        Line2D([0], [0], color=PURPLE, lw=3.2, solid_capstyle="butt", label="Other-domain train"),
        Line2D([0], [0], color=ORANGE, lw=3.2, solid_capstyle="butt", label="Observed target labels"),
        Line2D([0], [0], color=VERMILION, lw=3.2, solid_capstyle="butt", label="Test (with $x_t$)"),
        Line2D([0], [0], color="#94A3B8", lw=1.4, ls="--", label="Withheld late life"),
    ]
    ax.legend(
        handles=leg_items, loc="upper center", bbox_to_anchor=(0.50, 1.02),
        ncol=3, frameon=False, fontsize=5.80, handlelength=1.4, columnspacing=1.0,
        labelspacing=0.28, handletextpad=0.42,
    )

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
        ("Q3", "Unseen cell"),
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

        ax.text(x_lbl, yc + 0.04, qid, ha="left", va="center", fontsize=6.9, fontweight="bold", color=DARK)
        ax.text(x_lbl + 0.52, yc + 0.04, sublbl, ha="left", va="center", fontsize=5.7, color=GREY)
        ax.text(x_tr_lbl, y_oth, "Other", ha="right", va="center", fontsize=5.65, color=GREY)
        ax.text(x_tr_lbl, y_tgt, "Target", ha="right", va="center", fontsize=5.65, color=GREY)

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

    # Panel (b): MATR late-40% RMSE contrast (unchanged values)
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
    ax2.text(3.90, 10.22, "Group or\ntemp. shift", ha="center", va="top", fontsize=5.65, fontweight="bold")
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

    issues = save_fig(fig, "fig01")
    assert issues == [], f"fig01 audit issues: {issues}"


if __name__ == "__main__":
    make_fig01_r16()
