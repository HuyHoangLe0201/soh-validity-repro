"""Revision 15 standalone polish for fig04, fig05, and fig06.

File mapping (current main/supp numbering):
  - paper/fig04.pdf -> Supp Fig. S2 (Matched S_sat vs hybrid gain & cohort matching gain)
  - paper/fig05.pdf -> Main Fig. 4 (MATR 70-policy SE concentration & batch share)
  - paper/fig06.pdf -> Supp Fig. S3 (Canonical LGBM - Ridge delta & intra-batch Type-I error)

Overwrites ONLY these three PDFs in paper/ (and saves preview PNGs under qa_review_r15_after/).
Does NOT touch fig01, fig02, fig03, fig07, fig08, fig09, or figS01.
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
NEW = SC / "new_results"
MR = NEW / "major_rev"
R2 = NEW / "major_rev_r2"
PREV = SC / "qa_review_r15_after"
# PREV created lazily inside main() when writing outputs
sys.path.insert(0, str(SC / "major_rev"))
import redesign_figs_v3 as V3

V3.PREV = PREV

DARK = V3.DARK
BLUE = V3.BLUE
GREY = V3.GREY
LIGHT_GREY = V3.LIGHT_GREY
VERMILION = V3.VERMILION
GREEN = V3.GREEN
W2 = V3.W2
DS_META = V3.DS_META
DS_MAP = V3.DS_MAP
panel = V3.panel
hlab = V3.hlab
despine = V3.despine
save_fig = V3.save_fig


def make_fig04_r15():
    """Supp Fig. S2: Matched S_sat vs hybrid gain & cohort matching gain."""
    hyb = pd.read_csv(R2 / "hybrid_16regimes_matched_sat.csv")
    sv = pd.read_csv(R2 / "survivorship_common_support_audit.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.68), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.078, right=0.985, top=0.80, bottom=0.22, wspace=0.27)

    # (a) Matched-feature S_sat vs Hybrid improvement % over BEST SINGLE (all 16 regimes)
    ax = axes[0]
    panel(ax, "a", "Matched $S_{\\mathrm{sat}}$ vs. hybrid gain (16 regimes)")
    for _, r in hyb.iterrows():
        ds = str(r["dataset"])
        _, col, mk = DS_MAP[ds]
        is_f1p = (r["featset"] == "F1+")
        ax.scatter(
            float(r["S_sat_matched_pct"]), float(r["rel_improv_vs_best_single_pct"]),
            s=38 if r["protocol"] == "PT" else 34,
            color="white" if is_f1p else col, edgecolor=col, lw=1.05,
            marker=mk if r["protocol"] == "PT" else "P", zorder=5,
        )
    ax.axhline(0.0, color=DARK, ls="--", lw=0.7)

    # Clean non-overlapping callouts
    hlab(ax, 80.5, 36.5, "HUST PT: 29.4× vs. LGBM\n+23.4% vs. Ridge", ha="right", fontsize=5.5)
    ax.annotate("", xy=(76.1, 25.4), xytext=(74.5, 34.0), arrowprops=dict(arrowstyle="-", color=DARK, lw=0.55))
    ax.annotate(
        "MATR PT F1+\n(+14.8%)",
        xy=(24.4, 17.5), xytext=(24.4, 29.0),
        ha="center", va="bottom", fontsize=5.5, color=DARK,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.55, shrinkA=1, shrinkB=1),
        zorder=6,
    )
    hlab(ax, 2.2, 12.5, "XJTU PT-fix F1+\n(vs. Best: +3.5%)", ha="left", fontsize=5.5)
    hlab(ax, 29.5, -58.0, "TJU PT-fix F1+\n(−67.4%)", ha="left", fontsize=5.5)
    hlab(ax, 15.2, -35.0, "TJU PT F1", ha="center", fontsize=5.5)

    # Compact 4-dataset color/marker legend above style note in open lower-right area
    ds_handles = [
        Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markeredgecolor=col,
               markersize=4.5, label=dlbl)
        for _, dlbl, col, mk in DS_META
    ]
    ax.legend(
        handles=ds_handles, loc="lower right", bbox_to_anchor=(0.99, 0.11),
        ncol=2, frameon=False, fontsize=5.5, columnspacing=0.9, handletextpad=0.35,
    )
    ax.text(
        0.98, 0.03, "Filled: F1 | Open: F1+ | +: PT-fix",
        transform=ax.transAxes, fontsize=5.55, va="bottom", ha="right", color=DARK,
    )

    ax.set_xlabel("Matched-feature saturation share $S_{\\mathrm{sat}}$ (%)")
    ax.set_ylabel("Improvement vs. best single (%)\n(positive: hybrid wins)")
    ax.set_xlim(-3, 82)
    ax.set_ylim(-76, 49)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    # (b) Same-baseline Delta_match = R_Ctrl - R_Match + exact 1-decimal OOS%
    ax = axes[1]
    panel(ax, "b", "Cohort matching gain ($R_{\\mathrm{Ctrl}}{-}R_{\\mathrm{Match}}$)")
    items = [
        ("matr", "common_p5_p95", "MATR\ncom."),
        ("matr", "fixed_85_92", "MATR\n85–92"),
        ("tju", "common_p5_p95", "TJU\ncom."),
        ("tju", "fixed_85_92", "TJU\n85–92"),
        ("xjtu", "common_p5_p95", "XJTU\ncom."),
        ("hust", "common_min_max_overlap", "HUST\n(neg.)"),
    ]
    x = np.arange(len(items))
    vals, ooss, cols = [], [], []
    for ds, band, _ in items:
        r = sv[(sv["dataset"] == ds) & (sv["band"] == band) & (sv["model"] == "LightGBM")].iloc[0]
        v = float(r["delta_match_Ctrl_minus_Match"])
        vals.append(v)
        ooss.append(float(r["out_of_support_test_pct"]))
        cols.append(BLUE if v > 0 else VERMILION)
    ax.bar(x, vals, width=0.56, color=cols, alpha=0.88, zorder=3)
    ax.axhline(0.0, color=DARK, lw=0.75, zorder=4)
    for xi, v, oos in zip(x, vals, ooss):
        v_disp = 0.0 if abs(v) < 0.005 else v
        off = 0.015 if v >= 0 else -0.018
        va = "bottom" if v >= 0 else "top"
        lbl_str = "0.00" if v_disp == 0.0 else f"{v_disp:+.2f}"
        hlab(ax, xi, v + off, lbl_str, ha="center", va=va, fontsize=5.55)
        if oos >= 10:
            hlab(ax, xi, -0.115 if v >= 0 else 0.045, f"{oos:.1f}% OOS", ha="center", va="center", fontsize=5.55)
    ax.set_xticks(x)
    ax.set_xticklabels([it[2] for it in items], fontsize=5.6)
    ax.set_ylabel("$\\Delta_{\\mathrm{match}}$ (pp; $>0$ helps)")
    ax.set_ylim(-0.16, 0.34)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    return save_fig(fig, "fig04")


def make_fig05_r15():
    """Main Fig. 4: MATR 70-policy SE concentration & batch share."""
    aut = pd.read_csv(NEW / "matr_policy_autopsy.csv")
    bp = pd.read_csv(MR / "matr_batch_policy_breakdown.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.22, wspace=0.26)

    # (a) Lorenz-like cumulative SE share across sorted 70 policies (all rows)
    ax = axes[0]
    panel(ax, "a", "MATR 70-policy SE concentration (all rows)")
    top5_xy = {}
    for scol, col, ls, lbl in (
        ("se_LightGBM", BLUE, "-", "LightGBM (all rows: 4.17)"),
        ("se_Ridge", GREY, "--", "Ridge (all rows: 3.29)"),
    ):
        vals = np.sort(aut[scol].values.astype(float))[::-1]
        cum = 100.0 * np.cumsum(vals) / vals.sum()
        ax.plot(np.arange(1, len(cum) + 1), cum, color=col, ls=ls, lw=1.45, label=lbl, zorder=4)
        top5_xy[scol] = float(cum[4])
        ax.scatter([5], [float(cum[4])], s=18, color=col, edgecolor="white", lw=0.5, zorder=6)

    ax.plot([1, 70], [100 / 70, 100], color=LIGHT_GREY, ls=":", lw=0.9, label="Uniform share", zorder=2)
    ax.axvline(5, color=VERMILION, ls=":", lw=0.75, zorder=3)

    # Callout box in open white region between Ridge and Uniform share line with two clean arrows
    ax.text(
        21.0, 54.0,
        f"Top 5 policies:\n{top5_xy['se_LightGBM']:.1f}% (LGBM)\n{top5_xy['se_Ridge']:.1f}% (Ridge)",
        ha="left", va="center", fontsize=5.55, color=DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=LIGHT_GREY, lw=0.45),
        zorder=7,
    )
    ax.annotate(
        "",
        xy=(5.65, top5_xy["se_Ridge"]),
        xytext=(20.7, 50.0),
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.6, shrinkA=1, shrinkB=1),
        zorder=5,
    )
    ax.annotate(
        "",
        xy=(5.65, top5_xy["se_LightGBM"] - 0.3),
        xytext=(20.7, 58.0),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.6, shrinkA=1, shrinkB=1, connectionstyle="arc3,rad=0.14"),
        zorder=5,
    )

    ax.set_xlabel("Policies ranked by squared error (worst first)")
    ax.set_ylabel("Cumulative squared error (%)")
    ax.set_xlim(0, 71)
    ax.set_ylim(0, 104)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=5.7)
    despine(ax)

    # (b) Late-40% 70-policy LOGO breakdown by manufacturing batch (consistent 1-decimal labels)
    ax = axes[1]
    panel(ax, "b", "Late-40% LOGO share by MATR batch")
    bx = np.arange(len(bp))
    pol_sh = 100.0 * bp["n_policies"].values / bp["n_policies"].sum()
    se_sh = bp["se_share_of_total_lgbm_pct"].values
    bw = 0.34
    ax.bar(bx - bw / 2, pol_sh, bw, color=GREY, alpha=0.80, label="Policy share (%)")
    ax.bar(bx + bw / 2, se_sh, bw, color=BLUE, alpha=0.92, label="LGBM SE share (%)")
    for xi, ps_, ss_ in zip(bx, pol_sh, se_sh):
        hlab(ax, xi - bw / 2, ps_ + 1.5, f"{ps_:.1f}%", ha="center", va="bottom", fontsize=5.55)
        hlab(ax, xi + bw / 2, ss_ + 1.5, f"{ss_:.1f}%", ha="center", va="bottom", fontsize=5.55)
    ax.set_xticks(bx)
    ax.set_xticklabels(
        [f"Batch {int(r['batch'])}\n({int(r['n_policies'])} pol., {int(r['lgbm_policy_wins'])} wins)" for _, r in bp.iterrows()],
        fontsize=5.8,
    )
    ax.set_ylabel("Share of total (%)")
    ax.set_ylim(0, 76)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", frameon=False, fontsize=5.7)
    despine(ax)

    return save_fig(fig, "fig05")


def make_fig06_r15():
    """Supp Fig. S3: Canonical LGBM - Ridge delta & intra-batch Type-I error."""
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
    ax.set_ylim(-4.5, 10.0)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.8)
    hlab(ax, 3.0 + (1 - 1.5) * bw, 7.72, "HUST PT\n+7.46 pp", ha="center", va="bottom", fontsize=5.6)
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


def main():
    for fn in (make_fig04_r15, make_fig05_r15, make_fig06_r15):
        res = fn()
        print(f"{fn.__name__}: {res}")


if __name__ == "__main__":
    main()
