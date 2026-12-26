"""Revision 20 visual polish for fig03.pdf (Main Fig. 3) and fig09.pdf (Main Fig. 6).

Changes:
  - paper/fig03.pdf:
      * Keeps panels (a)-(e) identical to Revision 19.
      * Panel (f): adds a zoomed inset spanning C_cycle in [89.5, 101.4]% and
        recovery in [38, 101]% so clustered Uniform_late, Sparse_checkpoints,
        and Terminal_sampling markers near 100% separate cleanly, with a subtle
        dashed zoom box and crisp orange XJTU bracket clear of inset & legend.
  - paper/fig09.pdf (Main Fig. 6):
      * Moves panel (a)'s 6-direction legend cleanly BELOW panel (a) (2x3 grid),
        freeing the entire plot interior, and symmetrically moves panel (b)'s
        2-direction legend below panel (b).

Writes paper/fig03.pdf, paper/fig09.pdf, and PNG previews in scratch/qa_review_r20/.
"""
from __future__ import annotations
import os

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NEW = SC / "new_results"
MR = NEW / "major_rev"
R2 = NEW / "major_rev_r2"
R3 = NEW / "major_rev_r3"
R4 = NEW / "major_rev_r4"
R17 = NEW / "major_rev_r17"

sys.path.insert(0, str(SC / "major_rev"))
import redesign_figs_v3 as V3

PREV = SC / "qa_review_r20"
# PREV created lazily inside main() when writing outputs
V3.PREV = PREV

DARK = V3.DARK
BLUE = V3.BLUE
SKY = V3.SKY
VERMILION = V3.VERMILION
GREEN = V3.GREEN
PURPLE = V3.PURPLE
ORANGE = V3.ORANGE
GREY = V3.GREY
LIGHT_GREY = V3.LIGHT_GREY
SAFE_BG = V3.SAFE_BG
W2 = V3.W2
DS_META = V3.DS_META
panel = V3.panel
hlab = V3.hlab
despine = V3.despine
save_fig = V3.save_fig


def make_fig03_r20():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "pdf.fonttype": 42,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
    })

    f22 = pd.read_csv(MR / "factorial_2x2_effects.csv")
    f22p = f22[f22["scale"] == "pooled"]
    ctrl = pd.read_csv(R2 / "late40_multiseed_controls_all.csv")
    dose = pd.read_csv(R3 / "late40_multiseed_dose_all_r3.csv")
    fix = pd.read_csv(R2 / "fixed_cycle_dose_response.csv")
    fine = pd.read_csv(R17 / "fine_dose_1pct_r17.csv")
    don_5 = pd.read_csv(R4 / "donor_late40_p05_r4.csv")
    pro = pd.read_csv(R4 / "donor_fixedN0_p05_r4.csv")
    pro_act = pro[pro["eligibility"] == "active_at_N0"]
    aging = pd.read_csv(R17 / "aging_cost_strategies_r17.csv")

    fig = plt.figure(figsize=(W2, 6.08))
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.93, 1.28],
        width_ratios=[1.02, 1.00, 1.10],
        left=0.072, right=0.976, top=0.888, bottom=0.090,
        wspace=0.45, hspace=0.42,
    )

    ds_handles = [
        Line2D([0], [0], color=col, marker=mk, ms=4.8, lw=1.65, label=dlbl)
        for _, dlbl, col, mk in DS_META
    ]
    fig.legend(
        handles=ds_handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.968),
        ncol=4,
        frameon=False,
        fontsize=8.6,
        handlelength=2.4,
        columnspacing=2.5,
    )

    # (a) Factorial interaction plots for MATR and HUST — LightGBM
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.22)
    for j, (ds, ttl) in enumerate((("matr", "MATR"), ("hust", "HUST"))):
        ax = fig.add_subplot(gs_a[0, j])
        r = f22p[(f22p["dataset"] == ds) & (f22p["model"] == "LightGBM")].iloc[0]
        ax.plot([0, 1], [float(r["B"]), float(r["A"])], color=BLUE, marker="s", ms=4.3, lw=1.45, ls="-", label="No tgt. ($B\\to A$)")
        ax.plot([0, 1], [float(r["D"]), float(r["C"])], color=VERMILION, marker="o", ms=3.8, lw=1.15, ls="--", mfc="white", mew=1.0, label="Early tgt. ($D\\to C$)")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Early", "Full"], fontsize=7.0)
        ax.set_xlim(-0.24, 1.24)
        ax.set_ylim(0, 10.6)
        ax.yaxis.grid(True, zorder=0)
        if j == 0:
            ax.set_ylabel("Late-40% RMSE (pp)", fontsize=7.9)
            panel(ax, "a", "Factorial interaction (LGBM)", pad=6.5, fontsize=7.9)
            ax.annotate(
                "$\\Delta_{\\mathrm{tgt}}{=}{-}0.06$ pp",
                xy=(0.50, 4.95), xytext=(0.46, 1.55),
                ha="center", va="center", fontsize=5.7, color=DARK,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=0.65, shrinkA=1, shrinkB=2),
            )
        else:
            ax.set_yticklabels([])
            ax.text(0.32, 1.55, "$\\Delta_{\\mathrm{tgt}}{=}$\n${-}0.19$ pp", ha="center", va="center", fontsize=6.0, color=DARK)
        ax.text(0.5, 0.96, ttl, transform=ax.transAxes, ha="center", va="top", fontsize=6.5, fontweight="bold")
        if j == 1:
            ax.legend(loc="upper center", frameon=False, fontsize=5.55, bbox_to_anchor=(0.49, 0.89), handlelength=1.0, labelspacing=0.25, borderaxespad=0.10)
        despine(ax)

    # (b) Absolute factorial effects with 95% cluster-bootstrap CIs
    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "b", "Factorial effects (95% cluster CI)", pad=6.5, fontsize=7.6)
    for i, (ds, dlbl, col, mk) in enumerate(DS_META):
        r = f22p[(f22p["dataset"] == ds) & (f22p["model"] == "LightGBM")].iloc[0]
        dp, dpl, dph = float(r["delta_pool"]), float(r["delta_pool_lo"]), float(r["delta_pool_hi"])
        dt, dtl, dth = float(r["delta_target"]), float(r["delta_target_lo"]), float(r["delta_target_hi"])
        ax.errorbar(dp, i + 0.14, xerr=[[dp - dpl], [dph - dp]], fmt="s", color=BLUE, ms=4.3, lw=1.25, capsize=2.2, label="$\\Delta_{\\mathrm{pool}}$" if i == 0 else None)
        ax.errorbar(dt, i - 0.14, xerr=[[dt - dtl], [dth - dt]], fmt="o", color=VERMILION, ms=3.8, lw=1.15, capsize=2.2, label="$\\Delta_{\\mathrm{target}}$" if i == 0 else None)
        hlab(ax, dph + 0.22, i + 0.14, f"{dp:+.2f}", ha="left", fontsize=6.0)
    ax.axvline(0.0, color=DARK, lw=0.75, ls=":")
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([d[1] for d in DS_META], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE change (pp), LGBM", fontsize=8.0)
    ax.set_xlim(-0.85, 9.65)
    ax.xaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=7.4)
    despine(ax)

    # (c) Sample-size-matched controls — LightGBM
    ax = fig.add_subplot(gs[0, 2])
    panel(ax, "c", "Size-matched controls (LGBM)", pad=6.5, fontsize=7.6)
    cfgs = [("F_N", "$F_N$"), ("E_n", "$E_n$"), ("R_n", "$R_n$"), ("S_n", "$S_n$"), ("E_N_star", "$E_N^*$")]
    xc = np.arange(5)
    for ds, dlbl, col, mk in DS_META:
        gl = ctrl[(ctrl["dataset"] == ds) & (ctrl["model"] == "LightGBM")].set_index("config")
        ax.plot(xc, [float(gl.loc[ck, "rmse_mean"]) for ck, _ in cfgs], color=col, marker=mk, ms=4.0, lw=1.45, ls="-")
    ax.axvspan(1.5, 3.5, color=SAFE_BG, alpha=0.85, zorder=0)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cfgs], fontsize=7.5)
    ax.set_ylabel("Late-40% RMSE (pp)", fontsize=7.9)
    ax.set_ylim(0, 9.8)
    ax.yaxis.grid(True, zorder=0)
    hlab(ax, 2.5, 9.40, "Exact $n$", ha="center", va="top", fontsize=6.2, fontweight="bold")
    despine(ax)

    # (d) Coverage dose-response (fixed n) + zoomed inset [0, 5%]
    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "d", "Recovery vs. late-life share (fixed $n$)", pad=6.5, fontsize=7.5)
    for ds, dlbl, col, mk in DS_META:
        gl = dose[(dose["dataset"] == ds) & (dose["model"] == "LightGBM")].sort_values("p_late")
        xs = gl["p_late"].values * 100.0
        ys = gl["rec_median_pct"].values
        lo = gl["rec_ci_lo_pct"].values
        hi = gl["rec_ci_hi_pct"].values
        ax.fill_between(xs, lo, hi, color=col, alpha=0.13, lw=0, zorder=1)
        ax.plot(xs, ys, color=col, marker=mk, ms=3.5, lw=1.35, ls="-", zorder=4)
        gf = fix[(fix["dataset"] == ds) & (fix["model"] == "LightGBM") & (fix["feasible_no_replace"] == True)].sort_values("p_late")
        ax.plot(gf["p_late"].values * 100.0, gf["rec_median_pct"].values, color=col, marker=mk, ms=3.0, lw=1.05, ls="--", mfc="white", mew=0.9, zorder=3)
    ax.axvline(5.0, color=DARK, ls="--", lw=0.8, alpha=0.72, zorder=2)
    ax.axhline(100.0, color=GREY, ls=":", lw=0.65, zorder=2)
    ax.text(5.8, 108.5, "5%", fontsize=6.1, fontweight="bold", color=DARK, va="center")
    ax.set_xlabel("Late-life share $p_{\\mathrm{late}}$ (%)", fontsize=8.0)
    ax.set_ylabel("Coverage deficit recovered (%)", fontsize=8.0)
    ax.set_xlim(-1.5, 52.0)
    ax.set_ylim(-4, 114)
    ax.yaxis.grid(True, zorder=0)

    ax.text(
        0.96, 0.705,
        "Solid: prop. | Dashed: fixed-$N_0$",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=5.65, color=DARK,
    )

    axins = ax.inset_axes([0.33, 0.13, 0.62, 0.49])
    axins.set_facecolor("#fbfbfd")
    for ds, dlbl, col, mk in DS_META:
        gf_in = fine[(fine["dataset"] == ds) & (fine["model"] == "LightGBM") & (fine["p_late"] <= 0.05)].sort_values("p_late")
        axins.plot(
            gf_in["p_late"].values * 100.0,
            gf_in["rec_median_pct"].values,
            color=col, marker=mk, ms=2.6, lw=1.15, ls="-",
            mfc="white", mew=0.8, zorder=4,
        )
    axins.axvline(1.0, color=DARK, ls=":", lw=0.75, zorder=2)
    axins.text(1.12, 9.0, "1%", fontsize=5.6, fontweight="bold", color=DARK, va="bottom")
    axins.set_xlim(-0.15, 5.25)
    axins.set_ylim(-3, 103)
    axins.set_xticks([0, 1, 2, 5])
    axins.set_yticks([0, 50, 100])
    axins.tick_params(labelsize=5.7, pad=1.8, length=2.2)
    axins.set_title("Fixed-$N_0$ zoom ($p_{\\mathrm{late}} \\leq 5\\%$)", fontsize=5.7, pad=2.2, color=DARK)
    axins.yaxis.grid(True, color="#e0e0e0", lw=0.4, zorder=0)
    for sp in ("top", "right"):
        axins.spines[sp].set_color("#888888")
        axins.spines[sp].set_linewidth(0.55)
    for sp in ("left", "bottom"):
        axins.spines[sp].set_color("#666666")
        axins.spines[sp].set_linewidth(0.6)
    despine(ax)

    # (e) Donor-cell diversity (20 paired draws, p_late=5%)
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "e", "Donor diversity ($p_{\\mathrm{late}}{=}5\\%$, 20 draws)", pad=6.5, fontsize=7.6)
    for ds, dlbl, col, mk in DS_META:
        gr = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Random") & (don_5["feasible_exact_budget"] == True)].sort_values("q_donor")
        ge = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Early_feature_diverse") & (don_5["feasible_exact_budget"] == True)].sort_values("q_donor")
        ax.fill_between(gr["q_donor"] * 100.0, gr["recovery_emp_range_lo_pct"], gr["recovery_emp_range_hi_pct"], color=col, alpha=0.11, lw=0, zorder=1)
        ax.plot(gr["q_donor"] * 100.0, gr["recovery_median_pct"], color=col, marker=mk, ms=3.7, lw=1.35, ls="-", zorder=4)
        ax.plot(ge["q_donor"] * 100.0, ge["recovery_median_pct"], color=col, marker=mk, ms=3.3, lw=1.08, ls="--", mfc="white", mew=0.95, zorder=5)
        gi5 = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Random") & (np.isclose(don_5["q_donor"], 0.05))].iloc[0]
        ax.scatter([5.0], [float(gi5["capped_no_replace_rec_med_pct"])], marker="x", s=28, color=col, lw=1.05, zorder=5)
        gp10 = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Random") & (np.isclose(don_5["q_donor"], 0.10))].iloc[0]
        if 0 < int(gp10["n_feasible_draws"]) < 20:
            ax.scatter([10.0], [float(gp10["recovery_median_pct"])], marker="^", s=24, color="white", edgecolor=col, lw=0.95, zorder=6)
        rp = pro_act[(pro_act["dataset"] == ds) & (pro_act["strategy"] == "Early_feature_diverse")].iloc[0]
        ax.scatter([29.5], [float(rp["recovery_median_pct"])], marker="*", s=62, color=col, edgecolor="white", lw=0.5, zorder=7)

    ax.axvline(25.0, color=DARK, ls="--", lw=0.85, alpha=0.75, zorder=2)
    ax.text(27.2, 100.8, "$q_{\\mathrm{donor}}{=}25\\%$", ha="left", va="top", fontsize=6.5, fontweight="bold", color=DARK)
    ax.set_xlabel("Donor-cell fraction $q_{\\mathrm{donor}}$ (%)", fontsize=8.0)
    ax.set_ylabel("Coverage deficit recovered (%)", fontsize=8.0)
    ax.set_xlim(-2, 106)
    ax.set_ylim(34, 103.5)
    ax.set_xticks([5, 25, 50, 100])
    ax.yaxis.grid(True, zorder=0)
    ax.text(68.0, 54.0, "Solid+band: Random\nDashed/open: Early-div.", ha="center", va="center", fontsize=6.25, color=DARK)
    ax.text(68.0, 42.0, "$\\star$: fixed-$N_0$ ($q_{\\mathrm{donor}}{=}25\\%$)\n$\\times$: infeas.; $\\triangle$: part.", ha="center", va="center", fontsize=6.15, color=GREY)
    despine(ax)

    # (f) Recovery vs. cumulative post-cutoff cycling C_cycle (%) + R20 zoomed inset at C_cycle >= 90%
    ax_f = fig.add_subplot(gs[1, 2])
    panel(ax_f, "f", "Recovery vs. $C_{\\mathrm{cycle}}$ (PT-fix, $p{=}5\\%$)", pad=6.5, fontsize=7.4)
    strats = [
        ("Immediate_extension", "v", "Immediate", 32, True),
        ("Early_diverse_uniform", "D", "Early-div. 25%", 34, False),
        ("Terminal_sampling", "X", "Terminal", 36, True),
        ("Uniform_late", "o", "Uniform ($q{=}1$)", 30, False),
        ("Sparse_checkpoints", "s", "Sparse chkpt.", 32, True),
    ]
    ag_l = aging[aging["model"] == "LightGBM"]

    ax_f.axvspan(20.5, 32.5, color=SAFE_BG, alpha=0.72, zorder=0)

    # Zoom box for clustered >= 90% region
    zx0, zx1, zy0, zy1 = 89.5, 101.6, 38.0, 101.0
    ax_f.add_patch(
        Rectangle(
            (zx0, zy0), zx1 - zx0, zy1 - zy0,
            fill=False, edgecolor="#888888", lw=0.65, ls="--", zorder=2,
        )
    )

    xjtu_col = dict((d, c) for d, _, c, _ in DS_META)["xjtu"]
    for ds, dlbl, col, mk in DS_META:
        gs_d = ag_l[ag_l["dataset"] == ds].set_index("strategy")
        xt, yt = float(gs_d.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_d.loc["Terminal_sampling", "rec_median_pct"])
        xs_, ys_ = float(gs_d.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_d.loc["Sparse_checkpoints", "rec_median_pct"])
        if ds != "xjtu":
            ax_f.plot([xt, xs_], [yt, ys_], color=col, lw=0.80, ls=":", alpha=0.55, zorder=2)

    strat_handles = []
    for sk, smk, slbl, sz, filled in strats:
        for ds, dlbl, col, _ in DS_META:
            r = ag_l[(ag_l["dataset"] == ds) & (ag_l["strategy"] == sk)].iloc[0]
            mk_sz = sz
            zo = 5 if filled else 4
            if sk == "Early_diverse_uniform" and ds == "hust":
                mk_sz = sz + 18
                zo = 4
            elif sk == "Early_diverse_uniform" and ds == "tju":
                mk_sz = max(18, sz - 12)
                zo = 6
            ax_f.scatter(
                float(r["mean_C_cycle_pct"]),
                float(r["rec_median_pct"]),
                marker=smk, s=mk_sz,
                color=col if filled else "white",
                edgecolor="white" if filled else col,
                linewidth=0.45 if filled else 1.15,
                zorder=zo,
            )
        strat_handles.append(
            Line2D(
                [0], [0], marker=smk, linestyle="none", ms=4.8,
                markerfacecolor=DARK if filled else "white",
                markeredgecolor=DARK,
                markeredgewidth=0.95,
                label=slbl,
            )
        )

    # Crisp orange XJTU bracket connecting Terminal -> Sparse
    gs_x = ag_l[ag_l["dataset"] == "xjtu"].set_index("strategy")
    xt_x, yt_x = float(gs_x.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_x.loc["Terminal_sampling", "rec_median_pct"])
    xs_x, ys_x = float(gs_x.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_x.loc["Sparse_checkpoints", "rec_median_pct"])
    bx = 86.8
    ax_f.plot([xt_x - 2.2, bx, bx, xs_x - 2.2], [yt_x, yt_x, ys_x, ys_x], color=xjtu_col, lw=1.20, zorder=6)
    ax_f.annotate(
        "", xy=(xs_x - 2.0, ys_x), xytext=(bx + 0.4, ys_x),
        arrowprops=dict(arrowstyle="-|>", color=xjtu_col, lw=1.05, mutation_scale=7.5),
        zorder=6,
    )
    ax_f.text(
        bx - 2.2, 23.0,
        "XJTU:\n$-5.7\\%$\n$\\to 88.1\\%$",
        ha="right", va="center", fontsize=5.55, fontweight="bold", color=xjtu_col,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=7,
    )

    # R20 Zoomed Inset for C_cycle >= 90%
    ax_fz = ax_f.inset_axes([0.395, 0.445, 0.345, 0.445])
    ax_fz.set_facecolor("#fbfbfd")
    for ds, dlbl, col, mk in DS_META:
        gs_d = ag_l[ag_l["dataset"] == ds].set_index("strategy")
        xt, yt = float(gs_d.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_d.loc["Terminal_sampling", "rec_median_pct"])
        xs_, ys_ = float(gs_d.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_d.loc["Sparse_checkpoints", "rec_median_pct"])
        if zy0 <= yt <= zy1 and zy0 <= ys_ <= zy1:
            ax_fz.plot([xt, xs_], [yt, ys_], color=col, lw=0.75, ls=":", alpha=0.65, zorder=2)
    for sk, smk, slbl, sz, filled in strats:
        if sk not in ("Terminal_sampling", "Uniform_late", "Sparse_checkpoints"):
            continue
        for ds, dlbl, col, _ in DS_META:
            r = ag_l[(ag_l["dataset"] == ds) & (ag_l["strategy"] == sk)].iloc[0]
            xv, yv = float(r["mean_C_cycle_pct"]), float(r["rec_median_pct"])
            if zx0 <= xv <= zx1 and zy0 <= yv <= zy1:
                ax_fz.scatter(
                    xv, yv,
                    marker=smk, s=sz * 0.78,
                    color=col if filled else "white",
                    edgecolor="white" if filled else col,
                    linewidth=0.4 if filled else 1.05,
                    zorder=5 if filled else 4,
                )
    ax_fz.set_xlim(zx0, zx1)
    ax_fz.set_ylim(zy0, zy1)
    ax_fz.set_xticks([90, 95, 100])
    ax_fz.set_yticks([40, 60, 80, 100])
    ax_fz.tick_params(labelsize=5.2, pad=1.4, length=2.0)
    ax_fz.set_title("$C_{\\mathrm{cycle}} \\geq 90\\%$ zoom", fontsize=5.3, pad=2.0, color=DARK)
    ax_fz.yaxis.grid(True, color="#e0e0e0", lw=0.38, zorder=0)
    for sp in ("top", "right"):
        ax_fz.spines[sp].set_color("#888888")
        ax_fz.spines[sp].set_linewidth(0.55)
    for sp in ("left", "bottom"):
        ax_fz.spines[sp].set_color("#666666")
        ax_fz.spines[sp].set_linewidth(0.6)

    ax_f.axhline(0.0, color=GREY, ls=":", lw=0.7, zorder=1)
    ax_f.text(23.5, 112.5, "25% donors\n($C_{\\mathrm{par}}$ 93\u201398%)", ha="center", va="top", fontsize=5.55, color=DARK)
    ax_f.set_xlabel("Cumulative post-cutoff cycles $C_{\\mathrm{cycle}}$ (%)", fontsize=7.9)
    ax_f.set_ylabel("Coverage deficit recovered (%)", fontsize=8.0)
    ax_f.set_xlim(-4, 107)
    ax_f.set_ylim(-14, 115)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.yaxis.grid(True, zorder=0)
    ax_f.legend(
        handles=strat_handles, loc="lower left", bbox_to_anchor=(0.01, 0.14),
        frameon=True, facecolor="white", edgecolor=LIGHT_GREY, framealpha=0.92,
        fontsize=5.5, handletextpad=0.32, labelspacing=0.23, borderpad=0.26,
    )
    despine(ax_f)

    return save_fig(fig, "fig03")


def make_fig09_r20():
    """Main Fig. 6 (2-panel): legends placed cleanly below panels (a) and (b)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "pdf.fonttype": 42,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
    })

    cl = pd.read_csv(R3 / "cross_lab_harmonization_r3.csv")
    sub = cl[(cl["label"] == "SOH_rated") & (cl["model"] == "LightGBM")]
    cc = pd.read_csv(R3 / "crosslab_2x2_crosscal_r3.csv")
    cc_r = cc[cc["label"] == "SOH_rated"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(W2, 3.55),
        gridspec_kw={"width_ratios": [1.14, 0.96]},
    )
    fig.subplots_adjust(left=0.068, right=0.985, top=0.895, bottom=0.305, wspace=0.23)

    # --- Panel (a): Physical harmonization across ALL SIX directions ---
    panel(ax_a, "a", "Physical harmonization (6 transfer directions)", pad=6.5, fontsize=8.0)

    def pt_h(direction, config):
        r = sub[(sub["direction"] == direction) & (sub["config"] == config)].iloc[0]
        return float(r["rmse"]), float(r["cov_pooled_90"]), float(r["conf_width"])

    ax_a.axhspan(5.65, 17.50, color="#fbeae8", alpha=0.72, zorder=0)
    ax_a.text(20.9, 11.6, "Harmonized\n5.7\u201317.5%", ha="right", va="center", fontsize=5.8, color="#8f3028")

    arrows = [
        ("HUST->MATR", "Config1_Original_F2", "Config2_Dimless_CurveShift", BLUE, "HUST$\\to$MATR (F2 $\\to$ dimless)"),
        ("MATR->HUST", "Config1_Original_F2", "Config2_Dimless_CurveShift", SKY, "MATR$\\to$HUST (F2 $\\to$ dimless)"),
        ("HUST->TJU", "Config1_Original_HF1", "Config2_Dimless_Physical", VERMILION, "HUST$\\to$TJU (H_F1 $\\to$ dimless)"),
        ("TJU->HUST", "Config1_Original_HF1", "Config2_Dimless_Physical", PURPLE, "TJU$\\to$HUST (H_F1 $\\to$ dimless)"),
        ("HUST->XJTU", "Config1_UnitMatched_RawTime", "Config2_Dimless_Physical", GREEN, "HUST$\\to$XJTU (unit-match $\\to$ dimless)"),
        ("XJTU->HUST", "Config1_UnitMatched_RawTime", "Config2_Dimless_Physical", ORANGE, "XJTU$\\to$HUST (unit-match $\\to$ dimless)"),
    ]

    for direction, c0, c1, col, lbl in arrows:
        x0, y0, w0 = pt_h(direction, c0)
        x1, y1, w1 = pt_h(direction, c1)
        ax_a.scatter([x0], [y0], s=26 + 3.0 * w0, color="white", edgecolor=col, lw=1.3, zorder=4)
        ax_a.scatter([x1], [y1], s=26 + 3.0 * w1, color=col, edgecolor="white", lw=0.7, zorder=5, label=lbl)
        rad = 0.08 if direction != "XJTU->HUST" else -0.18
        ax_a.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, shrinkA=5.0, shrinkB=5.0, mutation_scale=8.5, connectionstyle=f"arc3,rad={rad}"),
            zorder=3,
        )

    ax_a.axhline(90.0, color=DARK, ls="--", lw=0.75, zorder=2)
    ax_a.text(3.35, 86.2, "Nominal 90% target", ha="left", va="top", fontsize=6.0, color=DARK)
    ax_a.text(20.9, 86.2, "Open: baseline  |  Filled: dimless", ha="right", va="top", fontsize=5.8, color=GREY)
    ax_a.set_xlabel("Cross-laboratory RMSE (pp)", fontsize=7.9)
    ax_a.set_ylabel("Pooled 90% coverage (%)", fontsize=7.9)
    ax_a.set_xlim(3.0, 21.3)
    ax_a.set_ylim(-5.5, 96.5)
    ax_a.yaxis.grid(True, zorder=0)

    # Legend cleanly BELOW panel (a) — 2 columns x 3 rows, freeing full interior
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.235),
        ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GREY,
        fontsize=5.55, handletextpad=0.35, columnspacing=0.95, labelspacing=0.32, borderpad=0.32,
    )
    despine(ax_a)

    # --- Panel (b): 2x2 Predictor vs. Width Decomposition for MATR<->HUST ---
    panel(ax_b, "b", "Predictor vs. width swap (MATR$\\leftrightarrow$HUST)", pad=6.5, fontsize=8.0)

    def pt_2x2(direction, p_fs, q_fs):
        r = cc_r[(cc_r["direction"] == direction) & (cc_r["predictor_featset"] == p_fs) & (cc_r["cal_quantile_from"] == q_fs)].iloc[0]
        return float(r["rmse"]), float(r["cov_pooled_90"]), float(r["conf_width"])

    for direction, col, d_lbl in (("HUST->MATR", BLUE, "HUST$\\to$MATR"), ("MATR->HUST", SKY, "MATR$\\to$HUST")):
        p_f2 = pt_2x2(direction, "F2", "F2")
        p_f2p = pt_2x2(direction, "F2+", "F2+")
        p_swap_w = pt_2x2(direction, "F2+", "F2")
        p_swap_n = pt_2x2(direction, "F2", "F2+")

        ax_b.annotate(
            "", xy=(p_f2p[0], p_f2p[1]), xytext=(p_f2[0], p_f2[1]),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, shrinkA=5.0, shrinkB=5.0, mutation_scale=8.5),
            zorder=4,
        )
        ax_b.annotate(
            "", xy=(p_swap_w[0], p_swap_w[1]), xytext=(p_f2[0], p_f2[1]),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.95, ls="--", shrinkA=4.5, shrinkB=4.5, mutation_scale=7.5),
            zorder=3,
        )
        ax_b.plot([p_f2[0], p_swap_n[0]], [p_f2[1], p_swap_n[1]], color=col, lw=0.95, ls=":", zorder=2)
        ax_b.plot([p_swap_w[0], p_f2p[0]], [p_swap_w[1], p_f2p[1]], color=col, lw=0.95, ls=":", zorder=2)

        ax_b.scatter([p_f2[0]], [p_f2[1]], s=28 + 2.8 * p_f2[2], color="white", edgecolor=col, lw=1.35, zorder=5)
        ax_b.scatter([p_f2p[0]], [p_f2p[1]], s=28 + 2.8 * p_f2p[2], color=col, edgecolor="white", lw=0.75, zorder=6)
        ax_b.scatter([p_swap_w[0]], [p_swap_w[1]], s=38, marker="D", color="white", edgecolor=col, lw=1.15, zorder=5)
        ax_b.scatter([p_swap_n[0]], [p_swap_n[1]], s=38, marker="D", color=col, edgecolor="white", lw=0.65, zorder=5)

    halo = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.86)
    ax_b.text(7.39, 68.5, "F2+ pred. at $W_{\\mathrm{F2}}$\n(65.9%, $W{=}14.8$)", ha="center", va="bottom", fontsize=5.75, color=BLUE, bbox=halo)
    ax_b.text(11.55, 49.8, "F2 / $W_{\\mathrm{F2}}$\n(46.4%)", ha="center", va="bottom", fontsize=5.7, color=BLUE, bbox=halo)
    ax_b.text(7.22, 16.2, "F2+ / $W_{\\mathrm{F2+}}$\n(18.8%, $W{=}5.1$)", ha="center", va="top", fontsize=5.65, color=BLUE, bbox=halo)
    ax_b.text(11.55, 6.2, "F2 at $W_{\\mathrm{F2+}}$\n(9.1%)", ha="center", va="top", fontsize=5.65, color=BLUE, bbox=halo)

    ax_b.text(8.18, 30.8, "MATR$\\to$HUST\nF2 (26.4%)", ha="center", va="bottom", fontsize=5.55, color="#1b6f9d", bbox=halo)
    ax_b.text(8.62, 11.2, "F2+ (12.5%)", ha="left", va="center", fontsize=5.55, color="#1b6f9d", bbox=halo)

    ax_b.text(
        0.97, 0.96,
        "Solid: F2$\\to$F2+ observed\nDashed: predictor swap\nDotted: width swap (no CP guar.)",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=5.6, color=DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=LIGHT_GREY, alpha=0.92),
    )

    dir_handles = [
        Line2D([0], [0], color=BLUE, lw=1.6, marker="o", ms=4.5, label="HUST$\\to$MATR"),
        Line2D([0], [0], color=SKY, lw=1.6, marker="o", ms=4.5, label="MATR$\\to$HUST"),
    ]
    # Symmetrically place panel (b) legend below panel (b)
    ax_b.legend(
        handles=dir_handles, loc="upper center", bbox_to_anchor=(0.50, -0.235),
        ncol=2, frameon=True, facecolor="white", edgecolor=LIGHT_GREY,
        fontsize=5.8, handletextpad=0.45, columnspacing=1.3, borderpad=0.32,
    )

    ax_b.set_xlabel("Cross-laboratory RMSE (pp)", fontsize=7.9)
    ax_b.set_ylabel("Pooled 90% coverage (%)", fontsize=7.9)
    ax_b.set_xlim(6.15, 12.65)
    ax_b.set_ylim(-2.0, 80.5)
    ax_b.yaxis.grid(True, zorder=0)
    despine(ax_b)

    return save_fig(fig, "fig09")


def main():
    make_fig03_r20()
    make_fig09_r20()
    print("Generated paper/fig03.pdf and paper/fig09.pdf + previews in scratch/qa_review_r20/")


if __name__ == "__main__":
    main()
