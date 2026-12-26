"""Revision 18 visual polish for fig03.pdf (Main Fig. 3) and fig07.pdf (Main Fig. 5).

Changes:
  - paper/fig03.pdf:
      * Keeps panels (a), (b), (c), and (e) intact.
      * Panel (d): adds a zoomed inset for p_late in [0, 5%] plotting fine-grained
        fixed-N0 LightGBM recovery from fine_dose_1pct_r17.csv (0, 0.1, 0.25, 0.5, 1, 2, 5%).
      * Panel (f): replaces the summary range bars with Deficit recovery (%) vs.
        Cumulative post-cutoff cycling C_cycle (%) for five fixed-5% acquisition
        strategies from aging_cost_strategies_r17.csv (LightGBM, PT-fixed).
  - paper/fig07.pdf:
      * Keeps panel (a) intact.
      * Updates panel (b) title to "Finite-width ACI under sparse and delayed feedback".

Writes ONLY paper/fig03.pdf and paper/fig07.pdf (plus previews in scratch/qa_review_r18/).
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
R3 = NEW / "major_rev_r3"
R4 = NEW / "major_rev_r4"
R17 = NEW / "major_rev_r17"

sys.path.insert(0, str(SC / "major_rev"))
import redesign_figs_v3 as V3

PREV = SC / "qa_review_r18"
# PREV created lazily inside main() when writing outputs
V3.PREV = PREV

DARK = V3.DARK
BLUE = V3.BLUE
VERMILION = V3.VERMILION
GREY = V3.GREY
LIGHT_GREY = V3.LIGHT_GREY
SAFE_BG = V3.SAFE_BG
W2 = V3.W2
DS_META = V3.DS_META
panel = V3.panel
hlab = V3.hlab
despine = V3.despine
save_fig = V3.save_fig


def make_fig03_r18():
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
        width_ratios=[1.02, 1.00, 1.08],
        left=0.072, right=0.976, top=0.888, bottom=0.090,
        wspace=0.45, hspace=0.42,
    )

    # Single shared top legend across all four datasets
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
                "$\\Delta_{\\mathrm{tgt}}{=}{-}0.06$",
                xy=(0.50, 4.95), xytext=(0.46, 1.55),
                ha="center", va="center", fontsize=6.0, color=DARK,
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

    # (d) Coverage dose-response (fixed n) + zoomed inset [0, 5%] from fine_dose_1pct_r17.csv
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

    # Compact style key nestled cleanly above the inset
    ax.text(
        0.96, 0.705,
        "Solid: prop. | Dashed: fixed-$N_0$",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=5.65, color=DARK,
    )

    # Zoomed inset for fixed-N0 p_late in [0, 5%]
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

    # (f) Recovery vs. cumulative post-cutoff cycling C_cycle (%) for 5 key strategies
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

    # Highlight the low-cycle / high-recovery Early-diverse 25% cluster
    ax_f.axvspan(20.5, 32.5, color=SAFE_BG, alpha=0.72, zorder=0)

    # Connect Terminal -> Sparse checkpoints subtly per dataset to expose trajectory-distribution gain
    for ds, dlbl, col, mk in DS_META:
        gs_d = ag_l[ag_l["dataset"] == ds].set_index("strategy")
        xt, yt = float(gs_d.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_d.loc["Terminal_sampling", "rec_median_pct"])
        xs_, ys_ = float(gs_d.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_d.loc["Sparse_checkpoints", "rec_median_pct"])
        ax_f.plot([xt, xs_], [yt, ys_], color=col, lw=0.85, ls=":", alpha=0.65, zorder=2)

    strat_handles = []
    for sk, smk, slbl, sz, filled in strats:
        for ds, dlbl, col, _ in DS_META:
            r = ag_l[(ag_l["dataset"] == ds) & (ag_l["strategy"] == sk)].iloc[0]
            ax_f.scatter(
                float(r["mean_C_cycle_pct"]),
                float(r["rec_median_pct"]),
                marker=smk, s=sz,
                color=col if filled else "white",
                edgecolor="white" if filled else col,
                linewidth=0.45 if filled else 1.15,
                zorder=5 if filled else 4,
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

    ax_f.axhline(0.0, color=GREY, ls=":", lw=0.7, zorder=1)
    ax_f.text(26.5, 111.5, "25% donors\n($C_{\\mathrm{par}}$ 93\u201398%)", ha="center", va="top", fontsize=5.65, color=DARK)
    ax_f.annotate(
        "XJTU:\n$-5.7\\%\\to 88.1\\%$",
        xy=(95.7, 42.0), xytext=(64.0, 26.0),
        ha="center", va="center", fontsize=5.65, color=DARK,
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.55, shrinkA=1, shrinkB=2),
    )
    ax_f.set_xlabel("Cumulative post-cutoff cycles $C_{\\mathrm{cycle}}$ (%)", fontsize=7.9)
    ax_f.set_ylabel("Coverage deficit recovered (%)", fontsize=8.0)
    ax_f.set_xlim(-4, 108)
    ax_f.set_ylim(-14, 115)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.yaxis.grid(True, zorder=0)
    ax_f.legend(
        handles=strat_handles, loc="lower left", bbox_to_anchor=(0.01, 0.14),
        frameon=True, facecolor="white", edgecolor=LIGHT_GREY, framealpha=0.92,
        fontsize=5.55, handletextpad=0.35, labelspacing=0.25, borderpad=0.28,
    )
    despine(ax_f)

    return save_fig(fig, "fig03")


def make_fig07_r18():
    """Main Fig. 5: Cell-level/trajectory coverage & Finite-width ACI (PT-fixed)."""
    hc = pd.read_csv(R2 / "hierarchical_conformal_v2.csv")
    aci = pd.read_csv(R3 / "aci_reconciled_r3.csv", dtype={"k_update": str})

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.70), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.072, right=0.985, top=0.80, bottom=0.23, wspace=0.27)

    ax = axes[0]
    panel(ax, "a", "Cell-level and trajectory coverage (LGBM, 90%)")
    items = [
        ("matr", "P2", "P2", "MATR\nP2"),
        ("hust", "P2", "P2", "HUST\nP2"),
        ("xjtu", "P2", "P2", "XJTU\nP2"),
        ("tju", "P2", "P2", "TJU\nP2"),
        ("xjtu", "P3_canonical", "P3_matched", "XJTU\nP3m"),
        ("tju", "P3_canonical", "P3_matched", "TJU\nP3m"),
    ]
    x = np.arange(len(items))
    bw = 0.28
    for i, (meth, col, lbl) in enumerate((("Pooled_Row", GREY, "Pooled p10"), ("Hierarchical_TwoLayer", BLUE, "Hier-2L p10"))):
        p10s, macs = [], []
        for ds, tp, cm, _ in items:
            r = hc[(hc["dataset"] == ds) & (hc["model"] == "LightGBM") & (hc["test_protocol"] == tp) & (hc["cal_mode"] == cm) & (hc["method"] == meth)].iloc[0]
            p10s.append(float(r["cov_p10_cell"]))
            macs.append(float(r["cov_macro_cell"]))
        off = -bw / 2 if i == 0 else bw / 2
        ax.bar(x + off, p10s, bw * 0.92, color=col, alpha=0.88, label=lbl, zorder=3)
        ax.scatter(
            x + off, macs, color=col, marker="D", s=16, edgecolor="white", lw=0.45, zorder=5,
            label=("Pooled macro" if i == 0 else "Hier-2L macro"),
        )
    for idx_i, (ds, tp, cm, _) in enumerate(items):
        rc = hc[(hc["dataset"] == ds) & (hc["model"] == "LightGBM") & (hc["test_protocol"] == tp) & (hc["cal_mode"] == cm) & (hc["method"] == "Cell_Max_Simultaneous")].iloc[0]
        ax.scatter(
            [idx_i], [float(rc["cov_trajectory"])], marker="*", s=44,
            color=VERMILION, edgecolor="white", lw=0.4, zorder=6,
            label=("CellMax traj." if idx_i == 0 else None),
        )
    ax.axhline(90.0, color=DARK, ls="--", lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([it[3] for it in items], fontsize=5.6)
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(24, 118)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", frameon=False, fontsize=4.85, ncol=3, bbox_to_anchor=(0.50, 1.03), columnspacing=0.75, handletextpad=0.28)
    despine(ax)

    ax = axes[1]
    panel(ax, "b", "Finite-width ACI under sparse and delayed feedback", fontsize=6.75)
    sp_ord = ["1", "10", "25", "50", "100", "inf"]
    ld_ord = ["0", "10", "25", "50", "100", "inf"]
    xk = np.arange(len(sp_ord))
    for ds, dlbl, col, mk in DS_META:
        gs = aci[(aci["dataset"] == ds) & (aci["protocol"] == "PT_fixed") & (aci["model"] == "LightGBM") & (aci["feedback_mode"] == "sparse_periodic")].set_index("k_update")
        gl = aci[(aci["dataset"] == ds) & (aci["protocol"] == "PT_fixed") & (aci["model"] == "LightGBM") & (aci["feedback_mode"] == "lag_delayed")].set_index("k_update")
        ax.plot(xk, [float(gs.loc[k, "cov_pooled_3seed"]) for k in sp_ord], color=col, marker=mk, ms=3.5, lw=1.25, ls="-", label=dlbl)
        ax.plot(xk, [float(gl.loc[d, "cov_pooled_3seed"]) for d in ld_ord], color=col, marker=mk, ms=2.9, lw=0.85, ls="--", mfc="white", mew=0.75)
    ax.axhline(90.0, color=DARK, ls="--", lw=0.75)
    ax.text(5.0, 91.5, "90% target", ha="right", va="bottom", fontsize=5.55)
    ax.text(0.08, 9.5, "Solid: sparse 1-in-$k$\nDashed: lag-delayed $d$", fontsize=5.55, va="bottom")
    ax.set_xticks(xk)
    ax.set_xticklabels(["1/0", "10", "25", "50", "100", "$\\infty$"], fontsize=6.0)
    ax.set_xlabel("Cadence $k$ / delay $d$ (cycles)")
    ax.set_ylabel("Pooled coverage (%)")
    ax.set_ylim(5, 98)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.3, bbox_to_anchor=(0.99, 0.89))
    despine(ax)

    return save_fig(fig, "fig07")


def main():
    print("=== Revision 18 Figure Polish ===", flush=True)
    print(f"  fig03: issues={make_fig03_r18()}", flush=True)
    print(f"  fig07: issues={make_fig07_r18()}", flush=True)


if __name__ == "__main__":
    main()
