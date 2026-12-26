"""Revision 32 Masterpiece Main Figures (fig02, fig03, fig05, fig07, fig09).

Preserves exact R26 design system (Okabe-Ito colorblind-safe palette, pure #000000
Times New Roman + STIX math, pdf.fonttype=42, zero Type-3 fonts, zero Rectangle/
FancyBboxPatch box-soup, >=5.95 pt font floor, audit=[]).

fig01.pdf (Main Fig. 1: Q1-Q5 Taxonomy & MATR Contrast) and all 4 Supplementary
Figures (figS01, fig04, fig06, fig08) are preserved unchanged from R26.

Main Figure Mapping (6-Figure Section-10 Narrative Architecture):
  Main Fig. 1 (fig01.pdf): Prediction-time information taxonomy (preserved from R26)
  Main Fig. 2 (fig02.pdf): Temporal generalization gap across 4 primary + independent SNL
  Main Fig. 3 (fig03.pdf): Causes — equal-budget Gamma_eq forest, personalized baselines, shift decomp.
  Main Fig. 4 (fig05.pdf): Dose-response, XJTU/SNL crossing bands (p_cross/p_robust), all-5-fold CIs
  Main Fig. 5 (fig07.pdf): Prospective causal vs. retrospective acquisition & aging-cost Pareto frontier
  Main Fig. 6 (fig09.pdf): Policy influence, non-HUST/HUST transfer, target cal curve & SNL scorecard
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("SOH_RESULTS_DIR", str(REPO_ROOT / "results")))
R32 = Path(os.environ.get("SOH_R32_DIR", str(RES)))
OUT_PDF_DIR = Path(os.environ.get("SOH_OUT_DIR", str(REPO_ROOT / "figures")))
OUT_PNG_DIR = Path(os.environ.get("SOH_PREV_DIR", str(REPO_ROOT / "previews")))
OUT_PDF_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import generate_all_figures as gf

# Redirect gf output dirs safely
gf.OUT_DIR = OUT_PDF_DIR
gf.PREV_DIR = OUT_PNG_DIR

BLACK = gf.BLACK
BLUE, BLUE_DARK = gf.BLUE, gf.BLUE_DARK
VERMILION, VERMILION_DARK = gf.VERMILION, gf.VERMILION_DARK
GREEN, GREEN_DARK = gf.GREEN, gf.GREEN_DARK
PURPLE = gf.PURPLE
ORANGE = gf.ORANGE
SKY = gf.SKY
SLATE, SLATE_BAR, SLATE_DARK = gf.SLATE, gf.SLATE_BAR, gf.SLATE_DARK
LIGHT_GREY, GRID_COL = gf.LIGHT_GREY, gf.GRID_COL
W2 = gf.W2

TEAL = "#007B8A"
AMBER = "#CC8400"
DS_COL = {"matr": BLUE, "hust": GREEN, "xjtu": VERMILION, "tju": PURPLE, "snl": TEAL}
DS_LBL = {"matr": "MATR", "hust": "HUST", "xjtu": "XJTU", "tju": "TJU", "snl": "SNL (5th)"}
DS_MK = {"matr": "o", "hust": "s", "xjtu": "^", "tju": "D", "snl": "P"}


def make_fig02_r32():
    """Main Fig. 2: Temporal generalization gap across 4 primary benchmarks + independent SNL."""
    gf.reset_rc()
    can = pd.read_csv(RES / "canonical_late40_metrics.csv")
    snl_fx = pd.read_csv(R32 / "snl_fixed_cycle_r32.csv")
    snl_mid = snl_fx[snl_fx["is_mid"]].copy()

    fig, axes = plt.subplots(1, 5, figsize=(W2, 2.48), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.990, top=0.735, bottom=0.225, wspace=0.105)

    models = [("Ridge", SLATE_DARK, "o", -0.21), ("LightGBM", BLUE, "s", -0.07),
              ("XGBoost", VERMILION, "^", 0.07), ("RandomForest", GREEN, "D", 0.21)]
    prots_4 = ["P0", "P2", "P3_canonical", "PT", "PT_fixed"]
    x_4 = np.arange(len(prots_4))
    xlbl_4 = ["P0", "P2", "P3", "PT", "PT\nfix"]

    for i, ds in enumerate(["matr", "hust", "xjtu", "tju", "snl"]):
        ax = axes[i]
        gf.despine(ax, left=(i == 0), bottom=True)
        ax.set_yscale("log")
        ax.set_ylim(0.14, 24.0)
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
        ax.get_yaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        gf.style_log_minor_ticks(ax, "y")
        ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
        if i > 0:
            ax.tick_params(axis="y", left=False, labelleft=False)

        if ds != "snl":
            ax.axvspan(2.50, 4.45, color=gf.WARM_BG, alpha=0.80, zorder=0)
            ax.axvline(2.50, color=VERMILION, lw=0.65, ls="--", alpha=0.65, zorder=1)
            for xv in (0.5, 1.5, 3.5):
                ax.axvline(xv, color=GRID_COL, lw=0.40, ls=":", alpha=0.8, zorder=1)
            sub = can[can["dataset"] == ds]
            lgb_p2 = float(sub[(sub.model == "LightGBM") & (sub.protocol == "P2")]["pooled_rmse"].iloc[0])
            lgb_pt = float(sub[(sub.model == "LightGBM") & (sub.protocol == "PT")]["pooled_rmse"].iloc[0])
            ratio = lgb_pt / lgb_p2
            for m, col, mk, dx in models:
                ys = [float(sub[(sub.model == m) & (sub.protocol == p)]["pooled_rmse"].iloc[0]) for p in prots_4]
                xd = x_4 + dx
                ax.vlines(xd, 0.14, ys, color=col, lw=0.80, alpha=0.38, zorder=2)
                ax.scatter(xd, ys, s=19, color=col, marker=mk, edgecolors="white", linewidths=0.35, zorder=5)
            ax.set_xticks(x_4)
            ax.set_xticklabels(xlbl_4, fontsize=6.4, linespacing=0.88)
            ax.set_xlim(-0.42, 4.42)
            gf.panel_title(ax, chr(ord("a") + i), f"{DS_LBL[ds]}", pad=12.0, fontsize=7.8)
            gf.hlab(ax, 2.0, 16.5, f"PT/P2 = {ratio:.2f}×", fontsize=6.2, ha="center", va="center", fontweight="bold")
            if ds == "hust":
                ax.annotate("", xy=(3.0 - 0.07, lgb_pt * 0.88), xytext=(3.0 - 0.07, lgb_p2 * 1.18),
                            arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.95), zorder=6)
                ax.text(2.83, 1.85, "20.43×", fontsize=6.1, color=BLACK, ha="right", va="center",
                        bbox=dict(boxstyle="square,pad=0.10", fc=gf.WARM_BG, ec="none", alpha=0.88), zorder=6)
            elif ds == "xjtu":
                ax.text(3.0, 0.92, "Ridge < trees\n(reversal)", fontsize=5.95, color=BLACK, ha="center", va="center",
                        bbox=dict(boxstyle="square,pad=0.12", fc=gf.WARM_BG, ec="none", alpha=0.90), zorder=6)
        else:
            # Independent SNL 5th confirmatory dataset: P2 vs PT-fixed at N0=300
            ax.axvspan(0.50, 1.45, color=gf.WARM_BG, alpha=0.80, zorder=0)
            ax.axvline(0.50, color=VERMILION, lw=0.65, ls="--", alpha=0.65, zorder=1)
            x_s = np.array([0.0, 1.0])
            lgb_p2 = float(snl_mid[snl_mid.model == "LightGBM"]["rmse_P2"].iloc[0])
            lgb_pt = float(snl_mid[snl_mid.model == "LightGBM"]["rmse_PTfixed"].iloc[0])
            ratio = lgb_pt / lgb_p2
            for m, col, mk, dx in models:
                r = snl_mid[snl_mid.model == m].iloc[0]
                ys = [float(r["rmse_P2"]), float(r["rmse_PTfixed"])]
                xd = x_s + dx * 0.85
                ax.vlines(xd, 0.14, ys, color=col, lw=0.80, alpha=0.38, zorder=2)
                ax.scatter(xd, ys, s=21, color=col, marker=mk, edgecolors="white", linewidths=0.35, zorder=5)
            ax.set_xticks(x_s)
            ax.set_xticklabels(["P2", "PT\nfix"], fontsize=6.4, linespacing=0.88)
            ax.set_xlim(-0.42, 1.42)
            gf.panel_title(ax, "e", "SNL (5th)", pad=12.0, fontsize=7.8)
            gf.hlab(ax, 0.5, 16.5, f"{ratio:.2f}×", fontsize=6.2, ha="center", va="center", fontweight="bold")
            ax.text(0.5, 0.42, "H1: 12/12\n(reversal)", fontsize=5.95, color=BLACK, ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)

    axes[0].set_ylabel("Late-life SOH RMSE (pp, log scale)", fontsize=7.8)
    handles = [Line2D([0], [0], color=col, ls="none", marker=mk, ms=4.6, mfc=col, mec="white", mew=0.35, label=m)
               for m, col, mk, _ in models]
    handles.append(Line2D([0], [0], color=VERMILION, ls="--", lw=0.75, label="Chronological boundary"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.525, 0.992), ncol=5, fontsize=6.5,
               handlelength=2.1, columnspacing=1.35, frameon=False)
    gf.save_fig(fig, "fig02")


def make_fig03_r32():
    """Main Fig. 3 (Central Figure): Equal-budget Gamma_eq forest, personalized baselines, shift decomp."""
    gf.reset_rc()
    uf = pd.read_csv(R32 / "unified_fixed_budget_factorial_r32.csv")
    snl_uf = pd.read_csv(R32 / "snl_unified_factorial_r32.csv")
    pers = pd.read_csv(R32 / "personalized_target_baselines_r32.csv")
    mech = pd.read_csv(R32 / "mechanistic_shift_decomp_r32.csv")

    fig = plt.figure(figsize=(W2, 4.95))
    gs = fig.add_gridspec(2, 2, left=0.145, right=0.985, top=0.905, bottom=0.095, hspace=0.40, wspace=0.31,
                          height_ratios=[1.22, 1.0])

    # Panel (a): Forest plot of exact-equal-budget Gamma_eq (fixed_N0: 4 primary + SNL, 4 models)
    ax_a = fig.add_subplot(gs[0, :])
    gf.despine(ax_a)
    sub_fx = uf[(uf.design == "cohort_equal_budget") & (uf.regime == "fixed_N0")].copy()
    rows_p = []
    for ds in ("hust", "tju", "snl", "xjtu", "matr"):
        for m in ("LightGBM", "XGBoost", "RandomForest", "Ridge"):
            if ds == "snl":
                r = snl_uf[snl_uf.model == m].iloc[0]
                rows_p.append((ds, m, float(r.Gamma), float(r.Gamma_lo), float(r.Gamma_hi), np.nan, np.nan))
            else:
                r = sub_fx[(sub_fx.dataset == ds) & (sub_fx.model == m)].iloc[0]
                rows_p.append((ds, m, float(r.Gamma), float(r.Gamma_lo), float(r.Gamma_hi), float(r.Gamma_sim_lo), float(r.Gamma_sim_hi)))

    y_pos = []
    cur = 0
    ylbls = []
    prev_ds = None
    sep_ys = []
    for ds, m, g, lo, hi, slo, shi in rows_p:
        if prev_ds is not None and ds != prev_ds:
            sep_ys.append(cur - 0.12)
            cur += 0.65
        y_pos.append(cur)
        ylbls.append(f"{DS_LBL[ds]} {m[:4] if m!='RandomForest' else 'RF'}")
        col = DS_COL[ds]
        # Simultaneous CI whisker (thin translucent)
        if np.isfinite(slo):
            ax_a.plot([slo, shi], [cur, cur], color=col, lw=0.85, alpha=0.50, solid_capstyle="butt", zorder=2)
        # Marginal 95% CI whisker (bold)
        ax_a.plot([lo, hi], [cur, cur], color=col, lw=2.1, solid_capstyle="round", zorder=3)
        ax_a.scatter([g], [cur], s=20, color=col, edgecolors="white", linewidths=0.45, zorder=4)
        cur += 1.0
        prev_ds = ds
    # Actually place horizontally: x = dataset-model? No, vertical forest is classic and ultra readable!
    # Wait: 20 rows in 2.4 in height is tight (~8.6pt/row) -> put 2 side-by-side cols inside top or filter to LGBM+Ridge (10 rows)!
    plt.close(fig)

    # Cleaner spacious layout: top row (a) 10-row forest (LGBM & Ridge x 5 datasets + XGB/RF as offset dots)
    # bottom-left (b) personalized target baselines vs Corner A (LGBM, fixed_N0)
    # bottom-right (c) tight-overlap mechanistic shift decomposition (LGBM)
    fig = plt.figure(figsize=(W2, 4.70))
    gs = fig.add_gridspec(2, 2, left=0.140, right=0.972, top=0.885, bottom=0.105, hspace=0.45, wspace=0.31,
                          height_ratios=[1.16, 1.0])

    ax_a = fig.add_subplot(gs[0, :])
    gf.despine(ax_a)
    ax_a.axvline(0.0, color=VERMILION, lw=0.9, ls="--", zorder=1)
    ax_a.axvspan(-0.5, 0.0, color=gf.ROSE_BG, alpha=0.65, zorder=0)
    ax_a.xaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)

    # Compact 10-row layout (5 datasets x 2 primary estimators + faint secondary markers for XGB/RF? Even cleaner: 2x5 horizontal!)
    y_coords, y_names = [], []
    ds_order = ["matr", "xjtu", "snl", "tju", "hust"]
    y_cur = 0.0
    m_meta = [("LightGBM", 0.0, "s", 1.0), ("Ridge", 0.34, "o", 0.72), ("XGBoost", -0.22, "^", 0.45), ("RandomForest", -0.44, "D", 0.45)]
    for ds in ds_order:
        y_coords.append(y_cur)
        y_names.append(f"{DS_LBL[ds]}")
        for m, dy, mk, al in m_meta:
            if ds == "snl":
                r = snl_uf[snl_uf.model == m].iloc[0]
                g, lo, hi, slo, shi = float(r.Gamma), float(r.Gamma_lo), float(r.Gamma_hi), np.nan, np.nan
            else:
                r = sub_fx[(sub_fx.dataset == ds) & (sub_fx.model == m)].iloc[0]
                g, lo, hi, slo, shi = float(r.Gamma), float(r.Gamma_lo), float(r.Gamma_hi), float(r.Gamma_sim_lo), float(r.Gamma_sim_hi)
            yy = y_cur + dy
            col = BLUE if m == "LightGBM" else (SLATE_DARK if m == "Ridge" else (VERMILION if m == "XGBoost" else GREEN))
            if np.isfinite(slo) and m in ("LightGBM", "Ridge"):
                ax_a.plot([slo, shi], [yy, yy], color=col, lw=0.9, alpha=0.48, zorder=2)
            ax_a.plot([lo, hi], [yy, yy], color=col, lw=1.9 if m in ("LightGBM", "Ridge") else 1.15, zorder=3)
            ax_a.scatter([g], [yy], s=22 if m in ("LightGBM", "Ridge") else 12, color=col, marker=mk,
                       edgecolors="white", linewidths=0.35, zorder=4)
            if m == "LightGBM":
                gf.hlab(ax_a, hi + 0.14, yy, f"+{g:.2f}", fontsize=6.0, ha="left", va="center")
            elif ds == "xjtu" and m == "Ridge":
                gf.hlab(ax_a, hi + 0.14, yy, f"+{g:.2f} [−0.01, +0.37]", fontsize=5.95, ha="left", va="center")
        if ds != "hust":
            ax_a.axhline(y_cur + 0.62, color=GRID_COL, lw=0.5, zorder=0)
        y_cur += 1.25

    ax_a.set_yticks(y_coords)
    ax_a.set_yticklabels(y_names, fontsize=7.0)
    ax_a.set_xlim(-0.45, 9.85)
    ax_a.set_ylim(-0.78, y_cur - 0.55)
    ax_a.set_xlabel(r"Equal-budget dominance margin $\Gamma_{\mathrm{eq}} = \min(B{-}A,\,D{-}C) - \max(|C{-}A|,\,|D{-}B|)$ (pp)", fontsize=7.4)
    gf.panel_title(ax_a, "a", "Unified exact-equal-budget factorial dominance (fixed-$N_0$, 15/16 sim. CI > 0; SNL H2: 4/4 > 0)", pad=6.0, fontsize=7.8)
    leg_a = [
        Line2D([0], [0], color=BLUE, marker="s", lw=1.9, ms=4.3, mec="white", mew=0.35, label="LightGBM (marg. + sim. 95% CI)"),
        Line2D([0], [0], color=SLATE_DARK, marker="o", lw=1.9, ms=4.3, mec="white", mew=0.35, label="Ridge (marg. + sim. 95% CI)"),
        Line2D([0], [0], color=VERMILION, marker="^", lw=1.15, ms=3.8, mec="white", mew=0.35, label="XGBoost (marg. 95% CI)"),
        Line2D([0], [0], color=GREEN, marker="D", lw=1.15, ms=3.6, mec="white", mew=0.35, label="RandomForest (marg. 95% CI)"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=4, fontsize=6.15,
               handlelength=1.8, columnspacing=1.1, frameon=False)

    # Panel (b): Personalized target-history baselines vs unpersonalized Corner A (LightGBM, fixed_N0)
    ax_b = fig.add_subplot(gs[1, 0])
    gf.despine(ax_b)
    ax_b.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    ds4 = ["matr", "hust", "xjtu", "tju"]
    xb = np.arange(len(ds4))
    methods_b = [
        ("Corner_A_late_nt", "Late non-tgt. (A)", BLUE, 0.0),
        ("Pers_MixedRidge", "MixedRidge", ORANGE, 0.0),
        ("Pers_LinearSlope", "Lin. slope", SLATE_BAR, 0.0),
        ("Pers_Intercept", "EB intercept", PURPLE, 0.0),
        ("D_self_pooled", "Self pooled", GREEN, 0.0),
    ]
    bw = 0.165
    for j, (mk, lbl, col, _) in enumerate(methods_b):
        vals = [float(pers[(pers.dataset == ds) & (pers.model == "LightGBM") & (pers.method == mk)]["rmse_pp"].iloc[0]) for ds in ds4]
        ax_b.bar(xb + (j - 2) * bw, vals, width=bw * 0.92, color=col, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([DS_LBL[ds] for ds in ds4], fontsize=6.8)
    ax_b.set_ylabel("Post-$N_0$ RMSE (pp)", fontsize=7.4)
    ax_b.set_ylim(0, 12.6)
    ax_b.legend(loc="upper center", ncol=3, fontsize=5.95, handlelength=0.95, columnspacing=0.65,
                handletextpad=0.35, bbox_to_anchor=(0.50, 1.00), frameon=False)
    gf.panel_title(ax_b, "b", "Corner A vs. personalized baselines (LGBM)", pad=5.5, fontsize=7.6)

    # Panel (c): Tight nonlinear propensity overlap shift decomposition (LightGBM)
    ax_c = fig.add_subplot(gs[1, 1])
    gf.despine(ax_c)
    ax_c.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    xc = np.arange(len(ds4))
    st_c = [
        ("Early_only", "Early only", SLATE_BAR),
        ("Early_label_reweight", "Label rew.", PURPLE),
        ("Early_feat_reweight_nonlinear", "NL feat. rew.", ORANGE),
        ("Early_joint_XY_matching", "Joint XY match", VERMILION),
        ("Actual_late_5pct", "Actual late 5%", BLUE),
    ]
    for j, (sk, lbl, col) in enumerate(st_c):
        vals = [float(mech[(mech.dataset == ds) & (mech.model == "LightGBM") & (mech.strategy == sk)]["rmse_tight_med"].iloc[0]) for ds in ds4]
        ax_c.bar(xc + (j - 2) * bw, vals, width=bw * 0.92, color=col, edgecolor="white", linewidth=0.35, label=lbl, zorder=3)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([DS_LBL[ds] for ds in ds4], fontsize=6.8)
    ax_c.set_ylabel("Tight-overlap RMSE (pp)", fontsize=7.4)
    ax_c.set_ylim(0, 5.25)
    ax_c.legend(loc="upper right", ncol=2, fontsize=5.95, handlelength=1.0, columnspacing=0.75, frameon=False)
    gf.panel_title(ax_c, "c", "Shift decomp. inside tight overlap (LGBM)", pad=5.5, fontsize=7.6)

    gf.save_fig(fig, "fig03")


def make_fig05_r32():
    """Main Fig. 4: Dose-response, XJTU & SNL crossing bands (p_cross/p_robust), all-5-fold retraining."""
    gf.reset_rc()
    rev = pd.read_csv(R32 / "ranking_reversal_inference_r32.csv")
    snl_d = pd.read_csv(R32 / "snl_dose_response_r32.csv")
    ret5 = pd.read_csv(R32 / "retrain_bootstrap_all5folds_r32.csv")

    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.52))
    fig.subplots_adjust(left=0.068, right=0.970, top=0.805, bottom=0.220, wspace=0.31)

    # Panel (a): XJTU Delta(p) = RMSE_LGBM(p) - RMSE_Ridge(p) with marginal & simultaneous 95% bands
    ax = axes[0]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    sub = rev[rev.dataset == "xjtu"].sort_values("p_late")
    xp = np.arange(len(sub))
    plbls = ["0", ".1", ".25", ".5", "1", "2", "5", "10", "25"]
    ax.axhline(0.0, color=BLACK, lw=0.75, ls="--", zorder=1)
    ax.fill_between(xp, sub.delta_sim_lo, sub.delta_sim_hi, color=VERMILION, alpha=0.14, lw=0, label="Sim. 95% band", zorder=2)
    ax.fill_between(xp, sub.delta_ci_lo, sub.delta_ci_hi, color=VERMILION, alpha=0.28, lw=0, label="Marg. 95% CI", zorder=3)
    gf.halo_plot(ax, xp, sub.delta_pp, color=VERMILION_DARK, lw=1.45, zorder=4)
    ax.scatter(xp, sub.delta_pp, s=16, color=VERMILION_DARK, edgecolors="white", linewidths=0.35, zorder=5)
    # Mark p_cross=0.5% (idx 3) and p_robust=1% (idx 4)
    ax.annotate(r"$p_{\mathrm{cross}}$" + "\n0.5%", xy=(3, float(sub.iloc[3].delta_pp)), xytext=(1.5, -1.65),
                fontsize=5.95, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=SLATE_DARK, lw=0.7), zorder=6)
    ax.annotate(r"$p_{\mathrm{robust}}$" + "\n1.0%", xy=(4, float(sub.iloc[4].delta_pp)), xytext=(6.2, -1.92),
                fontsize=5.95, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=VERMILION_DARK, lw=0.75), zorder=6)
    ax.set_xticks(xp)
    ax.set_xticklabels(plbls, fontsize=6.0)
    ax.set_xlabel("Late-stage share $p$ (%)", fontsize=7.3)
    ax.set_ylabel(r"$\Delta(p) = \mathrm{RMSE}_{\mathrm{LGBM}} - \mathrm{RMSE}_{\mathrm{Ridge}}$ (pp)", fontsize=7.0)
    ax.set_ylim(-2.35, 2.55)
    ax.legend(loc="upper right", fontsize=5.95, handlelength=1.2, frameon=False)
    gf.panel_title(ax, "a", "XJTU reversal ($N_0{=}150$)", pad=6.0, fontsize=7.7)

    # Panel (b): Independent SNL paired Delta(p) with marginal & simultaneous 95% bands + Equal-Chemistry curve
    ax = axes[1]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    snl_rev_path = R32 / "snl_ranking_reversal_inf_r35.csv"
    snl_rev = pd.read_csv(snl_rev_path)
    sp = snl_rev[snl_rev.estimand == "Pooled_cycles"].sort_values("p_late")
    se = snl_rev[snl_rev.estimand == "Equal_chemistry"].sort_values("p_late")
    xp2 = np.arange(len(sp))
    ax.axhline(0.0, color=BLACK, lw=0.75, ls="--", zorder=1)
    ax.fill_between(xp2, sp.delta_sim_lo, sp.delta_sim_hi, color=TEAL, alpha=0.14, lw=0, label="Sim. 95% (pool.)", zorder=2)
    ax.fill_between(xp2, sp.delta_ci_lo, sp.delta_ci_hi, color=TEAL, alpha=0.28, lw=0, label="Marg. 95% (pool.)", zorder=3)
    gf.halo_plot(ax, xp2, sp.delta_pp, color=TEAL, lw=1.45, zorder=4, label="Pooled cycles")
    ax.scatter(xp2, sp.delta_pp, s=15, color=TEAL, edgecolors="white", linewidths=0.35, zorder=5)
    gf.halo_plot(ax, xp2, se.delta_pp, color=SLATE_DARK, ls="--", lw=1.20, zorder=4, label="Equal chem.")
    ax.scatter(xp2, se.delta_pp, s=12, color=SLATE_DARK, marker="s", edgecolors="white", lw=0.3, zorder=5)
    ax.annotate(r"$p_{\mathrm{cross}}$" + "\n0.25%", xy=(2, float(sp.iloc[2].delta_pp)), xytext=(1.0, -1.70),
                fontsize=5.95, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=SLATE_DARK, lw=0.7), zorder=6)
    ax.annotate(r"$p_{\mathrm{robust}}$" + "\n1.0%", xy=(4, float(sp.iloc[4].delta_pp)), xytext=(6.2, -2.02),
                fontsize=5.95, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.75), zorder=6)
    ax.set_xticks(xp2)
    ax.set_xticklabels(plbls, fontsize=6.0)
    ax.set_xlabel("Late-stage share $p$ (%)", fontsize=7.3)
    ax.set_ylabel(r"$\Delta(p)$ (pp, SNL seed 0)", fontsize=7.0)
    ax.set_ylim(-2.45, 2.75)
    ax.legend(loc="upper right", fontsize=5.95, handlelength=1.2, frameon=False, labelspacing=0.22)
    gf.panel_title(ax, "b", "SNL exploratory crossing ($N_0{=}300$)", pad=6.0, fontsize=7.6)

    # Panel (c): All-5-fold retraining bootstrap absolute Delta_RMSE (B_tr=200, 0/200 invalid!)
    ax = axes[2]
    gf.despine(ax)
    ax.xaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    order_c = ["matr", "xjtu", "tju", "hust"]
    yc = np.arange(len(order_c))
    for i, ds in enumerate(order_c):
        r = ret5[ret5.dataset == ds].iloc[0]
        col = DS_COL[ds]
        ax.plot([float(r.abs_gain_ci_lo_pp), float(r.abs_gain_ci_hi_pp)], [i, i], color=col, lw=2.3, solid_capstyle="round", zorder=3)
        ax.scatter([float(r.abs_gain_med_pp)], [i], s=26, color=col, edgecolors="white", linewidths=0.45, zorder=4)
        gf.hlab(ax, float(r.abs_gain_ci_hi_pp) + 0.18, i, f"{float(r.abs_gain_med_pp):.2f} ({float(r.rec_med_pct):.0f}%)",
                fontsize=5.95, ha="left", va="center")
    ax.axvline(0.0, color=BLACK, lw=0.7, ls="--", zorder=1)
    ax.set_yticks(yc)
    ax.set_yticklabels([DS_LBL[ds] for ds in order_c], fontsize=6.8)
    ax.set_xlim(-0.3, 11.4)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(-0.6, 3.65)
    ax.set_xlabel(r"All-5-fold $\Delta_{\mathrm{RMSE}}$ (pp, $p{=}5\%$)", fontsize=7.3)
    gf.panel_title(ax, "c", "Retrain bootstrap ($B_{\\mathrm{tr}}{=}200$)", pad=6.0, fontsize=7.7)

    gf.save_fig(fig, "fig05")


def make_fig07_r32():
    """Main Fig. 5: Acquisition regimes (PreCal/CrossFit/Retro) & operational aging-cost Pareto frontier."""
    gf.reset_rc()
    op = pd.read_csv(R32 / "operational_cost_audit_r36.csv")

    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.58))
    fig.subplots_adjust(left=0.068, right=0.972, top=0.775, bottom=0.220, wspace=0.28)

    # Panel (a): q=1.0 LightGBM recovery % by policy across all 5 datasets
    ax = axes[0]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    pols_a = [
        ("Prosp_Immediate", "Immed.\n(P)", SLATE_BAR),
        ("Prosp_FixedStride_DevCal", "Stride\n(XF)", ORANGE),
        ("Prosp_FeatureDrift_DevCal", "Drift\n(XF)", VERMILION),
        ("Retro_Terminal", "Term.\n(oracle)", PURPLE),
        ("Retro_Sparse", "Sparse\n(oracle)", BLUE),
    ]
    ds5 = ["matr", "hust", "xjtu", "tju", "snl"]
    dx5 = [-0.24, -0.12, 0.0, 0.12, 0.24]
    xa = np.arange(len(pols_a))
    for xv in (0.5, 1.5, 2.5, 3.5):
        ax.axvline(xv, color=GRID_COL, lw=0.45, ls=":", zorder=1)
    for j, ds in enumerate(ds5):
        ys = [float(op[(op.dataset == ds) & (op.model == "LightGBM") & (op.q_donor == 1.0) & (op.policy == pk)]["rec_median_pct"].iloc[0]) for pk, _, _ in pols_a]
        xd = xa + dx5[j]
        ax.vlines(xd, 0.0, ys, color=DS_COL[ds], lw=0.95, alpha=0.45, zorder=2)
        ax.scatter(xd, ys, s=21, color=DS_COL[ds], marker=DS_MK[ds], edgecolors="white", linewidths=0.35, label=DS_LBL[ds], zorder=4)
    ax.axhline(0.0, color=BLACK, lw=0.70, ls="-", zorder=1)
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl, _ in pols_a], fontsize=6.0, linespacing=0.88)
    ax.set_xlim(-0.48, 4.48)
    ax.set_ylabel("Deficit recovery (%)", fontsize=7.4)
    ax.set_ylim(-14, 108)
    gf.panel_title(ax, "a", "Full donor pool ($q{=}1$)", pad=6.0, fontsize=7.7)

    # Panel (b): q=0.25 early-feature-diverse donors
    ax = axes[1]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    pols_b = [
        ("Prosp_Immediate", "Immed.\n(P)"),
        ("Prosp_Geometric", "Geom.\n(XF)"),
        ("Prosp_FeatureDrift_PreCal", "Drift\n(P)"),
        ("Retro_Terminal", "Term.\n(oracle)"),
        ("Retro_Sparse", "Sparse\n(oracle)"),
    ]
    xb = np.arange(len(pols_b))
    for xv in (0.5, 1.5, 2.5, 3.5):
        ax.axvline(xv, color=GRID_COL, lw=0.45, ls=":", zorder=1)
    for j, ds in enumerate(ds5):
        ys = [float(op[(op.dataset == ds) & (op.model == "LightGBM") & (op.q_donor == 0.25) & (op.policy == pk)]["rec_median_pct"].iloc[0]) for pk, _ in pols_b]
        xd = xb + dx5[j]
        ax.vlines(xd, 0.0, ys, color=DS_COL[ds], lw=0.95, alpha=0.45, zorder=2)
        ax.scatter(xd, ys, s=21, color=DS_COL[ds], marker=DS_MK[ds], edgecolors="white", linewidths=0.35, zorder=4)
    ax.axhline(0.0, color=BLACK, lw=0.70, ls="-", zorder=1)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in pols_b], fontsize=6.0, linespacing=0.88)
    ax.set_xlim(-0.48, 4.48)
    ax.set_ylim(-14, 108)
    gf.panel_title(ax, "b", "Diverse donors ($q{=}25\\%$)", pad=6.0, fontsize=7.7)

    # Panel (c): Operational aging-cost Pareto frontier C_op,cycle% vs recovery %
    ax = axes[2]
    gf.despine(ax)
    ax.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    for ds in ds5:
        sq1 = op[(op.dataset == ds) & (op.model == "LightGBM") & (op.q_donor == 1.0)]
        sq25 = op[(op.dataset == ds) & (op.model == "LightGBM") & (op.q_donor == 0.25)]
        for df_sub, mk_sz in ((sq1, 18), (sq25, 24)):
            cs = df_sub[df_sub.regime_label != "Retro_Oracle"]
            rt = df_sub[df_sub.regime_label == "Retro_Oracle"]
            ax.scatter(cs.C_op_cycle_pct, cs.rec_median_pct, s=mk_sz, color=DS_COL[ds], marker=DS_MK[ds],
                       edgecolors="white", linewidths=0.35, zorder=4)
            ax.scatter(rt.C_op_cycle_pct, rt.rec_median_pct, s=mk_sz, facecolors="white", edgecolors=DS_COL[ds],
                       marker=DS_MK[ds], linewidths=0.95, zorder=3)
    ax.axhline(0.0, color=BLACK, lw=0.65, ls=":", zorder=1)
    ax.set_xlabel(r"Operational cost $C_{\mathrm{op,cycle}}$ (%)", fontsize=7.2)
    ax.set_ylabel("Deficit recovery (%)", fontsize=7.3)
    ax.set_xlim(-4, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-14, 108)
    leg_c = [
        Line2D([0], [0], color=SLATE_DARK, marker="o", ls="none", ms=4.5, mfc=SLATE_DARK, mec="white", label="Online (P/XF)"),
        Line2D([0], [0], color=SLATE_DARK, marker="o", ls="none", ms=4.5, mfc="white", mec=SLATE_DARK, mew=0.95, label="Retro oracle"),
    ]
    ax.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.98, 0.14), fontsize=5.95, handletextpad=0.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    gf.panel_title(ax, "c", "Operational Pareto frontier", pad=6.0, fontsize=7.7)

    top_h = [Line2D([0], [0], color=DS_COL[ds], marker=DS_MK[ds], ls="none", ms=4.8, mfc=DS_COL[ds], mec="white", mew=0.35, label=DS_LBL[ds])
             for ds in ds5]
    fig.legend(handles=top_h, loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=5, fontsize=6.4,
               handlelength=1.8, columnspacing=1.25, frameon=False)
    gf.save_fig(fig, "fig07")


def make_fig09_r32():
    """Main Fig. 6: MATR policy influence curve, cross-lab transfer (non-HUST + HUST), cal recovery, SNL scorecard."""
    gf.reset_rc()
    inf_df = pd.read_csv(R32 / "matr_policy_influence_curve_r32.csv")
    xl_nh = pd.read_csv(R32 / "crosslab_nonhust_r32.csv")
    xl_h = pd.read_csv(RES / "cross_lab_harmonization_r3.csv")
    cal_c = pd.read_csv(R32 / "crosslab_target_cal_curve_r32.csv")

    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.58))
    fig.subplots_adjust(left=0.068, right=0.988, top=0.790, bottom=0.230, wspace=0.30)

    # Panel (a): MATR 70-policy sequential top-k removal influence curve
    ax = axes[0]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    sq = inf_df[inf_df["mode"] == "sequential_drop_top_k"].sort_values("k_or_rank")
    ax.axhline(0.0, color=BLACK, lw=0.75, ls="--", zorder=1)
    gf.halo_plot(ax, sq.k_or_rank, sq.pooled_L_minus_R, color=VERMILION, lw=1.4, label="Pooled", zorder=4)
    gf.halo_plot(ax, sq.k_or_rank, sq.balanced_L_minus_R, color=BLUE, ls="--", lw=1.25, label="Balanced", zorder=4)
    gf.halo_plot(ax, sq.k_or_rank, sq.macro_L_minus_R, color=GREEN, ls=":", lw=1.25, label="Macro", zorder=4)
    ax.scatter(sq.k_or_rank, sq.pooled_L_minus_R, s=15, color=VERMILION, edgecolors="white", lw=0.3, zorder=5)
    ax.annotate("Flips at $k{=}2$\n(−0.41 pp)", xy=(2, float(sq.iloc[2].pooled_L_minus_R)), xytext=(4.5, 0.42),
                fontsize=5.95, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=VERMILION_DARK, lw=0.7), zorder=6)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Top-$k$ policies dropped", fontsize=7.3)
    ax.set_ylabel("LGBM − Ridge RMSE (pp)", fontsize=7.2)
    ax.set_ylim(-1.15, 1.25)
    ax.legend(loc="upper right", fontsize=5.95, handlelength=1.4, frameon=False)
    gf.panel_title(ax, "a", "MATR 70-policy influence curve", pad=6.0, fontsize=7.6)

    # Panel (b): Cross-lab empirical 90% conformal coverage (non-HUST + HUST harmonized)
    ax = axes[1]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    h6 = xl_h[(xl_h.label == "SOH_rated") & (xl_h.model == "LightGBM") & (xl_h.config.str.startswith("Config2_Dimless_"))]
    nh6 = xl_nh[(xl_nh.model == "LightGBM") & (xl_nh.config == "Dimless_Harmonized")]
    bars = []
    for _, r in nh6.iterrows():
        bars.append((r.direction.replace("->", "→"), float(r.cov_pooled_90), float(r.conf_width), True))
    for _, r in h6.iterrows():
        bars.append((r.direction.replace("->", "→"), float(r.cov_pooled_90), float(r.conf_width), False))
    bars = sorted(bars, key=lambda x: x[1])
    yb = np.arange(len(bars))
    # Shorten labels nicely
    short_l = [b[0].replace("MATR", "M").replace("HUST", "H").replace("XJTU", "X").replace("TJU", "T").replace("SNL", "S") for b in bars]
    cols_b = [BLUE if b[3] else SLATE_BAR for b in bars]
    ax.barh(yb, [b[1] for b in bars], height=0.68, color=cols_b, edgecolor="white", lw=0.35, zorder=3)
    ax.axvline(90.0, color=VERMILION, lw=0.85, ls="--", zorder=4)
    ax.set_yticks(yb)
    ax.set_yticklabels(short_l, fontsize=6.0)
    ax.set_xlabel("Pooled 90% coverage (%)", fontsize=7.3)
    ax.set_xlim(0, 114)
    ax.set_ylim(-0.65, 12.15)
    gf.hlab(ax, 90.0, 11.78, "90% nom.", fontsize=5.95, ha="center", va="bottom")
    leg_b = [
        Line2D([0], [0], color=BLUE, lw=4.5, label="Non-HUST"),
        Line2D([0], [0], color=SLATE_BAR, lw=4.5, label="HUST-linked"),
    ]
    ax.legend(handles=leg_b, loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=5.95, handlelength=1.0, frameon=False)
    gf.panel_title(ax, "b", "Cross-lab transfer (12 dirs.)", pad=6.0, fontsize=7.6)

    # Panel (c): Target-domain calibration recovery curve m in {0, 1, 2, 5, 10, 20}
    ax = axes[2]
    gf.despine(ax)
    ax.yaxis.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    ax.axhline(90.0, color=BLACK, lw=0.75, ls="--", zorder=1)
    pair_sty = [("XJTU->TJU", "X→T", PURPLE, "o"), ("TJU->XJTU", "T→X", VERMILION, "^"),
                ("MATR->HUST", "M→H", BLUE, "s"), ("HUST->MATR", "H→M", GREEN, "D")]
    xm_vals = [0, 1, 2, 5, 10, 20]
    xm_idx = np.arange(len(xm_vals))
    for pdir, plbl, col, mk in pair_sty:
        sub = cal_c[cal_c.direction == pdir].sort_values("m_target_cal_cells")
        if len(sub) == 0:
            continue
        xs = [xm_vals.index(int(m)) for m in sub.m_target_cal_cells if int(m) in xm_vals]
        ys = [float(v) for m, v in zip(sub.m_target_cal_cells, sub.cov_pooled_med) if int(m) in xm_vals]
        if "cov_pooled_q025" in sub.columns:
            lo = [float(v) for m, v in zip(sub.m_target_cal_cells, sub.cov_pooled_q025) if int(m) in xm_vals]
            hi = [float(v) for m, v in zip(sub.m_target_cal_cells, sub.cov_pooled_q975) if int(m) in xm_vals]
            ax.fill_between(xs, lo, hi, color=col, alpha=0.10, lw=0, zorder=2)
        gf.halo_plot(ax, xs, ys, color=col, lw=1.35, zorder=4)
        ax.scatter(xs, ys, s=18, color=col, marker=mk, edgecolors="white", lw=0.35, label=plbl, zorder=5)
    ax.axvline(4, color=SLATE, lw=0.65, ls=":", zorder=1)
    gf.hlab(ax, 4.0, 42.0, "m≥9:\ncell-CP", fontsize=5.95, ha="center", va="center")
    ax.set_xticks(xm_idx)
    ax.set_xticklabels([str(v) for v in xm_vals], fontsize=6.4)
    ax.set_xlabel("Target calibration cells $m$", fontsize=7.3)
    ax.set_ylabel("Held-out pooled coverage (%)", fontsize=7.2)
    ax.set_ylim(0, 106)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), ncol=2, fontsize=5.95, handlelength=1.2, columnspacing=0.6, frameon=False)
    gf.panel_title(ax, "c", "Target calibration (4 dirs., 50 draws)", pad=6.0, fontsize=7.3)

    gf.save_fig(fig, "fig09")


def make_figS05_r35():
    """Supplementary Fig. S5: SNL cumulative budget B(t) and aging-cost-matched operational RMSE-cost curve."""
    curv_p = R32 / "budget_curves_snl_r35.csv"
    cm_p = R32 / "cost_matched_strat_snl_r36.csv"
    pa_p = R32 / "prospective_acquisition_r32.csv"
    if not (curv_p.exists() and cm_p.exists()):
        print("Skipping figS05 (R35/R36 diagnostics CSVs missing)", flush=True)
        return
    gf.reset_rc()
    curv = pd.read_csv(curv_p)
    cm = pd.read_csv(cm_p)
    cm = cm[cm.cap_type == "C_hours"].sort_values("cap_value")
    pa = pd.read_csv(pa_p)

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.58))
    fig.subplots_adjust(left=0.070, right=0.985, top=0.790, bottom=0.220, wspace=0.24)

    # Panel (a): Cumulative budget consumption B(t) vs post-cutoff elapsed hours
    ax = axes[0]
    gf.despine(ax)
    ax.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    styles = [
        ("Prosp_Immediate", "Immediate (global)", SLATE_BAR, ":"),
        ("Prosp_FixedStride_DevCal", "Stride DevCal (global)", ORANGE, "-."),
        ("Prosp_Geometric", "Geometric (global)", PURPLE, "--"),
        ("Prosp_FeatureDrift_PreCal", "Drift PreCal (global)", VERMILION, "-"),
        ("Prosp_FeatureDrift_PreCal_PropChem", "Drift PreCal (PropChem*)", TEAL, "-"),
    ]
    for pk, lbl, col, ls in styles:
        sub = curv[curv.policy == pk].sort_values("elapsed_hours")
        if len(sub) == 0:
            continue
        gf.halo_plot(ax, sub.elapsed_hours / 1000.0, sub.cum_budget_pct, color=col, ls=ls, lw=1.35, zorder=4, label=lbl)
    ax.axhline(100.0, color=BLACK, lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("Post-$N_0$ elapsed time per cell (1,000 h)", fontsize=7.3)
    ax.set_ylabel("Cumulative budget $B(t)$ (%)", fontsize=7.3)
    ax.set_xlim(-0.2, 10.3)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(-2, 108)
    ax.legend(loc="lower right", fontsize=5.95, handlelength=1.6, frameon=False, labelspacing=0.22)
    gf.panel_title(ax, "a", "SNL budget consumption ($q{=}1.0$)", pad=6.0, fontsize=7.7)

    # Panel (b): Aging-cost-matched operational RMSE vs realized C_op (40k-150k cell-h caps)
    ax = axes[1]
    gf.despine(ax)
    ax.grid(True, color=GRID_COL, lw=0.42, zorder=0)
    pol_sty = [
        ("Geometric", "Geometric", TEAL, "o"),
        ("FixedStride_DevCal", "Stride DevCal", ORANGE, "s"),
        ("Drift_PreCal", "Drift PreCal", VERMILION, "^"),
    ]
    for pk, lbl, col, mk in pol_sty:
        sub = cm[cm.policy == pk].sort_values("cap_value")
        ax.plot(sub.C_op_global / 1000.0, sub.rmse_global, color=col, lw=1.0, ls="--", alpha=0.82, zorder=3)
        ax.scatter(sub.C_op_global / 1000.0, sub.rmse_global, s=24, facecolors="white", edgecolors=col,
                   marker=mk, linewidths=0.95, zorder=4)
        ax.plot(sub.C_op_strat / 1000.0, sub.rmse_strat, color=col, lw=1.35, ls="-", zorder=4)
        ax.scatter(sub.C_op_strat / 1000.0, sub.rmse_strat, s=24, color=col, marker=mk,
                   edgecolors="white", linewidths=0.4, zorder=5)
    snl_pa = pa[(pa.dataset == "snl") & (pa.model == "LightGBM") & (pa.q_donor == 1.0)]
    r_term = float(snl_pa[snl_pa.policy == "Retro_Terminal"]["rmse_median"].iloc[0])
    r_spar = float(snl_pa[snl_pa.policy == "Retro_Sparse"]["rmse_median"].iloc[0])
    ax.axhline(r_term, color=PURPLE, lw=0.75, ls=":", zorder=1)
    ax.axhline(r_spar, color=BLACK, lw=0.75, ls=":", zorder=1)
    ax.text(161.0, r_term + 0.05, f"Term. {r_term:.2f}", fontsize=6.0, color=PURPLE, ha="right", va="bottom")
    ax.text(161.0, r_spar - 0.06, f"Sparse {r_spar:.2f}", fontsize=6.0, color=BLACK, ha="right", va="top")

    leg_b = [
        Line2D([0], [0], color=TEAL, marker="o", lw=1.25, ms=4.0, label="Geometric"),
        Line2D([0], [0], color=ORANGE, marker="s", lw=1.25, ms=4.0, label="Stride DevCal"),
        Line2D([0], [0], color=VERMILION, marker="^", lw=1.25, ms=4.0, label="Drift PreCal"),
        Line2D([0], [0], color=SLATE_DARK, lw=1.25, ls="-", marker="o", ms=3.8, mfc=SLATE_DARK, label="PropChem*"),
        Line2D([0], [0], color=SLATE_DARK, lw=1.0, ls="--", marker="o", ms=3.8, mfc="white", label="Global"),
    ]
    ax.legend(handles=leg_b, loc="upper right", ncol=2, fontsize=6.0, handlelength=1.45,
              columnspacing=0.65, labelspacing=0.22, frameon=False)
    ax.set_xlabel(r"Realized operational cost $C_{\mathrm{op}}$ (1,000 cell-h)", fontsize=7.2)
    ax.set_ylabel("Post-$N_0$ RMSE (pp)", fontsize=7.3)
    ax.set_xlim(25, 165)
    ax.set_xticks([40, 80, 120, 160])
    ax.set_ylim(1.65, 4.45)
    gf.panel_title(ax, "b", "Cost-matched SNL stratification*", pad=6.0, fontsize=7.7)

    gf.save_fig(fig, "figS05")


def main():
    print("=== Generating Revision 35 Figures (fig02, fig03, fig05, fig07, fig09, figS05) ===", flush=True)
    make_fig02_r32()
    make_fig03_r32()
    make_fig05_r32()
    make_fig07_r32()
    make_fig09_r32()
    make_figS05_r35()
    print(f"DONE -> {OUT_PDF_DIR}", flush=True)


if __name__ == "__main__":
    main()
