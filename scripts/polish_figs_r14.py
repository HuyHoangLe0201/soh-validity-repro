"""Revision 14 standalone polish for fig05, fig07, fig08, and fig09.

File mapping (current main/supp numbering):
  - paper/fig05.pdf -> Main Fig. 4 (MATR 70-policy SE concentration & batch share)
  - paper/fig07.pdf -> Main Fig. 5 (Cell-level/trajectory conformal cov. & online ACI)
  - paper/fig08.pdf -> Supp Fig. S4 (Remoteness scaling & LORO/LOCO/LOGO far-bin share)
  - paper/fig09.pdf -> Main Fig. 6 (Cross-lab accuracy-calibration trade-off)

Overwrites ONLY these four PDFs in paper/ (and saves preview PNGs under qa_review_r14/).
Does NOT touch fig01, fig02, fig03, fig04, fig06, or figS01.
"""
from __future__ import annotations
import os

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NEW = SC / "new_results"
MR = NEW / "major_rev"
R2 = NEW / "major_rev_r2"
R3 = NEW / "major_rev_r3"
PREV = SC / "qa_review_r14"
# PREV created lazily inside main() when writing outputs
sys.path.insert(0, str(SC / "major_rev"))
import redesign_figs_v3 as V3

V3.PREV = PREV

DARK = V3.DARK
BLUE = V3.BLUE
SKY = V3.SKY
GREY = V3.GREY
LIGHT_GREY = V3.LIGHT_GREY
VERMILION = V3.VERMILION
PURPLE = V3.PURPLE
GREEN = V3.GREEN
ORANGE = V3.ORANGE
WARM_BG = V3.WARM_BG
W2 = V3.W2
DS_META = V3.DS_META
DS_MAP = V3.DS_MAP
panel = V3.panel
hlab = V3.hlab
despine = V3.despine
save_fig = V3.save_fig


def make_fig05_r14():
    """Main Fig. 4: MATR 70-policy SE concentration & batch share."""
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

    # Clean callout in open white region below the Ridge curve (zero line crossing)
    ax.annotate(
        "Top 5 policies:\n75.8% (LGBM)\n37.8% (Ridge)",
        xy=(5.4, 37.8),
        xytext=(19.5, 42.0),
        ha="left",
        va="center",
        fontsize=5.65,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=LIGHT_GREY, lw=0.45),
        arrowprops=dict(arrowstyle="->", color=GREY, lw=0.6, shrinkA=2, shrinkB=2),
        zorder=6,
    )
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


def make_fig07_r14():
    """Main Fig. 5: Cell-level/trajectory coverage & Online ACI (PT-fixed)."""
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
            label=("Macro cov." if i == 1 else None),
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
    ax.set_ylim(24, 114)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", frameon=False, fontsize=5.2, ncol=4, bbox_to_anchor=(0.50, 1.02), columnspacing=0.9, handletextpad=0.35)
    despine(ax)

    ax = axes[1]
    panel(ax, "b", "Online ACI (PT-fixed, static S20 at $\\infty$)")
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


def make_fig08_r14():
    """Supp Fig. S4: Group remoteness scaling & LORO vs LOCO vs LOGO far-bin share."""
    dr = pd.read_csv(R2 / "distance_reference_audit.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.58), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.23, wspace=0.27)

    # (a) Group-shift error penalty vs remoteness r_g (13 definitions from archived CSV)
    ax = axes[0]
    panel(ax, "a", "Group-shift penalty vs. remoteness")
    rem_csv = Path(str(Path(__file__).resolve().parents[1] / "results" / "group_remoteness_p3_variants.csv"))
    rem = pd.read_csv(rem_csv)
    xs = rem["r_g"].astype(float).values
    ys = rem["p3_p2_ratio_lgbm"].astype(float).values
    for _, row in rem.iterrows():
        ds = str(row["dataset"]).lower()
        _, col, mk = DS_MAP[ds]
        ax.scatter(float(row["r_g"]), float(row["p3_p2_ratio_lgbm"]), s=34, color=col, marker=mk, edgecolor="white", lw=0.5, zorder=5)
    slope, ic = np.polyfit(np.log10(xs), np.log10(ys), 1)
    gx = np.logspace(np.log10(0.9), np.log10(35), 50)
    ax.plot(gx, 10 ** (ic + slope * np.log10(gx)), color=GREY, ls="--", lw=0.95, zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.75, 16.5)
    hlab(ax, 1.13, 0.90, "HUST id.", ha="left", va="center", fontsize=5.5)
    hlab(ax, 2.02, 5.10, "HUST clust.", ha="right", va="center", fontsize=5.5)
    hlab(ax, 2.18, 2.22, "MATR batch", ha="left", va="center", fontsize=5.5)
    hlab(ax, 1.14, 1.24, "MATR C/pol.", ha="left", va="center", fontsize=5.5)
    hlab(ax, 27.0, 9.7, "TJU C-rate", ha="right", fontsize=5.5)
    hlab(ax, 3.50, 6.40, "TJU temp.", ha="center", fontsize=5.5)
    hlab(ax, 6.3, 6.1, "TJU type", ha="left", fontsize=5.5)
    hlab(ax, 16.7, 3.70, "TJU clust.", ha="center", fontsize=5.5)
    hlab(ax, 6.8, 1.60, "XJTU", ha="left", fontsize=5.5)
    hlab(ax, 1.08, 11.8, f"log–log slope $\\beta = {slope:.2f}$", ha="left", fontsize=5.7, fontweight="bold")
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

    # (b) LORO vs LOCO vs LOGO far-bin share: P2 (safe) vs PT (shifted)
    ax = axes[1]
    panel(ax, "b", "Far-bin share: LORO vs. LOCO vs. LOGO")
    labels = ["MATR\nP2", "MATR\nPT", "HUST\nP2", "HUST\nPT", "XJTU\nP2", "XJTU\nPT", "TJU\nP2", "TJU\nPT"]
    xp = np.arange(len(labels))
    bw = 0.25
    for i, (rt, col, lbl) in enumerate((("LORO", GREY, "LORO"), ("LOCO", BLUE, "LOCO"), ("LOGO", GREEN, "LOGO"))):
        vals = []
        for ds in ("matr", "hust", "xjtu", "tju"):
            for pr in ("P2", "PT"):
                r = dr[(dr["dataset"] == ds) & (dr["protocol"] == pr) & (dr["ref_type"] == rt)]
                vals.append(float(r["far_share_pct"].iloc[0]) if not r.empty else 0.0)
        ax.bar(xp + (i - 1) * bw, vals, bw * 0.94, color=col, alpha=0.88, label=lbl, zorder=3)
    ax.axhline(33.3, color=DARK, ls="--", lw=0.7, label="33.3% nominal")
    ax.annotate(
        "HUST P2:\n98%$\\to$42%", xy=(2.25, 44.0), xytext=(2.18, 108.0), ha="center",
        fontsize=5.55, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.6, color=DARK),
    )
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=5.4)
    ax.set_ylabel("Rows in Far bin (%)")
    ax.set_ylim(0, 130)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=5.2, handletextpad=0.35, columnspacing=0.7)
    despine(ax)

    return save_fig(fig, "fig08")


def make_fig09_r14():
    """Main Fig. 6: Cross-laboratory accuracy-calibration trade-off."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "pdf.fonttype": 42,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
    })

    cl = pd.read_csv(R3 / "cross_lab_harmonization_r3.csv")
    sub = cl[(cl["label"] == "SOH_rated") & (cl["model"] == "LightGBM")]

    fig, ax = plt.subplots(figsize=(W2, 3.05))
    fig.subplots_adjust(left=0.078, right=0.985, top=0.955, bottom=0.165)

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

    ax.axhline(90.0, color=DARK, ls="--", lw=1.0)
    ax.text(21.15, 92.2, "Nominal 90% target", ha="right", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhspan(0, 25, color=WARM_BG, alpha=0.65, zorder=0)
    ax.text(21.15, 22.8, "Severe undercoverage (<25%)", ha="right", va="top", fontsize=6.5)

    legend_handles = []
    for dr, c0, c1, col, lbl in arrows:
        x0, y0, w0, _ = pt(dr, c0)
        x1, y1, w1, _ = pt(dr, c1)
        ax.scatter(x0, y0, s=max(26, w0 * 14.5), color="white", edgecolor=col, lw=1.4, zorder=4)
        ax.scatter(x1, y1, s=max(26, w1 * 14.5), color=col, edgecolor="white", lw=0.65, zorder=5)
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, shrinkA=5.0, shrinkB=5.0, alpha=0.9),
            zorder=3,
        )
        legend_handles.append(
            Line2D(
                [0], [0], marker="o", markersize=5.8, linestyle="none",
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.55,
                label=lbl,
            )
        )

    hx0, hy0, _, _ = pt("HUST->MATR", "Config1_Original_F2")
    hx1, hy1, _, _ = pt("HUST->MATR", "Config1_Original_F2p")
    tx0, ty0, _, _ = pt("HUST->TJU", "Config1_Original_HF1")
    tx1, ty1, _, _ = pt("HUST->TJU", "Config2_Dimless_Physical")

    hlab(ax, hx0 + 0.15, hy0 + 11.8, f"HUST$\\to$MATR F2\n({hx0:.2f} pp, {hy0:.1f}%)", ha="center", fontsize=6.7)
    hlab(ax, hx1 - 1.25, hy1 + 12.2, f"F2+ ({hx1:.2f} pp, {hy1:.1f}%)", ha="center", fontsize=6.7)
    hlab(ax, 19.65, 8.2, f"HUST$\\to$TJU raw\n({tx0:.2f} pp, {ty0:.1f}%)", ha="center", fontsize=6.1)
    hlab(ax, 4.95, 14.5, f"HUST$\\to$TJU dimless\n({tx1:.2f} pp, {ty1:.1f}%)", ha="center", fontsize=6.2)

    ax.set_xlabel("Point error: cross-laboratory test RMSE (pp, rated SOH)", fontsize=8.3)
    ax.set_ylabel("Reliability: source-calibrated 90% coverage (%)", fontsize=8.3)
    ax.set_xlim(3.0, 21.5)
    ax.set_ylim(-3, 106)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(
        handles=legend_handles, loc="upper right", ncol=2, frameon=False,
        fontsize=6.8, bbox_to_anchor=(0.99, 0.85), handletextpad=0.45, columnspacing=1.2,
    )
    ax.text(
        0.015, 0.96,
        "Open: original  |  Filled: F2+ / harmonized  |  Size $\\propto$ interval width (pp)",
        transform=ax.transAxes, fontsize=6.5, va="top",
    )
    despine(ax)

    return save_fig(fig, "fig09")


def main():
    print("=== Revision 14 Standalone Figure Polish (fig05, fig07, fig08, fig09) ===", flush=True)
    for name, fn in (
        ("fig05", make_fig05_r14),
        ("fig07", make_fig07_r14),
        ("fig08", make_fig08_r14),
        ("fig09", make_fig09_r14),
    ):
        iss = fn()
        print(f"  {name}: issues={iss}", flush=True)
        assert iss == [], f"Layout audit issues on {name}: {iss}"


if __name__ == "__main__":
    main()
