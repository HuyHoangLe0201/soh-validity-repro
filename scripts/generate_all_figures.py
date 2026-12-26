"""Unified Revision 26 Publication Figure Suite (all 10 figures: 6 main + 4 supplementary).

Generates vector PDFs with native TrueType font embedding (pdf.fonttype=42, zero Type-3
fonts, selectable text) at exact IEEE Access full-page width (W2 = 6.989 in), using pure
#000000 Times New Roman + STIX math typography and the Okabe-Ito colorblind-safe palette.

Paper figure mapping:
  Main Fig. 1  -> fig01.pdf  (Evaluation timelines Q1-Q5/B + MATR late-40% contrast)
  Main Fig. 2  -> fig02.pdf  (Protocol RMSE map across 4 datasets and 4 estimators)
  Main Fig. 3  -> fig03.pdf  (6-panel factorial, controls, dose, donors, aging-cost)
  Main Fig. 4  -> fig05.pdf  (MATR 70-policy SE concentration & batch share)
  Main Fig. 5  -> fig07.pdf  (Cell/trajectory conformal coverage & finite-width ACI)
  Main Fig. 6  -> fig09.pdf  (Cross-lab harmonization & 2x2 predictor/width swap)
  Supp Fig. S1 -> figS01.pdf (5-dataset contiguous block-split sweep)
  Supp Fig. S2 -> fig04.pdf  (Matched S_sat vs hybrid gain & cohort matching gain)
  Supp Fig. S3 -> fig06.pdf  (Canonical LGBM - Ridge delta & batch-corr. Type-I error)
  Supp Fig. S4 -> fig08.pdf  (13-point group remoteness & LORO/LOCO/LOGO far-bin share)

Environment overrides (optional, for running outside the companion repo root):
  SOH_RESULTS_DIR  Directory containing archived CSVs (default: <repo>/results)
  SOH_OUT_DIR      Output directory for PDF files     (default: <repo>/figures)
  SOH_PREV_DIR     Output directory for 300-DPI PNGs  (default: <repo>/previews)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr, t as student_t

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("SOH_RESULTS_DIR", str(REPO_ROOT / "results")))
OUT_DIR = Path(os.environ.get("SOH_OUT_DIR", str(REPO_ROOT / "figures")))
PREV_DIR = Path(os.environ.get("SOH_PREV_DIR", str(REPO_ROOT / "previews")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)
# ---------------------------------------------------------------------------
# Unified Publication Design System (Okabe-Ito + Times New Roman + Pure Black)
# ---------------------------------------------------------------------------
BLACK = "#000000"
BLUE = "#0072B2"       # MATR / LightGBM / Primary focal
BLUE_DARK = "#004C77"
VERMILION = "#D55E00"  # XJTU / Test / Reversal focal
VERMILION_DARK = "#9E4400"
GREEN = "#009E73"      # HUST / RandomForest
GREEN_DARK = "#006B4E"
PURPLE = "#CC79A7"     # TJU / Cross-domain train
ORANGE = "#E69F00"     # Observed target / secondary
SKY = "#2E9FDF"        # MATR->HUST secondary (deepened for print contrast)
SLATE = "#64748B"      # Ridge / Pooled baseline lines & markers
SLATE_BAR = "#94A3B8"  # Neutral baseline bars so focal BLUE bars pop
SLATE_DARK = "#475569"
LIGHT_GREY = "#CBD5E1"
GRID_COL = "#E5EAF0"
WARM_BG = "#FCF3EC"
COOL_BG = "#F2F6FB"
SAFE_BG = "#EDF8F3"
ROSE_BG = "#FDF0EF"
ALT_ROW = "#F7F9FC"

W2 = 6.989  # Exact IEEE Access \textwidth (in)

DS_META = [
    ("matr", "MATR", BLUE, "o"),
    ("hust", "HUST", GREEN, "s"),
    ("xjtu", "XJTU", VERMILION, "^"),
    ("tju", "TJU", PURPLE, "D"),
]
DS_MAP = {k: (lbl, col, mk) for k, lbl, col, mk in DS_META}

BASE_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "legend.labelcolor": BLACK,
    "font.size": 7.4,
    "axes.titlesize": 8.1,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.68,
    "ytick.major.width": 0.68,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "grid.color": GRID_COL,
    "grid.alpha": 0.90,
    "grid.linewidth": 0.42,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.unicode_minus": True,
}
plt.rcParams.update(BASE_RC)


def reset_rc():
    plt.rcParams.update(BASE_RC)


def u_minus(s: str) -> str:
    return re.sub(r"(?<![A-Za-z$\\])-(?=\d)", "\u2212", s)


def despine(ax, left: bool = True, bottom: bool = True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(BLACK)
        ax.spines[sp].set_linewidth(0.72)


def panel_title(ax, tag: str, title: str, pad: float = 6.0, fontsize: float = 8.1):
    ax.set_title(
        f"({tag}) {title}",
        loc="left",
        fontweight="bold",
        pad=pad,
        fontsize=fontsize,
        color=BLACK,
    )


def hlab(ax, x, y, s: str, fontsize: float = 6.2, ha: str = "left", va: str = "center",
         fontweight: str = "normal", halo_lw: float = 2.2, zorder: int = 10, **kw):
    t = ax.text(
        x, y, u_minus(s),
        color=BLACK,
        fontsize=fontsize,
        ha=ha,
        va=va,
        fontweight=fontweight,
        zorder=zorder,
        **kw,
    )
    t.set_path_effects([pe.withStroke(linewidth=halo_lw, foreground="white")])
    return t


def halo_plot(ax, x, y, color, ls="-", lw=1.45, halo_extra=1.25, zorder=4, **kw):
    line = ax.plot(x, y, color=color, ls=ls, lw=lw, zorder=zorder, **kw)[0]
    line.set_path_effects([
        pe.Stroke(linewidth=lw + halo_extra, foreground="white"),
        pe.Normal(),
    ])
    return line


def draw_zoom_box(ax, x0, x1, y0, y1, color=SLATE, lw=0.72, ls="--", zorder=2):
    """Draw a dashed zoom region using a closed polyline (zero Rectangle patches)."""
    return ax.plot(
        [x0, x1, x1, x0, x0],
        [y0, y0, y1, y1, y0],
        color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="butt",
    )


def gradient_fill_between(ax, x, y0, y1, color, max_alpha: float = 0.14,
                          n_layers: int = 12, zorder: int = 1):
    """Pure-vector vertical gradient fade using nested translucent fill_between strata."""
    y0_arr = np.broadcast_to(np.asarray(y0, dtype=float), np.asarray(x, dtype=float).shape)
    y1_arr = np.broadcast_to(np.asarray(y1, dtype=float), np.asarray(x, dtype=float).shape)
    per_alpha = max_alpha / float(n_layers)
    for k in range(n_layers):
        frac = 0.90 * k / max(1, n_layers - 1) if n_layers > 1 else 0.0
        ax.fill_between(x, y0_arr + frac * (y1_arr - y0_arr), y1_arr,
                        color=color, alpha=per_alpha, lw=0, zorder=zorder)


def style_inset_ax(ax_in, spine_color: str = SLATE_DARK, lw: float = 0.66):
    """Apply unified crisp gallery styling to inset zoom axes."""
    ax_in.set_facecolor("white")
    ax_in.set_zorder(10)
    ax_in.yaxis.grid(True, color=GRID_COL, lw=0.38, zorder=0)
    ax_in.tick_params(labelsize=6.0, pad=1.5, length=2.1, width=0.55, color=spine_color)
    for sp in ("top", "right", "left", "bottom"):
        ax_in.spines[sp].set_color(spine_color)
        ax_in.spines[sp].set_linewidth(lw)


def style_log_minor_ticks(ax, axis: str = "y"):
    """Refine engraved minor ticks on log axes for publication crispness."""
    ax.tick_params(axis=axis, which="minor", length=1.55, width=0.44, color="#64748B")


def inset_corner_data(ax, inset_bounds, fx: float, fy: float) -> tuple[float, float]:
    """Convert a corner (fx, fy) in [0,1]^2 of an inset_axes box to parent data coords."""
    x0, y0, w, h = inset_bounds
    pt_axes = (x0 + fx * w, y0 + fy * h)
    dx, dy = ax.transData.inverted().transform(ax.transAxes.transform(pt_axes))
    return float(dx), float(dy)


def audit_fig(fig, min_font_pt: float = 5.95, overlap_tol_px: float = 1.0, clip_tol_px: float = 2.5):
    """Check font floor, canvas clipping, and text overlaps (including tick & legend labels)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.bbox
    entries = []

    def _collect(artist, check_overlap: bool = True):
        if artist is None or not artist.get_visible():
            return
        txt = artist.get_text().strip()
        if not txt:
            return
        bb = matplotlib.text.Text.get_window_extent(artist, renderer=renderer)
        if bb.width <= 0 or bb.height <= 0:
            return
        entries.append((txt, float(artist.get_fontsize()), bb, check_overlap))

    for t in fig.texts:
        _collect(t)
    for ax in fig.get_axes():
        for t in ax.texts:
            _collect(t)
        _collect(ax.title)
        if ax.axison:
            _collect(ax.xaxis.label)
            _collect(ax.yaxis.label)
            for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
                _collect(lbl, check_overlap=False)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for lt in leg.get_texts():
                _collect(lt, check_overlap=False)
    for leg in fig.legends:
        if leg.get_visible():
            for lt in leg.get_texts():
                _collect(lt, check_overlap=False)

    issues = []
    for txt, fsize, bb, _ in entries:
        if fsize < min_font_pt - 1e-6:
            issues.append(f"[MIN-FONT]: '{txt[:28]}' size={fsize:.2f}pt (<{min_font_pt}pt)")
        if (
            bb.x0 < fig_bb.x0 - clip_tol_px
            or bb.x1 > fig_bb.x1 + clip_tol_px
            or bb.y0 < fig_bb.y0 - clip_tol_px
            or bb.y1 > fig_bb.y1 + clip_tol_px
        ):
            issues.append(f"[CLIPPED]: '{txt[:28]}' outside figure bounds")

    ov = [(t, bb) for t, _, bb, chk in entries if chk]
    for i in range(len(ov)):
        t1, b1 = ov[i]
        sb1 = Bbox.from_extents(b1.x0 + overlap_tol_px, b1.y0 + overlap_tol_px,
                                b1.x1 - overlap_tol_px, b1.y1 - overlap_tol_px)
        if sb1.width <= 0 or sb1.height <= 0:
            continue
        for j in range(i + 1, len(ov)):
            t2, b2 = ov[j]
            sb2 = Bbox.from_extents(b2.x0 + overlap_tol_px, b2.y0 + overlap_tol_px,
                                    b2.x1 - overlap_tol_px, b2.y1 - overlap_tol_px)
            if sb2.width <= 0 or sb2.height <= 0:
                continue
            if sb1.overlaps(sb2):
                issues.append(f"[OVERLAP]: '{t1[:24]}' <-> '{t2[:24]}'")
    return issues


def save_fig(fig, name: str):
    """Enforce pure black text, export native TrueType vector PDF + 300-DPI PNG, and audit."""
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text():
            t.set_color(BLACK)
    out_pdf = OUT_DIR / f"{name}.pdf"
    out_png = PREV_DIR / f"{name}.png"
    issues = audit_fig(fig)
    fig.savefig(out_pdf, format="pdf", facecolor="white")
    fig.savefig(out_png, format="png", dpi=300, facecolor="white")
    plt.close(fig)

    t3 = -1
    try:
        import fitz
        doc = fitz.open(str(out_pdf))
        t3 = sum(1 for pg in doc for f in pg.get_fonts() if "Type3" in str(f[2]))
        doc.close()
    except ImportError:
        pass
    print(f"  [{name:6s}] {out_pdf.stat().st_size:7,d} B | type3={t3} | audit={issues}", flush=True)
    return issues


# ---------------------------------------------------------------------------
# MAIN FIG. 1 (fig01.pdf): Evaluation Timelines + MATR Late-40% Contrast
# ---------------------------------------------------------------------------
def make_fig01():
    reset_rc()
    can = pd.read_csv(RESULTS_DIR / "canonical_late40_metrics.csv")
    f22 = pd.read_csv(RESULTS_DIR / "factorial_2x2_effects.csv")
    cm = can[can["dataset"] == "matr"]
    f_lgb = f22[(f22["dataset"] == "matr") & (f22["model"] == "LightGBM") & (f22["scale"] == "pooled")].iloc[0]
    f_rdg = f22[(f22["dataset"] == "matr") & (f22["model"] == "Ridge") & (f22["scale"] == "pooled")].iloc[0]

    def gval(prot, model):
        return float(cm[(cm["protocol"] == prot) & (cm["model"] == model)]["pooled_rmse"].iloc[0])

    fig = plt.figure(figsize=(W2, 3.12))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.48, 1.0],
        wspace=0.22, left=0.012, right=0.986, top=0.880, bottom=0.140,
    )

    # Panel (a): Open-canvas trajectory timelines with SOH degradation silhouette
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-0.62, 7.05)
    ax.axis("off")
    panel_title(ax, "a", "Evaluation questions as trajectory information timelines", pad=7.5, fontsize=8.1)

    x_strip = 0.07
    x_lbl = 0.22
    x_tr_lbl = 2.84
    x0, xcut, x1 = 3.00, 6.56, 9.74

    leg_items = [
        Line2D([0], [0], color=BLUE, lw=4.0, solid_capstyle="round", label="Non-target train"),
        Line2D([0], [0], color=PURPLE, lw=4.0, solid_capstyle="round", label="Other-domain train"),
        Line2D([0], [0], color=ORANGE, lw=4.0, solid_capstyle="round", label="Observed target labels"),
        Line2D([0], [0], color=VERMILION, lw=4.0, solid_capstyle="round", marker="o",
               markersize=4.1, markerfacecolor=VERMILION, markeredgecolor="white",
               markeredgewidth=0.65, label="Test (with $x_t$)"),
        Line2D([0], [0], color="#94A3B8", lw=1.6, ls="--", label="Withheld late life"),
        Line2D([0], [0], color="#94A3B8", lw=1.6, ls=":", label="Unused target history"),
    ]
    ax.legend(
        handles=leg_items, loc="upper center", bbox_to_anchor=(0.512, 1.048),
        ncol=3, frameon=False, fontsize=6.1, handlelength=1.55, columnspacing=1.22,
        labelspacing=0.26, handletextpad=0.48,
    )

    # Miniature SOH degradation silhouette above header ruler
    u_all = np.linspace(0.0, 1.0, 120)
    u_cut = (xcut - x0) / (x1 - x0)
    y_base_sil = 5.47
    soh_y = lambda u: 5.95 - 0.10 * u - 0.34 * (u ** 3.6)
    u_pre = np.linspace(0.0, u_cut, 60)
    u_post = np.linspace(u_cut, 1.0, 60)
    x_pre = x0 + u_pre * (x1 - x0)
    x_post = x0 + u_post * (x1 - x0)
    gradient_fill_between(ax, x_pre, y_base_sil, soh_y(u_pre), BLUE, max_alpha=0.14, n_layers=12, zorder=1)
    gradient_fill_between(ax, x_post, y_base_sil, soh_y(u_post), VERMILION, max_alpha=0.15, n_layers=12, zorder=1)
    ax.plot([x0, x1], [y_base_sil, y_base_sil], color=LIGHT_GREY, lw=0.48, zorder=2)
    ax.plot(x_pre, soh_y(u_pre), color=BLUE, lw=1.40, solid_capstyle="round", zorder=3)
    ax.plot(x_post, soh_y(u_post), color=VERMILION, lw=1.40, solid_capstyle="round", zorder=3)
    ax.scatter([xcut], [soh_y(u_cut)], s=18, facecolor="white", edgecolor=BLACK, lw=0.90, zorder=5)
    ax.text(x0 - 0.12, 5.74, "SOH", ha="right", va="center", fontsize=6.05, fontweight="bold")
    ax.text(x0 + 0.05, 6.01, "100%", ha="left", va="bottom", fontsize=6.0)
    ax.text(x1 - 0.02, 5.66, "~80%", ha="right", va="bottom", fontsize=6.0)
    ax.text(xcut, 6.01, "Cutoff", ha="center", va="bottom", fontsize=6.1, fontweight="bold")

    # Column header rule + Early/Late labels
    ax.plot([x0, x1], [5.14, 5.14], color=BLACK, lw=0.80, zorder=2)
    ax.plot([x0, x0], [5.08, 5.14], color=BLACK, lw=0.70, zorder=2)
    ax.plot([xcut, xcut], [5.08, 5.20], color=BLACK, lw=0.70, zorder=2)
    ax.plot([x1, x1], [5.08, 5.14], color=BLACK, lw=0.70, zorder=2)
    ax.text((x0 + xcut) / 2, 5.21, "Early degradation", ha="center", va="bottom",
            fontsize=6.15, fontweight="bold")
    ax.text((xcut + x1) / 2, 5.21, "Late degradation", ha="center", va="bottom",
            fontsize=6.15, fontweight="bold")
    ax.plot([xcut, xcut], [0.22, soh_y(u_cut) - 0.04], color=SLATE, ls=":", lw=0.82, zorder=1)

    def draw_seg(xa, xb, y, color, lw=4.3, ls="-", cap="round", zorder=3):
        ax.plot([xa, xb], [y, y], color=color, lw=lw, ls=ls, solid_capstyle=cap, zorder=zorder)

    def draw_test_dot(x, y, zorder=5):
        ax.scatter([x], [y], s=19, color=VERMILION, edgecolor="white", linewidth=0.72, zorder=zorder)

    specs = [
        ("Q1", "Interp.",     None,    None),
        ("Q2", "Calib.",      None,    None),
        ("Q3", "Unseen cell", None,    None),
        ("Q4", "Group/xfer",  COOL_BG, PURPLE),
        ("Q5", "Temporal",    WARM_BG, VERMILION),
        ("B",  "Stress",      WARM_BG, VERMILION),
    ]

    for i, (qid, sublbl, bg, accent) in enumerate(specs):
        yc = 4.68 - i * 0.79
        y_oth = yc + 0.155
        y_tgt = yc - 0.155

        if bg is not None:
            ax.axhspan(
                yc - 0.355, yc + 0.355, xmin=0.008, xmax=0.986,
                color=bg, alpha=0.88 if qid != "B" else 0.58, zorder=0, lw=0,
            )
        if accent is not None:
            ax.plot([x_strip, x_strip], [yc - 0.30, yc + 0.30], color=accent, lw=2.35,
                    solid_capstyle="round", zorder=2)
        else:
            ax.plot([x_strip, x_strip], [yc - 0.30, yc + 0.30], color=BLUE, lw=1.65,
                    alpha=0.38, solid_capstyle="round", zorder=2)

        if qid == "Q3":
            ax.plot([0.14, 9.84], [yc - 0.395, yc - 0.395], color="#94A3B8", ls="--", lw=0.68, zorder=1)
        else:
            ax.plot([0.14, 9.84], [yc - 0.395, yc - 0.395], color=GRID_COL, lw=0.55, zorder=0)

        ax.text(x_lbl, yc + 0.01, qid, ha="left", va="center", fontsize=7.15, fontweight="bold")
        ax.text(x_lbl + 0.56, yc + 0.01, sublbl, ha="left", va="center", fontsize=6.05)
        ax.text(x_tr_lbl, y_oth, "Other", ha="right", va="center", fontsize=6.05)
        ax.text(x_tr_lbl, y_tgt, "Target", ha="right", va="center", fontsize=6.05)

        pad_r = 0.05  # account for rounded caps visually matching [x0, x1]
        if qid == "Q1":
            draw_seg(x0 + pad_r, x1 - pad_r, y_oth, BLUE)
            edges = np.linspace(x0, x1, 9)
            for k in range(8):
                is_te = k in (2, 5, 6)
                draw_seg(edges[k], edges[k + 1] - 0.038, y_tgt, VERMILION if is_te else ORANGE, cap="butt")
                if is_te:
                    draw_test_dot(0.5 * (edges[k] + edges[k + 1] - 0.038), y_tgt)
        elif qid == "Q2":
            draw_seg(x0 + pad_r, x1 - pad_r, y_oth, BLUE)
            draw_seg(x0 + pad_r, xcut - 0.09, y_tgt, ORANGE)
            draw_seg(xcut + 0.09, x1 - pad_r, y_tgt, VERMILION)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "Q3":
            draw_seg(x0 + pad_r, x1 - pad_r, y_oth, BLUE)
            draw_seg(x0 + pad_r, x1 - pad_r, y_tgt, VERMILION)
            draw_test_dot(0.5 * (x0 + xcut), y_tgt)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "Q4":
            draw_seg(x0 + pad_r, x1 - pad_r, y_oth, PURPLE)
            draw_seg(x0 + pad_r, x1 - pad_r, y_tgt, VERMILION)
            draw_test_dot(0.5 * (x0 + xcut), y_tgt)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "Q5":
            draw_seg(x0 + pad_r, xcut - 0.09, y_oth, BLUE)
            draw_seg(xcut + 0.09, x1 - pad_r, y_oth, "#94A3B8", lw=1.65, ls="--", cap="butt")
            draw_seg(x0 + pad_r, xcut - 0.09, y_tgt, ORANGE)
            draw_seg(xcut + 0.09, x1 - pad_r, y_tgt, VERMILION)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)
        elif qid == "B":
            draw_seg(x0 + pad_r, xcut - 0.09, y_oth, BLUE)
            draw_seg(xcut + 0.09, x1 - pad_r, y_oth, "#94A3B8", lw=1.65, ls="--", cap="butt")
            draw_seg(x0 + pad_r, xcut - 0.09, y_tgt, "#94A3B8", lw=1.6, ls=":", cap="butt")
            draw_seg(xcut + 0.09, x1 - pad_r, y_tgt, VERMILION)
            draw_test_dot(0.5 * (xcut + x1), y_tgt)

    # Bottom cycle-progression arrow
    ax.annotate(
        "", xy=(x1, 0.22), xytext=(x0, 0.22),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=BLACK, lw=0.75),
    )
    ax.text(0.5 * (x0 + x1), -0.02, "Cycle progression (early $\\rightarrow$ late)", ha="center", va="center", fontsize=6.15)
    ax.text(0.14, -0.43,
            "Q5 and corner B evaluate contemporaneous estimation with current-cycle inputs $x_t$ (not forecasting).",
            ha="left", va="center", fontsize=6.0)

    # Panel (b): MATR late-40% RMSE contrast with architectural vertical delta bracket
    ax2 = fig.add_subplot(gs[1])
    panel_title(ax2, "b", "MATR late-40% RMSE (pp)", pad=7.5, fontsize=8.1)
    x_pos = np.array([0.0, 1.0, 2.0, 3.35, 4.45])
    lgb_v = [gval("P0", "LightGBM"), float(f_lgb["C"]), gval("P2", "LightGBM"),
             gval("P3_canonical", "LightGBM"), gval("PT", "LightGBM")]
    rdg_v = [gval("P0", "Ridge"), float(f_rdg["C"]), gval("P2", "Ridge"),
             gval("P3_canonical", "Ridge"), gval("PT", "Ridge")]
    bw = 0.345

    ax2.axvspan(2.68, 5.42, color=WARM_BG, alpha=0.88, zorder=0, lw=0)
    ax2.axvline(2.68, color=SLATE, ls="--", lw=0.70, zorder=1)
    # Blue dotted baseline from Q3 P2 across to the delta bracket
    xb = 5.08
    ax2.plot([x_pos[2] + bw / 2, xb + 0.06], [lgb_v[2], lgb_v[2]],
             color=BLUE, ls=":", lw=0.82, alpha=0.75, zorder=2)

    ax2.bar(x_pos - bw / 2, rdg_v, bw, color=SLATE_BAR, alpha=0.88,
            edgecolor="white", linewidth=0.50, label="Ridge", zorder=3)
    lgb_bars = ax2.bar(x_pos + bw / 2, lgb_v, bw, color=BLUE, alpha=0.96,
                       edgecolor="white", linewidth=0.50, label="LightGBM", zorder=3)
    lgb_bars[4].set_edgecolor(BLUE_DARK)
    lgb_bars[4].set_linewidth(0.85)

    for k, (xp, rv, lv) in enumerate(zip(x_pos, rdg_v, lgb_v)):
        rx_off = -0.055 if k == 3 else 0.0
        lx_off = 0.055 if k == 3 else 0.0
        hlab(ax2, xp - bw / 2 + rx_off, rv + 0.18, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.0, halo_lw=1.7)
        hlab(ax2, xp + bw / 2 + lx_off, lv + 0.18, f"{lv:.2f}", ha="center", va="bottom",
             fontsize=6.2, fontweight="bold", halo_lw=1.7)

    # Vertical delta jump bracket at right margin from P2 (2.84) to PT (7.01) with top/bottom caps
    ax2.plot([x_pos[4] + bw + 0.04, xb + 0.06], [lgb_v[4], lgb_v[4]], color=BLUE, lw=0.75, zorder=4)
    ax2.plot([xb - 0.10, xb + 0.06], [lgb_v[2], lgb_v[2]], color=BLUE, lw=0.75, zorder=4)
    ax2.annotate(
        "", xy=(xb, lgb_v[4]), xytext=(xb, lgb_v[2]),
        arrowprops=dict(arrowstyle="<->,head_length=0.28,head_width=0.14", color=BLUE, lw=0.95),
        zorder=5,
    )
    ratio_matr = lgb_v[4] / lgb_v[2]
    diff_matr = round(lgb_v[4], 2) - round(lgb_v[2], 2)
    # Sleek borderless vertical-blue-accent editorial callout
    ax2.plot([3.10, 3.10], [9.35, 10.45], color=BLUE, lw=2.1, solid_capstyle="round", zorder=7)
    ax2.text(
        3.26, 9.90,
        f"PT/P2 = {ratio_matr:.2f}×\n(+{diff_matr:.2f} pp)",
        ha="left", va="center",
        fontsize=6.15, fontweight="bold", linespacing=1.22,
        zorder=7,
    )
    ax2.annotate(
        "", xy=(xb, lgb_v[4] + 0.14), xytext=(4.80, 9.88),
        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.13", lw=0.75,
                        color=BLUE, connectionstyle="arc3,rad=-0.20"),
        zorder=6,
    )

    ax2.text(1.02, 12.28, "Within-domain\nevaluation", ha="center", va="top",
             fontsize=6.2, fontweight="bold")
    ax2.text(4.02, 12.28, "Group or\ntemp. shift", ha="center", va="top",
             fontsize=6.2, fontweight="bold")
    ax2.plot([-0.22, 2.34], [10.95, 10.95], color=LIGHT_GREY, lw=0.78, solid_capstyle="round", zorder=2)
    ax2.plot([2.96, 5.16], [10.95, 10.95], color=BLUE, lw=1.05, alpha=0.72, solid_capstyle="round", zorder=2)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["Q1\n(P0)", "Q2\n(C)", "Q3\n(P2)", "Q4\n(P3)", "Q5\n(PT)"], fontsize=6.65)
    ax2.set_ylabel("Pooled RMSE (pp)", fontsize=7.9)
    ax2.set_ylim(0, 12.60)
    ax2.set_xlim(-0.55, 5.42)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.tick_params(axis="y", labelsize=6.8)
    ax2.yaxis.grid(True, zorder=0)
    ax2.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(-0.01, 0.842),
               fontsize=6.35, handlelength=1.25, columnspacing=0.9)
    despine(ax2)

    return save_fig(fig, "fig01")


# ---------------------------------------------------------------------------
# MAIN FIG. 2 (fig02.pdf): Protocol RMSE Map (4 Datasets x 4 Estimators)
# ---------------------------------------------------------------------------
def make_fig02():
    reset_rc()
    can = pd.read_csv(RESULTS_DIR / "canonical_late40_metrics.csv")
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.52), sharey=True)
    fig.subplots_adjust(left=0.070, right=0.988, top=0.77, bottom=0.20, wspace=0.095)

    prots = [
        ("PR_5fold_strat", "PR"),
        ("P0", "P0"),
        ("P2", "P2"),
        ("P3_canonical", "P3"),
        ("PT", "PT"),
        ("PT_fixed", "PT\nfix"),
    ]
    x_pos = np.array([0.0, 0.86, 1.72, 2.98, 3.84, 4.70])
    mstyles = [
        ("Ridge",        SLATE,     "o", "--", -0.145, True),
        ("LightGBM",     BLUE,      "s", "-",  -0.050, True),
        ("XGBoost",      VERMILION, "^", "-.",  0.050, False),
        ("RandomForest", GREEN,     "D", ":",   0.145, True),
    ]

    for idx, (ax, (ds, dlbl, _, _)) in enumerate(zip(axes, DS_META)):
        sub = can[can["dataset"] == ds]
        ax.axvspan(2.35, 5.22, color=WARM_BG, alpha=0.86, zorder=0, lw=0)
        ax.axvline(2.35, color=SLATE, ls="--", lw=0.68, zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.14, 28.0)
        ax.set_yticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
        ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10"], fontsize=6.8)
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        style_log_minor_ticks(ax, "y")
        ax.yaxis.grid(True, which="major", zorder=0)

        p2_lgb = float(sub[(sub["protocol"] == "P2") & (sub["model"] == "LightGBM")]["pooled_rmse"].iloc[0])
        pt_lgb = float(sub[(sub["protocol"] == "PT") & (sub["model"] == "LightGBM")]["pooled_rmse"].iloc[0])
        ratio = pt_lgb / p2_lgb

        # HUST focal guide highlighting the 20.43x P2 -> PT cliff with ribbon + arrow + direct label
        if ds == "hust":
            xc_cliff = 2.62
            ax.fill_between([2.55, 2.69], p2_lgb, pt_lgb, color=BLUE, alpha=0.075, lw=0, zorder=1)
            ax.plot([1.72 - 0.050, xc_cliff], [p2_lgb, p2_lgb],
                    color=BLUE, ls=":", lw=0.78, alpha=0.72, zorder=2)
            ax.plot([xc_cliff, 3.84 - 0.050], [pt_lgb, pt_lgb],
                    color=BLUE, ls=":", lw=0.78, alpha=0.72, zorder=2)
            ax.annotate(
                "", xy=(xc_cliff, pt_lgb), xytext=(xc_cliff, p2_lgb),
                arrowprops=dict(arrowstyle="<->,head_length=0.25,head_width=0.13",
                                color=BLUE, lw=0.95),
                zorder=4,
            )
            ax.plot([2.29, 2.54], [1.85, 1.85], color=BLUE, lw=0.75, alpha=0.78, zorder=4)
            hlab(ax, 2.24, 1.85, f"{ratio:.2f}×", ha="right", va="center",
                 fontsize=6.05, fontweight="bold", halo_lw=1.8)

        for mname, col, mk, ls, dx, filled in mstyles:
            ys = [float(sub[(sub["protocol"] == pk) & (sub["model"] == mname)]["pooled_rmse"].iloc[0])
                  for pk, _ in prots]
            is_lgb = (mname == "LightGBM")
            lw = 1.60 if is_lgb else 1.12
            ms = 3.9 if is_lgb else 3.45
            zo = 5 if is_lgb else (4 if mname == "XGBoost" else 3)
            xd = x_pos + dx
            mfc = col if filled else "white"
            mec = "white" if filled else col
            mew = 0.50 if filled else 0.95
            halo_plot(ax, xd[:3], ys[:3], color=col, ls=ls, lw=lw, halo_extra=0.85, zorder=zo,
                      marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew, label=mname if idx == 0 else None)
            halo_plot(ax, xd[3:], ys[3:], color=col, ls=ls, lw=lw, halo_extra=0.85, zorder=zo,
                      marker=mk, ms=ms, mfc=mfc, mec=mec, mew=mew)

        # XJTU focal cue highlighting dataset-specific tree-ridge reversal at PT-fix
        if ds == "xjtu":
            rdg_ptfix = float(sub[(sub["protocol"] == "PT_fixed") & (sub["model"] == "Ridge")]["pooled_rmse"].iloc[0])
            ax.annotate(
                "Ridge < trees",
                xy=(4.70 - 0.145, rdg_ptfix * 0.92),
                xytext=(3.75, 1.38),
                ha="center", va="center", fontsize=6.05,
                arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.13",
                                color=SLATE_DARK, lw=0.68, shrinkA=1, shrinkB=2.5),
                zorder=7,
            )

        ax.text(0.86, 23.0, "Within-domain", ha="center", va="top", fontsize=6.05)
        ax.text(3.78, 23.0, "Group/temp.", ha="center", va="top", fontsize=6.05)
        # Sleek borderless header callout underlined by crisp accent rule
        ax.text(3.78, 14.2, f"PT/P2 = {ratio:.2f}×", ha="center", va="center",
                fontsize=6.2, fontweight="bold", zorder=7)
        ax.plot([2.72, 4.84], [10.4, 10.4],
                color=BLUE if ds == "hust" else LIGHT_GREY,
                lw=1.40 if ds == "hust" else 0.85, solid_capstyle="round", zorder=6)
        if idx == 0:
            ax.set_ylabel("Pooled RMSE (pp, log scale)", fontsize=7.9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in prots], fontsize=6.5, linespacing=0.88)
        ax.tick_params(axis="x", pad=2.5)
        ax.set_xlim(-0.46, 5.22)
        panel_title(ax, "abcd"[idx], dlbl, pad=5.5, fontsize=8.2)
        despine(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.530, 0.968),
        frameon=False, fontsize=7.2, handlelength=2.3, columnspacing=1.8, handletextpad=0.5,
    )
    return save_fig(fig, "fig02")


# ---------------------------------------------------------------------------
# MAIN FIG. 3 (fig03.pdf): 6-Panel Coverage, Controls, Dose, Donors, Aging-Cost
# ---------------------------------------------------------------------------
def make_fig03():
    reset_rc()
    f22 = pd.read_csv(RESULTS_DIR / "factorial_2x2_effects.csv")
    f22p = f22[f22["scale"] == "pooled"]
    ctrl = pd.read_csv(RESULTS_DIR / "late40_multiseed_controls_all.csv")
    dose = pd.read_csv(RESULTS_DIR / "late40_multiseed_dose_all_r3.csv")
    fix = pd.read_csv(RESULTS_DIR / "fixed_cycle_dose_response.csv")
    fine = pd.read_csv(RESULTS_DIR / "fine_dose_1pct_r17.csv")
    don_5 = pd.read_csv(RESULTS_DIR / "donor_late40_p05_r4.csv")
    pro = pd.read_csv(RESULTS_DIR / "donor_fixedN0_p05_r4.csv")
    pro_act = pro[pro["eligibility"] == "active_at_N0"]
    aging = pd.read_csv(RESULTS_DIR / "aging_cost_strategies_r17.csv")

    fig = plt.figure(figsize=(W2, 5.96))
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.94, 1.26],
        width_ratios=[1.02, 1.00, 1.12],
        left=0.068, right=0.985, top=0.896, bottom=0.080,
        wspace=0.40, hspace=0.40,
    )

    ds_handles = [
        Line2D([0], [0], color=col, marker=mk, ms=5.2, mec="white", mew=0.55, lw=1.75, label=dlbl)
        for _, dlbl, col, mk in DS_META
    ]
    fig.legend(
        handles=ds_handles, loc="upper center", bbox_to_anchor=(0.525, 0.968),
        ncol=4, frameon=False, fontsize=8.4, handlelength=2.4, columnspacing=2.4,
    )

    # (a) Factorial interaction plots for MATR and HUST
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.14)
    for j, (ds, ttl) in enumerate((("matr", "MATR"), ("hust", "HUST"))):
        ax = fig.add_subplot(gs_a[0, j])
        r = f22p[(f22p["dataset"] == ds) & (f22p["model"] == "LightGBM")].iloc[0]
        halo_plot(ax, [0, 1], [float(r["B"]), float(r["A"])], color=BLUE, ls="-", lw=1.55,
                  halo_extra=0.9, marker="s", ms=4.5, mec="white", mew=0.55,
                  label="No tgt. ($B{\\to}A$)", zorder=4)
        halo_plot(ax, [0, 1], [float(r["D"]), float(r["C"])], color=VERMILION, ls="--", lw=1.25,
                  halo_extra=0.9, marker="o", ms=4.0, mfc="white", mew=1.05,
                  label="Early ($D{\\to}C$)", zorder=5)
        ax.fill_between([0, 1], [float(r["D"]), float(r["C"])], [float(r["B"]), float(r["A"])],
                        color=VERMILION, alpha=0.18, lw=0, zorder=2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Early", "Full"], fontsize=6.9)
        ax.set_xlim(-0.30, 1.30)
        ax.set_ylim(0, 12.4)
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        ax.tick_params(axis="y", labelsize=6.8)
        ax.yaxis.grid(True, zorder=0)
        ax.text(0.5, 0.97, ttl, transform=ax.transAxes, ha="center", va="top",
                fontsize=6.55, fontweight="bold")
        ax.plot([-0.12, 1.12], [11.0, 11.0], color=LIGHT_GREY, lw=0.55, zorder=2)
        dt_val = float(r["delta_target"])
        if j == 0:
            ax.set_ylabel("Late-40% RMSE (pp)", fontsize=7.9)
            panel_title(ax, "a", "Factorial interaction (LGBM)", pad=6.0, fontsize=7.9)
            hlab(ax, 0.0, float(r["B"]) + 0.72, "B/D", ha="center", va="bottom", fontsize=6.0, halo_lw=1.4)
            hlab(ax, 1.0, float(r["A"]) + 0.96, "A/C", ha="center", va="bottom", fontsize=6.0, halo_lw=1.4)
            ax.annotate(
                f"$\\Delta_{{\\mathrm{{tgt}}}}{{=}}$\n${dt_val:.2f}$ pp",
                xy=(0.48, 0.5 * (float(r["B"]) + float(r["A"])) + 0.08), xytext=(0.38, 1.65),
                ha="center", va="center", fontsize=6.0,
                arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.13",
                                color=SLATE, lw=0.68, shrinkA=1, shrinkB=2.5),
                zorder=7,
            )
        else:
            ax.set_yticklabels([])
            ax.annotate(
                f"$\\Delta_{{\\mathrm{{tgt}}}}{{=}}$\n${dt_val:.2f}$ pp",
                xy=(0.50, 0.5 * (float(r["B"]) + float(r["A"]))), xytext=(0.30, 1.65),
                ha="center", va="center", fontsize=6.0,
                arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.13",
                                color=SLATE, lw=0.68, shrinkA=1, shrinkB=2.5),
                zorder=7,
            )
            ax.legend(
                loc="upper right", bbox_to_anchor=(1.03, 0.885), frameon=False,
                fontsize=6.0, handlelength=0.95, labelspacing=0.24,
                handletextpad=0.26, borderaxespad=0.05,
            )
        despine(ax)

    # (b) Absolute factorial effects (lollipop-forest) with 95% cluster-bootstrap CIs
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Factorial effects (95% cluster CI)", pad=6.0, fontsize=7.7)
    for i in (1, 3):
        ax.axhspan(i - 0.44, i + 0.44, color=ALT_ROW, zorder=0, lw=0)
    for i, (ds, dlbl, col, mk) in enumerate(DS_META):
        r = f22p[(f22p["dataset"] == ds) & (f22p["model"] == "LightGBM")].iloc[0]
        dp, dpl, dph = float(r["delta_pool"]), float(r["delta_pool_lo"]), float(r["delta_pool_hi"])
        dt, dtl, dth = float(r["delta_target"]), float(r["delta_target_lo"]), float(r["delta_target_hi"])
        # Two-layer horizontal lollipop stem (soft track + crisp core spine)
        ax.plot([0.0, dp], [i + 0.14, i + 0.14], color=BLUE, lw=3.4, alpha=0.20,
                solid_capstyle="butt", zorder=2)
        ax.plot([0.0, dp], [i + 0.14, i + 0.14], color=BLUE, lw=1.15, alpha=0.58,
                solid_capstyle="butt", zorder=2)
        ax.errorbar(dp, i + 0.14, xerr=[[dp - dpl], [dph - dp]], fmt="s", color=BLUE,
                    ms=4.6, mec="white", mew=0.5, lw=1.3, capsize=2.4, capthick=0.8,
                    label="$\\Delta_{\\mathrm{pool}}$" if i == 0 else None, zorder=4)
        ax.errorbar(dt, i - 0.14, xerr=[[dt - dtl], [dth - dt]], fmt="o", color=VERMILION,
                    ms=4.2, mec="white", mew=0.5, lw=1.2, capsize=2.4, capthick=0.8,
                    label="$\\Delta_{\\mathrm{target}}$" if i == 0 else None, zorder=4)
        hlab(ax, dph + 0.24, i + 0.14, f"{dp:+.2f}", ha="left",
             fontsize=6.25 if ds == "hust" else 6.15,
             fontweight="bold" if ds == "hust" else "normal")
    max_dt = max(
        abs(float(f22p[(f22p["dataset"] == ds) & (f22p["model"] == "LightGBM")].iloc[0]["delta_target"]))
        for ds, _, _, _ in DS_META
    )
    ax.axvline(0.0, color=BLACK, lw=0.75, ls=":", zorder=2)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([d[1] for d in DS_META], fontsize=7.0)
    ax.set_ylim(3.58, -0.62)
    ax.plot([0.42, 0.42], [-0.47, -0.33], color=VERMILION, lw=1.7, solid_capstyle="round", zorder=5)
    hlab(ax, 0.64, -0.40, f"All $|\\Delta_{{\\mathrm{{target}}}}| \\leq {max_dt:.2f}$ pp",
         ha="left", va="center", fontsize=6.05, halo_lw=1.4)
    ax.set_xlabel("RMSE change (pp), LGBM", fontsize=7.9)
    ax.set_xlim(-0.85, 9.85)
    ax.set_xticks([0, 3, 6, 9])
    ax.tick_params(axis="x", labelsize=6.8)
    ax.xaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.03), frameon=False,
              fontsize=6.4, borderpad=0.25, handletextpad=0.4)
    despine(ax)

    # (c) Sample-size-matched controls — LightGBM
    ax = fig.add_subplot(gs[0, 2])
    panel_title(ax, "c", "Size-matched controls (LGBM)", pad=6.0, fontsize=7.7)
    cfgs = [("F_N", "$F_N$"), ("E_n", "$E_n$"), ("R_n", "$R_n$"), ("S_n", "$S_n$"), ("E_N_star", "$E_N^*$")]
    xc = np.arange(5)
    ax.axvspan(0.55, 3.45, color=SAFE_BG, alpha=0.88, zorder=0, lw=0)
    ax.axvline(0.55, color=GREEN, ls=":", lw=0.48, alpha=0.35, zorder=1)
    ax.axvline(3.45, color=GREEN, ls=":", lw=0.48, alpha=0.35, zorder=1)
    ax.plot([0.62, 0.62, 3.38, 3.38], [8.78, 8.98, 8.98, 8.78], color=GREEN, lw=0.95, alpha=0.85, zorder=2)
    for ds, dlbl, col, mk in DS_META:
        gl = ctrl[(ctrl["dataset"] == ds) & (ctrl["model"] == "LightGBM")].set_index("config")
        halo_plot(ax, xc, [float(gl.loc[ck, "rmse_mean"]) for ck, _ in cfgs],
                  color=col, ls="-", lw=1.55, halo_extra=0.95, zorder=4,
                  marker=mk, ms=4.3, mec="white", mew=0.55)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cfgs], fontsize=7.3)
    ax.set_ylabel("Late-40% RMSE (pp)", fontsize=7.9)
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(0, 10.45)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    hlab(ax, 2.0, 9.65, "Same size $n$", ha="center", va="center", fontsize=6.45, fontweight="bold")
    despine(ax)

    # (d) Coverage dose-response (fixed n) + zoomed inset [0, 5%] with exact corner rays
    ax = fig.add_subplot(gs[1, 0])
    panel_title(ax, "d", "Recovery vs. late-life share (fixed $n$)", pad=6.0, fontsize=7.6)
    ax.axvspan(0.0, 5.0, color=ALT_ROW, zorder=0, lw=0)
    for ds, dlbl, col, mk in DS_META:
        gl = dose[(dose["dataset"] == ds) & (dose["model"] == "LightGBM")].sort_values("p_late")
        xs = gl["p_late"].values * 100.0
        ys = gl["rec_median_pct"].values
        ax.fill_between(xs, gl["rec_ci_lo_pct"].values, gl["rec_ci_hi_pct"].values,
                        color=col, alpha=0.13, lw=0, zorder=1)
        halo_plot(ax, xs, ys, color=col, ls="-", lw=1.45, halo_extra=0.8, zorder=4,
                  marker=mk, ms=3.8, mec="white", mew=0.5)
        gf = fix[(fix["dataset"] == ds) & (fix["model"] == "LightGBM") &
                 (fix["feasible_no_replace"] == True)].sort_values("p_late")
        ax.plot(gf["p_late"].values * 100.0, gf["rec_median_pct"].values,
                color=col, marker=mk, ms=3.2, lw=1.08, ls="--", mfc="white", mew=0.9, zorder=3)
    ax.axvline(5.0, color=BLACK, ls="--", lw=0.78, alpha=0.75, zorder=2)
    ax.axhline(100.0, color=SLATE, ls=":", lw=0.70, zorder=2)
    draw_zoom_box(ax, -0.5, 5.4, -2.5, 103.5, color=SLATE, lw=0.62, ls="--", zorder=2)
    hlab(ax, 6.2, 109.5, "5%", ha="left", va="center", fontsize=6.3, fontweight="bold", halo_lw=1.4)
    ax.set_xlabel("Late-life share $p_{\\mathrm{late}}$ (%)", fontsize=7.9)
    ax.set_ylabel("Coverage deficit recovered (%)", fontsize=7.9)
    ax.set_xlim(-2.1, 52.0)
    ax.set_xticks([0, 20, 40])
    ax.set_ylim(-5.2, 114.5)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="both", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)

    # Genuine 2-entry borderless graphical legend for solid vs. dashed styles
    dose_handles = [
        Line2D([0], [0], color=SLATE_DARK, ls="-", lw=1.45, label="Prop."),
        Line2D([0], [0], color=SLATE_DARK, ls="--", lw=1.15, label="Fixed-$N_0$"),
    ]
    ax.legend(
        handles=dose_handles, loc="upper right", bbox_to_anchor=(0.99, 0.805),
        ncol=2, frameon=False, fontsize=6.0, handlelength=1.55, columnspacing=0.9,
        handletextpad=0.35, borderpad=0.15,
    )

    ins_d_bounds = [0.32, 0.14, 0.64, 0.48]
    axins = ax.inset_axes(ins_d_bounds)
    for ds, dlbl, col, mk in DS_META:
        gf_in = fine[(fine["dataset"] == ds) & (fine["model"] == "LightGBM") &
                     (fine["p_late"] <= 0.05)].sort_values("p_late")
        axins.plot(
            gf_in["p_late"].values * 100.0, gf_in["rec_median_pct"].values,
            color=col, marker=mk, ms=2.9, lw=1.2, ls="-", mfc="white", mew=0.85, zorder=4,
        )
    axins.axvline(1.0, color=BLACK, ls=":", lw=0.78, zorder=2)
    axins.text(1.14, 8.0, "1%", fontsize=6.05, fontweight="bold", va="bottom")
    axins.set_xlim(-0.15, 5.25)
    axins.set_ylim(-4, 105)
    axins.set_xticks([0, 1, 2, 5])
    axins.set_yticks([0, 50, 100])
    style_inset_ax(axins)
    axins.set_title("Fixed-$N_0$ zoom ($p_{\\mathrm{late}} \\leq 5\\%$)", fontsize=6.1, pad=2.5)

    # Exact corner-to-corner zoom connectors
    tl_x, tl_y = inset_corner_data(ax, ins_d_bounds, 0.0, 1.0)
    bl_x, bl_y = inset_corner_data(ax, ins_d_bounds, 0.0, 0.0)
    ax.plot([5.4, tl_x], [103.5, tl_y], color=SLATE, lw=0.52, ls=":", alpha=0.46, zorder=1)
    ax.plot([5.4, bl_x], [-2.5, bl_y], color=SLATE, lw=0.52, ls=":", alpha=0.46, zorder=1)
    despine(ax)

    # (e) Donor-cell diversity (20 paired draws, p_late=5%)
    ax = fig.add_subplot(gs[1, 1])
    panel_title(ax, "e", "Donor diversity ($p_{\\mathrm{late}}{=}5\\%$, 20 draws)", pad=6.0, fontsize=7.6)
    ax.axvspan(16.0, 34.0, color=SAFE_BG, alpha=0.68, zorder=0, lw=0)
    star_x = {"hust": 18.5, "tju": 31.2, "xjtu": 31.2, "matr": 31.2}
    for ds, dlbl, col, mk in DS_META:
        gr = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Random") &
                   (don_5["feasible_exact_budget"] == True)].sort_values("q_donor")
        ge = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Early_feature_diverse") &
                   (don_5["feasible_exact_budget"] == True)].sort_values("q_donor")
        ax.fill_between(gr["q_donor"] * 100.0, gr["recovery_emp_range_lo_pct"],
                        gr["recovery_emp_range_hi_pct"], color=col, alpha=0.11, lw=0, zorder=1)
        halo_plot(ax, gr["q_donor"] * 100.0, gr["recovery_median_pct"],
                  color=col, ls="-", lw=1.45, halo_extra=0.8, zorder=4,
                  marker=mk, ms=4.0, mec="white", mew=0.5)
        ax.plot(ge["q_donor"] * 100.0, ge["recovery_median_pct"],
                color=col, marker=mk, ms=3.5, lw=1.12, ls="--", mfc="white", mew=0.95, zorder=5)
        gi5 = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Random") &
                    (np.isclose(don_5["q_donor"], 0.05))].iloc[0]
        ax.scatter([5.0], [float(gi5["capped_no_replace_rec_med_pct"])],
                   marker="x", s=30, color=col, lw=1.1, zorder=5)
        gp10 = don_5[(don_5["dataset"] == ds) & (don_5["strategy"] == "Random") &
                     (np.isclose(don_5["q_donor"], 0.10))].iloc[0]
        if 0 < int(gp10["n_feasible_draws"]) < 20:
            ax.scatter([10.0], [float(gp10["recovery_median_pct"])],
                       marker="^", s=26, color="white", edgecolor=col, lw=1.0, zorder=6)
        rp = pro_act[(pro_act["dataset"] == ds) &
                     (pro_act["strategy"] == "Early_feature_diverse")].iloc[0]
        x_st = star_x[ds]
        y_st = float(rp["recovery_median_pct"])
        ax.plot([25.0, x_st], [y_st, y_st], color=col, ls=":", lw=0.85, alpha=0.78, zorder=6)
        ax.scatter([x_st], [y_st],
                   marker="*", s=68, color=col, edgecolor="white", lw=0.55, zorder=7)

    ax.axvline(25.0, color=BLACK, ls="--", lw=0.80, alpha=0.75, zorder=2)
    ax.text(27.5, 101.8, "$q_{\\mathrm{donor}}{=}25\\%$", ha="left", va="top",
            fontsize=6.35, fontweight="bold")
    ax.set_xlabel("Donor-cell fraction $q_{\\mathrm{donor}}$ (%)", fontsize=7.9)
    ax.set_ylabel("Coverage deficit recovered (%)", fontsize=7.9)
    ax.set_xlim(-2, 106)
    ax.set_ylim(34, 104)
    ax.set_xticks([5, 25, 50, 100])
    ax.tick_params(axis="both", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    don_handles = [
        Line2D([0], [0], color=SLATE_DARK, ls="-", lw=1.45, marker="o", ms=3.9,
               mfc=SLATE_DARK, mec="white", mew=0.45, label="Random (med., range)"),
        Line2D([0], [0], color=SLATE_DARK, ls="--", lw=1.15, marker="o", ms=3.7,
               mfc="white", mec=SLATE_DARK, mew=0.95, label="Early-div. (median)"),
        Line2D([0], [0], color="none", marker="*", ms=5.8,
               mfc=SLATE_DARK, mec="white", mew=0.45, label="Fixed-$N_0$ (at 25%, offset)"),
        Line2D([0], [0], color="none", marker="x", ms=4.5,
               mec=SLATE_DARK, mew=1.05, label="Infeasible ($q{=}5\\%$)"),
        Line2D([0], [0], color="none", marker="^", ms=4.3,
               mfc="white", mec=SLATE_DARK, mew=0.95, label="Partial feas. ($q{=}10\\%$)"),
    ]
    ax.legend(
        handles=don_handles, loc="lower right", bbox_to_anchor=(0.99, 0.02),
        frameon=False, fontsize=6.0, handlelength=1.70, labelspacing=0.25, handletextpad=0.38,
    )
    despine(ax)

    # (f) Recovery vs. cumulative post-cutoff cycles C_cycle (%)
    ax_f = fig.add_subplot(gs[1, 2])
    panel_title(ax_f, "f", "Recovery vs. $C_{\\mathrm{cycle}}$ (PT-fix, $p{=}5\\%$)", pad=6.0, fontsize=7.55)
    strats = [
        ("Immediate_extension", "v", "Immediate",         34, True),
        ("Early_diverse_uniform", "D", "Early-div. 25%",  36, False),
        ("Terminal_sampling",   "X", "Terminal",          38, True),
        ("Uniform_late",        "o", "Uniform ($q{=}1$)", 32, False),
        ("Sparse_checkpoints",  "s", "Sparse chkpt.",     34, True),
    ]
    ag_l = aging[aging["model"] == "LightGBM"]

    ax_f.axvspan(20.5, 32.5, color=SAFE_BG, alpha=0.80, zorder=0, lw=0)

    zx0, zx1, zy0, zy1 = 89.5, 101.6, 38.0, 101.0
    draw_zoom_box(ax_f, zx0, zx1, zy0, zy1, color=SLATE, lw=0.72, ls="--", zorder=2)

    xjtu_col = DS_MAP["xjtu"][1]
    for ds, dlbl, col, mk in DS_META:
        gs_d = ag_l[ag_l["dataset"] == ds].set_index("strategy")
        xt, yt = float(gs_d.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_d.loc["Terminal_sampling", "rec_median_pct"])
        xs_, ys_ = float(gs_d.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_d.loc["Sparse_checkpoints", "rec_median_pct"])
        if ds != "xjtu":
            ax_f.plot([xt, xs_], [yt, ys_], color=col, lw=0.85, ls=":", alpha=0.60, zorder=2)

    strat_handles = []
    for sk, smk, slbl, sz, filled in strats:
        for ds, dlbl, col, _ in DS_META:
            r = ag_l[(ag_l["dataset"] == ds) & (ag_l["strategy"] == sk)].iloc[0]
            mk_sz = sz
            zo = 5 if filled else 4
            if sk == "Early_diverse_uniform" and ds == "hust":
                mk_sz = sz + 22
                zo = 4
            elif sk == "Early_diverse_uniform" and ds == "tju":
                mk_sz = max(18, sz - 12)
                zo = 6
            ax_f.scatter(
                float(r["mean_C_cycle_pct"]), float(r["rec_median_pct"]),
                marker=smk, s=mk_sz,
                color=col if filled else "white",
                edgecolor="white" if filled else col,
                linewidth=0.50 if filled else 1.20,
                zorder=zo,
            )
        strat_handles.append(
            Line2D([0], [0], marker=smk, linestyle="none", ms=4.8,
                   markerfacecolor=BLACK if filled else "white",
                   markeredgecolor=BLACK, markeredgewidth=0.95, label=slbl)
        )

    # Crisp XJTU Terminal -> Sparse bracket with white optical halo bridging zoom wall
    gs_x = ag_l[ag_l["dataset"] == "xjtu"].set_index("strategy")
    xt_x, yt_x = float(gs_x.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_x.loc["Terminal_sampling", "rec_median_pct"])
    xs_x, ys_x = float(gs_x.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_x.loc["Sparse_checkpoints", "rec_median_pct"])
    bx = 85.8
    brk_line = ax_f.plot([xt_x - 2.3, bx, bx, xs_x - 2.3], [yt_x, yt_x, ys_x, ys_x],
                         color=xjtu_col, lw=1.25, zorder=6)[0]
    brk_line.set_path_effects([
        pe.Stroke(linewidth=2.7, foreground="white"),
        pe.Normal(),
    ])
    ax_f.annotate(
        "", xy=(xs_x - 2.0, ys_x), xytext=(bx + 0.4, ys_x),
        arrowprops=dict(arrowstyle="-|>", color=xjtu_col, lw=1.10, mutation_scale=7.8), zorder=7,
    )
    hlab(ax_f, bx - 2.0, 21.5, f"XJTU:\n${yt_x:.1f}\\%$\n$\\to {ys_x:.1f}\\%$",
         ha="right", va="center", fontsize=6.05, fontweight="bold", halo_lw=1.7)

    ins_f_bounds = [0.435, 0.442, 0.255, 0.382]
    ax_fz = ax_f.inset_axes(ins_f_bounds)
    for ds, dlbl, col, mk in DS_META:
        gs_d = ag_l[ag_l["dataset"] == ds].set_index("strategy")
        xt, yt = float(gs_d.loc["Terminal_sampling", "mean_C_cycle_pct"]), float(gs_d.loc["Terminal_sampling", "rec_median_pct"])
        xs_, ys_ = float(gs_d.loc["Sparse_checkpoints", "mean_C_cycle_pct"]), float(gs_d.loc["Sparse_checkpoints", "rec_median_pct"])
        if zy0 <= yt <= zy1 and zy0 <= ys_ <= zy1:
            ax_fz.plot([xt, xs_], [yt, ys_], color=col, lw=0.80, ls=":", alpha=0.65, zorder=2)
    for sk, smk, slbl, sz, filled in strats:
        if sk not in ("Terminal_sampling", "Uniform_late", "Sparse_checkpoints"):
            continue
        for ds, dlbl, col, _ in DS_META:
            r = ag_l[(ag_l["dataset"] == ds) & (ag_l["strategy"] == sk)].iloc[0]
            xv, yv = float(r["mean_C_cycle_pct"]), float(r["rec_median_pct"])
            if zx0 <= xv <= zx1 and zy0 <= yv <= zy1:
                ax_fz.scatter(
                    xv, yv, marker=smk, s=sz * 0.80,
                    color=col if filled else "white",
                    edgecolor="white" if filled else col,
                    linewidth=0.45 if filled else 1.15,
                    zorder=5 if filled else 4,
                )
    ax_fz.set_xlim(zx0, zx1)
    ax_fz.set_ylim(zy0, zy1)
    ax_fz.set_xticks([90, 95, 100])
    ax_fz.set_yticks([40, 60, 80, 100])
    style_inset_ax(ax_fz)
    ax_fz.set_title("$C_{\\mathrm{cycle}} \\geq 90\\%$ zoom", fontsize=6.05, pad=3.2)

    ax_f.axhline(0.0, color=SLATE, ls=":", lw=0.72, zorder=1)
    cpar_ed = ag_l[ag_l["strategy"] == "Early_diverse_uniform"]["mean_C_parallel_pct"]
    cpar_lo, cpar_hi = float(cpar_ed.min()), float(cpar_ed.max())
    ax_f.text(24.0, 116.2, f"25% donors\n($C_{{\\mathrm{{par}}}}$ {cpar_lo:.0f}\u2013{cpar_hi:.0f}%)",
              ha="center", va="top", fontsize=6.05, linespacing=1.10)
    ax_f.set_xlabel("Cumulative post-cutoff cycles $C_{\\mathrm{cycle}}$ (%)", fontsize=7.9)
    ax_f.set_ylabel("Coverage deficit recovered (%)", fontsize=7.9)
    ax_f.set_xlim(-4, 107)
    ax_f.set_ylim(-14, 118)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.set_yticks([0, 20, 40, 60, 80, 100])
    ax_f.tick_params(axis="both", labelsize=6.8)
    ax_f.yaxis.grid(True, zorder=0)

    # Exact paired zoom rays from inset right corners to zoom box left corners
    tr_x, tr_y = inset_corner_data(ax_f, ins_f_bounds, 1.0, 1.0)
    br_x, br_y = inset_corner_data(ax_f, ins_f_bounds, 1.0, 0.0)
    ax_f.plot([tr_x, zx0], [tr_y, zy1], color=SLATE, lw=0.52, ls=":", alpha=0.46, zorder=1)
    ax_f.plot([br_x, zx0], [br_y, zy0], color=SLATE, lw=0.52, ls=":", alpha=0.46, zorder=1)

    ax_f.legend(
        handles=strat_handles, loc="lower left", bbox_to_anchor=(0.005, 0.125),
        frameon=False, fontsize=6.0, handletextpad=0.35, labelspacing=0.25, borderpad=0.25,
    )
    despine(ax_f)

    return save_fig(fig, "fig03")


# ---------------------------------------------------------------------------
# MAIN FIG. 4 (fig05.pdf): MATR 70-Policy SE Concentration & Batch Share
# ---------------------------------------------------------------------------
def make_fig05():
    reset_rc()
    aut = pd.read_csv(RESULTS_DIR / "matr_policy_autopsy.csv")
    bp = pd.read_csv(RESULTS_DIR / "matr_batch_policy_breakdown.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.52), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.986, top=0.81, bottom=0.22, wspace=0.26)

    ax = axes[0]
    panel_title(ax, "a", "MATR 70-policy SE concentration (all rows)")
    ax.axvspan(0, 5, color=WARM_BG, alpha=0.85, zorder=0, lw=0)
    xs_pol = np.arange(1, len(aut) + 1)
    top5_xy = {}
    lgb_cum = None
    rdg_cum = None
    for scol, col, ls, mname in (
        ("se_LightGBM", BLUE, "-", "LightGBM"),
        ("se_Ridge", SLATE, "--", "Ridge"),
    ):
        all_rmse = float(np.sqrt(aut[scol].astype(float).sum() / aut["n_rows"].astype(float).sum()))
        lbl = f"{mname} (all rows: {all_rmse:.2f} pp)"
        vals = np.sort(aut[scol].values.astype(float))[::-1]
        cum = 100.0 * np.cumsum(vals) / vals.sum()
        if scol == "se_LightGBM":
            lgb_cum = cum
        else:
            rdg_cum = cum
        halo_plot(ax, xs_pol, cum, color=col, ls=ls, lw=1.65, halo_extra=1.0, zorder=4, label=lbl)
        top5_xy[scol] = float(cum[4])
        ax.scatter([5], [float(cum[4])], s=26, color=col, edgecolor="white", lw=0.65, zorder=6)

    unif = np.linspace(100.0 / 70.0, 100.0, len(aut))
    ax.fill_between(xs_pol, unif, rdg_cum, color=SLATE, alpha=0.05, lw=0, zorder=1)
    gradient_fill_between(ax, xs_pol, rdg_cum, lgb_cum, BLUE, max_alpha=0.17, n_layers=12, zorder=1)
    ax.plot([1, 70], [100.0 / 70.0, 100.0], color="#94A3B8", ls=":", lw=1.0, label="Uniform share", zorder=2)
    ax.axvline(5, color=VERMILION, ls=":", lw=0.90, zorder=3)

    gap_pp = top5_xy["se_LightGBM"] - top5_xy["se_Ridge"]
    hlab(ax, 5.7, 98.5, "Top 5", ha="left", va="center", fontsize=6.15, fontweight="bold", halo_lw=1.5)
    # Vertical double-headed arrow cleanly inside the x=5 gap with direct endpoint labels
    ax.annotate(
        "", xy=(5.0, top5_xy["se_LightGBM"] - 2.6), xytext=(5.0, top5_xy["se_Ridge"] + 2.6),
        arrowprops=dict(arrowstyle="<->,head_length=0.25,head_width=0.13", color=VERMILION, lw=0.95),
        zorder=5,
    )
    hlab(ax, 7.0, 72.5, f"{top5_xy['se_LightGBM']:.1f}%", ha="left", va="center",
         fontsize=6.25, fontweight="bold", halo_lw=1.8)
    hlab(ax, 7.5, 33.5, f"{top5_xy['se_Ridge']:.1f}%", ha="left", va="center",
         fontsize=6.2, fontweight="bold", halo_lw=1.8)
    # Elevated open-canvas editorial callout floating cleanly in white air above Uniform line
    ax.plot([22.0, 22.0], [67.0, 80.0], color=VERMILION, lw=2.0, solid_capstyle="round", zorder=6)
    hlab(
        ax, 23.5, 76.8,
        f"Top 5 policies (+{gap_pp:.1f} pp)",
        ha="left", va="center", fontsize=6.05, fontweight="bold", halo_lw=2.0, zorder=7,
    )
    hlab(
        ax, 23.5, 70.0,
        f"LGBM {top5_xy['se_LightGBM']:.1f}% · Ridge {top5_xy['se_Ridge']:.1f}%",
        ha="left", va="center", fontsize=6.0, halo_lw=2.0, zorder=7,
    )

    ax.set_xlabel("Policies ranked by squared error (worst first)", fontsize=7.9)
    ax.set_ylabel("Cumulative squared error (%)", fontsize=7.9)
    ax.set_xlim(0, 71.5)
    ax.set_ylim(0, 104)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="both", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=6.35, handlelength=1.9)
    despine(ax)

    ax = axes[1]
    panel_title(ax, "b", "Late-40% LOGO share by MATR batch")
    bx = np.arange(len(bp))
    pol_sh = 100.0 * bp["n_policies"].values / bp["n_policies"].sum()
    se_sh = bp["se_share_of_total_lgbm_pct"].values
    bw = 0.35

    # Warm highlight behind Batch 3
    ax.axvspan(1.56, 2.44, color=WARM_BG, alpha=0.82, zorder=0, lw=0)

    ax.bar(bx - bw / 2, pol_sh, bw, color=SLATE_BAR, alpha=0.88,
           edgecolor="white", linewidth=0.50, label="Policy share (%)", zorder=3)
    lgb_bars = ax.bar(bx + bw / 2, se_sh, bw, color=BLUE, alpha=0.96,
                      edgecolor="white", linewidth=0.50, label="LGBM SE share (%)", zorder=3)
    lgb_bars[2].set_edgecolor(BLUE_DARK)
    lgb_bars[2].set_linewidth(0.85)
    ax.plot([2.0, 2.0 + bw], [se_sh[2], se_sh[2]], color=BLUE_DARK, lw=1.25, solid_capstyle="butt", zorder=4)
    for idx_b, (xi, ps_, ss_) in enumerate(zip(bx, pol_sh, se_sh)):
        hlab(ax, xi - bw / 2, ps_ + 1.4, f"{ps_:.1f}%", ha="center", va="bottom", fontsize=6.25)
        hlab(ax, xi + bw / 2, ss_ + 1.4, f"{ss_:.1f}%", ha="center", va="bottom",
             fontsize=6.35 if idx_b == 2 else 6.25, fontweight="bold" if idx_b == 2 else "normal")

    # Curved multiplier callout on Batch 3
    mult_b3 = se_sh[2] / pol_sh[2]
    ax.plot([2.0 - bw / 2, 2.0 - bw / 2], [pol_sh[2] + 8.6, 60.8],
            color=VERMILION, lw=0.68, ls=":", alpha=0.80, zorder=2)
    ax.annotate(
        "",
        xy=(2.0 + bw / 2, se_sh[2] + 8.0),
        xytext=(2.0 - bw / 2, 60.8),
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.14", color=VERMILION, lw=0.90,
                        connectionstyle="arc3,rad=-0.38"),
        zorder=6,
    )
    hlab(ax, 2.0, 64.5, f"{mult_b3:.1f}× share", ha="center", va="bottom",
         fontsize=6.3, fontweight="bold", halo_lw=1.5)

    ax.set_xticks(bx)
    ax.set_xticklabels(
        [f"Batch {int(r['batch'])}\n({int(r['n_policies'])} pol., {int(r['lgbm_policy_wins'])} wins)"
         for _, r in bp.iterrows()],
        fontsize=6.4,
    )
    ax.set_ylabel("Share of total (%)", fontsize=7.9)
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.02), ncol=2,
              frameon=False, fontsize=6.25, handlelength=1.4, columnspacing=1.1)
    despine(ax)

    return save_fig(fig, "fig05")


# ---------------------------------------------------------------------------
# MAIN FIG. 5 (fig07.pdf): Hierarchical Conformal & Finite-Width ACI
# ---------------------------------------------------------------------------
def make_fig07():
    reset_rc()
    hc = pd.read_csv(RESULTS_DIR / "hierarchical_conformal_v2.csv")
    aci = pd.read_csv(RESULTS_DIR / "aci_reconciled_r3.csv", dtype={"k_update": str})

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.38), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.072, right=0.986, top=0.735, bottom=0.225, wspace=0.26)

    ax = axes[0]
    panel_title(ax, "a", "Cell-level and trajectory coverage (LGBM, 90%)", pad=23.5, fontsize=7.8)
    items = [
        ("matr", "P2", "P2", "MATR\nP2"),
        ("hust", "P2", "P2", "HUST\nP2"),
        ("xjtu", "P2", "P2", "XJTU\nP2"),
        ("tju",  "P2", "P2", "TJU\nP2"),
        ("xjtu", "P3_canonical", "P3_matched", "XJTU\nP3m"),
        ("tju",  "P3_canonical", "P3_matched", "TJU\nP3m"),
    ]
    x = np.arange(len(items))
    bw = 0.30

    ax.axvspan(3.5, 5.55, color=WARM_BG, alpha=0.80, zorder=0, lw=0)
    ax.axhspan(88.5, 91.5, color=SAFE_BG, alpha=0.85, zorder=1, lw=0)
    ax.axvline(3.5, color=SLATE, ls=":", lw=0.78, zorder=1)

    for i, (meth, bar_col, mac_col, bar_lbl, mac_lbl) in enumerate((
        ("Pooled_Row", SLATE_BAR, SLATE_DARK, "Pooled p10", "Pooled macro"),
        ("Hierarchical_TwoLayer", BLUE, BLUE, "Hier-2L p10", "Hier-2L macro"),
    )):
        p10s, macs = [], []
        for ds, tp, cm, _ in items:
            r = hc[(hc["dataset"] == ds) & (hc["model"] == "LightGBM") &
                   (hc["test_protocol"] == tp) & (hc["cal_mode"] == cm) &
                   (hc["method"] == meth)].iloc[0]
            p10s.append(float(r["cov_p10_cell"]))
            macs.append(float(r["cov_macro_cell"]))
        off = -bw / 2 if i == 0 else bw / 2
        bars_h = ax.bar(x + off, p10s, bw * 0.90, color=bar_col, alpha=0.88 if i == 0 else 0.95,
                        edgecolor="white", linewidth=0.45, zorder=3)
        if i == 1:
            for bi in (4, 5):
                bars_h[bi].set_edgecolor(BLUE_DARK)
                bars_h[bi].set_linewidth(0.75)
        for xi, pv, mv in zip(x + off, p10s, macs):
            ax.plot([xi, xi], [pv, mv], color=mac_col, lw=0.95 if i == 0 else 1.18, alpha=0.80, zorder=4)
        ax.scatter(x + off, macs, color=mac_col, marker="D", s=24,
                   edgecolor="white", lw=0.55, zorder=5)

    for idx_i, (ds, tp, cm, _) in enumerate(items):
        rc = hc[(hc["dataset"] == ds) & (hc["model"] == "LightGBM") &
                (hc["test_protocol"] == tp) & (hc["cal_mode"] == cm) &
                (hc["method"] == "Cell_Max_Simultaneous")].iloc[0]
        ax.scatter(
            [idx_i], [float(rc["cov_trajectory"])], marker="*", s=64,
            color=VERMILION, edgecolor="white", lw=0.52, zorder=6,
        )

    ax.axhline(90.0, color=BLACK, ls="--", lw=0.78, zorder=2)
    ax.text(1.5, 108.8, "Cell-disjoint (P2)", ha="center", va="top", fontsize=6.15, fontweight="bold")
    ax.text(4.52, 108.8, "Group-matched (P3m)", ha="center", va="top", fontsize=6.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([it[3] for it in items], fontsize=6.35, linespacing=0.90)
    ax.set_ylabel("Coverage (%)", fontsize=7.9)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(20, 112)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    # Column-major ordering for 3x2 grid: Col1=(Pooled p10, Hier-2L p10), Col2=(Pooled macro, Hier-2L macro), Col3=(CellMax traj.)
    ord_handles = [
        Line2D([0], [0], color=SLATE_BAR, lw=5.0, solid_capstyle="butt", label="Pooled p10"),
        Line2D([0], [0], color=BLUE, lw=5.0, solid_capstyle="butt", label="Hier-2L p10"),
        Line2D([0], [0], color="none", marker="D", ms=4.5, mfc=SLATE_DARK, mec="white", mew=0.45, label="Pooled macro"),
        Line2D([0], [0], color="none", marker="D", ms=4.5, mfc=BLUE, mec="white", mew=0.45, label="Hier-2L macro"),
        Line2D([0], [0], color="none", marker="*", ms=6.2, mfc=VERMILION, mec="white", mew=0.45, label="CellMax traj."),
    ]
    ax.legend(
        handles=ord_handles, loc="upper center", frameon=False, fontsize=6.05, ncol=3,
        bbox_to_anchor=(0.50, 1.245), columnspacing=0.90, handletextpad=0.35, labelspacing=0.20,
    )
    despine(ax)

    ax = axes[1]
    panel_title(ax, "b", "Finite-width ACI under sparse and delayed feedback", pad=23.5, fontsize=7.55)
    sp_ord = ["1", "10", "25", "50", "100", "inf"]
    ld_ord = ["0", "10", "25", "50", "100", "inf"]
    xk = np.arange(len(sp_ord))
    ax.axhspan(88.5, 91.5, color=SAFE_BG, alpha=0.85, zorder=0, lw=0)
    for ds, dlbl, col, mk in DS_META:
        gs = aci[(aci["dataset"] == ds) & (aci["protocol"] == "PT_fixed") &
                 (aci["model"] == "LightGBM") & (aci["feedback_mode"] == "sparse_periodic")].set_index("k_update")
        gl = aci[(aci["dataset"] == ds) & (aci["protocol"] == "PT_fixed") &
                 (aci["model"] == "LightGBM") & (aci["feedback_mode"] == "lag_delayed")].set_index("k_update")
        ys_sp = [float(gs.loc[k, "cov_pooled_3seed"]) for k in sp_ord]
        ys_ld = [float(gl.loc[d, "cov_pooled_3seed"]) for d in ld_ord]
        ax.fill_between(xk, ys_ld, ys_sp, color=col, alpha=0.11, lw=0, zorder=1)
        halo_plot(ax, xk, ys_sp,
                  color=col, ls="-", lw=1.45, halo_extra=0.85, zorder=4,
                  marker=mk, ms=4.0, mec="white", mew=0.5, label=dlbl)
        ax.plot(xk, ys_ld,
                color=col, marker=mk, ms=3.4, lw=0.95, ls="--", mfc="white", mew=0.85, zorder=3)
    ax.axhline(90.0, color=BLACK, ls="--", lw=0.78, zorder=2)
    ax.text(5.04, 92.6, "90% target", ha="right", va="bottom", fontsize=6.15, fontweight="bold")
    leg_top = ax.legend(
        loc="upper center", ncol=4, frameon=False, fontsize=6.2,
        bbox_to_anchor=(0.50, 1.195), columnspacing=0.95, handlelength=1.6, handletextpad=0.35,
    )
    ax.add_artist(leg_top)
    mode_handles = [
        Line2D([0], [0], color=SLATE_DARK, ls="-", lw=1.35, marker="o", ms=3.8,
               mfc=SLATE_DARK, mec="white", mew=0.45, label="Sparse 1-in-$k$"),
        Line2D([0], [0], color=SLATE_DARK, ls="--", lw=1.05, marker="o", ms=3.5,
               mfc="white", mec=SLATE_DARK, mew=0.90, label="Lag-delayed $d$"),
    ]
    ax.legend(
        handles=mode_handles, loc="lower left", bbox_to_anchor=(0.01, 0.012),
        ncol=2, frameon=False, fontsize=6.0, handlelength=1.55,
        columnspacing=1.0, handletextpad=0.35, borderpad=0.15,
    )
    ax.set_xticks(xk)
    ax.set_xticklabels(["1/0", "10", "25", "50", "100", "$\\infty$"], fontsize=6.5)
    ax.set_xlabel("Cadence $k$ / delay $d$ (cycles)", fontsize=7.9)
    ax.set_ylabel("Pooled coverage (%)", fontsize=7.9)
    ax.set_xlim(-0.28, 5.28)
    ax.set_ylim(0, 102)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    return save_fig(fig, "fig07")


# ---------------------------------------------------------------------------
# MAIN FIG. 6 (fig09.pdf): Cross-Lab Harmonization & 2x2 Predictor/Width Swap
# ---------------------------------------------------------------------------
def make_fig09():
    reset_rc()
    cl = pd.read_csv(RESULTS_DIR / "cross_lab_harmonization_r3.csv")
    sub = cl[(cl["label"] == "SOH_rated") & (cl["model"] == "LightGBM")]
    cc = pd.read_csv(RESULTS_DIR / "crosslab_2x2_crosscal_r3.csv")
    cc_r = cc[cc["label"] == "SOH_rated"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(W2, 2.94),
        gridspec_kw={"width_ratios": [1.14, 0.96]},
    )
    fig.subplots_adjust(left=0.070, right=0.986, top=0.89, bottom=0.33, wspace=0.22)

    panel_title(ax_a, "a", "Physical harmonization (6 transfer directions)", pad=6.0, fontsize=7.9)

    def pt_h(direction, config):
        r = sub[(sub["direction"] == direction) & (sub["config"] == config)].iloc[0]
        return float(r["rmse"]), float(r["cov_pooled_90"]), float(r["conf_width"])

    ax_a.axhspan(5.65, 17.50, color=ROSE_BG, alpha=0.82, zorder=0, lw=0)
    dim_sub = sub[sub["config"].str.startswith("Config2_Dimless")]
    cov_lo = float(dim_sub["cov_pooled_90"].min())
    cov_hi = float(dim_sub["cov_pooled_90"].max())
    ax_a.text(20.95, 11.6, f"Harmonized\n{cov_lo:.1f}\u2013{cov_hi:.1f}%", ha="right", va="center",
              fontsize=6.05, linespacing=1.2)

    arrows = [
        ("HUST->MATR", "Config1_Original_F2",         "Config2_Dimless_CurveShift", BLUE,      "HUST$\\to$MATR (F2 $\\to$ dimless)"),
        ("MATR->HUST", "Config1_Original_F2",         "Config2_Dimless_CurveShift", SKY,       "MATR$\\to$HUST (F2 $\\to$ dimless)"),
        ("HUST->TJU",  "Config1_Original_HF1",        "Config2_Dimless_Physical",   VERMILION, "HUST$\\to$TJU ($\\mathrm{H}_{\\mathrm{F1}}$ $\\to$ dimless)"),
        ("TJU->HUST",  "Config1_Original_HF1",        "Config2_Dimless_Physical",   PURPLE,    "TJU$\\to$HUST ($\\mathrm{H}_{\\mathrm{F1}}$ $\\to$ dimless)"),
        ("HUST->XJTU", "Config1_UnitMatched_RawTime", "Config2_Dimless_Physical",   GREEN,     "HUST$\\to$XJTU (unit-match $\\to$ dimless)"),
        ("XJTU->HUST", "Config1_UnitMatched_RawTime", "Config2_Dimless_Physical",   ORANGE,    "XJTU$\\to$HUST (unit-match $\\to$ dimless)"),
    ]

    for direction, c0, c1, col, lbl in arrows:
        x0, y0, w0 = pt_h(direction, c0)
        x1, y1, w1 = pt_h(direction, c1)
        ax_a.scatter([x0], [y0], s=26 + 2.8 * w0, color="white", edgecolor=col, lw=1.35, zorder=4)
        ax_a.scatter([x1], [y1], s=26 + 2.8 * w1, color=col, edgecolor="white", lw=0.75, zorder=5, label=lbl)
        rad = 0.08 if direction != "XJTU->HUST" else -0.18
        ax_a.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, shrinkA=5.2, shrinkB=5.2,
                            mutation_scale=8.5, connectionstyle=f"arc3,rad={rad}"),
            zorder=3,
        )

    # Dashed zoom box around the crowded left-center harmonization cluster
    zx0, zx1, zy0, zy1 = 6.7, 9.98, 9.0, 29.5
    draw_zoom_box(ax_a, zx0, zx1, zy0, zy1, color=SLATE, lw=0.65, ls="--", zorder=2)

    # Cluster zoom inset placed in the open upper-right quadrant (below top-right caption line)
    ins_a_bounds = [0.54, 0.375, 0.43, 0.365]
    ax_az = ax_a.inset_axes(ins_a_bounds)
    ax_az.axhspan(5.65, 17.50, color=ROSE_BG, alpha=0.58, zorder=0, lw=0)
    zy0_in = 8.4
    short_lbl = {
        "HUST->MATR": ("H$\\to$M", 9.27, 11.4, "left"),
        "MATR->HUST": ("M$\\to$H", 8.05, 22.8, "right"),
        "HUST->XJTU": ("H$\\to$X", 7.26, 16.2, "center"),
        "XJTU->HUST": ("X$\\to$H", 8.63, 15.6, "center"),
    }
    for direction, c0, c1, col, _ in arrows:
        if direction not in short_lbl:
            continue
        x0, y0, w0 = pt_h(direction, c0)
        x1, y1, w1 = pt_h(direction, c1)
        if zx0 <= x0 <= zx1 and zy0_in <= y0 <= zy1:
            ax_az.scatter([x0], [y0], s=22 + 1.8 * w0, color="white", edgecolor=col, lw=1.2, zorder=4)
            src_x, src_y, sh_a = x0, y0, 4.0
        else:
            # Clip straight ray from outside source onto the zoom box boundary so nothing leaves ax_az
            ts = []
            for bound, a, b in ((zx0, x0, x1), (zx1, x0, x1), (zy0_in, y0, y1), (zy1, y0, y1)):
                if abs(b - a) > 1e-9:
                    t = (bound - a) / (b - a)
                    if 0.0 <= t < 1.0:
                        px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                        if (zx0 - 1e-6 <= px <= zx1 + 1e-6) and (zy0_in - 1e-6 <= py <= zy1 + 1e-6):
                            ts.append((t, px, py))
            _, src_x, src_y = max(ts, key=lambda q: q[0])
            sh_a = 0.0
        ax_az.scatter([x1], [y1], s=22 + 1.8 * w1, color=col, edgecolor="white", lw=0.65, zorder=5)
        arr = ax_az.annotate(
            "", xy=(x1, y1), xytext=(src_x, src_y),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.05, shrinkA=sh_a, shrinkB=4.0,
                            mutation_scale=6.8),
            annotation_clip=True,
            zorder=3,
        )
        arr.set_clip_box(ax_az.bbox)
        arr.set_clip_on(True)
        sl, lx, ly, lha = short_lbl[direction]
        hlab(ax_az, lx, ly, sl, ha=lha, va="center", fontsize=6.0, halo_lw=1.4)
    ax_az.set_xlim(zx0, zx1)
    ax_az.set_ylim(zy0_in, zy1)
    ax_az.set_xticks([7, 8, 9])
    ax_az.set_yticks([10, 20, 30])
    style_inset_ax(ax_az)
    ax_az.set_title("Cluster zoom", fontsize=6.1, pad=2.5)

    # Subtle dotted zoom rays routing cleanly below HUST->MATR baseline dot (11.55, 46.4%)
    ml_x, ml_y = inset_corner_data(ax_a, ins_a_bounds, 0.0, 0.25)
    bl_x, bl_y = inset_corner_data(ax_a, ins_a_bounds, 0.0, 0.0)
    ax_a.plot([zx1, ml_x], [zy1, ml_y], color=SLATE, lw=0.52, ls=":", alpha=0.46, zorder=1)
    ax_a.plot([zx1, bl_x], [zy0, bl_y], color=SLATE, lw=0.52, ls=":", alpha=0.46, zorder=1)

    # Headline HUST->TJU and HUST->XJTU RMSE drop callouts
    ht0 = pt_h("HUST->TJU", "Config1_Original_HF1")
    ht1 = pt_h("HUST->TJU", "Config2_Dimless_Physical")
    ht_red = 100.0 * (ht1[0] - ht0[0]) / ht0[0]
    ax_a.annotate(
        u_minus(f"HUST$\\to$TJU\n{ht_red:.0f}% RMSE"),
        xy=(ht1[0], ht1[1] + 2.4), xytext=(4.85, 34.5),
        ha="center", va="center", fontsize=6.1, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.13",
                        color=VERMILION, lw=0.72, shrinkA=1, shrinkB=2.5),
        zorder=7,
    )
    hx0 = pt_h("HUST->XJTU", "Config1_UnitMatched_RawTime")
    hx1 = pt_h("HUST->XJTU", "Config2_Dimless_Physical")
    hx_red = 100.0 * (hx1[0] - hx0[0]) / hx0[0]
    ax_a.annotate(
        u_minus(f"HUST$\\to$XJTU\n{hx_red:.0f}% RMSE"),
        xy=(11.95, 10.55), xytext=(14.8, 19.5),
        ha="center", va="center", fontsize=6.0, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.24,head_width=0.12",
                        color=GREEN, lw=0.68, shrinkA=1, shrinkB=2.0),
        zorder=7,
    )

    ax_a.axhline(90.0, color=BLACK, ls="--", lw=0.78, zorder=2)
    ax_a.text(3.30, 87.4, "Nominal 90% target", ha="left", va="top", fontsize=6.05, fontweight="bold")
    ax_a.text(20.95, 87.4, "Open: base  |  Filled: dimless  |  Size $\\propto W$",
              ha="right", va="top", fontsize=6.0)
    ax_a.set_xlabel("Cross-laboratory RMSE (pp)", fontsize=7.9)
    ax_a.set_ylabel("Pooled 90% coverage (%)", fontsize=7.9)
    ax_a.set_xlim(3.0, 21.35)
    ax_a.set_xticks([5, 7.5, 10, 12.5, 15, 17.5, 20])
    ax_a.set_xticklabels(["5", "7.5", "10", "12.5", "15", "17.5", "20"])
    ax_a.set_ylim(-5.5, 97.0)
    ax_a.set_yticks([0, 20, 40, 60, 80])
    ax_a.tick_params(axis="both", labelsize=6.8)
    ax_a.yaxis.grid(True, zorder=0)
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.265),
        ncol=2, frameon=False,
        fontsize=6.05, handletextpad=0.35, columnspacing=0.95, labelspacing=0.32, borderpad=0.25,
    )
    despine(ax_a)

    # Panel (b): 2x2 Predictor vs Width Decomposition with mechanistic delta callouts
    panel_title(ax_b, "b", "Predictor vs. width swap (MATR$\\leftrightarrow$HUST)", pad=6.0, fontsize=7.9)

    def pt_2x2(direction, p_fs, q_fs):
        r = cc_r[(cc_r["direction"] == direction) &
                 (cc_r["predictor_featset"] == p_fs) &
                 (cc_r["cal_quantile_from"] == q_fs)].iloc[0]
        return float(r["rmse"]), float(r["cov_pooled_90"]), float(r["conf_width"])

    for direction, col in (("HUST->MATR", BLUE), ("MATR->HUST", SKY)):
        p_f2 = pt_2x2(direction, "F2", "F2")
        p_f2p = pt_2x2(direction, "F2+", "F2+")
        p_swap_w = pt_2x2(direction, "F2+", "F2")
        p_swap_n = pt_2x2(direction, "F2", "F2+")

        if direction == "HUST->MATR":
            poly_x = [p_f2[0], p_swap_w[0], p_f2p[0], p_swap_n[0]]
            poly_y = [p_f2[1], p_swap_w[1], p_f2p[1], p_swap_n[1]]
            ax_b.fill(poly_x, poly_y, color=BLUE, alpha=0.075, zorder=1, lw=0)

        ax_b.annotate(
            "", xy=(p_f2p[0], p_f2p[1]), xytext=(p_f2[0], p_f2[1]),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.45, shrinkA=5.0, shrinkB=5.0, mutation_scale=8.5),
            zorder=4,
        )
        ax_b.annotate(
            "", xy=(p_swap_w[0], p_swap_w[1]), xytext=(p_f2[0], p_f2[1]),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.05, ls="--", shrinkA=4.5, shrinkB=4.5, mutation_scale=7.5),
            zorder=3,
        )
        ax_b.plot([p_f2[0], p_swap_n[0]], [p_f2[1], p_swap_n[1]], color=col, lw=1.05, ls=":", zorder=2)
        ax_b.plot([p_swap_w[0], p_f2p[0]], [p_swap_w[1], p_f2p[1]], color=col, lw=1.05, ls=":", zorder=2)

        is_mh = (direction == "MATR->HUST")
        cs = (22 + 2.2 * p_f2[2]) if is_mh else (30 + 2.8 * p_f2[2])
        cs2 = (22 + 2.2 * p_f2p[2]) if is_mh else (30 + 2.8 * p_f2p[2])
        ds_mk = 26 if is_mh else 40
        ax_b.scatter([p_f2[0]], [p_f2[1]], s=cs, color="white", edgecolor=col, lw=1.35, zorder=5)
        ax_b.scatter([p_f2p[0]], [p_f2p[1]], s=cs2, color=col, edgecolor="white", lw=0.75, zorder=6)
        ax_b.scatter([p_swap_w[0]], [p_swap_w[1]], s=ds_mk, marker="D", color="white", edgecolor=col, lw=1.15, zorder=5)
        ax_b.scatter([p_swap_n[0]], [p_swap_n[1]], s=ds_mk, marker="D", color=col, edgecolor="white", lw=0.65, zorder=5)

    h_f2 = pt_2x2("HUST->MATR", "F2", "F2")
    h_f2p = pt_2x2("HUST->MATR", "F2+", "F2+")
    h_sw = pt_2x2("HUST->MATR", "F2+", "F2")
    h_sn = pt_2x2("HUST->MATR", "F2", "F2+")
    m_f2 = pt_2x2("MATR->HUST", "F2", "F2")

    d_pred = h_sw[1] - h_f2[1]
    d_w_left = h_f2p[1] - h_sw[1]
    d_w_right = h_sn[1] - h_f2[1]

    # MATR->HUST F2+: unrounded value is 12.549787% -> 12.5% (matches Table 10 & Table S32;
    # CSV stores 2-dp rounded 12.55 which IEEE round() would double-round to 12.6%).
    hlab(ax_b, 7.42, 69.5, f"F2+ pred. at $W_{{\\mathrm{{F2}}}}$\n({h_sw[1]:.1f}%, $W{{=}}{h_sw[2]:.1f}$)",
         ha="center", va="bottom", fontsize=6.0, halo_lw=2.0)
    hlab(ax_b, 11.55, 50.8, f"F2 / $W_{{\\mathrm{{F2}}}}$\n({h_f2[1]:.1f}%)",
         ha="center", va="bottom", fontsize=6.0, halo_lw=2.0)
    hlab(ax_b, 7.24, 14.5, f"F2+ / $W_{{\\mathrm{{F2+}}}}$\n({h_f2p[1]:.1f}%, $W{{=}}{h_f2p[2]:.1f}$)",
         ha="center", va="top", fontsize=6.0, halo_lw=2.0)
    hlab(ax_b, 11.55, 5.2, f"F2 at $W_{{\\mathrm{{F2+}}}}$\n({h_sn[1]:.1f}%)",
         ha="center", va="top", fontsize=6.0, halo_lw=2.0)
    hlab(ax_b, 8.42, 31.2, f"MATR$\\to$HUST\nF2 ({m_f2[1]:.1f}%)",
         ha="center", va="bottom", fontsize=6.0, halo_lw=2.0)
    ann_f2p = ax_b.annotate(
        "F2+ (12.5%)",
        xy=(8.02, 12.1), xytext=(9.05, 8.8),
        ha="left", va="center", fontsize=6.0,
        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14", color=SKY, lw=0.75, shrinkA=1, shrinkB=2.5),
        zorder=7,
    )
    ann_f2p.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])

    # Dynamic mechanistic delta callouts along the 3 HUST->MATR counterfactual legs
    hlab(ax_b, 9.56, 60.4, f"{d_pred:+.1f} pp (pred.)", ha="center", va="center",
         fontsize=6.0, fontweight="bold", rotation=-10.0, halo_lw=1.8)
    hlab(ax_b, 7.18, 43.0, f"{d_w_left:+.1f} pp\n(width)", ha="right", va="center",
         fontsize=6.0, fontweight="bold", halo_lw=1.8)
    hlab(ax_b, 11.72, 27.8, f"{d_w_right:+.1f} pp", ha="left", va="center",
         fontsize=6.0, halo_lw=1.8)

    swap_handles = [
        Line2D([0], [0], color=SLATE_DARK, ls="-", lw=1.40, label="F2$\\to$F2+ observed"),
        Line2D([0], [0], color=SLATE_DARK, ls="--", lw=1.10, label="Predictor swap"),
        Line2D([0], [0], color=SLATE_DARK, ls=":", lw=1.15, label="Width swap (no CP guar.)"),
    ]
    leg_style = ax_b.legend(
        handles=swap_handles, loc="upper right", bbox_to_anchor=(0.99, 0.99),
        frameon=False,
        fontsize=6.0, handlelength=1.70, labelspacing=0.26, borderpad=0.20,
    )
    ax_b.add_artist(leg_style)

    dir_handles = [
        Line2D([0], [0], color=BLUE, lw=1.7, marker="o", ms=5.0, mec="white", mew=0.5, label="HUST$\\to$MATR"),
        Line2D([0], [0], color=SKY,  lw=1.7, marker="o", ms=5.0, mec="white", mew=0.5, label="MATR$\\to$HUST"),
    ]
    ax_b.legend(
        handles=dir_handles, loc="upper center", bbox_to_anchor=(0.50, -0.265),
        ncol=2, frameon=False,
        fontsize=6.2, handletextpad=0.45, columnspacing=1.4, borderpad=0.25,
    )

    # Whisper-thin horizontal hairline separating plot x-axis labels from open-canvas bottom legends
    fig.add_artist(Line2D([0.070, 0.986], [0.188, 0.188], transform=fig.transFigure,
                          color=LIGHT_GREY, lw=0.55, zorder=1))

    ax_b.set_xlabel("Cross-laboratory RMSE (pp)", fontsize=7.9)
    ax_b.set_ylabel("Pooled 90% coverage (%)", fontsize=7.9)
    ax_b.set_xlim(5.68, 12.82)
    ax_b.set_xticks([6, 7, 8, 9, 10, 11, 12])
    ax_b.set_ylim(-5.0, 84.0)
    ax_b.set_yticks([0, 20, 40, 60, 80])
    ax_b.tick_params(axis="both", labelsize=6.8)
    ax_b.yaxis.grid(True, zorder=0)
    despine(ax_b)

    return save_fig(fig, "fig09")


# ---------------------------------------------------------------------------
# SUPP FIG. S1 (figS01.pdf): 5-Dataset Contiguous Block-Split Sweep
# ---------------------------------------------------------------------------
def make_figS01():
    reset_rc()
    bs = pd.read_csv(RESULTS_DIR / "block_split_all5.csv")
    nasa = pd.read_csv(RESULTS_DIR / "block_size_curve_nasa.csv").rename(columns={"lobo_ref": "p2_ref"})
    nasa["dataset"] = "nasa"
    bs = pd.concat([nasa[["dataset", "model", "block", "rmse_mean", "rmse_sd", "p2_ref"]], bs], ignore_index=True)

    fig, axes = plt.subplots(1, 5, figsize=(W2, 2.22), sharey=False)
    fig.subplots_adjust(left=0.062, right=0.988, top=0.75, bottom=0.255, wspace=0.31)

    panels = [
        ("nasa", "NASA (4 cells)", [1, 8, 64],  [2, 3, 4, 5],           (1.65, 5.45),  (0.82, 80.0)),
        ("matr", "MATR",           [1, 10, 100],[1.8, 2.2, 2.6, 3.0, 3.4], (1.60, 3.42), (0.80, 260.0)),
        ("hust", "HUST",           [1, 10, 100],[0.20, 0.25, 0.30],     (0.165, 0.345),(0.80, 720.0)),
        ("xjtu", "XJTU",           [1, 10, 40], [1.0, 1.5, 2.0, 2.5],   (0.74, 2.52),  (0.82, 50.0)),
        ("tju",  "TJU",            [1, 10, 100],[1, 2, 3, 4],           (0.45, 4.40),  (0.80, 130.0)),
    ]
    ms = [
        ("Ridge",    SLATE,     "o", "--"),
        ("LightGBM", BLUE,      "s", "-"),
        ("XGBoost",  VERMILION, "^", "-."),
    ]

    for idx, (ax, (ds, ttl, xticks, yticks, ylim, xlim)) in enumerate(zip(axes, panels)):
        sub = bs[bs["dataset"] == ds]
        # Subtle warm wash for short-block leakage regime (b <= 10 cycles)
        ax.axvspan(xlim[0], 10.0, color=WARM_BG, alpha=0.68, zorder=0, lw=0)
        ax.axvline(10.0, color=VERMILION, ls=":", lw=0.55, alpha=0.55, zorder=1)
        p2_lgb = np.nan
        for mn, col, mk, ls in ms:
            g = sub[sub["model"] == mn].sort_values("block")
            if g.empty:
                continue
            x = g["block"].values.astype(float)
            y = g["rmse_mean"].values.astype(float)
            sd = g["rmse_sd"].values.astype(float)
            is_lgb = (mn == "LightGBM")
            is_xgb = (mn == "XGBoost")
            if np.nanmax(sd) > 0:
                ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.14, lw=0, zorder=1)
            halo_plot(
                ax, x, y, color=col, ls=ls, lw=1.45 if is_lgb else 1.05, halo_extra=0.70,
                zorder=5 if is_xgb else (4 if is_lgb else 3),
                marker=mk, ms=3.5 if is_lgb else 3.4,
                mfc="none" if is_xgb else col, mec=col if is_xgb else "white",
                mew=0.90 if is_xgb else 0.45,
            )
            p2 = float(g["p2_ref"].iloc[0])
            if np.isfinite(p2):
                ax.axhline(p2, color=col, ls=":", lw=0.78, alpha=0.85, zorder=2)
                if is_lgb:
                    p2_lgb = p2

        if ds == "nasa" and np.isfinite(p2_lgb):
            hlab(ax, 1.05, p2_lgb + 0.12, "LOBO", ha="left", va="bottom", fontsize=6.0, halo_lw=1.3)
        elif ds == "matr" and np.isfinite(p2_lgb):
            hlab(ax, 1.05, p2_lgb + 0.05, "P2", ha="left", va="bottom", fontsize=6.0, halo_lw=1.3)
        elif ds == "hust" and np.isfinite(p2_lgb):
            hlab(ax, 1.05, p2_lgb + 0.004, "P2", ha="left", va="bottom", fontsize=6.0, halo_lw=1.3)
        elif ds == "xjtu" and np.isfinite(p2_lgb):
            hlab(ax, 1.05, p2_lgb + 0.05, "P2", ha="left", va="bottom", fontsize=6.0, halo_lw=1.3)
        elif ds == "tju" and np.isfinite(p2_lgb):
            hlab(ax, 1.05, p2_lgb + 0.14, "P2", ha="left", va="bottom", fontsize=6.0, halo_lw=1.3)

        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t) for t in xticks], fontsize=6.5)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{t:g}" if ds not in ("matr", "hust") else f"{t:.2f}" if ds == "hust" else f"{t:.1f}"
                            for t in yticks], fontsize=6.5)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        style_log_minor_ticks(ax, "x")
        ax.tick_params(axis="y", labelsize=6.5)
        if idx == 0:
            ax.set_ylabel("Pooled RMSE (pp)", fontsize=7.6)
        ax.yaxis.grid(True, zorder=0)
        panel_title(ax, "abcde"[idx], ttl, pad=5.0, fontsize=7.6)
        despine(ax)

    leg_handles = [
        Line2D([0], [0], color=SLATE,     ls="--", lw=1.25, marker="o", ms=4.0, mec="white", mew=0.45, label="Ridge"),
        Line2D([0], [0], color=BLUE,      ls="-",  lw=1.55, marker="s", ms=4.2, mec="white", mew=0.45, label="LightGBM"),
        Line2D([0], [0], color=VERMILION, ls="-.", lw=1.25, marker="^", ms=4.0, mfc="white", mec=VERMILION, mew=0.9, label="XGBoost"),
        Line2D([0], [0], color=SLATE_DARK, ls=":", lw=0.95, label="Dotted: cell-disjoint P2 / LOBO"),
        Line2D([0], [0], color="#F6E2D1", lw=6.5, solid_capstyle="butt", label="Shaded: $b{\\leq}10$ short blocks"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper center", ncol=5, bbox_to_anchor=(0.515, 0.965),
        frameon=False, fontsize=6.5, handlelength=1.7, columnspacing=1.0, handletextpad=0.40,
    )
    fig.text(0.525, 0.055, "Contiguous block length $b$ (cycles)", ha="center", va="center", fontsize=7.8)
    return save_fig(fig, "figS01")


# ---------------------------------------------------------------------------
# SUPP FIG. S2 (fig04.pdf): Matched S_sat vs Hybrid Gain & Cohort Matching
# ---------------------------------------------------------------------------
def make_fig04():
    reset_rc()
    hyb = pd.read_csv(RESULTS_DIR / "hybrid_16regimes_matched_sat.csv")
    sv = pd.read_csv(RESULTS_DIR / "survivorship_common_support_audit.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.68), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(left=0.078, right=0.986, top=0.805, bottom=0.22, wspace=0.26)

    ax = axes[0]
    panel_title(ax, "a", "Matched $S_{\\mathrm{sat}}$ vs. hybrid gain (16 regimes)")
    ax.axhspan(0.0, 50.0, color=SAFE_BG, alpha=0.48, zorder=0, lw=0)
    ax.axhspan(-78.0, 0.0, color=WARM_BG, alpha=0.40, zorder=0, lw=0)
    ax.axhline(0.0, color=BLACK, ls="--", lw=0.78, zorder=2)

    for _, r in hyb.iterrows():
        ds = str(r["dataset"])
        _, col, mk = DS_MAP[ds]
        is_f1p = (r["featset"] == "F1+")
        s_sat_exact = ((float(r["R_sat_E_matched"]) / float(r["rmse_LightGBM"])) ** 2) * 100.0
        ax.scatter(
            s_sat_exact, float(r["rel_improv_vs_best_single_pct"]),
            s=44 if r["protocol"] == "PT" else 38,
            color="white" if is_f1p else col,
            edgecolor=col if is_f1p else "white",
            lw=1.20 if is_f1p else 0.55,
            marker=mk if r["protocol"] == "PT" else "P",
            zorder=6 if is_f1p else 5,
        )

    ax.text(-1.2, 44.5, "Hybrid improves", ha="left", va="center", fontsize=6.05, fontweight="bold")
    ax.text(-1.2, -71.5, "Best single wins", ha="left", va="center", fontsize=6.05, fontweight="bold")

    def _hrow(ds, pr, fs):
        return hyb[(hyb["dataset"] == ds) & (hyb["protocol"] == pr) & (hyb["featset"] == fs)].iloc[0]

    rh_hu = _hrow("hust", "PT", "F1")
    hu_mult = float(rh_hu["rmse_LightGBM"]) / float(rh_hu["rmse_Hybrid"])
    hu_vs_rdg = float(rh_hu["rel_improv_vs_best_single_pct"])
    rh_ma = _hrow("matr", "PT", "F1+")
    rh_xj = _hrow("xjtu", "PT_fixed", "F1+")
    rh_tj = _hrow("tju", "PT_fixed", "F1+")
    ax.annotate(
        f"HUST PT: {hu_mult:.1f}× vs. LGBM\n+{hu_vs_rdg:.1f}% vs. Ridge",
        xy=(76.1, 25.0), xytext=(80.5, 40.0),
        ha="right", va="center", fontsize=6.0,
        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14", color=GREEN, lw=0.62, shrinkA=1, shrinkB=2),
        zorder=7,
    )
    ax.annotate(
        f"MATR PT F1+\n({float(rh_ma['rel_improv_vs_best_single_pct']):+.1f}%)",
        xy=(24.4, 17.8), xytext=(29.2, 32.5),
        ha="center", va="bottom", fontsize=6.0,
        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14", color=BLUE, lw=0.62, shrinkA=1, shrinkB=2),
        zorder=7,
    )
    ax.annotate(
        f"XJTU PT-fix F1+\n(vs. Best: {float(rh_xj['rel_improv_vs_best_single_pct']):+.1f}%)",
        xy=(0.32, 3.47), xytext=(2.8, 17.0),
        ha="left", va="center", fontsize=6.0,
        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14", color=VERMILION, lw=0.62, shrinkA=1, shrinkB=3.0),
        zorder=7,
    )
    tj_gain_s = u_minus(f"{float(rh_tj['rel_improv_vs_best_single_pct']):+.1f}%")
    ax.annotate(
        f"TJU PT-fix F1+\n({tj_gain_s})",
        xy=(26.6, -66.8), xytext=(34.5, -59.0),
        ha="left", va="center", fontsize=6.0,
        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14", color=PURPLE, lw=0.62, shrinkA=1, shrinkB=2),
        zorder=7,
    )
    hlab(ax, 15.2, -37.0, "TJU PT F1", ha="center", fontsize=6.05)

    ds_handles = [
        Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markeredgecolor=col,
               markersize=4.8, label=dlbl)
        for _, dlbl, col, mk in DS_META
    ]
    leg_ds = ax.legend(
        handles=ds_handles, loc="lower right", bbox_to_anchor=(0.99, 0.135),
        ncol=2, frameon=False, fontsize=6.05, columnspacing=1.0, handletextpad=0.35,
    )
    ax.add_artist(leg_ds)
    ax.plot([0.648, 0.976], [0.148, 0.148], transform=ax.transAxes, color=LIGHT_GREY, lw=0.58, zorder=2)
    mk_handles = [
        Line2D([0], [0], marker="o", color="none", mfc=SLATE_DARK, mec="white", mew=0.45, ms=4.6, label="F1"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=SLATE_DARK, mew=1.05, ms=4.4, label="F1+"),
        Line2D([0], [0], marker="P", color="none", mfc=SLATE_DARK, mec="white", mew=0.45, ms=4.8, label="PT-fix"),
    ]
    ax.legend(
        handles=mk_handles, loc="lower right", bbox_to_anchor=(0.99, 0.015),
        ncol=3, frameon=False, fontsize=6.0, columnspacing=0.72, handletextpad=0.25,
    )

    ax.set_xlabel("Matched-feature saturation share $S_{\\mathrm{sat}}$ (%)", fontsize=7.9)
    ax.set_ylabel("Improvement vs. best single (%)\n(positive: hybrid wins)", fontsize=7.7)
    ax.set_xlim(-3.2, 82.5)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_ylim(-77, 50)
    ax.set_yticks([-60, -40, -20, 0, 20, 40])
    ax.tick_params(axis="both", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    ax = axes[1]
    panel_title(ax, "b", "Cohort matching gain ($R_{\\mathrm{Ctrl}}{-}R_{\\mathrm{Match}}$)")
    ax.axhspan(0.0, 0.35, color=SAFE_BG, alpha=0.48, zorder=0, lw=0)
    ax.axhspan(-0.17, 0.0, color=WARM_BG, alpha=0.40, zorder=0, lw=0)

    items = [
        ("matr", "common_p5_p95",          "MATR\ncom."),
        ("matr", "fixed_85_92",            "MATR\n85\u201392"),
        ("tju",  "common_p5_p95",          "TJU\ncom."),
        ("tju",  "fixed_85_92",            "TJU\n85\u201392"),
        ("xjtu", "common_p5_p95",          "XJTU\ncom."),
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
    bars_m = ax.bar(x, vals, width=0.56, color=cols, alpha=0.92, edgecolor="white", linewidth=0.50, zorder=3)
    peak_idx = int(np.argmax(vals))
    bars_m[peak_idx].set_edgecolor(BLUE_DARK)
    bars_m[peak_idx].set_linewidth(0.80)
    ax.axhline(0.0, color=BLACK, lw=0.80, zorder=4)
    for xi, v, oos in zip(x, vals, ooss):
        v_disp = 0.0 if abs(v) < 0.005 else v
        off = 0.015 if v >= 0 else -0.018
        va = "bottom" if v >= 0 else "top"
        lbl_str = "0.00" if v_disp == 0.0 else f"{v_disp:+.2f}"
        hlab(ax, xi, v + off, lbl_str, ha="center", va=va, fontsize=6.25, fontweight="bold")
        if oos >= 10:
            yp_oos = -0.108 if v >= 0 else 0.068
            y_stem = -0.066 if v >= 0 else 0.028
            ax.plot([xi, xi], [0.0, y_stem], color=SLATE, lw=0.60, zorder=2)
            ax.plot([xi - 0.14, xi + 0.14], [y_stem, y_stem], color=SLATE, lw=0.60, zorder=2)
            hlab(ax, xi, yp_oos, f"{oos:.1f}%\nOOS", ha="center", va="center",
                 fontsize=6.0, halo_lw=1.8, zorder=6)
    ax.text(5.40, 0.32, "Matching helps", ha="right", va="center", fontsize=6.05, fontweight="bold")
    ax.text(5.40, -0.145, "Hurts", ha="right", va="center", fontsize=6.05, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([it[2] for it in items], fontsize=6.35, linespacing=0.90)
    ax.set_ylabel("$\\Delta_{\\mathrm{match}}$ (pp; $>0$ helps)", fontsize=7.9)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(-0.17, 0.35)
    ax.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    return save_fig(fig, "fig04")


# ---------------------------------------------------------------------------
# SUPP FIG. S3 (fig06.pdf): Canonical LGBM - Ridge Delta & Batch-Corr Type-I
# ---------------------------------------------------------------------------
def make_fig06():
    reset_rc()
    can = pd.read_csv(RESULTS_DIR / "canonical_late40_metrics.csv")
    sim = pd.read_csv(RESULTS_DIR / "stat_batch_corr_sensitivity.csv")
    ss = sim[sim["kind"] == "mc_null_sim_1000"]

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.30), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.082, right=0.986, top=0.805, bottom=0.225, wspace=0.27)

    ax = axes[0]
    panel_title(ax, "a", "Canonical LGBM $-$ Ridge RMSE delta")
    ax.axhspan(0.0, 10.4, color=WARM_BG, alpha=0.50, zorder=0, lw=0)
    ax.axhspan(-4.6, 0.0, color=SAFE_BG, alpha=0.45, zorder=0, lw=0)

    prots = [("P0", "P0"), ("P2", "P2"), ("P3_canonical", "P3"), ("PT", "PT")]
    x = np.arange(4)
    bw = 0.195
    pt_deltas = {}
    for i, (ds, dlbl, col, mk) in enumerate(DS_META):
        vals = []
        for pk, _ in prots:
            rl = float(can[(can["dataset"] == ds) & (can["protocol"] == pk) & (can["model"] == "LightGBM")]["pooled_rmse"].iloc[0])
            rr = float(can[(can["dataset"] == ds) & (can["protocol"] == pk) & (can["model"] == "Ridge")]["pooled_rmse"].iloc[0])
            vals.append(rl - rr)
            if pk == "PT":
                pt_deltas[ds] = rl - rr
        bars_d = ax.bar(x + (i - 1.5) * bw, vals, bw, color=col, alpha=0.92,
                        edgecolor="white", linewidth=0.45, label=dlbl, zorder=3)
        if ds == "hust":
            bars_d[3].set_edgecolor(GREEN_DARK)
            bars_d[3].set_linewidth(0.85)
        elif ds == "xjtu":
            bars_d[3].set_edgecolor(VERMILION_DARK)
            bars_d[3].set_linewidth(0.80)
    ax.axhline(0.0, color=BLACK, lw=0.82, zorder=4)
    for xv in (0.5, 1.5, 2.5):
        ax.axvline(xv, color=GRID_COL, lw=0.50, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in prots], fontsize=7.0)
    ax.set_ylabel("LGBM $-$ Ridge RMSE (pp)\n(negative: LGBM wins)", fontsize=7.5)
    ax.set_xlim(-0.55, 3.68)
    ax.set_ylim(-4.6, 10.4)
    ax.set_yticks([-2.5, 0.0, 2.5, 5.0, 7.5, 10.0])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.25, columnspacing=1.1, handlelength=1.4)
    ax.text(1.85, 9.05, "Ridge lower (>0)", ha="center", va="center", fontsize=6.05, fontweight="bold")
    ax.text(3.60, -3.95, "LGBM lower (<0)", ha="right", va="center", fontsize=6.05, fontweight="bold")
    hlab(ax, 3.0 + (1 - 1.5) * bw, pt_deltas["hust"] + 0.36, f"HUST PT\n{pt_deltas['hust']:+.2f} pp", ha="center", va="bottom",
         fontsize=6.2, fontweight="bold")
    ax.annotate(
        f"XJTU PT\n{pt_deltas['xjtu']:+.2f} pp",
        xy=(3.0 + (2 - 1.5) * bw, pt_deltas["xjtu"] + 0.16), xytext=(3.34, 3.45),
        ha="center", va="center", fontsize=6.05,
        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.13",
                        color=VERMILION, lw=0.68, shrinkA=1, shrinkB=2.5),
        zorder=7,
    )
    despine(ax)

    ax = axes[1]
    panel_title(ax, "b", "Type-I error under intra-batch correlation")
    ax.axhspan(0.0, 5.0, color=SAFE_BG, alpha=0.72, zorder=0, lw=0)
    gradient_fill_between(ax, np.array([-0.02, 0.61]), 5.0, 82.0, VERMILION, max_alpha=0.075, n_layers=12, zorder=0)
    ax.plot([-0.02, 0.506], [5.0, 5.0], color=BLACK, ls="--", lw=0.75, zorder=2)
    styles = [
        ("MATR_3batch_70pol", "unit_signflip_type1",   BLUE,      "o", "-",  True,  "MATR (3b/70p) unit SF"),
        ("MATR_3batch_70pol", "unit_bootstrap_type1",  BLUE,      "s", "--", False, "MATR unit bootstrap"),
        ("XJTU_6batch_55cell","unit_signflip_type1",   VERMILION, "^", "-",  True,  "XJTU (6b/55c) unit SF"),
        ("MATR_3batch_70pol", "batch_mean_ttest_type1",GREEN,     "D", ":",  True,  "Batch-level $t$-test"),
    ]
    end_vals = {}
    for st, tname, col, mk, ls, filled, lbl in styles:
        g = ss[(ss["structure"] == st) & (ss["test"] == tname)].sort_values("rho_batch")
        ys_pct = g["p_or_null_rej"].values * 100.0
        end_vals[tname + "_" + st[:4]] = float(ys_pct[-1])
        halo_plot(
            ax, g["rho_batch"], ys_pct,
            color=col, ls=ls, lw=1.45, halo_extra=0.90, zorder=4 if filled else 5,
            marker=mk, ms=4.3 if filled else 3.9,
            mfc=col if filled else "white",
            mec="white" if filled else col,
            mew=0.55 if filled else 1.05,
            label=lbl,
        )
    lo_m = min(end_vals["unit_signflip_type1_MATR"], end_vals["unit_bootstrap_type1_MATR"])
    hi_m = max(end_vals["unit_signflip_type1_MATR"], end_vals["unit_bootstrap_type1_MATR"])
    hlab(ax, 0.514, 0.5 * (lo_m + hi_m), f"{lo_m:.0f}\u2013{hi_m:.0f}%",
         ha="left", va="center", fontsize=6.1, fontweight="bold")
    hlab(ax, 0.514, end_vals["unit_signflip_type1_XJTU"], f"{end_vals['unit_signflip_type1_XJTU']:.1f}%",
         ha="left", va="center", fontsize=6.1, fontweight="bold")
    hlab(ax, 0.514, end_vals["batch_mean_ttest_type1_MATR"], f"{end_vals['batch_mean_ttest_type1_MATR']:.1f}%",
         ha="left", va="center", fontsize=6.1, fontweight="bold")
    ax.text(0.45, 8.6, "5% nominal", ha="right", va="bottom", fontsize=6.15, fontweight="bold")
    ax.set_xlabel("Intra-batch correlation $\\rho_{\\mathrm{batch}}$", fontsize=7.9)
    ax.set_ylabel("Null rejection rate (%)", fontsize=7.9)
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlim(-0.02, 0.61)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.tick_params(axis="both", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.015), frameon=False,
              fontsize=6.05, handlelength=1.85, labelspacing=0.22)
    despine(ax)

    return save_fig(fig, "fig06")


# ---------------------------------------------------------------------------
# SUPP FIG. S4 (fig08.pdf): 13-Point Group Remoteness & LORO/LOCO/LOGO Audit
# ---------------------------------------------------------------------------
def make_fig08():
    reset_rc()
    dr = pd.read_csv(RESULTS_DIR / "distance_reference_audit.csv")
    rem = pd.read_csv(RESULTS_DIR / "group_remoteness_p3_variants.csv")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.58), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.075, right=0.986, top=0.805, bottom=0.225, wspace=0.26)

    ax = axes[0]
    panel_title(ax, "a", "Group-shift penalty vs. remoteness")
    xs = rem["r_g"].astype(float).values
    ys = rem["p3_p2_ratio_lgbm"].astype(float).values
    lx, ly = np.log10(xs), np.log10(ys)
    slope, ic = np.polyfit(lx, ly, 1)
    rho, _ = spearmanr(xs, ys)

    # OLS log-log fit + 95% confidence band for the mean regression line
    gx = np.logspace(np.log10(0.88), np.log10(34.0), 80)
    lgx = np.log10(gx)
    n = len(lx)
    yhat = ic + slope * lx
    s_err = np.sqrt(np.sum((ly - yhat) ** 2) / (n - 2))
    tcrit = float(student_t.ppf(0.975, df=n - 2))
    lxm = np.mean(lx)
    sxx = np.sum((lx - lxm) ** 2)
    band = tcrit * s_err * np.sqrt(1.0 / n + ((lgx - lxm) ** 2) / sxx)
    ax.fill_between(gx, 10 ** (ic + slope * lgx - band), 10 ** (ic + slope * lgx + band),
                    color=SLATE, alpha=0.14, lw=0, zorder=1)
    ax.plot(gx, 10 ** (ic + slope * lgx), color=SLATE_DARK, ls="--", lw=1.05, zorder=2)

    # Clean geometric log-log slope triangle above OLS line on [9.2, 16.2]
    sx0, sx1 = 9.2, 16.2
    sy0 = 10 ** (ic + slope * np.log10(sx0))
    sy1 = 10 ** (ic + slope * np.log10(sx1))
    ax.plot([sx0, sx0, sx1], [sy0, sy1, sy1], color=SLATE_DARK, lw=0.80, zorder=3)
    hlab(ax, 12.2, sy1 * 1.13, f"$\\beta = {slope:.2f}$", ha="center", va="bottom",
         fontsize=6.0, halo_lw=1.4)

    for _, row in rem.iterrows():
        ds = str(row["dataset"]).lower()
        _, col, mk = DS_MAP[ds]
        ax.scatter(float(row["r_g"]), float(row["p3_p2_ratio_lgbm"]), s=40,
                   color=col, marker=mk, edgecolor="white", lw=0.60, zorder=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.85, 36.0)
    ax.set_ylim(0.72, 17.8)

    # Subtle hairline leader ticks for paired MATR C/pol. and XJTU markers
    ax.plot([1.45, 1.14], [1.31, 1.54], color=SLATE, lw=0.50, alpha=0.65, zorder=3)
    ax.plot([1.56, 1.80], [1.31, 1.75], color=SLATE, lw=0.50, alpha=0.65, zorder=3)
    ax.plot([6.80, 6.08], [1.68, 2.08], color=SLATE, lw=0.50, alpha=0.65, zorder=3)
    ax.plot([7.30, 8.05], [1.68, 2.18], color=SLATE, lw=0.50, alpha=0.65, zorder=3)

    hlab(ax, 1.15, 0.90, "HUST id.", ha="left", va="center", fontsize=6.0)
    hlab(ax, 2.02, 5.15, "HUST clust.", ha="right", va="center", fontsize=6.0)
    hlab(ax, 2.25, 2.18, "MATR batch", ha="left", va="center", fontsize=6.0)
    hlab(ax, 1.16, 1.22, "MATR C/pol. ($\\times 2$)", ha="left", va="center", fontsize=6.0)
    hlab(ax, 24.4, 13.6, "TJU C-rate", ha="right", va="center", fontsize=6.0)
    hlab(ax, 3.45, 6.75, "TJU temp.", ha="center", fontsize=6.0)
    hlab(ax, 5.75, 6.50, "TJU type", ha="center", fontsize=6.0)
    hlab(ax, 17.5, 3.35, "TJU clust.", ha="center", fontsize=6.0)
    hlab(ax, 2.80, 3.85, "TJU t$\\times$c", ha="center", fontsize=6.0)
    hlab(ax, 7.05, 1.54, "XJTU", ha="center", fontsize=6.0)

    # Sleek borderless vertical-accent OLS callout
    ax.plot([0.032, 0.032], [0.885, 0.962], transform=ax.transAxes,
            color=SLATE_DARK, lw=2.0, solid_capstyle="round", zorder=8)
    ax.text(
        0.055, 0.924,
        f"OLS $\\beta = {slope:.2f}$, $\\rho = {rho:+.2f}$ ($n={n}$)",
        transform=ax.transAxes, ha="left", va="center", fontsize=6.2, fontweight="bold",
        zorder=8,
    )
    ds_handles = [
        Line2D([0], [0], marker=mk, linestyle="none", markerfacecolor=col,
               markeredgecolor="white", markeredgewidth=0.45, ms=4.8, label=dlbl)
        for _, dlbl, col, mk in DS_META
    ]
    ax.legend(handles=ds_handles, loc="lower right", ncol=2, frameon=False,
              fontsize=6.05, handletextpad=0.25, columnspacing=0.7, borderpad=0.22)
    ax.set_xticks([1, 2, 5, 10, 25])
    ax.set_yticks([1, 2, 5, 10])
    ax.set_xticklabels(["1", "2", "5", "10", "25"], fontsize=6.8)
    ax.set_yticklabels(["1", "2", "5", "10"], fontsize=6.8)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    style_log_minor_ticks(ax, "x")
    style_log_minor_ticks(ax, "y")
    ax.set_xlabel("Standardized remoteness $r_g$", fontsize=7.9)
    ax.set_ylabel("Error penalty (P3 / P2 RMSE)", fontsize=7.9)
    ax.yaxis.grid(True, zorder=0)
    despine(ax)

    ax = axes[1]
    panel_title(ax, "b", "Far-bin share: LORO vs. LOCO vs. LOGO")
    labels = ["MATR\nP2", "MATR\nPT", "HUST\nP2", "HUST\nPT",
              "XJTU\nP2", "XJTU\nPT", "TJU\nP2", "TJU\nPT"]
    xp = np.arange(len(labels))
    bw = 0.245
    ax.axvspan(1.5, 3.5, color=ALT_ROW, zorder=0, lw=0)
    ax.axvspan(5.5, 7.5, color=ALT_ROW, zorder=0, lw=0)
    xjtu_p2_logo = 0.0
    for i, (rt, col, lbl) in enumerate((("LORO", SLATE_BAR, "LORO"), ("LOCO", BLUE, "LOCO"), ("LOGO", GREEN, "LOGO"))):
        vals = []
        for ds in ("matr", "hust", "xjtu", "tju"):
            for pr in ("P2", "PT"):
                r = dr[(dr["dataset"] == ds) & (dr["protocol"] == pr) & (dr["ref_type"] == rt)]
                v = float(r["far_share_pct"].iloc[0]) if not r.empty else 0.0
                vals.append(v)
                if ds == "xjtu" and pr == "P2" and rt == "LOGO":
                    xjtu_p2_logo = v
        ax.bar(xp + (i - 1) * bw, vals, bw * 0.90, color=col, alpha=0.88 if i == 0 else 0.95,
               edgecolor="white", linewidth=0.45, label=lbl, zorder=3)
    ax.axhline(33.3, color=BLACK, ls="--", lw=0.78, label="33.3% nominal", zorder=4)
    # Elevated hairline callout so near-zero XJTU P2 LOGO (0.2%) clears flanking bars & dashed rule
    ann_x2 = ax.annotate(
        f"{xjtu_p2_logo:.1f}%",
        xy=(4.0 + bw, xjtu_p2_logo + 1.4),
        xytext=(4.0 + bw, 48.0),
        ha="center", va="bottom",
        fontsize=6.05, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                        color=GREEN_DARK, lw=0.72, shrinkA=1.5, shrinkB=1.5),
        zorder=7,
    )
    ann_x2.set_path_effects([pe.withStroke(linewidth=1.8, foreground="white")])
    h_loro = float(dr[(dr["dataset"] == "hust") & (dr["protocol"] == "P2") & (dr["ref_type"] == "LORO")]["far_share_pct"].iloc[0])
    h_logo = float(dr[(dr["dataset"] == "hust") & (dr["protocol"] == "P2") & (dr["ref_type"] == "LOGO")]["far_share_pct"].iloc[0])
    ann_hu = ax.annotate(
        f"HUST P2:\n{h_loro:.0f}% $\\to$ {h_logo:.0f}%",
        xy=(2.0 + bw, h_logo + 1.8), xytext=(2.0 - bw, 111.5), ha="center", va="center",
        fontsize=6.15, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.14", lw=0.72,
                        color=BLACK, connectionstyle="arc3,rad=-0.20"),
        zorder=7,
    )
    ann_hu.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=6.15, linespacing=0.90)
    ax.set_ylabel("Rows in Far bin (%)", fontsize=7.9)
    ax.set_xlim(-0.55, 7.55)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.grid(True, zorder=0)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.15,
              handletextpad=0.35, columnspacing=0.8)
    despine(ax)

    return save_fig(fig, "fig08")


def main():
    print("=== Revision 26 Unified Publication Figure Suite (10 figures) ===", flush=True)
    builders = [
        ("fig01", make_fig01),
        ("fig02", make_fig02),
        ("fig03", make_fig03),
        ("fig05", make_fig05),
        ("fig07", make_fig07),
        ("fig09", make_fig09),
        ("figS01", make_figS01),
        ("fig04", make_fig04),
        ("fig06", make_fig06),
        ("fig08", make_fig08),
    ]
    failed = {}
    for name, fn in builders:
        iss = fn()
        if iss:
            failed[name] = iss
    print(f"=== Done | total_figures={len(builders)} | figures_with_issues={len(failed)} ===")
    if failed:
        for k, v in failed.items():
            print(f"  ISSUE {k}: {v}")


if __name__ == "__main__":
    main()
