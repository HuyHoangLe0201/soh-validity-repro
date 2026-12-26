"""Revision 35: SNL Evaluation-Population Weighting Robustness (7 Estimands) &
SNL Paired Simultaneous Ranking-Reversal Inference + Sensitivity (locked seed=0).

Outputs:
  - snl_weighting_robustness_r35.csv
  - snl_ranking_reversal_inf_r35.csv
  - snl_ranking_reversal_sens_r35.csv
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import (
    FINE_GRID, OUT,
    build_model, cell_folds, load_ds, waterfill_alloc,
)
from exp_r32_p0_2_prospective_acq import (
    _causal_replay, _precompute_donor_traces,
)
from exp_r35_nested_and_strat_acq import _make_disjoint_dev_params

N_DRAWS = 20
BOOT_B = 4000
ESTIMANDS = (
    "Pooled_cycles",
    "Equal_cells",
    "Equal_chemistry",
    "Equal_groups",
    "LFP_only",
    "NCA_only",
    "NMC_only",
)


def _cell_meta(df_te: pd.DataFrame, te_cells: np.ndarray):
    """Per-cell counts, chemistry, group, and row-weight arrays."""
    sub = df_te.groupby("cell").agg(
        n=("cycle", "size"),
        chem=("chemistry", "first"),
        grp=("grp", "first"),
    ).reindex(te_cells)
    return (
        sub["n"].values.astype(float),
        sub["chem"].values.astype(str),
        sub["grp"].values.astype(str),
    )


def _weighted_rmse_from_sse(sse_c: np.ndarray, n_i: np.ndarray, chem_i: np.ndarray, grp_i: np.ndarray, est: str) -> float:
    if est == "Pooled_cycles":
        return math.sqrt(float(sse_c.sum() / max(n_i.sum(), 1e-12)))
    if est == "Equal_cells":
        return math.sqrt(float(np.mean(sse_c / np.maximum(n_i, 1e-12))))
    if est == "Equal_chemistry":
        vals = []
        for ch in ("LFP", "NCA", "NMC"):
            m = chem_i == ch
            if np.any(m):
                vals.append(float(sse_c[m].sum() / max(n_i[m].sum(), 1e-12)))
        return math.sqrt(float(np.mean(vals))) if vals else np.nan
    if est == "Equal_groups":
        vals = []
        for g in np.unique(grp_i):
            m = grp_i == g
            vals.append(float(sse_c[m].sum() / max(n_i[m].sum(), 1e-12)))
        return math.sqrt(float(np.mean(vals))) if vals else np.nan
    if est.endswith("_only"):
        ch = est.split("_")[0]
        m = chem_i == ch
        return math.sqrt(float(sse_c[m].sum() / max(n_i[m].sum(), 1e-12))) if np.any(m) else np.nan
    raise ValueError(est)


def _boot_rmse_vec(sse_c: np.ndarray, n_i: np.ndarray, chem_i: np.ndarray, grp_i: np.ndarray, bidx: np.ndarray, est: str) -> np.ndarray:
    """Fast vectorized cell-cluster bootstrap RMSE for any of the 7 estimands."""
    if est == "Pooled_cycles":
        return np.sqrt(sse_c[bidx].sum(axis=1) / np.maximum(n_i[bidx].sum(axis=1), 1e-12))
    if est == "Equal_cells":
        mse_i = sse_c / np.maximum(n_i, 1e-12)
        return np.sqrt(mse_i[bidx].mean(axis=1))
    if est == "Equal_chemistry":
        # Stratified-safe mean across present chemistries in each bootstrap draw
        B = bidx.shape[0]
        acc = np.zeros(B, dtype=float)
        cnt = np.zeros(B, dtype=float)
        for ch in ("LFP", "NCA", "NMC"):
            mc = (chem_i == ch).astype(float)
            s_ch = (sse_c * mc)[bidx].sum(axis=1)
            n_ch = (n_i * mc)[bidx].sum(axis=1)
            ok = n_ch > 0
            acc[ok] += s_ch[ok] / n_ch[ok]
            cnt[ok] += 1.0
        return np.sqrt(acc / np.maximum(cnt, 1.0))
    if est == "Equal_groups":
        B = bidx.shape[0]
        acc = np.zeros(B, dtype=float)
        cnt = np.zeros(B, dtype=float)
        for g in np.unique(grp_i):
            mg = (grp_i == g).astype(float)
            s_g = (sse_c * mg)[bidx].sum(axis=1)
            n_g = (n_i * mg)[bidx].sum(axis=1)
            ok = n_g > 0
            acc[ok] += s_g[ok] / n_g[ok]
            cnt[ok] += 1.0
        return np.sqrt(acc / np.maximum(cnt, 1.0))
    if est.endswith("_only"):
        ch = est.split("_")[0]
        mc = (chem_i == ch).astype(float)
        s_ch = (sse_c * mc)[bidx].sum(axis=1)
        n_ch = (n_i * mc)[bidx].sum(axis=1)
        out = np.full(bidx.shape[0], np.nan)
        ok = n_ch > 0
        out[ok] = np.sqrt(s_ch[ok] / n_ch[ok])
        return out
    raise ValueError(est)


def _strat_sample(by_cell: dict, cells: list, total: int, rng: np.random.Generator) -> np.ndarray:
    caps = [len(by_cell[c]) for c in cells]
    if total == sum(caps):
        return np.concatenate([by_cell[c] for c in cells if len(by_cell[c]) > 0])
    alloc = waterfill_alloc(caps, total)
    out = [by_cell[c] if kt == len(by_cell[c]) else rng.choice(by_cell[c], kt, replace=False) for c, kt in zip(cells, alloc) if kt > 0]
    return np.concatenate(out)


def _run_paired_dose_snl(
    d: pd.DataFrame,
    feats: list[str],
    n0: int,
    fold_seed: int = 0,
    n_draws: int = N_DRAWS,
    grid=FINE_GRID,
):
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    cfold = cell_folds(d, seed=fold_seed)
    te_cells = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    n_i, chem_i, grp_i = _cell_meta(d.loc[te_fix], te_cells)

    f_info = []
    for k in range(5):
        tc = cfold == k
        nc = ~tc
        ie = np.where(nc & tr_fix)[0]
        il = np.where(nc & te_fix)[0]
        te_idx = np.where(tc & te_fix)[0]
        if len(te_idx) > 0 and len(ie) > 0 and len(il) > 0:
            f_info.append({"k": k, "ie": ie, "il": il, "te_idx": te_idx})

    perms = {}
    for fi in f_info:
        for s in range(n_draws):
            rng = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["ie"].copy(); lp = fi["il"].copy()
            rng.shuffle(ep); rng.shuffle(lp)
            perms[(fi["k"], s)] = (ep, lp)

    p0_l = np.full(len(d), np.nan)
    p0_r = np.full(len(d), np.nan)
    for fi in f_info:
        p0_l[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["ie"]], y[fi["ie"]]).predict(X[fi["te_idx"]])
        p0_r[fi["te_idx"]] = build_model("Ridge", 1).fit(X[fi["ie"]], y[fi["ie"]]).predict(X[fi["te_idx"]])

    sse_l = {p: np.zeros(len(te_cells), dtype=float) for p in grid}
    sse_r = {p: np.zeros(len(te_cells), dtype=float) for p in grid}
    draw_delta = {est: {p: np.zeros(n_draws, dtype=float) for p in grid} for est in ("Pooled_cycles", "Equal_chemistry")}

    for p in grid:
        for s in range(n_draws):
            if p == 0.0:
                pl, pr = p0_l, p0_r
            else:
                pl = np.full(len(d), np.nan)
                pr = np.full(len(d), np.nan)
                for fi in f_info:
                    ep, lp = perms[(fi["k"], s)]
                    ne = len(ep)
                    nl = min(len(lp), max(1, int(round(p * ne))))
                    tr_i = np.concatenate([ep[: ne - nl], lp[:nl]])
                    pl[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                    pr[fi["te_idx"]] = build_model("Ridge", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
            sl = pd.Series((pl[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
            sr = pd.Series((pr[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
            sse_l[p] += sl / n_draws
            sse_r[p] += sr / n_draws
            for est in ("Pooled_cycles", "Equal_chemistry"):
                draw_delta[est][p][s] = _weighted_rmse_from_sse(sl, n_i, chem_i, grp_i, est) - _weighted_rmse_from_sse(sr, n_i, chem_i, grp_i, est)
    return te_cells, n_i, chem_i, grp_i, sse_l, sse_r, draw_delta


def _summarize_reversal(est: str, n_i, chem_i, grp_i, sse_l, sse_r, draw_delta, grid=FINE_GRID) -> list[dict]:
    m = len(n_i)
    rng = np.random.default_rng(2026)
    bidx = rng.integers(0, m, size=(BOOT_B, m))
    rL0_b = _boot_rmse_vec(sse_l[0.0], n_i, chem_i, grp_i, bidx, est)
    rR0_b = _boot_rmse_vec(sse_r[0.0], n_i, chem_i, grp_i, bidx, est)
    D0_b = rL0_b - rR0_b
    D0_pt = _weighted_rmse_from_sse(sse_l[0.0], n_i, chem_i, grp_i, est) - _weighted_rmse_from_sse(sse_r[0.0], n_i, chem_i, grp_i, est)

    pts, ses, Dbs, rows = [], [], [], []
    for p in grid:
        rL = _weighted_rmse_from_sse(sse_l[p], n_i, chem_i, grp_i, est)
        rR = _weighted_rmse_from_sse(sse_r[p], n_i, chem_i, grp_i, est)
        Dp = rL - rR
        Ip = Dp - D0_pt
        Db = _boot_rmse_vec(sse_l[p], n_i, chem_i, grp_i, bidx, est) - _boot_rmse_vec(sse_r[p], n_i, chem_i, grp_i, bidx, est)
        Ib = Db - D0_b
        se = max(float(np.nanstd(Db, ddof=1)), 1e-8)
        pts.append(Dp); ses.append(se); Dbs.append(Db)
        rev_boot = float(np.nanmean((D0_b > 0.0) & (Db < 0.0)))
        rev_draws = int(np.sum((draw_delta[est][0.0] > 0.0) & (draw_delta[est][p] < 0.0)))
        rows.append({
            "estimand": est, "N0": 300, "fold_seed": 0, "p_late": p,
            "n_test_cells": int(m), "n_draws": N_DRAWS,
            "rmse_lgbm": rL, "rmse_ridge": rR,
            "delta_pp": Dp,
            "delta_ci_lo": float(np.nanpercentile(Db, 2.5)),
            "delta_ci_hi": float(np.nanpercentile(Db, 97.5)),
            "interaction_pp": Ip,
            "inter_ci_lo": float(np.nanpercentile(Ib, 2.5)),
            "inter_ci_hi": float(np.nanpercentile(Ib, 97.5)),
            "prob_lgbm_wins": float(np.nanmean(Db < 0.0)),
            "frac_boot_reversals": rev_boot,
            "draw_reversals": rev_draws,
            "draw_delta_med": float(np.median(draw_delta[est][p])),
        })
    pts_a, ses_a = np.array(pts), np.array(ses)
    mat = np.vstack([Db - pt for Db, pt in zip(Dbs, pts_a)])
    t_max = np.nanmax(np.abs(mat) / ses_a[:, None], axis=0)
    c_sim = float(np.nanpercentile(t_max, 95.0))
    for r, pt, se in zip(rows, pts_a, ses_a):
        r["delta_sim_lo"] = float(pt - c_sim * se)
        r["delta_sim_hi"] = float(pt + c_sim * se)
        r["c_sim_95"] = c_sim
    p_cross = next((r["p_late"] for r in rows if r["delta_pp"] < 0.0), np.nan)
    p_robust = next((r["p_late"] for r in rows if r["delta_sim_hi"] < 0.0), np.nan)
    for r in rows:
        r["p_cross"] = p_cross
        r["p_robust"] = p_robust
    return rows


def main() -> None:
    t0 = time.time()
    d, feats = load_ds("snl")
    n0 = 300
    fold_seed = 0
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    tr_m, te_m = cycles <= n0, cycles > n0
    cfold = cell_folds(d, seed=fold_seed)
    te_cells = np.asarray(sorted(np.unique(cells[te_m]), key=str), dtype=object)
    n_i, chem_i, grp_i = _cell_meta(d.loc[te_m], te_cells)
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()

    print("=== R35 Step 3A: SNL 7-Estimand Weighting Robustness (locked seed=0) ===", flush=True)
    # 1) H1: P2 vs PT-fixed (LightGBM & Ridge)
    sse_p2, sse_pt = {}, {}
    for m in ("LightGBM", "Ridge"):
        p2 = np.full(len(d), np.nan)
        pt = np.full(len(d), np.nan)
        pt[te_m] = build_model(m, 1).fit(X[tr_m], y[tr_m]).predict(X[te_m])
        for k in range(5):
            tc = cfold == k
            mt = tc & te_m
            if mt.sum() > 0:
                p2[mt] = build_model(m, 1).fit(X[~tc], y[~tc]).predict(X[mt])
        sse_p2[m] = pd.Series((p2[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values
        sse_pt[m] = pd.Series((pt[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values

    # 2) H2: Exact-equal-budget factorial (LightGBM & Ridge)
    sse_fac = {}
    for m in ("LightGBM", "Ridge"):
        p = {kk: np.full(len(d), np.nan) for kk in ("A", "B", "C", "D")}
        for k in range(5):
            tc = cfold == k
            nc = ~tc
            mt = tc & te_m
            if mt.sum() == 0:
                continue
            nt_c = sorted(np.unique(cells[nc]), key=str)
            f_by = {c: np.where(nc & (cells == c))[0] for c in nt_c}
            e_by = {c: np.where(nc & tr_m & (cells == c))[0] for c in nt_c}
            idx_B = np.concatenate([e_by[c] for c in nt_c if len(e_by[c]) > 0])
            bn = len(idx_B)
            rng = np.random.default_rng(42000 + k)
            idx_A = _strat_sample(f_by, nt_c, bn, rng)
            t_e = np.where(tc & tr_m)[0]
            nt_take = min(len(t_e), int(0.5 * bn))
            ts = t_e if nt_take == len(t_e) else rng.choice(t_e, nt_take, replace=False)
            idx_D = np.concatenate([_strat_sample(e_by, nt_c, bn - nt_take, rng), ts])
            idx_C = np.concatenate([_strat_sample(f_by, nt_c, bn - nt_take, rng), ts])
            for kk, ii in (("A", idx_A), ("B", idx_B), ("C", idx_C), ("D", idx_D)):
                p[kk][mt] = build_model(m, 1).fit(X[ii], y[ii]).predict(X[mt])
        sse_fac[m] = {kk: pd.Series((p[kk][te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values for kk in ("A", "B", "C", "D")}

    # 3) Full-pool F_N SSE (LightGBM) for H3 recovery
    pf_l = np.full(len(d), np.nan)
    for k in range(5):
        tc = cfold == k
        mt = tc & te_m
        if mt.sum() > 0:
            pf_l[mt] = build_model("LightGBM", 1).fit(X[~tc], y[~tc]).predict(X[mt])
    sse_FN_l = pd.Series((pf_l[te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values

    # 4) H4 SSEs (Retro_Terminal, Retro_Sparse, Best causal full-pool at q=1.0, LightGBM, 20 draws)
    sse_h4 = {pol: np.zeros(len(te_cells), dtype=float) for pol in ("Retro_Terminal", "Retro_Sparse", "Prosp_Geometric", "Prosp_FixedStride_DevCal", "Prosp_FeatureDrift_PreCal", "Prosp_FeatureDrift_DevCal")}
    for k in range(5):
        tc = cfold == k
        nc = ~tc
        te_idx = np.where(tc & te_m)[0]
        if len(te_idx) == 0:
            continue
        tr_cells = np.asarray(sorted(np.unique(cells[nc]), key=str), dtype=object)
        elig_active = np.asarray([c for c in tr_cells if cell_max_cyc[c] >= n0], dtype=object)
        elig_with_late = np.asarray([c for c in elig_active if np.any(nc & te_m & (cells == c))], dtype=object)
        early_by_cell, late_by_cell = {}, {}
        for c in tr_cells:
            ee = np.where(nc & tr_m & (cells == c))[0]
            early_by_cell[c] = ee[np.argsort(cycles[ee], kind="mergesort")]
            ii = np.where(nc & te_m & (cells == c))[0]
            late_by_cell[c] = ii[np.argsort(cycles[ii], kind="mergesort")]
        Z, hrs_post, delta_precal = _precompute_donor_traces(d, feats, "snl", n0, tr_cells, nc, tr_m, te_m)
        dp = _make_disjoint_dev_params(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, delta_precal, seed=8800 + k)
        idx_e = np.where(nc & tr_m)[0]
        idx_l = np.where(nc & te_m)[0]
        for s in range(N_DRAWS):
            rng_s = np.random.default_rng(5000 + k * 100 + s)
            ep = idx_e.copy()
            rng_s.shuffle(ep)
            ne = len(ep)
            n_l_tgt = min(len(idx_l), max(1, int(round(0.05 * ne))))
            for pol in sse_h4:
                rng = np.random.default_rng(7000 + k * 100 + s)
                if pol in ("Retro_Terminal", "Retro_Sparse"):
                    caps = [len(late_by_cell[c]) for c in elig_with_late]
                    alloc = waterfill_alloc(caps, min(n_l_tgt, sum(caps)))
                    plk = []
                    for c, kt in zip(elig_with_late, alloc):
                        if kt <= 0:
                            continue
                        arr = late_by_cell[c]
                        Lc = len(arr)
                        if pol == "Retro_Sparse":
                            pt_i = np.linspace(0, Lc - 1, kt, dtype=int)
                            if len(np.unique(pt_i)) < kt:
                                pt_i = np.sort(np.round(np.linspace(0, Lc - 1, kt)).astype(int))
                        else:
                            pt_i = np.arange(Lc - kt, Lc, dtype=int)
                        plk.append(arr[pt_i])
                    picked = np.concatenate(plk)
                    n_acq = len(picked)
                else:
                    if pol == "Prosp_Geometric":
                        info = _causal_replay(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "geometric", dp["geom"], rng)
                    elif pol == "Prosp_FixedStride_DevCal":
                        info = _causal_replay(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "fixed_stride", dp["stride"], rng)
                    elif pol == "Prosp_FeatureDrift_PreCal":
                        info = _causal_replay(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "feature_drift", delta_precal, rng)
                    else:
                        info = _causal_replay(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "feature_drift", dp["drift"], rng)
                    picked = info["picked"]
                    n_acq = info["n_acq"]
                tr_i = ep if n_acq == 0 else np.concatenate([ep[: ne - n_acq], picked])
                pr = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[te_idx])
                sc = pd.Series((pr - y[te_idx]) ** 2, index=cells[te_idx]).groupby(level=0).sum().reindex(te_cells, fill_value=0.0).values
                sse_h4[pol] += sc / N_DRAWS

    # 5) Paired dose-response on SNL (locked seed=0, 20 draws, full 9-point grid)
    print("=== R35 Step 3B: SNL Paired Simultaneous Ranking-Reversal Inference (locked seed=0) ===", flush=True)
    te_cells2, n_i2, chem_i2, grp_i2, sse_l, sse_r, draw_delta = _run_paired_dose_snl(d, feats, n0=300, fold_seed=0, n_draws=N_DRAWS, grid=FINE_GRID)
    assert np.array_equal(te_cells, te_cells2)

    # Assemble 7-estimand weighting robustness table
    rng_b = np.random.default_rng(2026)
    bidx = rng_b.integers(0, len(n_i), size=(BOOT_B, len(n_i)))
    w_rows = []
    for est in ESTIMANDS:
        # H1
        l_p2 = _weighted_rmse_from_sse(sse_p2["LightGBM"], n_i, chem_i, grp_i, est)
        l_pt = _weighted_rmse_from_sse(sse_pt["LightGBM"], n_i, chem_i, grp_i, est)
        r_p2 = _weighted_rmse_from_sse(sse_p2["Ridge"], n_i, chem_i, grp_i, est)
        r_pt = _weighted_rmse_from_sse(sse_pt["Ridge"], n_i, chem_i, grp_i, est)
        # H2 Gamma_eq & 95% CI
        gam = {}
        for m in ("LightGBM", "Ridge"):
            sA, sB, sC, sD = sse_fac[m]["A"], sse_fac[m]["B"], sse_fac[m]["C"], sse_fac[m]["D"]
            rA = _weighted_rmse_from_sse(sA, n_i, chem_i, grp_i, est)
            rB = _weighted_rmse_from_sse(sB, n_i, chem_i, grp_i, est)
            rC = _weighted_rmse_from_sse(sC, n_i, chem_i, grp_i, est)
            rD = _weighted_rmse_from_sse(sD, n_i, chem_i, grp_i, est)
            g_pt = min(rB - rA, rD - rC) - max(abs(rC - rA), abs(rD - rB))
            rAb = _boot_rmse_vec(sA, n_i, chem_i, grp_i, bidx, est)
            rBb = _boot_rmse_vec(sB, n_i, chem_i, grp_i, bidx, est)
            rCb = _boot_rmse_vec(sC, n_i, chem_i, grp_i, bidx, est)
            rDb = _boot_rmse_vec(sD, n_i, chem_i, grp_i, bidx, est)
            gb = np.minimum(rBb - rAb, rDb - rCb) - np.maximum(np.abs(rCb - rAb), np.abs(rDb - rBb))
            gam[m] = (g_pt, float(np.nanpercentile(gb, 2.5)), float(np.nanpercentile(gb, 97.5)))
        # H3 (5% LightGBM)
        e_rmse = _weighted_rmse_from_sse(sse_l[0.0], n_i, chem_i, grp_i, est)
        f_rmse = _weighted_rmse_from_sse(sse_FN_l, n_i, chem_i, grp_i, est)
        p5_rmse = _weighted_rmse_from_sse(sse_l[0.05], n_i, chem_i, grp_i, est)
        gain_5 = e_rmse - p5_rmse
        rec_5 = 100.0 * gain_5 / max(e_rmse - f_rmse, 1e-12)
        gb5 = _boot_rmse_vec(sse_l[0.0], n_i, chem_i, grp_i, bidx, est) - _boot_rmse_vec(sse_l[0.05], n_i, chem_i, grp_i, bidx, est)
        # Crossing p_cross
        d0 = _weighted_rmse_from_sse(sse_l[0.0], n_i, chem_i, grp_i, est) - _weighted_rmse_from_sse(sse_r[0.0], n_i, chem_i, grp_i, est)
        pc = next((p for p in FINE_GRID if (_weighted_rmse_from_sse(sse_l[p], n_i, chem_i, grp_i, est) - _weighted_rmse_from_sse(sse_r[p], n_i, chem_i, grp_i, est)) < 0.0), np.nan)
        # H4
        rm_term = _weighted_rmse_from_sse(sse_h4["Retro_Terminal"], n_i, chem_i, grp_i, est)
        rm_sp = _weighted_rmse_from_sse(sse_h4["Retro_Sparse"], n_i, chem_i, grp_i, est)
        c_dict = {k: _weighted_rmse_from_sse(sse_h4[k], n_i, chem_i, grp_i, est) for k in ("Prosp_Geometric", "Prosp_FixedStride_DevCal", "Prosp_FeatureDrift_PreCal", "Prosp_FeatureDrift_DevCal")}
        best_c_pol = min(c_dict, key=c_dict.get)
        best_c_rm = c_dict[best_c_pol]
        w_rows.append({
            "estimand": est, "lgbm_P2": l_p2, "lgbm_PTfix": l_pt, "lgbm_ratio": l_pt / max(l_p2, 1e-12),
            "ridge_P2": r_p2, "ridge_PTfix": r_pt, "ridge_ratio": r_pt / max(r_p2, 1e-12),
            "lgbm_Gamma_eq": gam["LightGBM"][0], "lgbm_G_lo": gam["LightGBM"][1], "lgbm_G_hi": gam["LightGBM"][2],
            "ridge_Gamma_eq": gam["Ridge"][0], "ridge_G_lo": gam["Ridge"][1], "ridge_G_hi": gam["Ridge"][2],
            "h2_pass": bool(gam["LightGBM"][1] > 0 and gam["Ridge"][1] > 0),
            "lgbm_p0": e_rmse, "lgbm_p5": p5_rmse, "h3_gain_pp": gain_5,
            "h3_ci_lo": float(np.nanpercentile(gb5, 2.5)), "h3_ci_hi": float(np.nanpercentile(gb5, 97.5)),
            "h3_rec_pct": rec_5, "delta_p0_pp": d0, "p_cross": pc,
            "h4_term": rm_term, "h4_sparse": rm_sp, "h4_best_causal_pol": best_c_pol, "h4_best_causal": best_c_rm,
            "h4_pass": bool(rm_sp < rm_term and best_c_rm < rm_term),
        })
    df_w = pd.DataFrame(w_rows)
    df_w.to_csv(OUT / "snl_weighting_robustness_r35.csv", index=False)
    print("\n--- SNL 7-Estimand Weighting Robustness ---")
    print(df_w[["estimand", "lgbm_ratio", "lgbm_Gamma_eq", "ridge_Gamma_eq", "h2_pass", "h3_gain_pp", "h3_rec_pct", "delta_p0_pp", "p_cross", "h4_sparse", "h4_term", "h4_best_causal", "h4_pass"]].to_string(index=False))

    # Full paired simultaneous reversal tables for Pooled_cycles and Equal_chemistry
    rev_rows = []
    for est in ("Pooled_cycles", "Equal_chemistry"):
        rev_rows.extend(_summarize_reversal(est, n_i, chem_i, grp_i, sse_l, sse_r, draw_delta, grid=FINE_GRID))
    df_rev = pd.DataFrame(rev_rows)
    df_rev.to_csv(OUT / "snl_ranking_reversal_inf_r35.csv", index=False)
    for est in ("Pooled_cycles", "Equal_chemistry"):
        sr = df_rev[df_rev.estimand == est]
        print(f"\n--- SNL Reversal Inference ({est}): p_cross={sr.p_cross.iloc[0]}, p_robust={sr.p_robust.iloc[0]}, c_sim={sr.c_sim_95.iloc[0]:.3f} ---")
        print(sr[["p_late", "rmse_lgbm", "rmse_ridge", "delta_pp", "delta_ci_lo", "delta_ci_hi", "delta_sim_lo", "delta_sim_hi", "interaction_pp", "frac_boot_reversals", "draw_reversals"]].to_string(index=False))

    # Part C: SNL Sensitivity (5 outer partitions, leave-one-chemistry-out, leave-one-temperature-out)
    print("\n=== R35 Step 3C: SNL Reversal Sensitivity ===", flush=True)
    sub_grid = (0.0, 0.005, 0.01, 0.05)
    sens_rows = []
    checks = [("outer_partition", f"seed_{sd}", d, sd) for sd in (0, 1, 2, 3, 4)]
    for ch in ("LFP", "NCA", "NMC"):
        checks.append(("leave_one_chem_out", f"drop_{ch}", d[d["chemistry"] != ch].reset_index(drop=True), 0))
    for tp in sorted(d["temp_C"].unique()):
        checks.append(("leave_one_temp_out", f"drop_{tp}C", d[d["temp_C"] != tp].reset_index(drop=True), 0))

    for ctype, setting, dsub, sd in checks:
        tc, ni_s, ch_s, gr_s, sl_s, sr_s, _ = _run_paired_dose_snl(dsub, feats, n0=300, fold_seed=sd, n_draws=10, grid=sub_grid)
        for est in ("Pooled_cycles", "Equal_chemistry"):
            if ctype == "leave_one_chem_out" and est == "Equal_chemistry":
                continue
            d0 = _weighted_rmse_from_sse(sl_s[0.0], ni_s, ch_s, gr_s, est) - _weighted_rmse_from_sse(sr_s[0.0], ni_s, ch_s, gr_s, est)
            for p in sub_grid:
                rl = _weighted_rmse_from_sse(sl_s[p], ni_s, ch_s, gr_s, est)
                rr = _weighted_rmse_from_sse(sr_s[p], ni_s, ch_s, gr_s, est)
                dp = rl - rr
                sens_rows.append({
                    "check_type": ctype, "setting": setting, "estimand": est, "p_late": p,
                    "n_test_cells": int(len(ni_s)), "rmse_lgbm": rl, "rmse_ridge": rr,
                    "delta_pp": dp, "interaction_pp": dp - d0,
                    "reversed_from_p0": bool(d0 > 0.0 and dp < 0.0),
                })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT / "snl_ranking_reversal_sens_r35.csv", index=False)
    for ctype in ("outer_partition", "leave_one_chem_out", "leave_one_temp_out"):
        ss = df_sens[(df_sens.check_type == ctype) & (df_sens.estimand == "Pooled_cycles") & (df_sens.p_late == 0.01)]
        print(f"  {ctype:20s} (Pooled, p=1%): reversed={int(ss.reversed_from_p0.sum())}/{len(ss)}, D(1%)=[{ss.delta_pp.min():+.3f}, {ss.delta_pp.max():+.3f}]", flush=True)
    print(f"\nR35 SNL WEIGHTING+REVERSAL COMPLETE in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
