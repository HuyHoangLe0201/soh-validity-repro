"""Revision 17 Experiments (Optimized Parallel Runner, PNAS-Lens Strengthening Pass).

Usage:
  python exp_r17_pnas_insights.py --exp 12346   # Runs Exps 1, 2, 3, 4, 6 (saves CSVs incrementally)
  python exp_r17_pnas_insights.py --exp 5 --btr 200  # Runs Exp 5 training-cell retraining bootstrap
"""
from __future__ import annotations
import os

import argparse
import itertools
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev_r17"
# OUT created lazily inside main() when writing outputs
NR = SC / "new_results"

sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, folds, load_ds
from run_strengthen_experiments import late_mask
from run_q1_round2_tabular import CUTOFFS
from r2_exp01_donor_and_fixed_dose import cell_folds
from r3_exp01_donor_and_ci import _compute_fold_early_dists, _select_donors_r3

DATASETS = ("matr", "hust", "xjtu", "tju")
MODELS_4 = ("Ridge", "LightGBM", "XGBoost", "RandomForest")
MODELS_2 = ("Ridge", "LightGBM")
FINE_GRID = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25)
N_DRAWS = 20
BOOT_B = 4000
MAX_WORKERS = 10


def _build_m(name: str, n_jobs: int = 1, seed: int = 42):
    p = dict(DEFAULTS[name])
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "LightGBM":
        return lgb.LGBMRegressor(num_leaves=31, random_state=seed, verbose=-1, n_jobs=n_jobs, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(random_state=seed, verbosity=0, n_jobs=n_jobs, **p)
    if name == "RandomForest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=60, max_samples=0.3, random_state=seed, n_jobs=n_jobs, **p),
        )
    raise ValueError(name)


def _verify_order_stat_formula() -> float:
    max_err = 0.0
    count = 0
    for L in range(1, 15):
        for k in range(1, L + 1):
            denom = math.comb(L, k)
            e_emp = sum(m * math.comb(m - 1, k - 1) for m in range(k, L + 1)) / denom
            e_theo = k * (L + 1) / (k + 1)
            max_err = max(max_err, abs(e_emp - e_theo))
            count += 1
    assert count == 105 and max_err < 1e-12
    print(f"[CHECK] E[M_k] = k(L+1)/(k+1) exact check: {count} (L,k) pairs, max_err={max_err:.2e}", flush=True)
    return max_err


def _boot_dominance(n_i, sse_A, sse_B, sse_C, sse_D, B=BOOT_B, seed=2026) -> dict:
    m = len(n_i)
    ns0 = n_i.sum()
    rA = math.sqrt(float(sse_A.sum() / ns0))
    rB = math.sqrt(float(sse_B.sum() / ns0))
    rC = math.sqrt(float(sse_C.sum() / ns0))
    rD = math.sqrt(float(sse_D.sum() / ns0))
    L_pt = min(rB - rA, rD - rC)
    U_pt = max(abs(rC - rA), abs(rD - rB))
    G_pt = L_pt - U_pt
    dp = 0.5 * ((rB - rA) + (rD - rC))
    dt = 0.5 * ((rC - rA) + (rD - rB))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    rAb = np.sqrt(sse_A[idx].sum(axis=1) / ns)
    rBb = np.sqrt(sse_B[idx].sum(axis=1) / ns)
    rCb = np.sqrt(sse_C[idx].sum(axis=1) / ns)
    rDb = np.sqrt(sse_D[idx].sum(axis=1) / ns)
    Lb = np.minimum(rBb - rAb, rDb - rCb)
    Ub = np.maximum(np.abs(rCb - rAb), np.abs(rDb - rBb))
    Gb = Lb - Ub
    return {
        "A": rA, "B": rB, "C": rC, "D": rD,
        "B_minus_A": rB - rA, "D_minus_C": rD - rC,
        "C_minus_A": rC - rA, "D_minus_B": rD - rB,
        "delta_pool": dp, "delta_target": dt,
        "L_stage": L_pt, "L_lo": float(np.percentile(Lb, 2.5)), "L_hi": float(np.percentile(Lb, 97.5)),
        "U_target": U_pt, "U_lo": float(np.percentile(Ub, 2.5)), "U_hi": float(np.percentile(Ub, 97.5)),
        "Gamma": G_pt, "Gamma_lo": float(np.percentile(Gb, 2.5)), "Gamma_hi": float(np.percentile(Gb, 97.5)),
        "prob_gamma_pos": float(np.mean(Gb > 0.0)),
        "ratio_L_over_U": float(L_pt / U_pt) if U_pt > 1e-12 else float("inf"),
        "L_gt_U": bool(L_pt > U_pt),
        "n_test_cells": int(m),
    }


def _waterfill_alloc(caps: list[int], total: int) -> list[int]:
    s = sum(caps)
    assert total <= s, f"Cannot allocate {total} from {s}"
    if total == 0:
        return [0] * len(caps)
    exact = [c * total / s for c in caps]
    alloc = [min(c, int(math.floor(ex))) for c, ex in zip(caps, exact)]
    rem = total - sum(alloc)
    if rem > 0:
        order = np.argsort([-(ex - math.floor(ex)) for ex in exact], kind="mergesort")
        for oi in order:
            if alloc[oi] < caps[oi]:
                alloc[oi] += 1
                rem -= 1
                if rem == 0:
                    break
    for oi in range(len(caps)):
        while rem > 0 and alloc[oi] < caps[oi]:
            alloc[oi] += 1
            rem -= 1
    assert sum(alloc) == total
    return alloc


def _task_exp1(args: tuple[str, str, str]) -> dict:
    ds, regime, m = args
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    n0 = CUTOFFS[ds]
    if regime == "fixed_N0":
        tr_mask = cycles <= n0
        te_mask = cycles > n0
        cfold = cell_folds(d, seed=100)
        split_list = [(np.where(cfold != k)[0], np.where(cfold == k)[0]) for k in range(5)]
    else:
        late_p = late_mask(d)
        tr_mask = ~late_p
        te_mask = late_p
        split_list = list(folds(d, "P2", 0))
    te_cells = np.asarray(sorted(np.unique(cells[te_mask]), key=str), dtype=object)
    pA = np.full(len(d), np.nan)
    pB = np.full(len(d), np.nan)
    pC = np.full(len(d), np.nan)
    pD = np.full(len(d), np.nan)
    pD[te_mask] = _build_m(m, n_jobs=1).fit(X[tr_mask], y[tr_mask]).predict(X[te_mask])
    for _, te_idx in split_list:
        te_c = np.zeros(len(d), dtype=bool)
        te_c[te_idx] = True
        m_te = te_c & te_mask
        if m_te.sum() == 0:
            continue
        pA[m_te] = _build_m(m, n_jobs=1).fit(X[~te_c], y[~te_c]).predict(X[m_te])
        pB[m_te] = _build_m(m, n_jobs=1).fit(X[(~te_c) & tr_mask], y[(~te_c) & tr_mask]).predict(X[m_te])
        pC[m_te] = _build_m(m, n_jobs=1).fit(X[(~te_c) | (te_c & tr_mask)], y[(~te_c) | (te_c & tr_mask)]).predict(X[m_te])
    df_c = pd.DataFrame({
        "cell": cells[te_mask],
        "sA": (pA[te_mask] - y[te_mask]) ** 2,
        "sB": (pB[te_mask] - y[te_mask]) ** 2,
        "sC": (pC[te_mask] - y[te_mask]) ** 2,
        "sD": (pD[te_mask] - y[te_mask]) ** 2,
    }).groupby("cell").agg(n=("sA", "size"), sA=("sA", "sum"), sB=("sB", "sum"), sC=("sC", "sum"), sD=("sD", "sum")).reindex(te_cells)
    res = _boot_dominance(df_c["n"].values, df_c["sA"].values, df_c["sB"].values, df_c["sC"].values, df_c["sD"].values)
    res.update({"dataset": ds, "regime": regime, "N0": n0 if regime == "fixed_N0" else -1, "model": m})
    return res


def _prep_fixed_folds(ds: str):
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    cell_grp_map = d.groupby("cell")["grp"].first().to_dict()
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()
    n0 = CUTOFFS[ds]
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    cfold = cell_folds(d, seed=100)
    te_cells_fix = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    f_info = []
    for k in range(5):
        te_c = cfold == k
        tr_c = ~te_c
        idx_full = np.where(tr_c)[0]
        idx_early = np.where(tr_c & tr_fix)[0]
        idx_late = np.where(tr_c & te_fix)[0]
        te_idx = np.where(te_c & te_fix)[0]
        tr_cells = np.asarray(sorted(np.unique(cells[tr_c]), key=str), dtype=object)
        elig_active = np.asarray([c for c in tr_cells if cell_max_cyc[c] >= n0], dtype=object)
        elig_with_late = np.asarray([c for c in elig_active if np.any(tr_c & te_fix & (cells == c))], dtype=object)
        D_fold, c2pos = _compute_fold_early_dists(d, feats, tr_c & tr_fix, elig_active)
        early_by_cell = {c: np.sort(np.where(tr_c & tr_fix & (cells == c))[0]) for c in tr_cells}
        late_by_cell = {}
        for c in tr_cells:
            ii = np.where(tr_c & te_fix & (cells == c))[0]
            late_by_cell[c] = ii[np.argsort(cycles[ii], kind="mergesort")]
        full_pool_C_cycle = float(sum((cycles[late_by_cell[c]].max() - n0) for c in elig_with_late))
        full_pool_C_par = float(max((cycles[late_by_cell[c]].max() - n0) for c in elig_with_late))
        f_info.append({
            "k": k, "idx_full": idx_full, "idx_early": idx_early, "idx_late": idx_late, "te_idx": te_idx,
            "tr_cells": tr_cells, "elig_active": elig_active, "elig_with_late": elig_with_late,
            "D_fold": D_fold, "c2pos": c2pos,
            "early_by_cell": early_by_cell, "late_by_cell": late_by_cell,
            "full_pool_C_cycle": full_pool_C_cycle, "full_pool_C_par": full_pool_C_par,
        })
    return d, X, y, cells, cycles, cell_grp_map, n0, tr_fix, te_fix, te_cells_fix, f_info


def _get_baselines(X, y, cells, te_fix, te_cells_fix, f_info, m):
    pf = np.full(len(y), np.nan)
    pe = np.full(len(y), np.nan)
    for fi in f_info:
        if len(fi["te_idx"]) == 0:
            continue
        pf[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        pe[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    rf = float(np.sqrt(np.mean((pf[te_fix] - y[te_fix]) ** 2)))
    re_ = float(np.sqrt(np.mean((pe[te_fix] - y[te_fix]) ** 2)))
    dfc = pd.DataFrame({
        "cell": cells[te_fix],
        "sf": (pf[te_fix] - y[te_fix]) ** 2,
        "se": (pe[te_fix] - y[te_fix]) ** 2,
    }).groupby("cell").agg(n=("sf", "size"), sf=("sf", "sum"), se=("se", "sum")).reindex(te_cells_fix)
    return pf, pe, rf, re_, dfc


def _task_exp2(args: tuple[str, str]) -> list[dict]:
    ds, m = args
    d, X, y, cells, cycles, cell_grp_map, n0, tr_fix, te_fix, te_cells_fix, f_info = _prep_fixed_folds(ds)
    pf, pe, rf, re_, dfc = _get_baselines(X, y, cells, te_fix, te_cells_fix, f_info, m)
    gap = re_ - rf
    nested_perms = {}
    for fi in f_info:
        for s in range(N_DRAWS):
            rng = np.random.default_rng(5000 + fi["k"] * 100 + s)
            e_perm = fi["idx_early"].copy()
            l_perm = fi["idx_late"].copy()
            rng.shuffle(e_perm)
            rng.shuffle(l_perm)
            nested_perms[(fi["k"], s)] = (e_perm, l_perm)

    rmses_by_p = {p: np.zeros(N_DRAWS) for p in FINE_GRID}
    recs_by_p = {p: np.zeros(N_DRAWS) for p in FINE_GRID}
    n_late_mean = {}
    sse_accum = {0.01: np.zeros(len(te_cells_fix)), 0.05: np.zeros(len(te_cells_fix))}
    for p in FINE_GRID:
        nl_list = []
        for s in range(N_DRAWS):
            preds = np.full(len(d), np.nan)
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                e_perm, l_perm = nested_perms[(fi["k"], s)]
                n_e = len(e_perm)
                n_l = 0 if p == 0.0 else min(len(l_perm), max(1, int(round(p * n_e))))
                nl_list.append(n_l)
                if n_l == 0:
                    preds[fi["te_idx"]] = pe[fi["te_idx"]]
                else:
                    tr_idx = np.concatenate([e_perm[: n_e - n_l], l_perm[:n_l]])
                    preds[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
            rm = float(np.sqrt(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
            rmses_by_p[p][s] = rm
            recs_by_p[p][s] = 100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan
            if p in sse_accum:
                sc = pd.Series((preds[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells_fix).values
                sse_accum[p] += sc
        n_late_mean[p] = float(np.mean(nl_list))

    d01 = rmses_by_p[0.0] - rmses_by_p[0.01]
    d05 = rmses_by_p[0.0] - rmses_by_p[0.05]
    d525 = rmses_by_p[0.05] - rmses_by_p[0.25]
    g15 = 100.0 * d01 / np.maximum(d05, 1e-12)
    wins = int(np.sum(d01 > d525))
    med_recs = np.array([np.median(recs_by_p[p]) for p in FINE_GRID])
    iso_recs = IsotonicRegression(increasing=True).fit_transform(np.arange(len(FINE_GRID)), med_recs)
    p50_raw = next((p for p, r in zip(FINE_GRID, med_recs) if r >= 50.0), np.nan)
    p80_raw = next((p for p, r in zip(FINE_GRID, med_recs) if r >= 80.0), np.nan)
    p50_iso = next((p for p, r in zip(FINE_GRID, iso_recs) if r >= 50.0), np.nan)
    p80_iso = next((p for p, r in zip(FINE_GRID, iso_recs) if r >= 80.0), np.nan)

    boot_cis = {}
    n_vec, sf_vec, se_vec = dfc["n"].values, dfc["sf"].values, dfc["se"].values
    for pc in (0.01, 0.05):
        sc_vec = sse_accum[pc] / N_DRAWS
        rng = np.random.default_rng(2026)
        bidx = rng.integers(0, len(n_vec), size=(BOOT_B, len(n_vec)))
        ns = n_vec[bidx].sum(axis=1)
        rb = 100.0 * (np.sqrt(se_vec[bidx].sum(axis=1) / ns) - np.sqrt(sc_vec[bidx].sum(axis=1) / ns)) / (
            np.sqrt(se_vec[bidx].sum(axis=1) / ns) - np.sqrt(sf_vec[bidx].sum(axis=1) / ns)
        )
        boot_cis[pc] = (float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5)))

    rows = []
    for idx_p, p in enumerate(FINE_GRID):
        rr, rc = rmses_by_p[p], recs_by_p[p]
        ci_lo, ci_hi = boot_cis.get(p, (np.nan, np.nan))
        rows.append({
            "dataset": ds, "N0": n0, "model": m, "p_late": p,
            "E_n_ref": re_, "F_N_ref": rf, "n_late_mean": n_late_mean[p],
            "rmse_median": float(np.median(rr)), "rmse_mean": float(np.mean(rr)),
            "rmse_q025": float(np.percentile(rr, 2.5)), "rmse_q975": float(np.percentile(rr, 97.5)),
            "rec_median_pct": float(np.median(rc)), "rec_iso_pct": float(iso_recs[idx_p]),
            "rec_q025_pct": float(np.percentile(rc, 2.5)), "rec_q975_pct": float(np.percentile(rc, 97.5)),
            "cluster_ci_lo_pct": ci_lo, "cluster_ci_hi_pct": ci_hi,
            "G_1_given_5_med_pct": float(np.median(g15)),
            "G_1_given_5_q025_pct": float(np.percentile(g15, 2.5)),
            "G_1_given_5_q975_pct": float(np.percentile(g15, 97.5)),
            "d01_med_pp": float(np.median(d01)), "d525_med_pp": float(np.median(d525)),
            "wins_d01_gt_d525": wins, "n_draws": N_DRAWS,
            "p50_raw": p50_raw, "p80_raw": p80_raw, "p50_iso": p50_iso, "p80_iso": p80_iso,
        })
    return rows


def _task_exp3(args: tuple[str, str]) -> list[dict]:
    ds, m = args
    d, X, y, cells, cycles, cell_grp_map, n0, tr_fix, te_fix, te_cells_fix, f_info = _prep_fixed_folds(ds)
    pf, pe, rf, re_, _ = _get_baselines(X, y, cells, te_fix, te_cells_fix, f_info, m)
    gap = re_ - rf
    nested_e = {}
    for fi in f_info:
        for s in range(N_DRAWS):
            rng = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_early"].copy()
            rng.shuffle(ep)
            nested_e[(fi["k"], s)] = ep

    rows = []
    for st in ("Early_only", "Immediate_extension", "Uniform_late", "Sparse_checkpoints", "Terminal_sampling", "Early_diverse_uniform", "Early_diverse_immediate"):
        rm_list, rec_list, n_obs_l, n_don_l, cc_l, ccp_l, cp_l, cpp_l, mke_l, mkt_l = [], [], [], [], [], [], [], [], [], []
        feas = 0
        for s in range(N_DRAWS):
            preds = np.full(len(d), np.nan)
            ok = True
            fo, fd, fc, fcp, fpar, fparp = [], [], [], [], [], []
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                ep = nested_e[(fi["k"], s)]
                n_e = len(ep)
                if st == "Early_only":
                    preds[fi["te_idx"]] = pe[fi["te_idx"]]
                    fo.append(n_e); fd.append(0); fc.append(0.0); fcp.append(0.0); fpar.append(0.0); fparp.append(0.0)
                    continue
                n_l = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                if st in ("Early_diverse_uniform", "Early_diverse_immediate"):
                    n_don = max(1, int(round(0.25 * len(fi["elig_active"]))))
                    donors = _select_donors_r3(fi["elig_active"], n_don, "Early_feature_diverse", rng, cell_grp_map, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS)
                else:
                    donors = fi["elig_with_late"]
                caps = [len(fi["late_by_cell"][c]) for c in donors]
                if sum(caps) < n_l:
                    ok = False
                    continue
                alloc = _waterfill_alloc(caps, n_l)
                picked, used_don, ccyc, cpar = [], 0, 0.0, 0.0
                for c, k_take in zip(donors, alloc):
                    if k_take <= 0:
                        continue
                    used_don += 1
                    arr = fi["late_by_cell"][c]
                    L_c = len(arr)
                    if st in ("Immediate_extension", "Early_diverse_immediate"):
                        pt = np.arange(k_take, dtype=int)
                    elif st in ("Uniform_late", "Early_diverse_uniform"):
                        pt = np.sort(rng.choice(L_c, size=k_take, replace=False))
                    elif st == "Sparse_checkpoints":
                        pt = np.linspace(0, L_c - 1, k_take, dtype=int)
                        if len(np.unique(pt)) < k_take:
                            pt = np.sort(np.round(np.linspace(0, L_c - 1, k_take)).astype(int))
                    else:
                        pt = np.arange(L_c - k_take, L_c, dtype=int)
                    sel = arr[pt]
                    picked.append(sel)
                    depth = float(cycles[sel].max() - n0)
                    ccyc += depth
                    cpar = max(cpar, depth)
                    mke_l.append(float((pt[-1] + 1) / L_c))
                    mkt_l.append(float((k_take * (L_c + 1) / (k_take + 1)) / L_c))
                tr_idx = np.concatenate([ep[: n_e - n_l], np.concatenate(picked)])
                preds[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                fo.append(n_e); fd.append(used_don); fc.append(ccyc)
                fcp.append(100.0 * ccyc / max(fi["full_pool_C_cycle"], 1e-12))
                fpar.append(cpar)
                fparp.append(100.0 * cpar / max(fi["full_pool_C_par"], 1e-12))
            if not ok:
                continue
            feas += 1
            rm = float(np.sqrt(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
            rm_list.append(rm)
            rec_list.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
            n_obs_l.append(float(np.mean(fo))); n_don_l.append(float(np.mean(fd)))
            cc_l.append(float(np.mean(fc))); ccp_l.append(float(np.mean(fcp)))
            cp_l.append(float(np.mean(fpar))); cpp_l.append(float(np.mean(fparp)))
        rows.append({
            "dataset": ds, "N0": n0, "model": m, "strategy": st,
            "feasible_draws": feas, "n_draws": N_DRAWS, "E_n_ref": re_, "F_N_ref": rf,
            "rmse_median": float(np.median(rm_list)) if rm_list else np.nan,
            "rmse_q025": float(np.percentile(rm_list, 2.5)) if rm_list else np.nan,
            "rmse_q975": float(np.percentile(rm_list, 97.5)) if rm_list else np.nan,
            "rec_median_pct": float(np.median(rec_list)) if rec_list else np.nan,
            "rec_q025_pct": float(np.percentile(rec_list, 2.5)) if rec_list else np.nan,
            "rec_q975_pct": float(np.percentile(rec_list, 97.5)) if rec_list else np.nan,
            "mean_N_obs": float(np.mean(n_obs_l)) if n_obs_l else np.nan,
            "mean_N_donor": float(np.mean(n_don_l)) if n_don_l else np.nan,
            "mean_C_cycle": float(np.mean(cc_l)) if cc_l else np.nan,
            "mean_C_cycle_pct": float(np.mean(ccp_l)) if ccp_l else np.nan,
            "mean_C_parallel": float(np.mean(cp_l)) if cp_l else np.nan,
            "mean_C_parallel_pct": float(np.mean(cpp_l)) if cpp_l else np.nan,
            "mean_Mk_over_L_emp": float(np.mean(mke_l)) if mke_l else np.nan,
            "mean_Mk_over_L_theo": float(np.mean(mkt_l)) if mkt_l else np.nan,
        })
    return rows


def _task_exp4_6(args: tuple[str, str]) -> tuple[list[dict], list[dict]]:
    ds, m = args
    d, X, y, cells, cycles, cell_grp_map, n0, tr_fix, te_fix, te_cells_fix, f_info = _prep_fixed_folds(ds)
    pf, pe, rf, re_, _ = _get_baselines(X, y, cells, te_fix, te_cells_fix, f_info, m)
    gap = re_ - rf

    # Exp 4: Exact Same-Cell Matched Replacement |E_i| = |L_i| = k_i
    match_rows = []
    for cname, q, strat in (("All_active_100pct", 1.0, "All"), ("Random_25pct", 0.25, "Random"), ("EarlyDiv_25pct", 0.25, "Early_feature_diverse")):
        rm_list, rec_list, ndon_list, max_cd = [], [], [], []
        feas = 0
        for s in range(N_DRAWS):
            preds = np.full(len(d), np.nan)
            ok, f_ndon, f_cd = True, [], 0
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                n_e = len(fi["idx_early"])
                n_l = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                rng = np.random.default_rng(9000 + fi["k"] * 100 + s)
                if q >= 1.0:
                    donors = fi["elig_with_late"]
                else:
                    n_don = max(1, int(round(q * len(fi["elig_active"]))))
                    donors = _select_donors_r3(fi["elig_active"], n_don, strat, rng, cell_grp_map, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS)
                caps = [min(len(fi["early_by_cell"][c]), len(fi["late_by_cell"][c])) for c in donors]
                if sum(caps) < n_l:
                    ok = False
                    continue
                alloc = _waterfill_alloc(caps, n_l)
                k_map = {c: kt for c, kt in zip(donors, alloc)}
                parts, used_don = [], 0
                for c in fi["tr_cells"]:
                    ea = fi["early_by_cell"][c]
                    kt = k_map.get(c, 0)
                    if kt <= 0:
                        parts.append(ea)
                    else:
                        used_don += 1
                        parts.append(np.concatenate([rng.choice(ea, size=len(ea) - kt, replace=False), rng.choice(fi["late_by_cell"][c], size=kt, replace=False)]))
                tr_idx = np.concatenate(parts)
                assert len(tr_idx) == n_e
                vc = pd.Series(cells[tr_idx]).value_counts().to_dict()
                for c in fi["tr_cells"]:
                    df_c = abs(vc.get(c, 0) - len(fi["early_by_cell"][c]))
                    assert df_c == 0
                    f_cd = max(f_cd, df_c)
                preds[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                f_ndon.append(used_don)
            if not ok:
                continue
            feas += 1
            rm = float(np.sqrt(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
            rm_list.append(rm)
            rec_list.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
            ndon_list.append(float(np.mean(f_ndon)))
            max_cd.append(f_cd)
        match_rows.append({
            "dataset": ds, "N0": n0, "model": m, "config": cname, "q_donor": q, "strategy": strat,
            "feasible_draws": feas, "n_draws": N_DRAWS, "max_cell_count_diff": int(max(max_cd)) if max_cd else -1,
            "mean_N_donor": float(np.mean(ndon_list)) if ndon_list else np.nan,
            "rmse_median": float(np.median(rm_list)) if rm_list else np.nan,
            "rmse_q025": float(np.percentile(rm_list, 2.5)) if rm_list else np.nan,
            "rmse_q975": float(np.percentile(rm_list, 97.5)) if rm_list else np.nan,
            "rec_median_pct": float(np.median(rec_list)) if rec_list else np.nan,
            "rec_q025_pct": float(np.percentile(rec_list, 2.5)) if rec_list else np.nan,
            "rec_q975_pct": float(np.percentile(rec_list, 97.5)) if rec_list else np.nan,
        })

    # Exp 6: Common-support label-matching vs feature-matching vs actual late
    y_lo = max(float(y[tr_fix].min()), float(y[te_fix].min()))
    y_hi = min(float(y[tr_fix].max()), float(y[te_fix].max()))
    in_band_te = te_fix & (y >= y_lo) & (y <= y_hi)
    oos_pct_te = 100.0 * (1.0 - float(in_band_te.sum()) / float(te_fix.sum()))
    in_band_early_frac = 100.0 * float((tr_fix & (y >= y_lo) & (y <= y_hi)).sum()) / float(tr_fix.sum())
    cs_rows = []
    for strat in ("Early_only", "Early_label_matched", "Early_feat_matched", "Actual_late_5pct", "Full_pool_ref"):
        rm_c, rm_a, ess_l = [], [], []
        n_reps = 1 if strat in ("Early_only", "Full_pool_ref") else 10
        for s in range(n_reps):
            preds = np.full(len(d), np.nan)
            f_ess = []
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                if strat == "Early_only":
                    preds[fi["te_idx"]] = pe[fi["te_idx"]]; f_ess.append(float(len(fi["idx_early"]))); continue
                if strat == "Full_pool_ref":
                    preds[fi["te_idx"]] = pf[fi["te_idx"]]; f_ess.append(float(len(fi["idx_full"]))); continue
                e_idx, l_idx = fi["idx_early"], fi["idx_late"]
                n_e = len(e_idx)
                n_l = min(len(l_idx), max(1, int(round(0.05 * n_e))))
                rng = np.random.default_rng(11000 + fi["k"] * 100 + s)
                if strat == "Actual_late_5pct":
                    tr_idx = np.concatenate([rng.choice(e_idx, size=n_e - n_l, replace=False), rng.choice(l_idx, size=n_l, replace=False)])
                    preds[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    f_ess.append(float(len(tr_idx)))
                elif strat == "Early_label_matched":
                    e_in = e_idx[(y[e_idx] >= y_lo) & (y[e_idx] <= y_hi)]
                    l_in = l_idx[(y[l_idx] >= y_lo) & (y[l_idx] <= y_hi)]
                    bins = np.linspace(y_lo, y_hi, 11)
                    he, _ = np.histogram(y[e_in], bins=bins)
                    hl, _ = np.histogram(y[l_in], bins=bins)
                    pe_h = (he + 1.0) / (he.sum() + 10.0)
                    pl_h = (hl + 1.0) / (hl.sum() + 10.0)
                    w_in = np.clip(pl_h[np.clip(np.digitize(y[e_in], bins) - 1, 0, 9)] / pe_h[np.clip(np.digitize(y[e_in], bins) - 1, 0, 9)], 0.05, 20.0)
                    w_in /= w_in.sum()
                    tr_idx = np.concatenate([rng.choice(e_idx, size=n_e - n_l, replace=False), rng.choice(e_in, size=n_l, replace=True, p=w_in)])
                    preds[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    f_ess.append(float(1.0 / np.sum(w_in ** 2)))
                else:
                    e_in = e_idx[(y[e_idx] >= y_lo) & (y[e_idx] <= y_hi)]
                    l_in = l_idx[(y[l_idx] >= y_lo) & (y[l_idx] <= y_hi)]
                    se_s = e_in if len(e_in) <= 8000 else rng.choice(e_in, size=8000, replace=False)
                    sl_s = l_in if len(l_in) <= 8000 else rng.choice(l_in, size=8000, replace=False)
                    clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
                    clf.fit(np.vstack([X[se_s], X[sl_s]]), np.concatenate([np.zeros(len(se_s)), np.ones(len(sl_s))]))
                    prob = np.clip(clf.predict_proba(X[e_in])[:, 1], 0.02, 0.98)
                    w_in = np.clip(prob / (1.0 - prob), 0.05, 20.0)
                    w_in /= w_in.sum()
                    tr_idx = np.concatenate([rng.choice(e_idx, size=n_e - n_l, replace=False), rng.choice(e_in, size=n_l, replace=True, p=w_in)])
                    preds[fi["te_idx"]] = _build_m(m, n_jobs=1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    f_ess.append(float(1.0 / np.sum(w_in ** 2)))
            rm_c.append(float(np.sqrt(np.mean((preds[in_band_te] - y[in_band_te]) ** 2))))
            rm_a.append(float(np.sqrt(np.mean((preds[te_fix] - y[te_fix]) ** 2))))
            ess_l.append(float(np.mean(f_ess)))
        cs_rows.append({
            "dataset": ds, "N0": n0, "model": m, "strategy": strat,
            "band_lo": y_lo, "band_hi": y_hi, "te_oos_pct": oos_pct_te, "tr_early_in_band_pct": in_band_early_frac,
            "rmse_common_med": float(np.median(rm_c)), "rmse_common_q025": float(np.percentile(rm_c, 2.5)),
            "rmse_common_q975": float(np.percentile(rm_c, 97.5)), "rmse_all_postN0_med": float(np.median(rm_a)),
            "mean_ess_surrogate": float(np.mean(ess_l)), "n_reps": n_reps,
        })
    return match_rows, cs_rows


def _exp5_chunk(args: tuple[str, list[int]]) -> list[tuple[float, float, float, float]]:
    """Fast single-held-out-split (fold 0) training-cell cluster retraining bootstrap."""
    ds, b_list = args
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    n0 = CUTOFFS[ds]
    tr_fix, te_fix = cycles <= n0, cycles > n0
    cfold = cell_folds(d, seed=100)
    cell_e = {c: np.where((cells == c) & tr_fix)[0] for c in np.unique(cells)}
    cell_l = {c: np.where((cells == c) & te_fix)[0] for c in np.unique(cells)}
    tc0 = np.asarray(sorted(np.unique(cells[cfold != 0]), key=str), dtype=object)
    te_idx = np.where((cfold == 0) & te_fix)[0]
    y_te = y[te_idx]
    X_te = X[te_idx]
    out = []
    for b in b_list:
        rng = np.random.default_rng(202600 + b * 17 + {"matr": 1, "hust": 2, "xjtu": 3, "tju": 4}[ds])
        sampled = rng.choice(tc0, size=len(tc0), replace=True)
        ep = [cell_e[c] for c in sampled if len(cell_e[c]) > 0]
        lp = [cell_l[c] for c in sampled if len(cell_l[c]) > 0]
        if not ep or not lp:
            continue
        ie, il = np.concatenate(ep), np.concatenate(lp)
        ifl = np.concatenate([ie, il])
        n_e = len(ie)
        n_l = min(len(il), max(1, int(round(0.05 * n_e))))
        ip = np.concatenate([rng.choice(ie, size=n_e - n_l, replace=False), rng.choice(il, size=n_l, replace=False)])
        pf = _build_m("LightGBM", 1).fit(X[ifl], y[ifl]).predict(X_te)
        pe = _build_m("LightGBM", 1).fit(X[ie], y[ie]).predict(X_te)
        pp = _build_m("LightGBM", 1).fit(X[ip], y[ip]).predict(X_te)
        rf = float(np.sqrt(np.mean((pf - y_te) ** 2)))
        re_ = float(np.sqrt(np.mean((pe - y_te) ** 2)))
        rp = float(np.sqrt(np.mean((pp - y_te) ** 2)))
        rec = 100.0 * (re_ - rp) / (re_ - rf) if (re_ - rf) > 1e-6 else np.nan
        out.append((rf, re_, rp, rec))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="12346")
    ap.add_argument("--btr", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    nw = max(1, int(args.workers))
    t_all = time.time()

    if "1" in args.exp or "3" in args.exp or "12346" in args.exp:
        _verify_order_stat_formula()

    if "1" in args.exp:
        t0 = time.time()
        jobs1 = [(ds, reg, m) for ds in DATASETS for reg in ("fixed_N0", "prop_late40") for m in MODELS_4]
        print(f"=== EXP 1: {len(jobs1)} tasks across {nw} workers ===", flush=True)
        dom_rows = []
        with ProcessPoolExecutor(max_workers=nw) as ex:
            for i, row in enumerate(ex.map(_task_exp1, jobs1), 1):
                dom_rows.append(row)
                print(f"  [EXP1 {i:2d}/{len(jobs1)}] {row['dataset']:4s} {row['regime']:11s} {row['model']:12s} L={row['L_stage']:.3f} U={row['U_target']:.3f} G={row['Gamma']:.3f} [{row['Gamma_lo']:.3f},{row['Gamma_hi']:.3f}]", flush=True)
        df_dom = pd.DataFrame(dom_rows)
        df_dom.to_csv(OUT / "factorial_dominance_r17.csv", index=False)
        fct = pd.read_csv(NR / "fixed_cycle_temporal.csv")
        fct_m = fct[fct.is_mid].set_index(["dataset", "model"])
        f22 = pd.read_csv(NR / "major_rev" / "factorial_2x2_effects.csv")
        f22_m = f22[(f22.scale == "pooled") & (f22.model.isin(MODELS_4))].set_index(["dataset", "model"])
        md_fx, md_pr = 0.0, 0.0
        for _, r in df_dom.iterrows():
            key = (r["dataset"], r["model"])
            if r["regime"] == "fixed_N0":
                md_fx = max(md_fx, abs(r["A"] - fct_m.loc[key, "rmse_P2_same_rows"]), abs(r["D"] - fct_m.loc[key, "rmse_PT_fixed"]))
            else:
                md_pr = max(md_pr, abs(r["A"] - f22_m.loc[key, "A"]), abs(r["B"] - f22_m.loc[key, "B"]), abs(r["C"] - f22_m.loc[key, "C"]), abs(r["D"] - f22_m.loc[key, "D"]))
        print(f"  EXP 1 done in {time.time()-t0:.1f}s | parity fx={md_fx:.6f}, pr={md_pr:.6f}", flush=True)
        for reg in ("fixed_N0", "prop_late40"):
            sub = df_dom[df_dom.regime == reg]
            print(f"  {reg}: L>U={int(sub.L_gt_U.sum())}/{len(sub)}, Gamma_lo>0={int((sub.Gamma_lo>0).sum())}/{len(sub)}", flush=True)

    if "3" in args.exp:
        t0 = time.time()
        jobs3 = [(ds, m) for ds in DATASETS for m in MODELS_2]
        print(f"=== EXP 3: {len(jobs3)} tasks across {min(nw, len(jobs3))} workers ===", flush=True)
        res3 = []
        with ProcessPoolExecutor(max_workers=min(nw, len(jobs3))) as ex:
            for i, rows in enumerate(ex.map(_task_exp3, jobs3), 1):
                res3.extend(rows)
                print(f"  [EXP3 {i}/{len(jobs3)}] {rows[0]['dataset']} {rows[0]['model']} done ({time.time()-t0:.1f}s)", flush=True)
        pd.DataFrame(res3).to_csv(OUT / "aging_cost_strategies_r17.csv", index=False)
        print(f"  EXP 3 done in {time.time()-t0:.1f}s", flush=True)

    if "4" in args.exp or "6" in args.exp:
        t0 = time.time()
        jobs46 = [(ds, m) for ds in DATASETS for m in MODELS_2]
        print(f"=== EXP 4+6: {len(jobs46)} tasks across {min(nw, len(jobs46))} workers ===", flush=True)
        all_m, all_c = [], []
        with ProcessPoolExecutor(max_workers=min(nw, len(jobs46))) as ex:
            for i, (mr, cr) in enumerate(ex.map(_task_exp4_6, jobs46), 1):
                all_m.extend(mr); all_c.extend(cr)
                print(f"  [EXP4+6 {i}/{len(jobs46)}] {mr[0]['dataset']} {mr[0]['model']} done ({time.time()-t0:.1f}s)", flush=True)
        pd.DataFrame(all_m).to_csv(OUT / "matched_donor_replacement_r17.csv", index=False)
        pd.DataFrame(all_c).to_csv(OUT / "common_support_mech_r17.csv", index=False)
        print(f"  EXP 4+6 done in {time.time()-t0:.1f}s", flush=True)

    if "2" in args.exp:
        t0 = time.time()
        jobs2 = [(ds, m) for ds in DATASETS for m in MODELS_2]
        print(f"=== EXP 2: {len(jobs2)} tasks across {min(nw, len(jobs2))} workers ===", flush=True)
        res2 = []
        with ProcessPoolExecutor(max_workers=min(nw, len(jobs2))) as ex:
            for i, rows in enumerate(ex.map(_task_exp2, jobs2), 1):
                res2.extend(rows)
                print(f"  [EXP2 {i}/{len(jobs2)}] {rows[0]['dataset']} {rows[0]['model']} done ({time.time()-t0:.1f}s)", flush=True)
        pd.DataFrame(res2).to_csv(OUT / "fine_dose_1pct_r17.csv", index=False)
        print(f"  EXP 2 done in {time.time()-t0:.1f}s", flush=True)

    if "5" in args.exp:
        t0 = time.time()
        print(f"=== EXP 5: Fold-0 training-cell retraining bootstrap B_tr={args.btr} across {nw} workers ===", flush=True)
        rows5 = []
        for ds in DATASETS:
            td = time.time()
            # Unbootstrapped fold-0 point estimate
            d, feats = load_ds(ds)
            d = d.reset_index(drop=True)
            X = d[feats].values.astype(float)
            y = d["SOH_rated"].values.astype(float)
            cells = d["cell"].values
            cycles = d["cycle"].values.astype(float)
            n0 = CUTOFFS[ds]
            tr_fix, te_fix = cycles <= n0, cycles > n0
            cfold = cell_folds(d, seed=100)
            te_idx = np.where((cfold == 0) & te_fix)[0]
            n_te_cells_f0 = int(len(np.unique(cells[te_idx])))
            n_tr_cells_f0 = int(len(np.unique(cells[cfold != 0])))
            ie0 = np.where((cfold != 0) & tr_fix)[0]
            il0 = np.where((cfold != 0) & te_fix)[0]
            ifl0 = np.where(cfold != 0)[0]
            rf0 = float(np.sqrt(np.mean((_build_m("LightGBM", 1).fit(X[ifl0], y[ifl0]).predict(X[te_idx]) - y[te_idx]) ** 2)))
            re0 = float(np.sqrt(np.mean((_build_m("LightGBM", 1).fit(X[ie0], y[ie0]).predict(X[te_idx]) - y[te_idx]) ** 2)))
            rng0 = np.random.default_rng(5000)
            nl0 = min(len(il0), max(1, int(round(0.05 * len(ie0)))))
            ip0 = np.concatenate([rng0.choice(ie0, size=len(ie0) - nl0, replace=False), rng0.choice(il0, size=nl0, replace=False)])
            rp0 = float(np.sqrt(np.mean((_build_m("LightGBM", 1).fit(X[ip0], y[ip0]).predict(X[te_idx]) - y[te_idx]) ** 2)))
            rec0 = 100.0 * (re0 - rp0) / (re0 - rf0) if (re0 - rf0) > 1e-6 else np.nan

            chunks = [list(range(i, args.btr, nw)) for i in range(nw)]
            chunks = [c for c in chunks if c]
            with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
                parts = list(ex.map(_exp5_chunk, [(ds, c) for c in chunks]))
            flat = [x for p in parts for x in p]
            arr = np.asarray(flat, dtype=float)
            valid = np.isfinite(arr[:, 3])
            rv = arr[valid, 3]
            row = {
                "dataset": ds, "N0": n0, "model": "LightGBM", "p_late": 0.05,
                "split": "fold0_heldout_20pct",
                "n_tr_cells_fold0": n_tr_cells_f0, "n_te_cells_fold0": n_te_cells_f0,
                "f0_rmse_FN": rf0, "f0_rmse_En": re0, "f0_rmse_p05": rp0, "f0_rec_point_pct": rec0,
                "B_tr": args.btr, "n_valid": int(valid.sum()),
                "rmse_FN_med": float(np.median(arr[valid, 0])),
                "rmse_En_med": float(np.median(arr[valid, 1])),
                "rmse_p05_med": float(np.median(arr[valid, 2])),
                "rec_med_pct": float(np.median(rv)),
                "rec_mean_pct": float(np.mean(rv)),
                "rec_sd_pct": float(np.std(rv, ddof=1)),
                "rec_ci_lo_pct": float(np.percentile(rv, 2.5)),
                "rec_ci_hi_pct": float(np.percentile(rv, 97.5)),
                "elapsed_s": float(time.time() - td),
            }
            rows5.append(row)
            print(f"  [{ds}] f0_te_cells={n_te_cells_f0} pt={rec0:.1f}% | B_tr={args.btr} (valid={row['n_valid']}): med={row['rec_med_pct']:.1f}% SD={row['rec_sd_pct']:.1f}% [{row['rec_ci_lo_pct']:.1f}, {row['rec_ci_hi_pct']:.1f}]% in {row['elapsed_s']:.1f}s", flush=True)
        pd.DataFrame(rows5).to_csv(OUT / "retrain_bootstrap_5pct_r17.csv", index=False)
        print(f"  EXP 5 done in {time.time()-t0:.1f}s", flush=True)

    print(f"\nDONE ({args.exp}) in {time.time()-t_all:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
