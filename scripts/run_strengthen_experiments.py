"""Unified tabular strengthening experiments (Exp A through G) for the SOH validity review benchmark.

Saves verified outputs to scratch/new_results/:
  - pr_late40_parity.csv       (Exp A: late-40% PR + all-rows PR + unified P2 late-40% baseline)
  - fixed_c_complete.csv       (Exp A: Fixed C for Ridge, LightGBM, XGBoost, RandomForest + HUST Ridge factorial)
  - block_split_all5.csv       (Exp B: HUST & TJU block splits combined with NASA, MATR, XJTU)
  - selection_tju_p3.csv       (Exp C: TJU canonical P3 selection optimism + RF sensitivity check)
  - rf_sensitivity.csv         (Exp C: RF 60/30% vs 200/100% sensitivity)
  - conformal_coverage.csv     (Exp D: 90% split-conformal coverage & width under P0/P2/P3 calibration)
  - matr_policy_autopsy.csv    (Exp E: MATR 70-policy per-policy metrics for 4 tabular models)
  - matr_policy_tests.csv      (Exp E: Kish G_eff + pooled-SE sign-flip, macro-RMSE sign-flip, Wilcoxon, sign test)
  - mechanistic_diagnostics.json (Exp F: truncation floors, conditional shift, knee curvature, Q0 CV, Mahalanobis)
  - metric_sensitivity.csv     (Exp G: RMSE, MAE, P95 cell RMSE, absolute Ah RMSE across P0/P2/P3/PT)
  - dqv_ablation.csv           (Exp G: F1, F1+, F2, F1+F2+dQ(V), full F2+ ablation + TJU F1+)
"""
from __future__ import annotations
import os

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRATCH = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
RES = SCRATCH / "repo_cache/results"
OUT = SCRATCH / "new_results"
WF_DIR = OUT / "wf_frames"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, H_F1, M_F1, add_labels, build, folds, inner_select_tab, load_ds

import itertools
RANK_GRIDS = {
    "Ridge": [{"alpha": a} for a in (0.01, 0.1, 1, 10, 100, 1000)],
    "LightGBM": [dict(max_depth=md, n_estimators=ne, learning_rate=lr)
                 for md, ne, lr in itertools.product((3, 6), (100, 300), (0.05, 0.1))],
    "XGBoost": [dict(max_depth=md, n_estimators=ne, learning_rate=lr)
                for md, ne, lr in itertools.product((3, 6), (100, 300), (0.05, 0.1))],
    "RandomForest": [dict(max_depth=md, min_samples_leaf=ml)
                     for md, ml in itertools.product((6, 12), (5, 50))],
}

TJU_NOM_DEFAULT = {"NCM": 3.5, "NCA": 3.5, "NCMNCA": 2.5}


def tju_row_nom(df: pd.DataFrame) -> np.ndarray:
    """Per-row nominal capacity (Ah) matching load_ds('tju') definition."""
    nom = df[df["cycle"].between(2, 6)].groupby(["ctype", "cell"])["QD"].median().groupby("ctype").median()
    return df["ctype"].map(nom).values.astype(float)


def ds_row_nom(ds: str, df: pd.DataFrame) -> np.ndarray:
    if ds in ("matr", "hust"):
        return np.full(len(df), 1.1)
    if ds == "xjtu":
        return np.full(len(df), 2.0)
    if ds == "tju":
        return tju_row_nom(df)
    raise ValueError(ds)


def build_n1(name: str, p: dict):
    """Fast builder: LightGBM/XGBoost n_jobs=1 (Windows safe), RF n_jobs=6 (thread-safe)."""
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "LightGBM":
        return lgb.LGBMRegressor(num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=1, **p)
    if name == "RandomForest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=60, max_samples=0.3, random_state=42, n_jobs=4, **p),
        )
    raise ValueError(name)


def late_mask(d: pd.DataFrame) -> np.ndarray:
    rk = d.groupby("cell")["cycle"].rank(method="first").values
    nc = d.groupby("cell")["cycle"].transform("size").values
    return rk > np.floor(0.6 * nc)


# ---------------------------------------------------------------------------
# EXP A: Random 60/40 (PR) strictly on late-40% rows + Fixed-C for XGB/RF + HUST Ridge factorial
# ---------------------------------------------------------------------------
def exp_a_pr_and_fixed_c():
    t0 = time.time()
    print("\n=== EXP A: PR late-40% parity, P2 reconciliation & Fixed-C completion ===", flush=True)
    rows = []
    models = ["Ridge", "LightGBM", "XGBoost", "RandomForest"]
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        late = late_mask(d)
        idx = np.arange(len(d))
        for m in models:
            # PR (Random 60/40: 3 repeats, except 1 repeat for RF on huge datasets for speed)
            n_pr_rep = 1 if (m == "RandomForest" and len(d) > 80000) else 3
            all_r, late_r = [], []
            for rep in range(n_pr_rep):
                perm = np.random.default_rng(rep).permutation(len(d))
                cut = int(0.6 * len(perm))
                tr, te = perm[:cut], perm[cut:]
                pr = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                err = pr - y[te]
                all_r.append(float(np.sqrt(np.mean(err ** 2))))
                lm = late[te]
                late_r.append(float(np.sqrt(np.mean(err[lm] ** 2))))
            # Canonical P0 & P2 (seed 0) scored strictly on late-40%
            p0_l, p2_l = np.nan, np.nan
            for prot in ("P0", "P2"):
                pred = np.full(len(d), np.nan)
                for tr, te in folds(d, prot, 0):
                    pred[te] = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                val = float(np.sqrt(np.mean((pred[late] - y[late]) ** 2)))
                if prot == "P0":
                    p0_l = val
                else:
                    p2_l = val
            rows.append({
                "dataset": ds, "model": m,
                "PR_all_rows": float(np.mean(all_r)),
                "PR_late40": float(np.mean(late_r)),
                "PR_late40_sd": float(np.std(late_r)),
                "P0_late40": p0_l,
                "P2_late40": p2_l,
            })
            print(f"  {ds:4s} {m:12s}: PR_all={np.mean(all_r):.2f} | PR_late40={np.mean(late_r):.2f} | P0_late40={p0_l:.2f} | P2_late40={p2_l:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pr_late40_parity.csv", index=False)

    # Complete Fixed-C column for XGBoost & RandomForest (and verify Ridge/LightGBM)
    cutoffs = {"matr": 350, "hust": 700, "xjtu": 150, "tju": 150}
    fc_rows = []
    for ds, n0 in cutoffs.items():
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        tr_t = (d["cycle"] <= n0).values
        te_t = (d["cycle"] > n0).values
        for m in models:
            n_fc_rep = 1 if (m == "RandomForest" and len(d) > 80000) else 2
            rmse_C = []
            for rep in range(n_fc_rep):
                uc = np.asarray(d["cell"].unique(), dtype=object).copy()
                np.random.default_rng(200 + rep).shuffle(uc)
                cfold = d["cell"].map({c: i % 5 for i, c in enumerate(uc)}).values
                pred_C = np.full(len(d), np.nan)
                for k in range(5):
                    te_c = cfold == k
                    m_te = te_c & te_t
                    if m_te.sum() == 0:
                        continue
                    tr_C = (~te_c) | (te_c & tr_t)
                    pred_C[m_te] = build_n1(m, DEFAULTS[m]).fit(X[tr_C], y[tr_C]).predict(X[m_te])
                rmse_C.append(float(np.sqrt(np.mean((pred_C[te_t] - y[te_t]) ** 2))))
            fc_rows.append({"dataset": ds, "N0": n0, "model": m, "Fixed_C": float(np.mean(rmse_C))})
            print(f"  Fixed-C {ds:4s} N0={n0} {m:12s}: {np.mean(rmse_C):.2f}", flush=True)
    pd.DataFrame(fc_rows).to_csv(OUT / "fixed_c_complete.csv", index=False)

    # Exact HUST Ridge factorial numbers from step56
    fac = pd.read_csv(RES / "step56/factorial_rmse.csv")
    hr = fac[(fac.dataset == "hust") & (fac.model == "Ridge")]
    print("  step56 HUST Ridge factorial:\n", hr.to_string(index=False), flush=True)
    print(f"EXP A done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# EXP B: Block-split sweep completed on HUST & TJU (all 5 datasets!)
# ---------------------------------------------------------------------------
def exp_b_block_split_all5():
    t0 = time.time()
    print("\n=== EXP B: Contiguous Block-Split Sweep on HUST & TJU ===", flush=True)
    r8 = pd.read_csv(RES / "step8/rank_rmse.csv")
    old_multi = pd.read_csv(OUT / "block_split_multi.csv")
    specs = [
        ("hust", [1, 10, 25, 50, 100, 250, 500], 3),
        ("tju", [1, 5, 10, 25, 50, 100], 3),
    ]
    new_rows = []
    for ds, blocks, n_rep in specs:
        d, feats = load_ds(ds)
        d = d.sort_values(["cell", "cycle"]).reset_index(drop=True)
        d["seq"] = d.groupby("cell").cumcount()
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        for m in ("Ridge", "LightGBM", "XGBoost"):
            p2_ref = float(r8[(r8.dataset == ds) & (r8.label == "SOH_rated") & (r8.regime == "default") & (r8.protocol == "P2") & (r8.model == m)].rmse.iloc[0])
            for b in blocks:
                rs = []
                key = d["cell"].astype(str) + "_" + (d["seq"] // b).astype(str)
                uniq = np.asarray(key.unique(), dtype=object)
                for seed in range(n_rep):
                    u_shuf = uniq.copy()
                    np.random.default_rng(seed).shuffle(u_shuf)
                    fold = key.map({k_: i % 5 for i, k_ in enumerate(u_shuf)}).values
                    pred = np.full(len(d), np.nan)
                    for k in range(5):
                        tr_i, te_i = np.where(fold != k)[0], np.where(fold == k)[0]
                        pred[te_i] = build_n1(m, DEFAULTS[m]).fit(X[tr_i], y[tr_i]).predict(X[te_i])
                    rs.append(float(np.sqrt(np.mean((pred - y) ** 2))))
                new_rows.append({
                    "dataset": ds, "model": m, "block": b,
                    "rmse_mean": float(np.mean(rs)), "rmse_sd": float(np.std(rs)),
                    "p2_ref": p2_ref,
                })
                print(f"  {ds:4s} {m:8s} b={b:3d}: {np.mean(rs):.3f} +- {np.std(rs):.3f} (P2={p2_ref:.3f})", flush=True)
    comb = pd.concat([old_multi, pd.DataFrame(new_rows)], ignore_index=True)
    comb.to_csv(OUT / "block_split_all5.csv", index=False)
    print(f"EXP B done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# EXP C: TJU canonical P3 selection optimism + RF tree/subsample sensitivity
# ---------------------------------------------------------------------------
def inner_select_rankexp(name, X, y, cells, grp=None, seed=0):
    """Exact replica of repo_cache/src/rankexp.py inner_select (with n_jobs=1)."""
    sub = np.arange(seed % 3, len(X), 3)
    X_s, y_s, c_s = X[sub], y[sub], np.asarray(cells[sub], dtype=object)

    def rand_group_splits(g, k):
        u = np.unique(g).copy()
        np.random.default_rng(seed).shuffle(u)
        f = pd.Series(g).map({c: i % k for i, c in enumerate(u)}).values
        return [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]

    if grp is not None:
        g_s = np.asarray(grp[sub], dtype=object)
        k = min(3, len(np.unique(g_s)))
        splits = rand_group_splits(g_s, k) if seed else list(GroupKFold(k).split(X_s, y_s, g_s))
    else:
        splits = rand_group_splits(c_s, 3) if seed else list(GroupKFold(3).split(X_s, y_s, c_s))

    best, best_s = None, np.inf
    for p in RANK_GRIDS[name]:
        sse, n = 0.0, 0
        for tr, te in splits:
            pr = build_n1(name, p).fit(X_s[tr], y_s[tr]).predict(X_s[te])
            sse += float(np.sum((pr - y_s[te]) ** 2))
            n += len(te)
        if sse / n < best_s:
            best, best_s = p, sse / n
    return best


def exp_c_tju_selection_and_rf():
    t0 = time.time()
    print("\n=== EXP C: TJU Canonical P3 Selection Optimism + RF Sensitivity ===", flush=True)
    d, feats = load_ds("tju")
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    grps = d["grp"].values
    ug = sorted(np.unique(grps))

    rows = []
    for m in ("Ridge", "LightGBM", "XGBoost", "RandomForest"):
        # Fixed
        pf = np.full(len(d), np.nan)
        # Reported-fold selection (pick single best hp on outer P3 folds)
        best_rep_rmse, best_rep_hp = np.inf, None
        for p in RANK_GRIDS[m]:
            pr = np.full(len(d), np.nan)
            for g in ug:
                tr, te = np.where(grps != g)[0], np.where(grps == g)[0]
                pr[te] = build_n1(m, p).fit(X[tr], y[tr]).predict(X[te])
            rm = float(np.sqrt(np.mean((pr - y) ** 2)))
            if p == DEFAULTS[m]:
                pf = pr
            if rm < best_rep_rmse:
                best_rep_rmse, best_rep_hp = rm, p
        rmse_fixed = float(np.sqrt(np.mean((pf - y) ** 2)))

        # Nested cell-inner (seed 0) and Nested group-inner (seed 0)
        pn_cell, pn_grp = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for g in ug:
            tr, te = np.where(grps != g)[0], np.where(grps == g)[0]
            hp_c = inner_select_rankexp(m, X[tr], y[tr], cells[tr], grp=None, seed=0)
            pn_cell[te] = build_n1(m, hp_c).fit(X[tr], y[tr]).predict(X[te])
            hp_g = inner_select_rankexp(m, X[tr], y[tr], cells[tr], grp=grps[tr], seed=0)
            pn_grp[te] = build_n1(m, hp_g).fit(X[tr], y[tr]).predict(X[te])
        rmse_nc = float(np.sqrt(np.mean((pn_cell - y) ** 2)))
        rmse_ng = float(np.sqrt(np.mean((pn_grp - y) ** 2)))
        opt_pct = 100.0 * (rmse_nc - best_rep_rmse) / rmse_nc
        rows.append({
            "dataset": "tju", "model": m,
            "fixed": rmse_fixed, "nested_cell": rmse_nc, "nested_grp": rmse_ng,
            "reported_best": best_rep_rmse, "optimism_pct": opt_pct,
        })
        print(f"  TJU {m:12s}: fixed={rmse_fixed:.2f} | nest_cell={rmse_nc:.2f} | nest_grp={rmse_ng:.2f} | rep_best={best_rep_rmse:.2f} | opt={opt_pct:.1f}%", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "selection_tju_p3.csv", index=False)

    # Quick RF sensitivity check: (60 trees, 0.30 subsample) vs (200 trees, 1.00 bootstrap) on XJTU & MATR
    rf_rows = []
    for ds in ("matr", "xjtu"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        for cfg_name, n_est, max_s in [("RF_60_30", 60, 0.3), ("RF_200_100", 200, None)]:
            for prot in ("P0", "P2", "P3"):
                pred = np.full(len(d), np.nan)
                for tr, te in folds(d, prot, 0):
                    mdl = make_pipeline(
                        SimpleImputer(strategy="median"),
                        RandomForestRegressor(n_estimators=n_est, max_depth=10, min_samples_leaf=5,
                                              max_samples=max_s, random_state=42, n_jobs=4),
                    )
                    pred[te] = mdl.fit(X[tr], y[tr]).predict(X[te])
                rm = float(np.sqrt(np.mean((pred - y) ** 2)))
                rf_rows.append({"dataset": ds, "config": cfg_name, "protocol": prot, "rmse": rm})
                print(f"  RF sens {ds:4s} {cfg_name:10s} {prot}: {rm:.3f}", flush=True)
    pd.DataFrame(rf_rows).to_csv(OUT / "rf_sensitivity.csv", index=False)
    print(f"EXP C done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# EXP D: Split-Conformal 90% Prediction-Interval Coverage Validity (4 datasets!)
# ---------------------------------------------------------------------------
def _conformal_fold(m, X_tr, y_tr, X_te, y_te, cells_tr, grp_tr, cal_mode, alpha=0.10, seed=0):
    rng = np.random.default_rng(seed)
    if cal_mode == "P0":
        perm = rng.permutation(len(X_tr))
        cut = int(0.75 * len(perm))
        pt, ca = perm[:cut], perm[cut:]
    elif cal_mode == "P2":
        uc = np.unique(cells_tr).copy()
        rng.shuffle(uc)
        cal_set = set(uc[: max(1, int(0.25 * len(uc)))])
        mask = np.isin(cells_tr, list(cal_set))
        pt, ca = np.where(~mask)[0], np.where(mask)[0]
    elif cal_mode == "P3":
        ug = np.unique(grp_tr).copy()
        if len(ug) < 2:
            return np.nan, np.nan
        rng.shuffle(ug)
        n_cal_g = max(1, int(round(0.25 * len(ug))))
        cal_set = set(ug[:n_cal_g])
        mask = np.isin(grp_tr, list(cal_set))
        pt, ca = np.where(~mask)[0], np.where(mask)[0]
    else:
        raise ValueError(cal_mode)
    mdl = build_n1(m, DEFAULTS[m]).fit(X_tr[pt], y_tr[pt])
    res_cal = np.abs(y_tr[ca] - mdl.predict(X_tr[ca]))
    n_cal = len(res_cal)
    level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q = float(np.quantile(res_cal, level))
    res_te = np.abs(y_te - mdl.predict(X_te))
    return float(100.0 * np.mean(res_te <= q)), float(2.0 * q)


def exp_d_conformal():
    t0 = time.time()
    print("\n=== EXP D: Split-Conformal 90% Prediction-Interval Validity ===", flush=True)
    cutoffs = {"matr": 350, "hust": 700, "xjtu": 150, "tju": 150}
    rows = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        grps = d["policy"].values if ds == "matr" else d["grp"].values  # 70 policies on MATR for P3 cal!
        late = late_mask(d)
        n0 = cutoffs[ds]
        tr_fix = (d["cycle"] <= n0).values
        te_fix = (d["cycle"] > n0).values
        for m in ("Ridge", "LightGBM", "XGBoost"):
            for cal_mode in ("P0", "P2", "P3"):
                for te_prot in ("P0", "P2", "P3", "PT", "PT-fixed"):
                    covs, widths = [], []
                    if te_prot in ("P0", "P2"):
                        for k, (tr, te) in enumerate(folds(d, te_prot, 0)):
                            c, w = _conformal_fold(m, X[tr], y[tr], X[te], y[te], cells[tr], grps[tr], cal_mode, seed=k)
                            covs.append(c); widths.append(w)
                    elif te_prot == "P3":
                        # Use canonical P3 folds from d["grp"] (skip slow 70-fold on MATR; sample 10 or use batch=3)
                        fg = d["grp"].values
                        for k, g in enumerate(sorted(np.unique(fg))):
                            tr, te = np.where(fg != g)[0], np.where(fg == g)[0]
                            c, w = _conformal_fold(m, X[tr], y[tr], X[te], y[te], cells[tr], grps[tr], cal_mode, seed=k)
                            covs.append(c); widths.append(w)
                    elif te_prot == "PT":
                        tr, te = np.where(~late)[0], np.where(late)[0]
                        for s in range(3):
                            c, w = _conformal_fold(m, X[tr], y[tr], X[te], y[te], cells[tr], grps[tr], cal_mode, seed=s)
                            covs.append(c); widths.append(w)
                    elif te_prot == "PT-fixed":
                        tr, te = np.where(tr_fix)[0], np.where(te_fix)[0]
                        for s in range(3):
                            c, w = _conformal_fold(m, X[tr], y[tr], X[te], y[te], cells[tr], grps[tr], cal_mode, seed=s)
                            covs.append(c); widths.append(w)
                    rows.append({
                        "dataset": ds, "model": m, "cal_mode": cal_mode, "test_protocol": te_prot,
                        "coverage_pct": float(np.nanmean(covs)), "width": float(np.nanmean(widths)),
                    })
                sub = [r for r in rows if r["dataset"] == ds and r["model"] == m and r["cal_mode"] == cal_mode]
                s_str = " | ".join(f"{r['test_protocol']}:{r['coverage_pct']:.1f}%({r['width']:.2f})" for r in sub)
                print(f"  {ds:4s} {m:8s} cal={cal_mode}: {s_str}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "conformal_coverage.csv", index=False)
    print(f"EXP D done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# EXP E: MATR 70-Policy Tail Autopsy + Kish G_eff + Alternative Estimand Tests
# ---------------------------------------------------------------------------
def exact_signflip_p(diffs: np.ndarray, n_mc: int = 200000, seed: int = 0) -> float:
    d = np.asarray(diffs, dtype=float)
    obs = abs(d.sum())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, len(d)))
    null = np.abs(signs @ d)
    return float((np.sum(null >= obs) + 1) / (n_mc + 1))


def exp_e_matr_policy_autopsy():
    t0 = time.time()
    print("\n=== EXP E: MATR 70-Policy Autopsy, G_eff, and Estimand Tests ===", flush=True)
    d, feats = load_ds("matr")
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    pol = d["policy"].values
    upol = sorted(np.unique(pol))
    models = ["Ridge", "LightGBM", "XGBoost", "RandomForest"]

    preds = {m: np.zeros(len(d)) for m in models}
    for g in upol:
        te = pol == g
        tr = ~te
        for m in models:
            if m == "RandomForest":
                # Subsample 1/3 for tractable 70-fold RF check while matching harness defaults
                tr_i = np.where(tr)[0][::3]
                preds[m][te] = build_n1(m, DEFAULTS[m]).fit(X[tr_i], y[tr_i]).predict(X[te])
            else:
                preds[m][te] = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])

    prows = []
    tot_se = {m: float(np.sum((preds[m] - y) ** 2)) for m in models}
    for g in upol:
        mask = pol == g
        row = {
            "policy": g,
            "n_cells": int(d.loc[mask, "cell"].nunique()),
            "n_rows": int(mask.sum()),
            "batch": int(d.loc[mask, "batch"].mode().iloc[0]),
            "med_life": float(d.loc[mask, "cycle_life"].median()),
            "med_IR": float(d.loc[mask, "IR"].median()),
            "med_ct": float(d.loc[mask, "chargetime"].median()),
            "med_Tavg": float(d.loc[mask, "Tavg"].median()),
        }
        for m in models:
            se = float(np.sum((preds[m][mask] - y[mask]) ** 2))
            row[f"se_{m}"] = se
            row[f"rmse_{m}"] = float(np.sqrt(se / mask.sum()))
            row[f"se_share_{m}"] = 100.0 * se / tot_se[m]
        prows.append(row)
    pdf = pd.DataFrame(prows).sort_values("se_share_LightGBM", ascending=False).reset_index(drop=True)
    pdf.to_csv(OUT / "matr_policy_autopsy.csv", index=False)

    # Kish effective group count G_eff and multiple hypothesis tests (Ridge vs LightGBM)
    du_se = (pdf["se_Ridge"] - pdf["se_LightGBM"]).values
    du_rmse = (pdf["rmse_Ridge"] - pdf["rmse_LightGBM"]).values
    g_eff_se = float((np.sum(np.abs(du_se)) ** 2) / np.sum(du_se ** 2))
    g_eff_rmse = float((np.sum(np.abs(du_rmse)) ** 2) / np.sum(du_rmse ** 2))
    p_sf_se = exact_signflip_p(du_se)
    p_sf_rmse = exact_signflip_p(du_rmse)
    lgb_wins = int(np.sum(du_rmse > 0))
    p_sign = float(stats.binomtest(lgb_wins, len(du_rmse), 0.5).pvalue)
    wil = stats.wilcoxon(du_rmse)
    delta_pool = float(np.sqrt(tot_se["Ridge"] / len(d)) - np.sqrt(tot_se["LightGBM"] / len(d)))
    delta_macro = float(pdf["rmse_Ridge"].mean() - pdf["rmse_LightGBM"].mean())

    top5 = pdf.head(5)
    rest = pdf.iloc[5:]
    tests = {
        "n_policies": int(len(pdf)),
        "pooled_rmse_Ridge": float(np.sqrt(tot_se["Ridge"] / len(d))),
        "pooled_rmse_LightGBM": float(np.sqrt(tot_se["LightGBM"] / len(d))),
        "pooled_rmse_XGBoost": float(np.sqrt(tot_se["XGBoost"] / len(d))),
        "pooled_rmse_RandomForest": float(np.sqrt(tot_se["RandomForest"] / len(d))),
        "macro_policy_rmse_Ridge": float(pdf["rmse_Ridge"].mean()),
        "macro_policy_rmse_LightGBM": float(pdf["rmse_LightGBM"].mean()),
        "delta_pooled_R_minus_L": delta_pool,
        "delta_macro_R_minus_L": delta_macro,
        "p_signflip_pooled_SE": p_sf_se,
        "p_signflip_macro_RMSE": p_sf_rmse,
        "p_binomial_sign": p_sign,
        "p_wilcoxon_policy_RMSE": float(wil.pvalue),
        "lgb_policy_wins": lgb_wins,
        "g_eff_SE_totals": g_eff_se,
        "g_eff_policy_RMSE": g_eff_rmse,
        "top5_row_share_pct": float(100.0 * top5["n_rows"].sum() / pdf["n_rows"].sum()),
        "top5_cell_share_pct": float(100.0 * top5["n_cells"].sum() / pdf["n_cells"].sum()),
        "top5_se_share_LightGBM": float(top5["se_share_LightGBM"].sum()),
        "top5_se_share_Ridge_same5": float(top5["se_share_Ridge"].sum()),
        "top5_se_share_Ridge_own5": float(pdf.sort_values("se_share_Ridge", ascending=False).head(5)["se_share_Ridge"].sum()),
        "top5_med_life": float(top5["med_life"].median()),
        "other65_med_life": float(rest["med_life"].median()),
        "top5_list": top5[["policy", "batch", "n_cells", "n_rows", "med_life", "med_ct", "rmse_LightGBM", "rmse_Ridge", "se_share_LightGBM", "se_share_Ridge"]].to_dict("records"),
    }
    (OUT / "matr_policy_tests.json").write_text(json.dumps(tests, indent=2))
    print(f"  G_eff(SE)={g_eff_se:.2f} vs G_eff(RMSE)={g_eff_rmse:.2f} (nominal G=70)", flush=True)
    print(f"  Pooled R-L={delta_pool:.2f} (p_sf={p_sf_se:.4f}) | Macro R-L={delta_macro:.2f} (p_sf={p_sf_rmse:.4e}) | Sign={lgb_wins}/70 (p={p_sign:.4e}) | Wilcoxon p={wil.pvalue:.4e}", flush=True)
    print(f"  Top-5 row share={tests['top5_row_share_pct']:.1f}%, LGB SE share={tests['top5_se_share_LightGBM']:.1f}%, med_life={tests['top5_med_life']:.0f} vs {tests['other65_med_life']:.0f}", flush=True)
    print(f"EXP E done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# EXP F: Solve 3 Open Puzzles + Q0 Variance Identity + Euclidean vs Mahalanobis
# ---------------------------------------------------------------------------
def exp_f_mechanistic_diagnostics():
    t0 = time.time()
    print("\n=== EXP F: Mechanistic Diagnostics (Truncation, Shift, Knee, Q0 CV, Mahalanobis) ===", flush=True)
    out = {}

    # 1. Analytical tree truncation floor (PT 60/40 and PT-fixed mid N0)
    cutoffs = {"matr": 350, "hust": 700, "xjtu": 150, "tju": 150}
    trunc = {}
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, _ = load_ds(ds)
        y = d["SOH_rated"].values
        lm = late_mask(d)
        ytr, yte = y[~lm], y[lm]
        ymin_tr = float(ytr.min())
        oor = yte < ymin_tr
        lb_pt = float(np.sqrt(np.mean(np.maximum(0.0, ymin_tr - yte) ** 2)))
        lb_pt_oor = float(np.sqrt(np.mean((ymin_tr - yte[oor]) ** 2))) if oor.any() else 0.0
        n0 = cutoffs[ds]
        trf, tef = (d["cycle"] <= n0).values, (d["cycle"] > n0).values
        ymin_f = float(y[trf].min())
        oor_f = y[tef] < ymin_f
        lb_f = float(np.sqrt(np.mean(np.maximum(0.0, ymin_f - y[tef]) ** 2)))
        trunc[ds] = {
            "PT_ymin_tr": ymin_tr, "PT_ymin_te": float(yte.min()),
            "PT_oor_pct": float(100.0 * oor.mean()), "PT_LB_all": lb_pt, "PT_LB_oor": lb_pt_oor,
            "fixed_N0": n0, "fixed_ymin_tr": ymin_f, "fixed_oor_pct": float(100.0 * oor_f.mean()), "fixed_LB_all": lb_f,
        }
        print(f"  Trunc {ds:4s}: PT oor={100*oor.mean():4.1f}% LB={lb_pt:.2f} | fixed({n0}) oor={100*oor_f.mean():4.1f}% LB={lb_f:.2f}", flush=True)
    out["truncation_floor"] = trunc

    # 2. In-range conditional covariate shift P_late(x | y in [85,92]) vs P_early(x | y in [85,92])
    cond_shift = {}
    for ds, feats in [("matr", M_F1), ("tju", H_F1)]:
        d, _ = load_ds(ds)
        n0 = cutoffs[ds]
        splits = [("PT", ~late_mask(d), late_mask(d)), (f"PT_fixed_{n0}", (d["cycle"] <= n0).values, (d["cycle"] > n0).values)]
        cond_shift[ds] = {}
        for sname, trm, tem in splits:
            b1 = d[trm & d["SOH_rated"].between(85, 92)]
            b2 = d[tem & d["SOH_rated"].between(85, 92)]
            l1 = d.loc[trm & d["SOH_rated"].between(85, 92)].groupby("cell")["n_in_cell"].first().median()
            l2 = d.loc[tem & d["SOH_rated"].between(85, 92)].groupby("cell")["n_in_cell"].first().median()
            fshift = {}
            for col in feats:
                m1, sd1 = float(b1[col].mean()), float(b1[col].std())
                m2 = float(b2[col].mean())
                fshift[col] = round((m2 - m1) / (sd1 + 1e-12), 2)
            # Conditional standardized NN distance ratio (late->early vs early->early)
            sc = StandardScaler().fit(b1[feats].fillna(b1[feats].median()))
            X1 = sc.transform(b1[feats].fillna(b1[feats].median()))
            X2 = sc.transform(b2[feats].fillna(b2[feats].median()))
            nn = NearestNeighbors(n_neighbors=2).fit(X1)
            d11 = np.median(nn.kneighbors(X1)[0][:, 1])
            d21 = np.median(nn.kneighbors(X2, n_neighbors=1)[0][:, 0])
            cond_shift[ds][sname] = {
                "tr_n": int(len(b1)), "te_n": int(len(b2)),
                "tr_cells": int(b1["cell"].nunique()), "te_cells": int(b2["cell"].nunique()),
                "tr_med_life": float(l1), "te_med_life": float(l2),
                "cond_nn_ratio": round(float(d21 / (d11 + 1e-12)), 2),
                "feature_shift_SD": fshift,
            }
            print(f"  CondShift {ds:4s} {sname:12s}: tr={b1['cell'].nunique()}c (medL={l1:.0f}) vs te={b2['cell'].nunique()}c (medL={l2:.0f}), nn_ratio={d21/(d11+1e-12):.2f}, shifts={fshift}", flush=True)
        # TJU per-chemistry PT shift
        if ds == "tju":
            ct_shift = {}
            lm = late_mask(d)
            for ct, g in d.groupby("ctype"):
                fl = lm[g.index]
                g1, g2 = g[~fl], g[fl]
                ct_shift[ct] = {
                    "cells": int(g["cell"].nunique()),
                    "v_cc_start_SD": round(float((g2["v_cc_start"].mean() - g1["v_cc_start"].mean()) / g1["v_cc_start"].std()), 2),
                    "t_ratio_SD": round(float((g2["t_ratio"].mean() - g1["t_ratio"].mean()) / g1["t_ratio"].std()), 2),
                    "v_cc_end_SD": round(float((g2["v_cc_end"].mean() - g1["v_cc_end"].mean()) / g1["v_cc_end"].std()), 2),
                }
            cond_shift["tju_by_ctype_PT"] = ct_shift
    out["conditional_shift"] = cond_shift

    # 3. MATR knee-point curvature vs lifespan quartiles
    matr, _ = load_ds("matr")
    krows = []
    for cid, g in matr.groupby("cell"):
        g = g.sort_values("cycle")
        L = len(g)
        s0, s20, s60, s100 = g["SOH_rated"].iloc[0], g["SOH_rated"].iloc[int(0.2 * L)], g["SOH_rated"].iloc[int(0.6 * L)], g["SOH_rated"].iloc[-1]
        re_ = (s0 - s20) / max(1, int(0.2 * L))  # fade rate per cycle (positive = fading)
        rl_ = (s60 - s100) / max(1, L - int(0.6 * L))
        krows.append({"cell": cid, "life": L, "early_fade_pct_per_100": 100 * re_, "late_fade_pct_per_100": 100 * rl_, "abs_ratio": abs(rl_) / max(abs(re_), 1e-4), "early_rise": int(s20 > s0)})
    kdf = pd.DataFrame(krows)
    kdf["q"] = pd.qcut(kdf["life"], 4, labels=["Q1_short", "Q2", "Q3", "Q4_long"])
    knee_sum = kdf.groupby("q", observed=False)[["life", "early_fade_pct_per_100", "late_fade_pct_per_100", "early_rise"]].agg({"life": "median", "early_fade_pct_per_100": "median", "late_fade_pct_per_100": "median", "early_rise": "mean"}).round(3).to_dict("index")
    out["matr_knee_quartiles"] = knee_sum
    print("  MATR knee quartiles:", knee_sum, flush=True)

    # 4. Multiplicative Q_{0,i} heterogeneity identity (all 4 datasets + TJU within-type)
    q0_stats = {}
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, _ = load_ds(ds)
        g = d.groupby("cell")["QD_ref"].first()
        cv = float(g.std() / g.mean())
        mean_soh = float(d["SOH_rated"].mean())
        ratio = float(d["SOH_ref"].mean() / mean_soh)
        item = {"q0_mean": round(float(g.mean()), 4), "q0_sd": round(float(g.std()), 4), "cv_pct": round(100 * cv, 2), "qnom_over_q0": round(ratio, 3), "implied_floor_pp": round(mean_soh * cv, 2)}
        if ds == "tju":
            wt = {}
            for ct, sub in d.groupby("ctype"):
                gc = sub.groupby("cell")["QD_ref"].first()
                cvc = float(gc.std() / gc.mean())
                wt[ct] = {"cv_pct": round(100 * cvc, 2), "implied_floor_pp": round(float(sub["SOH_rated"].mean() * cvc), 2)}
            item["within_type"] = wt
        q0_stats[ds] = item
        print(f"  Q0 {ds:4s}: CV={item['cv_pct']:.2f}%, Qnom/Q0={item['qnom_over_q0']:.3f}, implied_floor={item['implied_floor_pp']:.2f} pp", flush=True)
    out["q0_variance_identity"] = q0_stats

    # 5. Euclidean vs Mahalanobis distance-tercile comparison (MATR, XJTU, TJU across P0/P2/P3)
    maha_rows = []
    for ds in ("matr", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        all_rec = []
        for prot in ("P0", "P2", "P3"):
            pr_l, pr_r = np.full(len(d), np.nan), np.full(len(d), np.nan)
            d_euc, d_mah = np.full(len(d), np.nan), np.full(len(d), np.nan)
            # Sample up to 8000 train rows for NN query speed on MATR (deterministic)
            for tr, te in folds(d, prot, 0):
                imp = SimpleImputer(strategy="median").fit(X[tr])
                sc = StandardScaler().fit(imp.transform(X[tr]))
                Xtr = sc.transform(imp.transform(X[tr]))
                Xte = sc.transform(imp.transform(X[te]))
                pr_l[te] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr], y[tr]).predict(X[te])
                pr_r[te] = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X[tr], y[tr]).predict(X[te])
                # Euclidean NN (subsample ref if huge)
                step = max(1, len(Xtr) // 6000)
                Xref = Xtr[::step]
                nn_e = NearestNeighbors(n_neighbors=1).fit(Xref)
                d_euc[te] = nn_e.kneighbors(Xte)[0][:, 0]
                # Regularized Mahalanobis NN via whitening matrix (Sigma + 1e-3 I)^(-1/2)
                cov = np.cov(Xtr, rowvar=False) + 1e-3 * np.eye(Xtr.shape[1])
                eigvals, eigvecs = np.linalg.eigh(cov)
                W = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-6))) @ eigvecs.T
                nn_m = NearestNeighbors(n_neighbors=1).fit(Xref @ W)
                d_mah[te] = nn_m.kneighbors(Xte @ W)[0][:, 0]
            all_rec.append((prot, pr_l, pr_r, d_euc, d_mah))
        # Normalize by P2 median distance (matching Table 13/fig11 convention) & compute global terciles
        e_p2_med = float(np.median(all_rec[1][3]))
        m_p2_med = float(np.median(all_rec[1][4]))
        e_all = np.concatenate([a[3] / (e_p2_med + 1e-12) for a in all_rec])
        m_all = np.concatenate([a[4] / (m_p2_med + 1e-12) for a in all_rec])
        et1, et2 = np.quantile(e_all, [1 / 3, 2 / 3])
        mt1, mt2 = np.quantile(m_all, [1 / 3, 2 / 3])
        for prot, pr_l, pr_r, d_euc, d_mah in all_rec:
            re = d_euc / (e_p2_med + 1e-12)
            rm = d_mah / (m_p2_med + 1e-12)
            for metric, rv, t1, t2 in [("Euclidean", re, et1, et2), ("Mahalanobis", rm, mt1, mt2)]:
                for bname, bm in [("near", rv <= t1), ("mid", (rv > t1) & (rv <= t2)), ("far", rv > t2)]:
                    cnt = int(bm.sum())
                    rl_v = float(np.sqrt(np.mean((pr_l[bm] - y[bm]) ** 2))) if cnt >= 200 else np.nan
                    rr_v = float(np.sqrt(np.mean((pr_r[bm] - y[bm]) ** 2))) if cnt >= 200 else np.nan
                    maha_rows.append({"dataset": ds, "metric": metric, "protocol": prot, "bin": bname, "n": cnt, "lgbm_rmse": rl_v, "ridge_rmse": rr_v})
        # Rank correlation between Euclidean and Mahalanobis distances on P3
        rho = float(stats.spearmanr(all_rec[2][3], all_rec[2][4]).statistic)
        print(f"  Euc vs Mah ({ds:4s} P3): Spearman rho={rho:.3f}", flush=True)
        out.setdefault("euc_mah_spearman_p3", {})[ds] = round(rho, 3)
    pd.DataFrame(maha_rows).to_csv(OUT / "euclid_mahal_terciles.csv", index=False)

    (OUT / "mechanistic_diagnostics.json").write_text(json.dumps(out, indent=2))
    print(f"EXP F done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# EXP G: Multi-Metric (RMSE, MAE, P95 cell, Ah) + F2+ Component Ablation + TJU F1+
# ---------------------------------------------------------------------------
def exp_g_metrics_and_ablation():
    t0 = time.time()
    print("\n=== EXP G: Multi-Metric (RMSE/MAE/P95/Ah) + F2+ Ablation + TJU F1+ ===", flush=True)
    # 1. Multi-metric sensitivity across P0, P2, P3, PT
    mrows = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        nom = ds_row_nom(ds, d)
        cells = d["cell"].values
        late = late_mask(d)
        for m in ("Ridge", "LightGBM", "XGBoost"):
            for prot in ("P0", "P2", "P3", "PT"):
                if prot == "PT":
                    tr, te = np.where(~late)[0], np.where(late)[0]
                    pr = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                    yt, ct, nt = y[te], cells[te], nom[te]
                else:
                    pred = np.full(len(d), np.nan)
                    for tr, te in folds(d, prot, 0):
                        pred[te] = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                    pr, yt, ct, nt = pred, y, cells, nom
                err = pr - yt
                rmse = float(np.sqrt(np.mean(err ** 2)))
                mae = float(np.mean(np.abs(err)))
                rmse_ah = float(np.sqrt(np.mean((err * nt / 100.0) ** 2)))
                mae_ah = float(np.mean(np.abs(err * nt / 100.0)))
                c_rmse = pd.Series(err ** 2).groupby(ct).mean().apply(np.sqrt)
                p95_cell = float(np.quantile(c_rmse, 0.95))
                mrows.append({
                    "dataset": ds, "model": m, "protocol": prot,
                    "rmse_pct": rmse, "mae_pct": mae, "p95_cell_pct": p95_cell,
                    "rmse_Ah": rmse_ah, "mae_Ah": mae_ah,
                })
                print(f"  Metric {ds:4s} {m:8s} {prot}: RMSE={rmse:.2f}% ({rmse_ah:.4f}Ah) MAE={mae:.2f}% P95={p95_cell:.2f}%", flush=True)
    pd.DataFrame(mrows).to_csv(OUT / "metric_sensitivity.csv", index=False)

    # 2. F2+ component ablation on MATR, HUST, XJTU (F1, F1+, F2, F1+F2+dQV [no dV/dQ], F2+ [with dV/dQ])
    ab_rows = []
    for ds in ("matr", "hust", "xjtu"):
        with open(WF_DIR / f"{ds}.pkl", "rb") as f:
            pkg = pickle.load(f)
        df = pkg["df"].copy().reset_index(drop=True)
        f1_cols = list(pkg["F1"])
        f2_cols = list(pkg["F2"])
        f2p_cols = list(pkg["F2+"])
        # Build F1+ (causal early-5-cycle cell-referenced shifts of F1)
        df["_rk"] = df.groupby("cell").cumcount()
        ref = df[df["_rk"] < 5].groupby("cell")[f1_cols].median()
        f1d_cols = []
        for c in f1_cols:
            dc = f"d_{c}"
            df[dc] = df[c].values - ref.loc[df["cell"].values, c].values
            f1d_cols.append(dc)
        f1p_cols = f1_cols + f1d_cols
        no_dvdq_cols = [c for c in f2p_cols if not c.startswith("dvdq_")]
        sets = [("F1", f1_cols), ("F1+", f1p_cols), ("F2", f2_cols), ("F2+_no_dVdQ", no_dvdq_cols), ("F2+", f2p_cols)]
        lm = late_mask(df)
        y = df["SOH_rated"].values.astype(float)
        cells = df["cell"].values
        for fs_name, cols in sets:
            X = df[cols].values.astype(float)
            for m in ("Ridge", "LightGBM"):
                for prot in ("P0", "P2", "P3", "PT"):
                    if prot == "PT":
                        tr, te = np.where(~lm)[0], np.where(lm)[0]
                        hp = inner_select_tab(m, X[tr], y[tr], cells[tr], "PT", 0)
                        pr = build_n1(m, hp).fit(X[tr], y[tr]).predict(X[te])
                        rl = float(np.sqrt(np.mean((pr - y[te]) ** 2)))
                    else:
                        pred = np.full(len(df), np.nan)
                        hp = None
                        for f_i, (tr, te) in enumerate(folds(df, prot, 0)):
                            if f_i == 0:
                                hp = inner_select_tab(m, X[tr], y[tr], cells[tr], prot, 0)
                            pred[te] = build_n1(m, hp).fit(X[tr], y[tr]).predict(X[te])
                        rl = float(np.sqrt(np.mean((pred[lm] - y[lm]) ** 2)))
                    ab_rows.append({"dataset": ds, "featset": fs_name, "model": m, "protocol": prot, "rmse_late40": rl})
            print(f"  Ablate {ds:4s} {fs_name:11s}: " + " | ".join(
                f"{r['model'][0]}{r['protocol']}={r['rmse_late40']:.2f}"
                for r in ab_rows if r["dataset"] == ds and r["featset"] == fs_name
            ), flush=True)

    # 3. TJU early-referenced F1+ (tabular)
    dtju, tf1 = load_ds("tju")
    dtju = dtju.sort_values(["cell", "cycle"]).reset_index(drop=True)
    dtju["_rk"] = dtju.groupby("cell").cumcount()
    ref_t = dtju[dtju["_rk"] < 5].groupby("cell")[tf1].median()
    tf1p = list(tf1)
    for c in tf1:
        dc = f"d_{c}"
        dtju[dc] = dtju[c].values - ref_t.loc[dtju["cell"].values, c].values
        tf1p.append(dc)
    with open(WF_DIR / "tju_f1p.pkl", "wb") as f:
        pickle.dump({"df": dtju, "F1": tf1, "F1+": tf1p}, f)
    lm_t = late_mask(dtju)
    yt = dtju["SOH_rated"].values.astype(float)
    ct = dtju["cell"].values
    for fs_name, cols in (("F1", tf1), ("F1+", tf1p)):
        X = dtju[cols].values.astype(float)
        for m in ("Ridge", "LightGBM"):
            for prot in ("P0", "P2", "P3", "PT"):
                if prot == "PT":
                    tr, te = np.where(~lm_t)[0], np.where(lm_t)[0]
                    hp = inner_select_tab(m, X[tr], y[tr] if False else yt[tr], ct[tr], "PT", 0)
                    pr = build_n1(m, hp).fit(X[tr], yt[tr]).predict(X[te])
                    rl = float(np.sqrt(np.mean((pr - yt[te]) ** 2)))
                else:
                    pred = np.full(len(dtju), np.nan)
                    hp = None
                    for f_i, (tr, te) in enumerate(folds(dtju, prot, 0)):
                        if f_i == 0:
                            hp = inner_select_tab(m, X[tr], yt[tr], ct[tr], prot, 0)
                        pred[te] = build_n1(m, hp).fit(X[tr], yt[tr]).predict(X[te])
                    rl = float(np.sqrt(np.mean((pred[lm_t] - yt[lm_t]) ** 2)))
                ab_rows.append({"dataset": "tju", "featset": fs_name, "model": m, "protocol": prot, "rmse_late40": rl})
        print(f"  TJU    {fs_name:11s}: " + " | ".join(
            f"{r['model'][0]}{r['protocol']}={r['rmse_late40']:.2f}"
            for r in ab_rows if r["dataset"] == "tju" and r["featset"] == fs_name
        ), flush=True)
    pd.DataFrame(ab_rows).to_csv(OUT / "dqv_ablation.csv", index=False)
    print(f"EXP G done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    if not (OUT / "mechanistic_diagnostics.json").exists():
        exp_f_mechanistic_diagnostics()
    exp_d_conformal()
    exp_e_matr_policy_autopsy()
    exp_b_block_split_all5()
    exp_c_tju_selection_and_rf()
    exp_a_pr_and_fixed_c()
    exp_g_metrics_and_ablation()
    print(f"\nALL TABULAR STRENGTHENING EXPERIMENTS FINISHED CLEANLY IN {time.time()-t_all:.1f}s", flush=True)
