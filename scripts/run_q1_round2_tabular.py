"""Round 2 Q1 Landmark Strengthening & Defect-Closure Tabular Suite.

Produces verified CSV/JSON outputs in scratch/new_results/:
  1. dqv_ablation.csv & dqv_tabular.csv  -- STRICT per-fold nested CV (zero f_i==0 leakage!)
  2. pr_late40_parity.csv                -- Harmonized within-cell stratified random 60/40 PR
  3. mechanistic_diagnostics.json        -- RF convex-hull vs GBDT saturation floor,
                                            matched-SOH [85,92]% vs unconditional drift,
                                            mean(SOH_ref)*CV(Q0) floor sync
  4. metric_sensitivity.csv              -- Adds RandomForest & MLP (all 5 tabular models, P0..PT)
  5. fixed_c_complete.csv                -- Adds Corner B for XGBoost & RandomForest (zero dashes)
  6. tju_4seed_tuning.csv                -- TJU 4-seed inner-CV P3 tuning (cell vs group inner)
  7. holm_xjtu_exact.json                -- Exact cell-level sign-flip on Table 7 XJTU late-40% rows
  8. interventions_temporal.csv          -- Linear+Residual-LightGBM hybrid across all 4 datasets
                                            (P2, P3, PT, PT-fixed under F1 & F1+)
  9. matr_policy_remedies.csv            -- MATR 70-policy LOGO tail mitigation (MSE, Huber, L1,
                                            inverse-policy weight, F1+, Ridge+Res-LGBM)
 10. conformal_v2.csv & conformal_remedies.csv
                                         -- Matched MATR 70-policy P3 (5-fold policy-GroupKFold),
                                            pooled row-weighted coverage + fold IQR,
                                            MATR 3-batch reference, zero-label distance-normalized
                                            conformal + far-tercile abstention, and online/periodic ACI
 11. cross_lab_transfer.csv              -- MATR<->HUST shared LFP waveform transfer (F2 vs F2+) &
                                            HUST<->TJU shared H_F1 cross-chemistry transfer
"""
from __future__ import annotations
import os

import itertools
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
try:
    import torch
except ImportError:  # optional PyTorch dependency
    torch = None  # type: ignore[assignment]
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
if torch is not None:
    torch.set_num_threads(4)

SCRATCH = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
RES = SCRATCH / "repo_cache/results"
OUT = SCRATCH / "new_results"
WF_DIR = OUT / "wf_frames"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SCRATCH / "repo_cache/src"))
from run_tabular_experiments import DEFAULTS, H_F1, M_F1, folds, inner_select_tab, load_ds
from run_strengthen_experiments import build_n1, ds_row_nom, exact_signflip_p, late_mask
import sys as _sys_src
from pathlib import Path as _Path_src
_REPO_SRC = str(_Path_src(__file__).resolve().parent.parent / "src")
if _REPO_SRC not in _sys_src.path:
    _sys_src.path.insert(0, _REPO_SRC)
from harness import mlp_fit_predict

CUTOFFS = {"matr": 350, "hust": 700, "xjtu": 150, "tju": 150}
RANK_GRIDS = {
    "Ridge": [{"alpha": a} for a in (0.01, 0.1, 1, 10, 100, 1000)],
    "LightGBM": [
        dict(max_depth=md, n_estimators=ne, learning_rate=lr)
        for md, ne, lr in itertools.product((3, 6), (100, 300), (0.05, 0.1))
    ],
    "XGBoost": [
        dict(max_depth=md, n_estimators=ne, learning_rate=lr)
        for md, ne, lr in itertools.product((3, 6), (100, 300), (0.05, 0.1))
    ],
    "RandomForest": [
        dict(max_depth=md, min_samples_leaf=ml)
        for md, ml in itertools.product((6, 12), (5, 50))
    ],
}


def build_f1p(df: pd.DataFrame, f1_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    d = df.sort_values(["cell", "cycle"]).reset_index(drop=True).copy()
    d["_rk"] = d.groupby("cell").cumcount()
    ref = d[d["_rk"] < 5].groupby("cell")[f1_cols].median()
    d_cols = []
    for c in f1_cols:
        dc = f"d_{c}"
        d[dc] = d[c].values - ref.loc[d["cell"].values, c].values
        d_cols.append(dc)
    return d, list(f1_cols) + d_cols


def fit_pred_res_lgbm(X_tr, y_tr, X_te, alpha=1.0, sample_weight=None):
    rd = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
    rd.fit(X_tr, y_tr) if sample_weight is None else rd.fit(X_tr, y_tr, ridge__sample_weight=sample_weight)
    yh_tr = rd.predict(X_tr)
    yh_te = rd.predict(X_te)
    mdl = lgb.LGBMRegressor(
        num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **DEFAULTS["LightGBM"]
    )
    mdl.fit(X_tr, y_tr - yh_tr, sample_weight=sample_weight)
    return yh_te + mdl.predict(X_te)


def fit_pred_mlp(X_tr, y_tr, X_te, seed=0, steps=200):
    imp = SimpleImputer(strategy="median").fit(X_tr)
    sc = StandardScaler().fit(imp.transform(X_tr))
    xtr = sc.transform(imp.transform(X_tr))
    xte = sc.transform(imp.transform(X_te))
    return mlp_fit_predict(xtr, y_tr, xte, seed=seed, steps=steps)


def build_fast(name: str, p: dict):
    """Exact deterministic builder using 8 threads for RF (bit-identical trees) and 1 for GBDT."""
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "LightGBM":
        return lgb.LGBMRegressor(num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=1, **p)
    if name == "RandomForest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=60, max_samples=0.3, random_state=42, n_jobs=8, **p),
        )
    raise ValueError(name)
def group_kfold_policy(d: pd.DataFrame, k: int = 5, seed: int = 0):
    """Balanced K-fold over MATR 70 charging policies."""
    idx = np.arange(len(d))
    rng = np.random.default_rng(seed)
    upol = np.sort(d["policy"].unique()).copy()
    rng.shuffle(upol)
    fmap = {p: i % k for i, p in enumerate(upol)}
    f = d["policy"].map(fmap).values
    for fold_i in range(k):
        yield idx[f != fold_i], idx[f == fold_i]


# ---------------------------------------------------------------------------
# TASK 1: Harmonized within-cell stratified random 60/40 PR
# ---------------------------------------------------------------------------
def task1_harmonized_pr():
    t0 = time.time()
    print("\n=== TASK 1: Harmonized within-cell stratified PR (matching 26_neural.py) ===", flush=True)
    rows = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        late = late_mask(d)
        c_idx = list(d.groupby("cell").indices.values())
        for m in ("Ridge", "LightGBM", "XGBoost", "RandomForest"):
            n_rep = 1 if (m == "RandomForest" and len(d) > 50000) else 3
            all_r, late_r = [], []
            for rep in range(n_rep):
                rng = np.random.default_rng(rep)
                mask = np.zeros(len(d), dtype=bool)
                for idx_c in c_idx:
                    mask[rng.permutation(idx_c)[: int(np.floor(0.6 * len(idx_c)))]] = True
                tr, te = np.where(mask)[0], np.where(~mask)[0]
                pr = build_fast(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                err = pr - y[te]
                all_r.append(float(np.sqrt(np.mean(err ** 2))))
                late_r.append(float(np.sqrt(np.mean(err[late[te]] ** 2))))
            # Keep P0_late40 / P2_late40 reference columns cleanly computed
            p0_pred = np.full(len(d), np.nan)
            p2_pred = np.full(len(d), np.nan)
            for tr, te in folds(d, "P0", 0):
                p0_pred[te] = build_fast(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
            for tr, te in folds(d, "P2", 0):
                p2_pred[te] = build_fast(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
            rows.append({
                "dataset": ds, "model": m,
                "PR_all_rows": float(np.mean(all_r)),
                "PR_late40": float(np.mean(late_r)),
                "PR_late40_sd": float(np.std(late_r)),
                "P0_late40": float(np.sqrt(np.mean((p0_pred[late] - y[late]) ** 2))),
                "P2_late40": float(np.sqrt(np.mean((p2_pred[late] - y[late]) ** 2))),
            })
            print(f"  {ds:4s} {m:12s}: PR_all={np.mean(all_r):.3f} PR_late={np.mean(late_r):.3f} P0_late={rows[-1]['P0_late40']:.3f} P2_late={rows[-1]['P2_late40']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pr_late40_parity.csv", index=False)
    print(f"Task 1 done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# TASK 2: Strict per-fold leak-free tabular F1/F1+/F2/F2+_no_dVdQ/F2+ ablations
# ---------------------------------------------------------------------------
def task2_strict_nested_dqv():
    t0 = time.time()
    print("\n=== TASK 2: Strict per-fold nested tabular F1..F2+ ablations (ZERO f_i==0 reuse) ===", flush=True)
    ab_rows = []
    tab_rows = []
    for ds in ("matr", "hust", "xjtu"):
        with open(WF_DIR / f"{ds}.pkl", "rb") as f:
            pkg = pickle.load(f)
        df, f1p_cols = build_f1p(pkg["df"], list(pkg["F1"]))
        f1_cols = list(pkg["F1"])
        f2_cols = list(pkg["F2"])
        f2p_cols = list(pkg["F2+"])
        no_dvdq = [c for c in f2p_cols if not c.startswith("dvdq_")]
        sets = [("F1", f1_cols), ("F1+", f1p_cols), ("F2", f2_cols), ("F2+_no_dVdQ", no_dvdq), ("F2+", f2p_cols)]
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
                        ra = np.nan
                    else:
                        pred = np.full(len(df), np.nan)
                        for f_i, (tr, te) in enumerate(folds(df, prot, 0)):
                            # STRICTLY inside every outer fold f_i
                            hp = inner_select_tab(m, X[tr], y[tr], cells[tr], prot, f_i)
                            pred[te] = build_n1(m, hp).fit(X[tr], y[tr]).predict(X[te])
                        rl = float(np.sqrt(np.mean((pred[lm] - y[lm]) ** 2)))
                        ra = float(np.sqrt(np.mean((pred - y) ** 2)))
                    ab_rows.append({"dataset": ds, "featset": fs_name, "model": m, "protocol": prot, "rmse_late40": rl})
                    if fs_name in ("F1", "F2", "F2+"):
                        tab_rows.append({"dataset": ds, "featset": fs_name, "model": m, "regime": "tuned", "protocol": prot, "rmse_all": ra, "rmse_late40": rl})
            print(f"  {ds:4s} {fs_name:11s}: " + " | ".join(
                f"{r['model'][0]}{r['protocol']}={r['rmse_late40']:.2f}"
                for r in ab_rows if r["dataset"] == ds and r["featset"] == fs_name
            ), flush=True)

    # TJU F1 and F1+
    dtju_raw, tf1 = load_ds("tju")
    dtju, tf1p = build_f1p(dtju_raw, tf1)
    lm_t = late_mask(dtju)
    yt = dtju["SOH_rated"].values.astype(float)
    ct = dtju["cell"].values
    for fs_name, cols in (("F1", tf1), ("F1+", tf1p)):
        X = dtju[cols].values.astype(float)
        for m in ("Ridge", "LightGBM"):
            for prot in ("P0", "P2", "P3", "PT"):
                if prot == "PT":
                    tr, te = np.where(~lm_t)[0], np.where(lm_t)[0]
                    hp = inner_select_tab(m, X[tr], yt[tr], ct[tr], "PT", 0)
                    pr = build_n1(m, hp).fit(X[tr], yt[tr]).predict(X[te])
                    rl = float(np.sqrt(np.mean((pr - yt[te]) ** 2)))
                    ra = np.nan
                else:
                    pred = np.full(len(dtju), np.nan)
                    for f_i, (tr, te) in enumerate(folds(dtju, prot, 0)):
                        hp = inner_select_tab(m, X[tr], yt[tr], ct[tr], prot, f_i)
                        pred[te] = build_n1(m, hp).fit(X[tr], yt[tr]).predict(X[te])
                    rl = float(np.sqrt(np.mean((pred[lm_t] - yt[lm_t]) ** 2)))
                    ra = float(np.sqrt(np.mean((pred - yt) ** 2)))
                ab_rows.append({"dataset": "tju", "featset": fs_name, "model": m, "protocol": prot, "rmse_late40": rl})
                tab_rows.append({"dataset": "tju", "featset": fs_name, "model": m, "regime": "tuned", "protocol": prot, "rmse_all": ra, "rmse_late40": rl})
        print(f"  tju  {fs_name:11s}: " + " | ".join(
            f"{r['model'][0]}{r['protocol']}={r['rmse_late40']:.2f}"
            for r in ab_rows if r["dataset"] == "tju" and r["featset"] == fs_name
        ), flush=True)

    pd.DataFrame(ab_rows).to_csv(OUT / "dqv_ablation.csv", index=False)
    pd.DataFrame(tab_rows).to_csv(OUT / "dqv_tabular.csv", index=False)
    print(f"Task 2 done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# TASK 3: Exact GBDT vs RF floors, matched-SOH vs unconditional shift, Q0 sync
# ---------------------------------------------------------------------------
def task3_mechanistic_update():
    t0 = time.time()
    print("\n=== TASK 3: Exact RF/GBDT saturation floors, matched-SOH shift & Q0 sync ===", flush=True)
    mjson_path = OUT / "mechanistic_diagnostics.json"
    out = json.loads(mjson_path.read_text()) if mjson_path.exists() else {}

    trunc = {}
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        lm = late_mask(d)
        n0 = CUTOFFS[ds]
        item = {}
        for sname, trm, tem in [("PT", ~lm, lm), ("fixed", (d["cycle"] <= n0).values, (d["cycle"] > n0).values)]:
            ytr, yte = y[trm], y[tem]
            ymin_tr = float(ytr.min())
            oor = yte < ymin_tr
            lb_convex = float(np.sqrt(np.mean(np.maximum(0.0, ymin_tr - yte) ** 2)))
            rec = {
                "ymin_tr": round(ymin_tr, 3),
                "ymin_te": round(float(yte.min()), 3),
                "oor_pct": round(float(100.0 * oor.mean()), 2),
                "convex_LB_all": round(lb_convex, 3),
                "models": {},
            }
            for m in ("LightGBM", "XGBoost", "RandomForest"):
                pr = build_fast(m, DEFAULTS[m]).fit(X[trm], y[trm]).predict(X[tem])
                y_inf = float(pr.min())
                viol = float(100.0 * np.mean(pr < ymin_tr))
                lb_sat = float(np.sqrt(np.mean(np.maximum(0.0, y_inf - yte) ** 2)))
                rec["models"][m] = {
                    "rmse": round(float(np.sqrt(np.mean((pr - yte) ** 2))), 3),
                    "pred_min": round(y_inf, 3),
                    "violate_ymin_pct": round(viol, 2),
                    "sat_LB_all": round(lb_sat, 3),
                }
            item[sname] = rec
            print(
                f"  {ds:4s} {sname:5s}: ymin={ymin_tr:.2f} oor={rec['oor_pct']:.1f}% LB_conv={lb_convex:.2f} | "
                f"LGB min={rec['models']['LightGBM']['pred_min']:.2f} viol={rec['models']['LightGBM']['violate_ymin_pct']:.1f}% satLB={rec['models']['LightGBM']['sat_LB_all']:.2f} | "
                f"RF min={rec['models']['RandomForest']['pred_min']:.2f} viol={rec['models']['RandomForest']['violate_ymin_pct']:.1f}%",
                flush=True,
            )
        item["fixed_N0"] = n0
        trunc[ds] = item
    out["truncation_floor_v2"] = trunc
    # Also keep legacy flat keys synchronized for convenience
    out["truncation_floor"] = {
        ds: {
            "PT_ymin_tr": trunc[ds]["PT"]["ymin_tr"],
            "PT_ymin_te": trunc[ds]["PT"]["ymin_te"],
            "PT_oor_pct": trunc[ds]["PT"]["oor_pct"],
            "PT_LB_all": trunc[ds]["PT"]["convex_LB_all"],
            "fixed_N0": trunc[ds]["fixed_N0"],
            "fixed_ymin_tr": trunc[ds]["fixed"]["ymin_tr"],
            "fixed_oor_pct": trunc[ds]["fixed"]["oor_pct"],
            "fixed_LB_all": trunc[ds]["fixed"]["convex_LB_all"],
        }
        for ds in ("matr", "hust", "xjtu", "tju")
    }

    # Matched-SOH [85,92]% conditional shift vs unconditional marginal drift
    cond_shift = {}
    uncond_shift = {}
    for ds, feats in [("matr", M_F1), ("tju", H_F1)]:
        d, _ = load_ds(ds)
        n0 = CUTOFFS[ds]
        lm = late_mask(d)
        cond_shift[ds] = {}
        uncond_shift[ds] = {}
        for sname, trm, tem in [("PT", ~lm, lm), (f"PT_fixed_{n0}", (d["cycle"] <= n0).values, (d["cycle"] > n0).values)]:
            b1 = d[trm & d["SOH_rated"].between(85, 92)]
            b2 = d[tem & d["SOH_rated"].between(85, 92)]
            l1 = float(b1.groupby("cell")["n_in_cell"].first().median()) if len(b1) else np.nan
            l2 = float(b2.groupby("cell")["n_in_cell"].first().median()) if len(b2) else np.nan
            fshift = {
                col: round(float((b2[col].mean() - b1[col].mean()) / (b1[col].std() + 1e-12)), 2)
                for col in feats
            }
            sc = StandardScaler().fit(b1[feats].fillna(b1[feats].median()))
            X1 = sc.transform(b1[feats].fillna(b1[feats].median()))
            X2 = sc.transform(b2[feats].fillna(b2[feats].median()))
            nn = NearestNeighbors(n_neighbors=2).fit(X1)
            d11 = np.median(nn.kneighbors(X1)[0][:, 1])
            d21 = np.median(nn.kneighbors(X2, n_neighbors=1)[0][:, 0])
            cond_shift[ds][sname] = {
                "tr_n": int(len(b1)), "te_n": int(len(b2)),
                "tr_cells": int(b1["cell"].nunique()), "te_cells": int(b2["cell"].nunique()),
                "tr_med_life": l1, "te_med_life": l2,
                "cond_nn_ratio": round(float(d21 / (d11 + 1e-12)), 2),
                "feature_shift_SD": fshift,
            }
            # Unconditional (ALL SOH) drift
            u1, u2 = d[trm], d[tem]
            uncond_shift[ds][sname] = {
                col: round(float((u2[col].mean() - u1[col].mean()) / (u1[col].std() + 1e-12)), 2)
                for col in feats
            }
            print(f"  Cond[85,92] {ds:4s} {sname:12s}: tr={len(b1)}/{b1['cell'].nunique()}c(L={l1:.0f}) te={len(b2)}/{b2['cell'].nunique()}c(L={l2:.0f}) nn={d21/(d11+1e-12):.2f} {fshift}", flush=True)

        if ds == "tju":
            ct_cond = {}
            ct_uncond = {}
            for ct, g in d.groupby("ctype"):
                fl = lm[g.index]
                # Unconditional
                u1, u2 = g[~fl], g[fl]
                ct_uncond[ct] = {
                    "cells": int(g["cell"].nunique()),
                    "v_cc_start_SD": round(float((u2["v_cc_start"].mean() - u1["v_cc_start"].mean()) / (u1["v_cc_start"].std() + 1e-12)), 2),
                    "t_ratio_SD": round(float((u2["t_ratio"].mean() - u1["t_ratio"].mean()) / (u1["t_ratio"].std() + 1e-12)), 2),
                }
                # Matched-SOH [85,92]
                c1 = u1[u1["SOH_rated"].between(85, 92)]
                c2 = u2[u2["SOH_rated"].between(85, 92)]
                ct_cond[ct] = {
                    "tr_n": int(len(c1)), "te_n": int(len(c2)),
                    "tr_cells": int(c1["cell"].nunique()), "te_cells": int(c2["cell"].nunique()),
                    "v_cc_start_SD": round(float((c2["v_cc_start"].mean() - c1["v_cc_start"].mean()) / (c1["v_cc_start"].std() + 1e-12)), 2) if (len(c1) > 1 and len(c2) > 1) else None,
                    "t_ratio_SD": round(float((c2["t_ratio"].mean() - c1["t_ratio"].mean()) / (c1["t_ratio"].std() + 1e-12)), 2) if (len(c1) > 1 and len(c2) > 1) else None,
                }
            cond_shift["tju_by_ctype_PT_matched_85_92"] = ct_cond
            uncond_shift["tju_by_ctype_PT_all_SOH"] = ct_uncond
            print("  TJU uncond by ctype:", ct_uncond, flush=True)
            print("  TJU cond[85,92] by ctype:", ct_cond, flush=True)

    out["conditional_shift"] = cond_shift
    out["unconditional_drift"] = uncond_shift

    # Synchronize Q0 variance identity to mean(SOH_ref) * CV(Q0)
    q0_stats = {}
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, _ = load_ds(ds)
        g = d.groupby("cell")["QD_ref"].first()
        cv = float(g.std() / g.mean())
        mean_rated = float(d["SOH_rated"].mean())
        mean_ref = float(d["SOH_ref"].mean())
        ratio = float(mean_ref / mean_rated)
        item = {
            "q0_mean": round(float(g.mean()), 4),
            "q0_sd": round(float(g.std()), 4),
            "cv_pct": round(100.0 * cv, 2),
            "mean_soh_rated": round(mean_rated, 2),
            "mean_soh_ref": round(mean_ref, 2),
            "qnom_over_q0": round(ratio, 3),
            "implied_floor_pp": round(mean_ref * cv, 2),
            "implied_floor_rated_pp": round(mean_rated * cv, 2),
        }
        if ds == "tju":
            wt = {}
            for ct, sub in d.groupby("ctype"):
                gc = sub.groupby("cell")["QD_ref"].first()
                cvc = float(gc.std() / gc.mean())
                wt[ct] = {
                    "cv_pct": round(100.0 * cvc, 2),
                    "mean_soh_ref": round(float(sub["SOH_ref"].mean()), 2),
                    "implied_floor_pp": round(float(sub["SOH_ref"].mean() * cvc), 2),
                    "implied_floor_rated_pp": round(float(sub["SOH_rated"].mean() * cvc), 2),
                }
            item["within_type"] = wt
        q0_stats[ds] = item
        print(f"  Q0 {ds:4s}: CV={item['cv_pct']:.2f}% mean_ref={item['mean_soh_ref']:.2f} floor_ref={item['implied_floor_pp']:.2f} pp (rated={item['implied_floor_rated_pp']:.2f})", flush=True)
    out["q0_variance_identity"] = q0_stats

    mjson_path.write_text(json.dumps(out, indent=2))
    print(f"Task 3 done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# TASK 4: Zero-dash Table Completion (RF/MLP metrics, Corner B, TJU 4-seed, XJTU Holm)
# ---------------------------------------------------------------------------
def task4_zero_dash_and_exact_holm():
    t0 = time.time()
    print("\n=== TASK 4: RF/MLP metrics, XGB/RF Corner B, TJU 4-seed tuning, exact XJTU Holm ===", flush=True)
    # 4a. Expand metric_sensitivity.csv with RandomForest & MLP (preserving Ridge/LightGBM/XGBoost)
    ms_old = pd.read_csv(OUT / "metric_sensitivity.csv")
    keep = ms_old[ms_old["model"].isin(["Ridge", "LightGBM", "XGBoost"])].copy()
    new_mrows = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        nom = ds_row_nom(ds, d)
        cells = d["cell"].values
        late = late_mask(d)
        for m in ("RandomForest", "MLP"):
            for prot in ("P0", "P2", "P3", "PT"):
                if prot == "PT":
                    tr, te = np.where(~late)[0], np.where(late)[0]
                    pr = build_fast(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te]) if m == "RandomForest" else fit_pred_mlp(X[tr], y[tr], X[te], seed=0)
                    yt, ct, nt = y[te], cells[te], nom[te]
                else:
                    pred = np.full(len(d), np.nan)
                    for k, (tr, te) in enumerate(folds(d, prot, 0)):
                        pred[te] = build_fast(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te]) if m == "RandomForest" else fit_pred_mlp(X[tr], y[tr], X[te], seed=k)
                    pr, yt, ct, nt = pred, y, cells, nom
                err = pr - yt
                rmse = float(np.sqrt(np.mean(err ** 2)))
                mae = float(np.mean(np.abs(err)))
                rmse_ah = float(np.sqrt(np.mean((err * nt / 100.0) ** 2)))
                mae_ah = float(np.mean(np.abs(err * nt / 100.0)))
                c_rmse = pd.Series(err ** 2).groupby(ct).mean().apply(np.sqrt)
                p95_cell = float(np.quantile(c_rmse, 0.95))
                new_mrows.append({
                    "dataset": ds, "model": m, "protocol": prot,
                    "rmse_pct": rmse, "mae_pct": mae, "p95_cell_pct": p95_cell,
                    "rmse_Ah": rmse_ah, "mae_Ah": mae_ah,
                })
                print(f"  Metric {ds:4s} {m:12s} {prot}: RMSE={rmse:.2f} MAE={mae:.2f} P95={p95_cell:.2f} Ah={rmse_ah:.3f}", flush=True)
    ms_all = pd.concat([keep, pd.DataFrame(new_mrows)], ignore_index=True)
    ms_all.to_csv(OUT / "metric_sensitivity.csv", index=False)

    # 4b. Add Corner B (truncated pool, no target) for XGBoost & RandomForest in fixed_c_complete.csv
    fc = pd.read_csv(OUT / "fixed_c_complete.csv")
    b_map = {}
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        n0 = CUTOFFS[ds]
        tr_mask_all = (d["cycle"] <= n0).values
        te_mask_all = (d["cycle"] > n0).values
        for m in ("Ridge", "LightGBM", "XGBoost", "RandomForest"):
            pred = np.full(len(d), np.nan)
            for tr, te in folds(d, "P2", 0):
                tr_b = tr[tr_mask_all[tr]]
                te_b = te[te_mask_all[te]]
                if len(te_b) == 0:
                    continue
                pred[te_b] = build_fast(m, DEFAULTS[m]).fit(X[tr_b], y[tr_b]).predict(X[te_b])
            b_map[(ds, m)] = float(np.sqrt(np.mean((pred[te_mask_all] - y[te_mask_all]) ** 2)))
            print(f"  CornerB {ds:4s} {m:12s}: {b_map[(ds, m)]:.3f}", flush=True)
    fc["Corner_B"] = [b_map[(r.dataset, r.model)] for r in fc.itertuples()]
    fc.to_csv(OUT / "fixed_c_complete.csv", index=False)

    # 4c. TJU 4-seed inner-CV P3 tuning (cell-inner vs group-inner)
    dtju, tf1 = load_ds("tju")
    Xt = dtju[tf1].values.astype(float)
    yt = dtju["SOH_rated"].values.astype(float)
    ct = dtju["cell"].values
    gt = dtju["grp"].values

    def _inner_select_seed(mname, X_in, y_in, c_in, g_in, mode, seed):
        sub = np.arange(seed % 3, len(X_in), 3)
        Xs, ys, cs = X_in[sub], y_in[sub], c_in[sub]
        if mode == "group":
            gs = g_in[sub]
            k = min(3, len(np.unique(gs)))
            u = np.unique(gs).copy()
            np.random.default_rng(seed).shuffle(u)
            f = pd.Series(gs).map({v: i % k for i, v in enumerate(u)}).values
            sp = [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]
        else:
            u = np.unique(cs).copy()
            np.random.default_rng(seed).shuffle(u)
            f = pd.Series(cs).map({v: i % 3 for i, v in enumerate(u)}).values
            sp = [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(3)]
        best, best_s = None, np.inf
        for p in RANK_GRIDS[mname]:
            sse, n = 0.0, 0
            for tr_i, te_i in sp:
                pr = build_fast(mname, p).fit(Xs[tr_i], ys[tr_i]).predict(Xs[te_i])
                sse += float(np.sum((pr - ys[te_i]) ** 2))
                n += len(te_i)
            if sse / n < best_s:
                best, best_s = p, sse / n
        return best

    tju_rows = []
    for m in ("Ridge", "LightGBM", "XGBoost", "RandomForest"):
        # Default P3
        pr_def = np.full(len(dtju), np.nan)
        for tr, te in folds(dtju, "P3", 0):
            pr_def[te] = build_fast(m, DEFAULTS[m]).fit(Xt[tr], yt[tr]).predict(Xt[te])
        def_rmse = float(np.sqrt(np.mean((pr_def - yt) ** 2)))
        for mode in ("cell", "group"):
            svals = []
            for sd in range(4):
                pred = np.full(len(dtju), np.nan)
                for tr, te in folds(dtju, "P3", 0):
                    hp = _inner_select_seed(m, Xt[tr], yt[tr], ct[tr], gt[tr], mode, sd)
                    pred[te] = build_fast(m, hp).fit(Xt[tr], yt[tr]).predict(Xt[te])
                svals.append(float(np.sqrt(np.mean((pred - yt) ** 2))))
            tju_rows.append({
                "dataset": "tju", "mode": mode, "model": m, "default": def_rmse,
                "mean": float(np.mean(svals)), "sd": float(np.std(svals)),
                "min": float(np.min(svals)), "max": float(np.max(svals)),
                "seed0": svals[0], "seed1": svals[1], "seed2": svals[2], "seed3": svals[3],
            })
            print(f"  TJU 4-seed {m:12s} {mode:5s}: mean={np.mean(svals):.2f} (sd={np.std(svals):.2f}) [def={def_rmse:.2f}]", flush=True)
    pd.DataFrame(tju_rows).to_csv(OUT / "tju_4seed_tuning.csv", index=False)

    # 4d. Exact XJTU LightGBM - Ridge sign-flip directly on Table 7's exact late-40% splits
    dx, fx = load_ds("xjtu")
    Xx = dx[fx].values.astype(float)
    yx = dx["SOH_rated"].values.astype(float)
    cx = dx["cell"].values
    lmx = late_mask(dx)
    xh = {}
    for prot in ("P0", "P2", "PT"):
        if prot == "PT":
            tr, te = np.where(~lmx)[0], np.where(lmx)[0]
            pl = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xx[tr], yx[tr]).predict(Xx[te])
            pr = build_n1("Ridge", DEFAULTS["Ridge"]).fit(Xx[tr], yx[tr]).predict(Xx[te])
            el, er, ct_e = (pl - yx[te]) ** 2, (pr - yx[te]) ** 2, cx[te]
        else:
            pl = np.full(len(dx), np.nan)
            pr = np.full(len(dx), np.nan)
            for tr, te in folds(dx, prot, 0):
                pl[te] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xx[tr], yx[tr]).predict(Xx[te])
                pr[te] = build_n1("Ridge", DEFAULTS["Ridge"]).fit(Xx[tr], yx[tr]).predict(Xx[te])
            el, er, ct_e = (pl[lmx] - yx[lmx]) ** 2, (pr[lmx] - yx[lmx]) ** 2, cx[lmx]
        rl = float(np.sqrt(np.mean(el)))
        rr = float(np.sqrt(np.mean(er)))
        # Unit-level SE diffs: LightGBM SE - Ridge SE
        du = pd.Series(el - er).groupby(ct_e).sum().values
        pval = exact_signflip_p(du, n_mc=200000, seed=0)
        xh[prot] = {
            "lgbm_rmse": round(rl, 4), "ridge_rmse": round(rr, 4),
            "delta_L_minus_R": round(rl - rr, 4), "U": int(len(du)), "p_signflip": pval,
        }
        print(f"  XJTU exact {prot}: LGB={rl:.2f} Ridge={rr:.2f} diff={rl-rr:+.2f} p={pval:.2e}", flush=True)
    (OUT / "holm_xjtu_exact.json").write_text(json.dumps(xh, indent=2))
    print(f"Task 4 done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# TASK 5: Causal Interventional Remedies (Linear+Res-LGBM & MATR 70-pol tail)
# ---------------------------------------------------------------------------
def task5_interventions():
    t0 = time.time()
    print("\n=== TASK 5: Linear+Residual-LightGBM Hybrid & MATR 70-Policy Tail Remedies ===", flush=True)
    irows = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        d_raw, f1 = load_ds(ds)
        d, f1p = build_f1p(d_raw, f1)
        y = d["SOH_rated"].values.astype(float)
        lm = late_mask(d)
        n0 = CUTOFFS[ds]
        tr_fix, te_fix = (d["cycle"] <= n0).values, (d["cycle"] > n0).values
        for fs_name, cols in (("F1", f1), ("F1+", f1p)):
            X = d[cols].values.astype(float)
            for prot in ("P2", "P3", "PT", "PT-fixed"):
                if prot == "PT":
                    tr, te = np.where(~lm)[0], np.where(lm)[0]
                    pr_r = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X[tr], y[tr]).predict(X[te])
                    pr_l = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr], y[tr]).predict(X[te])
                    pr_h = fit_pred_res_lgbm(X[tr], y[tr], X[te])
                    yt = y[te]
                elif prot == "PT-fixed":
                    tr, te = np.where(tr_fix)[0], np.where(te_fix)[0]
                    pr_r = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X[tr], y[tr]).predict(X[te])
                    pr_l = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr], y[tr]).predict(X[te])
                    pr_h = fit_pred_res_lgbm(X[tr], y[tr], X[te])
                    yt = y[te]
                else:
                    pr_r = np.full(len(d), np.nan)
                    pr_l = np.full(len(d), np.nan)
                    pr_h = np.full(len(d), np.nan)
                    for tr, te in folds(d, prot, 0):
                        pr_r[te] = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X[tr], y[tr]).predict(X[te])
                        pr_l[te] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr], y[tr]).predict(X[te])
                        pr_h[te] = fit_pred_res_lgbm(X[tr], y[tr], X[te])
                    yt = y
                for mname, pr in (("Ridge", pr_r), ("LightGBM", pr_l), ("Ridge+ResLGBM", pr_h)):
                    irows.append({
                        "dataset": ds, "featset": fs_name, "protocol": prot, "model": mname,
                        "rmse": float(np.sqrt(np.mean((pr - yt) ** 2))),
                    })
            sub = [r for r in irows if r["dataset"] == ds and r["featset"] == fs_name]
            print(f"  {ds:4s} {fs_name:3s}: " + " | ".join(f"{r['protocol']}:{r['model'][:3]}={r['rmse']:.2f}" for r in sub if r["protocol"] in ("PT", "PT-fixed")), flush=True)
    pd.DataFrame(irows).to_csv(OUT / "interventions_temporal.csv", index=False)

    # MATR 70-policy LOGO tail remedies
    dm_raw, mf1 = load_ds("matr")
    dm, mf1p = build_f1p(dm_raw, mf1)
    y = dm["SOH_rated"].values.astype(float)
    pol = dm["policy"].values
    upol = sorted(np.unique(pol))
    X1 = dm[mf1].values.astype(float)
    X1p = dm[mf1p].values.astype(float)

    # Baseline Ridge for G_eff comparison
    pr_ridge = np.zeros(len(dm))
    for g in upol:
        te = pol == g
        pr_ridge[te] = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X1[~te], y[~te]).predict(X1[te])

    configs = [
        ("Ridge_F1", X1, "ridge", None),
        ("LGBM_MSE_F1", X1, "mse", None),
        ("LGBM_Huber_F1", X1, "huber", None),
        ("LGBM_L1_F1", X1, "l1", None),
        ("LGBM_InvPolW_F1", X1, "mse", "inv_pol"),
        ("LGBM_MSE_F1+", X1p, "mse", None),
        ("Ridge+ResLGBM_F1", X1, "res", None),
        ("Ridge+ResLGBM_F1+", X1p, "res", None),
    ]
    rrows = []
    for cname, Xm, kind, wmode in configs:
        pr = np.zeros(len(dm))
        for g in upol:
            te = pol == g
            tr = ~te
            sw = None
            if wmode == "inv_pol":
                vc = pd.Series(pol[tr]).value_counts()
                sw = 1.0 / pd.Series(pol[tr]).map(vc).values.astype(float)
                sw = sw * (len(sw) / sw.sum())
            if kind == "ridge":
                pr[te] = pr_ridge[te]
            elif kind == "mse":
                mdl = lgb.LGBMRegressor(num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **DEFAULTS["LightGBM"])
                mdl.fit(Xm[tr], y[tr], sample_weight=sw)
                pr[te] = mdl.predict(Xm[te])
            elif kind == "huber":
                mdl = lgb.LGBMRegressor(objective="huber", alpha=2.0, num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **DEFAULTS["LightGBM"])
                mdl.fit(Xm[tr], y[tr])
                pr[te] = mdl.predict(Xm[te])
            elif kind == "l1":
                mdl = lgb.LGBMRegressor(objective="regression_l1", num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **DEFAULTS["LightGBM"])
                mdl.fit(Xm[tr], y[tr])
                pr[te] = mdl.predict(Xm[te])
            elif kind == "res":
                pr[te] = fit_pred_res_lgbm(Xm[tr], y[tr], Xm[te])
        se_all = (pr - y) ** 2
        se_r = (pr_ridge - y) ** 2
        pol_df = pd.DataFrame({"pol": pol, "se": se_all, "se_r": se_r, "n": 1})
        agg = pol_df.groupby("pol").sum()
        agg["rmse"] = np.sqrt(agg["se"] / agg["n"])
        agg["rmse_r"] = np.sqrt(agg["se_r"] / agg["n"])
        top5_share = 100.0 * agg["se"].sort_values(ascending=False).head(5).sum() / se_all.sum()
        du_se = (agg["se_r"] - agg["se"]).values
        du_rm = (agg["rmse_r"] - agg["rmse"]).values
        geff_se = float((np.sum(np.abs(du_se)) ** 2) / (np.sum(du_se ** 2) + 1e-12)) if kind != "ridge" else np.nan
        geff_rm = float((np.sum(np.abs(du_rm)) ** 2) / (np.sum(du_rm ** 2) + 1e-12)) if kind != "ridge" else np.nan
        wins = int(np.sum(agg["rmse"] < agg["rmse_r"])) if kind != "ridge" else 0
        rrows.append({
            "method": cname,
            "pooled_rmse": float(np.sqrt(se_all.mean())),
            "macro_policy_rmse": float(agg["rmse"].mean()),
            "median_policy_rmse": float(agg["rmse"].median()),
            "top5_se_share_pct": float(top5_share),
            "g_eff_se_vs_ridge": geff_se,
            "g_eff_rmse_vs_ridge": geff_rm,
            "wins_vs_ridge_of_70": wins,
        })
        print(f"  MATR70 {cname:18s}: pool={rrows[-1]['pooled_rmse']:.2f} macro={rrows[-1]['macro_policy_rmse']:.2f} med={rrows[-1]['median_policy_rmse']:.2f} top5={top5_share:.1f}% G_eff={geff_se:.1f} wins={wins}/70", flush=True)
    pd.DataFrame(rrows).to_csv(OUT / "matr_policy_remedies.csv", index=False)
    print(f"Task 5 done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# TASK 6: Matched Split-Conformal + Distance-Normalized + Online/Periodic ACI
# ---------------------------------------------------------------------------
def _split_cal(cells_tr, grp_tr, cal_mode, seed):
    rng = np.random.default_rng(seed)
    n = len(cells_tr)
    if cal_mode == "P0":
        perm = rng.permutation(n)
        cut = int(0.75 * n)
        return perm[:cut], perm[cut:]
    if cal_mode == "P2":
        uc = np.unique(cells_tr).copy()
        rng.shuffle(uc)
        cal_set = set(uc[: max(1, int(0.25 * len(uc)))])
        mask = np.isin(cells_tr, list(cal_set))
        return np.where(~mask)[0], np.where(mask)[0]
    if cal_mode == "P3":
        ug = np.unique(grp_tr).copy()
        if len(ug) < 2:
            return None, None
        rng.shuffle(ug)
        n_cal_g = max(1, int(round(0.25 * len(ug))))
        cal_set = set(ug[:n_cal_g])
        mask = np.isin(grp_tr, list(cal_set))
        return np.where(~mask)[0], np.where(mask)[0]
    raise ValueError(cal_mode)


def _nn_dists(X_ref, X_q, ref_is_self=False):
    imp = SimpleImputer(strategy="median").fit(X_ref)
    sc = StandardScaler().fit(imp.transform(X_ref))
    Xr = sc.transform(imp.transform(X_ref))
    Xq = sc.transform(imp.transform(X_q))
    step = max(1, len(Xr) // 6000)
    Xr_s = Xr[::step]
    nn = NearestNeighbors(n_neighbors=2 if ref_is_self else 1).fit(Xr_s)
    if ref_is_self:
        return nn.kneighbors(Xq)[0][:, 1] if len(Xq) == len(Xr_s) else nn.kneighbors(Xq)[0][:, 0]
    return nn.kneighbors(Xq)[0][:, 0]


def _run_aci_cells(abs_res_init, preds_te, y_te, cells_te, cyc_te, gamma=0.05, k_update=1, alpha=0.10, win=200):
    """Chronological per-cell ACI (Gibbs & Candes 2021) with periodic feedback every k_update cycles."""
    cov_flags = []
    widths = []
    order_all = np.lexsort((cyc_te, cells_te))
    df_tmp = pd.DataFrame({"cell": cells_te[order_all], "err": np.abs(y_te[order_all] - preds_te[order_all])})
    init_pool = np.asarray(abs_res_init, dtype=float)
    for _, grp in df_tmp.groupby("cell", sort=False):
        errs = grp["err"].values
        alpha_t = alpha
        pool = list(init_pool[-win:])
        pending = []
        for t, e in enumerate(errs):
            lvl = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
            if lvl >= 1.0:
                q = float(np.max(pool))
            elif lvl <= 0.0:
                q = 0.0
            else:
                q = float(np.quantile(pool, lvl))
            miss = float(e > q)
            cov_flags.append(1.0 - miss)
            widths.append(2.0 * q)
            pending.append((e, miss))
            if (t + 1) % k_update == 0:
                for pe, pm in pending:
                    alpha_t = float(np.clip(alpha_t + gamma * (alpha - pm), 0.001, 0.999))
                    pool.append(pe)
                if len(pool) > win:
                    pool = pool[-win:]
                pending = []
    return float(100.0 * np.mean(cov_flags)), float(np.mean(widths))


def task6_conformal_v2_and_remedies():
    t0 = time.time()
    print("\n=== TASK 6: Matched Split-Conformal v2 + Distance-Norm + Online/Periodic ACI ===", flush=True)
    alpha = 0.10
    sc_rows = []
    rem_rows = []
    for ds in ("matr", "hust", "xjtu", "tju"):
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        cycles = d["cycle"].values
        grps = d["policy"].values if ds == "matr" else d["grp"].values
        late = late_mask(d)
        n0 = CUTOFFS[ds]
        tr_fix, te_fix = (d["cycle"] <= n0).values, (d["cycle"] > n0).values
        for m in ("Ridge", "LightGBM", "XGBoost"):
            for cal_mode in ("P0", "P2", "P3"):
                for te_prot in ("P0", "P2", "P3", "P3_batch", "PT", "PT-fixed"):
                    if te_prot == "P3_batch" and ds != "matr":
                        continue
                    if te_prot in ("P0", "P2"):
                        sp = list(folds(d, te_prot, 0))
                    elif te_prot == "P3":
                        sp = list(group_kfold_policy(d, 5, 0)) if ds == "matr" else list(folds(d, "P3", 0))
                    elif te_prot == "P3_batch":
                        sp = list(folds(d, "P3", 0))
                    elif te_prot == "PT":
                        sp = [(np.where(~late)[0], np.where(late)[0])]
                    else:
                        sp = [(np.where(tr_fix)[0], np.where(te_fix)[0])]

                    all_hit, all_w, fold_covs = [], [], []
                    # Also collect distance-norm & abstention for cal in (P2,P3) x te in (P2,P3)
                    dn_hit, dn_w, abs_hit, abs_w, abs_keep = [], [], [], [], []
                    for k, (tr, te) in enumerate(sp):
                        n_cal_rep = 3 if te_prot in ("PT", "PT-fixed") else 1
                        for s_rep in range(n_cal_rep):
                            pt, ca = _split_cal(cells[tr], grps[tr], cal_mode, seed=k * 10 + s_rep)
                            if pt is None:
                                continue
                            mdl = build_n1(m, DEFAULTS[m]).fit(X[tr[pt]], y[tr[pt]])
                            res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
                            lvl = min(1.0, np.ceil((len(res_cal) + 1) * (1.0 - alpha)) / len(res_cal))
                            q = float(np.quantile(res_cal, lvl))
                            pr_te = mdl.predict(X[te])
                            res_te = np.abs(y[te] - pr_te)
                            hits = (res_te <= q).astype(float)
                            all_hit.append(hits)
                            all_w.append(np.full(len(te), 2.0 * q))
                            fold_covs.append(float(100.0 * hits.mean()))

                            # Remedies on P2/P3 when cal in (P2,P3)
                            if s_rep == 0 and cal_mode in ("P2", "P3") and te_prot in ("P2", "P3"):
                                d_cal = _nn_dists(X[tr[pt]], X[tr[ca]])
                                d_te = _nn_dists(X[tr[pt]], X[te])
                                # Positive linear scale sigma(d) = max(eps, a + b*d) fit strictly on cal
                                A_mat = np.column_stack([np.ones_like(d_cal), d_cal])
                                coef, *_ = np.linalg.lstsq(A_mat, res_cal, rcond=None)
                                a_c = max(0.05, float(coef[0]))
                                b_c = max(0.0, float(coef[1]))
                                eps = max(0.05, 0.1 * float(np.median(res_cal)))
                                sig_cal = np.maximum(eps, a_c + b_c * d_cal)
                                sig_te = np.maximum(eps, a_c + b_c * d_te)
                                s_cal = res_cal / sig_cal
                                qn = float(np.quantile(s_cal, lvl))
                                dn_hit.append((res_te <= qn * sig_te).astype(float))
                                dn_w.append(2.0 * qn * sig_te)
                                # Far-tercile applicability abstention (threshold from cal 67th pct)
                                thr = float(np.quantile(d_cal, 2.0 / 3.0))
                                kp = d_te <= thr
                                if kp.any():
                                    abs_hit.append((res_te[kp] <= q).astype(float))
                                    abs_w.append(np.full(int(kp.sum()), 2.0 * q))
                                abs_keep.append(float(100.0 * kp.mean()))

                            # Online & Periodic ACI on PT / PT-fixed initialized from P2 cal
                            if s_rep == 0 and cal_mode == "P2" and te_prot in ("PT", "PT-fixed"):
                                for gval, ku in ((0.05, 1), (0.01, 1), (0.05, 25), (0.05, 50)):
                                    ac_c, ac_w = _run_aci_cells(
                                        res_cal, pr_te, y[te], cells[te], cycles[te],
                                        gamma=gval, k_update=ku, alpha=alpha, win=200,
                                    )
                                    rem_rows.append({
                                        "dataset": ds, "model": m, "remedy": f"ACI_g{gval}_k{ku}",
                                        "cal_mode": cal_mode, "test_protocol": te_prot,
                                        "coverage_pct": ac_c, "width": ac_w, "keep_pct": 100.0,
                                    })

                    h_cat = np.concatenate(all_hit)
                    w_cat = np.concatenate(all_w)
                    q25, q75 = np.quantile(fold_covs, [0.25, 0.75])
                    sc_rows.append({
                        "dataset": ds, "model": m, "cal_mode": cal_mode, "test_protocol": te_prot,
                        "coverage_pct": float(100.0 * h_cat.mean()),
                        "width": float(w_cat.mean()),
                        "fold_iqr_lo": float(q25), "fold_iqr_hi": float(q75),
                        "n_rows": int(len(h_cat)),
                    })
                    if dn_hit:
                        hc = np.concatenate(dn_hit)
                        wc = np.concatenate(dn_w)
                        rem_rows.append({
                            "dataset": ds, "model": m, "remedy": "DistNorm",
                            "cal_mode": cal_mode, "test_protocol": te_prot,
                            "coverage_pct": float(100.0 * hc.mean()),
                            "width": float(wc.mean()), "keep_pct": 100.0,
                        })
                    if abs_hit:
                        hc = np.concatenate(abs_hit)
                        wc = np.concatenate(abs_w)
                        rem_rows.append({
                            "dataset": ds, "model": m, "remedy": "AbstainFar",
                            "cal_mode": cal_mode, "test_protocol": te_prot,
                            "coverage_pct": float(100.0 * hc.mean()),
                            "width": float(wc.mean()), "keep_pct": float(np.mean(abs_keep)),
                        })
                if m == "LightGBM":
                    sub = [r for r in sc_rows if r["dataset"] == ds and r["model"] == m and r["cal_mode"] == cal_mode]
                    print(f"  Conf {ds:4s} LGB cal={cal_mode}: " + " | ".join(f"{r['test_protocol']}:{r['coverage_pct']:.1f}%({r['width']:.2f})" for r in sub), flush=True)
    pd.DataFrame(sc_rows).to_csv(OUT / "conformal_v2.csv", index=False)
    pd.DataFrame(rem_rows).to_csv(OUT / "conformal_remedies.csv", index=False)
    for r in rem_rows:
        if r["model"] == "LightGBM" and r["remedy"] in ("DistNorm", "AbstainFar", "ACI_g0.05_k1", "ACI_g0.05_k25"):
            print(f"  Rem  {r['dataset']:4s} LGB {r['remedy']:12s} {r['cal_mode']}->{r['test_protocol']:8s}: cov={r['coverage_pct']:.1f}% w={r['width']:.2f} keep={r['keep_pct']:.0f}%", flush=True)
    print(f"Task 6 done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# TASK 7: True Cross-Laboratory Q4 Transfer
# ---------------------------------------------------------------------------
def task7_cross_lab():
    t0 = time.time()
    print("\n=== TASK 7: Cross-Laboratory Transfer (MATR<->HUST LFP & HUST<->TJU) ===", flush=True)
    m_pkg = pickle.load(open(WF_DIR / "matr.pkl", "rb"))
    h_pkg = pickle.load(open(WF_DIR / "hust.pkl", "rb"))
    f2_sh = [c for c in m_pkg["F2"] if c in h_pkg["F2"]]
    f2p_sh = [c for c in m_pkg["F2+"] if c in h_pkg["F2+"]]
    dm, dh = m_pkg["df"].reset_index(drop=True), h_pkg["df"].reset_index(drop=True)
    dh_t, h_f1 = load_ds("hust")
    dt_t, t_f1 = load_ds("tju")
    assert h_f1 == t_f1

    pairs = [
        ("MATR->HUST", dm, dh, f2_sh, "F2_shared", "LFP->LFP"),
        ("MATR->HUST", dm, dh, f2p_sh, "F2+_shared", "LFP->LFP"),
        ("HUST->MATR", dh, dm, f2_sh, "F2_shared", "LFP->LFP"),
        ("HUST->MATR", dh, dm, f2p_sh, "F2+_shared", "LFP->LFP"),
        ("HUST->TJU", dh_t, dt_t, h_f1, "H_F1", "LFP->NCM/NCA"),
        ("TJU->HUST", dt_t, dh_t, t_f1, "H_F1", "NCM/NCA->LFP"),
    ]
    rows = []
    for pname, dsrc, dtgt, cols, fset, chem in pairs:
        Xs = dsrc[cols].values.astype(float)
        Xt = dtgt[cols].values.astype(float)
        # Standardized feature distance ratio r_lab = med NN(tgt->src) / med NN(src->src)
        imp = SimpleImputer(strategy="median").fit(Xs)
        sc = StandardScaler().fit(imp.transform(Xs))
        Xsr = sc.transform(imp.transform(Xs))
        Xtr = sc.transform(imp.transform(Xt))
        step = max(1, len(Xsr) // 6000)
        nn = NearestNeighbors(n_neighbors=2).fit(Xsr[::step])
        d_ss = float(np.median(nn.kneighbors(Xsr[::step])[0][:, 1]))
        d_ts = float(np.median(nn.kneighbors(Xtr, n_neighbors=1)[0][:, 0]))
        r_lab = d_ts / (d_ss + 1e-12)

        for lbl in ("SOH_rated", "SOH_ref"):
            ys = dsrc[lbl].values.astype(float)
            yt = dtgt[lbl].values.astype(float)
            # Source P2 calibration split for 90% conformal coverage check
            rng = np.random.default_rng(0)
            uc = np.unique(dsrc["cell"].values).copy()
            rng.shuffle(uc)
            cal_m = np.isin(dsrc["cell"].values, uc[: max(1, int(0.25 * len(uc)))])
            pt, ca = np.where(~cal_m)[0], np.where(cal_m)[0]

            for m in ("Ridge", "LightGBM", "XGBoost", "Ridge+ResLGBM"):
                if m == "Ridge+ResLGBM":
                    pr_cal = fit_pred_res_lgbm(Xs[pt], ys[pt], Xs[ca])
                    pr_tgt = fit_pred_res_lgbm(Xs, ys, Xt)
                else:
                    mdl_c = build_n1(m, DEFAULTS[m]).fit(Xs[pt], ys[pt])
                    pr_cal = mdl_c.predict(Xs[ca])
                    pr_tgt = build_n1(m, DEFAULTS[m]).fit(Xs, ys).predict(Xt)
                res_c = np.abs(ys[ca] - pr_cal)
                lvl = min(1.0, np.ceil((len(res_c) + 1) * 0.90) / len(res_c))
                q = float(np.quantile(res_c, lvl))
                cov = float(100.0 * np.mean(np.abs(yt - pr_tgt) <= q))
                rm = float(np.sqrt(np.mean((pr_tgt - yt) ** 2)))
                rows.append({
                    "direction": pname, "chemistry": chem, "featset": fset, "label": lbl,
                    "model": m, "rmse": rm, "r_lab": r_lab, "conf_cov_pct": cov, "conf_width": 2.0 * q,
                })
        sub = [r for r in rows if r["direction"] == pname and r["featset"] == fset and r["label"] == "SOH_rated"]
        print(f"  {pname:10s} {fset:10s} r_lab={r_lab:5.2f} | " + " | ".join(f"{r['model'][:4]}={r['rmse']:.2f}({r['conf_cov_pct']:.0f}%)" for r in sub), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cross_lab_transfer.csv", index=False)
    print(f"Task 7 done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4", "5", "6", "7"}
    if "3" in which:
        task3_mechanistic_update()
    if "7" in which:
        task7_cross_lab()
    if "5" in which:
        task5_interventions()
    if "2" in which:
        task2_strict_nested_dqv()
    if "6" in which:
        task6_conformal_v2_and_remedies()
    if "1" in which:
        task1_harmonized_pr()
    if "4" in which:
        task4_zero_dash_and_exact_holm()
    print(f"\nALL ROUND-2 TABULAR TASKS ({sorted(which)}) FINISHED IN {time.time()-t_all:.1f}s", flush=True)
