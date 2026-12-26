"""Fast reproducible tabular experiments for comments #12, #13, #15 (exp1 canonical_f1_f3.csv already done).
Uses n_jobs=1 throughout to avoid Windows OpenMP/loky stall.
"""
from __future__ import annotations
import os

import pickle
import re
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRATCH = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
RES = (SCRATCH / "repo_cache/results") if (SCRATCH / "repo_cache/results").exists() else (Path(__file__).resolve().parents[1] / "results")
OUT = (SCRATCH / "new_results") if os.environ.get("SOH_WORK_ROOT") else (Path(__file__).resolve().parents[1] / "results")
# OUT created lazily inside main() when writing outputs
M_F1 = ["IR", "Tavg", "Tmin", "Tmax", "chargetime"]
H_F1 = ["t_cc", "t_cccv", "t_ratio", "v_cc_start", "v_cc_end", "v_cccv_start", "i_cccv_mean"]

DEFAULTS = {
    "Ridge": {"alpha": 1.0},
    "LightGBM": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    "XGBoost": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    "RandomForest": {"max_depth": 10, "min_samples_leaf": 5},
}
RIDGE_GRID = [{"alpha": a} for a in (0.01, 0.1, 1, 10, 100, 1000)]
LGBM_GRID = [{"max_depth": md, "n_estimators": ne, "learning_rate": 0.08} for md in (3, 6) for ne in (100, 250)]

WF_GRIDS = {
    "matr": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]) * 1.1,
    "hust": np.array([0.1, 0.2, 0.3, 0.4, 0.5]) * 1.1,
    "xjtu": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) * 2.0,
}


def add_labels(d: pd.DataFrame, nominal: float) -> pd.DataFrame:
    d = d.copy()
    ref = d[d["cycle"].between(2, 6)].groupby("cell")["QD"].median().rename("QD_ref")
    d = d.join(ref, on="cell").dropna(subset=["QD_ref"])
    d["SOH_rated"] = 100 * d["QD"] / nominal
    d["SOH_ref"] = 100 * d["QD"] / d["QD_ref"]
    d["rank_in_cell"] = d.groupby("cell")["cycle"].rank(method="first") - 1
    d["n_in_cell"] = d.groupby("cell")["cycle"].transform("count")
    return d.reset_index(drop=True)


def load_ds(name: str):
    if name == "matr":
        d = pd.read_csv(RES / "step4/matr_summary_clean.csv.gz")
        d["grp"] = d["batch"]
        return d, list(M_F1)
    if name == "hust":
        h = pd.read_csv(RES / "hust_summary.csv.gz")
        h = h[(h["QD"] > 0.3) & (h["QD"] < 1.5) & (h["cycle"] >= 1)].copy()
        h["t_ratio"] = h["t_ratio"].where(h["t_ratio"] < 20)
        d = add_labels(h, nominal=1.1)
        d["grp"] = d["batch"]
        return d, list(H_F1)
    if name == "xjtu":
        d = pd.read_csv(RES / "xjtu_features.csv.gz")
        d["f_ratio"] = d["f_ratio"].where(d["f_ratio"] < 20)
        d["grp"] = d["batch"]
        return d, [c for c in d.columns if c.startswith("f_")]
    if name == "tju":
        h = pd.read_csv(RES / "tju_summary.csv.gz")
        h["t_ratio"] = h["t_ratio"].where(h["t_ratio"] < 20)
        d = add_labels(h, nominal=1.0)
        nom = d[d["cycle"].between(2, 6)].groupby(["ctype", "cell"])["QD"].median().groupby("ctype").median()
        d["SOH_rated"] = 100 * d["QD"] / d["ctype"].map(nom)
        d = d[d["SOH_ref"].between(55, 105)].reset_index(drop=True)
        d["grp"] = d["ctype"] + "|" + d["cond"]
        return d, list(H_F1)
    raise ValueError(name)


def build(name: str, p: dict):
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "LightGBM":
        return lgb.LGBMRegressor(num_leaves=31, random_state=42, verbose=-1, n_jobs=1, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(random_state=42, verbosity=0, n_jobs=1, **p)
    if name == "RandomForest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=60, max_samples=0.3, random_state=42, n_jobs=6, **p),
        )
    raise ValueError(name)


def folds(d: pd.DataFrame, protocol: str, rep: int):
    idx = np.arange(len(d))
    if protocol == "P0":
        yield from KFold(5, shuffle=True, random_state=rep).split(idx)
    elif protocol == "P2":
        rng = np.random.default_rng(rep)
        u = np.asarray(d["cell"].unique(), dtype=object).copy()
        rng.shuffle(u)
        f = d["cell"].map({c: i % 5 for i, c in enumerate(u)}).values
        for k in range(5):
            yield idx[f != k], idx[f == k]
    elif protocol == "P3":
        g = d["grp"].values
        for k in sorted(np.unique(g)):
            yield idx[g != k], idx[g == k]


def inner_select_tab(name: str, X: np.ndarray, y: np.ndarray, cells: np.ndarray, protocol: str, seed: int = 0):
    sub = np.arange(seed % 3, len(X), 3)
    X_s, y_s, c_s = X[sub], y[sub], np.asarray(cells[sub], dtype=object)
    if protocol == "P0":
        perm = np.random.default_rng(seed).permutation(len(X_s))
        cut = int(0.8 * len(perm))
        splits = [(perm[:cut], perm[cut:])]
    elif protocol == "PT":
        tr_idx, va_idx = [], []
        df_tmp = pd.DataFrame({"c": c_s, "pos": np.arange(len(X_s))})
        for _, grp in df_tmp.groupby("c"):
            p = grp["pos"].values
            k = max(1, int(0.75 * len(p)))
            tr_idx.append(p[:k])
            va_idx.append(p[k:])
        splits = [(np.concatenate(tr_idx), np.concatenate(va_idx))]
    else:
        u = np.unique(c_s).copy()
        np.random.default_rng(seed).shuffle(u)
        m = np.isin(c_s, list(set(u[: max(1, int(0.25 * len(u)))])))
        splits = [(np.where(~m)[0], np.where(m)[0])]

    grid = RIDGE_GRID if name == "Ridge" else LGBM_GRID
    best, best_s = None, np.inf
    for p in grid:
        sse, n = 0.0, 0
        for tr, te in splits:
            if len(te) == 0 or len(tr) == 0:
                continue
            pr = build(name, p).fit(X_s[tr], y_s[tr]).predict(X_s[te])
            sse += float(np.sum((pr - y_s[te]) ** 2))
            n += len(te)
        if n > 0 and sse / n < best_s:
            best, best_s = p, sse / n
    return best if best is not None else DEFAULTS[name]


def exp2_fixed_cycle_temporal():
    t0 = time.time()
    print("\n=== EXP 2: Causal Fixed-Cycle-Count Temporal Cutoffs (Comment #12) ===", flush=True)
    cutoffs = {
        "matr": [200, 350, 500],
        "hust": [400, 700, 1000],
        "xjtu": [100, 150, 200],
        "tju": [80, 150, 250],
    }
    models = ["Ridge", "LightGBM", "XGBoost", "RandomForest"]
    rows, fact_rows = [], []
    for ds, n0_list in cutoffs.items():
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)

        # Precompute P2 predictions ONCE per (dataset, model)
        p_p2_all = {}
        u = np.asarray(d["cell"].unique(), dtype=object).copy()
        np.random.default_rng(100).shuffle(u)
        fold = d["cell"].map({c: i % 5 for i, c in enumerate(u)}).values
        for m in models:
            pred_full = np.full(len(d), np.nan)
            for k in range(5):
                ftr, fte = (fold != k), (fold == k)
                pred_full[fte] = build(m, DEFAULTS[m]).fit(X[ftr], y[ftr]).predict(X[fte])
            p_p2_all[m] = pred_full

        for idx_n, n0 in enumerate(n0_list):
            tr = (d["cycle"] <= n0).values
            te = (d["cycle"] > n0).values
            tr_cells = int(d.loc[tr, "cell"].nunique())
            te_cells = int(d.loc[te, "cell"].nunique())
            min_soh_tr = float(y[tr].min())
            below_pct = float(100.0 * np.mean(y[te] < min_soh_tr))
            for m in models:
                p_fix = build(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                rmse_fix = float(np.sqrt(np.mean((p_fix - y[te]) ** 2)))
                rmse_p2_same = float(np.sqrt(np.mean((p_p2_all[m][te] - y[te]) ** 2)))
                rows.append({
                    "dataset": ds, "N0": n0, "is_mid": (idx_n == 1),
                    "tr_rows": int(tr.sum()), "te_rows": int(te.sum()),
                    "tr_cells": tr_cells, "te_cells": te_cells,
                    "mean_soh_tr": float(y[tr].mean()), "mean_soh_te": float(y[te].mean()),
                    "below_train_range_pct": below_pct,
                    "model": m, "rmse_PT_fixed": rmse_fix, "rmse_P2_same_rows": rmse_p2_same,
                })
                print(f"  {ds:4s} N0={n0:4d} (te_c={te_cells:3d}, below={below_pct:4.1f}%) {m:12s}: PT_fix={rmse_fix:.2f} vs P2_same={rmse_p2_same:.2f}", flush=True)

            if idx_n == 1:
                for m in ("Ridge", "LightGBM"):
                    rmse_B_list, rmse_C_list = [], []
                    for rep in range(2):
                        uc = np.asarray(d["cell"].unique(), dtype=object).copy()
                        np.random.default_rng(200 + rep).shuffle(uc)
                        cfold = d["cell"].map({c: i % 5 for i, c in enumerate(uc)}).values
                        pred_B, pred_C = np.full(len(d), np.nan), np.full(len(d), np.nan)
                        for k in range(5):
                            te_c = cfold == k
                            mask_te = te_c & te
                            if mask_te.sum() == 0:
                                continue
                            tr_B = (~te_c) & tr
                            pred_B[mask_te] = build(m, DEFAULTS[m]).fit(X[tr_B], y[tr_B]).predict(X[mask_te])
                            tr_C = (~te_c) | (te_c & tr)
                            pred_C[mask_te] = build(m, DEFAULTS[m]).fit(X[tr_C], y[tr_C]).predict(X[mask_te])
                        rmse_B_list.append(float(np.sqrt(np.mean((pred_B[te] - y[te]) ** 2))))
                        rmse_C_list.append(float(np.sqrt(np.mean((pred_C[te] - y[te]) ** 2))))
                    ref_row = [r_ for r_ in rows if r_["dataset"] == ds and r_["N0"] == n0 and r_["model"] == m][0]
                    fact_rows.append({
                        "dataset": ds, "N0": n0, "model": m,
                        "A_full_newcell": ref_row["rmse_P2_same_rows"],
                        "B_trunc_newcell": float(np.mean(rmse_B_list)),
                        "C_full_plus_early": float(np.mean(rmse_C_list)),
                        "D_PT_fixed": ref_row["rmse_PT_fixed"],
                    })
        pd.DataFrame(rows).to_csv(OUT / "fixed_cycle_temporal.csv", index=False)
        pd.DataFrame(fact_rows).to_csv(OUT / "fixed_cycle_factorial.csv", index=False)
    print(f"EXP 2 done in {time.time()-t0:.1f}s\n", pd.DataFrame(fact_rows).round(2).to_string(index=False), flush=True)


def exp3_block_split_multi():
    t0 = time.time()
    print("\n=== EXP 3: Block-Split Sweep on MATR and XJTU (Comment #13) ===", flush=True)
    r8 = pd.read_csv(RES / "step8/rank_rmse.csv")
    specs = [
        ("matr", [1, 5, 10, 25, 50, 100, 200], 3),
        ("xjtu", [1, 2, 5, 10, 20, 40], 5),
    ]
    rows = []
    for ds, blocks, n_rep in specs:
        d, feats = load_ds(ds)
        d = d.sort_values(["cell", "cycle"]).reset_index(drop=True)
        d["seq"] = d.groupby("cell").cumcount()
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        for m in ("LightGBM", "XGBoost", "Ridge"):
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
                        pred[te_i] = build(m, DEFAULTS[m]).fit(X[tr_i], y[tr_i]).predict(X[te_i])
                    rs.append(float(np.sqrt(np.mean((pred - y) ** 2))))
                rows.append({
                    "dataset": ds, "model": m, "block": b,
                    "rmse_mean": float(np.mean(rs)), "rmse_sd": float(np.std(rs)),
                    "p2_ref": p2_ref,
                })
                print(f"  {ds:4s} {m:8s} b={b:3d}: {np.mean(rs):.3f} +- {np.std(rs):.3f} (P2={p2_ref:.3f})", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "block_split_multi.csv", index=False)
    print(f"EXP 3 done in {time.time()-t0:.1f}s", flush=True)


def extract_dqv_frame(ds: str):
    d, f1_feats = load_ds(ds)
    w = pd.read_csv(RES / f"{ds}_waveform.csv.gz")
    if ds == "matr":
        best = None
        for off in (0, 1):
            m = d[["cell", "cycle", "QD"]].merge(w.assign(cycle=w["idx"] + off)[["cell", "cycle", "qd_wave"]], on=["cell", "cycle"])
            err = float(np.nanmedian(np.abs(m["QD"] - m["qd_wave"])))
            if best is None or err < best[0]:
                best = (err, off)
        w = w.assign(cycle=w["idx"] + best[1])
    wv = [c for c in w.columns if c.startswith("w_v")]
    out = d.merge(w[["cell", "cycle"] + wv], on=["cell", "cycle"], how="inner")
    out = out[out[wv].isna().mean(axis=1) <= 0.5].sort_values(["cell", "cycle"]).reset_index(drop=True)

    q_grid = WF_GRIDS[ds]
    V_mat = out[wv].values.astype(float)
    out["_rk"] = out.groupby("cell").cumcount()
    ref_df = out[out["_rk"] < 5].groupby("cell")[wv].median()
    V_ref_rows = ref_df.loc[out["cell"].values].values.astype(float)

    n = len(out)
    dqv_mean = np.full(n, np.nan)
    dqv_std = np.full(n, np.nan)
    dqv_logvar = np.full(n, np.nan)
    dqv_min = np.full(n, np.nan)
    dqv_range = np.full(n, np.nan)
    dv_mat = V_mat - V_ref_rows
    ic_slopes = np.full((n, len(q_grid) - 1), np.nan)

    for i in range(n):
        v_cur, v_ref = V_mat[i], V_ref_rows[i]
        mask = np.isfinite(v_cur) & np.isfinite(v_ref)
        if mask.sum() < 3:
            continue
        vc, qc = v_cur[mask], q_grid[mask]
        vr, qr = v_ref[mask], q_grid[mask]
        oc = np.argsort(vc); vc, qc = vc[oc], qc[oc]
        kc = np.r_[True, np.diff(vc) > 1e-5]; vc, qc = vc[kc], qc[kc]
        or_ = np.argsort(vr); vr, qr = vr[or_], qr[or_]
        kr = np.r_[True, np.diff(vr) > 1e-5]; vr, qr = vr[kr], qr[kr]
        if len(vc) >= 2 and len(vr) >= 2:
            v_lo, v_hi = max(vc[0], vr[0]), min(vc[-1], vr[-1])
            if v_hi > v_lo + 1e-3:
                vg = np.linspace(v_lo, v_hi, 25)
                dq = np.interp(vg, vc, qc) - np.interp(vg, vr, qr)
                dqv_mean[i] = float(np.mean(dq))
                dqv_std[i] = float(np.std(dq))
                dqv_logvar[i] = float(np.log10(np.var(dq) + 1e-8))
                dqv_min[i] = float(np.min(dq))
                dqv_range[i] = float(np.max(dq) - np.min(dq))
        dv_step = np.maximum(np.diff(v_cur), 1e-4)
        ic_slopes[i] = np.diff(q_grid) / dv_step

    dqv_cols = ["dqv_mean", "dqv_std", "dqv_logvar", "dqv_min", "dqv_range"]
    out["dqv_mean"], out["dqv_std"], out["dqv_logvar"], out["dqv_min"], out["dqv_range"] = dqv_mean, dqv_std, dqv_logvar, dqv_min, dqv_range
    dv_cols = [f"dv_{k+1}" for k in range(len(wv))]
    for k, col in enumerate(dv_cols):
        out[col] = dv_mat[:, k]
    ic_cols = [f"ic_{k+1}" for k in range(len(wv) - 1)]
    for k, col in enumerate(ic_cols):
        out[col] = ic_slopes[:, k]
    return out, f1_feats, wv, (f1_feats + wv + dqv_cols + dv_cols + ic_cols)


def exp4_dqv_tabular():
    t0 = time.time()
    print("\n=== EXP 4a: Early-Referenced Charging Delta-Q(V) Features (F1 vs F2 vs F2+, Comment #15) ===", flush=True)
    wf_dir = OUT / "wf_frames"
    wf_dir.mkdir(exist_ok=True)
    rows = []
    for ds in ("matr", "hust", "xjtu"):
        df, f1_cols, f2_cols, f2p_cols = extract_dqv_frame(ds)
        with open(wf_dir / f"{ds}.pkl", "wb") as f:
            pickle.dump({"df": df, "F1": f1_cols, "F2": f2_cols, "F2+": f2p_cols}, f)
        rk = df.groupby("cell")["cycle"].rank(method="first").values
        nc = df.groupby("cell")["cycle"].transform("size").values
        late = rk > np.floor(0.6 * nc)
        y = df["SOH_rated"].values.astype(float)
        cells = df["cell"].values
        print(f"  {ds}: cells={df.cell.nunique()}, rows={len(df)}, late={late.sum()}, F1={len(f1_cols)}, F2={len(f2_cols)}, F2+={len(f2p_cols)}", flush=True)

        for fs_name, fs_cols in (("F1", f1_cols), ("F2", f2_cols), ("F2+", f2p_cols)):
            X = df[fs_cols].values.astype(float)
            for m, regime in (("Ridge", "tuned"), ("LightGBM", "default"), ("LightGBM", "tuned")):
                for prot in ("P0", "P2", "P3", "PT"):
                    if prot == "PT":
                        tr, te = np.where(~late)[0], np.where(late)[0]
                        hp = inner_select_tab(m, X[tr], y[tr], cells[tr], "PT", 0) if regime == "tuned" else DEFAULTS[m]
                        pr = build(m, hp).fit(X[tr], y[tr]).predict(X[te])
                        rmse_all, rmse_late = np.nan, float(np.sqrt(np.mean((pr - y[te]) ** 2)))
                    else:
                        pred = np.full(len(df), np.nan)
                        hp = None
                        for f_i, (tr, te) in enumerate(folds(df, prot, 0)):
                            if regime == "tuned" and f_i == 0:
                                hp = inner_select_tab(m, X[tr], y[tr], cells[tr], prot, 0)
                            elif regime == "default":
                                hp = DEFAULTS[m]
                            pred[te] = build(m, hp).fit(X[tr], y[tr]).predict(X[te])
                        rmse_all = float(np.sqrt(np.mean((pred - y) ** 2)))
                        rmse_late = float(np.sqrt(np.mean((pred[late] - y[late]) ** 2)))
                    rows.append({
                        "dataset": ds, "featset": fs_name, "model": m, "regime": regime,
                        "protocol": prot, "rmse_all": rmse_all, "rmse_late40": rmse_late,
                    })
                    print(f"    {ds:4s} {fs_name:3s} {m:8s} ({regime:7s}) {prot}: late40={rmse_late:.2f}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "dqv_tabular.csv", index=False)
    print(f"EXP 4a done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    exp2_fixed_cycle_temporal()
    exp3_block_split_multi()
    exp4_dqv_tabular()
    print(f"\nAll remaining tabular experiments finished cleanly in {time.time()-t0:.1f}s", flush=True)
