"""Revision 32 P1-7: All-5-Fold Retraining Bootstrap, LOGO Influence, MATR Policy Influence Curve,
Non-HUST Cross-Laboratory Transfer, and Target-Domain Calibration Recovery Curve.
"""
from __future__ import annotations

import math
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import (
    CUTOFFS, DATASETS_4, NR, OUT, WF_DIR,
    boot_dominance_draws, build_model, cell_folds, load_ds,
)

B_TR = 200
ALPHA = 0.10


# --- 1. ALL-5-FOLD RETRAINING BOOTSTRAP (LightGBM, p_late=5%) ---
def _retrain_chunk(args: tuple[str, list[int]]) -> list[tuple[float, float, float, float, float]]:
    ds, b_list = args
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    n0 = CUTOFFS[ds]
    tr_fix, te_fix = cycles <= n0, cycles > n0
    cfold = cell_folds(d, seed=100)
    cell_e = {c: np.where((cells == c) & tr_fix)[0] for c in np.unique(cells)}
    cell_l = {c: np.where((cells == c) & te_fix)[0] for c in np.unique(cells)}
    fold_tr_cells = [np.asarray(sorted(np.unique(cells[cfold != k]), key=str), dtype=object) for k in range(5)]
    fold_te_idx = [np.where((cfold == k) & te_fix)[0] for k in range(5)]
    out = []
    ds_off = {"matr": 1, "hust": 2, "xjtu": 3, "tju": 4}[ds]
    for b in b_list:
        rng = np.random.default_rng(320000 + b * 19 + ds_off)
        se_F, se_E, se_P, n_tot = 0.0, 0.0, 0.0, 0
        # Also resample test cells WITH replacement per replicate to combine train-cell + test-cell + alloc uncertainty!
        for k in range(5):
            te_idx_raw = fold_te_idx[k]
            if len(te_idx_raw) == 0:
                continue
            tc_k = fold_tr_cells[k]
            sampled_tr = rng.choice(tc_k, size=len(tc_k), replace=True)
            ep = [cell_e[c] for c in sampled_tr if len(cell_e[c]) > 0]
            lp = [cell_l[c] for c in sampled_tr if len(cell_l[c]) > 0]
            if not ep or not lp:
                continue
            ie, il = np.concatenate(ep), np.concatenate(lp)
            ifl = np.concatenate([ie, il])
            ne = len(ie)
            nl = min(len(il), max(1, int(round(0.05 * ne))))
            ip = np.concatenate([rng.choice(ie, ne - nl, replace=False), rng.choice(il, nl, replace=False)])
            # Resample test cells inside fold k
            te_u = np.asarray(sorted(np.unique(cells[te_idx_raw]), key=str), dtype=object)
            te_by_c = {c: np.where((cfold == k) & te_fix & (cells == c))[0] for c in te_u}
            sampled_te = rng.choice(te_u, size=len(te_u), replace=True)
            te_idx = np.concatenate([te_by_c[c] for c in sampled_te])
            yt = y[te_idx]
            Xt = X[te_idx]
            pf = build_model("LightGBM", 1).fit(X[ifl], y[ifl]).predict(Xt)
            pe = build_model("LightGBM", 1).fit(X[ie], y[ie]).predict(Xt)
            pp = build_model("LightGBM", 1).fit(X[ip], y[ip]).predict(Xt)
            se_F += float(np.sum((pf - yt) ** 2))
            se_E += float(np.sum((pe - yt) ** 2))
            se_P += float(np.sum((pp - yt) ** 2))
            n_tot += len(te_idx)
        if n_tot == 0:
            continue
        rF = math.sqrt(se_F / n_tot)
        rE = math.sqrt(se_E / n_tot)
        rP = math.sqrt(se_P / n_tot)
        d_abs = rE - rP
        denom = rE - rF
        rec = 100.0 * d_abs / denom if denom > 1e-6 else np.nan
        out.append((rF, rE, rP, d_abs, rec))
    return out


def run_retrain_all5folds(btr: int = B_TR, nw: int = 6) -> pd.DataFrame:
    print(f"=== P1-7.1: All-5-Fold Retraining Bootstrap (B_tr={btr}, train+test cell + alloc) ===", flush=True)
    rows = []
    for ds in DATASETS_4:
        t0 = time.time()
        chunks = [list(range(i, btr, nw)) for i in range(nw)]
        chunks = [c for c in chunks if c]
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            parts = list(ex.map(_retrain_chunk, [(ds, c) for c in chunks]))
        arr = np.asarray([x for p in parts for x in p], dtype=float)
        valid_rec = np.isfinite(arr[:, 4])
        n_inv = int((~valid_rec).sum())
        d_abs = arr[:, 3]
        rec_v = arr[valid_rec, 4]
        row = {
            "dataset": ds, "N0": CUTOFFS[ds], "model": "LightGBM", "p_late": 0.05,
            "scope": "all_5_folds_train_test_alloc", "B_tr": len(arr),
            "invalid_denom_count": n_inv, "valid_rec_count": int(valid_rec.sum()),
            "abs_gain_med_pp": float(np.median(d_abs)),
            "abs_gain_mean_pp": float(np.mean(d_abs)),
            "abs_gain_ci_lo_pp": float(np.percentile(d_abs, 2.5)),
            "abs_gain_ci_hi_pp": float(np.percentile(d_abs, 97.5)),
            "rmse_FN_med": float(np.median(arr[:, 0])),
            "rmse_En_med": float(np.median(arr[:, 1])),
            "rmse_p05_med": float(np.median(arr[:, 2])),
            "rec_med_pct": float(np.median(rec_v)),
            "rec_ci_lo_pct": float(np.percentile(rec_v, 2.5)),
            "rec_ci_hi_pct": float(np.percentile(rec_v, 97.5)),
            "elapsed_s": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"  [{ds:4s}] abs={row['abs_gain_med_pp']:.2f} [{row['abs_gain_ci_lo_pp']:.2f},{row['abs_gain_ci_hi_pp']:.2f}] pp | "
              f"rec={row['rec_med_pct']:.1f} [{row['rec_ci_lo_pct']:.1f},{row['rec_ci_hi_pct']:.1f}]% | inv={n_inv}/{row['B_tr']} ({row['elapsed_s']:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "retrain_bootstrap_all5folds_r32.csv", index=False)
    return df


# --- 2. LEAVE-ONE-GROUP-OUT INFLUENCE (XJTU batches, MATR batches, TJU conditions) & MATR POLICY CURVE ---
def run_logo_influence() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== P1-7.2: Leave-One-Group-Out Influence & MATR Policy Influence Curve ===", flush=True)
    rows = []
    for ds, gcol in (("xjtu", "batch"), ("matr", "batch"), ("tju", "grp")):
        d, feats = load_ds(ds)
        n0 = CUTOFFS[ds]
        for g in sorted(d[gcol].unique(), key=str):
            sub = d[d[gcol] != g].reset_index(drop=True)
            X = sub[feats].values.astype(float)
            y = sub["SOH_rated"].values.astype(float)
            cycles = sub["cycle"].values.astype(float)
            tr_m, te_m = cycles <= n0, cycles > n0
            if tr_m.sum() < 100 or te_m.sum() < 100:
                continue
            cfold = cell_folds(sub, seed=100)
            for m in ("Ridge", "LightGBM"):
                p2 = np.full(len(sub), np.nan)
                pt = np.full(len(sub), np.nan)
                pt[te_m] = build_model(m, 1).fit(X[tr_m], y[tr_m]).predict(X[te_m])
                for k in range(5):
                    tc = cfold == k
                    mt = tc & te_m
                    if mt.sum() == 0:
                        continue
                    p2[mt] = build_model(m, 1).fit(X[~tc], y[~tc]).predict(X[mt])
                r_p2 = math.sqrt(float(np.mean((p2[te_m] - y[te_m]) ** 2)))
                r_pt = math.sqrt(float(np.mean((pt[te_m] - y[te_m]) ** 2)))
                rows.append({
                    "dataset": ds, "group_col": gcol, "dropped_group": str(g),
                    "n_cells_rem": int(sub["cell"].nunique()), "N0": n0, "model": m,
                    "rmse_P2": r_p2, "rmse_PTfixed": r_pt,
                    "pt_gt_p2": bool(r_pt > r_p2), "ratio_PT_P2": r_pt / max(r_p2, 1e-12),
                })
    df_logo = pd.DataFrame(rows)
    df_logo.to_csv(OUT / "logo_influence_r32.csv", index=False)
    for ds in ("xjtu", "matr", "tju"):
        sub = df_logo[df_logo.dataset == ds]
        print(f"  [{ds:4s}] LOGO drops={len(sub)//2} groups | PT>P2: {int(sub.pt_gt_p2.sum())}/{len(sub)} | "
              f"LGBM ratio [{sub[sub.model=='LightGBM'].ratio_PT_P2.min():.2f}, {sub[sub.model=='LightGBM'].ratio_PT_P2.max():.2f}]", flush=True)

    # MATR 70-policy leave-one-policy-out + sequential top-k removal influence curve
    aut = pd.read_csv(NR / "matr_policy_autopsy.csv")
    # Compute weighted pooled RMSE and balanced/macro RMSE after dropping top-k policies ranked by |se_LGBM - se_Ridge|
    aut["abs_se_diff"] = (aut["se_LightGBM"] - aut["se_Ridge"]).abs()
    aut_s = aut.sort_values("abs_se_diff", ascending=False).reset_index(drop=True)
    inf_rows = []
    # Leave-one-out for top 10 influential policies
    for i in range(10):
        rem = aut_s.drop(index=i)
        n_tot = rem["n_rows"].sum()
        p_lgb = math.sqrt(rem["se_LightGBM"].sum() / n_tot)
        p_rdg = math.sqrt(rem["se_Ridge"].sum() / n_tot)
        b_lgb = math.sqrt((rem["se_LightGBM"] / rem["n_rows"]).mean())
        b_rdg = math.sqrt((rem["se_Ridge"] / rem["n_rows"]).mean())
        m_lgb = float(rem["rmse_LightGBM"].mean())
        m_rdg = float(rem["rmse_Ridge"].mean())
        inf_rows.append({
            "mode": "leave_one_out", "k_or_rank": i + 1, "policy": aut_s.loc[i, "policy"],
            "n_policies_rem": len(rem),
            "pooled_L_minus_R": p_lgb - p_rdg, "balanced_L_minus_R": b_lgb - b_rdg, "macro_L_minus_R": m_lgb - m_rdg,
            "pooled_winner": "Ridge" if p_rdg < p_lgb else "LightGBM",
            "macro_winner": "Ridge" if m_rdg < m_lgb else "LightGBM",
        })
    # Sequential top-k removal k = 0..10
    for k in range(11):
        rem = aut_s.iloc[k:]
        n_tot = rem["n_rows"].sum()
        p_lgb = math.sqrt(rem["se_LightGBM"].sum() / n_tot)
        p_rdg = math.sqrt(rem["se_Ridge"].sum() / n_tot)
        b_lgb = math.sqrt((rem["se_LightGBM"] / rem["n_rows"]).mean())
        b_rdg = math.sqrt((rem["se_Ridge"] / rem["n_rows"]).mean())
        m_lgb = float(rem["rmse_LightGBM"].mean())
        m_rdg = float(rem["rmse_Ridge"].mean())
        inf_rows.append({
            "mode": "sequential_drop_top_k", "k_or_rank": k, "policy": "none" if k == 0 else aut_s.loc[k - 1, "policy"],
            "n_policies_rem": len(rem),
            "pooled_L_minus_R": p_lgb - p_rdg, "balanced_L_minus_R": b_lgb - b_rdg, "macro_L_minus_R": m_lgb - m_rdg,
            "pooled_winner": "Ridge" if p_rdg < p_lgb else "LightGBM",
            "macro_winner": "Ridge" if m_rdg < m_lgb else "LightGBM",
        })
    df_inf = pd.DataFrame(inf_rows)
    df_inf.to_csv(OUT / "matr_policy_influence_curve_r32.csv", index=False)
    print("  MATR sequential top-k removal (k=0..3):", flush=True)
    print(df_inf[df_inf["mode"] == "sequential_drop_top_k"][["k_or_rank", "policy", "pooled_L_minus_R", "balanced_L_minus_R", "macro_L_minus_R", "pooled_winner"]].head(5).to_string(index=False))
    return df_logo, df_inf


# --- 3. NON-HUST CROSS-LAB TRANSFER & TARGET CALIBRATION RECOVERY CURVE ---
def _cell_early_norm(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    d = df.sort_values(["cell", "cycle"]).reset_index(drop=True).copy()
    d["_rk"] = d.groupby("cell").cumcount()
    ref = d[d["_rk"] < 5].groupby("cell")[cols].median()
    out = pd.DataFrame(index=d.index)
    for c in cols:
        rv = ref.loc[d["cell"].values, c].values.astype(float)
        raw = d[c].values.astype(float)
        denom = np.where(np.abs(rv) > 1e-6, rv, np.nan)
        out[f"rel_{c}"] = np.clip(raw / denom, 0.0, 20.0)
    return out


def _build_aligned_pair(pair_name: str):
    """Return physically aligned, same-endpoint, dimensionless harmonized features for transfer pairs."""
    if pair_name in ("XJTU->TJU", "TJU->XJTU"):
        dx, _ = load_ds("xjtu")
        dt, _ = load_ds("tju")
        dx = dx.copy(); dt = dt.copy()
        dx["t_cc_s"] = dx["f_t_cc"].values * 60.0
        dx["t_cv_s"] = dx["f_t_cv"].values * 60.0
        dx["t_ratio_c"] = dx["t_cc_s"] / np.maximum(1.0, dx["t_cv_s"])
        dt["t_cc_s"] = dt["t_cc"].values
        dt["t_cv_s"] = np.maximum(0.0, dt["t_cccv"].values - dt["t_cc"].values)
        dt["t_ratio_c"] = dt["t_cc_s"] / np.maximum(1.0, dt["t_cv_s"])
        cols = ["t_cc_s", "t_cv_s", "t_ratio_c"]
        if pair_name == "XJTU->TJU":
            return dx, dt, cols, _cell_early_norm(dx, cols), _cell_early_norm(dt, cols), "NCM->NCM/NCA"
        return dt, dx, cols, _cell_early_norm(dt, cols), _cell_early_norm(dx, cols), "NCM/NCA->NCM"
    if pair_name in ("MATR->XJTU", "XJTU->MATR"):
        # Strictly charge-only shared curve features: w_v1..w_v6 (voltage at shared charge fractions)
        mp = pickle.load((WF_DIR / "matr.pkl").open("rb"))["df"].reset_index(drop=True)
        xp = pickle.load((WF_DIR / "xjtu.pkl").open("rb"))["df"].reset_index(drop=True)
        # Use dimensionless early-normalized voltage-curve ratios (removes LFP ~3.4V vs NCM ~3.8V offset!)
        cols = ["w_v1", "w_v2", "w_v3", "w_v4", "w_v5", "w_v6"]
        if pair_name == "MATR->XJTU":
            return mp, xp, cols, _cell_early_norm(mp, cols), _cell_early_norm(xp, cols), "LFP->NCM"
        return xp, mp, cols, _cell_early_norm(xp, cols), _cell_early_norm(mp, cols), "NCM->LFP"
    if pair_name in ("SNL->TJU", "TJU->SNL"):
        ds_snl, h_f1 = load_ds("snl")
        dt, _ = load_ds("tju")
        cols = ["t_cc", "t_cccv", "t_ratio", "v_cc_start", "i_cccv_mean"]
        if pair_name == "SNL->TJU":
            return ds_snl, dt, cols, _cell_early_norm(ds_snl, cols), _cell_early_norm(dt, cols), "Multi->NCM/NCA"
        return dt, ds_snl, cols, _cell_early_norm(dt, cols), _cell_early_norm(ds_snl, cols), "NCM/NCA->Multi"
    if pair_name in ("MATR->HUST", "HUST->MATR"):
        mp = pickle.load((WF_DIR / "matr.pkl").open("rb"))["df"].reset_index(drop=True)
        hp = pickle.load((WF_DIR / "hust.pkl").open("rb"))["df"].reset_index(drop=True)
        cols = ["w_v1", "w_v2", "w_v3", "w_v4", "w_v5"]
        if pair_name == "MATR->HUST":
            return mp, hp, cols, _cell_early_norm(mp, cols), _cell_early_norm(hp, cols), "LFP->LFP"
        return hp, mp, cols, _cell_early_norm(hp, cols), _cell_early_norm(mp, cols), "LFP->LFP"
    raise ValueError(pair_name)


def run_crosslab_and_cal_curve() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== P1-7.3: Non-HUST Cross-Lab Transfer & Target Calibration Recovery Curve ===", flush=True)
    pairs = ["XJTU->TJU", "TJU->XJTU", "MATR->XJTU", "XJTU->MATR"]
    if (WF_DIR / "snl_summary.csv.gz").exists():
        pairs.extend(["SNL->TJU", "TJU->SNL"])
    xl_rows = []
    cal_rows = []

    for pname in pairs:
        ds_s, ds_t, raw_cols, Xsd, Xtd, chem = _build_aligned_pair(pname)
        ys = ds_s["SOH_rated"].values.astype(float)
        yt = ds_t["SOH_rated"].values.astype(float)
        cs = ds_s["cell"].values
        ct = ds_t["cell"].values
        for cfg_name, Xs_df, Xt_df in (("Original_Aligned", ds_s[raw_cols], ds_t[raw_cols]), ("Dimless_Harmonized", Xsd, Xtd)):
            imp = SimpleImputer(strategy="median").fit(Xs_df.values.astype(float))
            Xsi = imp.transform(Xs_df.values.astype(float))
            Xti = imp.transform(Xt_df.values.astype(float))
            sc = StandardScaler().fit(Xsi)
            Xsr = sc.transform(Xsi)
            Xtr = sc.transform(Xti)
            step = max(1, len(Xsr) // 5000)
            nn = NearestNeighbors(n_neighbors=2).fit(Xsr[::step])
            r_lab = float(np.median(nn.kneighbors(Xtr, n_neighbors=1)[0][:, 0]) / (np.median(nn.kneighbors(Xsr[::step])[0][:, 1]) + 1e-12))

            rng = np.random.default_rng(0)
            uc = np.asarray(sorted(np.unique(cs), key=str), dtype=object).copy()
            rng.shuffle(uc)
            cal_m = np.isin(cs, uc[: max(1, int(0.25 * len(uc)))])
            pt, ca = np.where(~cal_m)[0], np.where(cal_m)[0]

            for m in ("Ridge", "LightGBM"):
                pr_c = build_model(m, 1).fit(Xsr[pt], ys[pt]).predict(Xsr[ca])
                pr_t = build_model(m, 1).fit(Xsr, ys).predict(Xtr)
                res_c = np.abs(ys[ca] - pr_c)
                lvl = min(1.0, math.ceil((len(res_c) + 1) * (1.0 - ALPHA)) / len(res_c))
                q_src = float(np.quantile(res_c, lvl))
                err_t = np.abs(yt - pr_t)
                hits = (err_t <= q_src).astype(float)
                cell_cov = pd.DataFrame({"c": ct, "h": hits}).groupby("c")["h"].mean().values * 100.0
                rmse = math.sqrt(float(np.mean((pr_t - yt) ** 2)))
                xl_rows.append({
                    "direction": pname, "chemistry": chem, "config": cfg_name, "model": m,
                    "n_features": len(raw_cols), "r_lab": round(r_lab, 2), "rmse": round(rmse, 3),
                    "cov_pooled_90": round(float(100.0 * hits.mean()), 2),
                    "cov_macro_cell_90": round(float(np.mean(cell_cov)), 2),
                    "cov_p10_cell_90": round(float(np.percentile(cell_cov, 10)), 2),
                    "conf_width": round(2.0 * q_src, 3),
                })

    # Target-domain calibration recovery curve m in {0, 1, 2, 5, 10, 20} for LightGBM (Dimless_Harmonized)
    cal_pairs = ["XJTU->TJU", "TJU->XJTU", "MATR->HUST", "HUST->MATR"]
    for pname in cal_pairs:
        ds_s, ds_t, raw_cols, Xsd, Xtd, chem = _build_aligned_pair(pname)
        ys = ds_s["SOH_rated"].values.astype(float)
        yt = ds_t["SOH_rated"].values.astype(float)
        cs = ds_s["cell"].values
        ct = ds_t["cell"].values
        imp = SimpleImputer(strategy="median").fit(Xsd.values.astype(float))
        sc = StandardScaler().fit(imp.transform(Xsd.values.astype(float)))
        Xsr = sc.transform(imp.transform(Xsd.values.astype(float)))
        Xtr = sc.transform(imp.transform(Xtd.values.astype(float)))
        # Source model & source conformal quantile
        rng0 = np.random.default_rng(0)
        uc_s = np.asarray(sorted(np.unique(cs), key=str), dtype=object).copy()
        rng0.shuffle(uc_s)
        cal_ms = np.isin(cs, uc_s[: max(1, int(0.25 * len(uc_s)))])
        pr_cs = build_model("LightGBM", 1).fit(Xsr[~cal_ms], ys[~cal_ms]).predict(Xsr[cal_ms])
        res_cs = np.abs(ys[cal_ms] - pr_cs)
        q_src = float(np.quantile(res_cs, min(1.0, math.ceil((len(res_cs) + 1) * 0.90) / len(res_cs))))
        pr_t = build_model("LightGBM", 1).fit(Xsr, ys).predict(Xtr)
        err_t = np.abs(yt - pr_t)
        u_tgt = np.asarray(sorted(np.unique(ct), key=str), dtype=object)

        for m_cal in (0, 1, 2, 5, 10, 20):
            if m_cal >= len(u_tgt) - 5:
                continue
            n_draws = 1 if m_cal == 0 else 50
            cov_p, cov_m, cov_p10, wid_l, is_l = [], [], [], [], []
            h2l_cov_p, h2l_cov_m, h2l_wid, cmax_traj = [], [], [], []
            for s in range(n_draws):
                rng = np.random.default_rng(9100 + s * 13 + m_cal)
                perm = u_tgt.copy()
                rng.shuffle(perm)
                if m_cal == 0:
                    te_m = np.ones(len(ds_t), dtype=bool)
                    q_row = q_src
                else:
                    c_cal = perm[:m_cal]
                    c_te = perm[m_cal:]
                    cm = np.isin(ct, c_cal)
                    te_m = np.isin(ct, c_te)
                    rc = err_t[cm]
                    # Row-level empirical pooled split-conformal quantile on target calibration rows
                    q_row = float(np.quantile(rc, min(1.0, math.ceil((len(rc) + 1) * 0.90) / len(rc))))
                    # Exact cell-level finite-sample conformal (feasible when m_cal >= 9 at alpha=0.10)
                    if m_cal >= 9:
                        df_cm = pd.DataFrame({"c": ct[cm], "r": rc})
                        nc_map = df_cm.groupby("c")["r"].transform("count").values.astype(float)
                        w_cell = 1.0 / (m_cal * nc_map)
                        ord_i = np.argsort(rc, kind="mergesort")
                        cw = np.cumsum(w_cell[ord_i])
                        tau_h = (m_cal + 1) * (1.0 - ALPHA) / m_cal
                        q_h2l = float(rc[ord_i[np.searchsorted(cw, tau_h, side="left")]]) if tau_h <= 1.0 else float(np.max(rc))
                        et_h = err_t[te_m]
                        ht_h = (et_h <= q_h2l).astype(float)
                        cc_h = pd.DataFrame({"c": ct[te_m], "h": ht_h}).groupby("c")["h"].mean().values * 100.0
                        h2l_cov_p.append(100.0 * float(ht_h.mean()))
                        h2l_cov_m.append(float(np.mean(cc_h)))
                        h2l_wid.append(2.0 * q_h2l)
                        c_max_cal = df_cm.groupby("c")["r"].max().values
                        tau_cm = math.ceil((m_cal + 1) * (1.0 - ALPHA)) / m_cal
                        q_cm = float(np.quantile(c_max_cal, min(1.0, tau_cm)))
                        c_max_te = pd.DataFrame({"c": ct[te_m], "r": et_h}).groupby("c")["r"].max().values
                        cmax_traj.append(100.0 * float(np.mean(c_max_te <= q_cm)))
                et = err_t[te_m]
                ht = (et <= q_row).astype(float)
                w = 2.0 * q_row
                isc = w + (2.0 / ALPHA) * np.maximum(0.0, et - q_row)
                cc = pd.DataFrame({"c": ct[te_m], "h": ht}).groupby("c")["h"].mean().values * 100.0
                cov_p.append(100.0 * float(ht.mean()))
                cov_m.append(float(np.mean(cc)))
                cov_p10.append(float(np.percentile(cc, 10)))
                wid_l.append(w)
                is_l.append(float(np.mean(isc)))
            cal_rows.append({
                "direction": pname, "chemistry": chem, "m_target_cal_cells": m_cal,
                "cell_level_finite_quantile_feasible": bool(m_cal >= 9),
                "cov_pooled_med": float(np.median(cov_p)),
                "cov_pooled_mean": float(np.mean(cov_p)),
                "cov_pooled_sd": float(np.std(cov_p, ddof=1)) if n_draws > 1 else 0.0,
                "cov_pooled_q025": float(np.percentile(cov_p, 2.5)),
                "cov_pooled_q975": float(np.percentile(cov_p, 97.5)),
                "cov_macro_med": float(np.median(cov_m)),
                "cov_p10_med": float(np.median(cov_p10)),
                "width_med": float(np.median(wid_l)),
                "width_q025": float(np.percentile(wid_l, 2.5)),
                "width_q975": float(np.percentile(wid_l, 97.5)),
                "interval_score_med": float(np.median(is_l)),
                "is_q025": float(np.percentile(is_l, 2.5)),
                "is_q975": float(np.percentile(is_l, 97.5)),
                "hier2l_cov_pooled_med": float(np.median(h2l_cov_p)) if h2l_cov_p else np.nan,
                "hier2l_cov_macro_med": float(np.median(h2l_cov_m)) if h2l_cov_m else np.nan,
                "hier2l_width_med": float(np.median(h2l_wid)) if h2l_wid else np.nan,
                "cellmax_traj_cov_med": float(np.median(cmax_traj)) if cmax_traj else np.nan,
                "n_draws": n_draws,
            })

    df_xl = pd.DataFrame(xl_rows)
    df_cc = pd.DataFrame(cal_rows)
    df_xl.to_csv(OUT / "crosslab_nonhust_r32.csv", index=False)
    df_cc.to_csv(OUT / "crosslab_target_cal_curve_r32.csv", index=False)
    print("\n--- Non-HUST Cross-Lab Transfer (LightGBM, Dimless_Harmonized) ---")
    print(df_xl[(df_xl.model == "LightGBM") & (df_xl.config == "Dimless_Harmonized")][["direction", "chemistry", "r_lab", "rmse", "cov_pooled_90", "cov_macro_cell_90", "cov_p10_cell_90", "conf_width"]].to_string(index=False))
    print("\n--- Target Calibration Recovery Curve ---")
    print(df_cc[["direction", "m_target_cal_cells", "cov_pooled_med", "cov_macro_med", "cov_p10_med", "width_med", "interval_score_med"]].head(16).to_string(index=False))
    return df_xl, df_cc


def main() -> None:
    t0 = time.time()
    if "--cal-only" not in sys.argv:
        run_retrain_all5folds(btr=B_TR, nw=6)
        run_logo_influence()
    run_crosslab_and_cal_curve()
    print(f"\nP1-7 COMPLETE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
