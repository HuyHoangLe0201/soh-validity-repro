"""Fast exact causal availability sensitivity check for F1+ and F2+ (cycles _rk >= 4).

Compares strictly causal _rk >= 4 (5th recorded cycle onward, once the 5-cycle
reference median exists) against the already-archived full-row tables:
  1. MATR P3-Policy-LOGO (70 folds), F1 and F1+ (Ridge & LightGBM, n_jobs=8).
     Note: all_rows reference numbers are read verbatim from
     matr_3regime_ranking_summary.csv, matr_3regime_balanced_rmse.csv, and
     matr_policy_remedies.csv.
  2. Cross-laboratory HUST->MATR and MATR->HUST (F2 vs F2+, SOH_rated, LightGBM,
     source-P2 conformal seed 0, incl. 2x2 width swap), compared against
     crosslab_2x2_crosscal.csv.
"""
from __future__ import annotations
import os

import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT_DIR = SC / "new_results" / "major_rev_r13"
# OUT_DIR created lazily inside main() when writing outputs
WF_DIR = SC / "new_results" / "wf_frames"

sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src") if (Path(__file__).resolve().parent.parent / "src").exists() else str(SC / "repo_cache/src"))

from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import late_mask
from run_q1_round2_tabular import build_f1p


def fit_pred_ridge(X_tr, y_tr, X_te):
    mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(**DEFAULTS["Ridge"]))
    return mdl.fit(X_tr, y_tr).predict(X_te)


def fit_pred_lgbm(X_tr, y_tr, X_te, n_jobs=8):
    mdl = lgb.LGBMRegressor(num_leaves=31, random_state=42, verbose=-1, n_jobs=n_jobs, **DEFAULTS["LightGBM"])
    return mdl.fit(X_tr, y_tr).predict(X_te)


def eval_matr_70pol(df: pd.DataFrame, cols: list[str], feat: str, scope: str) -> dict:
    t0 = time.time()
    y = df["SOH_rated"].values.astype(float)
    pol = df["policy"].values
    upol = sorted(np.unique(pol))
    X = df[cols].values.astype(float)
    pr_r = np.zeros(len(df))
    pr_l = np.zeros(len(df))
    for i, g in enumerate(upol, 1):
        te = pol == g
        tr = ~te
        pr_r[te] = fit_pred_ridge(X[tr], y[tr], X[te])
        pr_l[te] = fit_pred_lgbm(X[tr], y[tr], X[te])
        if i % 20 == 0:
            print(f"    [{feat}] fold {i}/70 ({time.time()-t0:.1f}s)", flush=True)
    dfp = pd.DataFrame({"p": pol, "se_l": (pr_l - y) ** 2, "se_r": (pr_r - y) ** 2})
    g_mean = dfp.groupby("p")[["se_l", "se_r"]].mean()
    pm = g_mean.pow(0.5)
    pool_l = float(np.sqrt(dfp["se_l"].mean()))
    pool_r = float(np.sqrt(dfp["se_r"].mean()))
    bal_l = float(np.sqrt(g_mean["se_l"].mean()))
    bal_r = float(np.sqrt(g_mean["se_r"].mean()))
    mac_l = float(pm["se_l"].mean())
    mac_r = float(pm["se_r"].mean())
    wins = int((pm["se_l"] < pm["se_r"]).sum())
    top5_l = float(100.0 * dfp.groupby("p")["se_l"].sum().sort_values(ascending=False).head(5).sum() / dfp["se_l"].sum())
    top5_r = float(100.0 * dfp.groupby("p")["se_r"].sum().sort_values(ascending=False).head(5).sum() / dfp["se_r"].sum())
    print(f"  DONE {scope} {feat} ({time.time()-t0:.1f}s): Pool L/R={pool_l:.3f}/{pool_r:.3f} Bal L/R={bal_l:.3f}/{bal_r:.3f} Mac L/R={mac_l:.3f}/{mac_r:.3f} Wins={wins}/70", flush=True)
    return {
        "task": "MATR_P3_Policy_LOGO",
        "scope": scope,
        "featset": feat,
        "n_rows_eval": int(len(df)),
        "lgbm_pooled_rmse": round(pool_l, 4),
        "ridge_pooled_rmse": round(pool_r, 4),
        "lgbm_balanced_rmse": round(bal_l, 4),
        "ridge_balanced_rmse": round(bal_r, 4),
        "lgbm_macro_rmse": round(mac_l, 4),
        "ridge_macro_rmse": round(mac_r, 4),
        "lgbm_wins_70": wins,
        "top5_se_lgbm_pct": round(top5_l, 2),
        "top5_se_ridge_pct": round(top5_r, 2),
    }


def eval_crosslab_pair(direction: str, dsrc: pd.DataFrame, dtgt: pd.DataFrame, f2_cols: list[str], f2p_cols: list[str], scope: str) -> list[dict]:
    ys = dsrc["SOH_rated"].values.astype(float)
    yt = dtgt["SOH_rated"].values.astype(float)
    cells_t = dtgt["cell"].values

    rng = np.random.default_rng(0)
    uc = np.unique(dsrc["cell"].values).copy()
    rng.shuffle(uc)
    cal_m = np.isin(dsrc["cell"].values, uc[: max(1, int(0.25 * len(uc)))])
    pt, ca = np.where(~cal_m)[0], np.where(cal_m)[0]

    preds = {}
    quants = {}
    for fname, cols in (("F2", f2_cols), ("F2+", f2p_cols)):
        Xs = dsrc[cols].values.astype(float)
        Xt = dtgt[cols].values.astype(float)
        mdl_c = lgb.LGBMRegressor(num_leaves=31, random_state=42, verbose=-1, n_jobs=8, **DEFAULTS["LightGBM"]).fit(Xs[pt], ys[pt])
        res_c = np.abs(ys[ca] - mdl_c.predict(Xs[ca]))
        lvl = min(1.0, np.ceil((len(res_c) + 1) * 0.90) / len(res_c))
        quants[fname] = float(np.quantile(res_c, lvl))
        preds[fname] = fit_pred_lgbm(Xs, ys, Xt)

    rows = []
    for p_name in ("F2", "F2+"):
        for q_name in ("F2", "F2+"):
            pr = preds[p_name]
            q = quants[q_name]
            err = np.abs(yt - pr)
            rm = float(np.sqrt(np.mean((pr - yt) ** 2)))
            hits = (err <= q).astype(float)
            cov_pool = float(100.0 * hits.mean())
            df_c = pd.DataFrame({"cell": cells_t, "hit": hits})
            cell_cov = df_c.groupby("cell")["hit"].mean() * 100.0
            rows.append({
                "task": f"CrossLab_{direction}",
                "scope": scope,
                "featset": f"pred={p_name}|q={q_name}",
                "n_rows_eval": int(len(yt)),
                "lgbm_pooled_rmse": round(rm, 4),
                "conf_width": round(2.0 * q, 4),
                "cov_pooled_90": round(cov_pool, 2),
                "cov_macro_cell_90": round(float(cell_cov.mean()), 2),
                "cov_p10_cell_90": round(float(np.percentile(cell_cov.values, 10)), 2),
            })
            print(f"  {direction:10s} {scope:8s} pred={p_name:3s}|q={q_name:3s}: RMSE={rm:.3f} W={2*q:.2f} Pool={cov_pool:.2f}% Mac={cell_cov.mean():.2f}% P10={np.percentile(cell_cov.values,10):.2f}%", flush=True)
    return rows


def main():
    rows = []
    # Verify late-40% min(_rk) >= 4 across all 4 datasets
    print("=== 0. Late-40% min(_rk) Causal Verification ===", flush=True)
    for ds_name in ("matr", "hust", "xjtu", "tju"):
        dd, _ = load_ds(ds_name)
        dd = dd.sort_values(["cell", "cycle"]).reset_index(drop=True)
        dd["_rk"] = dd.groupby("cell").cumcount()
        lm = late_mask(dd)
        mrk = int(dd["_rk"].values[lm].min())
        assert mrk >= 4, f"{ds_name} late-40% has _rk < 4: {mrk}"
        print(f"  {ds_name.upper():4s}: total={len(dd):,}, _rk<4={(dd['_rk']<4).sum()} ({100*(dd['_rk']<4).mean():.2f}%), late40 min(_rk)={mrk}", flush=True)

    # 1. MATR P3-Policy-LOGO strictly on _rk >= 4 (F1 and F1+)
    print("\n=== 1. MATR P3-Policy-LOGO: Strictly Causal _rk >= 4 (n=114,148) ===", flush=True)
    dm_raw, mf1 = load_ds("matr")
    dm_full, mf1p = build_f1p(dm_raw, mf1)
    dm_el = dm_full[dm_full["_rk"] >= 4].reset_index(drop=True)
    rows.append(eval_matr_70pol(dm_el, mf1, "F1", "rk_ge_4"))
    rows.append(eval_matr_70pol(dm_el, mf1p, "F1+", "rk_ge_4"))

    # Print comparison vs canonical all-rows (from matr_3regime_ranking_summary.csv & matr_policy_remedies.csv)
    m3 = pd.read_csv(SC / "new_results/major_rev_r2/matr_3regime_ranking_summary.csv").set_index("evaluation_domain")
    mb = pd.read_csv(SC / "new_results/major_rev_r11/matr_3regime_balanced_rmse.csv").set_index("evaluation_domain")
    print("  [REF all_rows F1 ]", dict(m3.loc["All cycles, F1"]), "bal=", dict(mb.loc["All cycles, F1"]))
    print("  [REF all_rows F1+]", dict(m3.loc["All cycles, F1+"]), "bal=", dict(mb.loc["All cycles, F1+"]))

    # 2. Cross-lab HUST<->MATR strictly on _rk >= 4
    print("\n=== 2. Cross-Lab HUST<->MATR (F2 vs F2+, SOH_rated, LightGBM): _rk >= 4 ===", flush=True)
    m_pkg = pickle.load(open(WF_DIR / "matr.pkl", "rb"))
    h_pkg = pickle.load(open(WF_DIR / "hust.pkl", "rb"))
    f2_sh = [c for c in m_pkg["F2"] if c in h_pkg["F2"]]
    f2p_sh = [c for c in m_pkg["F2+"] if c in h_pkg["F2+"]]
    dm_w = m_pkg["df"].sort_values(["cell", "cycle"]).reset_index(drop=True)
    dh_w = h_pkg["df"].sort_values(["cell", "cycle"]).reset_index(drop=True)
    dm_w["_rk"] = dm_w.groupby("cell").cumcount()
    dh_w["_rk"] = dh_w.groupby("cell").cumcount()
    dm_we = dm_w[dm_w["_rk"] >= 4].reset_index(drop=True)
    dh_we = dh_w[dh_w["_rk"] >= 4].reset_index(drop=True)

    rows.extend(eval_crosslab_pair("HUST->MATR", dh_we, dm_we, f2_sh, f2p_sh, "rk_ge_4"))
    rows.extend(eval_crosslab_pair("MATR->HUST", dm_we, dh_we, f2_sh, f2p_sh, "rk_ge_4"))

    out_csv = OUT_DIR / "f1p_f2p_causal_rankge4_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
