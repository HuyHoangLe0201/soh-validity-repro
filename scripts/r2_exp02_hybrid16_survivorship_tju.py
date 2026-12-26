"""Round-2 Experiment 2: Mechanisms & Data Provenance
1. hybrid_16regimes_matched_sat.csv
   Full 4 datasets x {PT, PT_fixed} x {F1, F1+} = 16 regimes with MATCHED-FEATURE S_sat,
   Ridge, LightGBM, Hybrid (Ridge+ResLGBM), gain vs LGBM, gain vs Ridge, gain vs best single.

2. survivorship_common_support_audit.csv
   Retrospective matched-cohort check across MATR, TJU, XJTU, HUST reporting ALL 4 biases
   (b_PT, b_InB, b_Match, b_Ctrl), ALL 4 RMSEs, delta_match = R_Ctrl - R_Match,
   exact cell/row counts per cohort (S/M/L), ESS, w_max, pre/post imbalance (L1, max_abs),
   and out_of_support_test_pct.

3. xjtu_q0_and_tju_qnom_audit.csv
   - XJTU Q_{0,i} first-5-recorded-cycle audit + 31-cell subset Ridge F1+ collinearity across alpha
   - TJU Q_nom & 55-105% outlier-filter sensitivity (global median, train-fold-only median,
     manufacturer nominal NCA=3.5/NCM=3.5/NCMNCA=2.5, unfiltered 59,222 rows).
"""
from __future__ import annotations
import os

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
RES = SC / "repo_cache" / "results"
OUT = SC / "new_results" / "major_rev_r2"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, H_F1, add_labels, folds, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS, build_f1p, fit_pred_res_lgbm

DATASETS = ("matr", "hust", "xjtu", "tju")


def run_hybrid_16regimes():
    t0 = time.time()
    print("=== 2A. FULL 16-REGIME HYBRID vs RIDGE & MATCHED-FEATURE S_sat ===", flush=True)
    rows = []
    for ds in DATASETS:
        d_raw, f1 = load_ds(ds)
        d, f1p = build_f1p(d_raw, f1)
        y = d["SOH_rated"].values.astype(float)
        late = late_mask(d)
        n0 = CUTOFFS[ds]
        for prot, tr_m, te_m in (
            ("PT", ~late, late),
            ("PT_fixed", (d["cycle"] <= n0).values, (d["cycle"] > n0).values),
        ):
            y_tr, y_te = y[tr_m], y[te_m]
            ymin_tr = float(y_tr.min())
            below_pct = float(100.0 * np.mean(y_te < ymin_tr))
            r_out_min = float(np.sqrt(np.mean(np.maximum(0.0, ymin_tr - y_te) ** 2)))
            for fset, cols in (("F1", f1), ("F1+", f1p)):
                X = d[cols].values.astype(float)
                X_tr, X_te = X[tr_m], X[te_m]
                p_r = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X_tr, y_tr).predict(X_te)
                p_l = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X_tr, y_tr).predict(X_te)
                p_h = fit_pred_res_lgbm(X_tr, y_tr, X_te)

                r_r = float(np.sqrt(np.mean((p_r - y_te) ** 2)))
                r_l = float(np.sqrt(np.mean((p_l - y_te) ** 2)))
                r_h = float(np.sqrt(np.mean((p_h - y_te) ** 2)))
                yhat_min = float(np.min(p_l))
                r_sat_e = float(np.sqrt(np.mean(np.maximum(0.0, yhat_min - y_te) ** 2)))
                s_sat_pct = float(100.0 * (r_sat_e ** 2) / max(1e-12, r_l ** 2))
                best_single = min(r_r, r_l)
                rows.append({
                    "dataset": ds, "protocol": prot, "featset": fset,
                    "n_train": int(tr_m.sum()), "n_test": int(te_m.sum()),
                    "below_train_range_pct": round(below_pct, 2),
                    "R_out_min": round(r_out_min, 4),
                    "yhat_min_lgbm": round(yhat_min, 3),
                    "R_sat_E_matched": round(r_sat_e, 4),
                    "S_sat_matched_pct": round(s_sat_pct, 2),
                    "rmse_Ridge": round(r_r, 4),
                    "rmse_LightGBM": round(r_l, 4),
                    "rmse_Hybrid": round(r_h, 4),
                    "best_single_model": "Ridge" if r_r <= r_l else "LightGBM",
                    "best_single_rmse": round(best_single, 4),
                    "gain_vs_LGBM": round(r_l / max(1e-12, r_h), 3),
                    "gain_vs_Ridge": round(r_r / max(1e-12, r_h), 3),
                    "gain_vs_best_single": round(best_single / max(1e-12, r_h), 3),
                    "rel_improv_vs_best_single_pct": round(100.0 * (best_single - r_h) / max(1e-12, best_single), 2),
                })
                print(
                    f"  {ds:4s} {prot:8s} {fset:3s}: S_sat={s_sat_pct:5.1f}% | R={r_r:5.2f} L={r_l:5.2f} H={r_h:5.2f} | "
                    f"vsL={r_l/r_h:5.2f}x vsBest={best_single/r_h:4.2f}x ({100*(best_single-r_h)/best_single:+5.1f}%)",
                    flush=True,
                )
    assert len(rows) == 16
    pd.DataFrame(rows).to_csv(OUT / "hybrid_16regimes_matched_sat.csv", index=False)
    print(f"Step 2A done in {time.time()-t0:.1f}s\n", flush=True)


def run_survivorship_common_support():
    t0 = time.time()
    print("=== 2B. SURVIVORSHIP MATCHED-COHORT COMMON-SUPPORT & BIAS AUDIT ===", flush=True)
    rows = []
    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        late = late_mask(d)
        early = ~late
        life = d.groupby("cell")["cycle"].transform("size")
        cell_life = d.groupby("cell")["cycle"].size()
        q1, q2 = cell_life.quantile([1.0 / 3.0, 2.0 / 3.0]).values
        terc = np.where(life <= q1, 0, np.where(life <= q2, 1, 2))  # 0=S, 1=M, 2=L

        lo_band = max(float(np.percentile(y[early], 5)), float(np.percentile(y[late], 5)))
        hi_band = min(float(np.percentile(y[early], 95)), float(np.percentile(y[late], 95)))
        bands = []
        if lo_band < hi_band:
            bands.append(("common_p5_p95", lo_band, hi_band))
        else:
            lo_mm = max(float(y[early].min()), float(y[late].min()))
            hi_mm = min(float(y[early].max()), float(y[late].max()))
            if lo_mm < hi_mm:
                bands.append(("common_min_max_overlap", lo_mm, hi_mm))
        if ((y[early] >= 85) & (y[early] <= 92)).sum() > 200 and ((y[late] >= 85) & (y[late] <= 92)).sum() > 200:
            bands.append(("fixed_85_92", 85.0, 92.0))

        for bname, blo, bhi in bands:
            tr_in = early & (y >= blo) & (y <= bhi)
            te_in = late & (y >= blo) & (y <= bhi)
            if te_in.sum() < 100 or tr_in.sum() < 100:
                continue
            edges = np.linspace(blo, bhi + 1e-9, 6)
            y_bin = np.clip(np.digitize(y, edges) - 1, 0, 4)
            if ds == "tju":
                stratum = np.array([f"{y_bin[i]}_{terc[i]}_{d['ctype'].values[i]}" for i in range(len(d))])
            else:
                stratum = np.array([f"{y_bin[i]}_{terc[i]}" for i in range(len(d))])

            # Exact cell and row counts per S/M/L tercile inside band
            e_row_cnt = [int((tr_in & (terc == t)).sum()) for t in (0, 1, 2)]
            l_row_cnt = [int((te_in & (terc == t)).sum()) for t in (0, 1, 2)]
            e_cell_cnt = [int(pd.Series(cells[tr_in & (terc == t)]).nunique()) for t in (0, 1, 2)]
            l_cell_cnt = [int(pd.Series(cells[te_in & (terc == t)]).nunique()) for t in (0, 1, 2)]
            e_share = [r / max(1, sum(e_row_cnt)) for r in e_row_cnt]
            l_share = [r / max(1, sum(l_row_cnt)) for r in l_row_cnt]

            # Stratum distributions INSIDE band (correct common-support comparison)
            s_tr_in = pd.Series(stratum[tr_in]).value_counts(normalize=True)
            s_te_in = pd.Series(stratum[te_in]).value_counts(normalize=True)
            all_st = sorted(set(s_tr_in.index) | set(s_te_in.index))
            # Out-of-support test share: late in-band rows whose stratum has 0 early in-band rows
            tr_support_set = set(s_tr_in.index)
            oos_te_mask = ~pd.Series(stratum[te_in]).isin(tr_support_set).values
            oos_te_pct = float(100.0 * oos_te_mask.mean())

            idx_tr_all = np.where(early)[0]
            idx_tr_in = np.where(tr_in)[0]
            idx_te_in = np.where(te_in)[0]

            # Consistent weights using in-band distributions (clipped at 10)
            # Also keep track of exp04-style weights for exact continuity check
            w_in = np.array([min(10.0, s_te_in.get(st, 0.0) / max(1e-9, s_tr_in.get(st, 1e-9))) for st in stratum[idx_tr_in]])
            pos_m = w_in > 0
            idx_tr_m = idx_tr_in[pos_m]
            w_m = w_in[pos_m]
            w_m = w_m * (len(w_m) / w_m.sum())
            ess = float((w_m.sum() ** 2) / np.sum(w_m ** 2))
            w_max = float(np.max(w_m))

            # Pre- and post-reweighting stratum imbalance vs target late in-band distribution
            s_post = pd.Series(w_m).groupby(stratum[idx_tr_m]).sum()
            s_post = s_post / s_post.sum()
            l1_pre = float(sum(abs(s_te_in.get(st, 0.0) - s_tr_in.get(st, 0.0)) for st in all_st))
            max_pre = float(max(abs(s_te_in.get(st, 0.0) - s_tr_in.get(st, 0.0)) for st in all_st))
            l1_post = float(sum(abs(s_te_in.get(st, 0.0) - s_post.get(st, 0.0)) for st in all_st))
            max_post = float(max(abs(s_te_in.get(st, 0.0) - s_post.get(st, 0.0)) for st in all_st))

            for m in ("Ridge", "LightGBM"):
                def fit_eval(tri, w=None):
                    mdl = build_n1(m, DEFAULTS[m])
                    if w is None:
                        mdl.fit(X[tri], y[tri])
                    elif m == "Ridge":
                        mdl.fit(X[tri], y[tri], ridge__sample_weight=w)
                    else:
                        mdl.fit(X[tri], y[tri], sample_weight=w)
                    e = mdl.predict(X[idx_te_in]) - y[idx_te_in]
                    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(e))

                r_pt, b_pt = fit_eval(idx_tr_all)
                r_inb, b_inb = fit_eval(idx_tr_in)
                r_mat, b_mat = fit_eval(idx_tr_m, w_m)
                n_draw = max(50, min(len(idx_tr_in), int(round(ess))))
                rc_l, bc_l = [], []
                for s in range(10):
                    pick = np.random.default_rng(900 + s).choice(idx_tr_in, size=n_draw, replace=False)
                    rc, bc = fit_eval(pick)
                    rc_l.append(rc); bc_l.append(bc)
                r_ctl, b_ctl = float(np.mean(rc_l)), float(np.mean(bc_l))

                rows.append({
                    "dataset": ds, "band": bname, "soh_lo": round(blo, 2), "soh_hi": round(bhi, 2),
                    "model": m,
                    "early_cells_S_M_L": "/".join(str(x) for x in e_cell_cnt),
                    "late_cells_S_M_L": "/".join(str(x) for x in l_cell_cnt),
                    "early_rows_S_M_L": "/".join(str(x) for x in e_row_cnt),
                    "late_rows_S_M_L": "/".join(str(x) for x in l_row_cnt),
                    "early_share_S_M_L": "/".join(f"{x:.2f}" for x in e_share),
                    "late_share_S_M_L": "/".join(f"{x:.2f}" for x in l_share),
                    "n_tr_in_band": len(idx_tr_in), "n_te_in_band": len(idx_te_in),
                    "n_pos_weight_rows": len(idx_tr_m),
                    "ess_post": round(ess, 1), "w_max": round(w_max, 2),
                    "out_of_support_test_pct": round(oos_te_pct, 2),
                    "imbal_L1_pre": round(l1_pre, 3), "imbal_L1_post": round(l1_post, 3),
                    "imbal_max_pre": round(max_pre, 3), "imbal_max_post": round(max_post, 3),
                    "R_PT": round(r_pt, 4), "b_PT": round(b_pt, 4),
                    "R_InB": round(r_inb, 4), "b_InB": round(b_inb, 4),
                    "R_Match": round(r_mat, 4), "b_Match": round(b_mat, 4),
                    "R_Ctrl": round(r_ctl, 4), "b_Ctrl": round(b_ctl, 4),
                    "delta_match_Ctrl_minus_Match": round(r_ctl - r_mat, 4),
                    "delta_bias_InB_to_Match": round(b_mat - b_inb, 4),
                })
                if m == "LightGBM":
                    print(
                        f"  {ds:4s} {bname:13s} LGBM: InB={r_inb:.2f}(b={b_inb:+.2f}) Mat={r_mat:.2f}(b={b_mat:+.2f}) "
                        f"Ctrl={r_ctl:.2f}(b={b_ctl:+.2f}) dMatch={r_ctl-r_mat:+.2f} | "
                        f"ESS={ess:.0f} wMax={w_max:.2f} OOS={oos_te_pct:.1f}% L1:{l1_pre:.2f}->{l1_post:.2f} | "
                        f"eRows={e_row_cnt} lRows={l_row_cnt}",
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "survivorship_common_support_audit.csv", index=False)
    print(f"Step 2B done in {time.time()-t0:.1f}s\n", flush=True)


def run_xjtu_and_tju_provenance():
    t0 = time.time()
    print("=== 2C. XJTU Q0/COLLINEARITY & TJU Q_nom/OUTLIER SENSITIVITY ===", flush=True)
    rows = []

    # XJTU Q0 and 31-cell Ridge collinearity diagnosis
    dx, xf1 = load_ds("xjtu")
    dx = dx.sort_values(["cell", "cycle"]).reset_index(drop=True)
    dx["_rk"] = dx.groupby("cell").cumcount()
    has26 = dx.groupby("cell")["cycle"].apply(lambda s: s.between(2, 6).any())
    med5 = dx[dx["_rk"] < 5].groupby("cell")["QD"].median()
    q0_imp = (100.0 * dx["QD"] / dx["SOH_ref"]).groupby(dx["cell"]).median()
    max_diff_all = float((med5 - q0_imp).abs().max())
    max_diff_miss = float((med5[~has26] - q0_imp[~has26]).abs().max())
    rows.append({
        "dataset": "xjtu", "audit_item": "Q0_first5_recorded_equivalence",
        "variant": "all_55_cells_vs_24_missing_cyc2_6", "model": "Diagnostic", "protocol": "all",
        "metric_name": "max_abs_diff_Ah", "value": max_diff_all,
        "extra_note": f"n_with_2_6={int(has26.sum())} (B1-3), n_missing_2_6={int((~has26).sum())} (B4-6: 16@c7, 8@c21); miss_diff={max_diff_miss}",
    })

    # 31-cell subset Ridge F1+ collinearity across alpha
    d31, xf1p = build_f1p(dx[dx["cell"].isin(has26[has26].index)].copy(), xf1)
    y31 = d31["SOH_rated"].values.astype(float)
    X31 = d31[xf1p].values.astype(float)
    late31 = late_mask(d31)
    # Condition number of standardized training matrix in fold 0
    sp31 = list(folds(d31, "P3", 0))
    tr0, _ = sp31[0]
    imp0 = SimpleImputer(strategy="median").fit_transform(X31[tr0])
    sc0 = StandardScaler().fit_transform(imp0)
    cond_num = float(np.linalg.cond(sc0))
    for alpha in (1.0, 10.0, 100.0, 1000.0):
        pred = np.full(len(d31), np.nan)
        for tr, te in sp31:
            mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
            pred[te] = mdl.fit(X31[tr], y31[tr]).predict(X31[te])
        rm = float(np.sqrt(np.mean((pred[late31] - y31[late31]) ** 2)))
        rows.append({
            "dataset": "xjtu_31cells", "audit_item": "F1p_P3_collinearity",
            "variant": f"alpha={alpha:g}", "model": "Ridge", "protocol": "P3_canonical",
            "metric_name": "late40_rmse", "value": round(rm, 4),
            "extra_note": f"cond(X_std_fold0)={cond_num:.2e}",
        })
        print(f"  XJTU 31-cell F1+ Ridge P3 alpha={alpha:6.1f}: RMSE={rm:.3f} (cond={cond_num:.2e})", flush=True)

    # TJU Q_nom and 55-105% filter sensitivity
    h_raw = pd.read_csv(RES / "tju_summary.csv.gz")
    h_raw["t_ratio"] = h_raw["t_ratio"].where(h_raw["t_ratio"] < 20)
    d_unfilt = add_labels(h_raw, nominal=1.0)
    nom_glob = d_unfilt[d_unfilt["cycle"].between(2, 6)].groupby(["ctype", "cell"])["QD"].median().groupby("ctype").median().to_dict()
    nom_mfg = {"NCA": 3.5, "NCM": 3.5, "NCMNCA": 2.5}
    d_unfilt["grp"] = d_unfilt["ctype"] + "|" + d_unfilt["cond"]
    d_filt = d_unfilt[d_unfilt["SOH_ref"].between(55, 105)].reset_index(drop=True)
    n_dropped = len(d_unfilt) - len(d_filt)
    print(f"  TJU filter 55-105%: {len(d_unfilt)} -> {len(d_filt)} (dropped {n_dropped} rows)", flush=True)

    variants = [
        ("global_early_med_filt", d_filt, "global", nom_glob),
        ("train_only_med_filt", d_filt, "train_only", None),
        ("mfg_nominal_filt", d_filt, "mfg", nom_mfg),
        ("global_early_med_unfilt", d_unfilt, "global", nom_glob),
    ]
    for vname, df_v, mode, nom_map in variants:
        X = df_v[H_F1].values.astype(float)
        qd = df_v["QD"].values.astype(float)
        ct = df_v["ctype"].values
        late = late_mask(df_v)
        for prot in ("P2", "P3_canonical", "PT"):
            sp = [(np.where(~late)[0], np.where(late)[0])] if prot == "PT" else list(folds(df_v, "P3" if prot == "P3_canonical" else prot, 0))
            for m in ("Ridge", "LightGBM"):
                pred = np.full(len(df_v), np.nan)
                y_eval = np.full(len(df_v), np.nan)
                for tr, te in sp:
                    if mode == "train_only":
                        d_tr = df_v.iloc[tr]
                        nmap = d_tr[d_tr["cycle"].between(2, 6)].groupby(["ctype", "cell"])["QD"].median().groupby("ctype").median().to_dict()
                        # fallback for held-out ctype (none here since each ctype has >=1 group? Check!)
                        g_fb = float(d_tr[d_tr["cycle"].between(2, 6)].groupby("cell")["QD"].median().median())
                        y_tr = 100.0 * qd[tr] / np.array([nmap.get(c, g_fb) for c in ct[tr]])
                        y_te = 100.0 * qd[te] / np.array([nmap.get(c, g_fb) for c in ct[te]])
                    else:
                        y_tr = 100.0 * qd[tr] / np.array([nom_map[c] for c in ct[tr]])
                        y_te = 100.0 * qd[te] / np.array([nom_map[c] for c in ct[te]])
                    y_eval[te] = y_te
                    pred[te] = build_n1(m, DEFAULTS[m]).fit(X[tr], y_tr).predict(X[te])
                rm = float(np.sqrt(np.mean((pred[late] - y_eval[late]) ** 2)))
                rows.append({
                    "dataset": "tju", "audit_item": "Qnom_and_filter_sensitivity",
                    "variant": vname, "model": m, "protocol": prot,
                    "metric_name": "late40_rmse", "value": round(rm, 4),
                    "extra_note": f"n_rows={len(df_v)}, dropped={len(d_unfilt)-len(df_v)}",
                })
        sub = [r for r in rows if r["variant"] == vname and r["model"] == "LightGBM"]
        print(f"  TJU {vname:24s} LGBM: " + " | ".join(f"{r['protocol']}={r['value']:.3f}" for r in sub), flush=True)

    pd.DataFrame(rows).to_csv(OUT / "xjtu_q0_and_tju_qnom_audit.csv", index=False)
    print(f"Step 2C done in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    run_hybrid_16regimes()
    run_survivorship_common_support()
    run_xjtu_and_tju_provenance()
    print(f"R2_EXP02 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
