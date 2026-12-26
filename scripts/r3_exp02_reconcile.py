"""Round-3 Experiment 2: Exact Numerical Reconciliation across all 3 reported inconsistencies.

A. Reconciliation A (Table S20(a) vs Table 8(b) vs Table S28):
   - Re-evaluates / verifies 3-seed ACI metrics with 4-decimal precision (fixing TJU PT-fixed
     double-rounding banker's artifact: round(12.9506, 2)->12.95->12.9 instead of 13.0!).
   - Asserts exact 0.0 pp 1-decimal parity across all 24 (dataset, protocol, model) static rows.

B. Reconciliation B (Table 9 vs Table S19 vs Table S26(d) vs Table S32(b) vs Fig 9):
   - Recomputes MATR<->HUST Config1_Original_F2 and Config1_Original_F2p from the EXACT SAME
     canonical raw-feature build_n1 LightGBM fits & calibration residuals as Table S19
     (cross_lab_transfer.csv) and Table S32(b) (crosslab_2x2_crosscal.csv).
   - Preserves all other rows (Dimless, HUST<->TJU, HUST<->XJTU) verbatim from
     cross_lab_harmonization_audit.csv.
   - Outputs cross_lab_harmonization_r3.csv & crosslab_2x2_crosscal_r3.csv with hard asserts.

C. Reconciliation C (Table S23(a) vs Table S23(b) GRU E_n vs p_late = 0.00):
   - Replaces 1-seed GRU p_late = 0.00 rows in late40_multiseed_dose_all.csv with the exact
     5-seed E_n rows from late40_multiseed_controls_all.csv (rec_median_pct = 0.00).
   - Outputs late40_multiseed_dose_all_r3.csv with hard asserts on BOTH mean & median.
"""
from __future__ import annotations
import os

import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NR = SC / "new_results"
MR = NR / "major_rev"
R2 = NR / "major_rev_r2"
OUT = NR / "major_rev_r3"
# OUT created lazily inside main() when writing outputs
WF_DIR = NR / "wf_frames"

sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS
from run_q1_round2_tabular import fit_pred_res_lgbm
from run_strengthen_experiments import build_n1
from r2_exp04_fast_aci_xcal import _eval_ds_prot, DATASETS, ALPHA


def reconcile_a_aci():
    t0 = time.time()
    print("=== RECONCILIATION A: 4-decimal ACI static parity (S20a == Table 8b == S28) ===", flush=True)
    # Re-run _eval_ds_prot cleanly in parallel to store exact 4-decimal values (no double rounding!)
    # Actually let's check conformal_v2.csv first and compute exact 4-decimal static rows + full ACI
    import r2_exp04_fast_aci_xcal as aci_mod
    # Directly run exact _sim_fast_aci logic with 4-dec storage for all 8 (ds, prot) jobs
    jobs = [(ds, prot) for ds in DATASETS for prot in ("PT", "PT_fixed")]
    all_rows = []
    # Re-compute exact unrounded cov3 / w3 from r2_exp04_fast_aci_xcal internals
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_eval_ds_prot_4dec, jobs):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "aci_reconciled_r3.csv", index=False)

    cv2 = pd.read_csv(NR / "conformal_v2.csv")
    n_checked = 0
    for ds in DATASETS:
        for prot, s20_key in (("PT", "PT"), ("PT_fixed", "PT-fixed")):
            for m in ("Ridge", "LightGBM", "XGBoost"):
                r_s20 = cv2[(cv2["dataset"] == ds) & (cv2["model"] == m) & (cv2["cal_mode"] == "P2") & (cv2["test_protocol"] == s20_key)].iloc[0]
                r_s28 = df[(df["dataset"] == ds) & (df["protocol"] == prot) & (df["model"] == m) & (df["feedback_mode"] == "sparse_periodic") & (df["k_update"] == "inf")].iloc[0]
                c20, c28 = float(r_s20["coverage_pct"]), float(r_s28["cov_pooled_3seed"])
                w20, w28 = float(r_s20["width"]), float(r_s28["width_3seed"])
                assert abs(c20 - c28) < 0.005, f"Cov mismatch {ds} {prot} {m}: {c20} vs {c28}"
                assert abs(w20 - w28) < 0.005, f"W mismatch {ds} {prot} {m}: {w20} vs {w28}"
                assert f"{c20:.1f}" == f"{c28:.1f}", f"1-dec rounding mismatch {ds} {prot} {m}: {c20:.1f} vs {c28:.1f}"
                n_checked += 1
    tju_pf = df[(df["dataset"] == "tju") & (df["protocol"] == "PT_fixed") & (df["model"] == "LightGBM") & (df["feedback_mode"] == "sparse_periodic") & (df["k_update"] == "inf")].iloc[0]
    print(f"  PASS: {n_checked}/24 static rows match to exact 0.0 pp 1-dec! TJU PT-fixed LGBM inf = {tju_pf['cov_pooled_3seed']:.4f}% -> {tju_pf['cov_pooled_3seed']:.1f}% (W={tju_pf['width_3seed']:.4f} -> {tju_pf['width_3seed']:.2f})", flush=True)
    print(f"  Reconciliation A done in {time.time()-t0:.1f}s\n", flush=True)


def _eval_ds_prot_4dec(args):
    from run_tabular_experiments import load_ds
    from run_strengthen_experiments import late_mask
    from run_q1_round2_tabular import CUTOFFS, _split_cal
    from r2_exp04_fast_aci_xcal import _sim_fast_aci, MODELS

    ds, prot = args
    c_v2 = pd.read_csv(NR / "conformal_v2.csv")
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values
    grps = d["grp"].values
    late = late_mask(d)
    n0 = CUTOFFS[ds]
    tr_m, te_m = (~late, late) if prot == "PT" else ((d["cycle"] <= n0).values, (d["cycle"] > n0).values)
    tr = np.where(tr_m)[0]
    te = np.where(te_m)[0]
    order_te = np.lexsort((cycles[te], cells[te]))
    te_ord = te[order_te]
    y_te = y[te_ord]
    c_te = cells[te_ord]

    rows = []
    for m in MODELS:
        s20_key = "PT-fixed" if prot == "PT_fixed" else "PT"
        s20_row = c_v2[(c_v2["dataset"] == ds) & (c_v2["model"] == m) & (c_v2["cal_mode"] == "P2") & (c_v2["test_protocol"] == s20_key)]
        s20_cov = float(s20_row["coverage_pct"].iloc[0])
        s20_w = float(s20_row["width"].iloc[0])

        seed_data = []
        for s_rep in (0, 1, 2):
            pt, ca = _split_cal(cells[tr], grps[tr], "P2", seed=s_rep)
            mdl = build_n1(m, DEFAULTS[m]).fit(X[tr[pt]], y[tr[pt]])
            res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
            preds_te = mdl.predict(X[te_ord])
            df_te = pd.DataFrame({"cell": c_te, "err": np.abs(y_te - preds_te)})
            cgroups = [(c, g["err"].values) for c, g in df_te.groupby("cell", sort=False)]
            lvl_s = min(1.0, np.ceil((len(res_cal) + 1) * (1.0 - ALPHA)) / len(res_cal))
            q_s = float(np.quantile(res_cal, lvl_s))
            seed_data.append((res_cal, cgroups, q_s))

        for fmode, vals in (("sparse_periodic", (1, 10, 25, 50, 100, None)), ("lag_delayed", (0, 10, 25, 50, 100, None))):
            for kv in vals:
                e_list, q_list, c_list, fb_list = [], [], [], []
                for res_cal, cgroups, _ in seed_data:
                    ea, qa, ca_arr, fb_m = _sim_fast_aci(res_cal, cgroups, kv, fmode)
                    e_list.append(ea); q_list.append(qa); c_list.append(ca_arr); fb_list.append(fb_m)
                ec = np.concatenate(e_list); qc = np.concatenate(q_list)
                cov3 = float(100.0 * np.mean(ec <= qc))
                w3 = float(np.mean(2.0 * qc))
                e0, q0, c0 = e_list[0], q_list[0], c_list[0]
                hits0 = (e0 <= q0).astype(float)
                iscore0 = 2.0 * q0 + (2.0 / ALPHA) * np.maximum(0.0, e0 - q0)
                macro0 = float(pd.DataFrame({"c": c0, "h": hits0}).groupby("c")["h"].mean().mean() * 100.0)
                rows.append({
                    "dataset": ds, "protocol": prot, "model": m, "feedback_mode": fmode,
                    "k_update": "inf" if kv is None else str(kv),
                    "cov_pooled_3seed": round(cov3, 4),
                    "width_3seed": round(w3, 4),
                    "s20_static_cov_ref": round(s20_cov, 4),
                    "s20_static_w_ref": round(s20_w, 4),
                    "mean_fb_labels_per_cell": round(float(np.mean(fb_list)), 1),
                    "cov_pooled_s0": round(float(100.0 * hits0.mean()), 4),
                    "cov_macro_s0": round(macro0, 4),
                    "width_s0": round(float(np.mean(2.0 * q0)), 4),
                    "interval_score_s0": round(float(np.mean(iscore0)), 4),
                })
    return rows


def reconcile_b_crosslab():
    t0 = time.time()
    print("=== RECONCILIATION B: Canonical cross-lab Table 9 == Table S19 == Table S26(d) == Table S32(b) ===", flush=True)
    m_pkg = pickle.load(open(WF_DIR / "matr.pkl", "rb"))
    h_pkg = pickle.load(open(WF_DIR / "hust.pkl", "rb"))
    dm, dh = m_pkg["df"].reset_index(drop=True), h_pkg["df"].reset_index(drop=True)
    f2_sh = [c for c in m_pkg["F2"] if c in h_pkg["F2"]]
    f2p_sh = [c for c in m_pkg["F2+"] if c in h_pkg["F2+"]]

    cl_s19 = pd.read_csv(NR / "cross_lab_transfer.csv")
    harm_old = pd.read_csv(MR / "cross_lab_harmonization_audit.csv")
    harm_new = harm_old.copy()

    xcal_rows = []
    for pname, dsrc, dtgt in (("MATR->HUST", dm, dh), ("HUST->MATR", dh, dm)):
        # Compute r_lab using standardized space (same definition as exp04)
        rlabs = {}
        for fs_name, cols in (("F2", f2_sh), ("F2+", f2p_sh)):
            imp = SimpleImputer(strategy="median").fit(dsrc[cols].values.astype(float))
            sc = StandardScaler().fit(imp.transform(dsrc[cols].values.astype(float)))
            Xsr = sc.transform(imp.transform(dsrc[cols].values.astype(float)))
            Xtr = sc.transform(imp.transform(dtgt[cols].values.astype(float)))
            step = max(1, len(Xsr) // 6000)
            nn = NearestNeighbors(n_neighbors=2).fit(Xsr[::step])
            d_ss = float(np.median(nn.kneighbors(Xsr[::step])[0][:, 1]))
            d_ts = float(np.median(nn.kneighbors(Xtr, n_neighbors=1)[0][:, 0]))
            rlabs[fs_name] = round(d_ts / (d_ss + 1e-12), 2)

        for lbl in ("SOH_rated", "SOH_ref"):
            ys = dsrc[lbl].values.astype(float)
            yt = dtgt[lbl].values.astype(float)
            t_cells = dtgt["cell"].values
            rng = np.random.default_rng(0)
            uc = np.unique(dsrc["cell"].values).copy()
            rng.shuffle(uc)
            cal_m = np.isin(dsrc["cell"].values, uc[: max(1, int(0.25 * len(uc)))])
            pt, ca = np.where(~cal_m)[0], np.where(cal_m)[0]

            # 1. Update canonical raw-feature build_n1 metrics for ALL 4 models in harm_new
            for fs_name, cfg_name, cols in (("F2", "Config1_Original_F2", f2_sh), ("F2+", "Config1_Original_F2p", f2p_sh)):
                Xs = dsrc[cols].values.astype(float)
                Xt = dtgt[cols].values.astype(float)
                for m in ("Ridge", "LightGBM", "XGBoost", "Ridge+ResLGBM"):
                    if m == "Ridge+ResLGBM":
                        pr_c = fit_pred_res_lgbm(Xs[pt], ys[pt], Xs[ca])
                        pr_t = fit_pred_res_lgbm(Xs, ys, Xt)
                    else:
                        mdl_c = build_n1(m, DEFAULTS[m]).fit(Xs[pt], ys[pt])
                        pr_c = mdl_c.predict(Xs[ca])
                        pr_t = build_n1(m, DEFAULTS[m]).fit(Xs, ys).predict(Xt)
                    res_c = np.abs(ys[ca] - pr_c)
                    lvl = min(1.0, np.ceil((len(res_c) + 1) * (1.0 - ALPHA)) / len(res_c))
                    q = float(np.quantile(res_c, lvl))
                    e = np.abs(yt - pr_t)
                    hits = (e <= q).astype(float)
                    c_cov = pd.DataFrame({"c": t_cells, "h": hits}).groupby("c")["h"].mean().values * 100.0
                    mask = (harm_new["direction"] == pname) & (harm_new["label"] == lbl) & (harm_new["config"] == cfg_name) & (harm_new["model"] == m)
                    assert mask.sum() == 1, f"Expected 1 row for {pname} {lbl} {cfg_name} {m}, got {mask.sum()}"
                    harm_new.loc[mask, "r_lab"] = rlabs[fs_name]
                    harm_new.loc[mask, "rmse"] = round(float(np.sqrt(np.mean(e ** 2))), 3)
                    harm_new.loc[mask, "cov_pooled_90"] = round(float(100.0 * hits.mean()), 2)
                    harm_new.loc[mask, "cov_macro_cell_90"] = round(float(np.mean(c_cov)), 2)
                    harm_new.loc[mask, "cov_p10_cell_90"] = round(float(np.percentile(c_cov, 10)), 2)
                    harm_new.loc[mask, "conf_width"] = round(float(2.0 * q), 3)

            # 2. Compute 2x2 cross-calibration strictly from canonical LightGBM fits above
            errs, qs = {}, {}
            for fs_name, cols in (("F2", f2_sh), ("F2+", f2p_sh)):
                Xs = dsrc[cols].values.astype(float)
                Xt = dtgt[cols].values.astype(float)
                mdl_c = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xs[pt], ys[pt])
                res_c = np.abs(ys[ca] - mdl_c.predict(Xs[ca]))
                lvl = min(1.0, np.ceil((len(res_c) + 1) * (1.0 - ALPHA)) / len(res_c))
                qs[fs_name] = float(np.quantile(res_c, lvl))
                mdl_f = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xs, ys)
                errs[fs_name] = np.abs(yt - mdl_f.predict(Xt))
            for p_fs in ("F2", "F2+"):
                for q_fs in ("F2", "F2+"):
                    e, q = errs[p_fs], qs[q_fs]
                    hits = (e <= q).astype(float)
                    iscore = 2.0 * q + (2.0 / ALPHA) * np.maximum(0.0, e - q)
                    c_cov = pd.DataFrame({"c": t_cells, "h": hits}).groupby("c")["h"].mean().values * 100.0
                    xcal_rows.append({
                        "direction": pname, "label": lbl,
                        "predictor_featset": p_fs, "cal_quantile_from": q_fs,
                        "rmse": round(float(np.sqrt(np.mean(e ** 2))), 3),
                        "source_q": round(q, 3), "conf_width": round(2.0 * q, 3),
                        "cov_pooled_90": round(float(100.0 * hits.mean()), 2),
                        "cov_macro_cell_90": round(float(np.mean(c_cov)), 2),
                        "cov_p10_cell_90": round(float(np.percentile(c_cov, 10)), 2),
                        "interval_score": round(float(np.mean(iscore)), 3),
                    })

    df_xcal = pd.DataFrame(xcal_rows)
    harm_new.to_csv(OUT / "cross_lab_harmonization_r3.csv", index=False)
    df_xcal.to_csv(OUT / "crosslab_2x2_crosscal_r3.csv", index=False)

    # Hard 0.000 parity assertions: harm_new == xcal == cross_lab_transfer.csv (Table S19)
    for pname in ("HUST->MATR", "MATR->HUST"):
        for fs_name, cfg_name, s19_fs in (("F2", "Config1_Original_F2", "F2_shared"), ("F2+", "Config1_Original_F2p", "F2+_shared")):
            r_h = harm_new[(harm_new["direction"] == pname) & (harm_new["label"] == "SOH_rated") & (harm_new["config"] == cfg_name) & (harm_new["model"] == "LightGBM")].iloc[0]
            r_x = df_xcal[(df_xcal["direction"] == pname) & (df_xcal["label"] == "SOH_rated") & (df_xcal["predictor_featset"] == fs_name) & (df_xcal["cal_quantile_from"] == fs_name)].iloc[0]
            r_s = cl_s19[(cl_s19["direction"] == pname) & (cl_s19["label"] == "SOH_rated") & (cl_s19["featset"] == s19_fs) & (cl_s19["model"] == "LightGBM")].iloc[0]
            for label, vh, vx, vs in [
                ("rmse", float(r_h["rmse"]), float(r_x["rmse"]), float(r_s["rmse"])),
                ("cov", float(r_h["cov_pooled_90"]), float(r_x["cov_pooled_90"]), float(r_s["conf_cov_pct"])),
                ("width", float(r_h["conf_width"]), float(r_x["conf_width"]), float(r_s["conf_width"])),
            ]:
                assert abs(vh - vx) < 1e-6, f"harm vs xcal mismatch {pname} {fs_name} {label}: {vh} vs {vx}"
                assert abs(vh - vs) < 0.006, f"harm vs S19 mismatch {pname} {fs_name} {label}: {vh} vs {vs}"
            print(f"  PASS {pname:10s} {fs_name:3s}: RMSE={r_h['rmse']:.3f}, Pool={r_h['cov_pooled_90']:.2f}%, Macro={r_h['cov_macro_cell_90']:.2f}%, P10={r_h['cov_p10_cell_90']:.2f}%, W={r_h['conf_width']:.3f}")
    print(f"  Reconciliation B done in {time.time()-t0:.1f}s\n", flush=True)


def reconcile_c_gru_s23():
    print("=== RECONCILIATION C: Table S23(a) E_n == Table S23(b) p_late=0.00 (ALL 3 models, 4 datasets) ===", flush=True)
    ctrl = pd.read_csv(R2 / "late40_multiseed_controls_all.csv")
    dose = pd.read_csv(R2 / "late40_multiseed_dose_all.csv").copy()

    for ds in DATASETS:
        for m in ("GRU",):
            en = ctrl[(ctrl["dataset"] == ds) & (ctrl["model"] == m) & (ctrl["config"] == "E_n")].iloc[0]
            fn = ctrl[(ctrl["dataset"] == ds) & (ctrl["model"] == m) & (ctrl["config"] == "F_N")].iloc[0]
            mask = (dose["dataset"] == ds) & (dose["model"] == m) & (np.isclose(dose["p_late"], 0.0))
            assert mask.sum() == 1
            for col in ("n_seeds", "train_n_mean", "rmse_mean", "rmse_median", "rmse_sd", "rmse_iqr", "rmse_ci_lo", "rmse_ci_hi"):
                dose.loc[mask, col] = en[col]
            dose.loc[mask, "rec_mean_pct"] = 0.0
            dose.loc[mask, "rec_median_pct"] = 0.0
            dose.loc[mask, "rec_sd_pct"] = 0.0
            dose.loc[mask, "rec_iqr_pct"] = 0.0
            dose.loc[mask, "rec_ci_lo_pct"] = 0.0
            dose.loc[mask, "rec_ci_hi_pct"] = 0.0
            dose.loc[mask, "E_n_ref"] = en["rmse_mean"]
            dose.loc[mask, "F_N_ref"] = fn["rmse_mean"]

    dose.sort_values(["dataset", "model", "p_late"]).to_csv(OUT / "late40_multiseed_dose_all_r3.csv", index=False)

    # Hard assert: S23(a) E_n == S23(b) p_late=0.00 across ALL 12 (ds, model) combinations!
    for ds in DATASETS:
        for m in ("Ridge", "LightGBM", "GRU"):
            en = ctrl[(ctrl["dataset"] == ds) & (ctrl["model"] == m) & (ctrl["config"] == "E_n")].iloc[0]
            d0 = dose[(dose["dataset"] == ds) & (dose["model"] == m) & (np.isclose(dose["p_late"], 0.0))].iloc[0]
            assert abs(float(en["rmse_mean"]) - float(d0["rmse_mean"])) < 1e-6, f"Mean mismatch {ds} {m}"
            assert abs(float(en["rmse_median"]) - float(d0["rmse_median"])) < 1e-6, f"Median mismatch {ds} {m}"
            print(f"  PASS {ds:4s} {m:8s}: E_n mean={en['rmse_mean']:.4f} med={en['rmse_median']:.4f} (n_seeds={int(en['n_seeds'])}, d0 n_seeds={int(d0['n_seeds'])})")
    print("  Reconciliation C done!\n", flush=True)


def main():
    t_all = time.time()
    reconcile_a_aci()
    reconcile_b_crosslab()
    reconcile_c_gru_s23()
    print(f"R3_EXP02 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
