"""Revision 20 verification script:
1. Conformal quantile-operator sensitivity (linear Q^{lin} vs empirical inverse Q^{emp})
   across all 17 LightGBM configurations of Table S24 (hierarchical_conformal_v2.csv).
2. Deterministic verification of R20 derived statistics:
   - fixed_cycle_temporal.csv (Table S8a): 48/48 temporal increases, 11/36 tree-ridge reversals
   - fixed_cycle_dose_response.csv (Table S29b): 0% -> 1% LGBM & Ridge endpoints
   - hierarchical_conformal_v2.csv (Table S24): Hier-2L vs EqCell & Pooled IS (7/9, 7/8, 5/7)
   - cohort_vs_self_factorial_r19.csv (Table S35): non-additive self/peer/cohort contrasts
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NR = SC / "new_results"
R2 = NR / "major_rev_r2"
R19 = NR / "major_rev_r19"
OUT = NR / "major_rev_r20"
# OUT created lazily inside main() when writing outputs
REPO_SCRIPTS = Path(os.environ.get("SOH_REPO_ROOT", str(Path(__file__).resolve().parents[1])))


def _eval_one_dataset(ds: str) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(SC))
    sys.path.insert(0, str(REPO_SCRIPTS))

    from run_tabular_experiments import DEFAULTS, folds, load_ds
    from run_strengthen_experiments import build_n1, late_mask
    from run_q1_round2_tabular import _split_cal, group_kfold_policy
    from r2_exp04_conformal_aci_crosslab import weighted_quantile_exact, eval_interval_metrics, ALPHA

    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    grps_pol = d["policy"].values if ds == "matr" else d["grp"].values
    grps_can = d["grp"].values
    late = late_mask(d)

    configs = [
        ("P2", "P2", list(folds(d, "P2", 0)), grps_can, False),
        ("P3_canonical", "P3_matched", list(folds(d, "P3", 0)), grps_can, True),
        ("P3_canonical", "P2", list(folds(d, "P3", 0)), grps_can, True),
        ("PT", "P2", [(np.where(~late)[0], np.where(late)[0])], grps_can, False),
    ]
    if ds == "matr":
        configs.insert(2, ("P3_policy70", "P3_matched", list(group_kfold_policy(d, 5, 0)), grps_pol, True))

    mts = ("Pooled_lin", "Pooled_emp", "EqCell", "Hier2L", "CellMax_lin", "CellMax_emp")
    rows = []
    for te_prot, cal_mode, sp, g_arr, is_p3 in configs:
        st = {mt: {"err": [], "q": [], "c": [], "g": []} for mt in mts}
        n_folds = 0
        capped_folds = 0
        for k, (tr, te) in enumerate(sp):
            cm_key = "P3" if cal_mode == "P3_matched" else "P2"
            if cm_key == "P3" and len(np.unique(g_arr[tr])) < 2:
                continue
            pt, ca = _split_cal(cells[tr], g_arr[tr], cm_key, seed=k * 10)
            if pt is None:
                continue
            n_folds += 1
            mdl = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr[pt]], y[tr[pt]])
            res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
            res_te = np.abs(y[te] - mdl.predict(X[te]))
            n_cal = len(res_cal)
            k_row = int(np.ceil((n_cal + 1) * (1.0 - ALPHA)))
            lvl_row = min(1.0, k_row / n_cal)
            q_p_lin = float(np.quantile(res_cal, lvl_row, method="linear"))
            q_p_emp = float(np.sort(res_cal)[min(k_row - 1, n_cal - 1)])
            assert abs(q_p_emp - float(np.quantile(res_cal, lvl_row, method="inverted_cdf"))) < 1e-12

            u_cells, inv = np.unique(cells[tr[ca]], return_inverse=True)
            m_cal = len(u_cells)
            n_per_cell = np.bincount(inv, minlength=m_cal)
            w_cell = 1.0 / (m_cal * n_per_cell[inv])
            q_eq = weighted_quantile_exact(res_cal, w_cell, 1.0 - ALPHA)
            lvl_h = (m_cal + 1.0) * (1.0 - ALPHA) / m_cal
            if lvl_h >= 1.0:
                capped_folds += 1
            q_h = weighted_quantile_exact(res_cal, w_cell, lvl_h)

            s_max = np.array([float(np.max(res_cal[inv == ci])) for ci in range(m_cal)], dtype=float)
            k_m = int(np.ceil((m_cal + 1) * (1.0 - ALPHA)))
            lvl_m = min(1.0, k_m / m_cal)
            q_cm_lin = float(np.quantile(s_max, lvl_m, method="linear"))
            q_cm_emp = float(np.sort(s_max)[min(k_m - 1, m_cal - 1)])
            assert abs(q_cm_emp - float(np.quantile(s_max, lvl_m, method="inverted_cdf"))) < 1e-12

            qs = {
                "Pooled_lin": q_p_lin,
                "Pooled_emp": q_p_emp,
                "EqCell": q_eq,
                "Hier2L": q_h,
                "CellMax_lin": q_cm_lin,
                "CellMax_emp": q_cm_emp,
            }
            for mt in mts:
                st[mt]["err"].append(res_te)
                st[mt]["q"].append(np.full(len(te), qs[mt], dtype=float))
                st[mt]["c"].append(cells[te])
                st[mt]["g"].append(g_arr[te])

        mets = {
            mt: eval_interval_metrics(
                np.concatenate(st[mt]["err"]),
                np.concatenate(st[mt]["q"]),
                np.concatenate(st[mt]["c"]),
                np.concatenate(st[mt]["g"]),
                is_p3=is_p3,
                alpha=ALPHA,
            )
            for mt in mts
        }
        matched = (te_prot == "P2" and cal_mode == "P2") or (cal_mode == "P3_matched")
        rows.append({
            "dataset": ds,
            "test_protocol": te_prot,
            "cal_mode": cal_mode,
            "matched": bool(matched),
            "n_folds": n_folds,
            "capped_folds": capped_folds,
            "pooled_lin_cov_pooled": mets["Pooled_lin"]["cov_pooled"],
            "pooled_emp_cov_pooled": mets["Pooled_emp"]["cov_pooled"],
            "pooled_lin_cov_p10": mets["Pooled_lin"]["cov_p10_cell"],
            "pooled_emp_cov_p10": mets["Pooled_emp"]["cov_p10_cell"],
            "pooled_lin_width": mets["Pooled_lin"]["mean_width"],
            "pooled_emp_width": mets["Pooled_emp"]["mean_width"],
            "pooled_lin_is": mets["Pooled_lin"]["interval_score"],
            "pooled_emp_is": mets["Pooled_emp"]["interval_score"],
            "eqcell_cov_p10": mets["EqCell"]["cov_p10_cell"],
            "eqcell_width": mets["EqCell"]["mean_width"],
            "eqcell_is": mets["EqCell"]["interval_score"],
            "hier2l_cov_p10": mets["Hier2L"]["cov_p10_cell"],
            "hier2l_width": mets["Hier2L"]["mean_width"],
            "hier2l_is": mets["Hier2L"]["interval_score"],
            "cellmax_lin_cov_macro": mets["CellMax_lin"]["cov_macro_cell"],
            "cellmax_emp_cov_macro": mets["CellMax_emp"]["cov_macro_cell"],
            "cellmax_lin_cov_traj": mets["CellMax_lin"]["cov_trajectory"],
            "cellmax_emp_cov_traj": mets["CellMax_emp"]["cov_trajectory"],
            "cellmax_lin_width": mets["CellMax_lin"]["mean_width"],
            "cellmax_emp_width": mets["CellMax_emp"]["mean_width"],
            "cellmax_lin_is": mets["CellMax_lin"]["interval_score"],
            "cellmax_emp_is": mets["CellMax_emp"]["interval_score"],
        })
    return rows


def verify_conformal_sensitivity() -> dict:
    t0 = time.time()
    print("=== 1. Conformal Quantile-Operator Sensitivity (17 LightGBM configs) ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_eval_one_dataset, ("matr", "hust", "xjtu", "tju")))
    rows = [r for sub in results for r in sub]
    df = pd.DataFrame(rows)
    assert len(df) == 17, f"Expected 17 configs, got {len(df)}"

    # Hard assertion: exact match to archived hierarchical_conformal_v2.csv (< 1e-6)
    hc = pd.read_csv(R2 / "hierarchical_conformal_v2.csv")
    hc_l = hc[(hc["model"] == "LightGBM") & (hc["test_protocol"].isin(["P2", "P3_canonical", "P3_policy70", "PT"]))]
    max_arch_diff = 0.0
    for _, r in df.iterrows():
        for mt_new, mt_arch, col_new, col_arch in [
            ("pooled_lin", "Pooled_Row", "pooled_lin_cov_pooled", "cov_pooled"),
            ("pooled_lin", "Pooled_Row", "pooled_lin_cov_p10", "cov_p10_cell"),
            ("pooled_lin", "Pooled_Row", "pooled_lin_width", "mean_width"),
            ("pooled_lin", "Pooled_Row", "pooled_lin_is", "interval_score"),
            ("eqcell", "Equal_Cell_Weighted", "eqcell_cov_p10", "cov_p10_cell"),
            ("eqcell", "Equal_Cell_Weighted", "eqcell_width", "mean_width"),
            ("eqcell", "Equal_Cell_Weighted", "eqcell_is", "interval_score"),
            ("hier2l", "Hierarchical_TwoLayer", "hier2l_cov_p10", "cov_p10_cell"),
            ("hier2l", "Hierarchical_TwoLayer", "hier2l_width", "mean_width"),
            ("hier2l", "Hierarchical_TwoLayer", "hier2l_is", "interval_score"),
            ("cellmax_lin", "Cell_Max_Simultaneous", "cellmax_lin_cov_macro", "cov_macro_cell"),
            ("cellmax_lin", "Cell_Max_Simultaneous", "cellmax_lin_cov_traj", "cov_trajectory"),
            ("cellmax_lin", "Cell_Max_Simultaneous", "cellmax_lin_width", "mean_width"),
            ("cellmax_lin", "Cell_Max_Simultaneous", "cellmax_lin_is", "interval_score"),
        ]:
            ref = float(
                hc_l[
                    (hc_l["dataset"] == r["dataset"])
                    & (hc_l["test_protocol"] == r["test_protocol"])
                    & (hc_l["cal_mode"] == r["cal_mode"])
                    & (hc_l["method"] == mt_arch)
                ][col_arch].iloc[0]
            )
            diff = abs(float(r[col_new]) - ref)
            max_arch_diff = max(max_arch_diff, diff)
            assert diff < 1e-6, f"Archive mismatch {r['dataset']} {r['test_protocol']} {r['cal_mode']} {mt_arch} {col_arch}: {r[col_new]} vs {ref}"

    # Compute emp - lin deltas
    df["d_pooled_cov_pooled"] = (df["pooled_emp_cov_pooled"] - df["pooled_lin_cov_pooled"]).round(4)
    df["d_pooled_cov_p10"] = (df["pooled_emp_cov_p10"] - df["pooled_lin_cov_p10"]).round(4)
    df["d_pooled_width"] = (df["pooled_emp_width"] - df["pooled_lin_width"]).round(4)
    df["d_pooled_is"] = (df["pooled_emp_is"] - df["pooled_lin_is"]).round(4)
    df["d_cellmax_cov_macro"] = (df["cellmax_emp_cov_macro"] - df["cellmax_lin_cov_macro"]).round(4)
    df["d_cellmax_cov_traj"] = (df["cellmax_emp_cov_traj"] - df["cellmax_lin_cov_traj"]).round(4)
    df["d_cellmax_width"] = (df["cellmax_emp_width"] - df["cellmax_lin_width"]).round(4)
    df["d_cellmax_is"] = (df["cellmax_emp_is"] - df["cellmax_lin_is"]).round(4)

    csv_path = OUT / "conformal_quantile_operator_sensitivity_r20.csv"
    df.to_csv(csv_path, index=False)

    # Directional counts under both linear and empirical inverse
    def count_eq_vs_p(p_col: str) -> dict:
        e1 = df["eqcell_cov_p10"].round(1)
        p1 = df[p_col].round(1)
        return {"up": int((e1 > p1).sum()), "down": int((e1 < p1).sum()), "tie": int((e1 == p1).sum())}

    def count_is(ref_col: str) -> dict:
        m = df["matched"]
        unc = m & (df["capped_folds"] == 0)
        mm = ~m
        return {
            "matched_worse": int((df.loc[m, "hier2l_is"] > df.loc[m, ref_col]).sum()),
            "matched_total": int(m.sum()),
            "matched_uncapped_worse": int((df.loc[unc, "hier2l_is"] > df.loc[unc, ref_col]).sum()),
            "matched_uncapped_total": int(unc.sum()),
            "mismatched_better": int((df.loc[mm, "hier2l_is"] < df.loc[mm, ref_col]).sum()),
            "mismatched_total": int(mm.sum()),
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "max_archive_diff": float(max_arch_diff),
        "pooled_max_abs_shift": {
            "cov_pooled_pp": float(df["d_pooled_cov_pooled"].abs().max()),
            "cov_p10_pp": float(df["d_pooled_cov_p10"].abs().max()),
            "width_pp": float(df["d_pooled_width"].abs().max()),
            "interval_score_pp": float(df["d_pooled_is"].abs().max()),
        },
        "cellmax_max_abs_shift": {
            "cov_macro_pp": float(df["d_cellmax_cov_macro"].abs().max()),
            "cov_traj_pp": float(df["d_cellmax_cov_traj"].abs().max()),
            "width_pp": float(df["d_cellmax_width"].abs().max()),
            "interval_score_pp": float(df["d_cellmax_is"].abs().max()),
        },
        "eqcell_vs_pooled_lin_p10_1dp": count_eq_vs_p("pooled_lin_cov_p10"),
        "eqcell_vs_pooled_emp_p10_1dp": count_eq_vs_p("pooled_emp_cov_p10"),
        "hier2l_vs_pooled_lin_is": count_is("pooled_lin_is"),
        "hier2l_vs_pooled_emp_is": count_is("pooled_emp_is"),
        "hier2l_vs_eqcell_is": count_is("eqcell_is"),
        "cellmax_largest_traj_shift": df.loc[df["d_cellmax_cov_traj"].abs().idxmax(), [
            "dataset", "test_protocol", "cal_mode", "cellmax_lin_cov_traj", "cellmax_emp_cov_traj", "cellmax_lin_width", "cellmax_emp_width"
        ]].to_dict(),
    }
    print(f"Done in {summary['elapsed_sec']}s | max_archive_diff={max_arch_diff:.2e}")
    print("Pooled max |emp - lin|:", summary["pooled_max_abs_shift"])
    print("CellMax max |emp - lin|:", summary["cellmax_max_abs_shift"])
    print("EqCell vs Pooled_lin p10 (1dp):", summary["eqcell_vs_pooled_lin_p10_1dp"])
    print("EqCell vs Pooled_emp p10 (1dp):", summary["eqcell_vs_pooled_emp_p10_1dp"])
    print("Hier2L vs Pooled_lin IS:", summary["hier2l_vs_pooled_lin_is"])
    print("Hier2L vs Pooled_emp IS:", summary["hier2l_vs_pooled_emp_is"])
    print("Hier2L vs EqCell IS:", summary["hier2l_vs_eqcell_is"])
    print("CellMax largest traj shift:", summary["cellmax_largest_traj_shift"])
    # Print any non-zero CellMax deltas
    nz = df[df["d_cellmax_cov_traj"].abs() > 0]
    if len(nz):
        print("Non-zero CellMax trajectory shifts:")
        print(nz[["dataset", "test_protocol", "cal_mode", "cellmax_lin_cov_traj", "cellmax_emp_cov_traj", "cellmax_lin_width", "cellmax_emp_width"]].to_string(index=False))
    return summary


def verify_derived_stats() -> dict:
    print("\n=== 2. Derived R20 Verifications ===")
    # A. fixed_cycle_temporal.csv (48/48 & 11/36)
    df1 = pd.read_csv(NR / "fixed_cycle_temporal.csv")
    assert len(df1) == 48
    inc_by_ds = {}
    for ds, g in df1.groupby("dataset", sort=False):
        inc_by_ds[ds] = int((g["rmse_PT_fixed"] > g["rmse_P2_same_rows"]).sum())
    assert sum(inc_by_ds.values()) == 48
    revs = []
    for (ds, n0), g in df1.groupby(["dataset", "N0"], sort=False):
        r_p2 = float(g.loc[g["model"] == "Ridge", "rmse_P2_same_rows"].iloc[0])
        r_pt = float(g.loc[g["model"] == "Ridge", "rmse_PT_fixed"].iloc[0])
        for m in ("LightGBM", "XGBoost", "RandomForest"):
            m_p2 = float(g.loc[g["model"] == m, "rmse_P2_same_rows"].iloc[0])
            m_pt = float(g.loc[g["model"] == m, "rmse_PT_fixed"].iloc[0])
            if (m_p2 < r_p2) != (m_pt < r_pt):
                revs.append({
                    "dataset": ds, "N0": int(n0), "model": m,
                    "ridge_p2": round(r_p2, 4), "model_p2": round(m_p2, 4),
                    "ridge_pt": round(r_pt, 4), "model_pt": round(m_pt, 4),
                })
    rev_by_ds = {ds: sum(1 for x in revs if x["dataset"] == ds) for ds in ("matr", "hust", "xjtu", "tju")}
    assert rev_by_ds == {"matr": 2, "hust": 0, "xjtu": 9, "tju": 0}
    assert len(revs) == 11

    # B. fixed_cycle_dose_response.csv (0% -> 1%)
    df2 = pd.read_csv(R2 / "fixed_cycle_dose_response.csv")
    dose01 = {}
    for ds in ("matr", "hust", "xjtu", "tju"):
        sub = df2[(df2["dataset"] == ds) & (df2["p_late"].isin([0.0, 0.01]))]
        l0 = float(sub[(sub["model"] == "LightGBM") & (sub["p_late"] == 0.0)]["rmse_median"].iloc[0])
        l1 = float(sub[(sub["model"] == "LightGBM") & (sub["p_late"] == 0.01)]["rmse_median"].iloc[0])
        r0 = float(sub[(sub["model"] == "Ridge") & (sub["p_late"] == 0.0)]["rmse_median"].iloc[0])
        r1 = float(sub[(sub["model"] == "Ridge") & (sub["p_late"] == 0.01)]["rmse_median"].iloc[0])
        dose01[ds] = {
            "N0": int(sub["N0"].iloc[0]),
            "lgbm_0": round(l0, 4), "lgbm_1": round(l1, 4), "lgbm_drop": round(l0 - l1, 4),
            "ridge_0": round(r0, 4), "ridge_1": round(r1, 4), "ridge_drop": round(r0 - r1, 4),
            "reverses_ranking": bool((l0 > r0) and (l1 < r1)),
        }
    assert dose01["hust"]["lgbm_drop"] == max(v["lgbm_drop"] for v in dose01.values())
    assert not dose01["hust"]["reverses_ranking"]
    assert dose01["xjtu"]["reverses_ranking"]
    assert sum(1 for v in dose01.values() if v["reverses_ranking"]) == 1

    # C. cohort_vs_self_factorial_r19.csv (Table S35 non-additive checks)
    df5 = pd.read_csv(R19 / "cohort_vs_self_factorial_r19.csv")
    assert len(df5) == 16 and (df5["Gamma_self_lo"] > 0).all()
    hust_r = df5[(df5["dataset"] == "hust") & (df5["regime"] == "fixed_N0") & (df5["model"] == "Ridge")].iloc[0]
    tju_l = df5[(df5["dataset"] == "tju") & (df5["regime"] == "fixed_N0") & (df5["model"] == "LightGBM")].iloc[0]
    non_add = {
        "hust_fixed_ridge": {
            "B": round(float(hust_r["B"]), 4),
            "D_self": round(float(hust_r["D_self"]), 4),
            "D_peer": round(float(hust_r["D_peer"]), 4),
            "D_cohort": round(float(hust_r["D_cohort"]), 4),
        },
        "tju_fixed_lgbm": {
            "B": round(float(tju_l["B"]), 4),
            "D_self": round(float(tju_l["D_self"]), 4),
            "D_peer": round(float(tju_l["D_peer"]), 4),
            "D_cohort": round(float(tju_l["D_cohort"]), 4),
        },
        "all_16_gamma_self_lo_positive": True,
        "fixed_gamma_self_range": [
            round(float(df5[df5["regime"] == "fixed_N0"]["Gamma_self"].min()), 2),
            round(float(df5[df5["regime"] == "fixed_N0"]["Gamma_self"].max()), 2),
        ],
        "prop_gamma_self_range": [
            round(float(df5[df5["regime"] == "prop_late40"]["Gamma_self"].min()), 2),
            round(float(df5[df5["regime"] == "prop_late40"]["Gamma_self"].max()), 2),
        ],
    }

    print(f"  48/48 temporal deficits: {inc_by_ds}")
    print(f"  11/36 tree-ridge reversals: {rev_by_ds}")
    print(f"  0%->1% dose: HUST LGBM drop={dose01['hust']['lgbm_drop']:.2f} (rev={dose01['hust']['reverses_ranking']}), XJTU LGBM drop={dose01['xjtu']['lgbm_drop']:.2f} (rev={dose01['xjtu']['reverses_ranking']})")
    print(f"  Non-additive S35: HUST Ridge={non_add['hust_fixed_ridge']} | TJU LGBM={non_add['tju_fixed_lgbm']}")

    return {
        "fixed_cycle_temporal": {
            "temporal_increases": inc_by_ds,
            "temporal_total": "48/48",
            "tree_ridge_reversals_by_ds": rev_by_ds,
            "tree_ridge_reversals_total": "11/36",
            "reversal_details": revs,
        },
        "fixed_cycle_dose_0_to_1pct": dose01,
        "cohort_vs_self_non_additive": non_add,
    }


def main():
    conf_sum = verify_conformal_sensitivity()
    drv_sum = verify_derived_stats()
    out_json = {"conformal_operator_sensitivity": conf_sum, **drv_sum}
    (OUT / "r20_derived_verifications.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT / 'conformal_quantile_operator_sensitivity_r20.csv'}")
    print(f"Saved {OUT / 'r20_derived_verifications.json'}")


if __name__ == "__main__":
    main()
