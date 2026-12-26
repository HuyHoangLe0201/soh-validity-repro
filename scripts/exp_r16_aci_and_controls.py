"""Revision 16 targeted diagnostic controls:
1. aci_boundary_sensitivity_r16.csv
   LightGBM, 4 datasets, PT-fixed, k=1 / d=0 full feedback, 3 calibration seeds (0,1,2),
   alpha=0.10, gamma=0.05, W=200 rolling buffer:
     - Static_P2
     - Original_ACI (unclipped Gibbs-Candes; q=+inf if alpha_t<=0, empty if alpha_t>=1)
     - Finite_Width_ACI (exact current _sim_fast_aci clipped scheme: alpha_t in [0.001, 0.999])
   Asserts Proposition 4.1 on 100% of Original_ACI cell-seed trajectories and exact parity
   with conformal_v2.csv (Static_P2) and aci_reconciled_r3.csv (Finite_Width_ACI).

2. cutoff_common_cells_r16.csv
   Common-cell survivorship sensitivity across the 3 fixed cutoffs per dataset for all
   4 tabular estimators (Ridge, LightGBM, XGBoost, RandomForest), reproducing Table S8(a)
   (fixed_cycle_temporal.csv) within 0.005 pp and verifying all 48/48 common-cell rows
   retain PT_common > P2_common.

3. matr_policy_lambda_star_r16.csv
   Exact unrounded linear policy-weighting mixture reversal threshold lambda* on MATR
   P3-Policy-LOGO (All cycles, F1) from matr_policy_autopsy.csv.
"""
from __future__ import annotations
import os

import bisect
import sys
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NR = SC / "new_results"
R3 = NR / "major_rev_r3"
OUT = NR / "major_rev_r16"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, build, folds, load_ds
from run_strengthen_experiments import build_n1
from run_q1_round2_tabular import CUTOFFS, _split_cal

ALPHA = 0.10
GAMMA = 0.05
WIN = 200
DATASETS = ("matr", "hust", "xjtu", "tju")
MODELS_TAB = ("Ridge", "LightGBM", "XGBoost", "RandomForest")


def run_aci_boundary_sensitivity() -> pd.DataFrame:
    t0 = time.time()
    print("=== 1. ACI Boundary Convention Sensitivity (LightGBM, PT-fixed, k=1, 3 seeds) ===", flush=True)
    cv2 = pd.read_csv(NR / "conformal_v2.csv")
    aci_r3 = pd.read_csv(R3 / "aci_reconciled_r3.csv", dtype={"k_update": str})

    rows = []
    tot_p41_pass = 0
    tot_p41_all = 0
    for ds in DATASETS:
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        cycles = d["cycle"].values
        grps = d["grp"].values
        n0 = CUTOFFS[ds]
        tr = np.where(cycles <= n0)[0]
        te = np.where(cycles > n0)[0]
        te_ord = te[np.lexsort((cycles[te], cells[te]))]
        y_te = y[te_ord]
        c_te = cells[te_ord]
        n_cells = int(len(np.unique(c_te)))

        agg = {m: {"hits": [], "qs": [], "inf": [], "emp": [], "fin_hits": []}
               for m in ("Static_P2", "Original_ACI", "Finite_Width_ACI")}
        p41_pass = 0
        p41_tot = 0

        wm1 = WIN - 1
        insort = bisect.insort
        bleft = bisect.bisect_left

        for s_rep in (0, 1, 2):
            pt, ca = _split_cal(cells[tr], grps[tr], "P2", seed=s_rep)
            mdl = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr[pt]], y[tr[pt]])
            res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
            preds_te = mdl.predict(X[te_ord])
            df_te = pd.DataFrame({"cell": c_te, "err": np.abs(y_te - preds_te)})
            cgroups = [(c, g["err"].values) for c, g in df_te.groupby("cell", sort=False)]

            lvl_static = min(1.0, np.ceil((len(res_cal) + 1) * (1.0 - ALPHA)) / len(res_cal))
            q_static = float(np.quantile(res_cal, lvl_static))
            q_grid = np.quantile(res_cal, (np.arange(WIN) + 0.5) / WIN).tolist()
            q_grid_s = sorted(q_grid)

            for _, errs in cgroups:
                n_e = len(errs)

                # Static_P2
                st_h = (errs <= q_static).astype(float)
                agg["Static_P2"]["hits"].append(st_h)
                agg["Static_P2"]["qs"].append(np.full(n_e, q_static))
                agg["Static_P2"]["inf"].append(np.zeros(n_e, dtype=bool))
                agg["Static_P2"]["emp"].append(np.zeros(n_e, dtype=bool))
                agg["Static_P2"]["fin_hits"].append(st_h)

                # Original_ACI (unclipped Gibbs-Candes with identical rolling 200-sample buffer)
                alpha_t = ALPHA
                dq = deque(q_grid)
                sl = list(q_grid_s)
                updated_once = False
                oh = np.empty(n_e)
                oq = np.empty(n_e)
                oi = np.zeros(n_e, dtype=bool)
                oe = np.zeros(n_e, dtype=bool)
                ofh = []
                for t in range(n_e):
                    e = float(errs[t])
                    if alpha_t <= 0.0:
                        q = np.inf
                        is_inf = True
                        is_emp = False
                        hit = 1.0
                    elif alpha_t >= 1.0:
                        q = -np.inf
                        is_inf = False
                        is_emp = True
                        hit = 0.0
                    else:
                        is_inf = False
                        is_emp = False
                        if not updated_once:
                            q = q_static
                        else:
                            pos = (1.0 - alpha_t) * wm1
                            lo = int(pos)
                            hi = lo + 1 if lo < wm1 else wm1
                            frac = pos - lo
                            q = sl[lo] * (1.0 - frac) + sl[hi] * frac
                        hit = 1.0 if e <= q else 0.0
                        ofh.append(hit)
                    oh[t] = hit
                    oq[t] = q
                    oi[t] = is_inf
                    oe[t] = is_emp
                    alpha_t = alpha_t + GAMMA * (ALPHA - (1.0 - hit))
                    old = dq.popleft()
                    del sl[bleft(sl, old)]
                    dq.append(e)
                    insort(sl, e)
                    updated_once = True

                agg["Original_ACI"]["hits"].append(oh)
                agg["Original_ACI"]["qs"].append(oq)
                agg["Original_ACI"]["inf"].append(oi)
                agg["Original_ACI"]["emp"].append(oe)
                if ofh:
                    agg["Original_ACI"]["fin_hits"].append(np.array(ofh))

                err_rate = 1.0 - float(oh.mean())
                rhs = (max(ALPHA, 1.0 - ALPHA) + GAMMA) / (n_e * GAMMA)
                p41_tot += 1
                if abs(err_rate - ALPHA) <= rhs + 1e-12:
                    p41_pass += 1

                # Finite_Width_ACI (exact _sim_fast_aci clipped scheme)
                alpha_t = ALPHA
                dq = deque(q_grid)
                sl = list(q_grid_s)
                updated_once = False
                fh = np.empty(n_e)
                fq = np.empty(n_e)
                for t in range(n_e):
                    e = float(errs[t])
                    if not updated_once:
                        q = q_static
                    else:
                        lvl = 1.0 - alpha_t
                        if lvl >= 1.0:
                            q = sl[-1]
                        elif lvl <= 0.0:
                            q = 0.0
                        else:
                            pos = lvl * wm1
                            lo = int(pos)
                            hi = lo + 1 if lo < wm1 else wm1
                            frac = pos - lo
                            q = sl[lo] * (1.0 - frac) + sl[hi] * frac
                    hit = 1.0 if e <= q else 0.0
                    fh[t] = hit
                    fq[t] = q
                    alpha_t = min(0.999, max(0.001, alpha_t + GAMMA * (ALPHA - (1.0 - hit))))
                    old = dq.popleft()
                    del sl[bleft(sl, old)]
                    dq.append(e)
                    insort(sl, e)
                    updated_once = True
                agg["Finite_Width_ACI"]["hits"].append(fh)
                agg["Finite_Width_ACI"]["qs"].append(fq)
                agg["Finite_Width_ACI"]["inf"].append(np.zeros(n_e, dtype=bool))
                agg["Finite_Width_ACI"]["emp"].append(np.zeros(n_e, dtype=bool))
                agg["Finite_Width_ACI"]["fin_hits"].append(fh)

        assert p41_pass == p41_tot, f"Prop 4.1 failed on {ds}: {p41_pass}/{p41_tot}"
        tot_p41_pass += p41_pass
        tot_p41_all += p41_tot

        # Parity checks against canonical CSVs
        ref_s20 = cv2[(cv2["dataset"] == ds) & (cv2["model"] == "LightGBM") & (cv2["cal_mode"] == "P2") & (cv2["test_protocol"] == "PT-fixed")].iloc[0]
        ref_aci = aci_r3[(aci_r3["dataset"] == ds) & (aci_r3["protocol"] == "PT_fixed") & (aci_r3["model"] == "LightGBM") & (aci_r3["feedback_mode"] == "sparse_periodic") & (aci_r3["k_update"] == "1")].iloc[0]

        for mname in ("Static_P2", "Original_ACI", "Finite_Width_ACI"):
            h = np.concatenate(agg[mname]["hits"])
            q = np.concatenate(agg[mname]["qs"])
            inf = np.concatenate(agg[mname]["inf"])
            emp = np.concatenate(agg[mname]["emp"])
            fh_arr = np.concatenate(agg[mname]["fin_hits"])
            fin_q = q[np.isfinite(q) & (q >= 0)]
            cov = 100.0 * float(h.mean())
            fcov = 100.0 * float(fh_arr.mean())
            fw = float(np.mean(2.0 * fin_q))
            ir = 100.0 * float(inf.mean())
            er = 100.0 * float(emp.mean())

            if mname == "Static_P2":
                assert abs(cov - float(ref_s20["coverage_pct"])) < 0.01, f"Static parity fail {ds}: {cov} vs {ref_s20['coverage_pct']}"
                assert abs(fw - float(ref_s20["width"])) < 0.01, f"Static W parity fail {ds}: {fw} vs {ref_s20['width']}"
            elif mname == "Finite_Width_ACI":
                assert abs(cov - float(ref_aci["cov_pooled_3seed"])) < 0.01, f"Finite ACI parity fail {ds}: {cov} vs {ref_aci['cov_pooled_3seed']}"
                assert abs(fw - float(ref_aci["width_3seed"])) < 0.01, f"Finite ACI W parity fail {ds}: {fw} vs {ref_aci['width_3seed']}"

            rows.append({
                "dataset": ds,
                "n_cells": n_cells,
                "n_te_rows": int(len(te_ord)),
                "method": mname,
                "cov_pooled_3seed": round(cov, 4),
                "fin_cond_cov_3seed": round(fcov, 4),
                "fin_mean_width_3seed": round(fw, 4),
                "inf_rate_pct": round(ir, 4),
                "empty_rate_pct": round(er, 4),
                "prop41_pass": p41_pass if mname == "Original_ACI" else -1,
                "prop41_total": p41_tot if mname == "Original_ACI" else -1,
            })
            print(f"  {ds.upper():4s} {mname:16s}: cov={cov:5.1f}% | fin_cov={fcov:5.1f}% | fin_W={fw:5.2f} | inf={ir:5.1f}% | emp={er:5.3f}%", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "aci_boundary_sensitivity_r16.csv", index=False)
    print(f"  PASS: Prop 4.1 holds on {tot_p41_pass}/{tot_p41_all} cell-seed trajectories! ({time.time()-t0:.1f}s)\n", flush=True)
    return df


def run_cutoff_common_cells() -> pd.DataFrame:
    t0 = time.time()
    print("=== 2. Common-Cell Cutoff Survivorship Sensitivity (48 rows, exact Table S8 parity) ===", flush=True)
    fct = pd.read_csv(NR / "fixed_cycle_temporal.csv")
    rows = []
    max_diff_pt = 0.0
    max_diff_p2 = 0.0
    n_deficits_all = 0
    n_deficits_com = 0

    for ds in DATASETS:
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        cycles = d["cycle"].values
        cuts = sorted(int(c) for c in fct[fct["dataset"] == ds]["N0"].unique())
        surv_sets = [set(cells[cycles > c]) for c in cuts]
        common_cells = set.intersection(*surv_sets)
        common_mask = np.isin(cells, list(common_cells))
        n_total_cells = int(len(np.unique(cells)))

        # Fit P2 5-fold once per model using exact build() + seed=100 cell shuffle from run_tabular_experiments.py
        p_p2_all = {}
        u = np.asarray(d["cell"].unique(), dtype=object).copy()
        np.random.default_rng(100).shuffle(u)
        cfold = d["cell"].map({c_: i for i, c_ in enumerate(u)}).values % 5
        for m in MODELS_TAB:
            pred = np.full(len(d), np.nan)
            for k in range(5):
                ftr, fte = (cfold != k), (cfold == k)
                pred[fte] = build(m, DEFAULTS[m]).fit(X[ftr], y[ftr]).predict(X[fte])
            p_p2_all[m] = pred

        for c in cuts:
            tr = (cycles <= c)
            te_all = (cycles > c)
            te_com = te_all & common_mask
            n_cells_all = int(len(np.unique(cells[te_all])))
            for m in MODELS_TAB:
                p_fix = build(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te_all])
                # Map predictions on te_all back to full array for clean te_com indexing
                full_fix = np.full(len(d), np.nan)
                full_fix[te_all] = p_fix

                r_pt_all = float(np.sqrt(np.mean((full_fix[te_all] - y[te_all]) ** 2)))
                r_pt_com = float(np.sqrt(np.mean((full_fix[te_com] - y[te_com]) ** 2)))
                r_p2_all = float(np.sqrt(np.mean((p_p2_all[m][te_all] - y[te_all]) ** 2)))
                r_p2_com = float(np.sqrt(np.mean((p_p2_all[m][te_com] - y[te_com]) ** 2)))

                ref = fct[(fct["dataset"] == ds) & (fct["N0"] == c) & (fct["model"] == m)].iloc[0]
                d_pt = abs(r_pt_all - float(ref["rmse_PT_fixed"]))
                d_p2 = abs(r_p2_all - float(ref["rmse_P2_same_rows"]))
                max_diff_pt = max(max_diff_pt, d_pt)
                max_diff_p2 = max(max_diff_p2, d_p2)
                assert d_pt < 0.005, f"PT mismatch {ds} {c} {m}: {r_pt_all} vs {ref['rmse_PT_fixed']}"
                assert d_p2 < 0.005, f"P2 mismatch {ds} {c} {m}: {r_p2_all} vs {ref['rmse_P2_same_rows']}"

                if r_pt_all > r_p2_all:
                    n_deficits_all += 1
                if r_pt_com > r_p2_com:
                    n_deficits_com += 1

                rows.append({
                    "dataset": ds,
                    "N0": c,
                    "model": m,
                    "n_cells_total": n_total_cells,
                    "n_cells_all": n_cells_all,
                    "n_cells_common": len(common_cells),
                    "te_rows_all": int(te_all.sum()),
                    "te_rows_common": int(te_com.sum()),
                    "rmse_PT_all": round(r_pt_all, 6),
                    "rmse_PT_common": round(r_pt_com, 6),
                    "rmse_P2_all": round(r_p2_all, 6),
                    "rmse_P2_common": round(r_p2_com, 6),
                    "ratio_all": round(r_pt_all / r_p2_all, 6),
                    "ratio_common": round(r_pt_com / r_p2_com, 6),
                })

        print(f"  {ds.upper():4s} common={len(common_cells):3d}/{n_total_cells} cuts={cuts}", flush=True)
        for c in cuts:
            r = [x for x in rows if x["dataset"] == ds and x["N0"] == c and x["model"] == "LightGBM"][0]
            print(f"    N0={c:4d} LGBM: PT(all={r['rmse_PT_all']:.2f}, com={r['rmse_PT_common']:.2f}) P2(all={r['rmse_P2_all']:.2f}, com={r['rmse_P2_common']:.2f}) ratio(all={r['ratio_all']:.2f}x, com={r['ratio_common']:.2f}x)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cutoff_common_cells_r16.csv", index=False)
    assert n_deficits_all == 48 and n_deficits_com == 48
    print(f"  PASS: max_diff_PT={max_diff_pt:.6f}, max_diff_P2={max_diff_p2:.6f}, deficits all={n_deficits_all}/48 com={n_deficits_com}/48 ({time.time()-t0:.1f}s)\n", flush=True)
    return df


def run_lambda_star() -> pd.DataFrame:
    print("=== 3. MATR P3-Policy-LOGO Linear Weighting Reversal lambda* ===", flush=True)
    aut = pd.read_csv(NR / "matr_policy_autopsy.csv")
    N = int(aut["n_rows"].sum())
    U = int(len(aut))
    R_pool_L = float(np.sqrt(aut["se_LightGBM"].sum() / N))
    R_pool_R = float(np.sqrt(aut["se_Ridge"].sum() / N))
    R_bal_L = float(np.sqrt((aut["se_LightGBM"] / aut["n_rows"]).mean()))
    R_bal_R = float(np.sqrt((aut["se_Ridge"] / aut["n_rows"]).mean()))
    diff_pool_sq = R_pool_L ** 2 - R_pool_R ** 2
    diff_bal_sq = R_bal_L ** 2 - R_bal_R ** 2
    lam_star = diff_pool_sq / (diff_pool_sq - diff_bal_sq)
    R_lam_L = float(np.sqrt((1.0 - lam_star) * R_pool_L ** 2 + lam_star * R_bal_L ** 2))
    R_lam_R = float(np.sqrt((1.0 - lam_star) * R_pool_R ** 2 + lam_star * R_bal_R ** 2))
    assert abs(R_lam_L - R_lam_R) < 1e-12, f"Equality check failed: {R_lam_L} vs {R_lam_R}"

    df = pd.DataFrame([{
        "domain": "All cycles, F1",
        "N_rows": N,
        "U_policies": U,
        "R_pooled_lgbm": round(R_pool_L, 6),
        "R_pooled_ridge": round(R_pool_R, 6),
        "R_balanced_lgbm": round(R_bal_L, 6),
        "R_balanced_ridge": round(R_bal_R, 6),
        "lambda_star": round(lam_star, 6),
        "R_at_lambda_star": round(R_lam_L, 6),
        "abs_diff_at_lambda_star": abs(R_lam_L - R_lam_R),
    }])
    df.to_csv(OUT / "matr_policy_lambda_star_r16.csv", index=False)
    print(f"  PASS: lambda* = {lam_star:.6f} (R={R_lam_L:.6f}, |diff|={abs(R_lam_L - R_lam_R):.2e})\n", flush=True)
    return df


def main():
    t_all = time.time()
    run_aci_boundary_sensitivity()
    run_cutoff_common_cells()
    run_lambda_star()
    print(f"EXP_R16_ACI_AND_CONTROLS COMPLETE IN {time.time()-t_all:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
