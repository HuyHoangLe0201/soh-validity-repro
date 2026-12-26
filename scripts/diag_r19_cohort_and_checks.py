"""Revision 19 Targeted Diagnostics (no new architectures, no hyperparameter sweeps).

Outputs under scratch/new_results/major_rev_r19/:
  1. cohort_vs_self_factorial_r19.csv
     Disentangles individualized target-cell early history (C_self, D_self)
     from peer held-out cells in the same fold (C_peer, D_peer) and the
     combined held-out cohort (C_cohort, D_cohort) across all 4 datasets,
     both regimes (fixed_N0 seed=100, prop_late40 P2 seed=0), and both
     Ridge and LightGBM. Asserts exact parity (<1e-6 pp) with
     factorial_dominance_r17.csv for corners A, B, C_cohort, and D_cohort.
  2. r19_derived_verifications.json
     Deterministically verifies:
       - XJTU fixed-cycle 9/9 ranking reversals (Table S8a)
       - XJTU N0=150 1% fixed-budget re-reversal (Table S29b and S33c)
       - TJU 1% unrounded recovery vs. 80% threshold (Table S33c)
       - XJTU PT hypothetical out-of-range crossover p* (canonical + S9 rounded)
       - Table S24 17 LightGBM configs EqCell vs. Pooled and Hier-2L vs. EqCell
       - Table S24 exact m_cal, g_cal, n_cal_med, capped_folds across all 17 configs
       - Table S34(a) donor count reconciliation (elig_active vs elig_with_late vs used_don)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NR = SC / "new_results"
R2 = NR / "major_rev_r2"
R17 = NR / "major_rev_r17"
OUT = NR / "major_rev_r19"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, folds, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS, _split_cal, group_kfold_policy
from r2_exp01_donor_and_fixed_dose import cell_folds
from exp_r17_pnas_insights import _build_m, _prep_fixed_folds, _waterfill_alloc

DATASETS = ("matr", "hust", "xjtu", "tju")
MODELS = ("Ridge", "LightGBM")
BOOT_B = 4000
MAX_WORKERS = 4


def _boot_diff_ci(n_i: np.ndarray, sse_x: np.ndarray, sse_y: np.ndarray, B: int = BOOT_B, seed: int = 2026) -> tuple[float, float, float]:
    """Point estimate and 95% cell-cluster bootstrap CI for RMSE(x) - RMSE(y)."""
    m = len(n_i)
    ns0 = float(n_i.sum())
    pt = math.sqrt(float(sse_x.sum()) / ns0) - math.sqrt(float(sse_y.sum()) / ns0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    db = np.sqrt(sse_x[idx].sum(axis=1) / ns) - np.sqrt(sse_y[idx].sum(axis=1) / ns)
    return pt, float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))


def _boot_dominance_self(n_i, sA, sB, sCs, sDs, B: int = BOOT_B, seed: int = 2026) -> dict:
    m = len(n_i)
    ns0 = float(n_i.sum())
    rA = math.sqrt(float(sA.sum()) / ns0)
    rB = math.sqrt(float(sB.sum()) / ns0)
    rC = math.sqrt(float(sCs.sum()) / ns0)
    rD = math.sqrt(float(sDs.sum()) / ns0)
    L_pt = min(rB - rA, rD - rC)
    U_pt = max(abs(rC - rA), abs(rD - rB))
    G_pt = L_pt - U_pt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    rAb = np.sqrt(sA[idx].sum(axis=1) / ns)
    rBb = np.sqrt(sB[idx].sum(axis=1) / ns)
    rCb = np.sqrt(sCs[idx].sum(axis=1) / ns)
    rDb = np.sqrt(sDs[idx].sum(axis=1) / ns)
    Gb = np.minimum(rBb - rAb, rDb - rCb) - np.maximum(np.abs(rCb - rAb), np.abs(rDb - rBb))
    return {
        "L_stage_self": L_pt,
        "U_self": U_pt,
        "Gamma_self": G_pt,
        "Gamma_self_lo": float(np.percentile(Gb, 2.5)),
        "Gamma_self_hi": float(np.percentile(Gb, 97.5)),
    }


def _task_cohort_vs_self(args: tuple[str, str, str]) -> dict:
    ds, regime, model = args
    t0 = time.time()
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
    keys = ("A", "B", "C_self", "C_peer", "C_cohort", "D_self", "D_peer", "D_cohort")
    preds = {k: np.full(len(d), np.nan, dtype=float) for k in keys}

    # D_cohort uses all tr_mask rows across all cells (1 fit)
    preds["D_cohort"][te_mask] = _build_m(model, n_jobs=1).fit(X[tr_mask], y[tr_mask]).predict(X[te_mask])

    fold_te_sizes = []
    for _, te_idx in split_list:
        te_c = np.zeros(len(d), dtype=bool)
        te_c[te_idx] = True
        m_te_fold = te_c & te_mask
        if m_te_fold.sum() == 0:
            continue
        non_fold = ~te_c
        non_fold_early = non_fold & tr_mask
        cohort_early = te_c & tr_mask
        fold_cells = np.unique(cells[m_te_fold])
        fold_te_sizes.append(int(len(np.unique(cells[te_c]))))

        preds["A"][m_te_fold] = _build_m(model, n_jobs=1).fit(X[non_fold], y[non_fold]).predict(X[m_te_fold])
        preds["B"][m_te_fold] = _build_m(model, n_jobs=1).fit(X[non_fold_early], y[non_fold_early]).predict(X[m_te_fold])
        m_Cc = non_fold | cohort_early
        preds["C_cohort"][m_te_fold] = _build_m(model, n_jobs=1).fit(X[m_Cc], y[m_Cc]).predict(X[m_te_fold])

        # Per-cell self vs peer fits inside this fold
        for ci in fold_cells:
            is_ci = cells == ci
            m_ci_te = m_te_fold & is_ci
            if m_ci_te.sum() == 0:
                continue
            self_early = is_ci & tr_mask
            peer_early = cohort_early & (~is_ci)

            if self_early.sum() > 0:
                m_Cs = non_fold | self_early
                preds["C_self"][m_ci_te] = _build_m(model, n_jobs=1).fit(X[m_Cs], y[m_Cs]).predict(X[m_ci_te])
                m_Ds = non_fold_early | self_early
                preds["D_self"][m_ci_te] = _build_m(model, n_jobs=1).fit(X[m_Ds], y[m_Ds]).predict(X[m_ci_te])
            else:
                preds["C_self"][m_ci_te] = preds["A"][m_ci_te]
                preds["D_self"][m_ci_te] = preds["B"][m_ci_te]

            if peer_early.sum() > 0:
                m_Cp = non_fold | peer_early
                preds["C_peer"][m_ci_te] = _build_m(model, n_jobs=1).fit(X[m_Cp], y[m_Cp]).predict(X[m_ci_te])
                m_Dp = non_fold_early | peer_early
                preds["D_peer"][m_ci_te] = _build_m(model, n_jobs=1).fit(X[m_Dp], y[m_Dp]).predict(X[m_ci_te])
            else:
                preds["C_peer"][m_ci_te] = preds["A"][m_ci_te]
                preds["D_peer"][m_ci_te] = preds["B"][m_ci_te]

    for k in keys:
        assert np.all(np.isfinite(preds[k][te_mask])), f"NaN in {ds} {regime} {model} {k}"

    df_dict = {"cell": cells[te_mask]}
    for k in keys:
        df_dict[k] = (preds[k][te_mask] - y[te_mask]) ** 2
    df_c = pd.DataFrame(df_dict).groupby("cell").agg(
        n=("A", "size"), **{k: (k, "sum") for k in keys}
    ).reindex(te_cells)

    n_i = df_c["n"].values
    ns0 = float(n_i.sum())
    rmses = {k: math.sqrt(float(df_c[k].sum()) / ns0) for k in keys}

    # Verify exact parity with factorial_dominance_r17.csv
    dom = pd.read_csv(R17 / "factorial_dominance_r17.csv")
    ref = dom[(dom["dataset"] == ds) & (dom["regime"] == regime) & (dom["model"] == model)].iloc[0]
    for rk, mk in (("A", "A"), ("B", "B"), ("C", "C_cohort"), ("D", "D_cohort")):
        diff = abs(rmses[mk] - float(ref[rk]))
        assert diff < 1e-6, f"Parity FAIL {ds} {regime} {model} {mk}: {rmses[mk]:.8f} vs {float(ref[rk]):.8f} (diff={diff:.2e})"

    row = {
        "dataset": ds,
        "regime": regime,
        "N0": n0 if regime == "fixed_N0" else -1,
        "model": model,
        "n_test_cells": int(len(te_cells)),
        "mean_fold_cells": float(np.mean(fold_te_sizes)),
        "min_fold_cells": int(min(fold_te_sizes)),
        "max_fold_cells": int(max(fold_te_sizes)),
    }
    for k in keys:
        row[k] = rmses[k]

    contrasts = [
        ("C_self_minus_A", "C_self", "A"),
        ("C_peer_minus_A", "C_peer", "A"),
        ("C_cohort_minus_A", "C_cohort", "A"),
        ("D_self_minus_B", "D_self", "B"),
        ("D_peer_minus_B", "D_peer", "B"),
        ("D_cohort_minus_B", "D_cohort", "B"),
        ("B_minus_A", "B", "A"),
        ("D_self_minus_C_self", "D_self", "C_self"),
    ]
    for cname, kx, ky in contrasts:
        pt, lo, hi = _boot_diff_ci(n_i, df_c[kx].values, df_c[ky].values)
        row[cname] = pt
        row[f"{cname}_lo"] = lo
        row[f"{cname}_hi"] = hi

    row.update(_boot_dominance_self(n_i, df_c["A"].values, df_c["B"].values, df_c["C_self"].values, df_c["D_self"].values))
    row["elapsed_s"] = round(time.time() - t0, 2)
    print(
        f"  [{ds:4s} {regime:11s} {model:8s}] "
        f"A={rmses['A']:.3f} Cs={rmses['C_self']:.3f} Cp={rmses['C_peer']:.3f} Cc={rmses['C_cohort']:.3f} | "
        f"B={rmses['B']:.3f} Ds={rmses['D_self']:.3f} Dp={rmses['D_peer']:.3f} Dc={rmses['D_cohort']:.3f} | "
        f"G_self={row['Gamma_self']:+.3f} [{row['Gamma_self_lo']:+.3f},{row['Gamma_self_hi']:+.3f}] "
        f"({row['elapsed_s']:.1f}s)",
        flush=True,
    )
    return row


def run_derived_verifications() -> dict:
    print("=== 2. DERIVED VERIFICATIONS (ZERO NEW TRAINING EXCEPT XJTU PT) ===", flush=True)
    out = {}

    # 2.1 XJTU 9/9 fixed-cycle reversals (Table S8a)
    fc = pd.read_csv(NR / "fixed_cycle_temporal.csv")
    xj = fc[fc["dataset"].str.lower() == "xjtu"]
    rev_rows = []
    n_rev = 0
    for n0 in (100, 150, 200):
        g = xj[xj["N0"] == n0].set_index("model")
        r_p2 = float(g.loc["Ridge", "rmse_P2_same_rows"])
        r_pt = float(g.loc["Ridge", "rmse_PT_fixed"])
        for tm in ("LightGBM", "XGBoost", "RandomForest"):
            t_p2 = float(g.loc[tm, "rmse_P2_same_rows"])
            t_pt = float(g.loc[tm, "rmse_PT_fixed"])
            is_rev = (t_p2 < r_p2) and (t_pt > r_pt)
            if is_rev:
                n_rev += 1
            rev_rows.append({
                "N0": n0, "tree": tm,
                "tree_P2": t_p2, "ridge_P2": r_p2,
                "tree_PT_fixed": t_pt, "ridge_PT_fixed": r_pt,
                "reversed": bool(is_rev),
            })
    out["xjtu_fixed_cycle_reversals"] = {"count": n_rev, "total": 9, "details": rev_rows}
    print(f"  XJTU fixed-cycle reversals: {n_rev}/9", flush=True)

    # 2.2 XJTU 1% fixed-budget re-reversal (Table S29b and S33c) + TJU 1% threshold
    s29 = pd.read_csv(R2 / "fixed_cycle_dose_response.csv")
    s33 = pd.read_csv(R17 / "fine_dose_1pct_r17.csv")
    def _pair(df, ds, p):
        sub = df[(df["dataset"] == ds) & (np.isclose(df["p_late"], p))].set_index("model")
        return {
            "lgbm_rmse": float(sub.loc["LightGBM", "rmse_median"]),
            "ridge_rmse": float(sub.loc["Ridge", "rmse_median"]),
            "lgbm_rec": float(sub.loc["LightGBM", "rec_median_pct"]),
            "ridge_rec": float(sub.loc["Ridge", "rec_median_pct"]),
        }
    out["xjtu_1pct_rereversal"] = {
        "S29b_p00": _pair(s29, "xjtu", 0.0),
        "S29b_p01": _pair(s29, "xjtu", 0.01),
        "S29b_p05": _pair(s29, "xjtu", 0.05),
        "S29b_p10": _pair(s29, "xjtu", 0.10),
        "S33c_p00": _pair(s33, "xjtu", 0.0),
        "S33c_p01": _pair(s33, "xjtu", 0.01),
        "S33c_p05": _pair(s33, "xjtu", 0.05),
    }
    tju_1 = s33[(s33["dataset"] == "tju") & (s33["model"] == "LightGBM") & (np.isclose(s33["p_late"], 0.01))].iloc[0]
    out["tju_s33c_p01_threshold"] = {
        "rec_median_pct": float(tju_1["rec_median_pct"]),
        "p80_raw": float(tju_1["p80_raw"]),
        "below_80": bool(float(tju_1["rec_median_pct"]) < 80.0),
    }
    print(
        f"  XJTU 1% S29b: LGBM {out['xjtu_1pct_rereversal']['S29b_p01']['lgbm_rmse']:.4f} vs Ridge {out['xjtu_1pct_rereversal']['S29b_p01']['ridge_rmse']:.4f} | "
        f"S33c: LGBM {out['xjtu_1pct_rereversal']['S33c_p01']['lgbm_rmse']:.4f} vs Ridge {out['xjtu_1pct_rereversal']['S33c_p01']['ridge_rmse']:.4f} | "
        f"TJU 1% rec={tju_1['rec_median_pct']:.4f}% (p80={tju_1['p80_raw']})",
        flush=True,
    )

    # 2.3 XJTU PT hypothetical out-of-range crossover p*
    d, feats = load_ds("xjtu")
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    late = late_mask(d)
    tr, te = np.where(~late)[0], np.where(late)[0]
    ymin_tr = float(y[tr].min())
    below = y[te] < ymin_tr
    in_r = ~below
    p_act = float(below.mean())
    res_m = {}
    for m in ("Ridge", "LightGBM"):
        mdl = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr])
        pred = mdl.predict(X[te])
        res_m[m] = {
            "all": float(np.sqrt(np.mean((pred - y[te]) ** 2))),
            "in": float(np.sqrt(np.mean((pred[in_r] - y[te][in_r]) ** 2))),
            "below": float(np.sqrt(np.mean((pred[below] - y[te][below]) ** 2))),
        }
    r_in_R, r_out_R = res_m["Ridge"]["in"], res_m["Ridge"]["below"]
    r_in_L, r_out_L = res_m["LightGBM"]["in"], res_m["LightGBM"]["below"]
    p_star_canon = (r_in_R**2 - r_in_L**2) / ((r_out_L**2 - r_in_L**2) - (r_out_R**2 - r_in_R**2))
    p_star_s9_rnd = (2.65**2 - 2.37**2) / ((9.59**2 - 2.37**2) - (8.42**2 - 2.65**2))
    out["xjtu_pt_p_star"] = {
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "y_min_train": ymin_tr,
        "actual_below_share_pct": 100.0 * p_act,
        "canonical_seed0": res_m,
        "p_star_canonical_pct": 100.0 * p_star_canon,
        "p_star_s9_rounded_pct": 100.0 * p_star_s9_rnd,
    }
    print(f"  XJTU PT p*: canonical={100*p_star_canon:.2f}%, S9-rounded={100*p_star_s9_rnd:.2f}%, actual={100*p_act:.2f}%", flush=True)

    # 2.4 Table S24 17 LightGBM configs EqCell vs Pooled, Hier-2L vs EqCell, and m_cal/g_cal/truncation
    hc = pd.read_csv(R2 / "hierarchical_conformal_v2.csv")
    lgb_hc = hc[(hc["model"] == "LightGBM") & (hc["test_protocol"].isin(["P2", "P3_canonical", "P3_policy70", "PT"]))]
    piv = lgb_hc.pivot(index=["dataset", "test_protocol", "cal_mode"], columns="method", values=["cov_p10_cell", "mean_width", "interval_score"])
    d_ep_raw = piv[("cov_p10_cell", "Equal_Cell_Weighted")] - piv[("cov_p10_cell", "Pooled_Row")]
    d_ep_1dp = piv[("cov_p10_cell", "Equal_Cell_Weighted")].round(1) - piv[("cov_p10_cell", "Pooled_Row")].round(1)
    d_he_p10 = piv[("cov_p10_cell", "Hierarchical_TwoLayer")] - piv[("cov_p10_cell", "Equal_Cell_Weighted")]
    d_he_w = piv[("mean_width", "Hierarchical_TwoLayer")] - piv[("mean_width", "Equal_Cell_Weighted")]
    d_hp_is = piv[("interval_score", "Hierarchical_TwoLayer")] - piv[("interval_score", "Pooled_Row")]

    matched_mask = np.array([cm in ("P2", "P3_matched") and (tp == "P2" or cm == "P3_matched") for _, tp, cm in piv.index])
    mismatched_mask = ~matched_mask

    cal_audit = []
    for ds in DATASETS:
        d_ds, _ = load_ds(ds)
        cells = d_ds["cell"].values
        grps_can = d_ds["grp"].values
        grps_pol = d_ds["policy"].values if ds == "matr" else grps_can
        late = late_mask(d_ds)
        configs = [
            ("P2", "P2", list(folds(d_ds, "P2", 0)), grps_can),
            ("P3_canonical", "P3_matched", list(folds(d_ds, "P3", 0)), grps_can),
            ("P3_canonical", "P2", list(folds(d_ds, "P3", 0)), grps_can),
            ("PT", "P2", [(np.where(~late)[0], np.where(late)[0])], grps_can),
        ]
        if ds == "matr":
            configs.insert(2, ("P3_policy70", "P3_matched", list(group_kfold_policy(d_ds, 5, 0)), grps_pol))
        for tp, cm, sp, g_arr in configs:
            m_cals, g_cals, n_cals, capped = [], [], [], 0
            for k, (tr_i, te_i) in enumerate(sp):
                cm_key = "P3" if cm == "P3_matched" else "P2"
                if cm_key == "P3" and len(np.unique(g_arr[tr_i])) < 2:
                    continue
                pt_i, ca_i = _split_cal(cells[tr_i], g_arr[tr_i], cm_key, seed=k * 10)
                if pt_i is None:
                    continue
                mc = int(len(np.unique(cells[tr_i[ca_i]])))
                gc = int(len(np.unique(g_arr[tr_i[ca_i]])))
                m_cals.append(mc)
                g_cals.append(gc)
                n_cals.append(int(len(ca_i)))
                if (mc + 1.0) * 0.9 / mc >= 1.0:
                    capped += 1
            cal_audit.append({
                "dataset": ds, "test_protocol": tp, "cal_mode": cm,
                "n_folds": len(m_cals), "m_cal": m_cals, "g_cal": g_cals,
                "n_cal_med": int(np.median(n_cals)),
                "capped_folds": capped,
            })

    out["conformal_s24_audit"] = {
        "n_configs": int(len(piv)),
        "eqcell_vs_pooled_p10_raw": {"up": int((d_ep_raw > 0).sum()), "down": int((d_ep_raw < 0).sum()), "tie": int((d_ep_raw == 0).sum())},
        "eqcell_vs_pooled_p10_1dp": {"up": int((d_ep_1dp > 0).sum()), "down": int((d_ep_1dp < 0).sum()), "tie": int((d_ep_1dp == 0).sum())},
        "hier2l_vs_eqcell_p10_raw": {"up": int((d_he_p10 > 0).sum()), "down": int((d_he_p10 < 0).sum()), "tie": int((d_he_p10 == 0).sum())},
        "hier2l_vs_eqcell_width_raw": {"wider": int((d_he_w > 0).sum()), "narrower_or_eq": int((d_he_w <= 0).sum())},
        "hier2l_vs_pooled_is_matched_worse": f"{int((d_hp_is[matched_mask] > 0).sum())}/{int(matched_mask.sum())}",
        "hier2l_vs_pooled_is_mismatched_better": f"{int((d_hp_is[mismatched_mask] < 0).sum())}/{int(mismatched_mask.sum())}",
        "per_config_cal_counts": cal_audit,
    }
    print(
        f"  S24 audit: EqC vs Pool P10={out['conformal_s24_audit']['eqcell_vs_pooled_p10_1dp']}, "
        f"H2L vs EqC P10={out['conformal_s24_audit']['hier2l_vs_eqcell_p10_raw']}, "
        f"H2L vs EqC W={out['conformal_s24_audit']['hier2l_vs_eqcell_width_raw']}",
        flush=True,
    )

    # 2.5 Table S34(a) donor count reconciliation (elig_active vs elig_with_late vs contributing k_i>=1)
    don_rec = {}
    for ds in DATASETS:
        _, _, _, _, _, _, n0, _, _, _, f_info = _prep_fixed_folds(ds)
        ea_l, ewl_l, used_l, skipped_zero_l, skipped_nolate_l = [], [], [], [], []
        for fi in f_info:
            if len(fi["te_idx"]) == 0:
                continue
            n_e = len(fi["idx_early"])
            n_l = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
            donors = fi["elig_with_late"]
            caps = [len(fi["late_by_cell"][c]) for c in donors]
            alloc = _waterfill_alloc(caps, n_l)
            used = sum(1 for k in alloc if k > 0)
            ea_l.append(len(fi["elig_active"]))
            ewl_l.append(len(donors))
            used_l.append(used)
            skipped_zero_l.append(len(donors) - used)
            skipped_nolate_l.append(len(fi["elig_active"]) - len(donors))
        don_rec[ds] = {
            "N0": int(n0),
            "mean_elig_active": float(np.mean(ea_l)),
            "mean_elig_with_late": float(np.mean(ewl_l)),
            "mean_contributing_q1": float(np.mean(used_l)),
            "mean_skipped_no_post_cutoff": float(np.mean(skipped_nolate_l)),
            "mean_skipped_waterfill_zero": float(np.mean(skipped_zero_l)),
        }
        print(
            f"  S34a donors {ds.upper():4s}: elig_active={np.mean(ea_l):.1f}, "
            f"elig_with_late={np.mean(ewl_l):.1f}, contributing(k>=1)={np.mean(used_l):.1f} "
            f"(no_late={np.mean(skipped_nolate_l):.1f}, waterfill_0={np.mean(skipped_zero_l):.1f})",
            flush=True,
        )
    out["s34a_donor_reconciliation"] = don_rec
    return out


def main() -> None:
    t0 = time.time()
    print("=== 1. TARGET-CELL vs TARGET-COHORT FACTORIAL (C_self / C_peer / C_cohort) ===", flush=True)
    tasks = [(ds, reg, m) for ds in DATASETS for reg in ("fixed_N0", "prop_late40") for m in MODELS]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        rows = list(ex.map(_task_cohort_vs_self, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cohort_vs_self_factorial_r19.csv", index=False)
    print(f"Saved {len(df)} rows to cohort_vs_self_factorial_r19.csv\n", flush=True)

    ver = run_derived_verifications()
    (OUT / "r19_derived_verifications.json").write_text(json.dumps(ver, indent=2), encoding="utf-8")
    print(f"\nSaved r19_derived_verifications.json. Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
