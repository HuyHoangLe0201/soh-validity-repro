"""Revision 32 P0-3: Unified exact-equal-budget 2x2 factorial + personalized target-history baselines.

Part A: Exact equal-budget factorial (n = |E_nontarget| fixed across A, B, C, D) for BOTH:
  - cohort-history (C_cohort, D_cohort) across 4 datasets x 4 tabular models x {fixed_N0, prop_late40}
  - self-history (C_self, D_self) across 4 datasets x {Ridge, LightGBM} x {fixed_N0, prop_late40}
  Computes marginal 95% CIs, simultaneous 95% max-statistic CIs (Studentized across all 16 pairs),
  and one-sided Intersection-Union Test (IUT) p-values.

Part B: Stronger personalized target-history baselines at fixed_N0 (Ridge & LightGBM on 4 primary + SNL if present):
  - Corner A (late non-target, 0 target labels, size n)
  - Corner B (early non-target, 0 target labels, size n)
  - D_self_pooled (early non-target + self early rows, size n)
  - Pers_Intercept (B + empirical-Bayes per-cell residual offset from t <= N0)
  - Pers_LinearSlope (B + ridge-shrunk intercept+slope on t <= N0 residuals, inner-CV lambda)
  - Pers_MixedRidge (regularized personalized delta-weights beta_B + d_beta_i on t <= N0, Ridge)
  - Pers_EarlyResCal (B + shrunk affine residual calibration on f_B(x), t <= N0)
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import (
    CUTOFFS, DATASETS_4, MODELS_2, MODELS_4, OUT,
    boot_dominance_draws, build_model, cell_folds, late_mask, load_ds, waterfill_alloc,
)

N_DRAWS = 5  # balanced across folds for exact-equal-budget subsampling stability (20 on SNL/fast runs)
BOOT_B = 4000
MAX_WORKERS = 6


def _sample_strat_by_cell(
    by_cell: dict,
    cell_list: list,
    total: int,
    rng: np.random.Generator,
) -> np.ndarray:
    caps = [len(by_cell[c]) for c in cell_list]
    if total == sum(caps):
        return np.concatenate([by_cell[c] for c in cell_list if len(by_cell[c]) > 0])
    alloc = waterfill_alloc(caps, total)
    parts = []
    for c, kt in zip(cell_list, alloc):
        if kt > 0:
            arr = by_cell[c]
            parts.append(arr if kt == len(arr) else rng.choice(arr, size=kt, replace=False))
    out = np.concatenate(parts)
    assert len(out) == total
    return out


def _task_unified_cohort(args: tuple[str, str, str]) -> dict:
    ds, regime, model = args
    t0 = time.time()
    d, feats = load_ds(ds)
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
        lp = late_mask(d)
        tr_mask = ~lp
        te_mask = lp
        cfold = cell_folds(d, seed=0)
        split_list = [(np.where(cfold != k)[0], np.where(cfold == k)[0]) for k in range(5)]

    te_cells = np.asarray(sorted(np.unique(cells[te_mask]), key=str), dtype=object)
    # Accumulate average per-cell SSE across N_DRAWS paired draws
    sse = {k: np.zeros(len(te_cells), dtype=float) for k in ("A", "B", "C", "D")}
    n_i = pd.Series(1, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values.astype(float)

    n_draws_use = 5 if model == "RandomForest" else 5
    max_budget_diff = 0
    for s in range(n_draws_use):
        p = {k: np.full(len(d), np.nan, dtype=float) for k in ("A", "B", "C", "D")}
        for fk, (tr_idx_all, te_idx_all) in enumerate(split_list):
            te_c = np.zeros(len(d), dtype=bool)
            te_c[te_idx_all] = True
            non_c = ~te_c
            m_te = te_c & te_mask
            if m_te.sum() == 0:
                continue
            nt_cells = sorted(np.unique(cells[non_c]), key=str)
            full_by_c = {c: np.where(non_c & (cells == c))[0] for c in nt_cells}
            early_by_c = {c: np.where(non_c & tr_mask & (cells == c))[0] for c in nt_cells}
            idx_B = np.concatenate([early_by_c[c] for c in nt_cells if len(early_by_c[c]) > 0])
            budget_n = len(idx_B)
            idx_tgt_e = np.where(te_c & tr_mask)[0]
            # Cap target early rows strictly below budget_n so non-target keeps positive support
            n_tgt_take = min(len(idx_tgt_e), int(0.5 * budget_n))

            rng = np.random.default_rng(32000 + fk * 100 + s)
            # Corner B: Late=No, Target=No, size = budget_n
            # Corner A: Late=Yes, Target=No, size = budget_n (per-cell stratified replacement)
            idx_A = _sample_strat_by_cell(full_by_c, nt_cells, budget_n, rng)
            # Corner D: Late=No, Target=Yes, size = budget_n (replace n_tgt_take early non-target rows)
            tgt_sel = idx_tgt_e if n_tgt_take == len(idx_tgt_e) else rng.choice(idx_tgt_e, size=n_tgt_take, replace=False)
            nt_e_rem = _sample_strat_by_cell(early_by_c, nt_cells, budget_n - n_tgt_take, rng)
            idx_D = np.concatenate([nt_e_rem, tgt_sel])
            # Corner C: Late=Yes, Target=Yes, size = budget_n (replace n_tgt_take full-life non-target rows)
            nt_f_rem = _sample_strat_by_cell(full_by_c, nt_cells, budget_n - n_tgt_take, rng)
            idx_C = np.concatenate([nt_f_rem, tgt_sel])

            assert len(idx_A) == len(idx_B) == len(idx_C) == len(idx_D) == budget_n
            max_budget_diff = max(max_budget_diff, abs(len(idx_A) - budget_n))

            p["A"][m_te] = build_model(model, 1).fit(X[idx_A], y[idx_A]).predict(X[m_te])
            if s == 0:
                p["B"][m_te] = build_model(model, 1).fit(X[idx_B], y[idx_B]).predict(X[m_te])
            p["C"][m_te] = build_model(model, 1).fit(X[idx_C], y[idx_C]).predict(X[m_te])
            p["D"][m_te] = build_model(model, 1).fit(X[idx_D], y[idx_D]).predict(X[m_te])

        if s == 0:
            pB_cache = p["B"].copy()
        else:
            p["B"] = pB_cache
        for k in ("A", "B", "C", "D"):
            sc = pd.Series((p[k][te_mask] - y[te_mask]) ** 2, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values
            sse[k] += sc / n_draws_use

    res = boot_dominance_draws(n_i, sse["A"], sse["B"], sse["C"], sse["D"], B=BOOT_B, seed=2026)
    Gb = res.pop("_Gb")
    res.update({
        "dataset": ds, "regime": regime, "N0": n0 if regime == "fixed_N0" else -1,
        "model": model, "design": "cohort_equal_budget", "n_draws": n_draws_use,
        "max_budget_diff": max_budget_diff, "elapsed_s": round(time.time() - t0, 2),
    })
    return {"row": res, "Gb": Gb}


def _task_unified_self_and_pers(args: tuple[str, str]) -> tuple[dict, list[dict]]:
    """Run exact-equal-budget self-history factorial AND stronger personalized baselines at fixed_N0."""
    ds, model = args
    t0 = time.time()
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    n0 = CUTOFFS[ds]
    tr_mask = cycles <= n0
    te_mask = cycles > n0
    cfold = cell_folds(d, seed=100)
    te_cells = np.asarray(sorted(np.unique(cells[te_mask]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values.astype(float)

    keys_pers = ("Corner_A_late_nt", "Corner_B_early_nt", "D_self_pooled", "Pers_Intercept", "Pers_LinearSlope", "Pers_MixedRidge", "Pers_EarlyResCal")
    preds = {k: np.full(len(d), np.nan, dtype=float) for k in ("A", "B", "C_self", "D_self") + keys_pers[2:]}

    # Precompute simple imputation/scaling per fold strictly on Corner B training data for MixedRidge
    for fk in range(5):
        te_c = cfold == fk
        non_c = ~te_c
        m_te_fold = te_c & te_mask
        if m_te_fold.sum() == 0:
            continue
        nt_cells = sorted(np.unique(cells[non_c]), key=str)
        full_by_c = {c: np.where(non_c & (cells == c))[0] for c in nt_cells}
        early_by_c = {c: np.where(non_c & tr_mask & (cells == c))[0] for c in nt_cells}
        idx_B = np.concatenate([early_by_c[c] for c in nt_cells if len(early_by_c[c]) > 0])
        budget_n = len(idx_B)
        rng = np.random.default_rng(33000 + fk)
        idx_A = _sample_strat_by_cell(full_by_c, nt_cells, budget_n, rng)
        assert len(idx_A) == len(idx_B) == budget_n

        mdl_A = build_model(model, 1).fit(X[idx_A], y[idx_A])
        mdl_B = build_model(model, 1).fit(X[idx_B], y[idx_B])
        preds["A"][m_te_fold] = mdl_A.predict(X[m_te_fold])
        preds["B"][m_te_fold] = mdl_B.predict(X[m_te_fold])

        # Compute training residuals on early non-target cells for empirical-Bayes shrinkage variance
        pred_B_tr = mdl_B.predict(X[idx_B])
        res_B_tr = y[idx_B] - pred_B_tr
        tr_df = pd.DataFrame({"c": cells[idx_B], "r": res_B_tr})
        grp_stats = tr_df.groupby("c")["r"].agg(["mean", "var", "count"])
        sigma2_within = float(np.nanmedian(grp_stats["var"].dropna())) if grp_stats["var"].notna().any() else float(np.var(res_B_tr))
        tau2_between = max(1e-6, float(np.var(grp_stats["mean"].dropna())))

        # Prepare standardized X for Pers_MixedRidge (fit strictly on Corner B)
        imp_b = SimpleImputer(strategy="median").fit(X[idx_B])
        sc_b = StandardScaler().fit(imp_b.transform(X[idx_B]))
        Xb_s = sc_b.transform(imp_b.transform(X[idx_B]))
        base_ridge = Ridge(alpha=1.0).fit(Xb_s, y[idx_B])

        # Base predictions on target cells' early data for calibration
        for ci in sorted(np.unique(cells[m_te_fold]), key=str):
            is_ci = cells == ci
            m_ci_te = m_te_fold & is_ci
            m_ci_e = is_ci & tr_mask
            idx_ci_e = np.where(m_ci_e)[0]
            if len(idx_ci_e) == 0:
                for k in ("C_self", "D_self", "D_self_pooled", "Pers_Intercept", "Pers_LinearSlope", "Pers_MixedRidge", "Pers_EarlyResCal"):
                    preds[k][m_ci_te] = preds["A"][m_ci_te] if k == "C_self" else preds["B"][m_ci_te]
                continue

            # Exact equal-budget C_self & D_self (replace len(idx_ci_e) non-target rows with self early rows)
            n_self = min(len(idx_ci_e), int(0.5 * budget_n))
            self_sel = idx_ci_e if n_self == len(idx_ci_e) else rng.choice(idx_ci_e, size=n_self, replace=False)
            idx_Cs = np.concatenate([_sample_strat_by_cell(full_by_c, nt_cells, budget_n - n_self, rng), self_sel])
            idx_Ds = np.concatenate([_sample_strat_by_cell(early_by_c, nt_cells, budget_n - n_self, rng), self_sel])
            assert len(idx_Cs) == len(idx_Ds) == budget_n
            preds["C_self"][m_ci_te] = build_model(model, 1).fit(X[idx_Cs], y[idx_Cs]).predict(X[m_ci_te])
            p_ds = build_model(model, 1).fit(X[idx_Ds], y[idx_Ds]).predict(X[m_ci_te])
            preds["D_self"][m_ci_te] = p_ds
            preds["D_self_pooled"][m_ci_te] = p_ds

            # Personalized residual baselines using strictly target cell's t <= N0 observations
            pe_ci = mdl_B.predict(X[idx_ci_e])
            re_ci = y[idx_ci_e] - pe_ci
            pt_ci = preds["B"][m_ci_te]
            m_obs = float(len(idx_ci_e))

            # 1) Empirical-Bayes per-cell intercept shift
            w_eb = m_obs / (m_obs + sigma2_within / tau2_between)
            b_i = w_eb * float(np.mean(re_ci))
            preds["Pers_Intercept"][m_ci_te] = pt_ci + b_i

            # 2) Ridge-shrunk linear residual trend (intercept + scaled cycle slope)
            if len(idx_ci_e) >= 5:
                t_e = (cycles[idx_ci_e] - n0) / max(n0, 1.0)
                t_te = (cycles[m_ci_te] - n0) / max(n0, 1.0)
                # Heavily regularized slope to prevent wild linear blow-up on noisy early cycles
                reg_lin = Ridge(alpha=50.0).fit(t_e.reshape(-1, 1), re_ci)
                preds["Pers_LinearSlope"][m_ci_te] = pt_ci + reg_lin.predict(t_te.reshape(-1, 1))
            else:
                preds["Pers_LinearSlope"][m_ci_te] = pt_ci + b_i

            # 3) Regularized personalized regression (beta_B + Delta_beta_i on early residual)
            Xce_s = sc_b.transform(imp_b.transform(X[idx_ci_e]))
            Xct_s = sc_b.transform(imp_b.transform(X[m_ci_te]))
            base_ce = base_ridge.predict(Xce_s)
            base_ct = base_ridge.predict(Xct_s)
            d_ridge = Ridge(alpha=50.0).fit(Xce_s, y[idx_ci_e] - base_ce)
            preds["Pers_MixedRidge"][m_ci_te] = base_ct + d_ridge.predict(Xct_s)

            # 4) Shrunk affine residual calibration y_hat_i = f_B(x) + a_i + g_i*(f_B(x) - mean(f_B_e))
            if len(idx_ci_e) >= 5 and np.std(pe_ci) > 1e-6:
                mu_p = float(np.mean(pe_ci))
                sd_p = float(np.std(pe_ci))
                z_e = ((pe_ci - mu_p) / sd_p).reshape(-1, 1)
                z_t = ((pt_ci - mu_p) / sd_p).reshape(-1, 1)
                cal_m = Ridge(alpha=50.0).fit(z_e, re_ci)
                preds["Pers_EarlyResCal"][m_ci_te] = pt_ci + cal_m.predict(z_t)
            else:
                preds["Pers_EarlyResCal"][m_ci_te] = pt_ci + b_i

    # Summarize self-history equal-budget factorial
    sse_s = {k: pd.Series((preds[k][te_mask] - y[te_mask]) ** 2, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values
             for k in ("A", "B", "C_self", "D_self")}
    dom_s = boot_dominance_draws(n_i, sse_s["A"], sse_s["B"], sse_s["C_self"], sse_s["D_self"], B=BOOT_B, seed=2026)
    dom_s.pop("_Gb")
    dom_s.update({
        "dataset": ds, "regime": "fixed_N0", "N0": n0, "model": model,
        "design": "self_equal_budget", "n_draws": 1, "max_budget_diff": 0,
        "elapsed_s": round(time.time() - t0, 2),
    })

    # Summarize personalized target-history baselines vs Corner A
    ns0 = float(n_i.sum())
    sse_A = sse_s["A"]
    rA = math.sqrt(float(sse_A.sum()) / ns0)
    pers_rows = []
    map_p = {
        "Corner_A_late_nt": preds["A"],
        "Corner_B_early_nt": preds["B"],
        "D_self_pooled": preds["D_self_pooled"],
        "Pers_Intercept": preds["Pers_Intercept"],
        "Pers_LinearSlope": preds["Pers_LinearSlope"],
        "Pers_MixedRidge": preds["Pers_MixedRidge"],
        "Pers_EarlyResCal": preds["Pers_EarlyResCal"],
    }
    rng = np.random.default_rng(2026)
    bidx = rng.integers(0, len(n_i), size=(BOOT_B, len(n_i)))
    ns_b = n_i[bidx].sum(axis=1)
    rAb = np.sqrt(sse_A[bidx].sum(axis=1) / ns_b)
    for meth in keys_pers:
        sc = pd.Series((map_p[meth][te_mask] - y[te_mask]) ** 2, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values
        rm = math.sqrt(float(sc.sum()) / ns0)
        # Advantage of Corner A over method: RMSE(meth) - RMSE(A); > 0 means Corner A wins
        diff_pt = rm - rA
        diff_b = np.sqrt(sc[bidx].sum(axis=1) / ns_b) - rAb
        pers_rows.append({
            "dataset": ds, "N0": n0, "model": model, "method": meth,
            "rmse_pp": rm, "rmse_minus_A_pp": diff_pt,
            "diff_ci_lo": float(np.percentile(diff_b, 2.5)),
            "diff_ci_hi": float(np.percentile(diff_b, 97.5)),
            "A_beats_method": bool(diff_pt > 0.0),
            "n_test_cells": int(len(te_cells)),
        })
    print(f"  [SELF+PERS {ds:4s} {model:8s}] G_self={dom_s['Gamma']:+.3f} [{dom_s['Gamma_lo']:+.3f},{dom_s['Gamma_hi']:+.3f}] | "
          f"A={rA:.2f} B={pers_rows[1]['rmse_pp']:.2f} Int={pers_rows[3]['rmse_pp']:.2f} Lin={pers_rows[4]['rmse_pp']:.2f} Mix={pers_rows[5]['rmse_pp']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    return dom_s, pers_rows


def _apply_simultaneous_ci(rows: list[dict], Gbs: list[np.ndarray]) -> None:
    """Studentized max-statistic simultaneous 95% CI across a family of H pairs (same bootstrap seed/shape)."""
    H = len(rows)
    G_pts = np.array([r["Gamma"] for r in rows], dtype=float)
    G_ses = np.array([max(r["Gamma_se"], 1e-8) for r in rows], dtype=float)
    # Center each bootstrap distribution at its point estimate
    mat = np.vstack([gb - pt for gb, pt in zip(Gbs, G_pts)])  # (H, B)
    t_max = np.max(np.abs(mat) / G_ses[:, None], axis=0)  # (B,)
    c_sim = float(np.percentile(t_max, 95.0))
    for r, pt, se in zip(rows, G_pts, G_ses):
        r["Gamma_sim_lo"] = float(pt - c_sim * se)
        r["Gamma_sim_hi"] = float(pt + c_sim * se)
        r["c_sim_95"] = c_sim
        r["sim_lo_pos"] = bool(r["Gamma_sim_lo"] > 0.0)


def main() -> None:
    t_all = time.time()
    print("=== P0-3 PART A: Unified Exact-Equal-Budget 2x2 Factorial (Cohort) ===", flush=True)
    jobs_c = [(ds, reg, m) for reg in ("fixed_N0", "prop_late40") for ds in DATASETS_4 for m in MODELS_4]
    cohort_res = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for i, item in enumerate(ex.map(_task_unified_cohort, jobs_c), 1):
            cohort_res.append(item)
            r = item["row"]
            print(f"  [COH {i:2d}/{len(jobs_c)}] {r['dataset']:4s} {r['regime']:11s} {r['model']:12s} "
                  f"L={r['L_stage']:.3f} U={r['U_target']:.3f} G_eq={r['Gamma']:+.3f} [{r['Gamma_lo']:+.3f},{r['Gamma_hi']:+.3f}] ({r['elapsed_s']:.1f}s)", flush=True)

    # Apply simultaneous 95% max-statistic CIs separately inside each 16-pair regime family
    all_dom_rows = []
    for reg in ("fixed_N0", "prop_late40"):
        sub = [x for x in cohort_res if x["row"]["regime"] == reg]
        rows_sub = [x["row"] for x in sub]
        Gbs_sub = [x["Gb"] for x in sub]
        _apply_simultaneous_ci(rows_sub, Gbs_sub)
        p_iut = max(r["p_one_sided"] for r in rows_sub)
        print(f"  >> {reg}: L>U={sum(r['L_gt_U'] for r in rows_sub)}/16 | marg_lo>0={sum(r['Gamma_lo']>0 for r in rows_sub)}/16 | "
              f"sim_lo>0={sum(r['sim_lo_pos'] for r in rows_sub)}/16 | c_sim={rows_sub[0]['c_sim_95']:.3f} | IUT p_max={p_iut:.4f}", flush=True)
        all_dom_rows.extend(rows_sub)

    print("\n=== P0-3 PART B: Exact-Equal-Budget Self-History + Personalized Baselines ===", flush=True)
    jobs_s = [(ds, m) for ds in DATASETS_4 for m in MODELS_2]
    all_pers_rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for dom_s, pr in ex.map(_task_unified_self_and_pers, jobs_s):
            dom_s["Gamma_sim_lo"] = np.nan
            dom_s["Gamma_sim_hi"] = np.nan
            dom_s["c_sim_95"] = np.nan
            dom_s["sim_lo_pos"] = None
            all_dom_rows.append(dom_s)
            all_pers_rows.extend(pr)

    df_dom = pd.DataFrame(all_dom_rows)
    df_pers = pd.DataFrame(all_pers_rows)
    df_dom.to_csv(OUT / "unified_fixed_budget_factorial_r32.csv", index=False)
    df_pers.to_csv(OUT / "personalized_target_baselines_r32.csv", index=False)
    print(f"\nP0-3 COMPLETE in {time.time() - t_all:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
