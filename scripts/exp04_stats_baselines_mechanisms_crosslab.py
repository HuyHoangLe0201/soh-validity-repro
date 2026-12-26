"""Phase 2 (P0 + P1):
1. stat_canonical_reconciled.csv     -- Exact enum (U<=16) vs MC 200k sign-flip on canonical NPZ predictions
2. matr_batch_policy_breakdown.csv   -- MATR batch x policy cell counts, RMSE, policy wins
3. stat_batch_corr_sensitivity.csv   -- Empirical within-batch/batch-block randomization + MC rho_batch simulation
4. diagnostic_baselines.csv          -- TrainMean, CycleOnly_Ridge/LGBM, LinearDegradTrend, LastObservedSOH,
                                        EarlyLifeLinearFit, CellID_Plus_Cycle (valid info sets only!)
5. survivorship_matched_cohort.csv   -- Retrospective matched-cohort reweighting (MATR, TJU, XJTU, HUST neg ctrl)
6. predict_q0_from_f1.csv            -- Direct prediction of Q0_i from F1 under P0 & P2
7. cross_lab_feature_diagnostics.csv -- Shared-feature unit/variance/support audit across labs
8. cross_lab_harmonization_audit.csv -- 3 configs: Original, Dimensionless Physical, Matched Robust

Outputs strictly under scratch/new_results/major_rev/.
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

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev"
WF_DIR = SC / "new_results" / "wf_frames"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, H_F1, folds, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS, _split_cal, fit_pred_res_lgbm, group_kfold_policy

DATASETS = ("matr", "hust", "xjtu", "tju")


def signflip_test(diffs: np.ndarray, n_mc: int = 200000, seed: int = 0) -> tuple[float, str, int]:
    """Exact enumeration for U<=16 nonzero units; Monte Carlo 200k random sign assignments otherwise."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.abs(d) > 1e-15]
    u = len(d)
    if u == 0:
        return 1.0, "degenerate_zero", 0
    obs = abs(float(np.sum(d)))
    if u <= 16:
        # Exact enumeration over all 2^U Rademacher sign assignments
        n_tot = 1 << u
        # Vectorized via bit masks in chunks
        bits = (np.arange(n_tot, dtype=np.uint32)[:, None] >> np.arange(u, dtype=np.uint32)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        sums = np.abs(signs @ d)
        p = float(np.mean(sums >= obs - 1e-12))
        return p, "exact_enum", n_tot
    rng = np.random.default_rng(seed)
    # Chunked MC to keep memory small
    chunk = 50000
    ge = 0
    for start in range(0, n_mc, chunk):
        m = min(chunk, n_mc - start)
        s = rng.choice((-1.0, 1.0), size=(m, u))
        ge += int(np.sum(np.abs(s @ d) >= obs - 1e-12))
    p = float((ge + 1) / (n_mc + 1))
    return p, "monte_carlo_200k", n_mc


def kish_geff(diffs: np.ndarray) -> float:
    d = np.abs(np.asarray(diffs, dtype=float))
    denom = float(np.sum(d ** 2))
    return float((np.sum(d) ** 2) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# 1. CANONICAL STATISTICAL RECONCILIATION & BATCH-CORRELATION SENSITIVITY
# ---------------------------------------------------------------------------
def run_stats_and_sensitivity():
    t0 = time.time()
    print("=== 1. CANONICAL STATS, MATR BATCH BREAKDOWN & BATCH-CORR SENSITIVITY ===", flush=True)
    npz_path = OUT / "canonical_late40_preds.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}; run exp01 first.")
    Z = np.load(npz_path, allow_pickle=True)

    rec_rows = []
    for ds in DATASETS:
        y = Z[f"{ds}__y_late"]
        cells = Z[f"{ds}__cell_late"]
        for prot in ("P0", "P2", "P3_canonical", "PT"):
            pl = Z[f"{ds}__{prot}__LightGBM"]
            pr = Z[f"{ds}__{prot}__Ridge"]
            rmse_l = float(np.sqrt(np.mean((pl - y) ** 2)))
            rmse_r = float(np.sqrt(np.mean((pr - y) ** 2)))
            d_se = (pl - y) ** 2 - (pr - y) ** 2
            # Cell-level total SE differences
            df = pd.DataFrame({"cell": cells, "d_se": d_se, "se_l": (pl - y) ** 2, "se_r": (pr - y) ** 2})
            cell_d = df.groupby("cell")["d_se"].sum().values
            p_val, method, n_draws = signflip_test(cell_d, n_mc=200000, seed=42)
            # Also unit-level RMSE difference per cell
            cg = df.groupby("cell")[["se_l", "se_r"]].mean().pow(0.5)
            cell_dr = (cg["se_l"] - cg["se_r"]).values
            p_rm, meth_rm, _ = signflip_test(cell_dr, n_mc=200000, seed=43)
            rec_rows.append({
                "dataset": ds, "protocol": prot, "unit": "cell",
                "U": len(cell_d), "lgbm_rmse": round(rmse_l, 4), "ridge_rmse": round(rmse_r, 4),
                "delta_L_minus_R": round(rmse_l - rmse_r, 4),
                "p_pooled_se_signflip": p_val, "p_cell_rmse_signflip": p_rm,
                "inference_method": method, "n_assignments_or_draws": n_draws,
                "g_eff_se": round(kish_geff(cell_d), 2),
                "g_eff_rmse": round(kish_geff(cell_dr), 2),
            })
            print(f"  {ds:4s} {prot:12s}: L-R={rmse_l-rmse_r:+.3f} (L={rmse_l:.2f}, R={rmse_r:.2f}) U={len(cell_d):3d} p_se={p_val:.2e} G_eff={kish_geff(cell_d):.1f} [{method}]", flush=True)

    # MATR 70-policy canonical (5-fold GroupKFold & LOGO)
    y_m = Z["matr__y_late"]
    pol_m = Z["matr__policy_late"]
    grp_m = Z["matr__grp_late"]  # batch
    d_matr, _ = load_ds("matr")
    pol_batch_map = d_matr.groupby("policy")["batch"].unique().to_dict()

    for ptag in ("P3_policy70_gkf5", "P3_policy70_logo"):
        if f"matr__{ptag}__LightGBM" not in Z:
            continue
        pl = Z[f"matr__{ptag}__LightGBM"]
        pr = Z[f"matr__{ptag}__Ridge"]
        dfp = pd.DataFrame({
            "policy": pol_m, "batch": grp_m,
            "se_l": (pl - y_m) ** 2, "se_r": (pr - y_m) ** 2,
        })
        pol_sum = dfp.groupby("policy")[["se_l", "se_r"]].sum()
        pol_mean = dfp.groupby("policy")[["se_l", "se_r"]].mean().pow(0.5)
        d_se = (pol_sum["se_l"] - pol_sum["se_r"]).values
        d_rm = (pol_mean["se_l"] - pol_mean["se_r"]).values
        p_se, meth, nd = signflip_test(d_se, 200000, 44)
        p_rm, _, _ = signflip_test(d_rm, 200000, 45)
        rmse_l = float(np.sqrt(np.mean((pl - y_m) ** 2)))
        rmse_r = float(np.sqrt(np.mean((pr - y_m) ** 2)))
        wins_l = int((pol_mean["se_l"] < pol_mean["se_r"]).sum())
        top5 = float(100.0 * np.sort(pol_sum["se_l"].values)[-5:].sum() / pol_sum["se_l"].sum())
        top5_r = float(100.0 * np.sort(pol_sum["se_r"].values)[-5:].sum() / pol_sum["se_r"].sum())
        rec_rows.append({
            "dataset": "matr", "protocol": ptag, "unit": "policy",
            "U": len(pol_sum), "lgbm_rmse": round(rmse_l, 4), "ridge_rmse": round(rmse_r, 4),
            "delta_L_minus_R": round(rmse_l - rmse_r, 4),
            "p_pooled_se_signflip": p_se, "p_cell_rmse_signflip": p_rm,
            "inference_method": meth, "n_assignments_or_draws": nd,
            "g_eff_se": round(kish_geff(d_se), 2),
            "g_eff_rmse": round(kish_geff(d_rm), 2),
            "lgbm_policy_wins": wins_l,
            "macro_policy_lgbm": round(float(pol_mean["se_l"].mean()), 4),
            "macro_policy_ridge": round(float(pol_mean["se_r"].mean()), 4),
            "top5_se_share_lgbm": round(top5, 2),
            "top5_se_share_ridge": round(top5_r, 2),
        })
        print(
            f"  matr {ptag:16s}: pool L={rmse_l:.2f}/R={rmse_r:.2f} (p={p_se:.3f}, Geff={kish_geff(d_se):.1f}) | "
            f"macro L={pol_mean['se_l'].mean():.2f}/R={pol_mean['se_r'].mean():.2f} (p={p_rm:.2e}, wins={wins_l}/{len(pol_sum)})",
            flush=True,
        )
    pd.DataFrame(rec_rows).to_csv(OUT / "stat_canonical_reconciled.csv", index=False)

    # MATR batch x policy breakdown (using P3_policy70_logo if available else gkf5)
    ptag_use = "P3_policy70_logo" if "matr__P3_policy70_logo__LightGBM" in Z else "P3_policy70_gkf5"
    pl = Z[f"matr__{ptag_use}__LightGBM"]
    pr = Z[f"matr__{ptag_use}__Ridge"]
    dfb = pd.DataFrame({
        "batch": grp_m, "policy": pol_m, "cell": Z["matr__cell_late"],
        "se_l": (pl - y_m) ** 2, "se_r": (pr - y_m) ** 2,
    })
    b_rows = []
    shared_pol = sum(1 for p, bs in pol_batch_map.items() if len(bs) > 1)
    for b_id, g in dfb.groupby("batch"):
        pm = g.groupby("policy")[["se_l", "se_r"]].mean().pow(0.5)
        b_rows.append({
            "protocol_used": ptag_use,
            "batch": int(b_id),
            "n_late_rows": len(g),
            "n_cells": int(g["cell"].nunique()),
            "n_policies": int(g["policy"].nunique()),
            "n_policies_shared_across_batches_total": shared_pol,
            "pooled_rmse_lgbm": round(float(np.sqrt(g["se_l"].mean())), 3),
            "pooled_rmse_ridge": round(float(np.sqrt(g["se_r"].mean())), 3),
            "macro_policy_rmse_lgbm": round(float(pm["se_l"].mean()), 3),
            "macro_policy_rmse_ridge": round(float(pm["se_r"].mean()), 3),
            "lgbm_policy_wins": int((pm["se_l"] < pm["se_r"]).sum()),
            "se_share_of_total_lgbm_pct": round(float(100.0 * g["se_l"].sum() / dfb["se_l"].sum()), 2),
        })
    pd.DataFrame(b_rows).to_csv(OUT / "matr_batch_policy_breakdown.csv", index=False)
    print("  MATR batch breakdown:\n", pd.DataFrame(b_rows).to_string(index=False), flush=True)

    # Sensitivity: empirical within-batch stratified sign-flip + batch-block sign-flip + MC rho_batch sim
    sens_rows = []
    # Empirical MATR policy diffs stratified by dominant batch
    pol_dom_batch = dfb.groupby("policy")["batch"].agg(lambda s: s.mode().iloc[0])
    pol_dr = (dfb.groupby("policy")["se_l"].mean().pow(0.5) - dfb.groupby("policy")["se_r"].mean().pow(0.5))
    pol_dse = (dfb.groupby("policy")["se_l"].sum() - dfb.groupby("policy")["se_r"].sum())
    # Exact batch-level (G=3 -> 2^3=8 sign flips, min attainable p=0.25)
    b_dse = dfb.groupby("batch")[["se_l", "se_r"]].sum()
    p_batch_se, m_b, n_b = signflip_test((b_dse["se_l"] - b_dse["se_r"]).values)
    # Within-batch centered check: sign-flip per batch separately
    rng = np.random.default_rng(77)
    n_mc_s = 50000
    obs_dr = abs(float(pol_dr.sum()))
    obs_dse = abs(float(pol_dse.sum()))
    # Within-batch permutation of signs (identical distribution when independent, robust to batch mean shifts? No, preserves batch variance)
    batch_means_dr = pol_dr.groupby(pol_dom_batch).mean()
    pol_dr_cen = (pol_dr - pol_dom_batch.map(batch_means_dr)).values
    p_wb_cen_dr, _, _ = signflip_test(pol_dr_cen, n_mc=50000, seed=78)
    sens_rows.append({
        "kind": "empirical_matr", "structure": ptag_use, "rho_batch": np.nan,
        "test": "batch_level_signflip_SE_G3", "p_or_null_rej": p_batch_se,
        "note": f"exact_enum ({n_b} draws; floor=0.25)",
    })
    sens_rows.append({
        "kind": "empirical_matr", "structure": ptag_use, "rho_batch": np.nan,
        "test": "within_batch_centered_policy_RMSE_signflip", "p_or_null_rej": p_wb_cen_dr,
        "note": "removes batch mean shift before MC sign-flip (50k)",
    })

    # Monte Carlo intra-batch correlation simulation (null H0: true mean = 0)
    structures = [
        ("MATR_3batch_70pol", [22, 40, 8]),   # sum=70 policy cluster sizes matching MATR
        ("XJTU_6batch_55cell", [9, 9, 9, 9, 9, 10]),
    ]
    n_sim = 1000
    rng_sim = np.random.default_rng(2026)
    for sname, sizes in structures:
        n_tot = sum(sizes)
        b_idx = np.concatenate([[i] * sz for i, sz in enumerate(sizes)])
        n_b_grp = len(sizes)
        for rho in (0.0, 0.10, 0.25, 0.50):
            rej_sf = 0
            rej_bs = 0
            rej_batch_t = 0
            for _ in range(n_sim):
                u_b = rng_sim.normal(0.0, np.sqrt(rho), size=n_b_grp)
                e_i = rng_sim.normal(0.0, np.sqrt(1.0 - rho), size=n_tot)
                d = u_b[b_idx] + e_i
                # Fast t-approx / sign-flip surrogate (exact 2000 MC flips per sim)
                obs = abs(np.sum(d))
                # Vectorized 1000 sign flips
                flips = rng_sim.choice((-1.0, 1.0), size=(1000, n_tot))
                p_sf = (np.sum(np.abs(flips @ d) >= obs) + 1) / 1001.0
                if p_sf < 0.05:
                    rej_sf += 1
                # Unit-level bootstrap percentile 95% CI
                b_draws = d[rng_sim.integers(0, n_tot, size=(1000, n_tot))].mean(axis=1)
                lo, hi = np.percentile(b_draws, [2.5, 97.5])
                if lo > 0 or hi < 0:
                    rej_bs += 1
                # Batch-cluster t-test (df = n_b_grp - 1)
                bm = np.array([d[b_idx == bi].mean() for bi in range(n_b_grp)])
                if bm.std(ddof=1) > 0:
                    _, p_bt = stats.ttest_1samp(bm, 0.0)
                    if p_bt < 0.05:
                        rej_batch_t += 1
            sens_rows.append({
                "kind": "mc_null_sim_1000", "structure": sname, "rho_batch": rho,
                "test": "unit_signflip_type1", "p_or_null_rej": round(rej_sf / n_sim, 4),
                "note": "nominal=0.05",
            })
            sens_rows.append({
                "kind": "mc_null_sim_1000", "structure": sname, "rho_batch": rho,
                "test": "unit_bootstrap_type1", "p_or_null_rej": round(rej_bs / n_sim, 4),
                "note": "nominal=0.05",
            })
            sens_rows.append({
                "kind": "mc_null_sim_1000", "structure": sname, "rho_batch": rho,
                "test": "batch_mean_ttest_type1", "p_or_null_rej": round(rej_batch_t / n_sim, 4),
                "note": f"df={n_b_grp-1}, nominal=0.05",
            })
            print(f"  [SIM] {sname:18s} rho={rho:.2f}: unit_SF={rej_sf/n_sim:.3f} unit_BS={rej_bs/n_sim:.3f} batch_t={rej_batch_t/n_sim:.3f}", flush=True)
    pd.DataFrame(sens_rows).to_csv(OUT / "stat_batch_corr_sensitivity.csv", index=False)
    print(f"Step 1 (stats & sensitivity) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# 2. TRIVIAL & DIAGNOSTIC BASELINES (VALID INFORMATION SETS)
# ---------------------------------------------------------------------------
def run_diagnostic_baselines():
    t0 = time.time()
    print("=== 2. TRIVIAL & DIAGNOSTIC BASELINES ===", flush=True)
    rows = []
    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X_f1 = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cyc = d["cycle"].values.astype(float).reshape(-1, 1)
        cyc2 = np.column_stack([cyc[:, 0], cyc[:, 0] ** 2])
        cells = d["cell"].values
        late = late_mask(d)
        n0 = CUTOFFS[ds]
        tr_fix, te_fix = (d["cycle"] <= n0).values, (d["cycle"] > n0).values

        prot_specs = [
            ("P0", list(folds(d, "P0", 0)), False),
            ("P2", list(folds(d, "P2", 0)), False),
            ("P3_canonical", list(folds(d, "P3", 0)), False),
            ("PT", [(np.where(~late)[0], np.where(late)[0])], True),
            ("PT_fixed", [(np.where(tr_fix)[0], np.where(te_fix)[0])], True),
        ]

        for prot, sp, has_target_history in prot_specs:
            te_eval_mask = (d["cycle"] > n0).values if prot == "PT_fixed" else late
            b_names = ["TrainMean", "CycleOnly_Ridge", "CycleOnly_LGBM", "LinearDegradTrend", "Ridge_F1", "LightGBM_F1"]
            if has_target_history:
                b_names += ["LastObservedSOH", "EarlyLifeLinearFit"]
            if prot == "P0":
                b_names += ["CellID_Plus_Cycle"]

            for bname in b_names:
                pred = np.full(len(d), np.nan, dtype=float)
                for tr, te in sp:
                    if bname == "TrainMean":
                        pred[te] = float(np.mean(y[tr]))
                    elif bname == "CycleOnly_Ridge":
                        pred[te] = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(cyc[tr], y[tr]).predict(cyc[te])
                    elif bname == "CycleOnly_LGBM":
                        pred[te] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(cyc[tr], y[tr]).predict(cyc[te])
                    elif bname == "LinearDegradTrend":
                        pred[te] = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(cyc2[tr], y[tr]).predict(cyc2[te])
                    elif bname == "Ridge_F1":
                        pred[te] = build_n1("Ridge", DEFAULTS["Ridge"]).fit(X_f1[tr], y[tr]).predict(X_f1[te])
                    elif bname == "LightGBM_F1":
                        pred[te] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X_f1[tr], y[tr]).predict(X_f1[te])
                    elif bname == "LastObservedSOH":
                        df_tr = pd.DataFrame({"cell": cells[tr], "cyc": cyc[tr, 0], "y": y[tr]}).sort_values(["cell", "cyc"])
                        last_y = df_tr.groupby("cell")["y"].last()
                        gmean = float(np.mean(y[tr]))
                        pred[te] = pd.Series(cells[te]).map(last_y).fillna(gmean).values
                    elif bname == "EarlyLifeLinearFit":
                        df_tr = pd.DataFrame({"cell": cells[tr], "cyc": cyc[tr, 0], "y": y[tr]})
                        g_mdl = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(cyc[tr], y[tr])
                        g_pred = g_mdl.predict(cyc[te])
                        slopes = {}
                        for cn, gc in df_tr.groupby("cell"):
                            if len(gc) >= 5 and gc["cyc"].std() > 1e-6:
                                sl, ic = np.polyfit(gc["cyc"].values, gc["y"].values, 1)
                                slopes[cn] = (sl, ic)
                        out_p = g_pred.copy()
                        for j, ri in enumerate(te):
                            cn = cells[ri]
                            if cn in slopes:
                                sl, ic = slopes[cn]
                                out_p[j] = sl * cyc[ri, 0] + ic
                        pred[te] = out_p
                    elif bname == "CellID_Plus_Cycle":
                        ohe = OneHotEncoder(handle_unknown="ignore")
                        Z_tr = ohe.fit_transform(cells[tr].reshape(-1, 1))
                        Z_te = ohe.transform(cells[te].reshape(-1, 1))
                        from scipy import sparse
                        sc = StandardScaler().fit(cyc[tr])
                        M_tr = sparse.hstack([Z_tr, sparse.csr_matrix(sc.transform(cyc[tr]))])
                        M_te = sparse.hstack([Z_te, sparse.csr_matrix(sc.transform(cyc[te]))])
                        pred[te] = Ridge(alpha=1.0).fit(M_tr, y[tr]).predict(M_te)
                err = pred[te_eval_mask] - y[te_eval_mask]
                rm = float(np.sqrt(np.mean(err ** 2)))
                mae = float(np.mean(np.abs(err)))
                rows.append({
                    "dataset": ds, "protocol": prot, "baseline": bname,
                    "n_eval": int(te_eval_mask.sum()), "rmse": round(rm, 4), "mae": round(mae, 4),
                    "valid_info_set": True,
                })
            sub = [r for r in rows if r["dataset"] == ds and r["protocol"] == prot]
            print(f"  {ds:4s} {prot:12s}: " + " | ".join(f"{r['baseline'][:8]}={r['rmse']:.2f}" for r in sub), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "diagnostic_baselines.csv", index=False)
    print(f"Step 2 (diagnostic baselines) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# 3. RETROSPECTIVE MATCHED-COHORT SURVIVORSHIP-SHIFT ANALYSIS
# ---------------------------------------------------------------------------
def run_survivorship_matched_cohort():
    t0 = time.time()
    print("=== 3. RETROSPECTIVE MATCHED-COHORT SURVIVORSHIP-SHIFT ANALYSIS ===", flush=True)
    rows = []
    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        late = late_mask(d)
        early = ~late
        # Lifetime terciles (retrospective!)
        life = d.groupby("cell")["cycle"].transform("size")
        cell_life = d.groupby("cell")["cycle"].size()
        q1, q2 = cell_life.quantile([1.0 / 3.0, 2.0 / 3.0]).values
        terc = np.where(life <= q1, 0, np.where(life <= q2, 1, 2))  # 0=Short, 1=Mid, 2=Long

        # Common SOH band = overlap of [p5, p95] between early train and late test
        lo_band = max(float(np.percentile(y[early], 5)), float(np.percentile(y[late], 5)))
        hi_band = min(float(np.percentile(y[early], 95)), float(np.percentile(y[late], 95)))
        # Also test standard [85, 92] if sufficiently populated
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
            # Build 5-bin SOH x lifetime_tercile strata (plus ctype on TJU)
            edges = np.linspace(blo, bhi + 1e-9, 6)
            y_bin = np.clip(np.digitize(y, edges) - 1, 0, 4)
            # 1) Distribution shift diagnostic: lifetime tercile composition of early vs late inside band
            tr_t_share = [float(np.mean(terc[tr_in] == t)) for t in (0, 1, 2)]
            te_t_share = [float(np.mean(terc[te_in] == t)) for t in (0, 1, 2)]

            # 2) Compute stratum weights to reweight EARLY rows in-band to match LATE (SOH_bin, tercile)
            if ds == "tju":
                stratum = np.array([f"{y_bin[i]}_{terc[i]}_{d['ctype'].values[i]}" for i in range(len(d))])
            else:
                stratum = np.array([f"{y_bin[i]}_{terc[i]}" for i in range(len(d))])

            s_tr = pd.Series(stratum[early]).value_counts(normalize=True)
            s_te = pd.Series(stratum[te_in]).value_counts(normalize=True)
            # Weights on ALL early rows: in-band strata get p_te/p_tr (clipped at [0, 10]), out-of-band keep 0.25 or test matched-only
            # We do TWO clean matched interventions:
            #   (a) Matched_Reweighted_InBand: train ONLY on tr_in reweighted to match te_in (SOH_bin, tercile[, ctype])
            #   (b) Drop_Short_Tercile_PT: full early training dropping shortest-lived tercile (survivor-only pool!)
            idx_tr_all = np.where(early)[0]
            idx_tr_in = np.where(tr_in)[0]
            idx_tr_nos = np.where(early & (terc > 0))[0]
            idx_te_in = np.where(te_in)[0]

            w_in = np.array([min(10.0, s_te.get(st, 0.0) / max(1e-9, s_tr.get(st, 1e-9))) for st in stratum[idx_tr_in]])
            # Only keep positive-weight rows for fair effective sample size
            pos_m = w_in > 0
            idx_tr_m = idx_tr_in[pos_m]
            w_m = w_in[pos_m]
            w_m = w_m * (len(w_m) / w_m.sum())
            n_eff = int(round((w_m.sum() ** 2) / np.sum(w_m ** 2)))

            for m in ("Ridge", "LightGBM"):
                def fit_eval(tri, w=None):
                    if m == "Ridge":
                        mdl = build_n1(m, DEFAULTS[m])
                        if w is None:
                            mdl.fit(X[tri], y[tri])
                        else:
                            mdl.fit(X[tri], y[tri], ridge__sample_weight=w)
                    else:
                        mdl = build_n1(m, DEFAULTS[m])
                        mdl.fit(X[tri], y[tri], sample_weight=w)
                    pr = mdl.predict(X[idx_te_in])
                    e = pr - y[idx_te_in]
                    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(e))

                r_unm, b_unm = fit_eval(idx_tr_all)
                r_in_unw, b_in_unw = fit_eval(idx_tr_in)
                r_mat, b_mat = fit_eval(idx_tr_m, w_m)
                r_nos, b_nos = fit_eval(idx_tr_nos)
                # Random subsampling control to exact n_eff from idx_tr_in (3 seeds)
                r_ctl_l, b_ctl_l = [], []
                n_draw = max(50, min(len(idx_tr_in), n_eff))
                for s in range(3):
                    rng = np.random.default_rng(900 + s)
                    pick = rng.choice(idx_tr_in, size=n_draw, replace=False)
                    rc, bc = fit_eval(pick)
                    r_ctl_l.append(rc); b_ctl_l.append(bc)
                r_ctl, b_ctl = float(np.mean(r_ctl_l)), float(np.mean(b_ctl_l))

                rows.append({
                    "dataset": ds, "band": bname, "soh_lo": round(blo, 2), "soh_hi": round(bhi, 2),
                    "model": m, "retrospective_mechanism_analysis": True,
                    "n_tr_early_all": len(idx_tr_all), "n_tr_in_band": len(idx_tr_in),
                    "n_te_in_band": len(idx_te_in), "n_eff_matched": n_eff,
                    "early_terc_S_M_L": "/".join(f"{x:.2f}" for x in tr_t_share),
                    "late_terc_S_M_L": "/".join(f"{x:.2f}" for x in te_t_share),
                    "rmse_unmatched_PT": round(r_unm, 4), "bias_unmatched_PT": round(b_unm, 4),
                    "rmse_inband_unweighted": round(r_in_unw, 4), "bias_inband_unweighted": round(b_in_unw, 4),
                    "rmse_matched_reweighted": round(r_mat, 4), "bias_matched_reweighted": round(b_mat, 4),
                    "rmse_drop_short_tercile": round(r_nos, 4), "bias_drop_short_tercile": round(b_nos, 4),
                    "rmse_random_ctrl": round(r_ctl, 4), "bias_random_ctrl": round(b_ctl, 4),
                    "delta_matched_vs_inband": round(r_mat - r_in_unw, 4),
                    "delta_randctrl_vs_inband": round(r_ctl - r_in_unw, 4),
                    "delta_drop_short_vs_PT": round(r_nos - r_unm, 4),
                })
                print(
                    f"  {ds:4s} {bname:13s} [{blo:.1f},{bhi:.1f}] {m:8s}: "
                    f"PT={r_unm:.2f}(b={b_unm:+.2f}) inU={r_in_unw:.2f} mat={r_mat:.2f}(b={b_mat:+.2f}) "
                    f"dropS={r_nos:.2f} ctl={r_ctl:.2f} | S/M/L e={tr_t_share[0]:.2f}/{tr_t_share[1]:.2f}/{tr_t_share[2]:.2f} "
                    f"l={te_t_share[0]:.2f}/{te_t_share[1]:.2f}/{te_t_share[2]:.2f}",
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "survivorship_matched_cohort.csv", index=False)
    print(f"Step 3 (survivorship matched cohort) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# 4. DIRECT PREDICTION OF INITIAL CAPACITY Q_{0,i} FROM F1
# ---------------------------------------------------------------------------
def run_predict_q0():
    t0 = time.time()
    print("=== 4. DIRECT PREDICTION OF Q_{0,i} FROM F1 (P0 vs P2) ===", flush=True)
    rows = []
    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X = d[feats].values.astype(float)
        q0 = d["QD_ref"].values.astype(float)
        soh_ref = d["SOH_ref"].values.astype(float)
        cell_q0 = d.groupby("cell")["QD_ref"].first()
        mu_q0 = float(cell_q0.mean())
        sd_q0 = float(cell_q0.std(ddof=1))
        cov_q0 = sd_q0 / mu_q0
        disp_est = float(np.mean(soh_ref) * cov_q0)

        for prot in ("P0", "P2"):
            sp = list(folds(d, prot, 0))
            for m in ("Ridge", "LightGBM", "RandomForest"):
                p_q0 = np.full(len(d), np.nan)
                p_ref = np.full(len(d), np.nan)
                for tr, te in sp:
                    p_q0[te] = build_n1(m, DEFAULTS[m]).fit(X[tr], q0[tr]).predict(X[te])
                    p_ref[te] = build_n1(m, DEFAULTS[m]).fit(X[tr], soh_ref[tr]).predict(X[te])
                q0_rmse = float(np.sqrt(np.mean((p_q0 - q0) ** 2)))
                q0_r2 = float(r2_score(q0, p_q0))
                ref_rmse = float(np.sqrt(np.mean((p_ref - soh_ref) ** 2)))
                rows.append({
                    "dataset": ds, "protocol": prot, "model": m,
                    "mean_Q0_Ah": round(mu_q0, 4), "sd_Q0_Ah": round(sd_q0, 4),
                    "cov_Q0_pct": round(100.0 * cov_q0, 3),
                    "first_order_disp_est_pp": round(disp_est, 3),
                    "Q0_rmse_Ah": round(q0_rmse, 5),
                    "Q0_rel_rmse_pct": round(100.0 * q0_rmse / mu_q0, 3),
                    "Q0_r2": round(q0_r2, 4),
                    "SOH_ref_rmse_pp": round(ref_rmse, 3),
                })
                print(
                    f"  {ds:4s} {prot} {m:12s}: Q0_R2={q0_r2:+.3f} Q0_relRMSE={100*q0_rmse/mu_q0:.2f}% "
                    f"vs disp_est={disp_est:.2f}pp | SOH_ref_RMSE={ref_rmse:.2f}pp",
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "predict_q0_from_f1.csv", index=False)
    print(f"Step 4 (predict Q0) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# 5. CROSS-LABORATORY FEATURE DIAGNOSTICS & HARMONIZATION AUDIT
# ---------------------------------------------------------------------------
def _cell_early_norm(df: pd.DataFrame, cols: list[str], nom_ah: float | np.ndarray, add_c_rate: list[str] = None):
    d = df.sort_values(["cell", "cycle"]).reset_index(drop=True).copy()
    d["_rk"] = d.groupby("cell").cumcount()
    out = pd.DataFrame(index=d.index)
    ref = d[d["_rk"] < 5].groupby("cell")[cols].median()
    for c in cols:
        r_vals = ref.loc[d["cell"].values, c].values.astype(float)
        raw = d[c].values.astype(float)
        denom = np.where(np.abs(r_vals) > 1e-6, r_vals, np.nan)
        out[f"rel_{c}"] = np.clip(raw / denom, 0.0, 20.0)
        if add_c_rate and c in add_c_rate:
            c_rate = raw / nom_ah
            c_ref = r_vals / nom_ah
            out[f"cr_{c}"] = c_rate
            out[f"d_cr_{c}"] = c_rate - c_ref
    return d, out


def _eval_transfer_pair(pname, chem, cfg_name, Xs, Xt, ys, yt, dsrc, dtgt, robust_clip=False):
    imp = SimpleImputer(strategy="median").fit(Xs)
    Xsi = imp.transform(Xs)
    Xti = imp.transform(Xt)
    if robust_clip:
        sc = RobustScaler(quantile_range=(25.0, 75.0)).fit(Xsi)
        Xsr = np.clip(sc.transform(Xsi), -10.0, 10.0)
        Xtr = np.clip(sc.transform(Xti), -10.0, 10.0)
    else:
        sc = StandardScaler().fit(Xsi)
        Xsr = sc.transform(Xsi)
        Xtr = sc.transform(Xti)
    step = max(1, len(Xsr) // 6000)
    nn = NearestNeighbors(n_neighbors=2).fit(Xsr[::step])
    d_ss = float(np.median(nn.kneighbors(Xsr[::step])[0][:, 1]))
    d_ts = float(np.median(nn.kneighbors(Xtr, n_neighbors=1)[0][:, 0]))
    r_lab = d_ts / (d_ss + 1e-12)

    rng = np.random.default_rng(0)
    uc = np.unique(dsrc["cell"].values).copy()
    rng.shuffle(uc)
    cal_m = np.isin(dsrc["cell"].values, uc[: max(1, int(0.25 * len(uc)))])
    pt, ca = np.where(~cal_m)[0], np.where(cal_m)[0]
    tgt_cells = dtgt["cell"].values

    out_rows = []
    for m in ("Ridge", "LightGBM", "XGBoost", "Ridge+ResLGBM"):
        if m == "Ridge+ResLGBM":
            pr_cal = fit_pred_res_lgbm(Xsr[pt], ys[pt], Xsr[ca])
            pr_tgt = fit_pred_res_lgbm(Xsr, ys, Xtr)
        else:
            mdl_c = build_n1(m, DEFAULTS[m]).fit(Xsr[pt], ys[pt])
            pr_cal = mdl_c.predict(Xsr[ca])
            pr_tgt = build_n1(m, DEFAULTS[m]).fit(Xsr, ys).predict(Xtr)
        res_c = np.abs(ys[ca] - pr_cal)
        lvl = min(1.0, np.ceil((len(res_c) + 1) * 0.90) / len(res_c))
        q = float(np.quantile(res_c, lvl))
        hits = (np.abs(yt - pr_tgt) <= q).astype(float)
        cell_cov = pd.DataFrame({"c": tgt_cells, "h": hits}).groupby("c")["h"].mean().values * 100.0
        out_rows.append({
            "direction": pname, "chemistry": chem, "config": cfg_name,
            "model": m, "n_features": Xs.shape[1],
            "r_lab": round(r_lab, 2),
            "rmse": round(float(np.sqrt(np.mean((pr_tgt - yt) ** 2))), 3),
            "cov_pooled_90": round(float(100.0 * hits.mean()), 2),
            "cov_macro_cell_90": round(float(np.mean(cell_cov)), 2),
            "cov_p10_cell_90": round(float(np.percentile(cell_cov, 10)), 2),
            "conf_width": round(float(2.0 * q), 3),
        })
    return out_rows


def run_cross_lab_harmonization():
    t0 = time.time()
    print("=== 5. CROSS-LAB FEATURE DIAGNOSTICS & HARMONIZATION AUDIT ===", flush=True)
    m_pkg = pickle.load(open(WF_DIR / "matr.pkl", "rb"))
    h_pkg = pickle.load(open(WF_DIR / "hust.pkl", "rb"))
    dm, dh = m_pkg["df"].reset_index(drop=True), h_pkg["df"].reset_index(drop=True)
    f2_sh = [c for c in m_pkg["F2"] if c in h_pkg["F2"]]
    f2p_sh = [c for c in m_pkg["F2+"] if c in h_pkg["F2+"]]
    dh_t, h_f1 = load_ds("hust")
    dt_t, t_f1 = load_ds("tju")
    dx_t, x_f1 = load_ds("xjtu")
    # Per-row TJU nominal capacity
    tju_nom = dt_t[dt_t["cycle"].between(2, 6)].groupby(["ctype", "cell"])["QD"].median().groupby("ctype").median()
    tju_nom_arr = dt_t["ctype"].map(tju_nom).values.astype(float)

    # 5a. Feature-by-feature diagnostics
    diag_rows = []
    for pname, dsrc, dtgt, cols in (
        ("MATR->HUST", dm, dh, f2p_sh),
        ("HUST->TJU", dh_t, dt_t, h_f1),
        ("TJU->HUST", dt_t, dh_t, t_f1),
    ):
        for c in cols:
            ss = dsrc[c].dropna().values.astype(float)
            st = dtgt[c].dropna().values.astype(float)
            ov = float(100.0 * np.mean((st >= ss.min()) & (st <= ss.max()))) if len(ss) and len(st) else 0.0
            diag_rows.append({
                "direction": pname, "feature": c,
                "src_min": round(float(ss.min()), 5), "src_med": round(float(np.median(ss)), 5),
                "src_max": round(float(ss.max()), 5), "src_sd": round(float(ss.std()), 5),
                "tgt_min": round(float(st.min()), 5), "tgt_med": round(float(np.median(st)), 5),
                "tgt_max": round(float(st.max()), 5), "tgt_sd": round(float(st.std()), 5),
                "near_zero_var_src": bool(ss.std() < 0.01),
                "tgt_in_src_range_pct": round(ov, 2),
                "sd_shift_ratio": round(float(abs(np.median(st) - np.median(ss)) / (ss.std() + 1e-12)), 2),
            })
    pd.DataFrame(diag_rows).to_csv(OUT / "cross_lab_feature_diagnostics.csv", index=False)
    print("  Top shifted/near-zero-var features:")
    ddf = pd.DataFrame(diag_rows)
    print(ddf[(ddf["near_zero_var_src"]) | (ddf["sd_shift_ratio"] > 5)][["direction", "feature", "src_sd", "tgt_in_src_range_pct", "sd_shift_ratio"]].head(15).to_string(index=False), flush=True)

    # 5b. Harmonization audit (3 configs x {SOH_rated, SOH_ref})
    harm_rows = []
    # Build dimensionless curve-shift features for MATR<->HUST (shared F2+ excluding raw F1/absolute V)
    dv_cols = [c for c in f2p_sh if c.startswith("dv_") or c.startswith("dqv_") or c.startswith("ic_")]
    if not dv_cols:
        # fallback: use shared dqv/shift cols present
        dv_cols = [c for c in f2p_sh if not c.startswith("w_v")]
    print("  MATR<->HUST dimensionless/shift subset:", len(dv_cols), dv_cols[:8], flush=True)

    # Build dimensionless HUST<->TJU physical ratios (dropping v_cc_end, v_cccv_start near-constant cutoffs!)
    ht_core = ["t_cc", "t_cccv", "t_ratio", "v_cc_start", "i_cccv_mean"]
    dh_n, Xh_dim_df = _cell_early_norm(dh_t, ht_core, nom_ah=1.1, add_c_rate=["i_cccv_mean"])
    dt_n, Xt_dim_df = _cell_early_norm(dt_t, ht_core, nom_ah=tju_nom_arr, add_c_rate=["i_cccv_mean"])
    # Include raw dimensionless t_ratio as well
    Xh_dim_df["t_ratio_raw"] = dh_n["t_ratio"].values
    Xt_dim_df["t_ratio_raw"] = dt_n["t_ratio"].values
    # For HUST<->XJTU: align t_cc (sec), t_cv (sec; XJTU is min -> *60), t_ratio
    dh_xj = dh_t.copy()
    dh_xj["t_cv_sec"] = np.maximum(0.0, dh_xj["t_cccv"].values - dh_xj["t_cc"].values)
    dh_xj["t_ratio_cc_cv"] = dh_xj["t_cc"].values / np.maximum(1.0, dh_xj["t_cv_sec"].values)
    dx_xj = dx_t.copy()
    dx_xj["t_cc"] = dx_xj["f_t_cc"].values * 60.0
    dx_xj["t_cv_sec"] = dx_xj["f_t_cv"].values * 60.0
    dx_xj["t_ratio_cc_cv"] = dx_xj["t_cc"].values / np.maximum(1.0, dx_xj["t_cv_sec"].values)
    xj_cols = ["t_cc", "t_cv_sec", "t_ratio_cc_cv"]
    dh_xjn, Xh_xj_dim = _cell_early_norm(dh_xj, xj_cols, nom_ah=1.1)
    dx_xjn, Xx_xj_dim = _cell_early_norm(dx_xj, xj_cols, nom_ah=2.0)

    for lbl in ("SOH_rated", "SOH_ref"):
        # MATR<->HUST
        for pname, dsrc, dtgt in (("MATR->HUST", dm, dh), ("HUST->MATR", dh, dm)):
            for cfg, cols, rclip in (
                ("Config1_Original_F2", f2_sh, False),
                ("Config1_Original_F2p", f2p_sh, False),
                ("Config2_Dimless_CurveShift", dv_cols, False),
                ("Config3_Dimless_RobustClip", dv_cols, True),
            ):
                res = _eval_transfer_pair(pname, "LFP->LFP", cfg, dsrc[cols].values.astype(float), dtgt[cols].values.astype(float), dsrc[lbl].values.astype(float), dtgt[lbl].values.astype(float), dsrc, dtgt, robust_clip=rclip)
                for r in res:
                    r["label"] = lbl
                    harm_rows.append(r)

        # HUST<->TJU
        for pname, chem, dsrc, dtgt, dsn, dtn, Xsd, Xtd in (
            ("HUST->TJU", "LFP->NCM/NCA", dh_t, dt_t, dh_n, dt_n, Xh_dim_df, Xt_dim_df),
            ("TJU->HUST", "NCM/NCA->LFP", dt_t, dh_t, dt_n, dh_n, Xt_dim_df, Xh_dim_df),
        ):
            for cfg, Xs, Xt, ds_u, dt_u, rclip in (
                ("Config1_Original_HF1", dsrc[h_f1].values.astype(float), dtgt[h_f1].values.astype(float), dsrc, dtgt, False),
                ("Config2_Dimless_Physical", Xsd.values.astype(float), Xtd.values.astype(float), dsn, dtn, False),
                ("Config3_Matched_RobustClip", Xsd.values.astype(float), Xtd.values.astype(float), dsn, dtn, True),
            ):
                res = _eval_transfer_pair(pname, chem, cfg, Xs, Xt, ds_u[lbl].values.astype(float), dt_u[lbl].values.astype(float), ds_u, dt_u, robust_clip=rclip)
                for r in res:
                    r["label"] = lbl
                    harm_rows.append(r)

        # HUST<->XJTU (units harmonized min->sec)
        for pname, chem, dsrc, dtgt, Xsd, Xtd in (
            ("HUST->XJTU", "LFP->NCM", dh_xjn, dx_xjn, Xh_xj_dim, Xx_xj_dim),
            ("XJTU->HUST", "NCM->LFP", dx_xjn, dh_xjn, Xx_xj_dim, Xh_xj_dim),
        ):
            for cfg, Xs, Xt, rclip in (
                ("Config1_UnitMatched_RawTime", dsrc[xj_cols].values.astype(float), dtgt[xj_cols].values.astype(float), False),
                ("Config2_Dimless_Physical", Xsd.values.astype(float), Xtd.values.astype(float), False),
                ("Config3_Matched_RobustClip", Xsd.values.astype(float), Xtd.values.astype(float), True),
            ):
                res = _eval_transfer_pair(pname, chem, cfg, Xs, Xt, dsrc[lbl].values.astype(float), dtgt[lbl].values.astype(float), dsrc, dtgt, robust_clip=rclip)
                for r in res:
                    r["label"] = lbl
                    harm_rows.append(r)

    hdf = pd.DataFrame(harm_rows)
    hdf.to_csv(OUT / "cross_lab_harmonization_audit.csv", index=False)
    print("\n  Summary (SOH_rated, LightGBM):")
    print(hdf[(hdf["label"] == "SOH_rated") & (hdf["model"] == "LightGBM")][["direction", "config", "r_lab", "rmse", "cov_pooled_90", "cov_macro_cell_90", "cov_p10_cell_90", "conf_width"]].to_string(index=False), flush=True)
    print(f"Step 5 (cross-lab harmonization) done in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4", "5"}
    if "1" in which:
        run_stats_and_sensitivity()
    if "2" in which:
        run_diagnostic_baselines()
    if "3" in which:
        run_survivorship_matched_cohort()
    if "4" in which:
        run_predict_q0()
    if "5" in which:
        run_cross_lab_harmonization()
    print(f"EXP04 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
