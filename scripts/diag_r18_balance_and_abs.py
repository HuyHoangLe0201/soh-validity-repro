"""Revision 18 Targeted Diagnostics (no new benchmarks, no new architectures).

Outputs under scratch/new_results/major_rev_r18/:
  1. retrain_bootstrap_abs_r18.csv  -- Fold-0 B_tr=200 retraining bootstrap (exact parity w/ R17)
                                       plus denominator-free Delta_RMSE = RMSE(E_n) - RMSE(p=5%)
                                       across ALL 200 replicates (zero exclusions).
  2. common_support_balance_r18.csv -- Pre/post standardized mean difference (SMD) balance
                                       diagnostics and ESS for Exp 6 common-support matching.
  3. r18_derived_metrics_check.json -- Exact unrounded derived values for sparse vs. terminal
                                       sampling and original ACI finite-and-covered rates.
"""
from __future__ import annotations
import os

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev_r18"
# OUT created lazily inside main() when writing outputs
R16 = SC / "new_results" / "major_rev_r16"
R17 = SC / "new_results" / "major_rev_r17"

sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_r17_pnas_insights import (
    CUTOFFS,
    DATASETS,
    _build_m,
    _exp5_chunk,
    _prep_fixed_folds,
    cell_folds,
    load_ds,
)


def _abs_smd(x_e: np.ndarray, x_l: np.ndarray, w_e: np.ndarray | None = None) -> float:
    """Absolute standardized mean difference comparing weighted/unweighted early vs. late."""
    valid_e = np.isfinite(x_e)
    valid_l = np.isfinite(x_l)
    if valid_e.sum() < 2 or valid_l.sum() < 2:
        return np.nan
    xe = x_e[valid_e]
    xl = x_l[valid_l]
    if w_e is None:
        me = float(np.mean(xe))
        ve = float(np.var(xe, ddof=1))
    else:
        we = w_e[valid_e]
        we = we / np.sum(we)
        me = float(np.sum(we * xe))
        ve = float(np.sum(we * (xe - me) ** 2))
    ml = float(np.mean(xl))
    vl = float(np.var(xl, ddof=1))
    sp = float(np.sqrt(0.5 * (ve + vl)))
    if sp < 1e-12:
        return 0.0
    return float(abs(ml - me) / sp)


def run_derived_checks() -> None:
    print("=== 1. DERIVED METRICS CHECK ===", flush=True)
    ac = pd.read_csv(R17 / "aging_cost_strategies_r17.csv")
    ab = pd.read_csv(R16 / "aci_boundary_sensitivity_r16.csv")
    sparse_vs_term = {}
    for ds in DATASETS:
        g = ac[(ac["dataset"] == ds) & (ac["model"] == "LightGBM")].set_index("strategy")
        t_rm = float(g.loc["Terminal_sampling", "rmse_median"])
        s_rm = float(g.loc["Sparse_checkpoints", "rmse_median"])
        t_rc = float(g.loc["Terminal_sampling", "rec_median_pct"])
        s_rc = float(g.loc["Sparse_checkpoints", "rec_median_pct"])
        rel_drop = 100.0 * (t_rm - s_rm) / t_rm
        sparse_vs_term[ds] = {
            "term_rmse": t_rm,
            "sparse_rmse": s_rm,
            "rel_rmse_drop_pct": rel_drop,
            "term_rec_pct": t_rc,
            "sparse_rec_pct": s_rc,
            "delta_rec_pp": s_rc - t_rc,
            "term_C_cycle_pct": float(g.loc["Terminal_sampling", "mean_C_cycle_pct"]),
            "sparse_C_cycle_pct": float(g.loc["Sparse_checkpoints", "mean_C_cycle_pct"]),
            "term_C_parallel_pct": float(g.loc["Terminal_sampling", "mean_C_parallel_pct"]),
            "sparse_C_parallel_pct": float(g.loc["Sparse_checkpoints", "mean_C_parallel_pct"]),
        }
        print(
            f"  [Sparse vs Term] {ds.upper():4s}: {t_rm:.4f}->{s_rm:.4f} (-{rel_drop:.2f}%), "
            f"rec {t_rc:+.2f}%->{s_rc:+.2f}% ({s_rc-t_rc:+.2f} pp), "
            f"C_cyc {sparse_vs_term[ds]['term_C_cycle_pct']:.2f}%->{sparse_vs_term[ds]['sparse_C_cycle_pct']:.2f}%",
            flush=True,
        )

    aci_fc = {}
    for ds in DATASETS:
        g = ab[ab["dataset"] == ds]
        orig = g[g["method"] == "Original_ACI"].iloc[0]
        fin = g[g["method"] == "Finite_Width_ACI"].iloc[0]
        assert float(orig["empty_rate_pct"]) == 0.0
        assert float(fin["empty_rate_pct"]) == 0.0
        fc = float(orig["cov_pooled_3seed"]) - float(orig["inf_rate_pct"])
        aci_fc[ds] = {
            "orig_cov_pct": float(orig["cov_pooled_3seed"]),
            "orig_inf_pct": float(orig["inf_rate_pct"]),
            "orig_empty_pct": float(orig["empty_rate_pct"]),
            "orig_finite_and_covered_pct": fc,
            "clipped_cov_pct": float(fin["cov_pooled_3seed"]),
            "clipped_inf_pct": float(fin["inf_rate_pct"]),
        }
        print(
            f"  [ACI Fin&Cov]    {ds.upper():4s}: orig={orig['cov_pooled_3seed']:.2f}% - inf={orig['inf_rate_pct']:.2f}% "
            f"= {fc:.2f}% | clipped={fin['cov_pooled_3seed']:.2f}%",
            flush=True,
        )

    out_json = {"sparse_vs_terminal_lgbm": sparse_vs_term, "aci_finite_and_covered": aci_fc}
    (OUT / "r18_derived_metrics_check.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")


def run_common_support_balance() -> None:
    print("=== 2. COMMON-SUPPORT BALANCE DIAGNOSTICS (EXP 6) ===", flush=True)
    t0 = time.time()
    rows = []
    for ds in DATASETS:
        d, X, y, cells, cycles, cell_grp_map, n0, tr_fix, te_fix, te_cells_fix, f_info = _prep_fixed_folds(ds)
        _, feats = load_ds(ds)
        n_feats = len(feats)
        y_lo = max(float(y[tr_fix].min()), float(y[te_fix].min()))
        y_hi = min(float(y[tr_fix].max()), float(y[te_fix].max()))
        in_band_te = te_fix & (y >= y_lo) & (y <= y_hi)
        oos_pct_te = 100.0 * (1.0 - float(in_band_te.sum()) / float(te_fix.sum()))

        for strat in ("Early_label_matched", "Early_feat_matched"):
            ess_l = []
            smd_soh_pre_l, smd_soh_post_l = [], []
            smd_fmean_pre_l, smd_fmean_post_l = [], []
            smd_fmax_pre_l, smd_fmax_post_l = [], []
            for s in range(10):
                for fi in f_info:
                    if len(fi["te_idx"]) == 0:
                        continue
                    e_idx, l_idx = fi["idx_early"], fi["idx_late"]
                    e_in = e_idx[(y[e_idx] >= y_lo) & (y[e_idx] <= y_hi)]
                    l_in = l_idx[(y[l_idx] >= y_lo) & (y[l_idx] <= y_hi)]
                    rng = np.random.default_rng(11000 + fi["k"] * 100 + s)
                    if strat == "Early_label_matched":
                        bins = np.linspace(y_lo, y_hi, 11)
                        he, _ = np.histogram(y[e_in], bins=bins)
                        hl, _ = np.histogram(y[l_in], bins=bins)
                        pe_h = (he + 1.0) / (he.sum() + 10.0)
                        pl_h = (hl + 1.0) / (hl.sum() + 10.0)
                        w_in = np.clip(
                            pl_h[np.clip(np.digitize(y[e_in], bins) - 1, 0, 9)]
                            / pe_h[np.clip(np.digitize(y[e_in], bins) - 1, 0, 9)],
                            0.05,
                            20.0,
                        )
                        w_in /= w_in.sum()
                    else:
                        se_s = e_in if len(e_in) <= 8000 else rng.choice(e_in, size=8000, replace=False)
                        sl_s = l_in if len(l_in) <= 8000 else rng.choice(l_in, size=8000, replace=False)
                        clf = make_pipeline(
                            SimpleImputer(strategy="median"),
                            StandardScaler(),
                            LogisticRegression(C=1.0, max_iter=300),
                        )
                        clf.fit(
                            np.vstack([X[se_s], X[sl_s]]),
                            np.concatenate([np.zeros(len(se_s)), np.ones(len(sl_s))]),
                        )
                        prob = np.clip(clf.predict_proba(X[e_in])[:, 1], 0.02, 0.98)
                        w_in = np.clip(prob / (1.0 - prob), 0.05, 20.0)
                        w_in /= w_in.sum()
                    ess_l.append(float(1.0 / np.sum(w_in ** 2)))
                    smd_soh_pre_l.append(_abs_smd(y[e_in], y[l_in], None))
                    smd_soh_post_l.append(_abs_smd(y[e_in], y[l_in], w_in))
                    f_pre = [_abs_smd(X[e_in, j], X[l_in, j], None) for j in range(n_feats)]
                    f_post = [_abs_smd(X[e_in, j], X[l_in, j], w_in) for j in range(n_feats)]
                    smd_fmean_pre_l.append(float(np.nanmean(f_pre)))
                    smd_fmean_post_l.append(float(np.nanmean(f_post)))
                    smd_fmax_pre_l.append(float(np.nanmax(f_pre)))
                    smd_fmax_post_l.append(float(np.nanmax(f_post)))
            row = {
                "dataset": ds,
                "N0": n0,
                "strategy": strat,
                "n_covariates": n_feats,
                "covariates": ",".join(feats),
                "band_lo": y_lo,
                "band_hi": y_hi,
                "te_oos_pct": oos_pct_te,
                "mean_ess": float(np.mean(ess_l)),
                "smd_soh_pre": float(np.mean(smd_soh_pre_l)),
                "smd_soh_post": float(np.mean(smd_soh_post_l)),
                "smd_feat_mean_pre": float(np.mean(smd_fmean_pre_l)),
                "smd_feat_mean_post": float(np.mean(smd_fmean_post_l)),
                "smd_feat_max_pre": float(np.mean(smd_fmax_pre_l)),
                "smd_feat_max_post": float(np.mean(smd_fmax_post_l)),
            }
            rows.append(row)
            print(
                f"  {ds.upper():4s} {strat:20s}: ESS={row['mean_ess']:.1f} | "
                f"SOH SMD {row['smd_soh_pre']:.2f}->{row['smd_soh_post']:.2f} | "
                f"Feat mean {row['smd_feat_mean_pre']:.2f}->{row['smd_feat_mean_post']:.2f}, "
                f"max {row['smd_feat_max_pre']:.2f}->{row['smd_feat_max_post']:.2f}",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "common_support_balance_r18.csv", index=False)
    print(f"  Balance diagnostics saved in {time.time()-t0:.1f}s", flush=True)


def run_retrain_bootstrap_abs(btr: int = 200, nw: int = 4) -> None:
    print(f"=== 3. RETRAINING BOOTSTRAP ABS DELTA_RMSE (B_tr={btr}, nw={nw}) ===", flush=True)
    r17_ref = pd.read_csv(R17 / "retrain_bootstrap_5pct_r17.csv").set_index("dataset")
    rows = []
    for ds in DATASETS:
        td = time.time()
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        cycles = d["cycle"].values.astype(float)
        n0 = CUTOFFS[ds]
        tr_fix, te_fix = cycles <= n0, cycles > n0
        cfold = cell_folds(d, seed=100)
        te_idx = np.where((cfold == 0) & te_fix)[0]
        n_te_cells_f0 = int(len(np.unique(cells[te_idx])))
        n_tr_cells_f0 = int(len(np.unique(cells[cfold != 0])))
        ie0 = np.where((cfold != 0) & tr_fix)[0]
        il0 = np.where((cfold != 0) & te_fix)[0]
        ifl0 = np.where(cfold != 0)[0]
        rf0 = float(np.sqrt(np.mean((_build_m("LightGBM", 1).fit(X[ifl0], y[ifl0]).predict(X[te_idx]) - y[te_idx]) ** 2)))
        re0 = float(np.sqrt(np.mean((_build_m("LightGBM", 1).fit(X[ie0], y[ie0]).predict(X[te_idx]) - y[te_idx]) ** 2)))
        rng0 = np.random.default_rng(5000)
        nl0 = min(len(il0), max(1, int(round(0.05 * len(ie0)))))
        ip0 = np.concatenate([rng0.choice(ie0, size=len(ie0) - nl0, replace=False), rng0.choice(il0, size=nl0, replace=False)])
        rp0 = float(np.sqrt(np.mean((_build_m("LightGBM", 1).fit(X[ip0], y[ip0]).predict(X[te_idx]) - y[te_idx]) ** 2)))
        rec0 = 100.0 * (re0 - rp0) / (re0 - rf0) if (re0 - rf0) > 1e-6 else np.nan
        drmse0 = re0 - rp0

        chunks = [list(range(i, btr, nw)) for i in range(nw)]
        chunks = [c for c in chunks if c]
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            parts = list(ex.map(_exp5_chunk, [(ds, c) for c in chunks]))
        flat = [x for p in parts for x in p]
        arr = np.asarray(flat, dtype=float)
        # arr columns: [rf, re_, rp, rec]
        gaps = arr[:, 1] - arr[:, 0]
        drmse_all = arr[:, 1] - arr[:, 2]
        valid = np.isfinite(arr[:, 3])
        rv = arr[valid, 3]
        excl = ~valid
        min_gap_excl = float(np.min(gaps[excl])) if np.any(excl) else np.nan
        max_gap_excl = float(np.max(gaps[excl])) if np.any(excl) else np.nan

        ref = r17_ref.loc[ds]
        assert int(valid.sum()) == int(ref["n_valid"]), f"{ds}: n_valid {valid.sum()} != {ref['n_valid']}"
        assert abs(float(np.median(rv)) - float(ref["rec_med_pct"])) < 1e-4, f"{ds}: med mismatch"
        assert abs(float(np.percentile(rv, 2.5)) - float(ref["rec_ci_lo_pct"])) < 1e-4, f"{ds}: lo mismatch"
        assert abs(float(np.percentile(rv, 97.5)) - float(ref["rec_ci_hi_pct"])) < 1e-4, f"{ds}: hi mismatch"

        row = {
            "dataset": ds,
            "N0": n0,
            "model": "LightGBM",
            "p_late": 0.05,
            "split": "fold0_heldout_20pct",
            "n_tr_cells_fold0": n_tr_cells_f0,
            "n_te_cells_fold0": n_te_cells_f0,
            "B_tr": btr,
            "n_valid": int(valid.sum()),
            "n_excluded": int(excl.sum()),
            "min_gap_excluded": min_gap_excl,
            "max_gap_excluded": max_gap_excl,
            "f0_rmse_FN": rf0,
            "f0_rmse_En": re0,
            "f0_rmse_p05": rp0,
            "f0_rec_point_pct": rec0,
            "f0_delta_rmse_point": drmse0,
            "rec_med_pct": float(np.median(rv)),
            "rec_sd_pct": float(np.std(rv, ddof=1)),
            "rec_ci_lo_pct": float(np.percentile(rv, 2.5)),
            "rec_ci_hi_pct": float(np.percentile(rv, 97.5)),
            "delta_rmse_med": float(np.median(drmse_all)),
            "delta_rmse_mean": float(np.mean(drmse_all)),
            "delta_rmse_sd": float(np.std(drmse_all, ddof=1)),
            "delta_rmse_ci_lo": float(np.percentile(drmse_all, 2.5)),
            "delta_rmse_ci_hi": float(np.percentile(drmse_all, 97.5)),
            "elapsed_s": float(time.time() - td),
        }
        rows.append(row)
        print(
            f"  [{ds.upper():4s}] PARITY OK (valid={row['n_valid']}/{btr}, excl={row['n_excluded']}) | "
            f"Rec={row['rec_med_pct']:.1f}% [{row['rec_ci_lo_pct']:.1f}, {row['rec_ci_hi_pct']:.1f}]% | "
            f"dRMSE(all {btr})={row['delta_rmse_med']:.2f} [{row['delta_rmse_ci_lo']:.2f}, {row['delta_rmse_ci_hi']:.2f}] pp "
            f"in {row['elapsed_s']:.1f}s",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "retrain_bootstrap_abs_r18.csv", index=False)


def main() -> None:
    run_derived_checks()
    run_common_support_balance()
    run_retrain_bootstrap_abs(btr=200, nw=4)
    print("\nALL R18 DIAGNOSTICS DONE ->", OUT, flush=True)


if __name__ == "__main__":
    main()
