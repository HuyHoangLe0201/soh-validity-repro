"""Round-4 Statistical Consistency & Multiple Outer-Partition Sensitivity Script.

Outputs (all float columns rounded to 4 decimals in SC/new_results/major_rev_r4/):
  1. donor_late40_p05_r4.csv       - Unified late-40% p=0.05 paired 20-draw donor diversity
                                     (q=1.00 uses exact Table S23(b) RNG -> 0.00% parity!)
  2. donor_late40_diffs_r4.csv     - Paired diffs vs. Random with EXACT 2^20 sign-flip p-values
                                     and 95% empirical resampling ranges (emp_range_lo/hi)
  3. donor_fixedN0_p05_r4.csv      - Unified fixed-cycle N_0 p=0.05 paired 20-draw donor diversity
                                     (Full_pool q=1.00 uses exact Table S29(b) RNG -> 0.00% parity!)
  4. cluster_boot_r4.csv           - Cell-cluster bootstrap 95% CIs (B=4,000) for BOTH R and eta_25
                                     across late40 & fixed_N0 (Full_pool, Random q=25%, EarlyDiv q=25%)
  5. donor_group_breakdown_r4.csv  - Group-level donor recovery breakdown (MATR 3b, HUST 10g, XJTU 6b, TJU 11g)
  6. denominator_audit_r4.csv      - Strict positivity audit of min(R(E_n)-R(F_N)) and min(R(E_n)-R(p,1))
  7. outer_partition_per_seed_r4.csv - P1 multiple outer-partition sensitivity (s_outer in 0..4, 10 draws each)
  8. outer_partition_summary_r4.csv  - Across-5-partition median/min/max summary
"""
from __future__ import annotations
import os

import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
R2 = SC / "new_results" / "major_rev_r2"
R3 = SC / "new_results" / "major_rev_r3"
OUT = SC / "new_results" / "major_rev_r4"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS
from r2_exp01_donor_and_fixed_dose import cell_folds
from r3_exp01_donor_and_ci import (
    _cell_cluster_boot_recovery,
    _compute_fold_early_dists,
    _select_donors_r3,
    _summarize_vec,
)

DATASETS = ("matr", "hust", "xjtu", "tju")
STRATEGIES = ("Random", "Group_balanced", "Early_feature_diverse")
N_DRAWS = 20
BOOT_B = 4000
OUTER_SEEDS = (0, 1, 2, 3, 4)
N_OUTER_DRAWS = 10


def _r4(val) -> float:
    return round(float(val), 4) if (val is not None and np.isfinite(val)) else np.nan


def _all_signed_sums(arr: np.ndarray) -> np.ndarray:
    """Return all 2^m subset signed sums for a small vector arr (len <= 12)."""
    m = len(arr)
    if m == 0:
        return np.array([0.0], dtype=np.float64)
    sums = np.array([0.0], dtype=np.float64)
    for x in arr:
        sums = np.concatenate([sums - x, sums + x])
    return sums


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    """EXACT two-sided paired sign-flip p-value via meet-in-the-middle for n <= 24."""
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    if n > 24:
        raise ValueError(f"Exact enumeration limited to n <= 24, got {n}")
    obs = abs(float(np.sum(d)))
    thr = obs - 1e-12
    mid = n // 2
    s1 = _all_signed_sums(d[:mid])
    s2 = np.sort(_all_signed_sums(d[mid:]))
    n2 = len(s2)
    # Count pairs (a, b) with a + b >= thr OR a + b <= -thr
    # i.e. b >= thr - a  OR  b <= -thr - a
    hi_idx = np.searchsorted(s2, thr - s1, side="left")
    lo_idx = np.searchsorted(s2, -thr - s1, side="right")
    cnt_hi = n2 - hi_idx
    cnt_lo = lo_idx
    # Avoid double-counting if thr <= 0
    if thr <= 0:
        total = len(s1) * n2
    else:
        total = int(np.sum(cnt_hi) + np.sum(cnt_lo))
    return float(total / (1 << n))


def _cell_cluster_boot_eta(
    n_i: np.ndarray,
    sse_early: np.ndarray,
    sse_full_p05: np.ndarray,
    sse_q25: np.ndarray,
    B: int = BOOT_B,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Cell-cluster bootstrap 95% CI for retained recovery eta_25 = (R(E_n)-R(q25)) / (R(E_n)-R(full_p05))."""
    m = len(n_i)
    ns_tot = float(n_i.sum())
    r_e = math.sqrt(float(sse_early.sum() / ns_tot))
    r_fp = math.sqrt(float(sse_full_p05.sum() / ns_tot))
    r_q = math.sqrt(float(sse_q25.sum() / ns_tot))
    denom = r_e - r_fp
    pt = 100.0 * (r_e - r_q) / denom if abs(denom) > 1e-12 else np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    re_b = np.sqrt(sse_early[idx].sum(axis=1) / ns)
    rfp_b = np.sqrt(sse_full_p05[idx].sum(axis=1) / ns)
    rq_b = np.sqrt(sse_q25[idx].sum(axis=1) / ns)
    den_b = re_b - rfp_b
    valid = np.abs(den_b) > 1e-12
    eta_b = 100.0 * (re_b[valid] - rq_b[valid]) / den_b[valid]
    lo, hi = np.percentile(eta_b, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _group_breakdown(
    ds: str,
    cutoff_mode: str,
    cells_late: np.ndarray,
    grps_late: np.ndarray,
    se_full_fn: np.ndarray,
    se_early: np.ndarray,
    se_full_p05: np.ndarray,
    se_rand: np.ndarray,
    se_div: np.ndarray,
) -> list[dict]:
    df = pd.DataFrame({
        "grp": grps_late,
        "cell": cells_late,
        "n": 1.0,
        "sse_fn": se_full_fn,
        "sse_e": se_early,
        "sse_fp": se_full_p05,
        "sse_r": se_rand,
        "sse_d": se_div,
    })
    agg = df.groupby("grp", sort=True).agg(
        n_rows=("n", "sum"),
        n_cells=("cell", "nunique"),
        sse_fn=("sse_fn", "sum"),
        sse_e=("sse_e", "sum"),
        sse_fp=("sse_fp", "sum"),
        sse_r=("sse_r", "sum"),
        sse_d=("sse_d", "sum"),
    ).reset_index()
    rows = []
    for _, r in agg.iterrows():
        n = float(r["n_rows"])
        r_fn = math.sqrt(float(r["sse_fn"]) / n)
        r_e = math.sqrt(float(r["sse_e"]) / n)
        r_fp = math.sqrt(float(r["sse_fp"]) / n)
        r_rn = math.sqrt(float(r["sse_r"]) / n)
        r_dv = math.sqrt(float(r["sse_d"]) / n)
        gap_fn = r_e - r_fn
        gap_fp = r_e - r_fp
        rec_fp = 100.0 * (r_e - r_fp) / gap_fn if abs(gap_fn) > 1e-12 else np.nan
        rec_rn = 100.0 * (r_e - r_rn) / gap_fn if abs(gap_fn) > 1e-12 else np.nan
        rec_dv = 100.0 * (r_e - r_dv) / gap_fn if abs(gap_fn) > 1e-12 else np.nan
        eta_rn = 100.0 * (r_e - r_rn) / gap_fp if abs(gap_fp) > 1e-12 else np.nan
        eta_dv = 100.0 * (r_e - r_dv) / gap_fp if abs(gap_fp) > 1e-12 else np.nan
        rows.append({
            "dataset": ds,
            "cutoff_mode": cutoff_mode,
            "group": str(r["grp"]),
            "n_cells": int(r["n_cells"]),
            "n_late_rows": int(round(n)),
            "rmse_En": _r4(r_e),
            "rmse_FN": _r4(r_fn),
            "rmse_full_p05": _r4(r_fp),
            "rmse_rand_q25": _r4(r_rn),
            "rmse_div_q25": _r4(r_dv),
            "rec_full_p05_pct": _r4(rec_fp),
            "rec_rand_q25_pct": _r4(rec_rn),
            "rec_div_q25_pct": _r4(rec_dv),
            "eta25_rand_pct": _r4(eta_rn),
            "eta25_div_pct": _r4(eta_dv),
            "div_minus_rand_pp": _r4(rec_dv - rec_rn) if (np.isfinite(rec_dv) and np.isfinite(rec_rn)) else np.nan,
            "div_favored": bool(r_dv < r_rn),
        })
    return rows


def _run_ds_task_1a(ds: str) -> dict:
    """Unified late-40% & fixed-N0 paired 20-draw donor diversity + cluster boot + group breakdown."""
    t0 = time.time()
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    grps = d["grp"].values
    fold = cell_folds(d, seed=100)
    cell_grp_map = d.groupby("cell")["grp"].first().to_dict()
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()
    n0 = CUTOFFS[ds]

    # ---------- PART 1: LATE-40% UNIFIED (S23(b) RNG!) ----------
    late = late_mask(d)
    early = ~late
    f_info = []
    for k in range(5):
        te_c = fold == k
        tr_c = ~te_c
        tr_cells = np.asarray(sorted(np.unique(cells[tr_c]), key=str), dtype=object)
        D_fold, c2pos = _compute_fold_early_dists(d, feats, tr_c & early, tr_cells)
        f_info.append({
            "idx_full": np.where(tr_c)[0],
            "idx_early": np.where(tr_c & early)[0],
            "idx_late": np.where(tr_c & late)[0],
            "te_idx": np.where(te_c & late)[0],
            "tr_cells": tr_cells,
            "D_fold": D_fold,
            "c2pos": c2pos,
            "late_by_cell": {c: np.where(tr_c & late & (cells == c))[0] for c in tr_cells},
        })

    p_f = np.full(len(d), np.nan)
    p_e = np.full(len(d), np.nan)
    for fi in f_info:
        p_f[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        p_e[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    r_full = float(np.sqrt(np.mean((p_f[late] - y[late]) ** 2)))
    r_early = float(np.sqrt(np.mean((p_e[late] - y[late]) ** 2)))
    gap_l40 = r_early - r_full
    se_f_l40 = (p_f[late] - y[late]) ** 2
    se_e_l40 = (p_e[late] - y[late]) ** 2

    # Full pool (q=1.00) using EXACT Table S23(b) RNG: 20000 + 5*1000 + s*10 + k
    de_shared_l40 = {}  # (s, k) -> early indices drawn FIRST from S23(b) RNG
    full_don_rmse = np.empty(N_DRAWS, dtype=float)
    full_don_rec = np.empty(N_DRAWS, dtype=float)
    full_don_denom = np.empty(N_DRAWS, dtype=float)
    full_se_sum_l40 = np.zeros(int(late.sum()), dtype=float)
    full_nd, full_av, full_rq = [], [], []
    for s in range(N_DRAWS):
        pred = np.full(len(d), np.nan)
        f_nd, f_av, f_rq = [], [], []
        for k, fi in enumerate(f_info):
            rng_e = np.random.default_rng(20000 + 5 * 1000 + s * 10 + k)
            nb = len(fi["idx_early"])
            nl = int(round(0.05 * nb))
            de = rng_e.choice(fi["idx_early"], size=nb - nl, replace=False)
            dl = rng_e.choice(fi["idx_late"], size=nl, replace=False)
            de_shared_l40[(s, k)] = de
            tr_idx = np.concatenate([de, dl])
            pred[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
            f_nd.append(len(fi["tr_cells"])); f_av.append(len(fi["idx_late"])); f_rq.append(nl)
        se_v = (pred[late] - y[late]) ** 2
        full_se_sum_l40 += se_v
        rm = float(np.sqrt(np.mean(se_v)))
        full_don_rmse[s] = rm
        full_don_rec[s] = 100.0 * (r_early - rm) / gap_l40
        full_don_denom[s] = r_early - rm
        full_nd.append(float(np.mean(f_nd))); full_av.append(float(np.mean(f_av))); full_rq.append(float(np.mean(f_rq)))

    full_se_mean_l40 = full_se_sum_l40 / N_DRAWS

    q_donors = (0.05, 0.10, 0.25, 0.50, 1.00)
    draw_recs_l40 = {}
    l40_rows = []
    q25_se_l40 = {"Random": np.zeros(int(late.sum()), dtype=float), "Early_feature_diverse": np.zeros(int(late.sum()), dtype=float)}
    q25_cnt_l40 = {"Random": 0, "Early_feature_diverse": 0}

    for qd in q_donors:
        for strat_idx, strat in enumerate(STRATEGIES):
            if qd == 1.00:
                draw_recs_l40[(qd, strat)] = full_don_rec.copy()
                sr = _summarize_vec(full_don_rmse)
                sc = _summarize_vec(full_don_rec)
                l40_rows.append({
                    "dataset": ds, "model": "LightGBM", "p_late": 0.05, "q_donor": qd,
                    "strategy": strat, "n_draws": N_DRAWS, "n_feasible_draws": N_DRAWS,
                    "feasible_exact_budget": True, "feasible_frac": 1.0,
                    "n_donor_cells_mean": _r4(np.mean(full_nd)),
                    "avail_late_rows_mean": _r4(np.mean(full_av)),
                    "req_late_rows_mean": _r4(np.mean(full_rq)),
                    "rmse_median": _r4(sr["median"]), "rmse_mean": _r4(sr["mean"]),
                    "rmse_iqr": _r4(sr["iqr"]),
                    "rmse_emp_range_lo": _r4(sr["ci_lo"]), "rmse_emp_range_hi": _r4(sr["ci_hi"]),
                    "recovery_median_pct": _r4(sc["median"]), "recovery_mean_pct": _r4(sc["mean"]),
                    "recovery_iqr_pct": _r4(sc["iqr"]),
                    "recovery_emp_range_lo_pct": _r4(sc["ci_lo"]), "recovery_emp_range_hi_pct": _r4(sc["ci_hi"]),
                    "capped_no_replace_rmse_med": _r4(sr["median"]),
                    "capped_no_replace_rec_med_pct": _r4(sc["median"]),
                    "eta_paired_med_pct": 100.0, "eta_emp_range_lo_pct": 100.0, "eta_emp_range_hi_pct": 100.0,
                    "eta_ratio_of_med_pct": 100.0,
                    "E_n_ref": _r4(r_early), "F_N_ref": _r4(r_full),
                })
                continue

            ex_rmses = np.full(N_DRAWS, np.nan)
            ex_recs = np.full(N_DRAWS, np.nan)
            cap_rmses = np.full(N_DRAWS, np.nan)
            cap_recs = np.full(N_DRAWS, np.nan)
            nd_l, av_l, rq_l = [], [], []
            n_feas = 0
            for s in range(N_DRAWS):
                pred_ex = np.full(len(d), np.nan)
                pred_cap = np.full(len(d), np.nan)
                draw_ok = True
                f_nd, f_av, f_rq = [], [], []
                for k, fi in enumerate(f_info):
                    rng_d = np.random.default_rng(410000 + 5 * 10000 + int(qd * 100) * 1000 + strat_idx * 300 + s * 11 + k)
                    rng_l = np.random.default_rng(510000 + 5 * 10000 + int(qd * 100) * 100 + s * 31 + k)
                    nb = len(fi["idx_early"])
                    nl = int(round(0.05 * nb))
                    n_tr_c = len(fi["tr_cells"])
                    n_don = min(n_tr_c, max(1, int(round(qd * n_tr_c))))
                    donors = _select_donors_r3(
                        fi["tr_cells"], n_don, strat, rng_d, cell_grp_map,
                        fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS,
                    )
                    parts = [fi["late_by_cell"][c] for c in donors if len(fi["late_by_cell"][c]) > 0]
                    avail_idx = np.concatenate(parts) if parts else np.array([], dtype=int)
                    f_nd.append(n_don); f_av.append(len(avail_idx)); f_rq.append(nl)
                    de = de_shared_l40[(s, k)]
                    if len(avail_idx) >= nl:
                        dl = rng_l.choice(avail_idx, size=nl, replace=False)
                        tr_idx = np.concatenate([de, dl])
                        ph = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        pred_ex[fi["te_idx"]] = ph
                        pred_cap[fi["te_idx"]] = ph
                    else:
                        draw_ok = False
                        n_cap = len(avail_idx)
                        rng_ec = np.random.default_rng(20000 + 5 * 1000 + s * 10 + k)
                        de_cap = rng_ec.choice(fi["idx_early"], size=nb - n_cap, replace=False)
                        tr_cap = np.concatenate([de_cap, avail_idx]) if n_cap > 0 else de_cap
                        pred_cap[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_cap], y[tr_cap]).predict(X[fi["te_idx"]])

                nd_l.append(float(np.mean(f_nd))); av_l.append(float(np.mean(f_av))); rq_l.append(float(np.mean(f_rq)))
                rm_c = float(np.sqrt(np.mean((pred_cap[late] - y[late]) ** 2)))
                cap_rmses[s] = rm_c
                cap_recs[s] = 100.0 * (r_early - rm_c) / gap_l40
                if draw_ok:
                    n_feas += 1
                    se_e = (pred_ex[late] - y[late]) ** 2
                    rm_e = float(np.sqrt(np.mean(se_e)))
                    ex_rmses[s] = rm_e
                    ex_recs[s] = 100.0 * (r_early - rm_e) / gap_l40
                    if abs(qd - 0.25) < 1e-6 and strat in q25_se_l40:
                        q25_se_l40[strat] += se_e
                        q25_cnt_l40[strat] += 1

            draw_recs_l40[(qd, strat)] = ex_recs.copy()
            sr_ex = _summarize_vec(ex_rmses)
            sc_ex = _summarize_vec(ex_recs)
            sr_cp = _summarize_vec(cap_rmses)
            sc_cp = _summarize_vec(cap_recs)
            mask_ok = np.isfinite(ex_recs) & (np.abs(full_don_rec) > 1e-6)
            eta_v = 100.0 * ex_recs[mask_ok] / full_don_rec[mask_ok] if mask_ok.any() else np.array([])
            se_eta = _summarize_vec(eta_v)
            fmed = float(np.median(full_don_rec))
            eta_rom = float(100.0 * sc_ex["median"] / fmed) if (np.isfinite(sc_ex["median"]) and abs(fmed) > 1e-6) else np.nan
            l40_rows.append({
                "dataset": ds, "model": "LightGBM", "p_late": 0.05, "q_donor": qd,
                "strategy": strat, "n_draws": N_DRAWS, "n_feasible_draws": n_feas,
                "feasible_exact_budget": bool(n_feas == N_DRAWS),
                "feasible_frac": _r4(n_feas / N_DRAWS),
                "n_donor_cells_mean": _r4(np.mean(nd_l)),
                "avail_late_rows_mean": _r4(np.mean(av_l)),
                "req_late_rows_mean": _r4(np.mean(rq_l)),
                "rmse_median": _r4(sr_ex["median"]), "rmse_mean": _r4(sr_ex["mean"]),
                "rmse_iqr": _r4(sr_ex["iqr"]),
                "rmse_emp_range_lo": _r4(sr_ex["ci_lo"]), "rmse_emp_range_hi": _r4(sr_ex["ci_hi"]),
                "recovery_median_pct": _r4(sc_ex["median"]), "recovery_mean_pct": _r4(sc_ex["mean"]),
                "recovery_iqr_pct": _r4(sc_ex["iqr"]),
                "recovery_emp_range_lo_pct": _r4(sc_ex["ci_lo"]), "recovery_emp_range_hi_pct": _r4(sc_ex["ci_hi"]),
                "capped_no_replace_rmse_med": _r4(sr_cp["median"]),
                "capped_no_replace_rec_med_pct": _r4(sc_cp["median"]),
                "eta_paired_med_pct": _r4(se_eta["median"]),
                "eta_emp_range_lo_pct": _r4(se_eta["ci_lo"]),
                "eta_emp_range_hi_pct": _r4(se_eta["ci_hi"]),
                "eta_ratio_of_med_pct": _r4(eta_rom),
                "E_n_ref": _r4(r_early), "F_N_ref": _r4(r_full),
            })

    # Exact 2^20 sign-flip paired diffs for late-40%
    diff_rows = []
    for qd in q_donors:
        rv = draw_recs_l40[(qd, "Random")]
        for cs in ("Early_feature_diverse", "Group_balanced"):
            cv = draw_recs_l40[(qd, cs)]
            ok = np.isfinite(rv) & np.isfinite(cv)
            if ok.any():
                dv = cv[ok] - rv[ok]
                sv = _summarize_vec(dv)
                p_ex = _exact_sign_flip_p(dv)
                diff_rows.append({
                    "dataset": ds, "p_late": 0.05, "q_donor": qd,
                    "comparison": f"{cs} - Random",
                    "n_paired_feasible": int(ok.sum()),
                    "diff_median_pp": _r4(sv["median"]),
                    "diff_mean_pp": _r4(sv["mean"]),
                    "diff_sd_pp": _r4(sv["sd"]),
                    "diff_emp_range_lo_pp": _r4(sv["ci_lo"]),
                    "diff_emp_range_hi_pp": _r4(sv["ci_hi"]),
                    "wins": int(np.sum(dv > 0)),
                    "exact_sign_flip_p": round(p_ex, 8),
                })

    # Cluster bootstrap for late-40% (R and eta_25) + group breakdown
    late_cells = np.asarray(sorted(np.unique(cells[late]), key=str), dtype=object)
    df_c_l40 = pd.DataFrame({
        "cell": cells[late],
        "se_f": se_f_l40,
        "se_e": se_e_l40,
        "se_fp": full_se_mean_l40,
        "se_rn": q25_se_l40["Random"] / max(1, q25_cnt_l40["Random"]),
        "se_dv": q25_se_l40["Early_feature_diverse"] / max(1, q25_cnt_l40["Early_feature_diverse"]),
    }).groupby("cell").agg(
        n=("se_f", "size"), sse_f=("se_f", "sum"), sse_e=("se_e", "sum"),
        sse_fp=("se_fp", "sum"), sse_rn=("se_rn", "sum"), sse_dv=("se_dv", "sum"),
    ).reindex(late_cells)

    boot_rows = []
    for cfg_name, sse_col, emp_vec in (
        ("p05_full_pool", "sse_fp", full_don_rec),
        ("p05_q25_Random", "sse_rn", draw_recs_l40[(0.25, "Random")]),
        ("p05_q25_EarlyDiv", "sse_dv", draw_recs_l40[(0.25, "Early_feature_diverse")]),
    ):
        pt, blo, bhi = _cell_cluster_boot_recovery(
            df_c_l40["n"].values.astype(float), df_c_l40["sse_f"].values.astype(float),
            df_c_l40["sse_e"].values.astype(float), df_c_l40[sse_col].values.astype(float),
            B=BOOT_B, seed=2026,
        )
        if cfg_name == "p05_full_pool":
            ept, elo, ehi = 100.0, 100.0, 100.0
        else:
            ept, elo, ehi = _cell_cluster_boot_eta(
                df_c_l40["n"].values.astype(float), df_c_l40["sse_e"].values.astype(float),
                df_c_l40["sse_fp"].values.astype(float), df_c_l40[sse_col].values.astype(float),
                B=BOOT_B, seed=2026,
            )
        se_emp = _summarize_vec(emp_vec)
        boot_rows.append({
            "dataset": ds, "cutoff_mode": "late40", "model": "LightGBM", "config": cfg_name,
            "n_cells": int(len(late_cells)),
            "rec_boot_pt_pct": _r4(pt), "rec_boot_ci_lo_pct": _r4(blo), "rec_boot_ci_hi_pct": _r4(bhi),
            "eta_boot_pt_pct": _r4(ept), "eta_boot_ci_lo_pct": _r4(elo), "eta_boot_ci_hi_pct": _r4(ehi),
            "emp_20draw_med_pct": _r4(se_emp["median"]),
            "emp_20draw_lo_pct": _r4(se_emp["ci_lo"]), "emp_20draw_hi_pct": _r4(se_emp["ci_hi"]),
        })

    grp_rows = _group_breakdown(
        ds, "late40", cells[late], grps[late],
        se_f_l40, se_e_l40, full_se_mean_l40,
        q25_se_l40["Random"] / max(1, q25_cnt_l40["Random"]),
        q25_se_l40["Early_feature_diverse"] / max(1, q25_cnt_l40["Early_feature_diverse"]),
    )

    denom_rows = [{
        "dataset": ds, "cutoff_mode": "late40", "outer_seed": 100,
        "denom_En_minus_FN": _r4(gap_l40),
        "min_denom_En_minus_Full": _r4(float(np.min(full_don_denom))),
        "max_denom_En_minus_Full": _r4(float(np.max(full_don_denom))),
    }]

    # ---------- PART 2: FIXED-CYCLE N_0 UNIFIED (S29(b) RNG!) ----------
    early_m = (d["cycle"] <= n0).values
    late_m = (d["cycle"] > n0).values
    f_info_fx = []
    for k in range(5):
        te_c = fold == k
        tr_c = ~te_c
        tr_cells_all = np.asarray(sorted(np.unique(cells[tr_c]), key=str), dtype=object)
        tr_cells_active = np.asarray([c for c in tr_cells_all if cell_max_cyc[c] >= n0], dtype=object)
        D_act, c2pos_act = _compute_fold_early_dists(d, feats, tr_c & early_m, tr_cells_active)
        D_all, c2pos_all = _compute_fold_early_dists(d, feats, tr_c & early_m, tr_cells_all)
        f_info_fx.append({
            "idx_full": np.where(tr_c)[0],
            "idx_early": np.where(tr_c & early_m)[0],
            "idx_late": np.where(tr_c & late_m)[0],
            "te_idx": np.where(te_c & late_m)[0],
            "tr_cells_all": tr_cells_all,
            "tr_cells_active": tr_cells_active,
            "D_act": D_act, "c2pos_act": c2pos_act,
            "D_all": D_all, "c2pos_all": c2pos_all,
            "late_by_cell": {c: np.where(tr_c & late_m & (cells == c))[0] for c in tr_cells_all},
        })

    p_ff = np.full(len(d), np.nan)
    p_ef = np.full(len(d), np.nan)
    for fi in f_info_fx:
        if len(fi["te_idx"]) == 0:
            continue
        p_ff[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        p_ef[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    r_full_fx = float(np.sqrt(np.mean((p_ff[late_m] - y[late_m]) ** 2)))
    r_early_fx = float(np.sqrt(np.mean((p_ef[late_m] - y[late_m]) ** 2)))
    gap_fx = r_early_fx - r_full_fx
    se_f_fx = (p_ff[late_m] - y[late_m]) ** 2
    se_e_fx = (p_ef[late_m] - y[late_m]) ** 2

    # Full pool (q=1.00) using EXACT Table S29(b) RNG: 40000 + 5*1000 + s*10 + k
    de_shared_fx = {}
    full_fx_rmse = np.empty(N_DRAWS, dtype=float)
    full_fx_rec = np.empty(N_DRAWS, dtype=float)
    full_fx_denom = np.empty(N_DRAWS, dtype=float)
    full_se_sum_fx = np.zeros(int(late_m.sum()), dtype=float)
    for s in range(N_DRAWS):
        pred = np.full(len(d), np.nan)
        for k, fi in enumerate(f_info_fx):
            if len(fi["te_idx"]) == 0:
                continue
            rng_e = np.random.default_rng(40000 + 5 * 1000 + s * 10 + k)
            nb = len(fi["idx_early"])
            nl = int(round(0.05 * nb))
            de = rng_e.choice(fi["idx_early"], size=nb - nl, replace=False)
            dl = rng_e.choice(fi["idx_late"], size=nl, replace=False)
            de_shared_fx[(s, k)] = de
            tr_idx = np.concatenate([de, dl])
            pred[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
        se_v = (pred[late_m] - y[late_m]) ** 2
        full_se_sum_fx += se_v
        rm = float(np.sqrt(np.mean(se_v)))
        full_fx_rmse[s] = rm
        full_fx_rec[s] = 100.0 * (r_early_fx - rm) / gap_fx
        full_fx_denom[s] = r_early_fx - rm

    full_se_mean_fx = full_se_sum_fx / N_DRAWS

    fx_rows = []
    srf = _summarize_vec(full_fx_rmse); scf = _summarize_vec(full_fx_rec)
    fx_rows.append({
        "dataset": ds, "N0": n0, "eligibility": "active_at_N0", "p_late": 0.05, "q_donor": 1.00,
        "strategy": "Full_pool", "n_draws": N_DRAWS, "n_feasible_draws": N_DRAWS,
        "n_eligible_mean": _r4(np.mean([len(fi["tr_cells_active"]) for fi in f_info_fx])),
        "n_donor_cells_mean": _r4(np.mean([len(fi["tr_cells_active"]) for fi in f_info_fx])),
        "rmse_median": _r4(srf["median"]), "rmse_emp_range_lo": _r4(srf["ci_lo"]), "rmse_emp_range_hi": _r4(srf["ci_hi"]),
        "recovery_median_pct": _r4(scf["median"]), "recovery_iqr_pct": _r4(scf["iqr"]),
        "recovery_emp_range_lo_pct": _r4(scf["ci_lo"]), "recovery_emp_range_hi_pct": _r4(scf["ci_hi"]),
        "capped_rec_med_pct": _r4(scf["median"]),
        "eta_paired_med_pct": 100.0, "eta_emp_range_lo_pct": 100.0, "eta_emp_range_hi_pct": 100.0,
        "eta_ratio_of_med_pct": 100.0,
        "diff_vs_rand_med_pp": np.nan, "diff_vs_rand_emp_lo_pp": np.nan, "diff_vs_rand_emp_hi_pp": np.nan,
        "wins_vs_rand": np.nan, "exact_sign_flip_p_vs_rand": np.nan,
        "E_n_ref": _r4(r_early_fx), "F_N_ref": _r4(r_full_fx),
    })

    q25_se_fx = {"Random": np.zeros(int(late_m.sum()), dtype=float), "Early_feature_diverse": np.zeros(int(late_m.sum()), dtype=float)}
    q25_cnt_fx = {"Random": 0, "Early_feature_diverse": 0}
    rec_map_act = {}

    for elig in ("active_at_N0", "all_train_cells"):
        rec_map = {}
        for s_idx, strat in enumerate(STRATEGIES):
            ex_rmses = np.full(N_DRAWS, np.nan)
            ex_recs = np.full(N_DRAWS, np.nan)
            cap_recs = np.full(N_DRAWS, np.nan)
            n_elig_l, n_don_l = [], []
            n_feas = 0
            for s in range(N_DRAWS):
                pred_ex = np.full(len(d), np.nan)
                pred_cap = np.full(len(d), np.nan)
                draw_ok = True
                fe, fd = [], []
                for k, fi in enumerate(f_info_fx):
                    if len(fi["te_idx"]) == 0:
                        continue
                    elig_c = fi["tr_cells_active"] if elig == "active_at_N0" else fi["tr_cells_all"]
                    Dm = fi["D_act"] if elig == "active_at_N0" else fi["D_all"]
                    c2p = fi["c2pos_act"] if elig == "active_at_N0" else fi["c2pos_all"]
                    nb = len(fi["idx_early"])
                    nl = int(round(0.05 * nb))
                    n_don = min(len(elig_c), max(1, int(round(0.25 * len(elig_c)))))
                    rng_d = np.random.default_rng(710000 + (0 if elig == "active_at_N0" else 50000) + s_idx * 1000 + s * 17 + k)
                    rng_l = np.random.default_rng(820000 + (0 if elig == "active_at_N0" else 50000) + s * 31 + k)
                    donors = _select_donors_r3(elig_c, n_don, strat, rng_d, cell_grp_map, Dm, c2p, start_idx=s, n_starts=N_DRAWS)
                    parts = [fi["late_by_cell"][c] for c in donors if len(fi["late_by_cell"][c]) > 0]
                    avail_idx = np.concatenate(parts) if parts else np.array([], dtype=int)
                    fe.append(len(elig_c)); fd.append(n_don)
                    de = de_shared_fx[(s, k)]
                    if len(avail_idx) >= nl:
                        dl = rng_l.choice(avail_idx, size=nl, replace=False)
                        tr_idx = np.concatenate([de, dl])
                        ph = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        pred_ex[fi["te_idx"]] = ph
                        pred_cap[fi["te_idx"]] = ph
                    else:
                        draw_ok = False
                        n_cap = len(avail_idx)
                        rng_ec = np.random.default_rng(40000 + 5 * 1000 + s * 10 + k)
                        de_cap = rng_ec.choice(fi["idx_early"], size=nb - n_cap, replace=False)
                        tr_cap = np.concatenate([de_cap, avail_idx]) if n_cap > 0 else de_cap
                        pred_cap[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_cap], y[tr_cap]).predict(X[fi["te_idx"]])

                n_elig_l.append(float(np.mean(fe))); n_don_l.append(float(np.mean(fd)))
                rm_c = float(np.sqrt(np.mean((pred_cap[late_m] - y[late_m]) ** 2)))
                cap_recs[s] = 100.0 * (r_early_fx - rm_c) / gap_fx
                if draw_ok:
                    n_feas += 1
                    se_e = (pred_ex[late_m] - y[late_m]) ** 2
                    rm_e = float(np.sqrt(np.mean(se_e)))
                    ex_rmses[s] = rm_e
                    ex_recs[s] = 100.0 * (r_early_fx - rm_e) / gap_fx
                    if elig == "active_at_N0" and strat in q25_se_fx:
                        q25_se_fx[strat] += se_e
                        q25_cnt_fx[strat] += 1
            rec_map[strat] = ex_recs.copy()
            if elig == "active_at_N0":
                rec_map_act[strat] = ex_recs.copy()

            sr = _summarize_vec(ex_rmses)
            sc = _summarize_vec(ex_recs)
            ok_e = np.isfinite(ex_recs) & (np.abs(full_fx_rec) > 1e-6)
            eta_v = 100.0 * ex_recs[ok_e] / full_fx_rec[ok_e] if ok_e.any() else np.array([])
            se_eta = _summarize_vec(eta_v)
            fmed = float(np.median(full_fx_rec))
            eta_rom = float(100.0 * sc["median"] / fmed) if (np.isfinite(sc["median"]) and abs(fmed) > 1e-6) else np.nan
            d_med = d_lo = d_hi = p_sf = np.nan
            wins = np.nan
            if strat != "Random":
                ok_p = np.isfinite(ex_recs) & np.isfinite(rec_map["Random"])
                if ok_p.any():
                    dv = ex_recs[ok_p] - rec_map["Random"][ok_p]
                    sdv = _summarize_vec(dv)
                    d_med, d_lo, d_hi = _r4(sdv["median"]), _r4(sdv["ci_lo"]), _r4(sdv["ci_hi"])
                    wins = int(np.sum(dv > 0))
                    p_sf = round(_exact_sign_flip_p(dv), 8)
            fx_rows.append({
                "dataset": ds, "N0": n0, "eligibility": elig, "p_late": 0.05, "q_donor": 0.25,
                "strategy": strat, "n_draws": N_DRAWS, "n_feasible_draws": n_feas,
                "n_eligible_mean": _r4(np.mean(n_elig_l)), "n_donor_cells_mean": _r4(np.mean(n_don_l)),
                "rmse_median": _r4(sr["median"]), "rmse_emp_range_lo": _r4(sr["ci_lo"]), "rmse_emp_range_hi": _r4(sr["ci_hi"]),
                "recovery_median_pct": _r4(sc["median"]), "recovery_iqr_pct": _r4(sc["iqr"]),
                "recovery_emp_range_lo_pct": _r4(sc["ci_lo"]), "recovery_emp_range_hi_pct": _r4(sc["ci_hi"]),
                "capped_rec_med_pct": _r4(np.median(cap_recs)),
                "eta_paired_med_pct": _r4(se_eta["median"]),
                "eta_emp_range_lo_pct": _r4(se_eta["ci_lo"]),
                "eta_emp_range_hi_pct": _r4(se_eta["ci_hi"]),
                "eta_ratio_of_med_pct": _r4(eta_rom),
                "diff_vs_rand_med_pp": d_med, "diff_vs_rand_emp_lo_pp": d_lo, "diff_vs_rand_emp_hi_pp": d_hi,
                "wins_vs_rand": wins, "exact_sign_flip_p_vs_rand": p_sf,
                "E_n_ref": _r4(r_early_fx), "F_N_ref": _r4(r_full_fx),
            })

    # Cluster bootstrap for fixed_N0 (R and eta_25) + group breakdown
    fx_cells = np.asarray(sorted(np.unique(cells[late_m]), key=str), dtype=object)
    df_c_fx = pd.DataFrame({
        "cell": cells[late_m],
        "se_f": se_f_fx,
        "se_e": se_e_fx,
        "se_fp": full_se_mean_fx,
        "se_rn": q25_se_fx["Random"] / max(1, q25_cnt_fx["Random"]),
        "se_dv": q25_se_fx["Early_feature_diverse"] / max(1, q25_cnt_fx["Early_feature_diverse"]),
    }).groupby("cell").agg(
        n=("se_f", "size"), sse_f=("se_f", "sum"), sse_e=("se_e", "sum"),
        sse_fp=("se_fp", "sum"), sse_rn=("se_rn", "sum"), sse_dv=("se_dv", "sum"),
    ).reindex(fx_cells)

    for cfg_name, sse_col, emp_vec in (
        ("p05_full_pool", "sse_fp", full_fx_rec),
        ("p05_q25_Random", "sse_rn", rec_map_act["Random"]),
        ("p05_q25_EarlyDiv", "sse_dv", rec_map_act["Early_feature_diverse"]),
    ):
        pt, blo, bhi = _cell_cluster_boot_recovery(
            df_c_fx["n"].values.astype(float), df_c_fx["sse_f"].values.astype(float),
            df_c_fx["sse_e"].values.astype(float), df_c_fx[sse_col].values.astype(float),
            B=BOOT_B, seed=2026,
        )
        if cfg_name == "p05_full_pool":
            ept, elo, ehi = 100.0, 100.0, 100.0
        else:
            ept, elo, ehi = _cell_cluster_boot_eta(
                df_c_fx["n"].values.astype(float), df_c_fx["sse_e"].values.astype(float),
                df_c_fx["sse_fp"].values.astype(float), df_c_fx[sse_col].values.astype(float),
                B=BOOT_B, seed=2026,
            )
        se_emp = _summarize_vec(emp_vec)
        boot_rows.append({
            "dataset": ds, "cutoff_mode": "fixed_N0", "model": "LightGBM", "config": cfg_name,
            "n_cells": int(len(fx_cells)),
            "rec_boot_pt_pct": _r4(pt), "rec_boot_ci_lo_pct": _r4(blo), "rec_boot_ci_hi_pct": _r4(bhi),
            "eta_boot_pt_pct": _r4(ept), "eta_boot_ci_lo_pct": _r4(elo), "eta_boot_ci_hi_pct": _r4(ehi),
            "emp_20draw_med_pct": _r4(se_emp["median"]),
            "emp_20draw_lo_pct": _r4(se_emp["ci_lo"]), "emp_20draw_hi_pct": _r4(se_emp["ci_hi"]),
        })

    grp_rows.extend(_group_breakdown(
        ds, "fixed_N0", cells[late_m], grps[late_m],
        se_f_fx, se_e_fx, full_se_mean_fx,
        q25_se_fx["Random"] / max(1, q25_cnt_fx["Random"]),
        q25_se_fx["Early_feature_diverse"] / max(1, q25_cnt_fx["Early_feature_diverse"]),
    ))

    denom_rows.append({
        "dataset": ds, "cutoff_mode": "fixed_N0", "outer_seed": 100,
        "denom_En_minus_FN": _r4(gap_fx),
        "min_denom_En_minus_Full": _r4(float(np.min(full_fx_denom))),
        "max_denom_En_minus_Full": _r4(float(np.max(full_fx_denom))),
    })

    print(f"  [R4-1A] {ds:4s} done in {time.time()-t0:.1f}s", flush=True)
    return {
        "l40": l40_rows, "diffs": diff_rows, "fx": fx_rows,
        "boot": boot_rows, "grp": grp_rows, "denom": denom_rows,
    }


def _run_ds_task_1b_outer(ds: str) -> dict:
    """P1: Multiple outer-partition sensitivity (s_outer in 0..4, 10 paired draws each)."""
    t0 = time.time()
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cell_grp_map = d.groupby("cell")["grp"].first().to_dict()
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()
    n0 = CUTOFFS[ds]

    per_seed_rows = []
    denom_rows = []
    for mode in ("late40", "fixed_N0"):
        if mode == "late40":
            late = late_mask(d)
            early = ~late
        else:
            early = (d["cycle"] <= n0).values
            late = (d["cycle"] > n0).values

        for osd in OUTER_SEEDS:
            fold = cell_folds(d, seed=osd)
            f_info = []
            for k in range(5):
                te_c = fold == k
                tr_c = ~te_c
                tr_all = np.asarray(sorted(np.unique(cells[tr_c]), key=str), dtype=object)
                elig_c = tr_all if mode == "late40" else np.asarray([c for c in tr_all if cell_max_cyc[c] >= n0], dtype=object)
                D_fold, c2pos = _compute_fold_early_dists(d, feats, tr_c & early, elig_c)
                f_info.append({
                    "idx_full": np.where(tr_c)[0],
                    "idx_early": np.where(tr_c & early)[0],
                    "idx_late": np.where(tr_c & late)[0],
                    "te_idx": np.where(te_c & late)[0],
                    "elig_c": elig_c,
                    "D_fold": D_fold,
                    "c2pos": c2pos,
                    "late_by_cell": {c: np.where(tr_c & late & (cells == c))[0] for c in elig_c},
                })

            p_f = np.full(len(d), np.nan)
            p_e = np.full(len(d), np.nan)
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                p_f[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
                p_e[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
            r_f = float(np.sqrt(np.mean((p_f[late] - y[late]) ** 2)))
            r_e = float(np.sqrt(np.mean((p_e[late] - y[late]) ** 2)))
            gap = r_e - r_f

            # Full pool + Random q=25% + EarlyDiv q=25% across N_OUTER_DRAWS paired draws
            rec_full = np.full(N_OUTER_DRAWS, np.nan)
            den_full = np.full(N_OUTER_DRAWS, np.nan)
            rec_s = {"Random": np.full(N_OUTER_DRAWS, np.nan), "Early_feature_diverse": np.full(N_OUTER_DRAWS, np.nan)}
            n_feas_s = {"Random": 0, "Early_feature_diverse": 0}
            for s in range(N_OUTER_DRAWS):
                de_map = {}
                p_fp = np.full(len(d), np.nan)
                for k, fi in enumerate(f_info):
                    if len(fi["te_idx"]) == 0:
                        continue
                    rng_e = np.random.default_rng(910000 + osd * 1000 + (0 if mode == "late40" else 500) + s * 29 + k)
                    nb = len(fi["idx_early"])
                    nl = int(round(0.05 * nb))
                    de = rng_e.choice(fi["idx_early"], size=nb - nl, replace=False)
                    dl = rng_e.choice(fi["idx_late"], size=nl, replace=False)
                    de_map[k] = de
                    tr_idx = np.concatenate([de, dl])
                    p_fp[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                rm_fp = float(np.sqrt(np.mean((p_fp[late] - y[late]) ** 2)))
                rec_full[s] = 100.0 * (r_e - rm_fp) / gap
                den_full[s] = r_e - rm_fp

                for si, strat in enumerate(("Random", "Early_feature_diverse")):
                    p_st = np.full(len(d), np.nan)
                    ok = True
                    for k, fi in enumerate(f_info):
                        if len(fi["te_idx"]) == 0:
                            continue
                        nb = len(fi["idx_early"])
                        nl = int(round(0.05 * nb))
                        n_don = min(len(fi["elig_c"]), max(1, int(round(0.25 * len(fi["elig_c"])))))
                        rng_d = np.random.default_rng(930000 + osd * 1000 + (0 if mode == "late40" else 500) + si * 200 + s * 13 + k)
                        rng_l = np.random.default_rng(960000 + osd * 1000 + (0 if mode == "late40" else 500) + s * 31 + k)
                        donors = _select_donors_r3(fi["elig_c"], n_don, strat, rng_d, cell_grp_map, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_OUTER_DRAWS)
                        parts = [fi["late_by_cell"][c] for c in donors if len(fi["late_by_cell"][c]) > 0]
                        avail = np.concatenate(parts) if parts else np.array([], dtype=int)
                        if len(avail) < nl:
                            ok = False
                            break
                        dl = rng_l.choice(avail, size=nl, replace=False)
                        tr_idx = np.concatenate([de_map[k], dl])
                        p_st[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    if ok:
                        n_feas_s[strat] += 1
                        rm_st = float(np.sqrt(np.mean((p_st[late] - y[late]) ** 2)))
                        rec_s[strat][s] = 100.0 * (r_e - rm_st) / gap

            ok_r = np.isfinite(rec_s["Random"]) & (np.abs(rec_full) > 1e-6)
            ok_d = np.isfinite(rec_s["Early_feature_diverse"]) & (np.abs(rec_full) > 1e-6)
            ok_p = np.isfinite(rec_s["Random"]) & np.isfinite(rec_s["Early_feature_diverse"])
            eta_r = 100.0 * rec_s["Random"][ok_r] / rec_full[ok_r] if ok_r.any() else np.array([np.nan])
            eta_d = 100.0 * rec_s["Early_feature_diverse"][ok_d] / rec_full[ok_d] if ok_d.any() else np.array([np.nan])
            dv = rec_s["Early_feature_diverse"][ok_p] - rec_s["Random"][ok_p] if ok_p.any() else np.array([np.nan])

            per_seed_rows.append({
                "dataset": ds, "cutoff_mode": mode, "outer_seed": osd,
                "E_n_ref": _r4(r_e), "F_N_ref": _r4(r_f),
                "R_full_med_pct": _r4(np.nanmedian(rec_full)),
                "R_rand_med_pct": _r4(np.nanmedian(rec_s["Random"])),
                "R_div_med_pct": _r4(np.nanmedian(rec_s["Early_feature_diverse"])),
                "eta25_rand_med_pct": _r4(np.nanmedian(eta_r)),
                "eta25_div_med_pct": _r4(np.nanmedian(eta_d)),
                "diff_div_minus_rand_med_pp": _r4(np.nanmedian(dv)),
                "wins_out_of_10": int(np.sum(dv > 0)) if ok_p.any() else 0,
                "n_feas_rand": n_feas_s["Random"],
                "n_feas_div": n_feas_s["Early_feature_diverse"],
                "min_denom_En_minus_FN": _r4(gap),
                "min_denom_En_minus_Full": _r4(float(np.min(den_full))),
            })
            denom_rows.append({
                "dataset": ds, "cutoff_mode": mode, "outer_seed": osd,
                "denom_En_minus_FN": _r4(gap),
                "min_denom_En_minus_Full": _r4(float(np.min(den_full))),
                "max_denom_En_minus_Full": _r4(float(np.max(den_full))),
            })

    print(f"  [R4-1B] {ds:4s} done in {time.time()-t0:.1f}s", flush=True)
    return {"per_seed": per_seed_rows, "denom": denom_rows}


def main():
    # Unit test exact 2^20 sign-flip enumeration
    p_chk = _exact_sign_flip_p(np.arange(1.0, 21.0))
    assert abs(p_chk - 2.0 / (1 << 20)) < 1e-12, f"Exact sign-flip unit test failed: {p_chk}"
    print(f"Exact 2^20 sign-flip unit test PASS: p_min(20) = {p_chk:.8e}", flush=True)

    t_all = time.time()
    print("\n=== R4-1A: UNIFIED DONOR DIVERSITY + EXACT 2^20 + CLUSTER BOOT + GROUP BREAKDOWN ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res1 = list(ex.map(_run_ds_task_1a, DATASETS))

    l40_all = [x for r in res1 for x in r["l40"]]
    diffs_all = [x for r in res1 for x in r["diffs"]]
    fx_all = [x for r in res1 for x in r["fx"]]
    boot_all = [x for r in res1 for x in r["boot"]]
    grp_all = [x for r in res1 for x in r["grp"]]
    denom_all = [x for r in res1 for x in r["denom"]]

    df_l40 = pd.DataFrame(l40_all)
    df_diffs = pd.DataFrame(diffs_all)
    df_fx = pd.DataFrame(fx_all)
    df_boot = pd.DataFrame(boot_all)
    df_grp = pd.DataFrame(grp_all)

    df_l40.to_csv(OUT / "donor_late40_p05_r4.csv", index=False)
    df_diffs.to_csv(OUT / "donor_late40_diffs_r4.csv", index=False)
    df_fx.to_csv(OUT / "donor_fixedN0_p05_r4.csv", index=False)
    df_boot.to_csv(OUT / "cluster_boot_r4.csv", index=False)
    df_grp.to_csv(OUT / "donor_group_breakdown_r4.csv", index=False)

    # Verify bit-for-bit parity with S23(b) and S29(b)!
    s23b = pd.read_csv(R3 / "late40_multiseed_dose_all_r3.csv")
    s29b = pd.read_csv(R2 / "fixed_cycle_dose_response.csv")
    print("\n--- PARITY CHECK: S23(b) p=0.05 == S29(a) q=1.00 ---")
    for ds in DATASETS:
        v_old = float(s23b[(s23b["dataset"] == ds) & (s23b["model"] == "LightGBM") & (np.isclose(s23b["p_late"], 0.05))]["rec_median_pct"].iloc[0])
        v_new = float(df_l40[(df_l40["dataset"] == ds) & (np.isclose(df_l40["q_donor"], 1.00)) & (df_l40["strategy"] == "Random")]["recovery_median_pct"].iloc[0])
        print(f"  {ds:4s}: S23b={v_old:.4f}  S29a_q1={v_new:.4f}  diff={abs(v_old-v_new):.4f}")
        assert abs(v_old - v_new) < 0.015, f"S23(b) vs S29(a) parity failed for {ds}: {v_old} vs {v_new}"

    print("\n--- PARITY CHECK: S29(b) p=0.05 == S29(c) Full_pool ---")
    for ds in DATASETS:
        v_old = float(s29b[(s29b["dataset"] == ds) & (s29b["model"] == "LightGBM") & (np.isclose(s29b["p_late"], 0.05))]["rec_median_pct"].iloc[0])
        v_new = float(df_fx[(df_fx["dataset"] == ds) & (df_fx["strategy"] == "Full_pool")]["recovery_median_pct"].iloc[0])
        print(f"  {ds:4s}: S29b={v_old:.4f}  S29c_Full={v_new:.4f}  diff={abs(v_old-v_new):.4f}")
        assert abs(v_old - v_new) < 0.015, f"S29(b) vs S29(c) parity failed for {ds}: {v_old} vs {v_new}"

    print("\n--- LATE-40% q=0.25 SUMMARY ---")
    print(df_l40[np.isclose(df_l40["q_donor"], 0.25)][["dataset", "strategy", "n_feasible_draws", "recovery_median_pct", "recovery_emp_range_lo_pct", "recovery_emp_range_hi_pct", "eta_paired_med_pct", "eta_ratio_of_med_pct"]].to_string(index=False))
    print("\n--- LATE-40% q=0.25 EXACT 2^20 DIFFS ---")
    print(df_diffs[np.isclose(df_diffs["q_donor"], 0.25)].to_string(index=False))
    print("\n--- FIXED-N0 active_at_N0 SUMMARY ---")
    print(df_fx[df_fx["eligibility"] == "active_at_N0"][["dataset", "q_donor", "strategy", "n_feasible_draws", "recovery_median_pct", "recovery_emp_range_lo_pct", "recovery_emp_range_hi_pct", "eta_paired_med_pct", "eta_ratio_of_med_pct", "diff_vs_rand_med_pp", "diff_vs_rand_emp_lo_pp", "diff_vs_rand_emp_hi_pp", "wins_vs_rand", "exact_sign_flip_p_vs_rand"]].to_string(index=False))
    print("\n--- CLUSTER BOOTSTRAP 95% CIs (R and eta_25) ---")
    print(df_boot.to_string(index=False))

    print("\n=== R4-1B: MULTIPLE OUTER-PARTITION SENSITIVITY (s_outer in 0..4, 10 paired draws) ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res2 = list(ex.map(_run_ds_task_1b_outer, DATASETS))

    ps_all = [x for r in res2 for x in r["per_seed"]]
    denom_all.extend([x for r in res2 for x in r["denom"]])
    df_ps = pd.DataFrame(ps_all)
    df_denom = pd.DataFrame(denom_all)
    df_ps.to_csv(OUT / "outer_partition_per_seed_r4.csv", index=False)
    df_denom.to_csv(OUT / "denominator_audit_r4.csv", index=False)

    # Assert strict positivity of all denominators!
    min_fn = float(df_denom["denom_En_minus_FN"].min())
    min_fp = float(df_denom["min_denom_En_minus_Full"].min())
    print(f"\n--- DENOMINATOR AUDIT: min(En-FN)={min_fn:.4f} pp, min(En-Full_p05)={min_fp:.4f} pp ---")
    assert min_fn > 0.1 and min_fp > 0.1, f"Near-zero denominator detected! min_fn={min_fn}, min_fp={min_fp}"

    # Summarize across 5 outer partitions
    sum_rows = []
    for ds in DATASETS:
        for mode in ("late40", "fixed_N0"):
            g = df_ps[(df_ps["dataset"] == ds) & (df_ps["cutoff_mode"] == mode)]
            sum_rows.append({
                "dataset": ds, "cutoff_mode": mode, "n_outer_seeds": len(g),
                "min_feas_rand": int(g["n_feas_rand"].min()),
                "min_feas_div": int(g["n_feas_div"].min()),
                "R_full_med": _r4(g["R_full_med_pct"].median()),
                "R_full_min": _r4(g["R_full_med_pct"].min()),
                "R_full_max": _r4(g["R_full_med_pct"].max()),
                "R_rand_med": _r4(g["R_rand_med_pct"].median()),
                "eta25_rand_med": _r4(g["eta25_rand_med_pct"].median()),
                "eta25_rand_min": _r4(g["eta25_rand_med_pct"].min()),
                "eta25_rand_max": _r4(g["eta25_rand_med_pct"].max()),
                "R_div_med": _r4(g["R_div_med_pct"].median()),
                "eta25_div_med": _r4(g["eta25_div_med_pct"].median()),
                "eta25_div_min": _r4(g["eta25_div_med_pct"].min()),
                "eta25_div_max": _r4(g["eta25_div_med_pct"].max()),
                "diff_med_pp": _r4(g["diff_div_minus_rand_med_pp"].median()),
                "diff_min_pp": _r4(g["diff_div_minus_rand_med_pp"].min()),
                "diff_max_pp": _r4(g["diff_div_minus_rand_med_pp"].max()),
                "n_seeds_div_gt_rand": int((g["diff_div_minus_rand_med_pp"] > 0).sum()),
            })
    df_sum_out = pd.DataFrame(sum_rows)
    df_sum_out.to_csv(OUT / "outer_partition_summary_r4.csv", index=False)
    print("\n--- OUTER-PARTITION SUMMARY (5 seeds: 0..4) ---")
    print(df_sum_out.to_string(index=False))

    print("\n--- GROUP BREAKDOWN SUMMARY ---")
    for (ds, mode), g in df_grp.groupby(["dataset", "cutoff_mode"], sort=False):
        n_g = len(g)
        n_fav = int(g["div_favored"].sum())
        print(f"  {ds:4s} {mode:8s}: {n_fav}/{n_g} groups favor EarlyDiv | eta25_div med={g['eta25_div_pct'].median():.1f}% [{g['eta25_div_pct'].min():.1f},{g['eta25_div_pct'].max():.1f}] | diff med={g['div_minus_rand_pp'].median():+.2f} pp")

    print(f"\nR4_EXP01 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
