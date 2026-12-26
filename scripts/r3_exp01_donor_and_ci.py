"""Round-3 Experiment 1:
1. Strictly leak-free per-outer-fold early-feature standardization (Algorithm S1).
2. Exp R3-1: Equal 20-draw paired retrospective donor-cell diversity (late-40%, LightGBM)
   - p_late in (0.01, 0.05, 0.10), q_donor in (0.05, 0.10, 0.25, 0.50, 1.00)
   - Strategies: Random, Group_balanced, Early_feature_diverse (all 20 paired draws!)
   - Outputs: donor_cell_diversity_r3_paired20.csv, donor_paired_diffs_r3.csv
3. Exp R3-2: Prospective fixed-cycle N_0 x donor-cell diversity (p_late = 0.05, LightGBM, 20 paired draws)
   - Strictly decision-time eligibility (t <= N_0): active_at_N0 (max_cycle >= N_0)
   - Sensitivity variant: all_train_cells
   - Output: prospective_fixed_donor_diversity_r3.csv
4. Exp R3-3: Cell-cluster bootstrap 95% CIs (B = 4,000) for headline p_late = 5% recovery
   - Late-40% and fixed-cycle N_0, Ridge & LightGBM
   - Also LightGBM retrospective q_donor = 0.25 Early_feature_diverse
   - Output: recovery_p05_cluster_bootstrap_ci.csv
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
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev_r3"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS
from r2_exp01_donor_and_fixed_dose import cell_folds

DATASETS = ("matr", "hust", "xjtu", "tju")
STRATEGIES = ("Random", "Group_balanced", "Early_feature_diverse")
N_DRAWS = 20
BOOT_B = 4000


def _summarize_vec(vals) -> dict:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {
            "mean": np.nan, "median": np.nan, "sd": np.nan, "iqr": np.nan,
            "q25": np.nan, "q75": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
        }
    q25, med, q75 = np.percentile(a, [25, 50, 75])
    lo, hi = np.percentile(a, [2.5, 97.5])
    return {
        "mean": float(np.mean(a)),
        "median": float(med),
        "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def _exact_or_mc_sign_flip_p(diffs: np.ndarray, seed: int = 2026) -> float:
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(d)))
    if n <= 16:
        signs = np.array([[(m >> j) & 1 for j in range(n)] for m in range(1 << n)], dtype=float)
        signs = signs * 2.0 - 1.0
        means = np.abs(signs @ d / n)
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    n_mc = 50000
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    means = np.abs(signs @ d / n)
    return float((1 + np.sum(means >= obs - 1e-12)) / (n_mc + 1))


def _compute_fold_early_dists(
    d: pd.DataFrame,
    feats: list[str],
    tr_early_mask: np.ndarray,
    eligible_cells: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Strictly per-outer-fold early-feature standardization (Algorithm S1)."""
    u_cells = np.asarray(sorted(list(eligible_cells), key=str), dtype=object)
    cell_to_pos = {c: i for i, c in enumerate(u_cells)}
    em = (
        d.loc[tr_early_mask & d["cell"].isin(u_cells)]
        .groupby("cell")[feats]
        .mean()
        .reindex(u_cells)
    )
    imp = SimpleImputer(strategy="median").fit_transform(em.values.astype(float))
    sc = StandardScaler().fit_transform(imp)
    diff = sc[:, None, :] - sc[None, :, :]
    D = np.sqrt(np.sum(diff ** 2, axis=2))
    return D, cell_to_pos


def _select_donors_r3(
    eligible_cells: np.ndarray,
    n_donors: int,
    strategy: str,
    rng: np.random.Generator,
    cell_grp_map: dict,
    early_dist_mat: np.ndarray,
    cell_to_pos: dict,
    start_idx: int = 0,
    n_starts: int = N_DRAWS,
) -> np.ndarray:
    u_cells = np.asarray(sorted(list(eligible_cells), key=str), dtype=object)
    m = len(u_cells)
    if n_donors >= m:
        return u_cells.copy()
    if strategy == "Random":
        return rng.choice(u_cells, size=n_donors, replace=False)
    if strategy == "Group_balanced":
        groups: dict = {}
        for c in u_cells:
            groups.setdefault(cell_grp_map[c], []).append(c)
        g_keys = sorted(groups.keys(), key=str)
        exact = [len(groups[g]) * n_donors / m for g in g_keys]
        alloc = [min(len(groups[g]), int(np.floor(ex))) for g, ex in zip(g_keys, exact)]
        rem = n_donors - sum(alloc)
        if rem > 0:
            order = np.argsort([-(ex - int(np.floor(ex))) for ex in exact])
            for oi in order:
                g = g_keys[oi]
                if alloc[oi] < len(groups[g]):
                    alloc[oi] += 1
                    rem -= 1
                    if rem == 0:
                        break
        for oi, g in enumerate(g_keys):
            while rem > 0 and alloc[oi] < len(groups[g]):
                alloc[oi] += 1
                rem -= 1
        picked = []
        for g, k_take in zip(g_keys, alloc):
            if k_take > 0:
                picked.append(rng.choice(np.asarray(groups[g], dtype=object), size=k_take, replace=False))
        return np.concatenate(picked)
    if strategy == "Early_feature_diverse":
        pos = np.array([cell_to_pos[c] for c in u_cells], dtype=int)
        subD = early_dist_mat[np.ix_(pos, pos)]
        mean_d = subD.mean(axis=1)
        order_init = np.argsort(mean_d, kind="mergesort")
        rank_positions = np.linspace(0, m - 1, n_starts, dtype=int)
        first = int(order_init[rank_positions[start_idx % n_starts]])
        chosen = [first]
        min_d = subD[:, first].copy()
        min_d[first] = -1.0
        while len(chosen) < n_donors:
            nxt = int(np.argmax(min_d))
            chosen.append(nxt)
            min_d = np.minimum(min_d, subD[:, nxt])
            min_d[chosen] = -1.0
        return u_cells[np.array(chosen, dtype=int)]
    raise ValueError(strategy)


def _cell_cluster_boot_recovery(
    n_i: np.ndarray,
    sse_full: np.ndarray,
    sse_early: np.ndarray,
    sse_cand: np.ndarray,
    B: int = BOOT_B,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Compute pooled recovery point estimate and 95% cell-cluster bootstrap CI."""
    m = len(n_i)
    r_f = math.sqrt(float(sse_full.sum() / n_i.sum()))
    r_e = math.sqrt(float(sse_early.sum() / n_i.sum()))
    r_c = math.sqrt(float(sse_cand.sum() / n_i.sum()))
    gap = r_e - r_f
    pt = 100.0 * (r_e - r_c) / gap if abs(gap) > 1e-12 else np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    rf_b = np.sqrt(sse_full[idx].sum(axis=1) / ns)
    re_b = np.sqrt(sse_early[idx].sum(axis=1) / ns)
    rc_b = np.sqrt(sse_cand[idx].sum(axis=1) / ns)
    gap_b = re_b - rf_b
    valid = np.abs(gap_b) > 1e-12
    rec_b = 100.0 * (re_b[valid] - rc_b[valid]) / gap_b[valid]
    lo, hi = np.percentile(rec_b, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


def _run_ds_r3_1(ds: str) -> dict:
    """Worker for Exp R3-1 (retrospective late-40% paired 20-draw donor diversity) + cell SSEs for q=0.25 div."""
    t0 = time.time()
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    late = late_mask(d)
    early = ~late
    fold = cell_folds(d, seed=100)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cell_grp_map = d.groupby("cell")["grp"].first().to_dict()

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

    # Baselines F_N and E_n
    p_f = np.full(len(d), np.nan)
    p_e = np.full(len(d), np.nan)
    for fi in f_info:
        p_f[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        p_e[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    r_full = float(np.sqrt(np.mean((p_f[late] - y[late]) ** 2)))
    r_early = float(np.sqrt(np.mean((p_e[late] - y[late]) ** 2)))
    gap = r_early - r_full

    # Per-cell SSE tracking for baselines & q=0.25 p=0.05 Early_feature_diverse
    late_cells = np.asarray(sorted(np.unique(cells[late]), key=str), dtype=object)
    df_base = pd.DataFrame({
        "cell": cells[late],
        "se_f": (p_f[late] - y[late]) ** 2,
        "se_e": (p_e[late] - y[late]) ** 2,
    }).groupby("cell").agg(n=("se_f", "size"), sse_f=("se_f", "sum"), sse_e=("se_e", "sum")).reindex(late_cells)

    p_lates = (0.01, 0.05, 0.10)
    q_donors = (0.05, 0.10, 0.25, 0.50, 1.00)

    # Store per-draw exact recoveries for paired tests & retained ratios
    draw_recs = {}  # (pl, qd, strat) -> list of length N_DRAWS (nan if infeasible)
    summary_rows = []
    q25_div_sse_sum = np.zeros(len(late_cells), dtype=float)
    q25_div_sse_cnt = 0

    for pl in p_lates:
        # First evaluate q_donor == 1.00 ONCE per draw s so all strategies share identical full-pool baseline
        full_don_rmse = np.empty(N_DRAWS, dtype=float)
        full_don_rec = np.empty(N_DRAWS, dtype=float)
        full_don_nd, full_don_av, full_don_rq = [], [], []
        for s in range(N_DRAWS):
            pred = np.full(len(d), np.nan)
            f_nd, f_av, f_rq = [], [], []
            for k, fi in enumerate(f_info):
                rng_e = np.random.default_rng(310000 + int(pl * 100) * 10000 + s * 31 + k)
                rng_l = np.random.default_rng(510000 + int(pl * 100) * 10000 + 100 * 100 + s * 31 + k)
                n_budget = len(fi["idx_early"])
                n_late_req = int(round(pl * n_budget))
                avail_idx = fi["idx_late"]
                assert len(avail_idx) >= n_late_req
                de = rng_e.choice(fi["idx_early"], size=n_budget - n_late_req, replace=False)
                dl = rng_l.choice(avail_idx, size=n_late_req, replace=False)
                tr_idx = np.concatenate([de, dl])
                pred[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                f_nd.append(len(fi["tr_cells"])); f_av.append(len(avail_idx)); f_rq.append(n_late_req)
            rm = float(np.sqrt(np.mean((pred[late] - y[late]) ** 2)))
            full_don_rmse[s] = rm
            full_don_rec[s] = 100.0 * (r_early - rm) / gap
            full_don_nd.append(float(np.mean(f_nd)))
            full_don_av.append(float(np.mean(f_av)))
            full_don_rq.append(float(np.mean(f_rq)))

        for qd in q_donors:
            for strat_idx, strat in enumerate(STRATEGIES):
                if qd == 1.00:
                    draw_recs[(pl, qd, strat)] = full_don_rec.copy()
                    sr = _summarize_vec(full_don_rmse)
                    sc = _summarize_vec(full_don_rec)
                    summary_rows.append({
                        "dataset": ds, "model": "LightGBM", "p_late": pl, "q_donor": qd,
                        "strategy": strat, "n_draws": N_DRAWS, "n_feasible_draws": N_DRAWS,
                        "feasible_exact_budget": True, "feasible_frac": 1.0,
                        "n_donor_cells_mean": round(float(np.mean(full_don_nd)), 1),
                        "avail_late_rows_mean": round(float(np.mean(full_don_av)), 1),
                        "req_late_rows_mean": round(float(np.mean(full_don_rq)), 1),
                        "rmse_median": round(sr["median"], 4), "rmse_mean": round(sr["mean"], 4),
                        "rmse_iqr": round(sr["iqr"], 4),
                        "rmse_ci_lo": round(sr["ci_lo"], 4), "rmse_ci_hi": round(sr["ci_hi"], 4),
                        "recovery_median_pct": round(sc["median"], 2),
                        "recovery_mean_pct": round(sc["mean"], 2),
                        "recovery_iqr_pct": round(sc["iqr"], 2),
                        "recovery_ci_lo_pct": round(sc["ci_lo"], 2),
                        "recovery_ci_hi_pct": round(sc["ci_hi"], 2),
                        "capped_no_replace_rmse_med": round(sr["median"], 4),
                        "capped_no_replace_rec_med_pct": round(sc["median"], 2),
                        "eta_paired_med_pct": 100.0, "eta_paired_ci_lo_pct": 100.0, "eta_paired_ci_hi_pct": 100.0,
                        "eta_ratio_of_med_pct": 100.0,
                        "E_n_ref": round(r_early, 4), "F_N_ref": round(r_full, 4),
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
                        # IDENTICAL early-row draw across all 3 strategies for fixed (pl, s, k)
                        rng_e = np.random.default_rng(310000 + int(pl * 100) * 10000 + s * 31 + k)
                        rng_d = np.random.default_rng(410000 + int(pl * 100) * 10000 + int(qd * 100) * 1000 + strat_idx * 300 + s * 11 + k)
                        rng_l = np.random.default_rng(510000 + int(pl * 100) * 10000 + int(qd * 100) * 100 + s * 31 + k)
                        n_budget = len(fi["idx_early"])
                        n_late_req = int(round(pl * n_budget))
                        n_tr_c = len(fi["tr_cells"])
                        n_don = min(n_tr_c, max(1, int(round(qd * n_tr_c))))
                        donors = _select_donors_r3(
                            fi["tr_cells"], n_don, strat, rng_d, cell_grp_map,
                            fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS,
                        )
                        parts = [fi["late_by_cell"][c] for c in donors if len(fi["late_by_cell"][c]) > 0]
                        avail_idx = np.concatenate(parts) if parts else np.array([], dtype=int)
                        f_nd.append(n_don); f_av.append(len(avail_idx)); f_rq.append(n_late_req)

                        if len(avail_idx) >= n_late_req:
                            de = rng_e.choice(fi["idx_early"], size=n_budget - n_late_req, replace=False)
                            dl = rng_l.choice(avail_idx, size=n_late_req, replace=False)
                            tr_idx = np.concatenate([de, dl])
                            p_hat = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                            pred_ex[fi["te_idx"]] = p_hat
                            pred_cap[fi["te_idx"]] = p_hat
                        else:
                            draw_ok = False
                            n_cap = len(avail_idx)
                            de_cap = rng_e.choice(fi["idx_early"], size=n_budget - n_cap, replace=False)
                            tr_cap = np.concatenate([de_cap, avail_idx]) if n_cap > 0 else de_cap
                            pred_cap[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_cap], y[tr_cap]).predict(X[fi["te_idx"]])

                    nd_l.append(float(np.mean(f_nd)))
                    av_l.append(float(np.mean(f_av)))
                    rq_l.append(float(np.mean(f_rq)))

                    rm_c = float(np.sqrt(np.mean((pred_cap[late] - y[late]) ** 2)))
                    cap_rmses[s] = rm_c
                    cap_recs[s] = 100.0 * (r_early - rm_c) / gap
                    if draw_ok:
                        n_feas += 1
                        rm_e = float(np.sqrt(np.mean((pred_ex[late] - y[late]) ** 2)))
                        ex_rmses[s] = rm_e
                        ex_recs[s] = 100.0 * (r_early - rm_e) / gap
                        if abs(pl - 0.05) < 1e-6 and abs(qd - 0.25) < 1e-6 and strat == "Early_feature_diverse":
                            se_c = pd.Series((pred_ex[late] - y[late]) ** 2).groupby(cells[late]).sum().reindex(late_cells).values
                            q25_div_sse_sum += se_c
                            q25_div_sse_cnt += 1

                draw_recs[(pl, qd, strat)] = ex_recs.copy()
                sr_ex = _summarize_vec(ex_rmses)
                sc_ex = _summarize_vec(ex_recs)
                sr_cp = _summarize_vec(cap_rmses)
                sc_cp = _summarize_vec(cap_recs)
                # Retained ratio eta_q = R_s(p,q) / R_s(p,1.0) on feasible draws
                mask_ok = np.isfinite(ex_recs) & (np.abs(full_don_rec) > 1e-6)
                eta_vec = 100.0 * ex_recs[mask_ok] / full_don_rec[mask_ok] if mask_ok.any() else np.array([])
                se_eta = _summarize_vec(eta_vec)
                full_med = float(np.median(full_don_rec))
                eta_rom = float(100.0 * sc_ex["median"] / full_med) if (np.isfinite(sc_ex["median"]) and abs(full_med) > 1e-6) else np.nan

                summary_rows.append({
                    "dataset": ds, "model": "LightGBM", "p_late": pl, "q_donor": qd,
                    "strategy": strat, "n_draws": N_DRAWS, "n_feasible_draws": n_feas,
                    "feasible_exact_budget": bool(n_feas == N_DRAWS),
                    "feasible_frac": round(n_feas / N_DRAWS, 3),
                    "n_donor_cells_mean": round(float(np.mean(nd_l)), 1),
                    "avail_late_rows_mean": round(float(np.mean(av_l)), 1),
                    "req_late_rows_mean": round(float(np.mean(rq_l)), 1),
                    "rmse_median": round(sr_ex["median"], 4) if np.isfinite(sr_ex["median"]) else np.nan,
                    "rmse_mean": round(sr_ex["mean"], 4) if np.isfinite(sr_ex["mean"]) else np.nan,
                    "rmse_iqr": round(sr_ex["iqr"], 4) if np.isfinite(sr_ex["iqr"]) else np.nan,
                    "rmse_ci_lo": round(sr_ex["ci_lo"], 4) if np.isfinite(sr_ex["ci_lo"]) else np.nan,
                    "rmse_ci_hi": round(sr_ex["ci_hi"], 4) if np.isfinite(sr_ex["ci_hi"]) else np.nan,
                    "recovery_median_pct": round(sc_ex["median"], 2) if np.isfinite(sc_ex["median"]) else np.nan,
                    "recovery_mean_pct": round(sc_ex["mean"], 2) if np.isfinite(sc_ex["mean"]) else np.nan,
                    "recovery_iqr_pct": round(sc_ex["iqr"], 2) if np.isfinite(sc_ex["iqr"]) else np.nan,
                    "recovery_ci_lo_pct": round(sc_ex["ci_lo"], 2) if np.isfinite(sc_ex["ci_lo"]) else np.nan,
                    "recovery_ci_hi_pct": round(sc_ex["ci_hi"], 2) if np.isfinite(sc_ex["ci_hi"]) else np.nan,
                    "capped_no_replace_rmse_med": round(sr_cp["median"], 4),
                    "capped_no_replace_rec_med_pct": round(sc_cp["median"], 2),
                    "eta_paired_med_pct": round(se_eta["median"], 2) if np.isfinite(se_eta["median"]) else np.nan,
                    "eta_paired_ci_lo_pct": round(se_eta["ci_lo"], 2) if np.isfinite(se_eta["ci_lo"]) else np.nan,
                    "eta_paired_ci_hi_pct": round(se_eta["ci_hi"], 2) if np.isfinite(se_eta["ci_hi"]) else np.nan,
                    "eta_ratio_of_med_pct": round(eta_rom, 2) if np.isfinite(eta_rom) else np.nan,
                    "E_n_ref": round(r_early, 4), "F_N_ref": round(r_full, 4),
                })

    # Paired diffs at p_late = 0.05 across all feasible q_donors
    diff_rows = []
    for qd in q_donors:
        rand_v = draw_recs[(0.05, qd, "Random")]
        for comp_strat in ("Early_feature_diverse", "Group_balanced"):
            comp_v = draw_recs[(0.05, qd, comp_strat)]
            ok = np.isfinite(rand_v) & np.isfinite(comp_v)
            if ok.any():
                dv = comp_v[ok] - rand_v[ok]
                sv = _summarize_vec(dv)
                p_sf = _exact_or_mc_sign_flip_p(dv)
                wins = int(np.sum(dv > 0))
                diff_rows.append({
                    "dataset": ds, "p_late": 0.05, "q_donor": qd,
                    "comparison": f"{comp_strat} - Random",
                    "n_paired_feasible": int(ok.sum()),
                    "diff_median_pp": round(sv["median"], 2),
                    "diff_mean_pp": round(sv["mean"], 2),
                    "diff_sd_pp": round(sv["sd"], 2),
                    "diff_ci_lo_pp": round(sv["ci_lo"], 2),
                    "diff_ci_hi_pp": round(sv["ci_hi"], 2),
                    "wins": wins,
                    "sign_flip_p": round(p_sf, 6),
                })

    # Cell-cluster bootstrap CI for q=0.25 p=0.05 Early_feature_diverse
    boot_q25 = None
    if q25_div_sse_cnt > 0:
        sse_q25 = q25_div_sse_sum / q25_div_sse_cnt
        pt, lo, hi = _cell_cluster_boot_recovery(
            df_base["n"].values.astype(float),
            df_base["sse_f"].values.astype(float),
            df_base["sse_e"].values.astype(float),
            sse_q25,
            B=BOOT_B, seed=2026,
        )
        boot_q25 = {
            "dataset": ds, "cutoff_mode": "late40", "model": "LightGBM",
            "config": "p05_q25_EarlyDiv", "n_cells": int(len(late_cells)),
            "rec_point_mean_sse_pct": round(pt, 2),
            "cluster_boot_ci_lo_pct": round(lo, 2),
            "cluster_boot_ci_hi_pct": round(hi, 2),
            "resamp_20seed_med_pct": round(float(np.median(draw_recs[(0.05, 0.25, "Early_feature_diverse")])), 2),
            "resamp_20seed_ci_lo_pct": round(float(np.percentile(draw_recs[(0.05, 0.25, "Early_feature_diverse")], 2.5)), 2),
            "resamp_20seed_ci_hi_pct": round(float(np.percentile(draw_recs[(0.05, 0.25, "Early_feature_diverse")], 97.5)), 2),
        }

    print(f"  [R3-1] {ds:4s} done in {time.time()-t0:.1f}s", flush=True)
    return {"summary": summary_rows, "diffs": diff_rows, "boot_q25": boot_q25}


def _run_ds_r3_2_prospective(ds: str) -> list[dict]:
    """Worker for Exp R3-2: Prospective fixed-cycle N_0 x donor-cell diversity (p_late=0.05, 20 paired draws).
    Strictly decision-time eligibility (t <= N_0): active_at_N0 (max_cycle >= N_0) + sensitivity all_train_cells.
    """
    t0 = time.time()
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    n0 = CUTOFFS[ds]
    early_m = (d["cycle"] <= n0).values
    late_m = (d["cycle"] > n0).values
    fold = cell_folds(d, seed=100)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cell_grp_map = d.groupby("cell")["grp"].first().to_dict()
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()

    f_info = []
    for k in range(5):
        te_c = fold == k
        tr_c = ~te_c
        tr_cells_all = np.asarray(sorted(np.unique(cells[tr_c]), key=str), dtype=object)
        # Decision-time eligibility: cell still active at N_0 (did NOT terminate before N_0)
        tr_cells_active = np.asarray([c for c in tr_cells_all if cell_max_cyc[c] >= n0], dtype=object)
        D_act, c2pos_act = _compute_fold_early_dists(d, feats, tr_c & early_m, tr_cells_active)
        D_all, c2pos_all = _compute_fold_early_dists(d, feats, tr_c & early_m, tr_cells_all)
        f_info.append({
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

    # Baselines F_N and E_n
    p_f = np.full(len(d), np.nan)
    p_e = np.full(len(d), np.nan)
    for fi in f_info:
        if len(fi["te_idx"]) == 0:
            continue
        p_f[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        p_e[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    r_full = float(np.sqrt(np.mean((p_f[late_m] - y[late_m]) ** 2)))
    r_early = float(np.sqrt(np.mean((p_e[late_m] - y[late_m]) ** 2)))
    gap = r_early - r_full
    pl = 0.05

    # Full donor pool (q = 1.00) evaluated once per draw s
    full_rmse = np.empty(N_DRAWS, dtype=float)
    full_rec = np.empty(N_DRAWS, dtype=float)
    for s in range(N_DRAWS):
        pred = np.full(len(d), np.nan)
        for k, fi in enumerate(f_info):
            if len(fi["te_idx"]) == 0:
                continue
            rng_e = np.random.default_rng(610000 + s * 31 + k)
            rng_l = np.random.default_rng(810000 + s * 31 + k)
            nb = len(fi["idx_early"])
            nl = int(round(pl * nb))
            assert len(fi["idx_late"]) >= nl
            de = rng_e.choice(fi["idx_early"], size=nb - nl, replace=False)
            dl = rng_l.choice(fi["idx_late"], size=nl, replace=False)
            tr_idx = np.concatenate([de, dl])
            pred[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
        rm = float(np.sqrt(np.mean((pred[late_m] - y[late_m]) ** 2)))
        full_rmse[s] = rm
        full_rec[s] = 100.0 * (r_early - rm) / gap

    rows = []
    # Record full-pool reference row
    srf = _summarize_vec(full_rmse); scf = _summarize_vec(full_rec)
    rows.append({
        "dataset": ds, "N0": n0, "eligibility": "active_at_N0", "p_late": pl, "q_donor": 1.00,
        "strategy": "Full_pool", "n_draws": N_DRAWS, "n_feasible_draws": N_DRAWS,
        "n_eligible_mean": round(float(np.mean([len(fi["tr_cells_active"]) for fi in f_info])), 1),
        "n_donor_cells_mean": round(float(np.mean([len(fi["tr_cells_active"]) for fi in f_info])), 1),
        "rmse_median": round(srf["median"], 4), "rmse_ci_lo": round(srf["ci_lo"], 4), "rmse_ci_hi": round(srf["ci_hi"], 4),
        "recovery_median_pct": round(scf["median"], 2), "recovery_iqr_pct": round(scf["iqr"], 2),
        "recovery_ci_lo_pct": round(scf["ci_lo"], 2), "recovery_ci_hi_pct": round(scf["ci_hi"], 2),
        "capped_rec_med_pct": round(scf["median"], 2),
        "eta_paired_med_pct": 100.0, "eta_paired_ci_lo_pct": 100.0, "eta_paired_ci_hi_pct": 100.0,
        "eta_ratio_of_med_pct": 100.0,
        "diff_vs_rand_med_pp": np.nan, "diff_vs_rand_ci_lo_pp": np.nan, "diff_vs_rand_ci_hi_pp": np.nan,
        "wins_vs_rand": np.nan, "sign_flip_p_vs_rand": np.nan,
        "E_n_ref": round(r_early, 4), "F_N_ref": round(r_full, 4),
    })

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
                for k, fi in enumerate(f_info):
                    if len(fi["te_idx"]) == 0:
                        continue
                    elig_c = fi["tr_cells_active"] if elig == "active_at_N0" else fi["tr_cells_all"]
                    Dm = fi["D_act"] if elig == "active_at_N0" else fi["D_all"]
                    c2p = fi["c2pos_act"] if elig == "active_at_N0" else fi["c2pos_all"]
                    nb = len(fi["idx_early"])
                    nl = int(round(pl * nb))
                    n_don = min(len(elig_c), max(1, int(round(0.25 * len(elig_c)))))
                    rng_e = np.random.default_rng(610000 + s * 31 + k)
                    rng_d = np.random.default_rng(710000 + (0 if elig == "active_at_N0" else 50000) + s_idx * 1000 + s * 17 + k)
                    rng_l = np.random.default_rng(820000 + (0 if elig == "active_at_N0" else 50000) + s * 31 + k)
                    donors = _select_donors_r3(elig_c, n_don, strat, rng_d, cell_grp_map, Dm, c2p, start_idx=s, n_starts=N_DRAWS)
                    parts = [fi["late_by_cell"][c] for c in donors if len(fi["late_by_cell"][c]) > 0]
                    avail_idx = np.concatenate(parts) if parts else np.array([], dtype=int)
                    fe.append(len(elig_c)); fd.append(n_don)
                    if len(avail_idx) >= nl:
                        de = rng_e.choice(fi["idx_early"], size=nb - nl, replace=False)
                        dl = rng_l.choice(avail_idx, size=nl, replace=False)
                        tr_idx = np.concatenate([de, dl])
                        ph = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        pred_ex[fi["te_idx"]] = ph
                        pred_cap[fi["te_idx"]] = ph
                    else:
                        draw_ok = False
                        n_cap = len(avail_idx)
                        de_cap = rng_e.choice(fi["idx_early"], size=nb - n_cap, replace=False)
                        tr_cap = np.concatenate([de_cap, avail_idx]) if n_cap > 0 else de_cap
                        pred_cap[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_cap], y[tr_cap]).predict(X[fi["te_idx"]])

                n_elig_l.append(float(np.mean(fe))); n_don_l.append(float(np.mean(fd)))
                rm_c = float(np.sqrt(np.mean((pred_cap[late_m] - y[late_m]) ** 2)))
                cap_recs[s] = 100.0 * (r_early - rm_c) / gap
                if draw_ok:
                    n_feas += 1
                    rm_e = float(np.sqrt(np.mean((pred_ex[late_m] - y[late_m]) ** 2)))
                    ex_rmses[s] = rm_e
                    ex_recs[s] = 100.0 * (r_early - rm_e) / gap
            rec_map[strat] = ex_recs.copy()

            sr = _summarize_vec(ex_rmses)
            sc = _summarize_vec(ex_recs)
            ok_e = np.isfinite(ex_recs) & (np.abs(full_rec) > 1e-6)
            eta_v = 100.0 * ex_recs[ok_e] / full_rec[ok_e] if ok_e.any() else np.array([])
            se_eta = _summarize_vec(eta_v)
            fmed = float(np.median(full_rec))
            eta_rom = float(100.0 * sc["median"] / fmed) if (np.isfinite(sc["median"]) and abs(fmed) > 1e-6) else np.nan

            d_med = d_lo = d_hi = p_sf = np.nan
            wins = np.nan
            if strat != "Random":
                ok_p = np.isfinite(ex_recs) & np.isfinite(rec_map["Random"])
                if ok_p.any():
                    dv = ex_recs[ok_p] - rec_map["Random"][ok_p]
                    sdv = _summarize_vec(dv)
                    d_med, d_lo, d_hi = round(sdv["median"], 2), round(sdv["ci_lo"], 2), round(sdv["ci_hi"], 2)
                    wins = int(np.sum(dv > 0))
                    p_sf = round(_exact_or_mc_sign_flip_p(dv), 6)

            rows.append({
                "dataset": ds, "N0": n0, "eligibility": elig, "p_late": pl, "q_donor": 0.25,
                "strategy": strat, "n_draws": N_DRAWS, "n_feasible_draws": n_feas,
                "n_eligible_mean": round(float(np.mean(n_elig_l)), 1),
                "n_donor_cells_mean": round(float(np.mean(n_don_l)), 1),
                "rmse_median": round(sr["median"], 4) if np.isfinite(sr["median"]) else np.nan,
                "rmse_ci_lo": round(sr["ci_lo"], 4) if np.isfinite(sr["ci_lo"]) else np.nan,
                "rmse_ci_hi": round(sr["ci_hi"], 4) if np.isfinite(sr["ci_hi"]) else np.nan,
                "recovery_median_pct": round(sc["median"], 2) if np.isfinite(sc["median"]) else np.nan,
                "recovery_iqr_pct": round(sc["iqr"], 2) if np.isfinite(sc["iqr"]) else np.nan,
                "recovery_ci_lo_pct": round(sc["ci_lo"], 2) if np.isfinite(sc["ci_lo"]) else np.nan,
                "recovery_ci_hi_pct": round(sc["ci_hi"], 2) if np.isfinite(sc["ci_hi"]) else np.nan,
                "capped_rec_med_pct": round(float(np.median(cap_recs)), 2),
                "eta_paired_med_pct": round(se_eta["median"], 2) if np.isfinite(se_eta["median"]) else np.nan,
                "eta_paired_ci_lo_pct": round(se_eta["ci_lo"], 2) if np.isfinite(se_eta["ci_lo"]) else np.nan,
                "eta_paired_ci_hi_pct": round(se_eta["ci_hi"], 2) if np.isfinite(se_eta["ci_hi"]) else np.nan,
                "eta_ratio_of_med_pct": round(eta_rom, 2) if np.isfinite(eta_rom) else np.nan,
                "diff_vs_rand_med_pp": d_med, "diff_vs_rand_ci_lo_pp": d_lo, "diff_vs_rand_ci_hi_pp": d_hi,
                "wins_vs_rand": wins, "sign_flip_p_vs_rand": p_sf,
                "E_n_ref": round(r_early, 4), "F_N_ref": round(r_full, 4),
            })
    print(f"  [R3-2] {ds:4s} done in {time.time()-t0:.1f}s", flush=True)
    return rows


def _run_ds_r3_3_cluster_boot(ds: str) -> list[dict]:
    """Exp R3-3: Cell-cluster bootstrap 95% CIs (B = 4,000) for p_late = 5% recovery (late40 & fixed N_0)."""
    t0 = time.time()
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    fold = cell_folds(d, seed=100)
    n0 = CUTOFFS[ds]
    out_rows = []

    for mode in ("late40", "fixed_N0"):
        if mode == "late40":
            late = late_mask(d)
            early = ~late
        else:
            early = (d["cycle"] <= n0).values
            late = (d["cycle"] > n0).values
        f_info = []
        for k in range(5):
            te_c = fold == k
            tr_c = ~te_c
            f_info.append({
                "idx_full": np.where(tr_c)[0],
                "idx_early": np.where(tr_c & early)[0],
                "idx_late": np.where(tr_c & late)[0],
                "te_idx": np.where(te_c & late)[0],
            })
        late_cells = np.asarray(sorted(np.unique(cells[late]), key=str), dtype=object)

        for m in ("Ridge", "LightGBM"):
            p_f = np.full(len(d), np.nan)
            p_e = np.full(len(d), np.nan)
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                p_f[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
                p_e[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
            r_f = float(np.sqrt(np.mean((p_f[late] - y[late]) ** 2)))
            r_e = float(np.sqrt(np.mean((p_e[late] - y[late]) ** 2)))
            gap = r_e - r_f
            df_b = pd.DataFrame({
                "cell": cells[late],
                "se_f": (p_f[late] - y[late]) ** 2,
                "se_e": (p_e[late] - y[late]) ** 2,
            }).groupby("cell").agg(n=("se_f", "size"), sse_f=("se_f", "sum"), sse_e=("se_e", "sum")).reindex(late_cells)

            sse_p5_sum = np.zeros(len(late_cells), dtype=float)
            recs_20 = []
            for s in range(N_DRAWS):
                pred = np.full(len(d), np.nan)
                for k, fi in enumerate(f_info):
                    if len(fi["te_idx"]) == 0:
                        continue
                    nb = len(fi["idx_early"])
                    nl = int(round(0.05 * nb))
                    base_seed = 20000 if mode == "late40" else 40000
                    rng = np.random.default_rng(base_seed + 5 * 1000 + s * 10 + k)
                    de = rng.choice(fi["idx_early"], size=nb - nl, replace=False)
                    dl = rng.choice(fi["idx_late"], size=nl, replace=False)
                    tr_idx = np.concatenate([de, dl])
                    pred[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                rm = float(np.sqrt(np.mean((pred[late] - y[late]) ** 2)))
                recs_20.append(100.0 * (r_e - rm) / gap)
                se_s = pd.Series((pred[late] - y[late]) ** 2).groupby(cells[late]).sum().reindex(late_cells).values
                sse_p5_sum += se_s

            sse_p5_mean = sse_p5_sum / N_DRAWS
            pt, blo, bhi = _cell_cluster_boot_recovery(
                df_b["n"].values.astype(float),
                df_b["sse_f"].values.astype(float),
                df_b["sse_e"].values.astype(float),
                sse_p5_mean,
                B=BOOT_B, seed=2026,
            )
            sc20 = _summarize_vec(recs_20)
            out_rows.append({
                "dataset": ds, "cutoff_mode": mode, "model": m, "config": "p05_full_pool",
                "n_cells": int(len(late_cells)),
                "rec_point_mean_sse_pct": round(pt, 2),
                "cluster_boot_ci_lo_pct": round(blo, 2),
                "cluster_boot_ci_hi_pct": round(bhi, 2),
                "resamp_20seed_med_pct": round(sc20["median"], 2),
                "resamp_20seed_ci_lo_pct": round(sc20["ci_lo"], 2),
                "resamp_20seed_ci_hi_pct": round(sc20["ci_hi"], 2),
            })
    print(f"  [R3-3] {ds:4s} done in {time.time()-t0:.1f}s", flush=True)
    return out_rows


def main():
    t_all = time.time()
    print("=== R3-1: EQUAL 20-DRAW PAIRED RETROSPECTIVE DONOR DIVERSITY ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res1 = list(ex.map(_run_ds_r3_1, DATASETS))
    sum_rows, diff_rows, boot_q25_rows = [], [], []
    for r in res1:
        sum_rows.extend(r["summary"])
        diff_rows.extend(r["diffs"])
        if r["boot_q25"] is not None:
            boot_q25_rows.append(r["boot_q25"])
    df_sum = pd.DataFrame(sum_rows)
    df_diff = pd.DataFrame(diff_rows)
    df_sum.to_csv(OUT / "donor_cell_diversity_r3_paired20.csv", index=False)
    df_diff.to_csv(OUT / "donor_paired_diffs_r3.csv", index=False)

    print("\n--- Summary p_late=0.05, q_donor=0.25 (20 paired draws, leak-free fold scaler) ---")
    print(df_sum[(np.isclose(df_sum["p_late"], 0.05)) & (np.isclose(df_sum["q_donor"], 0.25))][
        ["dataset", "strategy", "n_feasible_draws", "n_donor_cells_mean", "recovery_median_pct", "recovery_ci_lo_pct", "recovery_ci_hi_pct", "eta_paired_med_pct", "eta_ratio_of_med_pct"]
    ].to_string(index=False))
    print("\n--- Paired Diffs vs Random (p_late=0.05, q_donor=0.25) ---")
    print(df_diff[np.isclose(df_diff["q_donor"], 0.25)].to_string(index=False))

    print("\n=== R3-2: PROSPECTIVE FIXED-CYCLE N_0 x DONOR DIVERSITY (20 paired draws) ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res2 = list(ex.map(_run_ds_r3_2_prospective, DATASETS))
    rows2 = [x for sub in res2 for x in sub]
    df_pro = pd.DataFrame(rows2)
    df_pro.to_csv(OUT / "prospective_fixed_donor_diversity_r3.csv", index=False)
    print("\n--- Prospective active_at_N0 (p_late=0.05) ---")
    print(df_pro[df_pro["eligibility"] == "active_at_N0"][
        ["dataset", "N0", "q_donor", "strategy", "n_feasible_draws", "n_eligible_mean", "n_donor_cells_mean", "recovery_median_pct", "recovery_ci_lo_pct", "recovery_ci_hi_pct", "eta_paired_med_pct", "eta_ratio_of_med_pct", "diff_vs_rand_med_pp", "diff_vs_rand_ci_lo_pp", "diff_vs_rand_ci_hi_pp", "wins_vs_rand", "sign_flip_p_vs_rand"]
    ].to_string(index=False))
    print("\n--- Sensitivity all_train_cells (q_donor=0.25) ---")
    print(df_pro[df_pro["eligibility"] == "all_train_cells"][
        ["dataset", "N0", "strategy", "n_feasible_draws", "recovery_median_pct", "capped_rec_med_pct", "eta_ratio_of_med_pct", "diff_vs_rand_med_pp", "wins_vs_rand"]
    ].to_string(index=False))

    print("\n=== R3-3: CELL-CLUSTER BOOTSTRAP 95% CIs (B=4,000) FOR p_late=5% ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        res3 = list(ex.map(_run_ds_r3_3_cluster_boot, DATASETS))
    rows3 = [x for sub in res3 for x in sub] + boot_q25_rows
    df_boot = pd.DataFrame(rows3)
    df_boot.to_csv(OUT / "recovery_p05_cluster_bootstrap_ci.csv", index=False)
    print(df_boot.to_string(index=False))
    print(f"\nR3_EXP01 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
