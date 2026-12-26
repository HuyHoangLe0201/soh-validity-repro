"""Revision 32 P0-4: Paired statistical inference for model-ranking reversal (LightGBM vs Ridge).

Computes Delta(p) = RMSE_LGBM(p) - RMSE_Ridge(p) and interaction I(p) = Delta(p) - Delta(0)
across P = {0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25} with exact paired cell SSEs,
20 paired draws, B = 4,000 paired cell-cluster bootstrap, marginal 95% CIs, simultaneous 95%
Studentized max-statistic band across p in P, reversal replicate rate, p_cross vs. p_robust,
5-outer-partition sensitivity on XJTU, and XJTU leave-one-batch-out sensitivity.
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import (
    CUTOFFS, DATASETS_4, FINE_GRID, OUT,
    build_model, cell_folds, load_ds,
)

N_DRAWS = 20
BOOT_B = 4000
MAX_WORKERS = 6


def _run_paired_dose_sse(
    d: pd.DataFrame,
    feats: list[str],
    n0: int,
    fold_seed: int = 100,
    n_draws: int = N_DRAWS,
    grid=FINE_GRID,
) -> tuple[np.ndarray, dict, dict, dict]:
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    cfold = cell_folds(d, seed=fold_seed)
    te_cells = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values.astype(float)

    f_info = []
    for k in range(5):
        te_c = cfold == k
        tr_c = ~te_c
        idx_e = np.where(tr_c & tr_fix)[0]
        idx_l = np.where(tr_c & te_fix)[0]
        te_idx = np.where(te_c & te_fix)[0]
        if len(te_idx) == 0 or len(idx_e) == 0 or len(idx_l) == 0:
            continue
        f_info.append({"k": k, "idx_e": idx_e, "idx_l": idx_l, "te_idx": te_idx})

    nested_perms = {}
    for fi in f_info:
        for s in range(n_draws):
            rng = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_e"].copy()
            lp = fi["idx_l"].copy()
            rng.shuffle(ep)
            rng.shuffle(lp)
            nested_perms[(fi["k"], s)] = (ep, lp)

    sse_lgb = {p: np.zeros(len(te_cells), dtype=float) for p in grid}
    sse_rdg = {p: np.zeros(len(te_cells), dtype=float) for p in grid}
    draw_delta = {p: np.zeros(n_draws, dtype=float) for p in grid}

    # Cache p=0 predictions
    p0_lgb = np.full(len(d), np.nan)
    p0_rdg = np.full(len(d), np.nan)
    for fi in f_info:
        p0_lgb[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_e"]], y[fi["idx_e"]]).predict(X[fi["te_idx"]])
        p0_rdg[fi["te_idx"]] = build_model("Ridge", 1).fit(X[fi["idx_e"]], y[fi["idx_e"]]).predict(X[fi["te_idx"]])

    for p in grid:
        for s in range(n_draws):
            if p == 0.0:
                pl, pr = p0_lgb, p0_rdg
            else:
                pl = np.full(len(d), np.nan)
                pr = np.full(len(d), np.nan)
                for fi in f_info:
                    ep, lp = nested_perms[(fi["k"], s)]
                    n_e = len(ep)
                    n_l = min(len(lp), max(1, int(round(p * n_e))))
                    tr_idx = np.concatenate([ep[: n_e - n_l], lp[:n_l]])
                    pl[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    pr[fi["te_idx"]] = build_model("Ridge", 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
            sl = pd.Series((pl[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
            sr = pd.Series((pr[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
            sse_lgb[p] += sl / n_draws
            sse_rdg[p] += sr / n_draws
            draw_delta[p][s] = math.sqrt(float(sl.sum() / n_i.sum())) - math.sqrt(float(sr.sum() / n_i.sum()))
    return n_i, sse_lgb, sse_rdg, draw_delta


def _summarize_ds(ds: str) -> list[dict]:
    t0 = time.time()
    d, feats = load_ds(ds)
    n0 = CUTOFFS[ds]
    n_i, sse_lgb, sse_rdg, draw_delta = _run_paired_dose_sse(d, feats, n0, fold_seed=100, n_draws=N_DRAWS, grid=FINE_GRID)
    m = len(n_i)
    ns0 = float(n_i.sum())
    rng = np.random.default_rng(2026)
    bidx = rng.integers(0, m, size=(BOOT_B, m))
    ns_b = n_i[bidx].sum(axis=1)

    rL0_b = np.sqrt(sse_lgb[0.0][bidx].sum(axis=1) / ns_b)
    rR0_b = np.sqrt(sse_rdg[0.0][bidx].sum(axis=1) / ns_b)
    D0_b = rL0_b - rR0_b
    D0_pt = math.sqrt(float(sse_lgb[0.0].sum()) / ns0) - math.sqrt(float(sse_rdg[0.0].sum()) / ns0)

    pts, ses, Dbs = [], [], []
    rows = []
    for p in FINE_GRID:
        rL = math.sqrt(float(sse_lgb[p].sum()) / ns0)
        rR = math.sqrt(float(sse_rdg[p].sum()) / ns0)
        Dp = rL - rR
        Ip = Dp - D0_pt
        rLb = np.sqrt(sse_lgb[p][bidx].sum(axis=1) / ns_b)
        rRb = np.sqrt(sse_rdg[p][bidx].sum(axis=1) / ns_b)
        Db = rLb - rRb
        Ib = Db - D0_b
        se = max(float(np.std(Db, ddof=1)), 1e-8)
        pts.append(Dp); ses.append(se); Dbs.append(Db)
        rev_boot = float(np.mean((D0_b > 0.0) & (Db < 0.0)))
        rev_draws = int(np.sum((draw_delta[0.0] > 0.0) & (draw_delta[p] < 0.0)))
        rows.append({
            "dataset": ds, "N0": n0, "p_late": p, "n_test_cells": int(m), "n_draws": N_DRAWS,
            "rmse_lgbm": rL, "rmse_ridge": rR,
            "delta_pp": Dp,
            "delta_ci_lo": float(np.percentile(Db, 2.5)),
            "delta_ci_hi": float(np.percentile(Db, 97.5)),
            "interaction_pp": Ip,
            "inter_ci_lo": float(np.percentile(Ib, 2.5)),
            "inter_ci_hi": float(np.percentile(Ib, 97.5)),
            "prob_lgbm_wins": float(np.mean(Db < 0.0)),
            "prob_reversal_boot": rev_boot,
            "draw_reversals": rev_draws,
            "draw_delta_med": float(np.median(draw_delta[p])),
            "draw_delta_q025": float(np.percentile(draw_delta[p], 2.5)),
            "draw_delta_q975": float(np.percentile(draw_delta[p], 97.5)),
        })

    # Simultaneous 95% confidence band across all p in FINE_GRID (Studentized max-statistic)
    pts_a = np.array(pts)
    ses_a = np.array(ses)
    mat = np.vstack([Db - pt for Db, pt in zip(Dbs, pts_a)])
    t_max = np.max(np.abs(mat) / ses_a[:, None], axis=0)
    c_sim = float(np.percentile(t_max, 95.0))
    for r, pt, se in zip(rows, pts_a, ses_a):
        r["delta_sim_lo"] = float(pt - c_sim * se)
        r["delta_sim_hi"] = float(pt + c_sim * se)
        r["c_sim_95"] = c_sim

    p_cross = next((r["p_late"] for r in rows if r["delta_pp"] < 0.0), np.nan)
    p_robust = next((r["p_late"] for r in rows if r["delta_sim_hi"] < 0.0), np.nan)
    for r in rows:
        r["p_cross"] = p_cross
        r["p_robust"] = p_robust

    print(f"  [REV {ds:4s}] p_cross={p_cross} | p_robust={p_robust} | D(0)={D0_pt:+.3f} | "
          f"D(0.5%)={rows[3]['delta_pp']:+.3f} [{rows[3]['delta_ci_lo']:+.3f},{rows[3]['delta_ci_hi']:+.3f}] | "
          f"D(1%)={rows[4]['delta_pp']:+.3f} [{rows[4]['delta_ci_lo']:+.3f},{rows[4]['delta_ci_hi']:+.3f}] | "
          f"I(1%)={rows[4]['interaction_pp']:+.3f} ({time.time()-t0:.1f}s)", flush=True)
    return rows


def _xjtu_sensitivity() -> list[dict]:
    """5-outer-partition sensitivity + leave-one-batch-out sensitivity on XJTU at p in {0, 0.005, 0.01, 0.05}."""
    d, feats = load_ds("xjtu")
    n0 = CUTOFFS["xjtu"]
    sub_grid = (0.0, 0.005, 0.01, 0.05)
    rows = []

    # 1) 5 outer partitions
    for ps in range(5):
        fseed = 100 + ps
        n_i, sl, sr, dd = _run_paired_dose_sse(d, feats, n0, fold_seed=fseed, n_draws=10, grid=sub_grid)
        ns0 = float(n_i.sum())
        d0 = math.sqrt(float(sl[0.0].sum()) / ns0) - math.sqrt(float(sr[0.0].sum()) / ns0)
        for p in sub_grid:
            rL = math.sqrt(float(sl[p].sum()) / ns0)
            rR = math.sqrt(float(sr[p].sum()) / ns0)
            dp = rL - rR
            rows.append({
                "check_type": "outer_partition", "setting": f"seed_{fseed}", "p_late": p,
                "n_test_cells": int(len(n_i)), "rmse_lgbm": rL, "rmse_ridge": rR,
                "delta_pp": dp, "interaction_pp": dp - d0,
                "reversed_from_p0": bool(d0 > 0.0 and dp < 0.0),
            })

    # 2) Leave-one-batch-out (6 batches)
    for b in sorted(d["batch"].unique()):
        ds_sub = d[d["batch"] != b].reset_index(drop=True)
        n_i, sl, sr, dd = _run_paired_dose_sse(ds_sub, feats, n0, fold_seed=100, n_draws=10, grid=sub_grid)
        ns0 = float(n_i.sum())
        d0 = math.sqrt(float(sl[0.0].sum()) / ns0) - math.sqrt(float(sr[0.0].sum()) / ns0)
        for p in sub_grid:
            rL = math.sqrt(float(sl[p].sum()) / ns0)
            rR = math.sqrt(float(sr[p].sum()) / ns0)
            dp = rL - rR
            rows.append({
                "check_type": "leave_one_batch_out", "setting": f"drop_batch_{b}", "p_late": p,
                "n_test_cells": int(len(n_i)), "rmse_lgbm": rL, "rmse_ridge": rR,
                "delta_pp": dp, "interaction_pp": dp - d0,
                "reversed_from_p0": bool(d0 > 0.0 and dp < 0.0),
            })
    return rows


def main() -> None:
    t0 = time.time()
    print("=== P0-4: Paired Ranking-Reversal Inference (LightGBM - Ridge) ===", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for rs in ex.map(_summarize_ds, DATASETS_4):
            all_rows.extend(rs)
    df_main = pd.DataFrame(all_rows)
    df_main.to_csv(OUT / "ranking_reversal_inference_r32.csv", index=False)

    print("\n=== P0-4 Sensitivity: XJTU 5-Partition & Leave-One-Batch-Out ===", flush=True)
    df_sens = pd.DataFrame(_xjtu_sensitivity())
    df_sens.to_csv(OUT / "ranking_reversal_sensitivity_r32.csv", index=False)
    for ct in ("outer_partition", "leave_one_batch_out"):
        sub = df_sens[(df_sens.check_type == ct) & (df_sens.p_late == 0.01)]
        print(f"  {ct} (p=1%): reversed={int(sub.reversed_from_p0.sum())}/{len(sub)}, "
              f"D(1%) range=[{sub.delta_pp.min():+.3f}, {sub.delta_pp.max():+.3f}]", flush=True)
    print(f"P0-4 COMPLETE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
