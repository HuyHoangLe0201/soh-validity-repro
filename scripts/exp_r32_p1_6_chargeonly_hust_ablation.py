"""Revision 32 P1-6: Strictly Charge-Only MATR Replication & HUST Capacity-Proxy Ablations.

Part A: MATR strictly charge-only feature sets (dropping full-cycle Tavg/Tmin/Tmax!):
  - MATR_ChgOnly_F2:    ['w_v1', ..., 'w_v7'] (purely charging voltage curve)
  - MATR_ChgOnly_F1cF2: ['IR', 'chargetime', 'w_v1', ..., 'w_v7'] (charge-only summary + curve)
  Replicates: (i) P2 vs PT-fixed at cutoffs 200, 350, 500 (4 tabular models);
              (ii) Unified exact-equal-budget factorial Gamma_eq at N0=350 (4 models);
              (iii) 1% & 5% replacement + distributed sparse vs terminal at N0=350 (Ridge & LightGBM).

Part B: HUST simple capacity-proxy ablations (Ridge & LightGBM at N0=700):
  - F1_full, t_cc_only, t_cccv_only, charge_dur_only (t_cc+t_cccv), I_t_integral (q_chg, i_cccv*t_cccv),
    F1_no_duration (v_cc_start, v_cc_end, v_cccv_start, i_cccv_mean).
  Reports P2, PT-fixed, PT/P2 ratio, exact-equal-budget Gamma_eq, and 5% recovery!
"""
from __future__ import annotations

import math
import pickle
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
    MODELS_2, MODELS_4, OUT, WF_DIR,
    boot_dominance_draws, build_model, cell_folds, load_ds, waterfill_alloc,
)

BOOT_B = 4000
N_DRAWS = 10


def _strat_sample(by_cell: dict, cells: list, total: int, rng: np.random.Generator) -> np.ndarray:
    caps = [len(by_cell[c]) for c in cells]
    if total == sum(caps):
        return np.concatenate([by_cell[c] for c in cells if len(by_cell[c]) > 0])
    alloc = waterfill_alloc(caps, total)
    out = [by_cell[c] if kt == len(by_cell[c]) else rng.choice(by_cell[c], kt, replace=False) for c, kt in zip(cells, alloc) if kt > 0]
    return np.concatenate(out)


def _eval_feature_suite(
    d: pd.DataFrame,
    feats: list[str],
    suite_name: str,
    n0_list: tuple[int, ...],
    n0_main: int,
    models: tuple[str, ...],
    run_alloc: bool = True,
) -> list[dict]:
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    cfold = cell_folds(d, seed=100)
    rows = []

    # (i) P2 vs PT-fixed across cutoffs
    for n0 in n0_list:
        tr_m, te_m = cycles <= n0, cycles > n0
        for m in models:
            p2 = np.full(len(d), np.nan)
            pt = np.full(len(d), np.nan)
            pt[te_m] = build_model(m, 1).fit(X[tr_m], y[tr_m]).predict(X[te_m])
            for k in range(5):
                tc = cfold == k
                mt = tc & te_m
                if mt.sum() == 0:
                    continue
                p2[mt] = build_model(m, 1).fit(X[~tc], y[~tc]).predict(X[mt])
            r_p2 = math.sqrt(float(np.mean((p2[te_m] - y[te_m]) ** 2)))
            r_pt = math.sqrt(float(np.mean((pt[te_m] - y[te_m]) ** 2)))
            rows.append({
                "suite": suite_name, "task": "P2_vs_PTfixed", "N0": n0, "model": m,
                "n_features": len(feats), "rmse_P2": r_p2, "rmse_PTfixed": r_pt,
                "ratio_PT_P2": r_pt / max(r_p2, 1e-12),
                "Gamma_eq": np.nan, "Gamma_lo": np.nan, "Gamma_hi": np.nan,
                "rec_1pct": np.nan, "rec_5pct": np.nan,
                "rmse_sparse_5pct": np.nan, "rmse_terminal_5pct": np.nan,
                "sparse_vs_term_red_pct": np.nan,
            })

    # (ii) Exact-equal-budget factorial at n0_main
    tr_m, te_m = cycles <= n0_main, cycles > n0_main
    te_cells = np.asarray(sorted(np.unique(cells[te_m]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values.astype(float)
    for m in models:
        p = {k: np.full(len(d), np.nan) for k in ("A", "B", "C", "D")}
        for k in range(5):
            tc = cfold == k
            nc = ~tc
            mt = tc & te_m
            if mt.sum() == 0:
                continue
            nt_c = sorted(np.unique(cells[nc]), key=str)
            f_by = {c: np.where(nc & (cells == c))[0] for c in nt_c}
            e_by = {c: np.where(nc & tr_m & (cells == c))[0] for c in nt_c}
            idx_B = np.concatenate([e_by[c] for c in nt_c if len(e_by[c]) > 0])
            bn = len(idx_B)
            rng = np.random.default_rng(6100 + k)
            idx_A = _strat_sample(f_by, nt_c, bn, rng)
            t_e = np.where(tc & tr_m)[0]
            nt_take = min(len(t_e), int(0.5 * bn))
            ts = t_e if nt_take == len(t_e) else rng.choice(t_e, nt_take, replace=False)
            idx_D = np.concatenate([_strat_sample(e_by, nt_c, bn - nt_take, rng), ts])
            idx_C = np.concatenate([_strat_sample(f_by, nt_c, bn - nt_take, rng), ts])
            for kk, ii in (("A", idx_A), ("B", idx_B), ("C", idx_C), ("D", idx_D)):
                p[kk][mt] = build_model(m, 1).fit(X[ii], y[ii]).predict(X[mt])
        sc = {kk: pd.Series((p[kk][te_m] - y[te_m]) ** 2, index=cells[te_m]).groupby(level=0).sum().reindex(te_cells).values for kk in ("A", "B", "C", "D")}
        dm = boot_dominance_draws(n_i, sc["A"], sc["B"], sc["C"], sc["D"], B=BOOT_B, seed=2026)
        # Update matching row for n0_main
        target_row = next(r for r in rows if r["task"] == "P2_vs_PTfixed" and r["N0"] == n0_main and r["model"] == m)
        target_row["Gamma_eq"] = dm["Gamma"]
        target_row["Gamma_lo"] = dm["Gamma_lo"]
        target_row["Gamma_hi"] = dm["Gamma_hi"]
        target_row["rmse_A_eq"] = dm["A"]
        target_row["rmse_B_eq"] = dm["B"]
        target_row["rmse_C_eq"] = dm["C"]
        target_row["rmse_D_eq"] = dm["D"]

    # (iii) 1%, 5% replacement + sparse vs terminal at n0_main (Ridge & LightGBM)
    if run_alloc:
        for m in MODELS_2:
            pf = np.full(len(d), np.nan)
            pe = np.full(len(d), np.nan)
            for k in range(5):
                tc = cfold == k
                mt = tc & te_m
                if mt.sum() == 0:
                    continue
                pf[mt] = build_model(m, 1).fit(X[~tc], y[~tc]).predict(X[mt])
                pe[mt] = build_model(m, 1).fit(X[(~tc) & tr_m], y[(~tc) & tr_m]).predict(X[mt])
            rf = math.sqrt(float(np.mean((pf[te_m] - y[te_m]) ** 2)))
            re_ = math.sqrt(float(np.mean((pe[te_m] - y[te_m]) ** 2)))
            gap = re_ - rf
            rec_map = {}
            rm_map = {}
            for key_s in ("u_1pct", "u_5pct", "sparse_5pct", "term_5pct"):
                rr = []
                for s in range(N_DRAWS):
                    pr = np.full(len(d), np.nan)
                    for k in range(5):
                        tc = cfold == k
                        nc = ~tc
                        mt = tc & te_m
                        if mt.sum() == 0:
                            continue
                        ie = np.where(nc & tr_m)[0]
                        il = np.where(nc & te_m)[0]
                        ne = len(ie)
                        frac = 0.01 if key_s == "u_1pct" else 0.05
                        nl = min(len(il), max(1, int(round(frac * ne))))
                        rng = np.random.default_rng(6200 + k * 100 + s)
                        if key_s in ("u_1pct", "u_5pct"):
                            tr_idx = np.concatenate([rng.choice(ie, ne - nl, replace=False), rng.choice(il, nl, replace=False)])
                        else:
                            lc = {c: np.sort(np.where(nc & te_m & (cells == c))[0]) for c in np.unique(cells[nc & te_m])}
                            clist = sorted(lc.keys(), key=str)
                            for c in clist:
                                lc[c] = lc[c][np.argsort(cycles[lc[c]], kind="mergesort")]
                            caps = [len(lc[c]) for c in clist]
                            alloc = waterfill_alloc(caps, nl)
                            picks = []
                            for c, kt in zip(clist, alloc):
                                if kt <= 0:
                                    continue
                                arr = lc[c]
                                Lc = len(arr)
                                if key_s == "sparse_5pct":
                                    pt = np.linspace(0, Lc - 1, kt, dtype=int)
                                    if len(np.unique(pt)) < kt:
                                        pt = np.sort(np.round(np.linspace(0, Lc - 1, kt)).astype(int))
                                else:
                                    pt = np.arange(Lc - kt, Lc, dtype=int)
                                picks.append(arr[pt])
                            tr_idx = np.concatenate([rng.choice(ie, ne - nl, replace=False), np.concatenate(picks)])
                        pr[mt] = build_model(m, 1).fit(X[tr_idx], y[tr_idx]).predict(X[mt])
                    rm = math.sqrt(float(np.mean((pr[te_m] - y[te_m]) ** 2)))
                    rr.append(rm)
                rm_med = float(np.median(rr))
                rm_map[key_s] = rm_med
                rec_map[key_s] = 100.0 * (re_ - rm_med) / gap if gap > 1e-12 else np.nan
            target_row = next(r for r in rows if r["task"] == "P2_vs_PTfixed" and r["N0"] == n0_main and r["model"] == m)
            target_row["rec_1pct"] = rec_map["u_1pct"]
            target_row["rec_5pct"] = rec_map["u_5pct"]
            target_row["rmse_sparse_5pct"] = rm_map["sparse_5pct"]
            target_row["rmse_terminal_5pct"] = rm_map["term_5pct"]
            target_row["sparse_vs_term_red_pct"] = 100.0 * (rm_map["term_5pct"] - rm_map["sparse_5pct"]) / max(rm_map["term_5pct"], 1e-12)
    return rows


def main() -> None:
    t0 = time.time()
    print("=== P1-6 PART A: MATR Strictly Charge-Only Replication ===", flush=True)
    with (WF_DIR / "matr.pkl").open("rb") as f:
        m_pkg = pickle.load(f)
    dm = m_pkg["df"].reset_index(drop=True)
    f2_cols = list(m_pkg["F2"])  # purely charging voltage curve w_v1..w_v7
    f1cf2_cols = ["IR", "chargetime"] + f2_cols  # zero full-cycle Tavg/Tmin/Tmax!
    f1_full = list(m_pkg["F1"])

    matr_rows = []
    for sname, cols in (("MATR_F1_orig_ref", f1_full), ("MATR_ChgOnly_F2", f2_cols), ("MATR_ChgOnly_F1cF2", f1cf2_cols)):
        rs = _eval_feature_suite(dm, cols, sname, (200, 350, 500), 350, MODELS_4, run_alloc=True)
        matr_rows.extend(rs)
        lgb_r = next(r for r in rs if r["N0"] == 350 and r["model"] == "LightGBM")
        print(f"  [{sname:20s}] LGBM P2={lgb_r['rmse_P2']:.2f} PT={lgb_r['rmse_PTfixed']:.2f} ({lgb_r['ratio_PT_P2']:.2f}x) | "
              f"G_eq={lgb_r['Gamma_eq']:+.2f} [{lgb_r['Gamma_lo']:+.2f},{lgb_r['Gamma_hi']:+.2f}] | "
              f"r5%={lgb_r['rec_5pct']:.1f}% sp_vs_tm={lgb_r['sparse_vs_term_red_pct']:.1f}%", flush=True)
    pd.DataFrame(matr_rows).to_csv(OUT / "matr_chargeonly_replication_r32.csv", index=False)

    print("\n=== P1-6 PART B: HUST Simple Capacity-Proxy Ablations ===", flush=True)
    dh, h_f1 = load_ds("hust")
    dh["charge_dur"] = dh["t_cc"].fillna(0.0) + dh["t_cccv"].fillna(0.0)
    dh["i_t_cccv"] = dh["i_cccv_mean"].fillna(0.0) * dh["t_cccv"].fillna(0.0) / 3600.0
    h_suites = {
        "F1_full": list(h_f1),
        "t_cc_only": ["t_cc"],
        "t_cccv_only": ["t_cccv"],
        "charge_dur_only": ["charge_dur"],
        "I_t_integral": ["q_chg", "i_t_cccv"],
        "F1_no_duration": ["v_cc_start", "v_cc_end", "v_cccv_start", "i_cccv_mean"],
    }
    hust_rows = []
    for sname, cols in h_suites.items():
        rs = _eval_feature_suite(dh, cols, sname, (700,), 700, MODELS_2, run_alloc=True)
        hust_rows.extend(rs)
        for r in rs:
            print(f"  [{sname:16s} {r['model']:8s}] P2={r['rmse_P2']:.2f} PT={r['rmse_PTfixed']:.2f} ({r['ratio_PT_P2']:.2f}x) | "
                  f"G_eq={r['Gamma_eq']:+.2f} [{r['Gamma_lo']:+.2f},{r['Gamma_hi']:+.2f}] | r5%={r['rec_5pct']:.1f}%", flush=True)
    pd.DataFrame(hust_rows).to_csv(OUT / "hust_proxy_ablation_r32.csv", index=False)
    print(f"P1-6 COMPLETE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
