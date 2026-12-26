"""Phase 2 (P0 + P2):
1. hierarchical_conformal.csv -- Pooled_Row vs Equal_Cell_Weighted vs Hierarchical_TwoLayer
                                 (Lee, Barber & Willett 2023 / Dunn, Wasserman & Ramdas 2023)
                                 vs Cell_Max_Simultaneous, reporting ALL 7 metrics
                                 (pooled, macro, median, p10, worst_group, width, interval_score).
2. aci_delayed_feedback.csv   -- Delayed-feedback ACI sweep k in {1, 10, 25, 50, 100, inf}
                                 on PT & PT_fixed with explicit cold-start/delay logging.

Outputs strictly under scratch/new_results/major_rev/.
"""
from __future__ import annotations
import os

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, folds, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS, _split_cal, group_kfold_policy

DATASETS = ("matr", "hust", "xjtu", "tju")
MODELS = ("Ridge", "LightGBM", "XGBoost")
ALPHA = 0.10


def weighted_quantile_exact(values: np.ndarray, weights: np.ndarray, target: float) -> float:
    """Smallest q such that sum_{i: v_i <= q} w_i >= target."""
    if target >= float(np.sum(weights)):
        return float(np.max(values))
    if target <= 0.0:
        return 0.0
    order = np.argsort(values, kind="mergesort")
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(idx, len(v_s) - 1)
    return float(v_s[idx])


def compute_cal_quantiles(abs_res_cal: np.ndarray, cells_cal: np.ndarray, alpha: float = ALPHA, seed: int = 0) -> dict:
    """Four split-conformal calibration quantiles on identical proper-train/cal residuals."""
    n_cal = len(abs_res_cal)
    # 1. Pooled row-level split conformal
    lvl_row = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_pooled = float(np.quantile(abs_res_cal, lvl_row))

    # Group rows by calibration cell
    u_cells, inv = np.unique(cells_cal, return_inverse=True)
    m_cal = len(u_cells)
    n_per_cell = np.bincount(inv, minlength=m_cal)
    w_cell_norm = 1.0 / (m_cal * n_per_cell[inv])  # sums to 1.0

    # 2. Equal-cell-weighted quantile (weights sum to 1, level 1-alpha)
    q_eq_cell = weighted_quantile_exact(abs_res_cal, w_cell_norm, 1.0 - alpha)

    # 3. Hierarchical two-layer CDF (Lee, Barber & Willett 2023 / Dunn, Wasserman & Ramdas 2023):
    #    inf { q : (1/(M_cal+1)) * sum_{i=1}^{M_cal} (1/n_i) sum_t 1(|r_{it}| <= q) >= 1 - alpha }
    #    i.e., raw cell-average CDF threshold = (M_cal + 1) * (1 - alpha) / M_cal
    target_hier = (m_cal + 1.0) * (1.0 - alpha) / m_cal
    q_hier = weighted_quantile_exact(abs_res_cal, w_cell_norm, target_hier)

    # Also verify via 200 repeated 1-cycle-per-cell subsampling draws (Dunn et al. 2023)
    rng = np.random.default_rng(seed)
    cell_idxs = [np.where(inv == ci)[0] for ci in range(m_cal)]
    lvl_m = min(1.0, np.ceil((m_cal + 1) * (1.0 - alpha)) / m_cal)
    q_sub_draws = np.empty(200, dtype=float)
    for b in range(200):
        pick = [arr[rng.integers(0, len(arr))] for arr in cell_idxs]
        q_sub_draws[b] = float(np.quantile(abs_res_cal[pick], lvl_m))
    q_hier_sub_med = float(np.median(q_sub_draws))

    # 4. Cell-max simultaneous whole-trajectory conformal
    s_max = np.empty(m_cal, dtype=float)
    for ci in range(m_cal):
        s_max[ci] = float(np.max(abs_res_cal[cell_idxs[ci]]))
    q_cell_max = float(np.quantile(s_max, lvl_m))

    return {
        "Pooled_Row": q_pooled,
        "Equal_Cell_Weighted": q_eq_cell,
        "Hierarchical_TwoLayer": q_hier,
        "Hierarchical_Subsample_Check": q_hier_sub_med,
        "Cell_Max_Simultaneous": q_cell_max,
    }


def eval_interval_metrics(abs_err: np.ndarray, q_arr: np.ndarray, cells: np.ndarray, groups: np.ndarray, is_p3: bool, alpha: float = ALPHA) -> dict:
    hits = (abs_err <= q_arr).astype(float)
    width = 2.0 * q_arr
    # Winkler / Gneiting-Raftery proper interval score: width + (2/alpha) * max(0, |err| - q)
    iscore = width + (2.0 / alpha) * np.maximum(0.0, abs_err - q_arr)

    df = pd.DataFrame({"cell": cells, "grp": groups, "hit": hits, "w": width, "is": iscore})
    cell_cov = df.groupby("cell")["hit"].mean().values * 100.0
    if is_p3:
        grp_cov = df.groupby("grp")["hit"].mean().values * 100.0
        worst_grp = float(np.min(grp_cov))
    else:
        # Worst cell decile (mean of lowest 10% of cells)
        sorted_c = np.sort(cell_cov)
        k10 = max(1, int(np.ceil(0.10 * len(sorted_c))))
        worst_grp = float(np.mean(sorted_c[:k10]))

    return {
        "cov_pooled": round(float(100.0 * hits.mean()), 2),
        "cov_macro_cell": round(float(np.mean(cell_cov)), 2),
        "cov_median_cell": round(float(np.median(cell_cov)), 2),
        "cov_p10_cell": round(float(np.percentile(cell_cov, 10)), 2),
        "cov_worst_group": round(worst_grp, 2),
        "mean_width": round(float(np.mean(width)), 3),
        "interval_score": round(float(np.mean(iscore)), 3),
    }


def run_hierarchical_conformal():
    t0 = time.time()
    print("=== 1. HIERARCHICAL & CELL-LEVEL SPLIT CONFORMAL (7 metrics) ===", flush=True)
    rows = []
    methods = ("Pooled_Row", "Equal_Cell_Weighted", "Hierarchical_TwoLayer", "Cell_Max_Simultaneous")

    for ds in DATASETS:
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        grps_pol = d["policy"].values if ds == "matr" else d["grp"].values
        grps_can = d["grp"].values
        late = late_mask(d)
        n0 = CUTOFFS[ds]
        tr_fix, te_fix = (d["cycle"] <= n0).values, (d["cycle"] > n0).values

        configs = [
            ("P2", "P2", list(folds(d, "P2", 0)), grps_can, False),
            ("P3_canonical", "P3_matched", list(folds(d, "P3", 0)), grps_can, True),
            ("P3_canonical", "P2", list(folds(d, "P3", 0)), grps_can, True),
            ("PT", "P2", [(np.where(~late)[0], np.where(late)[0])], grps_can, False),
            ("PT_fixed", "P2", [(np.where(tr_fix)[0], np.where(te_fix)[0])], grps_can, False),
        ]
        if ds == "matr":
            configs.insert(2, ("P3_policy70", "P3_matched", list(group_kfold_policy(d, 5, 0)), grps_pol, True))

        for m in MODELS:
            for te_prot, cal_mode, sp, g_arr, is_p3 in configs:
                # Accumulate row-wise arrays per method across folds
                store = {mt: {"err": [], "q": [], "c": [], "g": []} for mt in methods}
                hier_sub_qs = []
                n_cal_cells_list = []

                for k, (tr, te) in enumerate(sp):
                    cm_key = "P3" if cal_mode == "P3_matched" else "P2"
                    if cm_key == "P3" and len(np.unique(g_arr[tr])) < 2:
                        continue
                    pt, ca = _split_cal(cells[tr], g_arr[tr], cm_key, seed=k * 10)
                    if pt is None:
                        continue
                    mdl = build_n1(m, DEFAULTS[m]).fit(X[tr[pt]], y[tr[pt]])
                    res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
                    res_te = np.abs(y[te] - mdl.predict(X[te]))
                    qs = compute_cal_quantiles(res_cal, cells[tr[ca]], alpha=ALPHA, seed=100 + k)
                    hier_sub_qs.append(qs["Hierarchical_Subsample_Check"])
                    n_cal_cells_list.append(int(len(np.unique(cells[tr[ca]]))))
                    for mt in methods:
                        store[mt]["err"].append(res_te)
                        store[mt]["q"].append(np.full(len(te), qs[mt], dtype=float))
                        store[mt]["c"].append(cells[te])
                        store[mt]["g"].append(g_arr[te])

                if not store["Pooled_Row"]["err"]:
                    continue
                for mt in methods:
                    err_all = np.concatenate(store[mt]["err"])
                    q_all = np.concatenate(store[mt]["q"])
                    c_all = np.concatenate(store[mt]["c"])
                    g_all = np.concatenate(store[mt]["g"])
                    met = eval_interval_metrics(err_all, q_all, c_all, g_all, is_p3=is_p3, alpha=ALPHA)
                    rows.append({
                        "dataset": ds, "model": m, "test_protocol": te_prot,
                        "cal_mode": cal_mode, "method": mt,
                        "n_cal_cells_mean": round(float(np.mean(n_cal_cells_list)), 1),
                        "hier_sub_check_width": round(float(2.0 * np.mean(hier_sub_qs)), 3) if mt == "Hierarchical_TwoLayer" else np.nan,
                        **met,
                    })
                if m == "LightGBM" and te_prot in ("P2", "P3_canonical", "P3_policy70", "PT"):
                    pr = [r for r in rows if r["dataset"] == ds and r["model"] == m and r["test_protocol"] == te_prot and r["cal_mode"] == cal_mode]
                    print(
                        f"  {ds:4s} {te_prot:12s} cal={cal_mode:10s}: "
                        + " | ".join(f"{r['method'][:4]}={r['cov_macro_cell']:.1f}%/{r['cov_p10_cell']:.1f}%(w={r['mean_width']:.2f})" for r in pr),
                        flush=True,
                    )

    pd.DataFrame(rows).to_csv(OUT / "hierarchical_conformal.csv", index=False)
    print(f"Step 1 (hierarchical conformal) done in {time.time()-t0:.1f}s\n", flush=True)


def run_delayed_aci():
    t0 = time.time()
    print("=== 2. DELAYED-FEEDBACK ACI SWEEP k in {1, 10, 25, 50, 100, inf} ===", flush=True)
    cadences = (1, 10, 25, 50, 100, None)  # None = inf (static, zero test feedback)
    rows = []

    for ds in DATASETS:
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        cycles = d["cycle"].values
        grps = d["grp"].values
        late = late_mask(d)
        n0 = CUTOFFS[ds]
        tr_fix, te_fix = (d["cycle"] <= n0).values, (d["cycle"] > n0).values

        for prot, tr_m, te_m in (("PT", ~late, late), ("PT_fixed", tr_fix, te_fix)):
            tr = np.where(tr_m)[0]
            te = np.where(te_m)[0]
            pt, ca = _split_cal(cells[tr], grps[tr], "P2", seed=0)
            order_te = np.lexsort((cycles[te], cells[te]))
            te_ord = te[order_te]

            for m in MODELS:
                mdl = build_n1(m, DEFAULTS[m]).fit(X[tr[pt]], y[tr[pt]])
                res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
                preds_te = mdl.predict(X[te_ord])
                y_te = y[te_ord]
                c_te = cells[te_ord]
                df_te = pd.DataFrame({"cell": c_te, "err": np.abs(y_te - preds_te)})
                cell_groups = [(c, g["err"].values) for c, g in df_te.groupby("cell", sort=False)]
                init_pool = list(res_cal[-200:])

                for ku in cadences:
                    gamma = 0.05
                    win = 200
                    errs_all, qs_all, cs_all, gs_all = [], [], [], []
                    fb_counts = []

                    for cname, errs in cell_groups:
                        alpha_t = ALPHA
                        pool = list(init_pool)
                        pending = []
                        fb_cnt = 0
                        cell_qs = np.empty(len(errs), dtype=float)
                        for t, e in enumerate(errs):
                            lvl = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
                            if lvl >= 1.0:
                                q = float(np.max(pool))
                            elif lvl <= 0.0:
                                q = 0.0
                            else:
                                q = float(np.quantile(pool, lvl))
                            cell_qs[t] = q
                            if ku is not None:
                                miss = float(e > q)
                                pending.append((e, miss))
                                if (t + 1) % ku == 0:
                                    fb_cnt += len(pending)
                                    for pe, pm in pending:
                                        alpha_t = float(np.clip(alpha_t + gamma * (ALPHA - pm), 0.001, 0.999))
                                        pool.append(pe)
                                    if len(pool) > win:
                                        pool = pool[-win:]
                                    pending = []
                        errs_all.append(errs)
                        qs_all.append(cell_qs)
                        cs_all.append(np.full(len(errs), cname, dtype=object))
                        gs_all.append(np.full(len(errs), cname, dtype=object))
                        fb_counts.append(fb_cnt)

                    err_cat = np.concatenate(errs_all)
                    q_cat = np.concatenate(qs_all)
                    c_cat = np.concatenate(cs_all)
                    g_cat = np.concatenate(gs_all)
                    met = eval_interval_metrics(err_cat, q_cat, c_cat, g_cat, is_p3=False, alpha=ALPHA)
                    rows.append({
                        "dataset": ds, "protocol": prot, "model": m,
                        "k_update": "inf" if ku is None else str(ku),
                        "gamma": gamma, "window": win,
                        "mean_feedback_labels_per_cell": round(float(np.mean(fb_counts)), 1),
                        "median_feedback_labels_per_cell": round(float(np.median(fb_counts)), 1),
                        **met,
                    })
                if m == "LightGBM":
                    sub = [r for r in rows if r["dataset"] == ds and r["protocol"] == prot and r["model"] == m]
                    print(
                        f"  ACI {ds:4s} {prot:8s} LGBM: "
                        + " | ".join(f"k={r['k_update']}:{r['cov_pooled']:.1f}%/w={r['mean_width']:.2f}" for r in sub),
                        flush=True,
                    )

    pd.DataFrame(rows).to_csv(OUT / "aci_delayed_feedback.csv", index=False)
    print(f"Step 2 (delayed-feedback ACI) done in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    run_hierarchical_conformal()
    run_delayed_aci()
    print(f"EXP03 COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
