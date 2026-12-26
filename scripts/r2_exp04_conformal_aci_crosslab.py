"""Round-2 Experiment 4: Reconciled Conformal, Trajectory Coverage, ACI & 2x2 Cross-Cal
1. hierarchical_conformal_v2.csv
   Adds simultaneous whole-trajectory coverage cov_trajectory = 100 * mean_i [all_t (|e_it| <= q_it)]
   alongside all 7 metrics (pooled, macro, med, p10, worst_group, width, interval_score).

2. aci_reconciled_sparse_and_delayed.csv
   FIXES the res_cal[-200:] initialization bug from S24 / conformal_remedies.
   Uses FULL res_cal finite-sample quantile q_static during cold start and for k="inf".
   Seeds the W=200 rolling buffer with a deterministic quantile grid across ALL calibration cells.
   Evaluates BOTH feedback regimes:
     - sparse_periodic: 1 label observed every k cycles (floor(T_i/k) labels/cell)
     - lag_delayed: every cycle's label arrives with a k-cycle lag (t >= k uses e_{t-k})
   Runs BOTH seed=0 AND 3-cal-seed mean (matching conformal_v2.csv / S20!).
   HARD ASSERTION: cov(k="inf") == cov_static_full AND width(k="inf") == width_static_full!

3. crosslab_2x2_crosscal.csv
   HUST->MATR and MATR->HUST 2x2 decomposition:
   (Predictor in {F2, F2+}) x (Source calibration quantile in {q_F2, q_F2+})
   for both SOH_rated and SOH_ref (LightGBM).
"""
from __future__ import annotations
import os

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
NR = SC / "new_results"
WF_DIR = NR / "wf_frames"
OUT = NR / "major_rev_r2"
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
    if target >= float(np.sum(weights)):
        return float(np.max(values))
    if target <= 0.0:
        return 0.0
    order = np.argsort(values, kind="mergesort")
    v_s = values[order]
    w_s = weights[order]
    idx = int(np.searchsorted(np.cumsum(w_s), target, side="left"))
    return float(v_s[min(idx, len(v_s) - 1)])


def compute_cal_quantiles(abs_res_cal: np.ndarray, cells_cal: np.ndarray, alpha: float = ALPHA) -> dict:
    n_cal = len(abs_res_cal)
    lvl_row = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_pooled = float(np.quantile(abs_res_cal, lvl_row))

    u_cells, inv = np.unique(cells_cal, return_inverse=True)
    m_cal = len(u_cells)
    n_per_cell = np.bincount(inv, minlength=m_cal)
    w_cell_norm = 1.0 / (m_cal * n_per_cell[inv])

    q_eq_cell = weighted_quantile_exact(abs_res_cal, w_cell_norm, 1.0 - alpha)
    q_hier = weighted_quantile_exact(abs_res_cal, w_cell_norm, (m_cal + 1.0) * (1.0 - alpha) / m_cal)

    cell_idxs = [np.where(inv == ci)[0] for ci in range(m_cal)]
    lvl_m = min(1.0, np.ceil((m_cal + 1) * (1.0 - alpha)) / m_cal)
    s_max = np.array([float(np.max(abs_res_cal[arr])) for arr in cell_idxs], dtype=float)
    q_cell_max = float(np.quantile(s_max, lvl_m))

    return {
        "Pooled_Row": q_pooled,
        "Equal_Cell_Weighted": q_eq_cell,
        "Hierarchical_TwoLayer": q_hier,
        "Cell_Max_Simultaneous": q_cell_max,
    }


def eval_interval_metrics(abs_err: np.ndarray, q_arr: np.ndarray, cells: np.ndarray, groups: np.ndarray, is_p3: bool, alpha: float = ALPHA) -> dict:
    hits = (abs_err <= q_arr).astype(float)
    width = 2.0 * q_arr
    iscore = width + (2.0 / alpha) * np.maximum(0.0, abs_err - q_arr)
    df = pd.DataFrame({"cell": cells, "grp": groups, "hit": hits, "w": width, "is": iscore})
    cell_cov = df.groupby("cell")["hit"].mean().values * 100.0
    traj_cov = float(100.0 * (df.groupby("cell")["hit"].min() == 1.0).mean())
    if is_p3:
        worst_grp = float(df.groupby("grp")["hit"].mean().min() * 100.0)
    else:
        sc = np.sort(cell_cov)
        worst_grp = float(np.mean(sc[: max(1, int(np.ceil(0.10 * len(sc))))]))
    return {
        "cov_pooled": round(float(100.0 * hits.mean()), 2),
        "cov_macro_cell": round(float(np.mean(cell_cov)), 2),
        "cov_median_cell": round(float(np.median(cell_cov)), 2),
        "cov_p10_cell": round(float(np.percentile(cell_cov, 10)), 2),
        "cov_worst_group": round(worst_grp, 2),
        "cov_trajectory": round(traj_cov, 2),
        "mean_width": round(float(np.mean(width)), 3),
        "interval_score": round(float(np.mean(iscore)), 3),
    }


def run_hierarchical_conformal_v2():
    t0 = time.time()
    print("=== 4A. HIERARCHICAL CONFORMAL v2 (+ TRAJECTORY COVERAGE) ===", flush=True)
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
                store = {mt: {"err": [], "q": [], "c": [], "g": []} for mt in methods}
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
                    qs = compute_cal_quantiles(res_cal, cells[tr[ca]], alpha=ALPHA)
                    for mt in methods:
                        store[mt]["err"].append(res_te)
                        store[mt]["q"].append(np.full(len(te), qs[mt], dtype=float))
                        store[mt]["c"].append(cells[te])
                        store[mt]["g"].append(g_arr[te])
                if not store["Pooled_Row"]["err"]:
                    continue
                for mt in methods:
                    met = eval_interval_metrics(
                        np.concatenate(store[mt]["err"]),
                        np.concatenate(store[mt]["q"]),
                        np.concatenate(store[mt]["c"]),
                        np.concatenate(store[mt]["g"]),
                        is_p3=is_p3, alpha=ALPHA,
                    )
                    assert met["cov_trajectory"] <= met["cov_macro_cell"] + 1e-6
                    rows.append({"dataset": ds, "model": m, "test_protocol": te_prot, "cal_mode": cal_mode, "method": mt, **met})
                if m == "LightGBM" and te_prot in ("P2", "P3_canonical", "P3_policy70"):
                    cm_r = [r for r in rows if r["dataset"] == ds and r["model"] == m and r["test_protocol"] == te_prot and r["cal_mode"] == cal_mode and r["method"] == "Cell_Max_Simultaneous"][0]
                    print(f"  {ds:4s} {te_prot:12s} cal={cal_mode:10s} CellMax: pool={cm_r['cov_pooled']:.1f}% mac={cm_r['cov_macro_cell']:.1f}% traj={cm_r['cov_trajectory']:.1f}% w={cm_r['mean_width']:.2f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "hierarchical_conformal_v2.csv", index=False)
    print(f"Step 4A done in {time.time()-t0:.1f}s\n", flush=True)


def _sim_aci_reconciled(res_cal_full: np.ndarray, cell_groups: list, k_update, feedback_mode: str, gamma: float = 0.05, win: int = 200):
    """Reconciled ACI using FULL res_cal finite-sample quantile for static / cold-start."""
    n_cal = len(res_cal_full)
    lvl_static = min(1.0, np.ceil((n_cal + 1) * (1.0 - ALPHA)) / n_cal)
    q_static = float(np.quantile(res_cal_full, lvl_static))
    # Deterministic quantile grid across FULL res_cal to seed rolling buffer without cell bias
    q_grid = list(np.quantile(res_cal_full, (np.arange(win) + 0.5) / win))

    errs_all, qs_all, cs_all, fb_cnts = [], [], [], []
    # Precompute sorted grid once
    q_grid_sorted = np.sort(np.asarray(q_grid, dtype=float))
    for cname, errs in cell_groups:
        alpha_t = ALPHA
        pool = list(q_grid)
        pool_sorted = q_grid_sorted.copy()
        pool_dirty = False
        cached_q = q_static
        pending = []
        updated_once = False
        fb_cnt = 0
        c_qs = np.empty(len(errs), dtype=float)
        for t, e in enumerate(errs):
            if k_update is None or not updated_once:
                q = q_static
            else:
                if pool_dirty:
                    pool_sorted = np.sort(np.asarray(pool, dtype=float))
                    lvl = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
                    m_len = len(pool_sorted)
                    if lvl >= 1.0:
                        cached_q = float(pool_sorted[-1])
                    elif lvl <= 0.0:
                        cached_q = 0.0
                    else:
                        pos = lvl * (m_len - 1)
                        lo = int(pos)
                        hi = min(lo + 1, m_len - 1)
                        frac = pos - lo
                        cached_q = float(pool_sorted[lo] * (1.0 - frac) + pool_sorted[hi] * frac)
                    pool_dirty = False
                q = cached_q
            c_qs[t] = q

            if k_update is not None:
                miss = float(e > q)
                if feedback_mode == "sparse_periodic":
                    pending.append((e, miss))
                    if (t + 1) % k_update == 0:
                        fb_cnt += len(pending)
                        for pe, pm in pending:
                            alpha_t = float(np.clip(alpha_t + gamma * (ALPHA - pm), 0.001, 0.999))
                            pool.append(pe)
                        if len(pool) > win:
                            pool = pool[-win:]
                        pending = []
                        updated_once = True
                        pool_dirty = True
                elif feedback_mode == "lag_delayed":
                    pending.append((e, miss))
                    if len(pending) > k_update:
                        pe, pm = pending.pop(0)
                        fb_cnt += 1
                        alpha_t = float(np.clip(alpha_t + gamma * (ALPHA - pm), 0.001, 0.999))
                        pool.append(pe)
                        if len(pool) > win:
                            pool = pool[-win:]
                        updated_once = True
                        pool_dirty = True
                else:
                    raise ValueError(feedback_mode)
        errs_all.append(errs)
        qs_all.append(c_qs)
        cs_all.append(np.full(len(errs), cname, dtype=object))
        fb_cnts.append(fb_cnt)
    return np.concatenate(errs_all), np.concatenate(qs_all), np.concatenate(cs_all), float(np.mean(fb_cnts))


def run_aci_reconciled():
    t0 = time.time()
    print("=== 4B. RECONCILED ACI: SPARSE PERIODIC vs LAG-DELAYED (FULL res_cal STATIC PARITY) ===", flush=True)
    c_v2 = pd.read_csv(NR / "conformal_v2.csv")
    cadences = (1, 10, 25, 50, 100, None)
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
            order_te = np.lexsort((cycles[te], cells[te]))
            te_ord = te[order_te]
            y_te = y[te_ord]; c_te = cells[te_ord]

            for m in MODELS:
                # Run 3 cal seeds (0, 1, 2) to match conformal_v2.csv (Table S20) exactly!
                s20_key = "PT-fixed" if prot == "PT_fixed" else "PT"
                s20_row = c_v2[(c_v2["dataset"] == ds) & (c_v2["model"] == m) & (c_v2["cal_mode"] == "P2") & (c_v2["test_protocol"] == s20_key)]
                s20_cov = float(s20_row["coverage_pct"].iloc[0]) if len(s20_row) else np.nan
                s20_w = float(s20_row["width"].iloc[0]) if len(s20_row) else np.nan

                seed_data = []
                for s_rep in (0, 1, 2):
                    pt, ca = _split_cal(cells[tr], grps[tr], "P2", seed=s_rep)
                    mdl = build_n1(m, DEFAULTS[m]).fit(X[tr[pt]], y[tr[pt]])
                    res_cal = np.abs(y[tr[ca]] - mdl.predict(X[tr[ca]]))
                    preds_te = mdl.predict(X[te_ord])
                    df_te = pd.DataFrame({"cell": c_te, "err": np.abs(y_te - preds_te)})
                    cgroups = [(c, g["err"].values) for c, g in df_te.groupby("cell", sort=False)]
                    lvl_s = min(1.0, np.ceil((len(res_cal) + 1) * (1.0 - ALPHA)) / len(res_cal))
                    q_s = float(np.quantile(res_cal, lvl_s))
                    seed_data.append((res_cal, cgroups, q_s))

                # Static full-cal reference (3-seed pooled)
                st_e3 = np.concatenate([np.concatenate([e for _, e in cg]) for _, cg, _ in seed_data])
                st_q3 = np.concatenate([np.full(sum(len(e) for _, e in cg), qs) for _, cg, qs in seed_data])
                static_cov_3 = float(100.0 * np.mean(st_e3 <= st_q3))
                static_w_3 = float(np.mean(2.0 * st_q3))
                # Verify exact match with S20 (conformal_v2.csv)
                if np.isfinite(s20_cov):
                    assert abs(static_cov_3 - s20_cov) < 0.05, f"S20 mismatch {ds} {prot} {m}: {static_cov_3:.3f} vs {s20_cov:.3f}"
                    assert abs(static_w_3 - s20_w) < 0.01, f"S20 W mismatch {ds} {prot} {m}: {static_w_3:.3f} vs {s20_w:.3f}"

                for fmode in ("sparse_periodic", "lag_delayed"):
                    for ku in cadences:
                        e_list, q_list, c_list, fb_list = [], [], [], []
                        for s_rep, (res_cal, cgroups, q_s) in enumerate(seed_data):
                            ea, qa, ca_arr, fb_m = _sim_aci_reconciled(res_cal, cgroups, ku, fmode)
                            e_list.append(ea); q_list.append(qa); c_list.append(ca_arr); fb_list.append(fb_m)
                        ec = np.concatenate(e_list); qc = np.concatenate(q_list); cc = np.concatenate(c_list)
                        cov3 = float(100.0 * np.mean(ec <= qc))
                        w3 = float(np.mean(2.0 * qc))
                        # Also record seed-0 metrics
                        met0 = eval_interval_metrics(e_list[0], q_list[0], c_list[0], c_list[0], is_p3=False, alpha=ALPHA)
                        if ku is None:
                            assert abs(cov3 - static_cov_3) == 0.0, f"ACI inf != static cov! {cov3} vs {static_cov_3}"
                            assert abs(w3 - static_w_3) < 1e-9, f"ACI inf != static W! {w3} vs {static_w_3}"
                        rows.append({
                            "dataset": ds, "protocol": prot, "model": m, "feedback_mode": fmode,
                            "k_update": "inf" if ku is None else str(ku),
                            "cov_pooled_3seed": round(cov3, 2),
                            "width_3seed": round(w3, 3),
                            "s20_static_cov_ref": round(s20_cov, 2) if np.isfinite(s20_cov) else np.nan,
                            "s20_static_w_ref": round(s20_w, 3) if np.isfinite(s20_w) else np.nan,
                            "mean_fb_labels_per_cell": round(float(np.mean(fb_list)), 1),
                            "cov_pooled_s0": met0["cov_pooled"],
                            "cov_macro_s0": met0["cov_macro_cell"],
                            "width_s0": met0["mean_width"],
                            "interval_score_s0": met0["interval_score"],
                        })
                if m == "LightGBM":
                    sp_r = [r for r in rows if r["dataset"] == ds and r["protocol"] == prot and r["model"] == m and r["feedback_mode"] == "sparse_periodic"]
                    ld_r = [r for r in rows if r["dataset"] == ds and r["protocol"] == prot and r["model"] == m and r["feedback_mode"] == "lag_delayed"]
                    print(f"  {ds:4s} {prot:8s} LGBM (S20={s20_cov:.1f}%/{s20_w:.2f}) SP: " + " ".join(f"k={r['k_update']}:{r['cov_pooled_3seed']:.1f}%" for r in sp_r), flush=True)
                    print(f"  {'':4s} {'':8s} {'':19s} LD: " + " ".join(f"k={r['k_update']}:{r['cov_pooled_3seed']:.1f}%" for r in ld_r), flush=True)

    pd.DataFrame(rows).to_csv(OUT / "aci_reconciled_sparse_and_delayed.csv", index=False)
    print(f"Step 4B done in {time.time()-t0:.1f}s\n", flush=True)


def run_crosslab_2x2_crosscal():
    t0 = time.time()
    print("=== 4C. CROSS-LAB 2x2 CROSS-CALIBRATION DECOMPOSITION (HUST<->MATR) ===", flush=True)
    m_pkg = pickle.load(open(WF_DIR / "matr.pkl", "rb"))
    h_pkg = pickle.load(open(WF_DIR / "hust.pkl", "rb"))
    dm, dh = m_pkg["df"].reset_index(drop=True), h_pkg["df"].reset_index(drop=True)
    f2_sh = [c for c in m_pkg["F2"] if c in h_pkg["F2"]]
    f2p_sh = [c for c in m_pkg["F2+"] if c in h_pkg["F2+"]]

    rows = []
    for pname, dsrc, dtgt in (("HUST->MATR", dh, dm), ("MATR->HUST", dm, dh)):
        for lbl in ("SOH_rated", "SOH_ref"):
            ys = dsrc[lbl].values.astype(float)
            yt = dtgt[lbl].values.astype(float)
            t_cells = dtgt["cell"].values

            rng = np.random.default_rng(0)
            uc = np.unique(dsrc["cell"].values).copy()
            rng.shuffle(uc)
            cal_m = np.isin(dsrc["cell"].values, uc[: max(1, int(0.25 * len(uc)))])
            pt, ca = np.where(~cal_m)[0], np.where(cal_m)[0]

            errs = {}
            qs = {}
            for fs_name, cols in (("F2", f2_sh), ("F2+", f2p_sh)):
                Xs = dsrc[cols].values.astype(float)
                Xt = dtgt[cols].values.astype(float)
                mdl_c = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xs[pt], ys[pt])
                res_c = np.abs(ys[ca] - mdl_c.predict(Xs[ca]))
                lvl = min(1.0, np.ceil((len(res_c) + 1) * (1.0 - ALPHA)) / len(res_c))
                qs[fs_name] = float(np.quantile(res_c, lvl))
                mdl_f = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(Xs, ys)
                errs[fs_name] = np.abs(yt - mdl_f.predict(Xt))

            for p_fs in ("F2", "F2+"):
                for q_fs in ("F2", "F2+"):
                    e = errs[p_fs]
                    q = qs[q_fs]
                    hits = (e <= q).astype(float)
                    iscore = 2.0 * q + (2.0 / ALPHA) * np.maximum(0.0, e - q)
                    c_cov = pd.DataFrame({"c": t_cells, "h": hits}).groupby("c")["h"].mean().values * 100.0
                    rows.append({
                        "direction": pname, "label": lbl, "predictor_featset": p_fs, "cal_quantile_from": q_fs,
                        "rmse": round(float(np.sqrt(np.mean(e ** 2))), 3),
                        "source_q": round(q, 3), "conf_width": round(2.0 * q, 3),
                        "cov_pooled_90": round(float(100.0 * hits.mean()), 2),
                        "cov_macro_cell_90": round(float(np.mean(c_cov)), 2),
                        "cov_p10_cell_90": round(float(np.percentile(c_cov, 10)), 2),
                        "interval_score": round(float(np.mean(iscore)), 3),
                    })
            if lbl == "SOH_rated":
                sub = [r for r in rows if r["direction"] == pname and r["label"] == lbl]
                print(f"  {pname:10s}: " + " | ".join(f"P={r['predictor_featset']},Q={r['cal_quantile_from']}:RMSE={r['rmse']:.2f},cov={r['cov_pooled_90']:.1f}%(w={r['conf_width']:.2f})" for r in sub), flush=True)

    pd.DataFrame(rows).to_csv(OUT / "crosslab_2x2_crosscal.csv", index=False)
    print(f"Step 4C done in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "hier"):
        run_hierarchical_conformal_v2()
    if mode in ("all", "aci"):
        run_aci_reconciled()
    if mode in ("all", "xcal", "aci"):
        run_crosslab_2x2_crosscal()
    print(f"R2_EXP04 ({mode}) COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
