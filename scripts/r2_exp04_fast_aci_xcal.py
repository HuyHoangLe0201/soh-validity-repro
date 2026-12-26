"""Fast O(log W) parallel runner for Round-2 Experiment 4B & 4C:
- aci_reconciled_sparse_and_delayed.csv
  * sparse_periodic: TRUE 1-in-k periodic feedback (only cycle (t+1)%k==0 is observed and triggers 1 update;
    floor(T_i/k) checks/cell).
  * lag_delayed: TRUE lag-delayed full feedback (every cycle's label arrives after d-cycle lag:
    d in {0, 10, 25, 50, 100, inf}; d=0 == sparse_periodic k=1).
  * BOTH converge identically to FULL res_cal static S20 quantile at k/d = "inf" and during cold start!
- crosslab_2x2_crosscal.csv (HUST<->MATR 2x2 predictor x source calibration quantile decomposition).

Uses collections.deque + bisect sorted list (O(log W)) + 4 workers -> finishes in <2 min!
"""
from __future__ import annotations
import os

import bisect
import pickle
import sys
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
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
from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS, _split_cal

DATASETS = ("matr", "hust", "xjtu", "tju")
MODELS = ("Ridge", "LightGBM", "XGBoost")
ALPHA = 0.10


def _sim_fast_aci(res_cal_full: np.ndarray, cell_groups: list, k_val, feedback_mode: str, gamma: float = 0.05, win: int = 200):
    n_cal = len(res_cal_full)
    lvl_static = min(1.0, np.ceil((n_cal + 1) * (1.0 - ALPHA)) / n_cal)
    q_static = float(np.quantile(res_cal_full, lvl_static))
    q_grid = np.quantile(res_cal_full, (np.arange(win) + 0.5) / win).tolist()
    q_grid_s = sorted(q_grid)

    errs_all, qs_all, cs_all, fb_cnts = [], [], [], []
    insort = bisect.insort
    bleft = bisect.bisect_left
    wm1 = win - 1

    for cname, errs in cell_groups:
        alpha_t = ALPHA
        dq = deque(q_grid)
        sl = list(q_grid_s)
        updated_once = False
        pending = deque()
        fb_cnt = 0
        n_e = len(errs)
        c_qs = np.empty(n_e, dtype=np.float64)

        for t in range(n_e):
            e = float(errs[t])
            if k_val is None or not updated_once:
                q = q_static
            else:
                lvl = 1.0 - alpha_t
                if lvl >= 1.0:
                    q = sl[-1]
                elif lvl <= 0.0:
                    q = 0.0
                else:
                    pos = lvl * wm1
                    lo = int(pos)
                    hi = lo + 1 if lo < wm1 else wm1
                    frac = pos - lo
                    q = sl[lo] * (1.0 - frac) + sl[hi] * frac
            c_qs[t] = q

            if k_val is not None:
                miss = 1.0 if e > q else 0.0
                if feedback_mode == "sparse_periodic":
                    # TRUE 1-in-k periodic feedback: observe ONLY every k-th cycle
                    if (t + 1) % k_val == 0:
                        fb_cnt += 1
                        alpha_t = alpha_t + gamma * (ALPHA - miss)
                        if alpha_t < 0.001:
                            alpha_t = 0.001
                        elif alpha_t > 0.999:
                            alpha_t = 0.999
                        old = dq.popleft()
                        del sl[bleft(sl, old)]
                        dq.append(e)
                        insort(sl, e)
                        updated_once = True
                elif feedback_mode == "lag_delayed":
                    # TRUE lag-delayed full feedback: every label arrives after lag d=k_val cycles (d=0 immediate)
                    pending.append((e, miss))
                    if len(pending) > k_val:
                        pe, pm = pending.popleft()
                        fb_cnt += 1
                        alpha_t = alpha_t + gamma * (ALPHA - pm)
                        if alpha_t < 0.001:
                            alpha_t = 0.001
                        elif alpha_t > 0.999:
                            alpha_t = 0.999
                        old = dq.popleft()
                        del sl[bleft(sl, old)]
                        dq.append(pe)
                        insort(sl, pe)
                        updated_once = True
                else:
                    raise ValueError(feedback_mode)

        errs_all.append(errs)
        qs_all.append(c_qs)
        cs_all.append(np.full(n_e, cname, dtype=object))
        fb_cnts.append(fb_cnt)
    return np.concatenate(errs_all), np.concatenate(qs_all), np.concatenate(cs_all), float(np.mean(fb_cnts))


def _eval_ds_prot(args):
    ds, prot = args
    c_v2 = pd.read_csv(NR / "conformal_v2.csv")
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values
    grps = d["grp"].values
    late = late_mask(d)
    n0 = CUTOFFS[ds]
    tr_m, te_m = (~late, late) if prot == "PT" else ((d["cycle"] <= n0).values, (d["cycle"] > n0).values)
    tr = np.where(tr_m)[0]
    te = np.where(te_m)[0]
    order_te = np.lexsort((cycles[te], cells[te]))
    te_ord = te[order_te]
    y_te = y[te_ord]
    c_te = cells[te_ord]

    rows = []
    for m in MODELS:
        s20_key = "PT-fixed" if prot == "PT_fixed" else "PT"
        s20_row = c_v2[(c_v2["dataset"] == ds) & (c_v2["model"] == m) & (c_v2["cal_mode"] == "P2") & (c_v2["test_protocol"] == s20_key)]
        s20_cov = float(s20_row["coverage_pct"].iloc[0])
        s20_w = float(s20_row["width"].iloc[0])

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

        st_e3 = np.concatenate([np.concatenate([e for _, e in cg]) for _, cg, _ in seed_data])
        st_q3 = np.concatenate([np.full(sum(len(e) for _, e in cg), qs) for _, cg, qs in seed_data])
        static_cov_3 = float(100.0 * np.mean(st_e3 <= st_q3))
        static_w_3 = float(np.mean(2.0 * st_q3))
        assert abs(static_cov_3 - s20_cov) < 0.05, f"S20 cov mismatch {ds} {prot} {m}: {static_cov_3} vs {s20_cov}"
        assert abs(static_w_3 - s20_w) < 0.01, f"S20 W mismatch {ds} {prot} {m}: {static_w_3} vs {s20_w}"

        # Sparse periodic: 1 in k cycles
        sp_vals = (1, 10, 25, 50, 100, None)
        # Lag delayed: d-cycle lag (d=0 immediate == sparse_periodic k=1)
        ld_vals = (0, 10, 25, 50, 100, None)
        sp_k1 = None
        ld_d0 = None
        for fmode, vals in (("sparse_periodic", sp_vals), ("lag_delayed", ld_vals)):
            for kv in vals:
                e_list, q_list, c_list, fb_list = [], [], [], []
                for res_cal, cgroups, _ in seed_data:
                    ea, qa, ca_arr, fb_m = _sim_fast_aci(res_cal, cgroups, kv, fmode)
                    e_list.append(ea); q_list.append(qa); c_list.append(ca_arr); fb_list.append(fb_m)
                ec = np.concatenate(e_list); qc = np.concatenate(q_list); cc = np.concatenate(c_list)
                cov3 = float(100.0 * np.mean(ec <= qc))
                w3 = float(np.mean(2.0 * qc))
                if kv is None:
                    assert abs(cov3 - static_cov_3) == 0.0
                    assert abs(w3 - static_w_3) < 1e-9
                if fmode == "sparse_periodic" and kv == 1:
                    sp_k1 = (cov3, w3)
                if fmode == "lag_delayed" and kv == 0:
                    ld_d0 = (cov3, w3)
                # Seed-0 metrics
                e0, q0, c0 = e_list[0], q_list[0], c_list[0]
                hits0 = (e0 <= q0).astype(float)
                iscore0 = 2.0 * q0 + (2.0 / ALPHA) * np.maximum(0.0, e0 - q0)
                macro0 = float(pd.DataFrame({"c": c0, "h": hits0}).groupby("c")["h"].mean().mean() * 100.0)
                rows.append({
                    "dataset": ds, "protocol": prot, "model": m, "feedback_mode": fmode,
                    "k_update": "inf" if kv is None else str(kv),
                    "cov_pooled_3seed": round(cov3, 2),
                    "width_3seed": round(w3, 3),
                    "s20_static_cov_ref": round(s20_cov, 2),
                    "s20_static_w_ref": round(s20_w, 3),
                    "mean_fb_labels_per_cell": round(float(np.mean(fb_list)), 1),
                    "cov_pooled_s0": round(float(100.0 * hits0.mean()), 2),
                    "cov_macro_s0": round(macro0, 2),
                    "width_s0": round(float(np.mean(2.0 * q0)), 3),
                    "interval_score_s0": round(float(np.mean(iscore0)), 3),
                })
        assert abs(sp_k1[0] - ld_d0[0]) < 1e-9 and abs(sp_k1[1] - ld_d0[1]) < 1e-9, f"k=1 vs d=0 mismatch: {sp_k1} vs {ld_d0}"
    return rows


def run_crosslab_2x2_crosscal():
    t0 = time.time()
    print("=== 4C. CROSS-LAB 2x2 CROSS-CALIBRATION DECOMPOSITION ===", flush=True)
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
            errs, qs = {}, {}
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
                    e, q = errs[p_fs], qs[q_fs]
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


def main():
    t0 = time.time()
    print("=== 4B. FAST O(log W) RECONCILED ACI (4 workers) ===", flush=True)
    jobs = [(ds, prot) for ds in DATASETS for prot in ("PT", "PT_fixed")]
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_eval_ds_prot, jobs):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "aci_reconciled_sparse_and_delayed.csv", index=False)
    for ds in DATASETS:
        for prot in ("PT", "PT_fixed"):
            sp_r = df[(df["dataset"] == ds) & (df["protocol"] == prot) & (df["model"] == "LightGBM") & (df["feedback_mode"] == "sparse_periodic")]
            ld_r = df[(df["dataset"] == ds) & (df["protocol"] == prot) & (df["model"] == "LightGBM") & (df["feedback_mode"] == "lag_delayed")]
            s20c = sp_r.iloc[0]["s20_static_cov_ref"]; s20w = sp_r.iloc[0]["s20_static_w_ref"]
            print(f"  {ds:4s} {prot:8s} (S20={s20c:.1f}%/{s20w:.2f}) SP: " + " ".join(f"k={r['k_update']}:{r['cov_pooled_3seed']:.1f}%" for _, r in sp_r.iterrows()), flush=True)
            print(f"  {'':4s} {'':8s} {'':19s} LD: " + " ".join(f"d={r['k_update']}:{r['cov_pooled_3seed']:.1f}%" for _, r in ld_r.iterrows()), flush=True)
    print(f"Step 4B done in {time.time()-t0:.1f}s\n", flush=True)
    run_crosslab_2x2_crosscal()
    print(f"FAST R2_EXP04 COMPLETE IN {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
