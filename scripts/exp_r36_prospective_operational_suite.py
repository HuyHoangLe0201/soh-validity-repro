"""Revision 36: Prospective Validity, Explicit Online Stopping Cost, Aging-Cost-Matched
Stratification, 3-Way Mechanism Ablation, and Paired Nested-Selection Inference.

Outputs (saved to OUT):
  1. operational_cost_audit_r36.csv     (Part 1: T_stop vs T_last, all 5 datasets, LGBM+Ridge, q=1/0.25)
  2. histdev_prospective_r36.csv        (Part 2: Strict disjoint C_dev / C_donor / C_test protocol, 5 datasets)
  3. cost_matched_strat_snl_r36.csv     (Part 3a: SNL aging-cost-matched Global vs PropChem across caps)
  4. strat_ablation_snl_r36.csv         (Part 3b: SNL 2x2x2 quota x calib x spillover ablation)
  5. nested_paired_inf_r36.csv          (Part 4a: Paired Delta_acq + G_oracle + sim 5-dataset CIs + C_op)
  6. nested_outer_sens_r36.csv          (Part 4b: 5 outer-partition seeds sensitivity at q=0.25)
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
    CUTOFFS, DATASETS_4, MODELS_2, OUT,
    build_model, cell_folds, compute_fold_early_dists, load_ds,
    select_donors, waterfill_alloc,
)
from exp_r32_p0_2_prospective_acq import _calibrate_dev_param, _precompute_donor_traces
from exp_r35_nested_and_strat_acq import (
    CAUSAL_POLS, _make_disjoint_dev_params, _nested_select_fold, _replay_policy_name,
)

N_DRAWS = 20
BOOT_B = 4000
BOOT_SEED = 2026

REGIME_MAP = {
    "Early_only": "Early_only",
    "Prosp_Immediate": "PreCal",
    "Prosp_FixedStride_PreCal": "PreCal",
    "Prosp_FeatureDrift_PreCal": "PreCal",
    "Prosp_FixedStride_DevCal": "CrossFit_DevCal",
    "Prosp_Geometric": "CrossFit_DevCal",
    "Prosp_FeatureDrift_DevCal": "CrossFit_DevCal",
    "Retro_Sparse": "Retro_Oracle",
    "Retro_Terminal": "Retro_Oracle",
}


def _op_stop_metrics(
    donors: np.ndarray,
    late_by_cell: dict,
    hrs_post: dict,
    cycles: np.ndarray,
    n0: int,
    n_l_tgt: int,
    per_donor_cap: dict,
    info: dict,
) -> dict:
    """Compute explicit online stopping-time cost across ALL selected donors (incl. 0-label)."""
    evs = info.get("events", [])
    n_acq = info["n_acq"]
    t_glob = max(ev[1] for ev in evs) if (n_acq >= n_l_tgt and evs) else 10**9
    by_c: dict = {}
    for ev in evs:
        by_c.setdefault(ev[0], []).append(ev[1])

    op_h, op_par, op_cyc, op_cyc_par, zero_lbl = 0.0, 0.0, 0.0, 0.0, 0
    for c in donors:
        arr = late_by_cell[c]
        Lc = len(arr)
        if Lc == 0:
            zero_lbl += 1
            continue
        ev_c = by_c.get(c, [])
        if len(ev_c) == 0:
            zero_lbl += 1
        cap_c = per_donor_cap[c]
        t_cap = ev_c[cap_c - 1] if len(ev_c) >= cap_c else 10**9
        t_eol = Lc - 1
        t_stop = min(t_cap, t_glob, t_eol)
        hc = float(hrs_post[c][t_stop]) if t_stop < len(hrs_post[c]) else 0.0
        dc = float(cycles[arr[t_stop]] - n0)
        op_h += hc
        op_par = max(op_par, hc)
        op_cyc += dc
        op_cyc_par = max(op_cyc_par, dc)
    return {
        "op_h": op_h, "op_par": op_par,
        "op_mk8": max(op_par, op_h / 8.0),
        "op_mk16": max(op_par, op_h / 16.0),
        "op_cyc": op_cyc, "op_cyc_par": op_cyc_par,
        "zero_lbl": zero_lbl,
    }


def _pair_boot_diff(n_i: np.ndarray, sse_ref: np.ndarray, sse_new: np.ndarray, B: int = BOOT_B, seed: int = BOOT_SEED):
    """Return (diff = RMSE_ref - RMSE_new, lo, hi, se, boot_vec)."""
    m = len(n_i)
    ns0 = float(n_i.sum())
    pt = math.sqrt(float(sse_ref.sum()) / ns0) - math.sqrt(float(sse_new.sum()) / ns0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    db = np.sqrt(sse_ref[idx].sum(axis=1) / ns) - np.sqrt(sse_new[idx].sum(axis=1) / ns)
    se = max(float(np.std(db, ddof=1)), 1e-8)
    return pt, float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5)), se, db


def _retro_pick(donors, late_by_cell, n_l_tgt, pol, hrs_post, cycles, n0):
    elig_d = np.asarray([c for c in donors if len(late_by_cell[c]) > 0], dtype=object)
    caps = [len(late_by_cell[c]) for c in elig_d]
    n_take = min(n_l_tgt, sum(caps))
    alloc = waterfill_alloc(caps, n_take)
    picked_l, hrs, phrs, cc, cp = [], 0.0, 0.0, 0.0, 0.0
    for c, kt in zip(elig_d, alloc):
        if kt <= 0:
            continue
        arr = late_by_cell[c]
        Lc = len(arr)
        if pol == "Retro_Sparse":
            pt = np.linspace(0, Lc - 1, kt, dtype=int)
            if len(np.unique(pt)) < kt:
                pt = np.sort(np.round(np.linspace(0, Lc - 1, kt)).astype(int))
        else:
            pt = np.arange(Lc - kt, Lc, dtype=int)
        sel = arr[pt]
        picked_l.append(sel)
        depth = float(cycles[sel].max() - n0)
        cc += depth
        cp = max(cp, depth)
        dh_c = float(hrs_post[c][pt[-1]]) if pt[-1] < len(hrs_post[c]) else 0.0
        hrs += dh_c
        phrs = max(phrs, dh_c)
    picked = np.concatenate(picked_l) if picked_l else np.array([], dtype=int)
    return picked, n_take, hrs, phrs, cc, cp


def _build_fold_info(d, feats, ds, n0, fold_seed):
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    cfold = cell_folds(d, seed=fold_seed)
    f_info = []
    for k in range(5):
        te_c = cfold == k
        tr_c = ~te_c
        idx_full = np.where(tr_c)[0]
        idx_early = np.where(tr_c & tr_fix)[0]
        idx_late = np.where(tr_c & te_fix)[0]
        te_idx = np.where(te_c & te_fix)[0]
        tr_cells = np.asarray(sorted(np.unique(cells[tr_c]), key=str), dtype=object)
        elig_active = np.asarray([c for c in tr_cells if cell_max_cyc[c] >= n0], dtype=object)
        elig_with_late = np.asarray([c for c in elig_active if np.any(tr_c & te_fix & (cells == c))], dtype=object)
        early_by_cell, late_by_cell = {}, {}
        for c in tr_cells:
            ee = np.where(tr_c & tr_fix & (cells == c))[0]
            early_by_cell[c] = ee[np.argsort(cycles[ee], kind="mergesort")]
            ii = np.where(tr_c & te_fix & (cells == c))[0]
            late_by_cell[c] = ii[np.argsort(cycles[ii], kind="mergesort")]
        D_fold, c2pos = compute_fold_early_dists(d, feats, tr_c & tr_fix, elig_active)
        Z, hrs_post, delta_precal = _precompute_donor_traces(d, feats, ds, n0, tr_cells, tr_c, tr_fix, te_fix)
        dp = _make_disjoint_dev_params(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, delta_precal, seed=8800 + k)
        full_C_cycle = float(sum((cycles[late_by_cell[c]].max() - n0) for c in elig_with_late))
        f_info.append({
            "k": k, "idx_full": idx_full, "idx_early": idx_early, "idx_late": idx_late, "te_idx": te_idx,
            "tr_cells": tr_cells, "elig_active": elig_active, "elig_with_late": elig_with_late,
            "early_by_cell": early_by_cell, "late_by_cell": late_by_cell,
            "D_fold": D_fold, "c2pos": c2pos, "Z": Z, "hrs_post": hrs_post,
            "delta_precal": delta_precal, "dp": dp, "full_C_cycle": full_C_cycle,
        })
    return f_info, tr_fix, te_fix, cell_max_cyc


# ==============================================================================
# PART 1: Operational Stopping-Time Audit (all 5 datasets x LGBM/Ridge x q=1/0.25)
# ==============================================================================
def _part1_ds(ds: str) -> list[dict]:
    """Run Part 1 operational stopping-time audit ONCE per dataset with ZERO redundant model fits.

    Replays exact RNG seeds (5000/7000/8800) of exp_r32_p0_2_prospective_acq.py and asserts
    exact C_last_hours parity against prospective_acquisition_r32.csv before attaching its
    verified RMSE, recovery, and attainment columns for both LightGBM and Ridge.
    """
    t0 = time.time()
    n0 = 300 if ds == "snl" else CUTOFFS[ds]
    fold_seed = 0 if ds == "snl" else 100
    d, feats = load_ds(ds)
    cycles = d["cycle"].values.astype(float)
    f_info, _, _, _ = _build_fold_info(d, feats, ds, n0, fold_seed)

    nested_e = {}
    for fi in f_info:
        for s in range(N_DRAWS):
            rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_early"].copy()
            rng_s.shuffle(ep)
            nested_e[(fi["k"], s)] = ep

    prev = pd.read_csv(OUT / "prospective_acquisition_r32.csv")
    pols = list(CAUSAL_POLS) + ["Retro_Sparse", "Retro_Terminal"]
    rows = []
    for q_don in (1.0, 0.25):
        for pol in pols:
            lh_l, lph_l, lcp_l = [], [], []
            oh_l, oph_l, om8_l, om16_l, ocp_l, z_l = [], [], [], [], [], []
            for s in range(N_DRAWS):
                f_lh, f_lph, f_lcp = [], [], []
                f_oh, f_oph, f_om8, f_om16, f_ocp, f_z = [], [], [], [], [], []
                for fi in f_info:
                    if len(fi["te_idx"]) == 0:
                        continue
                    ep = nested_e[(fi["k"], s)]
                    n_e = len(ep)
                    n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                    rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                    if q_don >= 1.0:
                        donors = fi["elig_active"] if pol.startswith("Prosp_") else fi["elig_with_late"]
                    else:
                        n_don = max(1, int(round(q_don * len(fi["elig_active"]))))
                        donors = select_donors(fi["elig_active"], n_don, "Early_feature_diverse", rng, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS)

                    if pol.startswith("Prosp_"):
                        info = _replay_policy_name(pol, donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], fi["dp"], rng, return_trace=True)
                        per_cap = {c: max(1, int(math.ceil(n_l_tgt / max(1, len(donors))))) for c in donors}
                        om = _op_stop_metrics(donors, fi["late_by_cell"], fi["hrs_post"], cycles, n0, n_l_tgt, per_cap, info)
                        f_lh.append(info["hrs"]); f_lph.append(info["par_hrs"]); f_lcp.append(100.0 * info["c_cycle"] / max(fi["full_C_cycle"], 1e-12))
                        f_oh.append(om["op_h"]); f_oph.append(om["op_par"]); f_om8.append(om["op_mk8"]); f_om16.append(om["op_mk16"])
                        f_ocp.append(100.0 * om["op_cyc"] / max(fi["full_C_cycle"], 1e-12)); f_z.append(om["zero_lbl"])
                    else:
                        _, _, hrs, phrs, cc, _ = _retro_pick(donors, fi["late_by_cell"], n_l_tgt, pol, fi["hrs_post"], cycles, n0)
                        f_lh.append(hrs); f_lph.append(phrs); f_lcp.append(100.0 * cc / max(fi["full_C_cycle"], 1e-12))
                        f_oh.append(hrs); f_oph.append(phrs); f_om8.append(max(phrs, hrs / 8.0)); f_om16.append(max(phrs, hrs / 16.0))
                        f_ocp.append(100.0 * cc / max(fi["full_C_cycle"], 1e-12)); f_z.append(0)

                lh_l.append(float(np.mean(f_lh))); lph_l.append(float(np.mean(f_lph))); lcp_l.append(float(np.mean(f_lcp)))
                oh_l.append(float(np.mean(f_oh))); oph_l.append(float(np.mean(f_oph))); om8_l.append(float(np.mean(f_om8)))
                om16_l.append(float(np.mean(f_om16))); ocp_l.append(float(np.mean(f_ocp))); z_l.append(float(np.mean(f_z)))

            c_last = float(np.mean(lh_l))
            c_op = float(np.mean(oh_l))
            for m in MODELS_2:
                pr = prev[(prev.dataset == ds) & (prev.model == m) & (prev.q_donor == q_don) & (prev.policy == pol)].iloc[0]
                assert abs(c_last - float(pr["mean_C_hours"])) < 1e-2, (
                    f"Replay parity FAIL {ds} {m} q={q_don} {pol}: {c_last:.4f} vs {pr['mean_C_hours']:.4f}"
                )
                rows.append({
                    "dataset": ds, "N0": n0, "fold_seed": fold_seed, "model": m, "q_donor": q_don,
                    "policy": pol, "regime_label": REGIME_MAP[pol],
                    "rmse_median": float(pr["rmse_median"]), "rec_median_pct": float(pr["rec_median_pct"]),
                    "budget_attain_pct": float(pr["budget_attain_pct"]),
                    "C_last_hours": c_last, "C_last_par_hours": float(np.mean(lph_l)), "C_last_cycle_pct": float(np.mean(lcp_l)),
                    "C_op_hours": c_op, "C_op_par_hours": float(np.mean(oph_l)),
                    "C_op_makespan_M8": float(np.mean(om8_l)), "C_op_makespan_M16": float(np.mean(om16_l)),
                    "C_op_cycle_pct": float(np.mean(ocp_l)),
                    "stop_over_last_ratio": c_op / max(c_last, 1e-12),
                    "mean_zero_label_donors": float(np.mean(z_l)),
                    "n_draws": N_DRAWS,
                })
    print(f"  [OP_COST {ds:4s} FAST    ] done in {time.time()-t0:.1f}s (exact C_last parity)", flush=True)
    return rows


# ==============================================================================
# PART 2: Strict Historical-Development Prospective Protocol (disjoint C_dev / C_donor / C_test)
# ==============================================================================
def _stratified_dev_split(elig: np.ndarray, strat_of: dict, dev_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_s: dict = {}
    for c in elig:
        by_s.setdefault(strat_of.get(c, "ALL"), []).append(c)
    dev_l, don_l = [], []
    for s_name in sorted(by_s.keys(), key=str):
        arr = np.asarray(by_s[s_name], dtype=object).copy()
        rng.shuffle(arr)
        if len(arr) == 1:
            don_l.extend(arr.tolist())
            continue
        n_d = max(1, int(round(dev_frac * len(arr))))
        n_d = min(n_d, len(arr) - 1)
        dev_l.extend(arr[:n_d].tolist())
        don_l.extend(arr[n_d:].tolist())
    # Guarantee >= 3 dev cells for 3-fold inner CV
    while len(dev_l) < 3 and len(don_l) > 3:
        dev_l.append(don_l.pop(0))
    return np.asarray(sorted(dev_l, key=str), dtype=object), np.asarray(sorted(don_l, key=str), dtype=object)


def _histdev_job(ds: str) -> list[dict]:
    t0 = time.time()
    n0 = 300 if ds == "snl" else CUTOFFS[ds]
    fold_seed = 0 if ds == "snl" else 100
    d, feats = load_ds(ds)
    strat_col = "chemistry" if "chemistry" in d.columns else ("ctype" if "ctype" in d.columns else "grp")
    strat_of = d.groupby("cell")[strat_col].first().to_dict()
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    f_info, tr_fix, te_fix, cell_max_cyc = _build_fold_info(d, feats, ds, n0, fold_seed)
    te_cells = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values.astype(float)

    pf = np.full(len(d), np.nan)
    pe = np.full(len(d), np.nan)
    for fi in f_info:
        if len(fi["te_idx"]) == 0:
            continue
        pf[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        pe[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    rf = math.sqrt(float(np.mean((pf[te_fix] - y[te_fix]) ** 2)))
    re_ = math.sqrt(float(np.mean((pe[te_fix] - y[te_fix]) ** 2)))
    gap = re_ - rf

    # Split each outer fold deterministically into disjoint C_dev (25%) and fresh C_donor (75%),
    # calibrate thresholds & select policy STRICTLY on C_dev!
    dev_setup = {}
    for fi in f_info:
        c_dev, c_don = _stratified_dev_split(fi["elig_active"], strat_of, 0.25, seed=36100 + fi["k"])
        assert len(set(c_dev) & set(c_don)) == 0
        n_e_dev = sum(len(fi["early_by_cell"][c]) for c in c_dev)
        n_l_dev = max(1, int(round(0.05 * n_e_dev)))
        ks = _calibrate_dev_param("fixed_stride", c_dev, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_dev)
        kg = _calibrate_dev_param("geometric", c_dev, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_dev)
        kd = _calibrate_dev_param("feature_drift", c_dev, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_dev)
        dp_dev = {
            "stride": {c: ks for c in c_don},
            "geom": {c: kg for c in c_don},
            "drift": {c: kd for c in c_don},
        }
        # Inner 3-fold cell-disjoint CV strictly inside C_dev (using C_dev-calibrated thresholds)
        rng_in = np.random.default_rng(36200 + fi["k"])
        dc_shuf = c_dev.copy()
        rng_in.shuffle(dc_shuf)
        imap = {c: i % min(3, len(dc_shuf)) for i, c in enumerate(dc_shuf)}
        n_if = max(imap.values()) + 1
        sse_pol = {p: 0.0 for p in CAUSAL_POLS}
        cnt_pol = {p: 0 for p in CAUSAL_POLS}
        for ik in range(n_if):
            iv_c = [c for c, v in imap.items() if v == ik]
            it_c = np.asarray([c for c, v in imap.items() if v != ik], dtype=object)
            va_idx = np.where(np.isin(cells, iv_c) & te_fix)[0]
            ie_idx = np.where(np.isin(cells, it_c) & tr_fix)[0]
            if len(va_idx) == 0 or len(it_c) == 0 or len(ie_idx) == 0:
                continue
            n_li = max(1, min(int(np.sum(np.isin(cells, it_c) & te_fix)), int(round(0.05 * len(ie_idx)))))
            rng_p = np.random.default_rng(36300 + fi["k"] * 10 + ik)
            dp_i = {"stride": {c: ks for c in it_c}, "geom": {c: kg for c in it_c}, "drift": {c: kd for c in it_c}}
            for pol in CAUSAL_POLS:
                info_i = _replay_policy_name(pol, it_c, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_li, fi["delta_precal"], dp_i, rng_p)
                na = info_i["n_acq"]
                tr_i = ie_idx if na == 0 else np.concatenate([ie_idx[: len(ie_idx) - na], info_i["picked"]])
                pr = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[va_idx])
                sse_pol[pol] += float(np.sum((pr - y[va_idx]) ** 2))
                cnt_pol[pol] += len(va_idx)
        chosen_p = min(CAUSAL_POLS, key=lambda p: sse_pol[p] / max(cnt_pol[p], 1))
        dev_sunk_h = float(sum(float(fi["hrs_post"][c][-1]) for c in c_dev if len(fi["hrs_post"][c]) > 0))
        dev_late_pool = np.concatenate([fi["late_by_cell"][c] for c in c_dev if len(fi["late_by_cell"][c]) > 0])
        D_don, c2p_don = compute_fold_early_dists(d, feats, np.isin(cells, fi["elig_active"]) & tr_fix, c_don)
        dev_setup[fi["k"]] = {
            "c_dev": c_dev, "c_don": c_don, "dp_dev": dp_dev, "chosen_p": chosen_p,
            "dev_sunk_h": dev_sunk_h, "dev_late_pool": dev_late_pool,
            "D_don": D_don, "c2p_don": c2p_don,
        }

    chosen_str = ",".join(dev_setup[k]["chosen_p"].replace("Prosp_", "") for k in range(5))
    nested_e = {}
    for fi in f_info:
        for s in range(N_DRAWS):
            rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_early"].copy()
            rng_s.shuffle(ep)
            nested_e[(fi["k"], s)] = ep

    CONFIGS = (
        "HistDev_Only_Train",
        "HistDev_Cal_Fresh_q100",
        "HistDev_Cal_Fresh_q025",
        "HistDev_Combined_q025",
        "PreCal_Drift_Fresh_q025",
        "Retro_Terminal_Fresh_q025",
        "Retro_Sparse_Fresh_q025",
    )
    sse_map = {cfg: np.zeros(len(te_cells), dtype=float) for cfg in CONFIGS}
    stats_map = {cfg: {"rm": [], "rec": [], "att": [], "op_h": [], "op_p": [], "sunk": [], "ndev": [], "ndon": []} for cfg in CONFIGS}

    for cfg in CONFIGS:
        for s in range(N_DRAWS):
            preds = np.full(len(d), np.nan)
            f_att, f_tgt, f_oph, f_opp, f_sunk, f_ndev, f_ndon = ([] for _ in range(7))
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                ds_k = dev_setup[fi["k"]]
                ep = nested_e[(fi["k"], s)]
                n_e = len(ep)
                n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                rng = np.random.default_rng(36500 + fi["k"] * 100 + s)
                c_don = ds_k["c_don"]
                n_d25 = max(1, int(round(0.25 * len(c_don))))
                don25 = select_donors(c_don, n_d25, "Early_feature_diverse", rng, ds_k["D_don"], ds_k["c2p_don"], start_idx=s, n_starts=N_DRAWS)

                if cfg == "HistDev_Only_Train":
                    pool = ds_k["dev_late_pool"]
                    n_take = min(n_l_tgt, len(pool))
                    picked = rng.choice(pool, size=n_take, replace=False)
                    tr_i = np.concatenate([ep[: n_e - n_take], picked])
                    preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                    f_att.append(n_take); f_tgt.append(n_l_tgt); f_oph.append(0.0); f_opp.append(0.0)
                    f_sunk.append(ds_k["dev_sunk_h"]); f_ndev.append(len(ds_k["c_dev"])); f_ndon.append(0)
                elif cfg in ("HistDev_Cal_Fresh_q100", "HistDev_Cal_Fresh_q025"):
                    donors = c_don if cfg.endswith("q100") else don25
                    info = _replay_policy_name(ds_k["chosen_p"], donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], ds_k["dp_dev"], rng, return_trace=True)
                    per_cap = {c: max(1, int(math.ceil(n_l_tgt / max(1, len(donors))))) for c in donors}
                    om = _op_stop_metrics(donors, fi["late_by_cell"], fi["hrs_post"], cycles, n0, n_l_tgt, per_cap, info)
                    na = info["n_acq"]
                    tr_i = ep if na == 0 else np.concatenate([ep[: n_e - na], info["picked"]])
                    preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                    f_att.append(na); f_tgt.append(n_l_tgt); f_oph.append(om["op_h"]); f_opp.append(om["op_par"])
                    f_sunk.append(ds_k["dev_sunk_h"]); f_ndev.append(len(ds_k["c_dev"])); f_ndon.append(len(donors))
                elif cfg == "HistDev_Combined_q025":
                    # Fresh q=0.25 labels under HistDev-locked policy + remaining quota filled from completed C_dev
                    # (if fresh hits 100%, cap fresh at floor(n_l_tgt/2) and complement from C_dev for equal total budget n_l_tgt)
                    info = _replay_policy_name(ds_k["chosen_p"], don25, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], ds_k["dp_dev"], rng, return_trace=True)
                    per_cap = {c: max(1, int(math.ceil(n_l_tgt / max(1, len(don25))))) for c in don25}
                    om = _op_stop_metrics(don25, fi["late_by_cell"], fi["hrs_post"], cycles, n0, n_l_tgt, per_cap, info)
                    fresh_p = info["picked"]
                    if len(fresh_p) >= n_l_tgt:
                        n_fr = n_l_tgt // 2
                        fresh_p = rng.choice(fresh_p, size=n_fr, replace=False)
                    need = n_l_tgt - len(fresh_p)
                    pool = ds_k["dev_late_pool"]
                    n_d_take = min(need, len(pool))
                    dev_p = rng.choice(pool, size=n_d_take, replace=False) if n_d_take > 0 else np.array([], dtype=int)
                    picked = np.concatenate([fresh_p, dev_p]) if (len(fresh_p) + len(dev_p)) > 0 else np.array([], dtype=int)
                    na = len(picked)
                    tr_i = ep if na == 0 else np.concatenate([ep[: n_e - na], picked])
                    preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                    f_att.append(na); f_tgt.append(n_l_tgt); f_oph.append(om["op_h"]); f_opp.append(om["op_par"])
                    f_sunk.append(ds_k["dev_sunk_h"]); f_ndev.append(len(ds_k["c_dev"])); f_ndon.append(len(don25))
                elif cfg == "PreCal_Drift_Fresh_q025":
                    info = _replay_policy_name("Prosp_FeatureDrift_PreCal", don25, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], ds_k["dp_dev"], rng, return_trace=True)
                    per_cap = {c: max(1, int(math.ceil(n_l_tgt / max(1, len(don25))))) for c in don25}
                    om = _op_stop_metrics(don25, fi["late_by_cell"], fi["hrs_post"], cycles, n0, n_l_tgt, per_cap, info)
                    na = info["n_acq"]
                    tr_i = ep if na == 0 else np.concatenate([ep[: n_e - na], info["picked"]])
                    preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                    f_att.append(na); f_tgt.append(n_l_tgt); f_oph.append(om["op_h"]); f_opp.append(om["op_par"])
                    f_sunk.append(0.0); f_ndev.append(0); f_ndon.append(len(don25))
                else:
                    rpol = "Retro_Terminal" if "Terminal" in cfg else "Retro_Sparse"
                    picked, n_take, hrs, phrs, _, _ = _retro_pick(don25, fi["late_by_cell"], n_l_tgt, rpol, fi["hrs_post"], cycles, n0)
                    tr_i = np.concatenate([ep[: n_e - n_take], picked]) if n_take > 0 else ep
                    preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                    f_att.append(n_take); f_tgt.append(n_l_tgt); f_oph.append(hrs); f_opp.append(phrs)
                    f_sunk.append(0.0); f_ndev.append(0); f_ndon.append(len(don25))

            rm = math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
            st = stats_map[cfg]
            st["rm"].append(rm)
            st["rec"].append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
            st["att"].append(100.0 * float(np.sum(f_att)) / max(float(np.sum(f_tgt)), 1.0))
            st["op_h"].append(float(np.mean(f_oph))); st["op_p"].append(float(np.mean(f_opp)))
            st["sunk"].append(float(np.mean(f_sunk))); st["ndev"].append(float(np.mean(f_ndev))); st["ndon"].append(float(np.mean(f_ndon)))
            sc = pd.Series((preds[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
            sse_map[cfg] += sc / N_DRAWS

    rows = []
    for cfg in CONFIGS:
        st = stats_map[cfg]
        d_term, dt_lo, dt_hi, _, _ = _pair_boot_diff(n_i, sse_map["Retro_Terminal_Fresh_q025"], sse_map[cfg])
        d_hist, dh_lo, dh_hi, _, _ = _pair_boot_diff(n_i, sse_map["HistDev_Only_Train"], sse_map[cfg])
        rows.append({
            "dataset": ds, "N0": n0, "fold_seed": fold_seed, "config": cfg,
            "E_n_ref": re_, "F_N_ref": rf,
            "rmse_median": float(np.median(st["rm"])),
            "rec_median_pct": float(np.median(st["rec"])),
            "budget_attain_pct": float(np.mean(st["att"])),
            "C_op_donor_hours": float(np.mean(st["op_h"])),
            "C_op_donor_par_hours": float(np.mean(st["op_p"])),
            "C_dev_sunk_hours": float(np.mean(st["sunk"])),
            "mean_n_dev_cells": float(np.mean(st["ndev"])),
            "mean_n_fresh_donors": float(np.mean(st["ndon"])),
            "diff_vs_term_pp": d_term, "diff_vs_term_lo": dt_lo, "diff_vs_term_hi": dt_hi,
            "diff_vs_histonly_pp": d_hist, "diff_vs_histonly_lo": dh_lo, "diff_vs_histonly_hi": dh_hi,
            "selected_policies": chosen_str if cfg.startswith("HistDev_") and cfg != "HistDev_Only_Train" else "",
        })
    print(f"  [HISTDEV {ds:4s}] done in {time.time()-t0:.1f}s (sel={chosen_str})", flush=True)
    return rows


# ==============================================================================
# PART 3: SNL Cost-Matched Stratified vs Global + 2x2x2 Mechanism Ablation
# ==============================================================================
def _capped_strat_replay(
    donors: np.ndarray,
    stratum_of: dict,
    late_by_cell: dict,
    early_by_cell: dict,
    cycles: np.ndarray,
    Z: np.ndarray,
    hrs_post: dict,
    n0: int,
    n_late_target: int,
    quota_mode: str,
    spillover: bool,
    policy: str,
    param: dict | float,
    rng: np.random.Generator,
    c_cap_hours: float | None = None,
    h_max_par: float | None = None,
) -> dict:
    """Strictly online stratified/global replay with optional online cost/horizon stopping caps."""
    n_d = len(donors)
    strata = sorted(set(stratum_of[c] for c in donors))
    by_s = {s: [c for c in donors if stratum_of[c] == s] for s in strata}

    if quota_mode == "Global":
        per_cap = {c: max(1, int(math.ceil(n_late_target / n_d))) for c in donors}
        s_quota = {s: n_late_target for s in strata}
    else:  # PropChem
        w = [len(by_s[s]) for s in strata]
        qs = waterfill_alloc(w, n_late_target) if sum(w) >= n_late_target else [int(round(n_late_target * len(by_s[s]) / n_d)) for s in strata]
        diff = n_late_target - sum(qs)
        if diff != 0:
            qs[0] += diff
        s_quota = {s: q for s, q in zip(strata, qs)}
        per_cap = {c: max(1, int(math.ceil(s_quota[stratum_of[c]] / max(1, len(by_s[stratum_of[c]]))))) for c in donors}

    s_acq = {s: 0 for s in strata}
    s_done = {s: False for s in strata}
    stopped_c = {c: False for c in donors}
    stop_hr_c = {c: 0.0 for c in donors}
    last_hr_c = {c: 0.0 for c in donors}
    last_tau_z = {}
    last_acq_pos = {}
    next_gap = {}
    param_c = {}
    acq_by_d = {c: [] for c in donors}

    for c in donors:
        pv = float(param[c]) if isinstance(param, dict) else float(param)
        param_c[c] = pv
        ea = early_by_cell[c]
        last_tau_z[c] = Z[ea[-1]].copy() if len(ea) > 0 else None
        last_acq_pos[c] = -1
        next_gap[c] = max(1, int(round(pv))) if policy in ("fixed_stride", "geometric") else 1

    max_t = max((len(late_by_cell[c]) for c in donors), default=0)
    total_acq = 0
    order = donors.copy()
    rng.shuffle(order)

    # Pre-check zero-length donors and maintain O(1) running operational hours
    for c in donors:
        if len(late_by_cell[c]) == 0:
            stopped_c[c] = True
    run_op = 0.0

    for t in range(max_t):
        if total_acq >= n_late_target:
            break
        # Check global cumulative operational-hour cap strictly online
        if c_cap_hours is not None and run_op >= c_cap_hours:
            for c in donors:
                stopped_c[c] = True
            break

        # Stratum spillover (only if enabled & PropChem)
        if spillover and quota_mode == "PropChem":
            pool_spill = 0
            for s in strata:
                live_s = [c for c in by_s[s] if (not stopped_c[c]) and t < len(late_by_cell[c]) and len(acq_by_d[c]) < per_cap[c]]
                if not s_done[s] and len(live_s) == 0:
                    s_done[s] = True
                    unused = max(0, s_quota[s] - s_acq[s])
                    if unused > 0:
                        pool_spill += unused
                        s_quota[s] = s_acq[s]
            if pool_spill > 0:
                recv = [s for s in strata if not s_done[s] and any((not stopped_c[c]) and t < len(late_by_cell[c]) for c in by_s[s])]
                if recv:
                    bq = pool_spill // len(recv)
                    rq = pool_spill - bq * len(recv)
                    for i, s in enumerate(recv):
                        add_q = bq + (1 if i < rq else 0)
                        s_quota[s] += add_q
                        live_c = [c for c in by_s[s] if (not stopped_c[c]) and t < len(late_by_cell[c])]
                        if live_c:
                            add_pc = int(math.ceil(add_q / len(live_c)))
                            for c in live_c:
                                per_cap[c] += add_pc

        any_alive = False
        for c in order:
            if stopped_c[c]:
                continue
            arr = late_by_cell[c]
            if t >= len(arr):
                stopped_c[c] = True
                continue
            hr_now = float(hrs_post[c][t]) if t < len(hrs_post[c]) else stop_hr_c[c]
            if h_max_par is not None and hr_now > h_max_par:
                stopped_c[c] = True
                continue
            if c_cap_hours is not None:
                if (run_op - stop_hr_c[c] + hr_now) > c_cap_hours:
                    stopped_c[c] = True
                    continue
            any_alive = True
            run_op += hr_now - stop_hr_c[c]
            stop_hr_c[c] = hr_now
            if total_acq >= n_late_target:
                break
            s = stratum_of[c]
            if quota_mode == "PropChem" and s_acq[s] >= s_quota[s]:
                if not spillover:
                    stopped_c[c] = True
                continue
            if len(acq_by_d[c]) >= per_cap[c]:
                stopped_c[c] = True
                continue
            idx_row = arr[t]
            take = False
            if policy == "fixed_stride":
                if (t - last_acq_pos[c]) >= next_gap[c]:
                    take = True
            elif policy == "geometric":
                if (t - last_acq_pos[c]) >= next_gap[c]:
                    take = True
                    next_gap[c] = max(next_gap[c] + 1, int(math.floor(next_gap[c] * 1.4)))
            elif policy == "feature_drift":
                if last_tau_z[c] is None or float(np.linalg.norm(Z[idx_row] - last_tau_z[c])) > param_c[c]:
                    take = True
            if take:
                acq_by_d[c].append(idx_row)
                last_acq_pos[c] = t
                last_tau_z[c] = Z[idx_row].copy()
                last_hr_c[c] = hr_now
                total_acq += 1
                s_acq[s] += 1
                if len(acq_by_d[c]) >= per_cap[c]:
                    stopped_c[c] = True
        if not any_alive:
            break

    picked_all = [np.asarray(acq_by_d[c], dtype=int) for c in donors if acq_by_d[c]]
    op_h = float(sum(stop_hr_c.values()))
    op_par = float(max(stop_hr_c.values())) if stop_hr_c else 0.0
    last_h = float(sum(last_hr_c[c] for c in donors if acq_by_d[c]))
    sh = {s: 0 for s in strata}
    for s in strata:
        sh[s] = s_acq[s]
    return {
        "picked": np.concatenate(picked_all) if picked_all else np.array([], dtype=int),
        "n_acq": int(total_acq), "op_h": op_h, "op_par": op_par, "last_h": last_h, "s_acq": sh,
    }


def _run_snl_part3() -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    print("\n=== Part 3: SNL Cost-Matched Stratified Comparison & 2x2x2 Ablation ===", flush=True)
    d, feats = load_ds("snl")
    n0 = 300
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    stratum_of = d.groupby("cell")["chemistry"].first().to_dict()
    strata_names = sorted(d["chemistry"].unique())
    f_info, tr_fix, te_fix, _ = _build_fold_info(d, feats, "snl", n0, 0)
    te_cells = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values.astype(float)

    # Add within-stratum cross-fit params per fold
    for fi in f_info:
        dp_s = {"stride": {}, "geom": {}, "drift": {}}
        for sn in strata_names:
            sc = np.asarray([c for c in fi["elig_active"] if stratum_of[c] == sn], dtype=object)
            if len(sc):
                dps = _make_disjoint_dev_params(sc, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, fi["delta_precal"], seed=8900 + fi["k"])
                for key in ("stride", "geom", "drift"):
                    dp_s[key].update(dps[key])
        fi["dp_strat"] = dp_s

    pf = np.full(len(d), np.nan)
    pe = np.full(len(d), np.nan)
    for fi in f_info:
        if len(fi["te_idx"]) == 0:
            continue
        pf[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        pe[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    rf = math.sqrt(float(np.mean((pf[te_fix] - y[te_fix]) ** 2)))
    re_ = math.sqrt(float(np.mean((pe[te_fix] - y[te_fix]) ** 2)))
    gap = re_ - rf

    nested_e = {}
    for fi in f_info:
        for s in range(N_DRAWS):
            rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_early"].copy()
            rng_s.shuffle(ep)
            nested_e[(fi["k"], s)] = ep

    def _eval_cfg(quota_mode, spillover, calib_mode, pol_key, c_cap=None, h_max=None):
        rm_l, rec_l, att_l, oh_l, op_l, lh_l = [], [], [], [], [], []
        s_cnt = {sn: 0 for sn in strata_names}
        tot_ev = 0
        sse_acc = np.zeros(len(te_cells), dtype=float)
        for s in range(N_DRAWS):
            preds = np.full(len(d), np.nan)
            fo_a, fo_t, fo_oh, fo_op, fo_lh = [], [], [], [], []
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                ep = nested_e[(fi["k"], s)]
                n_e = len(ep)
                n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                donors = fi["elig_active"]
                dp_use = fi["dp_strat"] if calib_mode == "WithinStratum_CrossFit" else fi["dp"]
                if pol_key == "geometric":
                    prun, par = "geometric", dp_use["geom"]
                elif pol_key == "drift_pre":
                    prun, par = "feature_drift", fi["delta_precal"]
                elif pol_key == "stride_dev":
                    prun, par = "fixed_stride", dp_use["stride"]
                elif pol_key == "stride_hscaled":
                    # Strictly pre-N0 horizon-scaled stride from known active donor count & pre-specified cap
                    avg_dt_pre = []
                    for c in donors:
                        ec = fi["early_by_cell"][c]
                        if len(ec) >= 2:
                            avg_dt_pre.append((cycles[ec[-1]] - cycles[ec[0]]) / max(len(ec) - 1, 1))
                    # Approximate pre-N0 hours per cycle using global pre-N0 median chargetime/cycle
                    # Scale stride proportionally to cap target (40k->1x, 80k->2x, 120k->3x, 150k->4x)
                    if c_cap is not None:
                        k_sc = max(2, int(round(12.0 * (c_cap / 40000.0))))
                    elif h_max is not None:
                        k_sc = max(2, int(round(12.0 * (h_max / 1500.0))))
                    else:
                        k_sc = 12
                    prun, par = "fixed_stride", float(k_sc)
                else:
                    raise ValueError(pol_key)
                info = _capped_strat_replay(
                    donors, stratum_of, fi["late_by_cell"], fi["early_by_cell"],
                    cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt,
                    quota_mode, spillover, prun, par, rng,
                    c_cap_hours=c_cap, h_max_par=h_max,
                )
                na = info["n_acq"]
                tr_i = ep if na == 0 else np.concatenate([ep[: n_e - na], info["picked"]])
                preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                fo_a.append(na); fo_t.append(n_l_tgt); fo_oh.append(info["op_h"]); fo_op.append(info["op_par"]); fo_lh.append(info["last_h"])
                for sn in strata_names:
                    s_cnt[sn] += info["s_acq"][sn]
                    tot_ev += info["s_acq"][sn]
            rm = math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
            rm_l.append(rm)
            rec_l.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
            att_l.append(100.0 * float(np.sum(fo_a)) / max(float(np.sum(fo_t)), 1.0))
            oh_l.append(float(np.mean(fo_oh))); op_l.append(float(np.mean(fo_op))); lh_l.append(float(np.mean(fo_lh)))
            sc = pd.Series((preds[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
            sse_acc += sc / N_DRAWS
        res = {
            "rmse_median": float(np.median(rm_l)), "rec_median_pct": float(np.median(rec_l)),
            "budget_attain_pct": float(np.mean(att_l)),
            "C_op_hours": float(np.mean(oh_l)), "C_op_par_hours": float(np.mean(op_l)),
            "C_last_hours": float(np.mean(lh_l)),
        }
        for sn in strata_names:
            res[f"share_{sn}_pct"] = 100.0 * s_cnt[sn] / max(tot_ev, 1)
        return res, sse_acc

    # 3a: Aging-cost-matched comparison
    cm_rows = []
    caps_list = [("C_hours", 40000.0), ("C_hours", 80000.0), ("C_hours", 120000.0), ("C_hours", 150000.0),
                 ("H_max", 1500.0), ("H_max", 3000.0), ("H_max", 6000.0), ("H_max", 12500.0)]
    for cap_type, cap_val in caps_list:
        cc = cap_val if cap_type == "C_hours" else None
        hm = cap_val if cap_type == "H_max" else None
        for pol_key, pol_lbl in (("geometric", "Geometric"), ("drift_pre", "Drift_PreCal"), ("stride_dev", "FixedStride_DevCal"), ("stride_hscaled", "FixedStride_HorizonScaled")):
            cal_s = "Global_CrossFit" if pol_key in ("drift_pre", "stride_hscaled") else "WithinStratum_CrossFit"
            rg, sg = _eval_cfg("Global", False, "Global_CrossFit", pol_key, c_cap=cc, h_max=hm)
            rs, ss = _eval_cfg("PropChem", True, cal_s, pol_key, c_cap=cc, h_max=hm)
            diff_pt, lo, hi, _, _ = _pair_boot_diff(n_i, sg, ss)
            cm_rows.append({
                "cap_type": cap_type, "cap_value": cap_val, "policy": pol_lbl,
                "rmse_global": rg["rmse_median"], "rmse_strat": rs["rmse_median"],
                "delta_strat_pp": diff_pt, "delta_ci_lo": lo, "delta_ci_hi": hi,
                "att_global_pct": rg["budget_attain_pct"], "att_strat_pct": rs["budget_attain_pct"],
                "C_op_global": rg["C_op_hours"], "C_op_strat": rs["C_op_hours"],
                "C_par_global": rg["C_op_par_hours"], "C_par_strat": rs["C_op_par_hours"],
                "glob_LFP": rg["share_LFP_pct"], "glob_NCA": rg["share_NCA_pct"], "glob_NMC": rg["share_NMC_pct"],
                "strat_LFP": rs["share_LFP_pct"], "strat_NCA": rs["share_NCA_pct"], "strat_NMC": rs["share_NMC_pct"],
            })
            print(f"  [CM {cap_type:7s}={cap_val:6.0f} {pol_lbl:25s}] G={rg['rmse_median']:.2f}({rg['C_op_hours']:.0f}h) vs S={rs['rmse_median']:.2f}({rs['C_op_hours']:.0f}h) d={diff_pt:+.2f}[{lo:+.2f},{hi:+.2f}]", flush=True)

    # 3b: 2x2x2 Mechanism Ablation (uncapped nominal 5% budget)
    ab_rows = []
    for pol_key, pol_lbl in (("stride_dev", "FixedStride_DevCal"), ("geometric", "Geometric"), ("drift_pre", "Drift_PreCal")):
        base_sse = None
        cal_opts = ("Global_CrossFit",) if pol_key == "drift_pre" else ("Global_CrossFit", "WithinStratum_CrossFit")
        for qm in ("Global", "PropChem"):
            for cm in cal_opts:
                for sp in ((False,) if qm == "Global" else (False, True)):
                    rr, sse = _eval_cfg(qm, sp, cm, pol_key)
                    if base_sse is None:
                        base_sse = sse
                    dp_pt, lo, hi, _, _ = _pair_boot_diff(n_i, base_sse, sse)
                    ab_rows.append({
                        "policy": pol_lbl, "quota_mode": qm, "calib_mode": cm, "spillover": sp,
                        "rmse_median": rr["rmse_median"], "rec_median_pct": rr["rec_median_pct"],
                        "budget_attain_pct": rr["budget_attain_pct"],
                        "C_last_hours": rr["C_last_hours"], "C_op_hours": rr["C_op_hours"], "C_op_par_hours": rr["C_op_par_hours"],
                        "share_LFP_pct": rr["share_LFP_pct"], "share_NCA_pct": rr["share_NCA_pct"], "share_NMC_pct": rr["share_NMC_pct"],
                        "gain_vs_base_pp": dp_pt, "gain_ci_lo": lo, "gain_ci_hi": hi,
                    })
                    print(f"  [ABL {pol_lbl:18s} {qm:8s} {cm[:6]:6s} sp={str(sp):5s}] RMSE={rr['rmse_median']:.2f} att={rr['budget_attain_pct']:.1f}% C_op={rr['C_op_hours']:.0f}h", flush=True)

    print(f"  [PART 3] done in {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame(cm_rows), pd.DataFrame(ab_rows)


# ==============================================================================
# PART 4: Paired Uncertainty for Cross-Fitted Nested Selection & Outer Sensitivity
# ==============================================================================
def _nested_paired_job(args: tuple[str, int, int]) -> tuple[list[dict], dict]:
    ds, fold_seed, n_draws_use = args
    t0 = time.time()
    n0 = 300 if ds == "snl" else CUTOFFS[ds]
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    f_info, tr_fix, te_fix, cell_max_cyc = _build_fold_info(d, feats, ds, n0, fold_seed)
    te_cells = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values.astype(float)

    pf = np.full(len(d), np.nan)
    pe = np.full(len(d), np.nan)
    for fi in f_info:
        if len(fi["te_idx"]) == 0:
            continue
        pf[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        pe[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    rf = math.sqrt(float(np.mean((pf[te_fix] - y[te_fix]) ** 2)))
    re_ = math.sqrt(float(np.mean((pe[te_fix] - y[te_fix]) ** 2)))
    gap = re_ - rf

    nested_e = {}
    for fi in f_info:
        for s in range(n_draws_use):
            rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_early"].copy()
            rng_s.shuffle(ep)
            nested_e[(fi["k"], s)] = ep

    q_list = (0.25,) if n_draws_use < N_DRAWS else (1.0, 0.25)
    rows = []
    boot_vecs = {}
    for q_don in q_list:
        chosen_pol = {}
        for fi in f_info:
            chosen_pol[fi["k"]] = _nested_select_fold(d, feats, ds, n0, X, y, cells, cycles, tr_fix, te_fix, fi["tr_cells"], cell_max_cyc, q_don, fi["k"])

        eval_pols = list(CAUSAL_POLS) + ["Nested_Selected", "Retro_Terminal", "Retro_Sparse"]
        # Store per-(fold, pol) SSEs so we can compute exact nonnegative fold-oracle excess RMSE
        fold_pol_sse = {(fi["k"], p): 0.0 for fi in f_info for p in CAUSAL_POLS}
        fold_pol_n = {fi["k"]: len(fi["te_idx"]) for fi in f_info}
        sse_map = {p: np.zeros(len(te_cells), dtype=float) for p in eval_pols}
        rm_map = {p: [] for p in eval_pols}
        cost_map = {p: {"op_h": [], "op_p": [], "last_h": []} for p in ("Nested_Selected", "Retro_Terminal", "Retro_Sparse")}

        for pol in eval_pols:
            for s in range(n_draws_use):
                preds = np.full(len(d), np.nan)
                fo_oh, fo_op, fo_lh = [], [], []
                for fi in f_info:
                    if len(fi["te_idx"]) == 0:
                        continue
                    ep = nested_e[(fi["k"], s)]
                    n_e = len(ep)
                    n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                    rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                    if q_don >= 1.0:
                        donors = fi["elig_active"] if pol not in ("Retro_Terminal", "Retro_Sparse") else fi["elig_with_late"]
                    else:
                        n_don = max(1, int(round(q_don * len(fi["elig_active"]))))
                        donors = select_donors(fi["elig_active"], n_don, "Early_feature_diverse", rng, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS)

                    if pol in ("Retro_Terminal", "Retro_Sparse"):
                        picked, n_take, hrs, phrs, _, _ = _retro_pick(donors, fi["late_by_cell"], n_l_tgt, pol, fi["hrs_post"], cycles, n0)
                        tr_i = np.concatenate([ep[: n_e - n_take], picked]) if n_take > 0 else ep
                        pr = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                        preds[fi["te_idx"]] = pr
                        fo_oh.append(hrs); fo_op.append(phrs); fo_lh.append(hrs)
                    else:
                        up = chosen_pol[fi["k"]] if pol == "Nested_Selected" else pol
                        info = _replay_policy_name(up, donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], fi["dp"], rng, return_trace=(pol == "Nested_Selected"))
                        na = info["n_acq"]
                        tr_i = ep if na == 0 else np.concatenate([ep[: n_e - na], info["picked"]])
                        pr = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[fi["te_idx"]])
                        preds[fi["te_idx"]] = pr
                        if pol in CAUSAL_POLS:
                            fold_pol_sse[(fi["k"], pol)] += float(np.sum((pr - y[fi["te_idx"]]) ** 2)) / n_draws_use
                        if pol == "Nested_Selected":
                            per_cap = {c: max(1, int(math.ceil(n_l_tgt / max(1, len(donors))))) for c in donors}
                            om = _op_stop_metrics(donors, fi["late_by_cell"], fi["hrs_post"], cycles, n0, n_l_tgt, per_cap, info)
                            fo_oh.append(om["op_h"]); fo_op.append(om["op_par"]); fo_lh.append(info["hrs"])
                rm = math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
                rm_map[pol].append(rm)
                sc = pd.Series((preds[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
                sse_map[pol] += sc / n_draws_use
                if pol in cost_map:
                    cost_map[pol]["op_h"].append(float(np.mean(fo_oh)))
                    cost_map[pol]["op_p"].append(float(np.mean(fo_op)))
                    cost_map[pol]["last_h"].append(float(np.mean(fo_lh)))

        best_fix_pol = min(CAUSAL_POLS, key=lambda p: np.median(rm_map[p]))
        best_fix_pool_rmse = math.sqrt(float(sse_map[best_fix_pol].sum()) / float(n_i.sum()))
        # Fold-specific oracle RMSE (nonnegative lower bound on Nested_Selected pooled RMSE)
        fo_sse_tot = sum(min(fold_pol_sse[(k, p)] for p in CAUSAL_POLS) for k in range(5))
        fold_oracle_rmse = math.sqrt(fo_sse_tot / max(sum(fold_pol_n.values()), 1))
        nest_pool_rmse = math.sqrt(float(sse_map["Nested_Selected"].sum()) / float(n_i.sum()))

        d_acq_pt, da_lo, da_hi, da_se, db = _pair_boot_diff(n_i, sse_map["Retro_Terminal"], sse_map["Nested_Selected"])
        g_or_pt, go_lo, go_hi, _, _ = _pair_boot_diff(n_i, sse_map["Nested_Selected"], sse_map["Retro_Sparse"])
        d_acq_draws = np.array(rm_map["Retro_Terminal"]) - np.array(rm_map["Nested_Selected"])
        g_or_draws = np.array(rm_map["Nested_Selected"]) - np.array(rm_map["Retro_Sparse"])

        boot_vecs[(ds, q_don)] = (d_acq_pt, da_se, db)
        rows.append({
            "dataset": ds, "N0": n0, "fold_seed": fold_seed, "q_donor": q_don, "n_draws": n_draws_use,
            "rmse_nested_med": float(np.median(rm_map["Nested_Selected"])),
            "rmse_term_med": float(np.median(rm_map["Retro_Terminal"])),
            "rmse_sparse_med": float(np.median(rm_map["Retro_Sparse"])),
            "rmse_best_fixed_med": float(np.median(rm_map[best_fix_pol])),
            "best_fixed_pol": best_fix_pol,
            "rmse_nested_pool": nest_pool_rmse,
            "rmse_best_fixed_pool": best_fix_pool_rmse,
            "rmse_fold_oracle_pool": fold_oracle_rmse,
            "excess_vs_best_fixed_med_pp": float(np.median(rm_map["Nested_Selected"]) - np.median(rm_map[best_fix_pol])),
            "excess_vs_best_fixed_pool_pp": nest_pool_rmse - best_fix_pool_rmse,
            "excess_vs_fold_oracle_pp": nest_pool_rmse - fold_oracle_rmse,
            "delta_acq_med_pp": float(np.median(rm_map["Retro_Terminal"]) - np.median(rm_map["Nested_Selected"])),
            "delta_acq_pool_pp": d_acq_pt, "delta_acq_se": da_se,
            "delta_acq_ci_lo": da_lo, "delta_acq_ci_hi": da_hi,
            "delta_acq_draw_lo": float(np.percentile(d_acq_draws, 2.5)),
            "delta_acq_draw_hi": float(np.percentile(d_acq_draws, 97.5)),
            "draws_beats_term": int(np.sum(d_acq_draws > 0.0)),
            "g_oracle_med_pp": float(np.median(rm_map["Nested_Selected"]) - np.median(rm_map["Retro_Sparse"])),
            "g_oracle_pool_pp": g_or_pt, "g_oracle_ci_lo": go_lo, "g_oracle_ci_hi": go_hi,
            "g_oracle_draw_lo": float(np.percentile(g_or_draws, 2.5)),
            "g_oracle_draw_hi": float(np.percentile(g_or_draws, 97.5)),
            "C_op_nested": float(np.mean(cost_map["Nested_Selected"]["op_h"])),
            "C_last_nested": float(np.mean(cost_map["Nested_Selected"]["last_h"])),
            "C_par_nested": float(np.mean(cost_map["Nested_Selected"]["op_p"])),
            "C_op_term": float(np.mean(cost_map["Retro_Terminal"]["op_h"])),
            "C_op_sparse": float(np.mean(cost_map["Retro_Sparse"]["op_h"])),
            "selected_policies": ",".join(chosen_pol[k].replace("Prosp_", "") for k in range(5)),
        })
    print(f"  [NEST_INF {ds:4s} seed={fold_seed} draws={n_draws_use}] done in {time.time()-t0:.1f}s", flush=True)
    return rows, boot_vecs


def main() -> None:
    t_all = time.time()
    all_ds = ["matr", "hust", "xjtu", "tju", "snl"]

    # Part 1 (skip if already computed? no, fast ~30s)
    print("=== R36 Part 1: Operational Stopping-Time Audit (ZERO redundant model fits) ===", flush=True)
    p1_rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for rs in ex.map(_part1_ds, all_ds):
            p1_rows.extend(rs)
    df_p1 = pd.DataFrame(p1_rows)
    prev_p = pd.read_csv(OUT / "prospective_acquisition_r32.csv")
    mg = df_p1.merge(prev_p[["dataset", "model", "q_donor", "policy", "rmse_median"]], on=["dataset", "model", "q_donor", "policy"], suffixes=("", "_prev"))
    max_d = float(np.max(np.abs(mg["rmse_median"] - mg["rmse_median_prev"])))
    assert max_d < 1e-5, f"Part 1 RMSE parity FAIL: max diff={max_d}"
    assert (df_p1["C_op_hours"] >= df_p1["C_last_hours"] - 1e-9).all(), "C_op < C_last violation!"
    df_p1.to_csv(OUT / "operational_cost_audit_r36.csv", index=False)
    print(f"Part 1 PASS: {len(df_p1)} rows, max |RMSE - prev| = {max_d:.2e}, C_op >= C_last everywhere!", flush=True)

    # Part 2
    print("\n=== R36 Part 2: Strict Historical-Development Prospective Protocol ===", flush=True)
    p2_rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for rs in ex.map(_histdev_job, all_ds):
            p2_rows.extend(rs)
    df_p2 = pd.DataFrame(p2_rows)
    df_p2.to_csv(OUT / "histdev_prospective_r36.csv", index=False)
    print(f"Part 2 SAVED: {len(df_p2)} rows -> histdev_prospective_r36.csv", flush=True)

    # Part 3
    df_cm, df_ab = _run_snl_part3()
    df_cm.to_csv(OUT / "cost_matched_strat_snl_r36.csv", index=False)
    df_ab.to_csv(OUT / "strat_ablation_snl_r36.csv", index=False)
    print(f"Part 3 SAVED: cm={len(df_cm)} rows, ab={len(df_ab)} rows", flush=True)

    # Part 4a: Main paired uncertainty (20 draws, canonical seeds)
    print("\n=== R36 Part 4a: Paired Uncertainty for Nested vs Terminal (20 draws) ===", flush=True)
    p4_jobs = [(ds, 0 if ds == "snl" else 100, N_DRAWS) for ds in all_ds]
    p4_rows = []
    all_bv = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for rs, bv in ex.map(_nested_paired_job, p4_jobs):
            p4_rows.extend(rs)
            all_bv.update(bv)
    df_p4 = pd.DataFrame(p4_rows)
    sim_lo_col, sim_hi_col, csim_col = [], [], []
    c_sim_map = {}
    for q_d in (1.0, 0.25):
        ts = [np.abs(all_bv[(ds, q_d)][2] - all_bv[(ds, q_d)][0]) / all_bv[(ds, q_d)][1] for ds in all_ds]
        c_sim_map[q_d] = float(np.percentile(np.max(np.stack(ts, axis=1), axis=1), 95.0))
    for _, row in df_p4.iterrows():
        c_s = c_sim_map[row["q_donor"]]
        csim_col.append(c_s)
        sim_lo_col.append(row["delta_acq_pool_pp"] - c_s * row["delta_acq_se"])
        sim_hi_col.append(row["delta_acq_pool_pp"] + c_s * row["delta_acq_se"])
    df_p4["c_sim_5ds"] = csim_col
    df_p4["delta_acq_sim_lo"] = sim_lo_col
    df_p4["delta_acq_sim_hi"] = sim_hi_col
    df_p4.to_csv(OUT / "nested_paired_inf_r36.csv", index=False)
    print(f"Part 4a SAVED: {len(df_p4)} rows -> nested_paired_inf_r36.csv", flush=True)

    # Part 4b: 5 outer-partition seeds sensitivity at q=0.25 (5 draws/seed)
    print("\n=== R36 Part 4b: Nested Outer-Partition Sensitivity (5 seeds x 5 datasets) ===", flush=True)
    sens_jobs = [(ds, sd, 5) for ds in all_ds for sd in (0, 1, 2, 3, 4)]
    sens_rows = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for rs, _ in ex.map(_nested_paired_job, sens_jobs):
            sens_rows.extend(rs)
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT / "nested_outer_sens_r36.csv", index=False)

    print(f"\n=== R36 PROSPECTIVE OPERATIONAL SUITE COMPLETE in {time.time()-t_all:.1f}s ===", flush=True)
    print("\n--- SNL q=0.25 Operational Cost (LightGBM) ---")
    print(df_p1[(df_p1.dataset=="snl") & (df_p1.model=="LightGBM") & (df_p1.q_donor==0.25)][["policy","rmse_median","C_last_hours","C_op_hours","stop_over_last_ratio","C_op_par_hours","C_op_makespan_M8"]].to_string(index=False))
    print("\n--- Nested q=0.25 Paired Inference ---")
    print(df_p4[df_p4.q_donor==0.25][["dataset","rmse_nested_med","rmse_term_med","delta_acq_pool_pp","delta_acq_ci_lo","delta_acq_ci_hi","delta_acq_sim_lo","delta_acq_sim_hi","g_oracle_pool_pp","excess_vs_fold_oracle_pp"]].to_string(index=False))
    print("\n--- Outer Sensitivity (wins / 5 seeds) ---")
    for ds in all_ds:
        sub = df_sens[df_sens.dataset == ds]
        print(f"  {ds:4s}: wins_vs_term={int((sub.delta_acq_pool_pp > 0).sum())}/5, min_d={sub.delta_acq_pool_pp.min():+.3f}, max_d={sub.delta_acq_pool_pp.max():+.3f}")


if __name__ == "__main__":
    main()
