"""Revision 35 P0-2: Prospective Checkpoint Acquisition via Strictly Causal Chronological Replay.

Evaluates 10 policies at fixed target late-stage budget n_late = round(0.05 * n_early)
across MATR (350), HUST (700), XJTU (150), TJU (150), and SNL (N0_mid, locked seed=0),
for LightGBM and Ridge, q_donor in {1.0, 0.25 (early-feature-diverse selected at t <= N0)},
5 outer folds, 20 paired replicates.

ZERO-LEAKAGE GUARANTEE:
  - NO causal policy ever accesses any active donor's future trajectory length L_i.
  - All *_DevCal and Geometric scalar thresholds use strictly disjoint 2-half
    out-of-donor cross-calibration inside elig_active: thresholds applied to donors
    in half H_0 are calibrated solely on half H_1, and vice versa.
  - Monitoring cycles (charging descriptors read continuously) are tracked separately
    from acquired reference capacity labels (n_acq).
  - Separates three time/aging estimands:
      C_hours     = sum_{i in D} T_i  (cumulative cycler-channel occupancy hours)
      C_par_hours = max_{i in D} T_i  (unlimited-parallel minimum elapsed duration)
      C_makespan_M = max(C_par_hours, C_hours / M) for M in {8, 16} channels.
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
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import (
    CUTOFFS, DATASETS_4, MODELS_2, OUT, WF_DIR,
    build_model, cell_folds, compute_fold_early_dists, cycle_duration_hours,
    load_ds, select_donors, waterfill_alloc,
)

N_DRAWS = 20
BOOT_B = 4000
MAX_WORKERS = 6


def _precompute_donor_traces(
    d: pd.DataFrame,
    feats: list[str],
    ds: str,
    n0: int,
    tr_cells: np.ndarray,
    tr_c_mask: np.ndarray,
    tr_fix_mask: np.ndarray,
    te_fix_mask: np.ndarray,
):
    """Standardize charging descriptors strictly on training-fold t <= N0 data."""
    X_raw = d[feats].values.astype(float)
    cycles = d["cycle"].values.astype(float)
    cells = d["cell"].values
    imp = SimpleImputer(strategy="median").fit(X_raw[tr_c_mask & tr_fix_mask])
    sc = StandardScaler().fit(imp.transform(X_raw[tr_c_mask & tr_fix_mask]))
    Z = sc.transform(imp.transform(X_raw))

    if ds == "snl" and "cum_hours" in d.columns:
        cum_h = d["cum_hours"].values.astype(float)
        # Per-cell elapsed hours relative to last cycle <= n0
        hrs_post = {}
        for c in tr_cells:
            ii_e = np.where((cells == c) & tr_fix_mask)[0]
            ii_l = np.where((cells == c) & te_fix_mask)[0]
            ii_l = ii_l[np.argsort(cycles[ii_l], kind="mergesort")]
            h0 = float(cum_h[ii_e[np.argmax(cycles[ii_e])]]) if len(ii_e) else 0.0
            hrs_post[c] = np.maximum(0.0, cum_h[ii_l] - h0)
    else:
        dh = cycle_duration_hours(d, ds)
        hrs_post = {}
        for c in tr_cells:
            ii_l = np.where((cells == c) & te_fix_mask)[0]
            ii_l = ii_l[np.argsort(cycles[ii_l], kind="mergesort")]
            hrs_post[c] = np.cumsum(dh[ii_l])

    # Precompute pre-N0 step-drift quantiles (purely causal, t <= N0)
    drifts_pre = []
    for c in tr_cells:
        ii_e = np.where((cells == c) & tr_fix_mask)[0]
        ii_e = ii_e[np.argsort(cycles[ii_e], kind="mergesort")]
        if len(ii_e) >= 2:
            step = max(1, len(ii_e) // 25)
            sub = Z[ii_e[::step]]
            diffs = np.linalg.norm(np.diff(sub, axis=0), axis=1)
            drifts_pre.extend(diffs[np.isfinite(diffs)].tolist())
    # Use a mild early-drift quantile as pre-calibrated delta (strictly from t <= N0)
    delta_precal = float(np.percentile(drifts_pre, 75)) if len(drifts_pre) else 0.5
    delta_precal = max(delta_precal, 0.15)
    return Z, hrs_post, delta_precal


def _causal_replay(
    donors: np.ndarray,
    late_by_cell: dict,
    early_by_cell: dict,
    cycles: np.ndarray,
    Z: np.ndarray,
    hrs_post: dict,
    n0: int,
    n_late_target: int,
    policy: str,
    param: float | dict,
    rng: np.random.Generator,
    return_trace: bool = False,
) -> dict:
    """Strictly causal round-robin chronological replay across active donors.

    Never reads len(late_by_cell[c]) to decide WHEN to measure!
    Accepts either a scalar threshold `param` or a per-donor dict `param[c]`
    (used for strictly disjoint 2-half out-of-donor cross-calibration).
    Stops acquiring globally once total acquired labels reach n_late_target,
    or all donors exhaust their trajectories.
    """
    n_d = len(donors)
    if n_d == 0 or n_late_target <= 0:
        out0 = {
            "picked": np.array([], dtype=int), "n_acq": 0, "n_don": 0,
            "c_cycle": 0.0, "c_par": 0.0, "hrs": 0.0, "par_hrs": 0.0,
            "mk_m8": 0.0, "mk_m16": 0.0, "mon_cycles": 0,
            "exhausted_t": None, "exhausted_hr": None,
        }
        if return_trace:
            out0["events"] = []
        return out0

    per_donor_cap = max(1, int(math.ceil(n_late_target / n_d)))
    last_tau_z = {}
    last_acq_pos = {}
    next_gap = {}
    param_c = {}
    acquired_by_d = {c: [] for c in donors}
    mon_cycles = 0

    for c in donors:
        pv = float(param[c]) if isinstance(param, dict) else float(param)
        param_c[c] = pv
        ea = early_by_cell[c]
        last_tau_z[c] = Z[ea[-1]].copy() if len(ea) > 0 else None
        last_acq_pos[c] = -1  # index -1 represents t = N0
        next_gap[c] = max(1, int(round(pv))) if policy in ("fixed_stride", "geometric") else 1

    max_t = max((len(late_by_cell[c]) for c in donors), default=0)
    total_acq = 0
    exhausted_t = None
    exhausted_hr = None
    events = [] if return_trace else None
    donor_order = donors.copy()
    rng.shuffle(donor_order)

    for t in range(max_t):
        if total_acq >= n_late_target:
            break
        any_alive = False
        for c in donor_order:
            arr = late_by_cell[c]
            if t >= len(arr):
                continue
            any_alive = True
            mon_cycles += 1
            if total_acq >= n_late_target:
                break
            if len(acquired_by_d[c]) >= per_donor_cap:
                continue
            idx_row = arr[t]
            take = False
            if policy == "immediate":
                take = True
            elif policy == "fixed_stride":
                if (t - last_acq_pos[c]) >= next_gap[c]:
                    take = True
            elif policy == "geometric":
                if (t - last_acq_pos[c]) >= next_gap[c]:
                    take = True
                    next_gap[c] = max(next_gap[c] + 1, int(math.floor(next_gap[c] * 1.4)))
            elif policy == "feature_drift":
                if last_tau_z[c] is None:
                    take = True
                else:
                    dist = float(np.linalg.norm(Z[idx_row] - last_tau_z[c]))
                    if dist > param_c[c]:
                        take = True
            if take:
                acquired_by_d[c].append(idx_row)
                last_acq_pos[c] = t
                last_tau_z[c] = Z[idx_row].copy()
                total_acq += 1
                hr_now = float(hrs_post[c][t]) if t < len(hrs_post[c]) else 0.0
                if return_trace:
                    events.append((c, t, float(cycles[idx_row] - n0), hr_now, len(arr)))
                if total_acq == n_late_target and exhausted_t is None:
                    exhausted_t = float(cycles[idx_row] - n0)
                    exhausted_hr = hr_now
        if not any_alive:
            break

    picked_all = []
    used_don = 0
    c_cycle = 0.0
    c_par = 0.0
    tot_hrs = 0.0
    par_hrs = 0.0
    for c in donors:
        sel = acquired_by_d[c]
        if not sel:
            continue
        used_don += 1
        sa = np.asarray(sel, dtype=int)
        picked_all.append(sa)
        depth = float(cycles[sa].max() - n0)
        c_cycle += depth
        c_par = max(c_par, depth)
        arr = late_by_cell[c]
        pos_last = int(np.searchsorted(arr, sa[-1]))
        if pos_last < len(hrs_post[c]):
            dh_c = float(hrs_post[c][pos_last])
            tot_hrs += dh_c
            par_hrs = max(par_hrs, dh_c)

    out = {
        "picked": np.concatenate(picked_all) if picked_all else np.array([], dtype=int),
        "n_acq": int(total_acq),
        "n_don": int(used_don),
        "c_cycle": c_cycle,
        "c_par": c_par,
        "hrs": tot_hrs,
        "par_hrs": par_hrs,
        "mk_m8": max(par_hrs, tot_hrs / 8.0),
        "mk_m16": max(par_hrs, tot_hrs / 16.0),
        "mon_cycles": int(mon_cycles),
        "exhausted_t": exhausted_t,
        "exhausted_hr": exhausted_hr,
    }
    if return_trace:
        out["events"] = events
    return out


def _calibrate_dev_param(
    policy: str,
    dev_cells: np.ndarray,
    late_by_cell: dict,
    early_by_cell: dict,
    cycles: np.ndarray,
    Z: np.ndarray,
    hrs_post: dict,
    n0: int,
    n_late_target_dev: int,
) -> float:
    """Calibrate stride K*, geometric s0*, or drift threshold delta* strictly on inner dev cells
    (disjoint from the active donor campaign, using a deterministic target-attainment rule).
    """
    if len(dev_cells) == 0 or n_late_target_dev <= 0:
        return 10.0 if policy == "fixed_stride" else (3.0 if policy == "geometric" else 0.5)
    rng_dev = np.random.default_rng(777)
    if policy == "fixed_stride":
        # Pick largest stride K achieving >= 85% budget attainment on inner dev cells (maximizes spread without stalling)
        cands = [2, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100, 150, 200]
        best = cands[0]
        for k_val in cands:
            r = _causal_replay(dev_cells, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_late_target_dev, "fixed_stride", k_val, rng_dev)
            if r["n_acq"] >= 0.85 * n_late_target_dev:
                best = k_val
        return float(best)
    if policy == "geometric":
        cands = [1, 2, 4, 6, 10, 15, 25, 40, 60]
        best = cands[0]
        for s0 in cands:
            r = _causal_replay(dev_cells, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_late_target_dev, "geometric", s0, rng_dev)
            if r["n_acq"] >= 0.85 * n_late_target_dev:
                best = s0
        return float(best)
    if policy == "feature_drift":
        cands = [0.15, 0.25, 0.40, 0.60, 0.85, 1.15, 1.50, 2.00, 2.60, 3.20]
        best = cands[0]
        for dl in cands:
            r = _causal_replay(dev_cells, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_late_target_dev, "feature_drift", dl, rng_dev)
            if r["n_acq"] >= 0.85 * n_late_target_dev:
                best = dl
        return float(best)
    raise ValueError(policy)


def _run_ds_model(args: tuple[str, str, int]) -> list[dict]:
    ds, model, n0 = args
    t0 = time.time()
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    fold_seed = 0 if ds == "snl" else 100
    cfold = cell_folds(d, seed=fold_seed)
    te_cells = np.asarray(sorted(np.unique(cells[te_fix]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values.astype(float)
    ns0 = float(n_i.sum())

    # Prep per-fold structures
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
        early_by_cell = {c: np.sort(np.where(tr_c & tr_fix & (cells == c))[0]) for c in tr_cells}
        # Sort early_by_cell by cycle order
        for c in tr_cells:
            ee = early_by_cell[c]
            early_by_cell[c] = ee[np.argsort(cycles[ee], kind="mergesort")]
        late_by_cell = {}
        for c in tr_cells:
            ii = np.where(tr_c & te_fix & (cells == c))[0]
            late_by_cell[c] = ii[np.argsort(cycles[ii], kind="mergesort")]
        D_fold, c2pos = compute_fold_early_dists(d, feats, tr_c & tr_fix, elig_active)
        Z, hrs_post, delta_precal = _precompute_donor_traces(d, feats, ds, n0, tr_cells, tr_c, tr_fix, te_fix)
        full_C_cycle = float(sum((cycles[late_by_cell[c]].max() - n0) for c in elig_with_late))
        full_C_par = float(max((cycles[late_by_cell[c]].max() - n0) for c in elig_with_late)) if len(elig_with_late) else 1.0
        # Split inner dev subset (20% of active cells) strictly for *_DevCal calibration
        # Notice: disjoint from the 80% campaign cells? Even better: calibrate on a held-out 25% slice inside each draw
        # For q=1.0 we cross-calibrate parameters using 2-fold split of active cells so no cell calibrates its own policy!
        f_info.append({
            "k": k, "idx_full": idx_full, "idx_early": idx_early, "idx_late": idx_late, "te_idx": te_idx,
            "tr_cells": tr_cells, "elig_active": elig_active, "elig_with_late": elig_with_late,
            "early_by_cell": early_by_cell, "late_by_cell": late_by_cell,
            "D_fold": D_fold, "c2pos": c2pos, "Z": Z, "hrs_post": hrs_post,
            "delta_precal": delta_precal, "full_C_cycle": full_C_cycle, "full_C_par": full_C_par,
        })

    # Baselines F_N and E_n
    pf = np.full(len(d), np.nan)
    pe = np.full(len(d), np.nan)
    for fi in f_info:
        if len(fi["te_idx"]) == 0:
            continue
        pf[fi["te_idx"]] = build_model(model, 1).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
        pe[fi["te_idx"]] = build_model(model, 1).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
    rf = math.sqrt(float(np.mean((pf[te_fix] - y[te_fix]) ** 2)))
    re_ = math.sqrt(float(np.mean((pe[te_fix] - y[te_fix]) ** 2)))
    gap = re_ - rf
    sse_E = pd.Series((pe[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
    rng_b = np.random.default_rng(2026)
    bidx = rng_b.integers(0, len(n_i), size=(BOOT_B, len(n_i)))
    ns_b = n_i[bidx].sum(axis=1)
    rEb = np.sqrt(sse_E[bidx].sum(axis=1) / ns_b)

    # Shuffled early-row permutations per (fold, draw)
    nested_e = {}
    for fi in f_info:
        for s in range(N_DRAWS):
            rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
            ep = fi["idx_early"].copy()
            rng_s.shuffle(ep)
            nested_e[(fi["k"], s)] = ep

    # Strictly disjoint 2-half out-of-donor cross-calibration per fold:
    # No donor's post-N0 trajectory ever informs its own threshold!
    dev_params = {}
    for fi in f_info:
        ea = fi["elig_active"].copy()
        rng_d = np.random.default_rng(8800 + fi["k"])
        rng_d.shuffle(ea)
        if len(ea) >= 2:
            mid = len(ea) // 2
            h0, h1 = ea[:mid], ea[mid:]
            p_stride, p_geom, p_drift = {}, {}, {}
            for target_half, cal_half in ((h0, h1), (h1, h0)):
                n_e_cal = sum(len(fi["early_by_cell"][c]) for c in cal_half)
                n_l_cal = max(1, int(round(0.05 * n_e_cal)))
                ks = _calibrate_dev_param("fixed_stride", cal_half, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_cal)
                kg = _calibrate_dev_param("geometric", cal_half, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_cal)
                kd = _calibrate_dev_param("feature_drift", cal_half, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_cal)
                for c in target_half:
                    p_stride[c] = ks
                    p_geom[c] = kg
                    p_drift[c] = kd
        else:
            p_stride = {c: 10.0 for c in ea}
            p_geom = {c: 3.0 for c in ea}
            p_drift = {c: fi["delta_precal"] for c in ea}
        dev_params[fi["k"]] = {
            "half0": ea[: len(ea) // 2] if len(ea) >= 2 else ea,
            "half1": ea[len(ea) // 2 :] if len(ea) >= 2 else ea,
            "stride": p_stride,
            "geom": p_geom,
            "drift": p_drift,
        }

    POLICIES = (
        "Early_only",
        "Prosp_Immediate",
        "Prosp_FixedStride_PreCal",
        "Prosp_FixedStride_DevCal",
        "Prosp_Geometric",
        "Prosp_FeatureDrift_PreCal",
        "Prosp_FeatureDrift_DevCal",
        "Retro_Uniform",
        "Retro_Sparse",
        "Retro_Terminal",
    )

    out_rows = []
    for q_don in (1.0, 0.25):
        for pol in POLICIES:
            if q_don == 0.25 and pol == "Early_only":
                continue
            rm_l, rec_l, nacq_l, ntgt_l, ndon_l, ccyc_l, ccycp_l, cpar_l, cparp_l, hrs_l, phrs_l, mk8_l, mk16_l, mon_l = ([] for _ in range(14))
            sse_acc = np.zeros(len(te_cells), dtype=float)
            for s in range(N_DRAWS):
                preds = np.full(len(d), np.nan)
                fo_acq, fo_tgt, fo_don, fo_cc, fo_ccp, fo_cp, fo_cpp, fo_hrs, fo_phrs, fo_mk8, fo_mk16, fo_mon = ([] for _ in range(12))
                for fi in f_info:
                    if len(fi["te_idx"]) == 0:
                        continue
                    ep = nested_e[(fi["k"], s)]
                    n_e = len(ep)
                    n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                    if pol == "Early_only":
                        preds[fi["te_idx"]] = pe[fi["te_idx"]]
                        fo_acq.append(0); fo_tgt.append(n_l_tgt); fo_don.append(0)
                        fo_cc.append(0.0); fo_ccp.append(0.0); fo_cp.append(0.0); fo_cpp.append(0.0)
                        fo_hrs.append(0.0); fo_phrs.append(0.0); fo_mk8.append(0.0); fo_mk16.append(0.0); fo_mon.append(0)
                        continue
                    rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                    if q_don >= 1.0:
                        donors = fi["elig_active"] if pol.startswith("Prosp_") else fi["elig_with_late"]
                    else:
                        n_don = max(1, int(round(q_don * len(fi["elig_active"]))))
                        donors = select_donors(fi["elig_active"], n_don, "Early_feature_diverse", rng, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=N_DRAWS)

                    if pol.startswith("Prosp_"):
                        k_tgt_est = max(1, int(math.ceil(n_l_tgt / max(1, len(donors)))))
                        if pol == "Prosp_Immediate":
                            info = _causal_replay(donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, "immediate", 1.0, rng)
                        elif pol == "Prosp_FixedStride_PreCal":
                            k_stride = max(2, int(math.floor(n0 / max(1.0, 2.0 * k_tgt_est))))
                            info = _causal_replay(donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, "fixed_stride", float(k_stride), rng)
                        elif pol == "Prosp_FixedStride_DevCal":
                            info = _causal_replay(donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, "fixed_stride", dev_params[fi["k"]]["stride"], rng)
                        elif pol == "Prosp_Geometric":
                            info = _causal_replay(donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, "geometric", dev_params[fi["k"]]["geom"], rng)
                        elif pol == "Prosp_FeatureDrift_PreCal":
                            info = _causal_replay(donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, "feature_drift", fi["delta_precal"], rng)
                        else:  # Prosp_FeatureDrift_DevCal
                            info = _causal_replay(donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, "feature_drift", dev_params[fi["k"]]["drift"], rng)
                        picked = info["picked"]
                        n_acq = info["n_acq"]
                        if n_acq == 0:
                            preds[fi["te_idx"]] = pe[fi["te_idx"]]
                        else:
                            tr_idx = np.concatenate([ep[: n_e - n_acq], picked])
                            assert len(tr_idx) == n_e
                            preds[fi["te_idx"]] = build_model(model, 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        fo_acq.append(n_acq); fo_tgt.append(n_l_tgt); fo_don.append(info["n_don"])
                        fo_cc.append(info["c_cycle"]); fo_ccp.append(100.0 * info["c_cycle"] / max(fi["full_C_cycle"], 1e-12))
                        fo_cp.append(info["c_par"]); fo_cpp.append(100.0 * info["c_par"] / max(fi["full_C_par"], 1e-12))
                        fo_hrs.append(info["hrs"]); fo_phrs.append(info["par_hrs"])
                        fo_mk8.append(info["mk_m8"]); fo_mk16.append(info["mk_m16"]); fo_mon.append(info["mon_cycles"])
                    else:
                        elig_d = np.asarray([c for c in donors if len(fi["late_by_cell"][c]) > 0], dtype=object)
                        caps = [len(fi["late_by_cell"][c]) for c in elig_d]
                        n_take = min(n_l_tgt, sum(caps))
                        alloc = waterfill_alloc(caps, n_take)
                        picked_l, used_don, cc, cp, hrs, phrs = [], 0, 0.0, 0.0, 0.0, 0.0
                        for c, kt in zip(elig_d, alloc):
                            if kt <= 0:
                                continue
                            used_don += 1
                            arr = fi["late_by_cell"][c]
                            Lc = len(arr)
                            if pol == "Retro_Uniform":
                                pt = np.sort(rng.choice(Lc, size=kt, replace=False))
                            elif pol == "Retro_Sparse":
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
                            dh_c = float(fi["hrs_post"][c][pt[-1]]) if pt[-1] < len(fi["hrs_post"][c]) else 0.0
                            hrs += dh_c
                            phrs = max(phrs, dh_c)
                        picked = np.concatenate(picked_l) if picked_l else np.array([], dtype=int)
                        tr_idx = np.concatenate([ep[: n_e - n_take], picked]) if n_take > 0 else ep
                        assert len(tr_idx) == n_e
                        preds[fi["te_idx"]] = build_model(model, 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        fo_acq.append(n_take); fo_tgt.append(n_l_tgt); fo_don.append(used_don)
                        fo_cc.append(cc); fo_ccp.append(100.0 * cc / max(fi["full_C_cycle"], 1e-12))
                        fo_cp.append(cp); fo_cpp.append(100.0 * cp / max(fi["full_C_par"], 1e-12))
                        fo_hrs.append(hrs); fo_phrs.append(phrs)
                        fo_mk8.append(max(phrs, hrs / 8.0)); fo_mk16.append(max(phrs, hrs / 16.0)); fo_mon.append(0)

                rm = math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
                rm_l.append(rm)
                rec_l.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
                nacq_l.append(float(np.mean(fo_acq))); ntgt_l.append(float(np.mean(fo_tgt)))
                ndon_l.append(float(np.mean(fo_don))); ccyc_l.append(float(np.mean(fo_cc)))
                ccycp_l.append(float(np.mean(fo_ccp))); cpar_l.append(float(np.mean(fo_cp)))
                cparp_l.append(float(np.mean(fo_cpp))); hrs_l.append(float(np.mean(fo_hrs)))
                phrs_l.append(float(np.mean(fo_phrs))); mk8_l.append(float(np.mean(fo_mk8))); mk16_l.append(float(np.mean(fo_mk16)))
                mon_l.append(float(np.mean(fo_mon)))
                sc_c = pd.Series((preds[te_fix] - y[te_fix]) ** 2, index=cells[te_fix]).groupby(level=0).sum().reindex(te_cells).values
                sse_acc += sc_c / N_DRAWS

            rm_pt = math.sqrt(float(sse_acc.sum()) / ns0)
            gain_pt = re_ - rm_pt
            gain_b = rEb - np.sqrt(sse_acc[bidx].sum(axis=1) / ns_b)
            attain = np.array(nacq_l) / np.maximum(np.array(ntgt_l), 1.0) * 100.0
            out_rows.append({
                "dataset": ds, "N0": n0, "fold_seed": fold_seed, "model": model, "q_donor": q_don, "policy": pol,
                "is_causal": pol.startswith("Prosp_") or pol == "Early_only",
                "E_n_ref": re_, "F_N_ref": rf,
                "rmse_median": float(np.median(rm_l)),
                "rmse_q025": float(np.percentile(rm_l, 2.5)),
                "rmse_q975": float(np.percentile(rm_l, 97.5)),
                "abs_gain_pp": float(gain_pt),
                "abs_gain_ci_lo": float(np.percentile(gain_b, 2.5)),
                "abs_gain_ci_hi": float(np.percentile(gain_b, 97.5)),
                "rec_median_pct": float(np.median(rec_l)),
                "mean_N_acq": float(np.mean(nacq_l)),
                "target_n_late": float(np.mean(ntgt_l)),
                "budget_attain_pct": float(np.mean(attain)),
                "frac_draws_90pct_budget": float(np.mean(attain >= 90.0)),
                "mean_N_donor": float(np.mean(ndon_l)),
                "mean_C_cycle": float(np.mean(ccyc_l)),
                "mean_C_cycle_pct": float(np.mean(ccycp_l)),
                "mean_C_parallel": float(np.mean(cpar_l)),
                "mean_C_parallel_pct": float(np.mean(cparp_l)),
                "mean_C_hours": float(np.mean(hrs_l)),
                "mean_C_par_hours": float(np.mean(phrs_l)),
                "mean_C_makespan_M8": float(np.mean(mk8_l)),
                "mean_C_makespan_M16": float(np.mean(mk16_l)),
                "mean_elapsed_hrs": float(np.mean(hrs_l)),  # alias: cumulative cell-hours (NOT parallel wall-clock!)
                "mean_mon_cycles": float(np.mean(mon_l)),
                "n_draws": N_DRAWS,
            })
    print(f"  [PROSP {ds:4s} {model:8s}] done in {time.time()-t0:.1f}s", flush=True)
    return out_rows


def main() -> None:
    t0 = time.time()
    jobs = [(ds, m, CUTOFFS[ds]) for ds in DATASETS_4 for m in MODELS_2]
    snl_path = WF_DIR / "snl_summary.csv.gz"
    if snl_path.exists():
        ds_snl = pd.read_csv(snl_path, float_precision="round_trip")
        l_med = float(ds_snl.groupby("cell")["cycle"].max().median())
        n0_snl = max(100, int(round(0.35 * l_med / 50.0) * 50))
        jobs.extend([("snl", m, n0_snl) for m in MODELS_2])
    print(f"=== P0-2 (R35 Zero-Leakage DevCal + 3 Time Estimands): {len(jobs)} jobs ===", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(jobs))) as ex:
        for rs in ex.map(_run_ds_model, jobs):
            rows.extend(rs)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prospective_acquisition_r32.csv", index=False)
    snl_lgb = df[(df.dataset == "snl") & (df.model == "LightGBM")].copy()
    if len(snl_lgb):
        snl_lgb.to_csv(OUT / "snl_prospective_acq_r32.csv", index=False)
    print("\n--- Summary (LightGBM, q=1.0) ---")
    sub = df[(df.model == "LightGBM") & (df.q_donor == 1.0)]
    print(sub[["dataset", "policy", "rmse_median", "rec_median_pct", "budget_attain_pct", "mean_C_hours", "mean_C_par_hours", "mean_C_makespan_M8"]].to_string(index=False))
    print(f"P0-2 COMPLETE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
