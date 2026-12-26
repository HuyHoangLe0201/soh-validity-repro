"""Revision 35: Nested Outer-Fold Policy Selection, Budget-Consumption Diagnostics,
and Exploratory Chemistry/Stratum-Stratified Budget Reservation.

Part A (nested_policy_selection_r35.csv):
  Eliminates post-hoc scheduling-policy selection bias across all 5 benchmarks
  (MATR, HUST, XJTU, TJU, SNL[seed=0]) for LightGBM at q in {1.0, 0.25}.
  Inside each outer fold k, inner 3-fold cell-disjoint CV on outer training cells
  selects pi_hat_dev from the 6 causal policies using strictly out-of-donor
  disjoint 2-half DevCal. Reports selection regret R(pi_hat_dev) - min_pi R(pi).

Part B (budget_consumption_diag_r35.csv, budget_curves_snl_r35.csv):
  Explains why full-pool SNL attainment is 86-94% while still trailing terminal
  sampling: logs 100%-exhaustion rate, median exhaustion cycle/hour, fraction of
  labels collected before 25%/50%/75% of each donor's post-N0 life, per-stratum
  label shares, and cumulative budget curves B(t) over elapsed hours on SNL.

Part C (exploratory_stratified_acq_r35.csv):
  Explicitly labeled EXPLORATORY post-hoc follow-up developed after observing
  SNL H4 failure. Compares Global_Pooled, Equal_Cell, Equal_Stratum, and
  Prop_Stratum (with deterministic unused-quota spillover and within-stratum
  out-of-donor pacing) on SNL (chemistry) and TJU (ctype).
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
    CUTOFFS, OUT, WF_DIR,
    build_model, cell_folds, compute_fold_early_dists, load_ds,
    select_donors, waterfill_alloc,
)
from exp_r32_p0_2_prospective_acq import (
    _calibrate_dev_param, _causal_replay, _precompute_donor_traces,
)

CAUSAL_POLS = (
    "Prosp_Immediate",
    "Prosp_FixedStride_PreCal",
    "Prosp_FixedStride_DevCal",
    "Prosp_Geometric",
    "Prosp_FeatureDrift_PreCal",
    "Prosp_FeatureDrift_DevCal",
)
N_DRAWS = 20
BOOT_B = 4000


def _make_disjoint_dev_params(
    elig_active: np.ndarray,
    late_by_cell: dict,
    early_by_cell: dict,
    cycles: np.ndarray,
    Z: np.ndarray,
    hrs_post: dict,
    n0: int,
    delta_precal: float,
    seed: int,
) -> dict:
    """Strictly disjoint 2-half out-of-donor cross-calibration."""
    ea = elig_active.copy()
    rng_d = np.random.default_rng(seed)
    rng_d.shuffle(ea)
    p_stride, p_geom, p_drift = {}, {}, {}
    if len(ea) >= 2:
        mid = len(ea) // 2
        h0, h1 = ea[:mid], ea[mid:]
        for target_half, cal_half in ((h0, h1), (h1, h0)):
            n_e_cal = sum(len(early_by_cell[c]) for c in cal_half)
            n_l_cal = max(1, int(round(0.05 * n_e_cal)))
            ks = _calibrate_dev_param("fixed_stride", cal_half, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_cal)
            kg = _calibrate_dev_param("geometric", cal_half, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_cal)
            kd = _calibrate_dev_param("feature_drift", cal_half, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_cal)
            for c in target_half:
                p_stride[c] = ks
                p_geom[c] = kg
                p_drift[c] = kd
    else:
        for c in ea:
            p_stride[c] = 10.0
            p_geom[c] = 3.0
            p_drift[c] = delta_precal
    return {"stride": p_stride, "geom": p_geom, "drift": p_drift}


def _replay_policy_name(
    pol: str,
    donors: np.ndarray,
    late_by_cell: dict,
    early_by_cell: dict,
    cycles: np.ndarray,
    Z: np.ndarray,
    hrs_post: dict,
    n0: int,
    n_l_tgt: int,
    delta_precal: float,
    dparams: dict,
    rng: np.random.Generator,
    return_trace: bool = False,
) -> dict:
    k_tgt_est = max(1, int(math.ceil(n_l_tgt / max(1, len(donors)))))
    if pol == "Prosp_Immediate":
        return _causal_replay(donors, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "immediate", 1.0, rng, return_trace=return_trace)
    if pol == "Prosp_FixedStride_PreCal":
        k_stride = max(2, int(math.floor(n0 / max(1.0, 2.0 * k_tgt_est))))
        return _causal_replay(donors, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "fixed_stride", float(k_stride), rng, return_trace=return_trace)
    if pol == "Prosp_FixedStride_DevCal":
        return _causal_replay(donors, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "fixed_stride", dparams["stride"], rng, return_trace=return_trace)
    if pol == "Prosp_Geometric":
        return _causal_replay(donors, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "geometric", dparams["geom"], rng, return_trace=return_trace)
    if pol == "Prosp_FeatureDrift_PreCal":
        return _causal_replay(donors, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "feature_drift", delta_precal, rng, return_trace=return_trace)
    if pol == "Prosp_FeatureDrift_DevCal":
        return _causal_replay(donors, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, n_l_tgt, "feature_drift", dparams["drift"], rng, return_trace=return_trace)
    raise ValueError(pol)


def _nested_select_fold(
    d: pd.DataFrame,
    feats: list[str],
    ds: str,
    n0: int,
    X: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    cycles: np.ndarray,
    tr_fix: np.ndarray,
    te_fix: np.ndarray,
    tr_cells: np.ndarray,
    cell_max_cyc: dict,
    q_don: float,
    fold_k: int,
) -> str:
    """Strict inner 3-fold cell-disjoint CV inside outer training cells to select causal policy."""
    rng_in = np.random.default_rng(9100 + fold_k * 17)
    uc = tr_cells.copy()
    rng_in.shuffle(uc)
    imap = {c: i % 3 for i, c in enumerate(uc)}
    sse_by_pol = {p: 0.0 for p in CAUSAL_POLS}
    cnt_by_pol = {p: 0 for p in CAUSAL_POLS}

    for ik in range(3):
        in_val_cells = set(c for c, v in imap.items() if v == ik)
        in_tr_mask = np.isin(cells, [c for c in uc if c not in in_val_cells])
        in_va_mask = np.isin(cells, list(in_val_cells))
        va_idx = np.where(in_va_mask & te_fix)[0]
        if len(va_idx) == 0:
            continue
        in_tr_cells = np.asarray(sorted([c for c in uc if c not in in_val_cells], key=str), dtype=object)
        elig_in = np.asarray([c for c in in_tr_cells if cell_max_cyc[c] >= n0], dtype=object)
        if len(elig_in) < 2:
            continue
        ie_all = np.where(in_tr_mask & tr_fix)[0]
        n_e_in = len(ie_all)
        n_l_in = max(1, int(round(0.05 * n_e_in)))
        # Ensure we have late rows in inner training
        il_avail = int(np.sum(in_tr_mask & te_fix))
        n_l_in = min(n_l_in, il_avail)
        if n_l_in <= 0:
            continue

        early_in = {}
        late_in = {}
        for c in in_tr_cells:
            ee = np.where(in_tr_mask & tr_fix & (cells == c))[0]
            early_in[c] = ee[np.argsort(cycles[ee], kind="mergesort")]
            ll = np.where(in_tr_mask & te_fix & (cells == c))[0]
            late_in[c] = ll[np.argsort(cycles[ll], kind="mergesort")]

        D_in, c2p_in = compute_fold_early_dists(d, feats, in_tr_mask & tr_fix, elig_in)
        Z_in, hrs_in, dpre_in = _precompute_donor_traces(d, feats, ds, n0, in_tr_cells, in_tr_mask, tr_fix, te_fix)
        dp_in = _make_disjoint_dev_params(elig_in, late_in, early_in, cycles, Z_in, hrs_in, n0, dpre_in, seed=9400 + fold_k * 10 + ik)

        # Evaluate 2 deterministic inner draws for stability & speed
        for s_in in range(2):
            rng_s = np.random.default_rng(9600 + fold_k * 100 + ik * 10 + s_in)
            ep_in = ie_all.copy()
            rng_s.shuffle(ep_in)
            if q_don >= 1.0:
                donors_in = elig_in
            else:
                n_d_in = max(1, int(round(q_don * len(elig_in))))
                donors_in = select_donors(elig_in, n_d_in, "Early_feature_diverse", rng_s, D_in, c2p_in, start_idx=s_in, n_starts=2)
            for pol in CAUSAL_POLS:
                rng_p = np.random.default_rng(9800 + fold_k * 100 + ik * 10 + s_in)
                info = _replay_policy_name(pol, donors_in, late_in, early_in, cycles, Z_in, hrs_in, n0, n_l_in, dpre_in, dp_in, rng_p)
                n_acq = info["n_acq"]
                tr_i = ep_in if n_acq == 0 else np.concatenate([ep_in[: n_e_in - n_acq], info["picked"]])
                pr = build_model("LightGBM", 1).fit(X[tr_i], y[tr_i]).predict(X[va_idx])
                sse_by_pol[pol] += float(np.sum((pr - y[va_idx]) ** 2))
                cnt_by_pol[pol] += len(va_idx)

    best_pol = min(CAUSAL_POLS, key=lambda p: sse_by_pol[p] / max(cnt_by_pol[p], 1))
    return best_pol


def _run_nested_ds(ds: str) -> list[dict]:
    t0 = time.time()
    d, feats = load_ds(ds)
    if ds == "snl":
        l_med = float(d.groupby("cell")["cycle"].max().median())
        n0 = max(100, int(round(0.35 * l_med / 50.0) * 50))
        fold_seed = 0
    else:
        n0 = CUTOFFS[ds]
        fold_seed = 100

    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)
    cell_max_cyc = d.groupby("cell")["cycle"].max().to_dict()
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    cfold = cell_folds(d, seed=fold_seed)

    # Precompute outer fold info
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

    # Baselines F_N and E_n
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

    out_rows = []
    for q_don in (1.0, 0.25):
        # Step 1: Nested policy selection ONCE per outer fold (strictly on outer training cells)
        chosen_pol = {}
        for fi in f_info:
            chosen_pol[fi["k"]] = _nested_select_fold(
                d, feats, ds, n0, X, y, cells, cycles, tr_fix, te_fix,
                fi["tr_cells"], cell_max_cyc, q_don, fi["k"]
            )
        chosen_str = ",".join(chosen_pol[k].replace("Prosp_", "") for k in range(5))

        # Step 2: Evaluate Nested-Selected, every fixed policy in CAUSAL_POLS, and Retro_Terminal/Sparse on identical draws
        eval_pols = ("Nested_Selected",) + CAUSAL_POLS + ("Retro_Terminal", "Retro_Sparse")
        rmses_by_pol = {}
        recs_by_pol = {}
        hrs_by_pol = {}
        phrs_by_pol = {}
        att_by_pol = {}
        for pol in eval_pols:
            rm_l, rec_l, hrs_l, phrs_l, att_l = [], [], [], [], []
            for s in range(N_DRAWS):
                preds = np.full(len(d), np.nan)
                fo_h, fo_ph, fo_a, fo_t = [], [], [], []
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
                        elig_d = np.asarray([c for c in donors if len(fi["late_by_cell"][c]) > 0], dtype=object)
                        caps = [len(fi["late_by_cell"][c]) for c in elig_d]
                        n_take = min(n_l_tgt, sum(caps))
                        alloc = waterfill_alloc(caps, n_take)
                        picked_l, hrs, phrs = [], 0.0, 0.0
                        for c, kt in zip(elig_d, alloc):
                            if kt <= 0:
                                continue
                            arr = fi["late_by_cell"][c]
                            Lc = len(arr)
                            if pol == "Retro_Sparse":
                                pt = np.linspace(0, Lc - 1, kt, dtype=int)
                                if len(np.unique(pt)) < kt:
                                    pt = np.sort(np.round(np.linspace(0, Lc - 1, kt)).astype(int))
                            else:
                                pt = np.arange(Lc - kt, Lc, dtype=int)
                            picked_l.append(arr[pt])
                            dh_c = float(fi["hrs_post"][c][pt[-1]]) if pt[-1] < len(fi["hrs_post"][c]) else 0.0
                            hrs += dh_c
                            phrs = max(phrs, dh_c)
                        picked = np.concatenate(picked_l) if picked_l else np.array([], dtype=int)
                        tr_idx = np.concatenate([ep[: n_e - n_take], picked]) if n_take > 0 else ep
                        preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        fo_h.append(hrs); fo_ph.append(phrs); fo_a.append(n_take); fo_t.append(n_l_tgt)
                    else:
                        use_pol = chosen_pol[fi["k"]] if pol == "Nested_Selected" else pol
                        info = _replay_policy_name(use_pol, donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], fi["dp"], rng)
                        n_acq = info["n_acq"]
                        tr_idx = ep if n_acq == 0 else np.concatenate([ep[: n_e - n_acq], info["picked"]])
                        preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        fo_h.append(info["hrs"]); fo_ph.append(info["par_hrs"]); fo_a.append(n_acq); fo_t.append(n_l_tgt)

                rm = math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
                rm_l.append(rm)
                rec_l.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
                hrs_l.append(float(np.mean(fo_h)))
                phrs_l.append(float(np.mean(fo_ph)))
                att_l.append(100.0 * float(np.sum(fo_a)) / max(float(np.sum(fo_t)), 1.0))

            rmses_by_pol[pol] = float(np.median(rm_l))
            recs_by_pol[pol] = float(np.median(rec_l))
            hrs_by_pol[pol] = float(np.mean(hrs_l))
            phrs_by_pol[pol] = float(np.mean(phrs_l))
            att_by_pol[pol] = float(np.mean(att_l))

        oracle_pol = min(CAUSAL_POLS, key=lambda p: rmses_by_pol[p])
        oracle_rmse = rmses_by_pol[oracle_pol]
        term_rmse = rmses_by_pol["Retro_Terminal"]
        for pol in eval_pols:
            out_rows.append({
                "dataset": ds, "N0": n0, "fold_seed": fold_seed, "q_donor": q_don,
                "policy": pol, "E_n_ref": re_, "F_N_ref": rf,
                "rmse_median": rmses_by_pol[pol],
                "rec_median_pct": recs_by_pol[pol],
                "budget_attain_pct": att_by_pol[pol],
                "mean_C_hours": hrs_by_pol[pol],
                "mean_C_par_hours": phrs_by_pol[pol],
                "retro_terminal_rmse": term_rmse,
                "oracle_best_causal": oracle_pol,
                "oracle_best_rmse": oracle_rmse,
                "regret_vs_oracle_pp": rmses_by_pol[pol] - oracle_rmse if pol not in ("Retro_Terminal", "Retro_Sparse") else np.nan,
                "diff_vs_terminal_pp": rmses_by_pol[pol] - term_rmse,
                "beats_terminal": bool(rmses_by_pol[pol] < term_rmse),
                "fold_selected_policies": chosen_str if pol == "Nested_Selected" else "",
            })
    print(f"  [NESTED {ds:4s}] done in {time.time()-t0:.1f}s", flush=True)
    return out_rows


def _stratified_causal_replay(
    donors: np.ndarray,
    stratum_of: dict,
    late_by_cell: dict,
    early_by_cell: dict,
    cycles: np.ndarray,
    Z: np.ndarray,
    hrs_post: dict,
    n0: int,
    n_late_target: int,
    alloc_mode: str,
    policy: str,
    param: dict | float,
    rng: np.random.Generator,
    return_trace: bool = False,
) -> dict:
    """Strictly causal replay supporting:
      - Global_Pooled: single global cap + ceil(B/|D|) per donor
      - Equal_Cell: strict floor(B/|D|) (+1 remainder) per donor, no cross-donor spillover
      - Equal_Stratum: equal stratum quotas B_c = B / C with deterministic unused-quota spillover
      - Prop_Stratum: initial active-cell-proportional quotas B_c = (n_c / |D|) B with spillover
    NEVER inspects any donor's future trajectory length L_i to decide WHEN to measure!
    """
    n_d = len(donors)
    if n_d == 0 or n_late_target <= 0:
        return {"picked": np.array([], dtype=int), "n_acq": 0, "n_don": 0, "hrs": 0.0, "par_hrs": 0.0, "mk_m8": 0.0, "events": []}

    strata = sorted(set(stratum_of[c] for c in donors))
    by_s = {s: [c for c in donors if stratum_of[c] == s] for s in strata}

    # Initial quotas known strictly at t <= N0
    if alloc_mode == "Global_Pooled":
        per_donor_cap = {c: max(1, int(math.ceil(n_late_target / n_d))) for c in donors}
        s_quota = {s: n_late_target for s in strata}
    elif alloc_mode == "Equal_Cell":
        base = n_late_target // n_d
        rem = n_late_target - base * n_d
        ord_d = donors.copy()
        rng.shuffle(ord_d)
        per_donor_cap = {c: base + (1 if i < rem else 0) for i, c in enumerate(ord_d)}
        s_quota = {s: sum(per_donor_cap[c] for c in by_s[s]) for s in strata}
    elif alloc_mode == "Equal_Stratum":
        C = len(strata)
        base_q = n_late_target // C
        rem_q = n_late_target - base_q * C
        s_quota = {s: base_q + (1 if i < rem_q else 0) for i, s in enumerate(strata)}
        per_donor_cap = {c: max(1, int(math.ceil(s_quota[stratum_of[c]] / max(1, len(by_s[stratum_of[c]]))))) for c in donors}
    elif alloc_mode == "Prop_Stratum":
        w = [len(by_s[s]) for s in strata]
        qs = waterfill_alloc(w, n_late_target) if sum(w) >= n_late_target else [int(round(n_late_target * len(by_s[s]) / n_d)) for s in strata]
        # Ensure exact sum == n_late_target
        diff = n_late_target - sum(qs)
        if diff != 0:
            qs[0] += diff
        s_quota = {s: q for s, q in zip(strata, qs)}
        per_donor_cap = {c: max(1, int(math.ceil(s_quota[stratum_of[c]] / max(1, len(by_s[stratum_of[c]]))))) for c in donors}
    else:
        raise ValueError(alloc_mode)

    s_acq = {s: 0 for s in strata}
    s_done = {s: False for s in strata}
    last_tau_z = {}
    last_acq_pos = {}
    next_gap = {}
    param_c = {}
    acquired_by_d = {c: [] for c in donors}
    for c in donors:
        pv = float(param[c]) if isinstance(param, dict) else float(param)
        param_c[c] = pv
        ea = early_by_cell[c]
        last_tau_z[c] = Z[ea[-1]].copy() if len(ea) > 0 else None
        last_acq_pos[c] = -1
        next_gap[c] = max(1, int(round(pv))) if policy in ("fixed_stride", "geometric") else 1

    max_t = max((len(late_by_cell[c]) for c in donors), default=0)
    total_acq = 0
    events = []
    donor_order = donors.copy()
    rng.shuffle(donor_order)

    use_spill = alloc_mode in ("Equal_Stratum", "Prop_Stratum")

    for t in range(max_t):
        if total_acq >= n_late_target:
            break
        # Check stratum completion and execute deterministic spillover of unused quota
        if use_spill:
            alive_by_s = {s: [c for c in by_s[s] if t < len(late_by_cell[c]) and len(acquired_by_d[c]) < per_donor_cap[c]] for s in strata}
            # Any stratum that has NO alive donor with cap left AND still has unused quota spills it
            pool_spill = 0
            for s in strata:
                if not s_done[s] and len(alive_by_s[s]) == 0:
                    s_done[s] = True
                    unused = max(0, s_quota[s] - s_acq[s])
                    if unused > 0:
                        pool_spill += unused
                        s_quota[s] = s_acq[s]
            if pool_spill > 0:
                recv = [s for s in strata if not s_done[s] and any(t < len(late_by_cell[c]) for c in by_s[s])]
                if recv:
                    bq = pool_spill // len(recv)
                    rq = pool_spill - bq * len(recv)
                    for i, s in enumerate(recv):
                        add_q = bq + (1 if i < rq else 0)
                        s_quota[s] += add_q
                        # Relax per-donor cap inside receiving active strata evenly
                        live_c = [c for c in by_s[s] if t < len(late_by_cell[c])]
                        if live_c:
                            add_pc = int(math.ceil(add_q / len(live_c)))
                            for c in live_c:
                                per_donor_cap[c] += add_pc

        any_alive = False
        for c in donor_order:
            arr = late_by_cell[c]
            if t >= len(arr):
                continue
            any_alive = True
            if total_acq >= n_late_target:
                break
            s = stratum_of[c]
            if alloc_mode != "Global_Pooled" and s_acq[s] >= s_quota[s]:
                continue
            if len(acquired_by_d[c]) >= per_donor_cap[c]:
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
                    if float(np.linalg.norm(Z[idx_row] - last_tau_z[c])) > param_c[c]:
                        take = True
            if take:
                acquired_by_d[c].append(idx_row)
                last_acq_pos[c] = t
                last_tau_z[c] = Z[idx_row].copy()
                total_acq += 1
                s_acq[s] += 1
                if return_trace:
                    hr_now = float(hrs_post[c][t]) if t < len(hrs_post[c]) else 0.0
                    events.append((c, s, t, float(cycles[idx_row] - n0), hr_now, len(arr)))
        if not any_alive:
            break

    picked_all = []
    used_don = 0
    tot_hrs = 0.0
    par_hrs = 0.0
    for c in donors:
        sel = acquired_by_d[c]
        if not sel:
            continue
        used_don += 1
        sa = np.asarray(sel, dtype=int)
        picked_all.append(sa)
        arr = late_by_cell[c]
        pos_last = int(np.searchsorted(arr, sa[-1]))
        if pos_last < len(hrs_post[c]):
            dh_c = float(hrs_post[c][pos_last])
            tot_hrs += dh_c
            par_hrs = max(par_hrs, dh_c)

    return {
        "picked": np.concatenate(picked_all) if picked_all else np.array([], dtype=int),
        "n_acq": int(total_acq),
        "n_don": int(used_don),
        "hrs": tot_hrs,
        "par_hrs": par_hrs,
        "mk_m8": max(par_hrs, tot_hrs / 8.0),
        "events": events,
    }


def _run_diagnostics_and_exploratory() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    print("\n=== Parts B & C: Budget Diagnostics + Exploratory Stratified Reservation (SNL & TJU) ===", flush=True)
    diag_rows = []
    curve_rows = []
    exp_rows = []
    hr_grid = [0, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000]

    for ds, strat_col, fold_seed in (("snl", "chemistry", 0), ("tju", "ctype", 100)):
        d, feats = load_ds(ds)
        n0 = 300 if ds == "snl" else CUTOFFS[ds]
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        cycles = d["cycle"].values.astype(float)
        stratum_of = d.groupby("cell")[strat_col].first().to_dict()
        strata_names = sorted(d[strat_col].unique())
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
            dp_glob = _make_disjoint_dev_params(elig_active, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, delta_precal, seed=8800 + k)
            # Within-stratum out-of-donor cross-calibration (used by Equal_Stratum / Prop_Stratum)
            dp_strat = {"stride": {}, "geom": {}, "drift": {}}
            for sname in strata_names:
                sc = np.asarray([c for c in elig_active if stratum_of[c] == sname], dtype=object)
                if len(sc) == 0:
                    continue
                dps = _make_disjoint_dev_params(sc, late_by_cell, early_by_cell, cycles, Z, hrs_post, n0, delta_precal, seed=8900 + k)
                for key in ("stride", "geom", "drift"):
                    dp_strat[key].update(dps[key])
            f_info.append({
                "k": k, "idx_full": idx_full, "idx_early": idx_early, "idx_late": idx_late, "te_idx": te_idx,
                "elig_active": elig_active, "elig_with_late": elig_with_late,
                "early_by_cell": early_by_cell, "late_by_cell": late_by_cell,
                "D_fold": D_fold, "c2pos": c2pos, "Z": Z, "hrs_post": hrs_post,
                "delta_precal": delta_precal, "dp_glob": dp_glob, "dp_strat": dp_strat,
            })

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

        # Part B: Detailed Budget Diagnostics on Global_Pooled
        q_list = (1.0, 0.25) if ds == "snl" else (1.0,)
        for q_don in q_list:
            for pol in ("Prosp_Immediate", "Prosp_FixedStride_DevCal", "Prosp_Geometric", "Prosp_FeatureDrift_PreCal", "Prosp_FeatureDrift_DevCal"):
                exh_100, att_l, exh_cyc, exh_hr = [], [], [], []
                f25, f50, f75 = [], [], []
                s_counts = {sn: 0 for sn in strata_names}
                tot_ev = 0
                curve_acc = {h: 0.0 for h in hr_grid}
                curve_by_s = {sn: {h: 0.0 for h in hr_grid} for sn in strata_names}
                n_runs = 0
                for fi in f_info:
                    for s in range(10):
                        rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
                        ep = fi["idx_early"].copy()
                        rng_s.shuffle(ep)
                        n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * len(ep)))))
                        rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                        if q_don >= 1.0:
                            donors = fi["elig_active"]
                        else:
                            n_don = max(1, int(round(q_don * len(fi["elig_active"]))))
                            donors = select_donors(fi["elig_active"], n_don, "Early_feature_diverse", rng, fi["D_fold"], fi["c2pos"], start_idx=s, n_starts=10)
                        info = _replay_policy_name(pol, donors, fi["late_by_cell"], fi["early_by_cell"], cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt, fi["delta_precal"], fi["dp_glob"], rng, return_trace=True)
                        exh_100.append(1.0 if info["n_acq"] >= n_l_tgt else 0.0)
                        att_l.append(100.0 * info["n_acq"] / max(n_l_tgt, 1))
                        if info["exhausted_t"] is not None:
                            exh_cyc.append(info["exhausted_t"])
                            exh_hr.append(info["exhausted_hr"])
                        evs = info["events"]
                        if evs:
                            fracs = np.array([ev[1] / max(ev[4], 1) for ev in evs])
                            f25.append(float(np.mean(fracs < 0.25)) * 100.0)
                            f50.append(float(np.mean(fracs < 0.50)) * 100.0)
                            f75.append(float(np.mean(fracs < 0.75)) * 100.0)
                            for ev in evs:
                                s_counts[stratum_of[ev[0]]] += 1
                                tot_ev += 1
                            if ds == "snl" and q_don == 1.0:
                                ev_hrs = np.array([ev[3] for ev in evs])
                                ev_st = [stratum_of[ev[0]] for ev in evs]
                                for h in hr_grid:
                                    curve_acc[h] += float(np.sum(ev_hrs <= h)) / max(n_l_tgt, 1) * 100.0
                                    for sn in strata_names:
                                        curve_by_s[sn][h] += float(sum(1 for eh, es in zip(ev_hrs, ev_st) if es == sn and eh <= h)) / max(n_l_tgt, 1) * 100.0
                                n_runs += 1
                row = {
                    "dataset": ds, "N0": n0, "q_donor": q_don, "policy": pol,
                    "budget_attain_pct": float(np.mean(att_l)),
                    "frac_exhaust_100pct": float(np.mean(exh_100)) * 100.0,
                    "med_exhaust_cyc": float(np.median(exh_cyc)) if exh_cyc else np.nan,
                    "med_exhaust_hr": float(np.median(exh_hr)) if exh_hr else np.nan,
                    "pct_before_25life": float(np.mean(f25)) if f25 else np.nan,
                    "pct_before_50life": float(np.mean(f50)) if f50 else np.nan,
                    "pct_before_75life": float(np.mean(f75)) if f75 else np.nan,
                }
                for sn in strata_names:
                    row[f"share_{sn}_pct"] = 100.0 * s_counts[sn] / max(tot_ev, 1)
                diag_rows.append(row)
                if ds == "snl" and q_don == 1.0 and n_runs > 0:
                    for h in hr_grid:
                        cr = {"policy": pol, "alloc_mode": "Global_Pooled", "elapsed_hours": h, "cum_budget_pct": curve_acc[h] / n_runs}
                        for sn in strata_names:
                            cr[f"cum_{sn}_pct"] = curve_by_s[sn][h] / n_runs
                        curve_rows.append(cr)

        # Part C: Exploratory Stratified Budget Reservation (q=1.0, 20 draws)
        for alloc_mode in ("Global_Pooled", "Equal_Cell", "Equal_Stratum", "Prop_Stratum"):
            for pol_key, pol_lbl in (("fixed_stride", "FixedStride_DevCal"), ("geometric", "Geometric"), ("feature_drift_pre", "FeatureDrift_PreCal"), ("feature_drift_dev", "FeatureDrift_DevCal")):
                rm_l, rec_l, att_l, hrs_l, phrs_l, mk8_l, f50_l = [], [], [], [], [], [], []
                s_counts = {sn: 0 for sn in strata_names}
                tot_ev = 0
                curve_acc = {h: 0.0 for h in hr_grid}
                curve_by_s = {sn: {h: 0.0 for h in hr_grid} for sn in strata_names}
                n_runs = 0
                for s in range(N_DRAWS):
                    preds = np.full(len(d), np.nan)
                    fo_h, fo_ph, fo_mk, fo_a, fo_t, fo_f50 = [], [], [], [], [], []
                    for fi in f_info:
                        if len(fi["te_idx"]) == 0:
                            continue
                        rng_s = np.random.default_rng(5000 + fi["k"] * 100 + s)
                        ep = fi["idx_early"].copy()
                        rng_s.shuffle(ep)
                        n_e = len(ep)
                        n_l_tgt = min(len(fi["idx_late"]), max(1, int(round(0.05 * n_e))))
                        rng = np.random.default_rng(7000 + fi["k"] * 100 + s)
                        donors = fi["elig_active"]
                        dp_use = fi["dp_strat"] if alloc_mode in ("Equal_Stratum", "Prop_Stratum") else fi["dp_glob"]
                        if pol_key == "fixed_stride":
                            p_run, par = "fixed_stride", dp_use["stride"]
                        elif pol_key == "geometric":
                            p_run, par = "geometric", dp_use["geom"]
                        elif pol_key == "feature_drift_pre":
                            p_run, par = "feature_drift", fi["delta_precal"]
                        else:
                            p_run, par = "feature_drift", dp_use["drift"]
                        need_tr = (ds == "snl" and alloc_mode == "Prop_Stratum" and pol_key == "feature_drift_pre" and s < 10) or True
                        info = _stratified_causal_replay(
                            donors, stratum_of, fi["late_by_cell"], fi["early_by_cell"],
                            cycles, fi["Z"], fi["hrs_post"], n0, n_l_tgt,
                            alloc_mode, p_run, par, rng, return_trace=need_tr
                        )
                        n_acq = info["n_acq"]
                        tr_idx = ep if n_acq == 0 else np.concatenate([ep[: n_e - n_acq], info["picked"]])
                        preds[fi["te_idx"]] = build_model("LightGBM", 1).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        fo_h.append(info["hrs"]); fo_ph.append(info["par_hrs"]); fo_mk.append(info["mk_m8"])
                        fo_a.append(n_acq); fo_t.append(n_l_tgt)
                        evs = info["events"]
                        if evs:
                            fo_f50.append(float(np.mean([ev[2] / max(ev[5], 1) < 0.50 for ev in evs])) * 100.0)
                            for ev in evs:
                                s_counts[ev[1]] += 1
                                tot_ev += 1
                            if ds == "snl" and alloc_mode == "Prop_Stratum" and pol_key == "feature_drift_pre" and s < 10:
                                ev_hrs = np.array([ev[4] for ev in evs])
                                ev_st = [ev[1] for ev in evs]
                                for h in hr_grid:
                                    curve_acc[h] += float(np.sum(ev_hrs <= h)) / max(n_l_tgt, 1) * 100.0
                                    for sn in strata_names:
                                        curve_by_s[sn][h] += float(sum(1 for eh, es in zip(ev_hrs, ev_st) if es == sn and eh <= h)) / max(n_l_tgt, 1) * 100.0
                                n_runs += 1
                    rm = math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2)))
                    rm_l.append(rm)
                    rec_l.append(100.0 * (re_ - rm) / gap if gap > 1e-12 else np.nan)
                    att_l.append(100.0 * float(np.sum(fo_a)) / max(float(np.sum(fo_t)), 1.0))
                    hrs_l.append(float(np.mean(fo_h))); phrs_l.append(float(np.mean(fo_ph)))
                    mk8_l.append(float(np.mean(fo_mk)))
                    if fo_f50:
                        f50_l.append(float(np.mean(fo_f50)))
                er = {
                    "dataset": ds, "N0": n0, "fold_seed": fold_seed, "exploratory_post_hoc": True,
                    "alloc_mode": alloc_mode, "policy": pol_lbl, "E_n_ref": re_, "F_N_ref": rf,
                    "rmse_median": float(np.median(rm_l)),
                    "rmse_q025": float(np.percentile(rm_l, 2.5)),
                    "rmse_q975": float(np.percentile(rm_l, 97.5)),
                    "rec_median_pct": float(np.median(rec_l)),
                    "budget_attain_pct": float(np.mean(att_l)),
                    "mean_C_hours": float(np.mean(hrs_l)),
                    "mean_C_par_hours": float(np.mean(phrs_l)),
                    "mean_C_makespan_M8": float(np.mean(mk8_l)),
                    "pct_before_50life": float(np.mean(f50_l)) if f50_l else np.nan,
                }
                for sn in strata_names:
                    er[f"share_{sn}_pct"] = 100.0 * s_counts[sn] / max(tot_ev, 1)
                exp_rows.append(er)
                if ds == "snl" and alloc_mode == "Prop_Stratum" and pol_key == "feature_drift_pre" and n_runs > 0:
                    for h in hr_grid:
                        cr = {"policy": "Prosp_FeatureDrift_PreCal_PropChem", "alloc_mode": "Prop_Stratum", "elapsed_hours": h, "cum_budget_pct": curve_acc[h] / n_runs}
                        for sn in strata_names:
                            cr[f"cum_{sn}_pct"] = curve_by_s[sn][h] / n_runs
                        curve_rows.append(cr)

    print(f"  [DIAG+STRAT] done in {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame(diag_rows), pd.DataFrame(curve_rows), pd.DataFrame(exp_rows)


def main() -> None:
    t0 = time.time()
    print("=== R35 Part A: Nested Outer-Fold Policy Selection (5 datasets x q in {1.0, 0.25}) ===", flush=True)
    all_nested = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for rs in ex.map(_run_nested_ds, ["matr", "hust", "xjtu", "tju", "snl"]):
            all_nested.extend(rs)
    df_n = pd.DataFrame(all_nested)
    df_n.to_csv(OUT / "nested_policy_selection_r35.csv", index=False)
    print("\n--- Nested Selection Summary ---")
    print(df_n[df_n.policy == "Nested_Selected"][["dataset", "q_donor", "rmse_median", "rec_median_pct", "oracle_best_causal", "oracle_best_rmse", "regret_vs_oracle_pp", "retro_terminal_rmse", "beats_terminal", "fold_selected_policies"]].to_string(index=False))

    df_diag, df_curv, df_exp = _run_diagnostics_and_exploratory()
    df_diag.to_csv(OUT / "budget_consumption_diag_r35.csv", index=False)
    df_curv.to_csv(OUT / "budget_curves_snl_r35.csv", index=False)
    df_exp.to_csv(OUT / "exploratory_stratified_acq_r35.csv", index=False)

    print("\n--- Budget Diagnostics (SNL q=1.0) ---")
    print(df_diag[(df_diag.dataset == "snl") & (df_diag.q_donor == 1.0)].to_string(index=False))
    print("\n--- Exploratory Stratified Reservation (SNL q=1.0) ---")
    print(df_exp[df_exp.dataset == "snl"][["alloc_mode", "policy", "rmse_median", "rec_median_pct", "budget_attain_pct", "mean_C_hours", "share_LFP_pct", "share_NCA_pct", "share_NMC_pct"]].to_string(index=False))
    print(f"\nR35 NESTED+STRAT COMPLETE in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
