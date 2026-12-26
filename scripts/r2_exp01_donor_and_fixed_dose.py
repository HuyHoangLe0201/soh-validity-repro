"""Round-2 Experiment 1 (Centerpiece P0/P1):
1. donor_cell_diversity.csv (+ donor_cell_diversity_gru.csv)
   Fixed row budget n_early, fixed late-life observation count n_late_draw = round(p_late * n_early),
   varying donor-cell fraction q_donor in {0.05, 0.10, 0.25, 0.50, 1.00} across
   p_late in {0.01, 0.05, 0.10} and 3 selection strategies:
     - Random (20 draws, LightGBM; 3 draws, GRU)
     - Group_balanced (10 draws, LightGBM)
     - Early_feature_diverse (5 farthest-point starts, LightGBM; 3 starts, GRU)
   Strict NO-replacement rule: infeasible exact-budget cells flagged explicitly.

2. fixed_cycle_dose_response.csv
   Fixed-cycle cutoff N_0 = {matr:350, hust:700, xjtu:150, tju:150}, D_early (<=N0) vs D_late (>N0)
   from non-target training cells, p_late in {0.00, 0.01, 0.05, 0.10, 0.25}, fixed budget n.
   LightGBM & Ridge (20 seeds) + GRU (3 seeds), uncapped paired recovery R(p).

3. late40_multiseed_controls_and_dose.csv
   Renamed controls F_N, E_n, R_n, S_n, E_N^* + late-40% dose-response
   p_late in {0.00, 0.01, 0.05, 0.10, 0.25, 0.40, 0.50} STRICTLY without replacement.
   LightGBM & Ridge: 20 subsampling seeds (+ 5-seed LGBM model-init check at p_late=0.05).
   GRU: 5 seeds on F_N, E_n, R_n, S_n, E_N^* and p_late in {0.00, 0.05, 0.10, 0.40}
   (+ init vs sampling SD decomposition at p_late=0.05).

All outputs strictly under scratch/new_results/major_rev_r2/.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
try:
    import torch
    import torch.nn as nn
    _NN_MODULE = nn.Module
except ImportError:  # optional PyTorch dependency for GRU routines
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _NN_MODULE = object
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev_r2"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS

DATASETS = ("matr", "hust", "xjtu", "tju")
STRIDES = {"matr": 4, "hust": 4, "xjtu": 1, "tju": 2}
L_SEQ = 10
BS_SEQ = 512
EPOCHS_SEQ = 12
LR_SEQ = 2e-3


def cell_folds(d: pd.DataFrame, seed: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.asarray(d["cell"].unique(), dtype=object).copy()
    rng.shuffle(u)
    return d["cell"].map({c: i % 5 for i, c in enumerate(u)}).values


def within_cell_quintiles(d: pd.DataFrame) -> np.ndarray:
    rk = d.groupby("cell")["cycle"].rank(method="first").values
    nc = d.groupby("cell")["cycle"].transform("size").values
    frac = (rk - 1) / np.maximum(nc - 1, 1)
    return np.clip(np.floor(frac * 5.0).astype(int), 0, 4)


def build_window_matrix(d: pd.DataFrame, L: int = L_SEQ) -> np.ndarray:
    order = np.lexsort((d["cycle"].values, d["cell"].values))
    cells_sorted = d["cell"].values[order]
    starts = np.r_[0, np.where(cells_sorted[1:] != cells_sorted[:-1])[0] + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(d)]))
    W = np.zeros((len(d), L), dtype=np.int32)
    idx_all = np.arange(len(d))
    for k in range(L):
        j = np.clip(idx_all - (L - 1 - k), 0, None)
        same = cells_sorted[j] == cells_sorted
        jj = np.where(same, j, first)
        W[order, k] = order[jj]
    return W


class GRUNet(_NN_MODULE):
    def __init__(self, f: int, h: int = 32):
        super().__init__()
        self.rnn = nn.GRU(f, h, batch_first=True)
        self.out = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.out(o[:, -1]).squeeze(-1)


def _worker_init():
    torch.set_num_threads(1)


def _build_lgbm_seed(seed: int):
    p = dict(DEFAULTS["LightGBM"])
    return lgb.LGBMRegressor(num_leaves=31, random_state=seed, verbose=-1, n_jobs=1, **p)


def _summarize_vec(vals: list[float] | np.ndarray) -> dict:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"mean": np.nan, "median": np.nan, "sd": np.nan, "iqr": np.nan, "q25": np.nan, "q75": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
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


def _draw_strat_quintiles(idx_full: np.ndarray, quint: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    buckets = [idx_full[quint[idx_full] == q] for q in range(5)]
    base = n_target // 5
    rem = n_target % 5
    caps = [len(b) for b in buckets]
    alloc = [min(caps[q], base + (1 if q < rem else 0)) for q in range(5)]
    shortfall = n_target - sum(alloc)
    if shortfall > 0:
        order = np.argsort([-(caps[q] - alloc[q]) for q in range(5)])
        for q in order:
            take = min(caps[q] - alloc[q], shortfall)
            alloc[q] += take
            shortfall -= take
            if shortfall == 0:
                break
    assert sum(alloc) == n_target
    return np.concatenate([rng.choice(buckets[q], size=alloc[q], replace=False) for q in range(5) if alloc[q] > 0])


def _select_donors(
    tr_cells: np.ndarray,
    n_donors: int,
    strategy: str,
    rng: np.random.Generator,
    cell_grp_map: dict,
    early_dist_mat: np.ndarray,
    cell_to_pos: dict,
    start_idx: int = 0,
) -> np.ndarray:
    u_cells = np.asarray(tr_cells, dtype=object)
    m = len(u_cells)
    if n_donors >= m:
        return u_cells.copy()
    if strategy == "Random":
        return rng.choice(u_cells, size=n_donors, replace=False)
    if strategy == "Group_balanced":
        groups = {}
        for c in u_cells:
            g = cell_grp_map[c]
            groups.setdefault(g, []).append(c)
        g_keys = sorted(groups.keys(), key=str)
        # Proportional quota with largest remainder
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
        # Handle any leftover due to rounding caps
        for oi, g in enumerate(g_keys):
            while rem > 0 and alloc[oi] < len(groups[g]):
                alloc[oi] += 1
                rem -= 1
        picked = []
        for g, k_take in zip(g_keys, alloc):
            if k_take > 0:
                arr = np.asarray(groups[g], dtype=object)
                picked.append(rng.choice(arr, size=k_take, replace=False))
        return np.concatenate(picked)
    if strategy == "Early_feature_diverse":
        pos = np.array([cell_to_pos[c] for c in u_cells], dtype=int)
        subD = early_dist_mat[np.ix_(pos, pos)]
        # Medoid-anchored deterministic starts: start_idx=0 medoid, 1=most central-next, etc.
        mean_d = subD.mean(axis=1)
        order_init = np.argsort(mean_d)
        # Pick diverse starting seeds spaced across centrality/extremes
        if start_idx == 0:
            first = int(order_init[-1])  # farthest outlier
        elif start_idx == 1:
            first = int(order_init[0])   # medoid
        else:
            step_pos = np.linspace(0, m - 1, 5, dtype=int)[start_idx % 5]
            first = int(order_init[step_pos])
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


def _compute_early_cell_dists(d: pd.DataFrame, feats: list[str], early_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    u_cells = sorted(d["cell"].unique().tolist(), key=str)
    cell_to_pos = {c: i for i, c in enumerate(u_cells)}
    em = d.loc[early_mask].groupby("cell")[feats].mean().reindex(u_cells)
    imp = SimpleImputer(strategy="median").fit_transform(em.values.astype(float))
    sc = StandardScaler().fit_transform(imp)
    diff = sc[:, None, :] - sc[None, :, :]
    D = np.sqrt(np.sum(diff ** 2, axis=2))
    return D, cell_to_pos


# ---------------------------------------------------------------------------
# PART 1: LATE-40% MULTI-SEED CONTROLS (F_N, E_n, R_n, S_n, E_N^*) + DOSE
# ---------------------------------------------------------------------------
def _eval_tab_fold_cache(d: pd.DataFrame, feats: list[str], late: np.ndarray, fold: np.ndarray):
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    early = ~late
    quint = within_cell_quintiles(d)
    f_info = []
    for k in range(5):
        te_c = fold == k
        tr_c = ~te_c
        f_info.append({
            "idx_full": np.where(tr_c)[0],
            "idx_early": np.where(tr_c & early)[0],
            "idx_late": np.where(tr_c & late)[0],
            "te_idx": np.where(te_c & late)[0],
            "tr_cells": np.unique(cells[tr_c]),
            "late_by_cell": {c: np.where(tr_c & late & (cells == c))[0] for c in np.unique(cells[tr_c])},
        })
    return X, y, cells, quint, f_info


def run_late40_multiseed_tab():
    t0 = time.time()
    print("=== 1A. LATE-40% MULTI-SEED CONTROLS (F_N, E_n, R_n, S_n, E_N^*) & DOSE (20 seeds) ===", flush=True)
    cfgs = ("F_N", "E_n", "R_n", "S_n", "E_N_star")
    p_lates = (0.00, 0.01, 0.05, 0.10, 0.25, 0.40, 0.50)
    ctrl_rows = []
    dose_rows = []
    init_rows = []

    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        late = late_mask(d)
        fold = cell_folds(d, seed=100)
        X, y, cells, quint, f_info = _eval_tab_fold_cache(d, feats, late, fold)

        for m in ("Ridge", "LightGBM"):
            # Baseline F_N and E_n (deterministic given fold & default seed=42)
            base_rmse = {}
            base_macro = {}
            base_n = {}
            for cname in ("F_N", "E_n"):
                pred = np.full(len(d), np.nan)
                ns = []
                for fi in f_info:
                    tr_idx = fi["idx_full"] if cname == "F_N" else fi["idx_early"]
                    ns.append(len(tr_idx))
                    pred[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                err = pred[late] - y[late]
                base_rmse[cname] = float(np.sqrt(np.mean(err ** 2)))
                base_macro[cname] = float(pd.DataFrame({"c": cells[late], "se": err ** 2}).groupby("c")["se"].mean().pow(0.5).mean())
                base_n[cname] = float(np.mean(ns))
                ctrl_rows.append({
                    "dataset": ds, "model": m, "config": cname, "n_seeds": 1,
                    "train_n_mean": round(base_n[cname], 1),
                    "with_replacement_flag": False,
                    "rmse_mean": round(base_rmse[cname], 4), "rmse_median": round(base_rmse[cname], 4),
                    "rmse_sd": 0.0, "rmse_iqr": 0.0,
                    "rmse_ci_lo": round(base_rmse[cname], 4), "rmse_ci_hi": round(base_rmse[cname], 4),
                    "macro_rmse_mean": round(base_macro[cname], 4),
                })

            # Stochastic controls R_n, S_n, E_N_star (20 seeds)
            n_seeds = 20
            for cname in ("R_n", "S_n", "E_N_star"):
                rmses, macros, ns = [], [], []
                for s in range(n_seeds):
                    pred = np.full(len(d), np.nan)
                    fns = []
                    for k, fi in enumerate(f_info):
                        rng = np.random.default_rng(10000 + s * 100 + k)
                        n_e = len(fi["idx_early"])
                        n_f = len(fi["idx_full"])
                        if cname == "R_n":
                            tr_idx = rng.choice(fi["idx_full"], size=n_e, replace=False)
                        elif cname == "S_n":
                            tr_idx = _draw_strat_quintiles(fi["idx_full"], quint, n_e, rng)
                        else:
                            extra = n_f - n_e
                            add = rng.choice(fi["idx_early"], size=extra, replace=True)
                            tr_idx = np.concatenate([fi["idx_early"], add])
                        fns.append(len(tr_idx))
                        pred[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    err = pred[late] - y[late]
                    rmses.append(float(np.sqrt(np.mean(err ** 2))))
                    macros.append(float(pd.DataFrame({"c": cells[late], "se": err ** 2}).groupby("c")["se"].mean().pow(0.5).mean()))
                    ns.append(float(np.mean(fns)))
                sv = _summarize_vec(rmses)
                ctrl_rows.append({
                    "dataset": ds, "model": m, "config": cname, "n_seeds": n_seeds,
                    "train_n_mean": round(float(np.mean(ns)), 1),
                    "with_replacement_flag": bool(cname == "E_N_star"),
                    "rmse_mean": round(sv["mean"], 4), "rmse_median": round(sv["median"], 4),
                    "rmse_sd": round(sv["sd"], 4), "rmse_iqr": round(sv["iqr"], 4),
                    "rmse_ci_lo": round(sv["ci_lo"], 4), "rmse_ci_hi": round(sv["ci_hi"], 4),
                    "macro_rmse_mean": round(float(np.mean(macros)), 4),
                })

            # Dose-response (20 seeds, STRICT no replacement)
            gap = base_rmse["E_n"] - base_rmse["F_N"]
            for pl in p_lates:
                ns_use = 1 if pl == 0.0 else n_seeds
                rmses, macros, recs, fns, rep_any = [], [], [], [], False
                for s in range(ns_use):
                    pred = np.full(len(d), np.nan)
                    nl_f, ne_f = [], []
                    for k, fi in enumerate(f_info):
                        n_budget = len(fi["idx_early"])
                        n_l = int(round(pl * n_budget))
                        n_e = n_budget - n_l
                        assert n_l <= len(fi["idx_late"]), f"Replacement would trigger: {ds} p={pl} k={k} need={n_l} avail={len(fi['idx_late'])}"
                        assert n_e <= len(fi["idx_early"])
                        rng = np.random.default_rng(20000 + int(round(pl * 100)) * 1000 + s * 10 + k)
                        de = rng.choice(fi["idx_early"], size=n_e, replace=False) if n_e > 0 else np.array([], dtype=int)
                        dl = rng.choice(fi["idx_late"], size=n_l, replace=False) if n_l > 0 else np.array([], dtype=int)
                        tr_idx = np.concatenate([de, dl])
                        assert len(tr_idx) == len(np.unique(tr_idx)), "Duplicate training rows detected!"
                        ne_f.append(n_e); nl_f.append(n_l)
                        pred[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    err = pred[late] - y[late]
                    rm = float(np.sqrt(np.mean(err ** 2)))
                    rmses.append(rm)
                    macros.append(float(pd.DataFrame({"c": cells[late], "se": err ** 2}).groupby("c")["se"].mean().pow(0.5).mean()))
                    # UNCAPPED paired recovery
                    rec = 100.0 * (base_rmse["E_n"] - rm) / gap if abs(gap) > 1e-12 else np.nan
                    recs.append(rec)
                    fns.append(float(np.mean(ne_f) + np.mean(nl_f)))
                sr = _summarize_vec(rmses)
                sc_rec = _summarize_vec(recs)
                dose_rows.append({
                    "dataset": ds, "model": m, "p_late": pl, "n_seeds": ns_use,
                    "train_n_mean": round(float(np.mean(fns)), 1),
                    "with_replacement_flag": bool(rep_any),
                    "rmse_mean": round(sr["mean"], 4), "rmse_median": round(sr["median"], 4),
                    "rmse_sd": round(sr["sd"], 4), "rmse_iqr": round(sr["iqr"], 4),
                    "rmse_ci_lo": round(sr["ci_lo"], 4), "rmse_ci_hi": round(sr["ci_hi"], 4),
                    "macro_rmse_mean": round(float(np.mean(macros)), 4),
                    "rec_mean_pct": round(sc_rec["mean"], 2),
                    "rec_median_pct": round(sc_rec["median"], 2),
                    "rec_sd_pct": round(sc_rec["sd"], 2),
                    "rec_iqr_pct": round(sc_rec["iqr"], 2),
                    "rec_ci_lo_pct": round(sc_rec["ci_lo"], 2),
                    "rec_ci_hi_pct": round(sc_rec["ci_hi"], 2),
                    "E_n_ref": round(base_rmse["E_n"], 4),
                    "F_N_ref": round(base_rmse["F_N"], 4),
                })
            r05 = dose_rows[-5]  # p_late=0.05
            print(
                f"  [L40] {ds:4s} {m:8s}: E_n={base_rmse['E_n']:.3f} F_N={base_rmse['F_N']:.3f} | "
                f"p=5%: RMSE={r05['rmse_median']:.3f} rec={r05['rec_median_pct']:.1f}% [{r05['rec_ci_lo_pct']:.1f},{r05['rec_ci_hi_pct']:.1f}] | "
                f"p=50%: rep={dose_rows[-1]['with_replacement_flag']} rec={dose_rows[-1]['rec_median_pct']:.1f}%",
                flush=True,
            )

            # Separate LGBM model-init variance check at fixed subsample seed s=0, p_late=0.05
            if m == "LightGBM":
                init_rmses = []
                fixed_tr = []
                for k, fi in enumerate(f_info):
                    n_budget = len(fi["idx_early"])
                    n_l = int(round(0.05 * n_budget))
                    n_e = n_budget - n_l
                    rng = np.random.default_rng(20000 + 5 * 1000 + 0 * 10 + k)
                    de = rng.choice(fi["idx_early"], size=n_e, replace=False)
                    dl = rng.choice(fi["idx_late"], size=n_l, replace=False)
                    fixed_tr.append(np.concatenate([de, dl]))
                for iseed in (42, 101, 202, 303, 404):
                    pred = np.full(len(d), np.nan)
                    for k, fi in enumerate(f_info):
                        tr_idx = fixed_tr[k]
                        pred[fi["te_idx"]] = _build_lgbm_seed(iseed).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                    init_rmses.append(float(np.sqrt(np.mean((pred[late] - y[late]) ** 2))))
                init_sd = float(np.std(init_rmses, ddof=1))
                init_rows.append({
                    "dataset": ds, "model": "LightGBM", "p_late": 0.05,
                    "subsample_sd_20": r05["rmse_sd"], "model_init_sd_5": round(init_sd, 5),
                })

    pd.DataFrame(ctrl_rows).to_csv(OUT / "late40_multiseed_controls.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(OUT / "late40_multiseed_dose.csv", index=False)
    pd.DataFrame(init_rows).to_csv(OUT / "late40_lgbm_variance_split.csv", index=False)
    print(f"Step 1A done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# PART 2: DONOR-CELL DIVERSITY (LIGHTGBM)
# ---------------------------------------------------------------------------
def run_donor_cell_diversity_tab():
    t0 = time.time()
    print("=== 1B. DONOR-CELL DIVERSITY AT FIXED LATE-LIFE ROW BUDGET (LightGBM) ===", flush=True)
    p_lates = (0.01, 0.05, 0.10)
    q_donors = (0.05, 0.10, 0.25, 0.50, 1.00)
    strategies = ("Random", "Group_balanced", "Early_feature_diverse")
    rows = []

    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        late = late_mask(d)
        early = ~late
        fold = cell_folds(d, seed=100)
        X, y, cells, _, f_info = _eval_tab_fold_cache(d, feats, late, fold)
        D_early, c2pos = _compute_early_cell_dists(d, feats, early)
        # Group mapping: on MATR use batch (grp) to avoid tiny 1-cell policy strata
        cell_grp_map = d.groupby("cell")["grp"].first().to_dict()

        # Baseline F_N and E_n (identical fold split)
        p_f = np.full(len(d), np.nan)
        p_e = np.full(len(d), np.nan)
        for fi in f_info:
            p_f[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
            p_e[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
        r_full = float(np.sqrt(np.mean((p_f[late] - y[late]) ** 2)))
        r_early = float(np.sqrt(np.mean((p_e[late] - y[late]) ** 2)))
        gap = r_early - r_full

        for pl in p_lates:
            for qd in q_donors:
                for strat in strategies:
                    n_draws = 20 if strat == "Random" else (10 if strat == "Group_balanced" else 5)
                    # Deterministic exact case when qd == 1.00: still average 20/10/5 row subsamples?
                    # For Early_feature_diverse at qd==1.00 row draws vary across 5 seeds.
                    exact_rmses, exact_recs, cap_rmses, cap_recs = [], [], [], []
                    avail_l_list, req_l_list, nd_list = [], [], []
                    n_feasible_draws = 0

                    for s in range(n_draws):
                        pred_ex = np.full(len(d), np.nan)
                        pred_cap = np.full(len(d), np.nan)
                        draw_ok = True
                        f_nd, f_av, f_rq = [], [], []
                        for k, fi in enumerate(f_info):
                            rng = np.random.default_rng(30000 + int(pl * 100) * 10000 + int(qd * 100) * 100 + s * 7 + k)
                            n_budget = len(fi["idx_early"])
                            n_late_req = int(round(pl * n_budget))
                            n_tr_c = len(fi["tr_cells"])
                            n_don = max(1, int(round(qd * n_tr_c)))
                            n_don = min(n_don, n_tr_c)
                            donors = _select_donors(
                                fi["tr_cells"], n_don, strat, rng, cell_grp_map, D_early, c2pos, start_idx=s
                            )
                            avail_idx = np.concatenate([fi["late_by_cell"][c] for c in donors if len(fi["late_by_cell"][c]) > 0])
                            f_nd.append(n_don); f_av.append(len(avail_idx)); f_rq.append(n_late_req)

                            if len(avail_idx) >= n_late_req:
                                n_early_draw = n_budget - n_late_req
                                de = rng.choice(fi["idx_early"], size=n_early_draw, replace=False)
                                dl = rng.choice(avail_idx, size=n_late_req, replace=False)
                                tr_idx = np.concatenate([de, dl])
                                p_hat = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                                pred_ex[fi["te_idx"]] = p_hat
                                pred_cap[fi["te_idx"]] = p_hat
                            else:
                                draw_ok = False
                                # Capped no-replacement fallback (clearly separated column!)
                                n_late_cap = len(avail_idx)
                                n_early_cap = n_budget - n_late_cap
                                de = rng.choice(fi["idx_early"], size=n_early_cap, replace=False)
                                tr_cap = np.concatenate([de, avail_idx])
                                pred_cap[fi["te_idx"]] = build_n1("LightGBM", DEFAULTS["LightGBM"]).fit(X[tr_cap], y[tr_cap]).predict(X[fi["te_idx"]])

                        nd_list.append(float(np.mean(f_nd)))
                        avail_l_list.append(float(np.mean(f_av)))
                        req_l_list.append(float(np.mean(f_rq)))

                        rm_c = float(np.sqrt(np.mean((pred_cap[late] - y[late]) ** 2)))
                        cap_rmses.append(rm_c)
                        cap_recs.append(100.0 * (r_early - rm_c) / gap)
                        if draw_ok:
                            n_feasible_draws += 1
                            rm_e = float(np.sqrt(np.mean((pred_ex[late] - y[late]) ** 2)))
                            exact_rmses.append(rm_e)
                            exact_recs.append(100.0 * (r_early - rm_e) / gap)

                    feas_frac = n_feasible_draws / n_draws
                    feasible_all = (n_feasible_draws == n_draws)
                    sr_ex = _summarize_vec(exact_rmses)
                    sc_ex = _summarize_vec(exact_recs)
                    sr_cp = _summarize_vec(cap_rmses)
                    sc_cp = _summarize_vec(cap_recs)
                    rows.append({
                        "dataset": ds, "model": "LightGBM", "p_late": pl, "q_donor": qd,
                        "strategy": strat, "n_draws": n_draws,
                        "n_feasible_draws": n_feasible_draws,
                        "feasible_exact_budget": bool(feasible_all),
                        "feasible_frac": round(feas_frac, 3),
                        "n_donor_cells_mean": round(float(np.mean(nd_list)), 1),
                        "avail_late_rows_mean": round(float(np.mean(avail_l_list)), 1),
                        "req_late_rows_mean": round(float(np.mean(req_l_list)), 1),
                        "rmse_median": round(sr_ex["median"], 4) if np.isfinite(sr_ex["median"]) else np.nan,
                        "rmse_mean": round(sr_ex["mean"], 4) if np.isfinite(sr_ex["mean"]) else np.nan,
                        "rmse_iqr": round(sr_ex["iqr"], 4) if np.isfinite(sr_ex["iqr"]) else np.nan,
                        "rmse_ci_lo": round(sr_ex["ci_lo"], 4) if np.isfinite(sr_ex["ci_lo"]) else np.nan,
                        "rmse_ci_hi": round(sr_ex["ci_hi"], 4) if np.isfinite(sr_ex["ci_hi"]) else np.nan,
                        "recovery_median_pct": round(sc_ex["median"], 2) if np.isfinite(sc_ex["median"]) else np.nan,
                        "recovery_iqr_pct": round(sc_ex["iqr"], 2) if np.isfinite(sc_ex["iqr"]) else np.nan,
                        "recovery_ci_lo_pct": round(sc_ex["ci_lo"], 2) if np.isfinite(sc_ex["ci_lo"]) else np.nan,
                        "recovery_ci_hi_pct": round(sc_ex["ci_hi"], 2) if np.isfinite(sc_ex["ci_hi"]) else np.nan,
                        "capped_no_replace_rmse_med": round(sr_cp["median"], 4),
                        "capped_no_replace_rec_med_pct": round(sc_cp["median"], 2),
                        "E_n_ref": round(r_early, 4), "F_N_ref": round(r_full, 4),
                    })
            # Print compact summary for p_late=0.05
            if abs(pl - 0.05) < 1e-6:
                sub = [r for r in rows if r["dataset"] == ds and abs(r["p_late"] - 0.05) < 1e-6 and r["strategy"] == "Random"]
                print(
                    f"  [DON] {ds:4s} p=5% Random: "
                    + " | ".join(
                        f"q={r['q_donor']:.2f}({int(round(r['n_donor_cells_mean']))}c):"
                        + (f"{r['recovery_median_pct']:.1f}%[{r['recovery_ci_lo_pct']:.0f},{r['recovery_ci_hi_pct']:.0f}]" if r["feasible_exact_budget"] else f"INFEAS(f={r['n_feasible_draws']}/{r['n_draws']},cap={r['capped_no_replace_rec_med_pct']:.0f}%)")
                        for r in sub
                    ),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "donor_cell_diversity.csv", index=False)
    print(f"Step 1B done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# PART 3: FIXED-CYCLE N_0 DOSE-RESPONSE (TABULAR 20 SEEDS)
# ---------------------------------------------------------------------------
def run_fixed_cycle_dose_tab():
    t0 = time.time()
    print("=== 1C. FIXED-CYCLE N_0 COVERAGE DOSE-RESPONSE (Ridge & LightGBM, 20 seeds) ===", flush=True)
    p_lates = (0.00, 0.01, 0.05, 0.10, 0.25)
    rows = []

    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        n0 = CUTOFFS[ds]
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        early_m = (d["cycle"] <= n0).values
        late_m = (d["cycle"] > n0).values
        fold = cell_folds(d, seed=100)

        f_info = []
        for k in range(5):
            te_c = fold == k
            tr_c = ~te_c
            f_info.append({
                "idx_full": np.where(tr_c)[0],
                "idx_early": np.where(tr_c & early_m)[0],
                "idx_late": np.where(tr_c & late_m)[0],
                "te_idx": np.where(te_c & late_m)[0],
            })

        for m in ("Ridge", "LightGBM"):
            p_f = np.full(len(d), np.nan)
            p_e = np.full(len(d), np.nan)
            for fi in f_info:
                if len(fi["te_idx"]) == 0:
                    continue
                p_f[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[fi["idx_full"]], y[fi["idx_full"]]).predict(X[fi["te_idx"]])
                p_e[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[fi["idx_early"]], y[fi["idx_early"]]).predict(X[fi["te_idx"]])
            r_full = float(np.sqrt(np.mean((p_f[late_m] - y[late_m]) ** 2)))
            r_early = float(np.sqrt(np.mean((p_e[late_m] - y[late_m]) ** 2)))
            gap = r_early - r_full

            for pl in p_lates:
                n_seeds = 1 if pl == 0.0 else 20
                feas = all(int(round(pl * len(fi["idx_early"]))) <= len(fi["idx_late"]) for fi in f_info)
                rmses, recs, fns = [], [], []
                if feas:
                    for s in range(n_seeds):
                        pred = np.full(len(d), np.nan)
                        ns_l = []
                        for k, fi in enumerate(f_info):
                            if len(fi["te_idx"]) == 0:
                                continue
                            nb = len(fi["idx_early"])
                            nl = int(round(pl * nb))
                            ne = nb - nl
                            rng = np.random.default_rng(40000 + int(pl * 100) * 1000 + s * 10 + k)
                            de = rng.choice(fi["idx_early"], size=ne, replace=False) if ne > 0 else np.array([], dtype=int)
                            dl = rng.choice(fi["idx_late"], size=nl, replace=False) if nl > 0 else np.array([], dtype=int)
                            tr_idx = np.concatenate([de, dl])
                            ns_l.append(len(tr_idx))
                            pred[fi["te_idx"]] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[fi["te_idx"]])
                        rm = float(np.sqrt(np.mean((pred[late_m] - y[late_m]) ** 2)))
                        rmses.append(rm)
                        recs.append(100.0 * (r_early - rm) / gap if abs(gap) > 1e-12 else np.nan)
                        fns.append(float(np.mean(ns_l)))
                sr = _summarize_vec(rmses)
                sc = _summarize_vec(recs)
                rows.append({
                    "dataset": ds, "N0": n0, "model": m, "p_late": pl, "n_seeds": n_seeds,
                    "feasible_no_replace": bool(feas),
                    "train_n_mean": round(float(np.mean(fns)), 1) if fns else np.nan,
                    "rmse_median": round(sr["median"], 4), "rmse_mean": round(sr["mean"], 4),
                    "rmse_iqr": round(sr["iqr"], 4), "rmse_ci_lo": round(sr["ci_lo"], 4), "rmse_ci_hi": round(sr["ci_hi"], 4),
                    "rec_median_pct": round(sc["median"], 2), "rec_iqr_pct": round(sc["iqr"], 2),
                    "rec_ci_lo_pct": round(sc["ci_lo"], 2), "rec_ci_hi_pct": round(sc["ci_hi"], 2),
                    "E_n_ref": round(r_early, 4), "F_N_ref": round(r_full, 4),
                })
            sub = [r for r in rows if r["dataset"] == ds and r["model"] == m]
            print(
                f"  [FIX] {ds:4s} N0={n0:3d} {m:8s}: E_n={r_early:.2f} F_N={r_full:.2f} | "
                + " | ".join(f"p={r['p_late']:.2f}:{r['rmse_median']:.2f}({r['rec_median_pct']:.0f}%)" if r["feasible_no_replace"] else f"p={r['p_late']:.2f}:INFEAS" for r in sub),
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "fixed_cycle_dose_response_tab.csv", index=False)
    print(f"Step 1C done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# PART 4: GRU CONFIRMATION (5-SEED LATE-40, 3-SEED FIXED N0, 3-SEED DONOR)
# ---------------------------------------------------------------------------
def _gru_worker(job: dict) -> dict:
    torch.set_num_threads(1)
    ds = job["ds"]
    kind = job["kind"]
    tag = job["tag"]
    seed = job["seed"]
    init_seed = job.get("init_seed", seed)

    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X0 = d[feats].values.astype(np.float64)
    y0 = d["SOH_rated"].values.astype(np.float64)
    cells = d["cell"].values
    fold = cell_folds(d, seed=100)
    W_np = build_window_matrix(d, L_SEQ)
    W = torch.from_numpy(W_np)
    st = STRIDES[ds]
    stride_mask = (np.arange(len(d)) % st) == 0

    if kind in ("L40_CTRL", "L40_DOSE", "DONOR", "L40_INIT_VAR"):
        late = late_mask(d)
        early = ~late
        quint = within_cell_quintiles(d)
    else:
        n0 = CUTOFFS[ds]
        early = (d["cycle"] <= n0).values
        late = (d["cycle"] > n0).values
        quint = None

    D_early, c2pos = _compute_early_cell_dists(d, feats, early) if kind == "DONOR" else (None, None)
    cell_grp_map = d.groupby("cell")["grp"].first().to_dict() if kind == "DONOR" else None

    pred = np.full(len(d), np.nan, dtype=np.float64)
    feasible = True
    f_ns = []

    for k in range(5):
        te_c = fold == k
        tr_c = ~te_c
        idx_full = np.where(tr_c & stride_mask)[0]
        idx_early = np.where(tr_c & early & stride_mask)[0]
        idx_late = np.where(tr_c & late & stride_mask)[0]
        te_idx = np.where(te_c & late)[0]
        if len(te_idx) == 0:
            continue
        rng = np.random.default_rng(70000 + seed * 1000 + k * 17 + (hash(f"{kind}_{tag}") % 997))

        if kind == "L40_CTRL":
            if tag == "F_N":
                tr_idx = idx_full
            elif tag == "E_n":
                tr_idx = idx_early
            elif tag == "R_n":
                tr_idx = rng.choice(idx_full, size=len(idx_early), replace=False)
            elif tag == "S_n":
                tr_idx = _draw_strat_quintiles(idx_full, quint, len(idx_early), rng)
            elif tag == "E_N_star":
                add = rng.choice(idx_early, size=len(idx_full) - len(idx_early), replace=True)
                tr_idx = np.concatenate([idx_early, add])
            else:
                raise ValueError(tag)
        elif kind in ("L40_DOSE", "FIX_DOSE", "L40_INIT_VAR"):
            pl = float(tag)
            nb = len(idx_early)
            nl = int(round(pl * nb))
            ne = nb - nl
            if nl > len(idx_late):
                feasible = False
                break
            de = rng.choice(idx_early, size=ne, replace=False) if ne > 0 else np.array([], dtype=int)
            dl = rng.choice(idx_late, size=nl, replace=False) if nl > 0 else np.array([], dtype=int)
            tr_idx = np.concatenate([de, dl])
        elif kind == "DONOR":
            pl, qd, strat = job["p_late"], job["q_donor"], job["strategy"]
            nb = len(idx_early)
            nl = int(round(pl * nb))
            tr_cells = np.unique(cells[tr_c])
            n_don = max(1, min(len(tr_cells), int(round(qd * len(tr_cells)))))
            donors = _select_donors(tr_cells, n_don, strat, rng, cell_grp_map, D_early, c2pos, start_idx=seed)
            avail = idx_late[np.isin(cells[idx_late], donors)]
            if len(avail) < nl:
                feasible = False
                break
            de = rng.choice(idx_early, size=nb - nl, replace=False)
            dl = rng.choice(avail, size=nl, replace=False) if nl > 0 else np.array([], dtype=int)
            tr_idx = np.concatenate([de, dl])
        else:
            raise ValueError(kind)

        f_ns.append(len(tr_idx))
        imp = SimpleImputer(strategy="median").fit(X0[tr_idx])
        Xi = imp.transform(X0)
        mu = Xi[tr_idx].mean(axis=0)
        sd = Xi[tr_idx].std(axis=0) + 1e-8
        X = torch.tensor((Xi - mu) / sd, dtype=torch.float32)
        ym = float(y0[tr_idx].mean())
        ys = float(y0[tr_idx].std() + 1e-8)
        y_t = torch.tensor((y0 - ym) / ys, dtype=torch.float32)

        torch.manual_seed(init_seed * 10 + k)
        net = GRUNet(X.shape[1], h=32)
        opt = torch.optim.Adam(net.parameters(), lr=LR_SEQ)
        rng_ep = np.random.default_rng(init_seed * 10 + k)
        for _ in range(EPOCHS_SEQ):
            net.train()
            perm = rng_ep.permutation(tr_idx)
            for b in range(0, len(perm), BS_SEQ):
                ib = torch.from_numpy(perm[b : b + BS_SEQ])
                loss = nn.functional.mse_loss(net(X[W[ib]]), y_t[ib])
                opt.zero_grad()
                loss.backward()
                opt.step()

        net.eval()
        outs = []
        with torch.no_grad():
            for b in range(0, len(te_idx), 4096):
                ib = torch.from_numpy(te_idx[b : b + 4096])
                outs.append(net(X[W[ib]]).numpy())
        pred[te_idx] = np.concatenate(outs) * ys + ym

    if not feasible:
        return {**job, "feasible": False, "pooled_rmse": np.nan, "train_n_mean": np.nan}
    err = pred[late] - y0[late]
    rm = float(np.sqrt(np.mean(err ** 2)))
    return {**job, "feasible": True, "pooled_rmse": rm, "train_n_mean": float(np.mean(f_ns))}


def run_gru_suite():
    t0 = time.time()
    print("=== 1D. GRU CONFIRMATION SUITE (6 workers, torch threads=1) ===", flush=True)
    jobs = []
    for ds in DATASETS:
        # 5-seed late-40 controls
        for cfg in ("F_N", "E_n", "R_n", "S_n", "E_N_star"):
            for s in range(5):
                jobs.append({"ds": ds, "kind": "L40_CTRL", "tag": cfg, "seed": s, "init_seed": s})
        # 5-seed late-40 dose at key points (0.05, 0.10, 0.40; 0.00 reuses E_n)
        for pl in ("0.05", "0.10", "0.40"):
            for s in range(5):
                jobs.append({"ds": ds, "kind": "L40_DOSE", "tag": pl, "seed": s, "init_seed": s})
        # Init-only variance check at p_late=0.05 (fixed subsample seed=0, varying init_seed 0..4)
        for init_s in range(1, 5):
            jobs.append({"ds": ds, "kind": "L40_INIT_VAR", "tag": "0.05", "seed": 0, "init_seed": init_s})
        # 3-seed fixed-cycle N_0 dose (use tag='F_N' via FIX_CTRL? handle via L40? add clean FIX_FULL tag? use FIX_DOSE? wait: handle FIX_FULL in caller!)
        # 3-seed donor-cell diversity at p_late=0.05, q_donor in (0.10, 0.25, 0.50, 1.00)
        for qd in (0.10, 0.25, 0.50, 1.00):
            for strat in ("Random", "Early_feature_diverse"):
                for s in range(3):
                    jobs.append({
                        "ds": ds, "kind": "DONOR", "tag": f"p05_q{int(qd*100)}_{strat}",
                        "seed": s, "init_seed": s, "p_late": 0.05, "q_donor": qd, "strategy": strat,
                    })
        # Also p_late=0.01, q_donor=0.05 Random (3 seeds)
        for s in range(3):
            jobs.append({
                "ds": ds, "kind": "DONOR", "tag": "p01_q05_Random",
                "seed": s, "init_seed": s, "p_late": 0.01, "q_donor": 0.05, "strategy": "Random",
            })
        # Fixed-cycle N_0 dose (0.00, 0.05, 0.10, 0.25) + 100% baseline handled below
        for pl in ("0.00", "0.05", "0.10", "0.25"):
            for s in range(3):
                jobs.append({"ds": ds, "kind": "FIX_DOSE", "tag": pl, "seed": s, "init_seed": s})

    print(f"Dispatching {len(jobs)} GRU jobs across 6 workers...", flush=True)
    raw = []
    with ProcessPoolExecutor(max_workers=6, initializer=_worker_init) as ex:
        futs = [ex.submit(_gru_worker, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            raw.append(res)
            done += 1
            if done % 30 == 0 or done == len(jobs):
                print(f"  GRU progress: {done}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    rdf = pd.DataFrame(raw)
    rdf.to_csv(OUT / "gru_round2_raw.csv", index=False)

    # Also run quick GRU F_N on fixed-cycle N_0 (actually full non-target train equals L40 F_N except test mask is >N0; add separate helper!)
    fix_fn_jobs = [{"ds": ds, "kind": "FIX_FULL", "tag": "F_N", "seed": s, "init_seed": s} for ds in DATASETS for s in range(3)]
    fix_fn_raw = []
    with ProcessPoolExecutor(max_workers=6, initializer=_worker_init) as ex:
        for res in ex.map(_gru_fix_full, fix_fn_jobs):
            fix_fn_raw.append(res)
    fdf_fn = pd.DataFrame(fix_fn_raw)
    fdf_fn.to_csv(OUT / "gru_fixed_full_raw.csv", index=False)

    # Aggregate late-40 controls & dose
    ctrl_agg, dose_agg, init_agg = [], [], []
    for ds in DATASETS:
        sub_c = rdf[(rdf["ds"] == ds) & (rdf["kind"] == "L40_CTRL")]
        e_by_s = sub_c[sub_c["tag"] == "E_n"].set_index("seed")["pooled_rmse"].to_dict()
        f_by_s = sub_c[sub_c["tag"] == "F_N"].set_index("seed")["pooled_rmse"].to_dict()
        for cfg in ("F_N", "E_n", "R_n", "S_n", "E_N_star"):
            g = sub_c[sub_c["tag"] == cfg]
            sv = _summarize_vec(g["pooled_rmse"].values)
            ctrl_agg.append({
                "dataset": ds, "model": "GRU", "config": cfg, "n_seeds": len(g),
                "train_n_mean": round(float(g["train_n_mean"].mean()), 1),
                "with_replacement_flag": bool(cfg == "E_N_star"),
                "rmse_mean": round(sv["mean"], 4), "rmse_median": round(sv["median"], 4),
                "rmse_sd": round(sv["sd"], 4), "rmse_iqr": round(sv["iqr"], 4),
                "rmse_ci_lo": round(sv["ci_lo"], 4), "rmse_ci_hi": round(sv["ci_hi"], 4),
                "macro_rmse_mean": np.nan,
            })
        sub_d = rdf[(rdf["ds"] == ds) & (rdf["kind"] == "L40_DOSE")]
        for pl in ("0.00", "0.05", "0.10", "0.40"):
            if pl == "0.00":
                g = sub_c[sub_c["tag"] == "E_n"]
            else:
                g = sub_d[sub_d["tag"] == pl]
            recs = [100.0 * (e_by_s[int(r["seed"])] - float(r["pooled_rmse"])) / (e_by_s[int(r["seed"])] - f_by_s[int(r["seed"])]) for _, r in g.iterrows()]
            sr = _summarize_vec(g["pooled_rmse"].values)
            sc = _summarize_vec(recs)
            dose_agg.append({
                "dataset": ds, "model": "GRU", "p_late": float(pl), "n_seeds": len(g),
                "train_n_mean": round(float(g["train_n_mean"].mean()), 1),
                "with_replacement_flag": False,
                "rmse_mean": round(sr["mean"], 4), "rmse_median": round(sr["median"], 4),
                "rmse_sd": round(sr["sd"], 4), "rmse_iqr": round(sr["iqr"], 4),
                "rmse_ci_lo": round(sr["ci_lo"], 4), "rmse_ci_hi": round(sr["ci_hi"], 4),
                "macro_rmse_mean": np.nan,
                "rec_mean_pct": round(sc["mean"], 2), "rec_median_pct": round(sc["median"], 2),
                "rec_sd_pct": round(sc["sd"], 2), "rec_iqr_pct": round(sc["iqr"], 2),
                "rec_ci_lo_pct": round(sc["ci_lo"], 2), "rec_ci_hi_pct": round(sc["ci_hi"], 2),
                "E_n_ref": round(float(np.mean(list(e_by_s.values()))), 4),
                "F_N_ref": round(float(np.mean(list(f_by_s.values()))), 4),
            })
        # Init variance check
        iv = rdf[(rdf["ds"] == ds) & (rdf["kind"] == "L40_INIT_VAR")]["pooled_rmse"].values.tolist()
        s0_val = sub_d[(sub_d["tag"] == "0.05") & (sub_d["seed"] == 0)]["pooled_rmse"].values.tolist()
        all_init = s0_val + iv
        comb_sd = float(sub_d[sub_d["tag"] == "0.05"]["pooled_rmse"].std(ddof=1))
        init_sd = float(np.std(all_init, ddof=1)) if len(all_init) > 1 else 0.0
        init_agg.append({"dataset": ds, "model": "GRU", "p_late": 0.05, "subsample_plus_init_sd_5": round(comb_sd, 5), "init_only_sd_5": round(init_sd, 5)})

    # Combine with tabular
    ctrl_tab = pd.read_csv(OUT / "late40_multiseed_controls.csv")
    pd.concat([ctrl_tab, pd.DataFrame(ctrl_agg)], ignore_index=True).to_csv(OUT / "late40_multiseed_controls_all.csv", index=False)
    dose_tab = pd.read_csv(OUT / "late40_multiseed_dose.csv")
    pd.concat([dose_tab, pd.DataFrame(dose_agg)], ignore_index=True).to_csv(OUT / "late40_multiseed_dose_all.csv", index=False)
    pd.DataFrame(init_agg).to_csv(OUT / "late40_gru_variance_split.csv", index=False)

    # Aggregate Donor-cell GRU
    don_agg = []
    for ds in DATASETS:
        sub_c = rdf[(rdf["ds"] == ds) & (rdf["kind"] == "L40_CTRL")]
        e_by_s = sub_c[sub_c["tag"] == "E_n"].set_index("seed")["pooled_rmse"].to_dict()
        f_by_s = sub_c[sub_c["tag"] == "F_N"].set_index("seed")["pooled_rmse"].to_dict()
        sd_don = rdf[(rdf["ds"] == ds) & (rdf["kind"] == "DONOR")]
        for (pl, qd, strat), g in sd_don.groupby(["p_late", "q_donor", "strategy"]):
            gf = g[g["feasible"] == True]
            if len(gf) == 0:
                don_agg.append({
                    "dataset": ds, "model": "GRU", "p_late": pl, "q_donor": qd, "strategy": strat,
                    "n_draws": len(g), "n_feasible_draws": 0, "feasible_exact_budget": False,
                    "rmse_median": np.nan, "recovery_median_pct": np.nan, "recovery_ci_lo_pct": np.nan, "recovery_ci_hi_pct": np.nan,
                })
                continue
            recs = [100.0 * (e_by_s[int(r["seed"])] - float(r["pooled_rmse"])) / (e_by_s[int(r["seed"])] - f_by_s[int(r["seed"])]) for _, r in gf.iterrows()]
            sr = _summarize_vec(gf["pooled_rmse"].values)
            sc = _summarize_vec(recs)
            don_agg.append({
                "dataset": ds, "model": "GRU", "p_late": pl, "q_donor": qd, "strategy": strat,
                "n_draws": len(g), "n_feasible_draws": len(gf), "feasible_exact_budget": (len(gf) == len(g)),
                "rmse_median": round(sr["median"], 4), "rmse_mean": round(sr["mean"], 4),
                "rmse_iqr": round(sr["iqr"], 4), "recovery_median_pct": round(sc["median"], 2),
                "recovery_iqr_pct": round(sc["iqr"], 2), "recovery_ci_lo_pct": round(sc["ci_lo"], 2),
                "recovery_ci_hi_pct": round(sc["ci_hi"], 2),
            })
    pd.DataFrame(don_agg).to_csv(OUT / "donor_cell_diversity_gru.csv", index=False)

    # Aggregate Fixed-cycle GRU
    fix_agg = []
    for ds in DATASETS:
        n0 = CUTOFFS[ds]
        f_by_s = fdf_fn[fdf_fn["ds"] == ds].set_index("seed")["pooled_rmse"].to_dict()
        sdf = rdf[(rdf["ds"] == ds) & (rdf["kind"] == "FIX_DOSE")]
        e_by_s = sdf[sdf["tag"] == "0.00"].set_index("seed")["pooled_rmse"].to_dict()
        for pl in ("0.00", "0.05", "0.10", "0.25"):
            g = sdf[sdf["tag"] == pl]
            gf = g[g["feasible"] == True]
            if len(gf) == 0:
                fix_agg.append({"dataset": ds, "N0": n0, "model": "GRU", "p_late": float(pl), "n_seeds": len(g), "feasible_no_replace": False, "rmse_median": np.nan, "rec_median_pct": np.nan})
                continue
            recs = [100.0 * (e_by_s[int(r["seed"])] - float(r["pooled_rmse"])) / (e_by_s[int(r["seed"])] - f_by_s[int(r["seed"])]) for _, r in gf.iterrows()]
            sr = _summarize_vec(gf["pooled_rmse"].values)
            sc = _summarize_vec(recs)
            fix_agg.append({
                "dataset": ds, "N0": n0, "model": "GRU", "p_late": float(pl), "n_seeds": len(gf),
                "feasible_no_replace": (len(gf) == len(g)),
                "train_n_mean": round(float(gf["train_n_mean"].mean()), 1),
                "rmse_median": round(sr["median"], 4), "rmse_mean": round(sr["mean"], 4),
                "rmse_iqr": round(sr["iqr"], 4), "rmse_ci_lo": round(sr["ci_lo"], 4), "rmse_ci_hi": round(sr["ci_hi"], 4),
                "rec_median_pct": round(sc["median"], 2), "rec_iqr_pct": round(sc["iqr"], 2),
                "rec_ci_lo_pct": round(sc["ci_lo"], 2), "rec_ci_hi_pct": round(sc["ci_hi"], 2),
                "E_n_ref": round(float(np.mean(list(e_by_s.values()))), 4),
                "F_N_ref": round(float(np.mean(list(f_by_s.values()))), 4),
            })
    fix_tab = pd.read_csv(OUT / "fixed_cycle_dose_response_tab.csv")
    pd.concat([fix_tab, pd.DataFrame(fix_agg)], ignore_index=True).to_csv(OUT / "fixed_cycle_dose_response.csv", index=False)
    print(f"Step 1D (GRU suite) done in {time.time()-t0:.1f}s\n", flush=True)


def _gru_fix_full(job: dict) -> dict:
    torch.set_num_threads(1)
    ds = job["ds"]
    seed = job["seed"]
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X0 = d[feats].values.astype(np.float64)
    y0 = d["SOH_rated"].values.astype(np.float64)
    n0 = CUTOFFS[ds]
    late = (d["cycle"] > n0).values
    fold = cell_folds(d, seed=100)
    W = torch.from_numpy(build_window_matrix(d, L_SEQ))
    stride_mask = (np.arange(len(d)) % STRIDES[ds]) == 0
    pred = np.full(len(d), np.nan)
    for k in range(5):
        te_c = fold == k
        tr_idx = np.where((~te_c) & stride_mask)[0]
        te_idx = np.where(te_c & late)[0]
        if len(te_idx) == 0:
            continue
        imp = SimpleImputer(strategy="median").fit(X0[tr_idx])
        Xi = imp.transform(X0)
        mu = Xi[tr_idx].mean(axis=0); sd = Xi[tr_idx].std(axis=0) + 1e-8
        X = torch.tensor((Xi - mu) / sd, dtype=torch.float32)
        ym = float(y0[tr_idx].mean()); ys = float(y0[tr_idx].std() + 1e-8)
        y_t = torch.tensor((y0 - ym) / ys, dtype=torch.float32)
        torch.manual_seed(seed * 10 + k)
        net = GRUNet(X.shape[1], h=32)
        opt = torch.optim.Adam(net.parameters(), lr=LR_SEQ)
        rng_ep = np.random.default_rng(seed * 10 + k)
        for _ in range(EPOCHS_SEQ):
            net.train()
            perm = rng_ep.permutation(tr_idx)
            for b in range(0, len(perm), BS_SEQ):
                ib = torch.from_numpy(perm[b : b + BS_SEQ])
                loss = nn.functional.mse_loss(net(X[W[ib]]), y_t[ib])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            outs = [net(X[W[torch.from_numpy(te_idx[b : b + 4096])]]).numpy() for b in range(0, len(te_idx), 4096)]
        pred[te_idx] = np.concatenate(outs) * ys + ym
    err = pred[late] - y0[late]
    return {**job, "pooled_rmse": float(np.sqrt(np.mean(err ** 2)))}


if __name__ == "__main__":
    t_all = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "tab"):
        run_late40_multiseed_tab()
        run_donor_cell_diversity_tab()
        run_fixed_cycle_dose_tab()
    if mode in ("all", "gru"):
        run_gru_suite()
    print(f"R2_EXP01 ({mode}) COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
