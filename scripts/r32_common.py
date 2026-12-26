"""Shared helpers for Revision 32 controlled experiments (portable across workspace & repo)."""
from __future__ import annotations

import os
import sys
import math
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
_ENV_ROOT = os.environ.get("SOH_WORK_ROOT") or os.environ.get("SOH_SCRATCH")
if _ENV_ROOT:
    SC = Path(_ENV_ROOT)
    NR = SC / "new_results"
    OUT = NR / "major_rev_r32"
    WF_DIR = NR / "wf_frames"
    RES_DIR = SC / "repo_cache" / "results"
else:
    SC = REPO_ROOT
    NR = REPO_ROOT / "results"
    OUT = REPO_ROOT / "results"
    WF_DIR = REPO_ROOT / "data" if (REPO_ROOT / "data" / "snl_summary.csv.gz").exists() else (REPO_ROOT / "results")
    RES_DIR = REPO_ROOT / "results"

# Import sibling scripts cleanly in flat-repo layout
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

M_F1 = ["IR", "Tavg", "Tmin", "Tmax", "chargetime"]
H_F1 = ["t_cc", "t_cccv", "t_ratio", "v_cc_start", "v_cc_end", "v_cccv_start", "i_cccv_mean"]
CUTOFFS = {"matr": 350, "hust": 700, "xjtu": 150, "tju": 150}
DATASETS_4 = ("matr", "hust", "xjtu", "tju")
MODELS_4 = ("Ridge", "LightGBM", "XGBoost", "RandomForest")
MODELS_2 = ("Ridge", "LightGBM")
FINE_GRID = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25)

DEFAULTS = {
    "Ridge": {"alpha": 1.0},
    "LightGBM": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    "XGBoost": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1},
    "RandomForest": {"max_depth": 10, "min_samples_leaf": 5},
}


def add_labels(d: pd.DataFrame, nominal: float) -> pd.DataFrame:
    d = d.copy()
    ref = d[d["cycle"].between(2, 6)].groupby("cell")["QD"].median().rename("QD_ref")
    d = d.join(ref, on="cell").dropna(subset=["QD_ref"])
    d["SOH_rated"] = 100.0 * d["QD"] / nominal
    d["SOH_ref"] = 100.0 * d["QD"] / d["QD_ref"]
    d["rank_in_cell"] = d.groupby("cell")["cycle"].rank(method="first") - 1
    d["n_in_cell"] = d.groupby("cell")["cycle"].transform("count")
    return d.reset_index(drop=True)


def load_ds(name: str) -> tuple[pd.DataFrame, list[str]]:
    if name == "matr":
        d = pd.read_csv(RES_DIR / "step4/matr_summary_clean.csv.gz")
        d["grp"] = d["batch"]
        return d.reset_index(drop=True), list(M_F1)
    if name == "hust":
        h = pd.read_csv(RES_DIR / "hust_summary.csv.gz")
        h = h[(h["QD"] > 0.3) & (h["QD"] < 1.5) & (h["cycle"] >= 1)].copy()
        h["t_ratio"] = h["t_ratio"].where(h["t_ratio"] < 20)
        d = add_labels(h, nominal=1.1)
        d["grp"] = d["batch"]
        return d.reset_index(drop=True), list(H_F1)
    if name == "xjtu":
        d = pd.read_csv(RES_DIR / "xjtu_features.csv.gz")
        d["f_ratio"] = d["f_ratio"].where(d["f_ratio"] < 20)
        d["grp"] = d["batch"]
        return d.reset_index(drop=True), [c for c in d.columns if c.startswith("f_")]
    if name == "tju":
        h = pd.read_csv(RES_DIR / "tju_summary.csv.gz")
        h["t_ratio"] = h["t_ratio"].where(h["t_ratio"] < 20)
        d = add_labels(h, nominal=1.0)
        nom = d[d["cycle"].between(2, 6)].groupby(["ctype", "cell"])["QD"].median().groupby("ctype").median()
        d["SOH_rated"] = 100.0 * d["QD"] / d["ctype"].map(nom)
        d = d[d["SOH_ref"].between(55, 105)].reset_index(drop=True)
        d["grp"] = d["ctype"] + "|" + d["cond"]
        return d.reset_index(drop=True), list(H_F1)
    if name == "snl":
        d = pd.read_csv(WF_DIR / "snl_summary.csv.gz", float_precision="round_trip")
        return d.reset_index(drop=True), list(H_F1)
    raise ValueError(f"Unknown dataset: {name}")


def late_mask(d: pd.DataFrame) -> np.ndarray:
    rk = d.groupby("cell")["cycle"].rank(method="first").values - 1
    nc = d.groupby("cell")["cycle"].transform("count").values
    return rk >= np.floor(0.6 * nc)


def cell_folds(d: pd.DataFrame, seed: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.asarray(d["cell"].unique(), dtype=object).copy()
    rng.shuffle(u)
    return d["cell"].map({c: i % 5 for i, c in enumerate(u)}).values


def build_model(name: str, n_jobs: int = 1, seed: int = 42):
    p = dict(DEFAULTS[name])
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "LightGBM":
        return lgb.LGBMRegressor(num_leaves=31, random_state=seed, verbose=-1, n_jobs=n_jobs, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(random_state=seed, verbosity=0, n_jobs=n_jobs, **p)
    if name == "RandomForest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=60, max_samples=0.3, random_state=seed, n_jobs=n_jobs, **p),
        )
    raise ValueError(name)


def waterfill_alloc(caps: list[int], total: int) -> list[int]:
    s = sum(caps)
    if total > s:
        raise ValueError(f"Cannot allocate {total} from total cap {s}")
    if total == 0:
        return [0] * len(caps)
    exact = [c * total / s for c in caps]
    alloc = [min(c, int(math.floor(ex))) for c, ex in zip(caps, exact)]
    rem = total - sum(alloc)
    if rem > 0:
        order = np.argsort([-(ex - math.floor(ex)) for ex in exact], kind="mergesort")
        for oi in order:
            if alloc[oi] < caps[oi]:
                alloc[oi] += 1
                rem -= 1
                if rem == 0:
                    break
    for oi in range(len(caps)):
        while rem > 0 and alloc[oi] < caps[oi]:
            alloc[oi] += 1
            rem -= 1
    assert sum(alloc) == total
    return alloc


def compute_fold_early_dists(
    d: pd.DataFrame,
    feats: list[str],
    tr_early_mask: np.ndarray,
    eligible_cells: np.ndarray,
) -> tuple[np.ndarray, dict]:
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


def select_donors(
    eligible_cells: np.ndarray,
    n_donors: int,
    strategy: str,
    rng: np.random.Generator,
    early_dist_mat: np.ndarray | None = None,
    cell_to_pos: dict | None = None,
    start_idx: int = 0,
    n_starts: int = 20,
) -> np.ndarray:
    u_cells = np.asarray(sorted(list(eligible_cells), key=str), dtype=object)
    m = len(u_cells)
    if n_donors >= m:
        return u_cells.copy()
    if strategy == "Random":
        return rng.choice(u_cells, size=n_donors, replace=False)
    if strategy == "Early_feature_diverse":
        assert early_dist_mat is not None and cell_to_pos is not None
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


def boot_dominance_draws(
    n_i: np.ndarray,
    sse_A: np.ndarray,
    sse_B: np.ndarray,
    sse_C: np.ndarray,
    sse_D: np.ndarray,
    B: int = 4000,
    seed: int = 2026,
) -> dict:
    """Return point stats, marginal 95% CI, one-sided p(Gamma<=0), and full bootstrap vector."""
    m = len(n_i)
    ns0 = float(n_i.sum())
    rA = math.sqrt(float(sse_A.sum()) / ns0)
    rB = math.sqrt(float(sse_B.sum()) / ns0)
    rC = math.sqrt(float(sse_C.sum()) / ns0)
    rD = math.sqrt(float(sse_D.sum()) / ns0)
    L_pt = min(rB - rA, rD - rC)
    U_pt = max(abs(rC - rA), abs(rD - rB))
    G_pt = L_pt - U_pt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(B, m))
    ns = n_i[idx].sum(axis=1)
    rAb = np.sqrt(sse_A[idx].sum(axis=1) / ns)
    rBb = np.sqrt(sse_B[idx].sum(axis=1) / ns)
    rCb = np.sqrt(sse_C[idx].sum(axis=1) / ns)
    rDb = np.sqrt(sse_D[idx].sum(axis=1) / ns)
    Lb = np.minimum(rBb - rAb, rDb - rCb)
    Ub = np.maximum(np.abs(rCb - rAb), np.abs(rDb - rBb))
    Gb = Lb - Ub
    se_G = float(np.std(Gb, ddof=1))
    # One-sided bootstrap p-value for H0: Gamma <= 0 vs H1: Gamma > 0
    p_one = float((1 + np.sum(Gb <= 0.0)) / (B + 1))
    return {
        "A": rA, "B": rB, "C": rC, "D": rD,
        "B_minus_A": rB - rA, "D_minus_C": rD - rC,
        "C_minus_A": rC - rA, "D_minus_B": rD - rB,
        "L_stage": L_pt, "L_lo": float(np.percentile(Lb, 2.5)), "L_hi": float(np.percentile(Lb, 97.5)),
        "U_target": U_pt, "U_lo": float(np.percentile(Ub, 2.5)), "U_hi": float(np.percentile(Ub, 97.5)),
        "Gamma": G_pt, "Gamma_lo": float(np.percentile(Gb, 2.5)), "Gamma_hi": float(np.percentile(Gb, 97.5)),
        "Gamma_se": se_G, "p_one_sided": p_one, "prob_gamma_pos": float(np.mean(Gb > 0.0)),
        "ratio_L_over_U": float(L_pt / U_pt) if U_pt > 1e-12 else float("inf"),
        "L_gt_U": bool(L_pt > U_pt),
        "n_test_cells": int(m),
        "_Gb": Gb,
    }


def cycle_duration_hours(d: pd.DataFrame, ds: str) -> np.ndarray:
    """Best available per-cycle elapsed duration in hours for each dataset."""
    if ds == "snl" and "cum_hours" in d.columns:
        # handled separately via delta cum_hours
        return np.full(len(d), np.nan)
    if ds == "matr":
        return np.maximum(0.0, d["chargetime"].fillna(0.0).values.astype(float) / 60.0)
    if ds in ("hust", "tju"):
        t_tot = d["t_cc"].fillna(0.0).values.astype(float) + d["t_cccv"].fillna(0.0).values.astype(float)
        return np.maximum(0.0, t_tot / 3600.0)
    if ds == "xjtu":
        t_tot = d["f_t_cc"].fillna(0.0).values.astype(float) + d["f_t_cv"].fillna(0.0).values.astype(float)
        return np.maximum(0.0, t_tot / 60.0)
    return np.zeros(len(d), dtype=float)
