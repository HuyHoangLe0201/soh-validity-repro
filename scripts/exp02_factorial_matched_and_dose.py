"""Phase 2 (P0 + P1):
1. factorial_2x2_effects.csv      -- Exact 2x2 factorial A-B-C-D absolute effects, interaction, CIs, phi_cov
2. prop3_saturation_diagnostics.csv -- Prop 3 empirical test-support saturation floor R_sat,E & share S_sat
3. factorial_sample_size_matched.csv -- P0 HIGHEST-ROI: A..E sample-size-matched factorial (Ridge, LGBM, GRU)
4. factorial_dose_response.csv    -- P1: Late-life coverage dose-response p_late in {0,0.05,0.10,0.25,0.40,0.50}

All outputs strictly under scratch/new_results/major_rev/.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import torch
    import torch.nn as nn
    _NN_MODULE = nn.Module
except ImportError:  # optional PyTorch dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _NN_MODULE = object
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

SC = Path(os.environ.get("SOH_WORK_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = SC / "new_results" / "major_rev"
# OUT created lazily inside main() when writing outputs
sys.path.insert(0, str(SC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tabular_experiments import DEFAULTS, load_ds
from run_strengthen_experiments import build_n1, late_mask
from run_q1_round2_tabular import CUTOFFS

DATASETS = ("matr", "hust", "xjtu", "tju")
TAB_MODELS = ("Ridge", "LightGBM", "XGBoost", "RandomForest")
STRIDES = {"matr": 4, "hust": 4, "xjtu": 1, "tju": 2}
L_SEQ = 10
BS_SEQ = 512
EPOCHS_SEQ = 12
LR_SEQ = 2e-3


def cell_folds(d: pd.DataFrame, seed: int = 100):
    rng = np.random.default_rng(seed)
    u = np.asarray(d["cell"].unique(), dtype=object).copy()
    rng.shuffle(u)
    f = d["cell"].map({c: i % 5 for i, c in enumerate(u)}).values
    return f


def within_cell_quintiles(d: pd.DataFrame) -> np.ndarray:
    rk = d.groupby("cell")["cycle"].rank(method="first").values
    nc = d.groupby("cell")["cycle"].transform("size").values
    frac = (rk - 1) / np.maximum(nc - 1, 1)
    q = np.clip(np.floor(frac * 5.0).astype(int), 0, 4)
    return q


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


# ---------------------------------------------------------------------------
# 1. FULL 2x2 FACTORIAL ABSOLUTE EFFECTS + INTERACTION + CIs (Eq. 3 reformulation)
# ---------------------------------------------------------------------------
def run_factorial_2x2_effects():
    t0 = time.time()
    print("=== 1. FACTORIAL 2x2 ABSOLUTE EFFECTS & INTERACTION (B=4000 bootstrap) ===", flush=True)
    B = 4000
    rng_boot = np.random.default_rng(56)
    corner_map = {"A": (1.0, 0.0), "B": (0.6, 0.0), "C": (1.0, 0.6), "D": (0.6, 0.6)}
    rows = []

    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        rk = d.groupby("cell")["cycle"].rank(method="first").values
        n = d.groupby("cell")["cycle"].transform("size").values
        late = rk > np.floor(0.6 * n)

        cu, cinv = np.unique(d["cell"].values, return_inverse=True)
        n_c = np.bincount(cinv, weights=late.astype(float), minlength=len(cu))
        idx_b = rng_boot.integers(0, len(cu), (B, len(cu)))

        # Store squared error averaged over rep in {0, 1} for each model x corner
        for m in TAB_MODELS:
            S = {}
            for cname, (c_val, f_val) in corner_map.items():
                se_reps = []
                for rep in (0, 1):
                    fold = cell_folds(d, seed=100 + rep)
                    p = np.full(len(d), np.nan, dtype=np.float64)
                    if c_val == f_val:
                        tr = rk <= np.floor(c_val * n)
                        p[late] = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[late])
                    else:
                        for k in range(5):
                            te_c = fold == k
                            tr = (~te_c & (rk <= np.floor(c_val * n))) | (te_c & (rk <= np.floor(f_val * n)))
                            te = te_c & late
                            p[te] = build_n1(m, DEFAULTS[m]).fit(X[tr], y[tr]).predict(X[te])
                    se_reps.append((p - y) ** 2)
                e_avg = np.mean(se_reps, axis=0)
                S[cname] = np.bincount(cinv, weights=np.where(late, e_avg, 0.0), minlength=len(cu))

            for scale in ("pooled", "macro_cell"):
                if scale == "pooled":
                    pt = {k: float(np.sqrt(S[k].sum() / n_c.sum())) for k in corner_map}
                    bt = {k: np.sqrt(S[k][idx_b].sum(1) / n_c[idx_b].sum(1)) for k in corner_map}
                else:
                    pt = {k: float(np.mean(np.sqrt(S[k] / np.maximum(n_c, 1)))) for k in corner_map}
                    bt = {k: np.mean(np.sqrt(S[k] / np.maximum(n_c, 1))[idx_b], axis=1) for k in corner_map}

                def calc(x):
                    dp = 0.5 * ((x["B"] - x["A"]) + (x["D"] - x["C"]))
                    dt = 0.5 * ((x["C"] - x["A"]) + (x["D"] - x["B"]))
                    di = x["D"] - x["B"] - x["C"] + x["A"]
                    tot = x["D"] - x["A"]
                    phi = dp / np.where(np.abs(tot) > 1e-12, tot, np.nan)
                    return dp, dt, di, tot, phi

                dp, dt, di, tot, phi = calc(pt)
                bdp, bdt, bdi, btot, bphi = calc(bt)
                assert abs((dp + dt) - tot) < 1e-10, f"Identity failed: {dp}+{dt} != {tot}"

                rows.append({
                    "dataset": ds, "model": m, "scale": scale,
                    "A": pt["A"], "B": pt["B"], "C": pt["C"], "D": pt["D"],
                    "delta_pool": dp, "delta_pool_lo": float(np.percentile(bdp, 2.5)), "delta_pool_hi": float(np.percentile(bdp, 97.5)),
                    "delta_target": dt, "delta_target_lo": float(np.percentile(bdt, 2.5)), "delta_target_hi": float(np.percentile(bdt, 97.5)),
                    "delta_interaction": di, "delta_int_lo": float(np.percentile(bdi, 2.5)), "delta_int_hi": float(np.percentile(bdi, 97.5)),
                    "total_gap_D_minus_A": tot, "total_lo": float(np.percentile(btot, 2.5)), "total_hi": float(np.percentile(btot, 97.5)),
                    "phi_cov": phi, "phi_lo": float(np.nanpercentile(bphi, 2.5)), "phi_hi": float(np.nanpercentile(bphi, 97.5)),
                    "identity_err": abs((dp + dt) - tot),
                })
            rp = rows[-2]
            print(
                f"  {ds:4s} {m:12s}: A={rp['A']:.2f} B={rp['B']:.2f} C={rp['C']:.2f} D={rp['D']:.2f} | "
                f"d_pool={rp['delta_pool']:+.2f} [{rp['delta_pool_lo']:+.2f},{rp['delta_pool_hi']:+.2f}] "
                f"d_tgt={rp['delta_target']:+.2f} int={rp['delta_interaction']:+.2f} phi={rp['phi_cov']:.3f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "factorial_2x2_effects.csv", index=False)
    print(f"Step 1 (2x2 factorial) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# 2. PROPOSITION 3 SATURATION DIAGNOSTICS (R_out_min, R_sat_E, S_sat)
# ---------------------------------------------------------------------------
def run_prop3_diagnostics():
    t0 = time.time()
    print("=== 2. PROPOSITION 3 SATURATION DIAGNOSTICS (PT & PT-fixed) ===", flush=True)
    rows = []
    for ds in DATASETS:
        d, feats = load_ds(ds)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        late = late_mask(d)
        n0 = CUTOFFS[ds]
        for prot, tr_m, te_m in (
            ("PT", ~late, late),
            ("PT_fixed", (d["cycle"] <= n0).values, (d["cycle"] > n0).values),
        ):
            y_min_tr = float(y[tr_m].min())
            y_te = y[te_m]
            r_out_min = float(np.sqrt(np.mean(np.maximum(0.0, y_min_tr - y_te) ** 2)))
            uncov_pct = float(100.0 * np.mean(y_te < y_min_tr))
            for m in ("RandomForest", "LightGBM", "XGBoost"):
                pred = build_n1(m, DEFAULTS[m]).fit(X[tr_m], y[tr_m]).predict(X[te_m])
                r_e = float(np.sqrt(np.mean((pred - y_te) ** 2)))
                yhat_min = float(np.min(pred))
                r_sat_e = float(np.sqrt(np.mean(np.maximum(0.0, yhat_min - y_te) ** 2)))
                s_sat_pct = float(100.0 * (r_sat_e ** 2) / max(1e-12, r_e ** 2))
                rows.append({
                    "dataset": ds, "protocol": prot, "model": m,
                    "n_train": int(tr_m.sum()), "n_test": int(te_m.sum()),
                    "y_min_train": round(y_min_tr, 3), "yhat_min_test": round(yhat_min, 3),
                    "uncovered_test_pct": round(uncov_pct, 2),
                    "R_E": round(r_e, 4), "R_out_min": round(r_out_min, 4),
                    "R_sat_E": round(r_sat_e, 4), "S_sat_pct": round(s_sat_pct, 2),
                })
                print(
                    f"  {ds:4s} {prot:8s} {m:12s}: R_E={r_e:.2f} R_out={r_out_min:.2f} "
                    f"R_sat_E={r_sat_e:.2f} S_sat={s_sat_pct:5.1f}% (y_min_tr={y_min_tr:.1f}, yhat_min={yhat_min:.1f})",
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "prop3_saturation_diagnostics.csv", index=False)
    print(f"Step 2 (Prop 3 diagnostics) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# HELPERS FOR SAMPLE-SIZE-MATCHED (A-E) AND DOSE-RESPONSE
# ---------------------------------------------------------------------------
def _draw_strat_quintiles(idx_full: np.ndarray, quint: np.ndarray, n_target: int, rng: np.random.Generator) -> np.ndarray:
    """Draw exact n_target rows from idx_full stratified equally across 5 life-stage quintiles."""
    buckets = [idx_full[quint[idx_full] == q] for q in range(5)]
    base = n_target // 5
    rem = n_target % 5
    caps = [len(b) for b in buckets]
    alloc = [min(caps[q], base + (1 if q < rem else 0)) for q in range(5)]
    shortfall = n_target - sum(alloc)
    # Redistribute any shortfall to buckets with spare capacity
    if shortfall > 0:
        order = np.argsort([-(caps[q] - alloc[q]) for q in range(5)])
        for q in order:
            take = min(caps[q] - alloc[q], shortfall)
            alloc[q] += take
            shortfall -= take
            if shortfall == 0:
                break
    assert sum(alloc) == n_target
    chosen = [rng.choice(buckets[q], size=alloc[q], replace=False) for q in range(5) if alloc[q] > 0]
    return np.concatenate(chosen)


def _build_ae_indices(idx_full: np.ndarray, idx_early: np.ndarray, quint: np.ndarray, config: str, rng: np.random.Generator) -> np.ndarray:
    n_full = len(idx_full)
    n_early = len(idx_early)
    if config == "A_full_life":
        return idx_full.copy()
    if config == "B_early_only":
        return idx_early.copy()
    if config == "C_random_sub_full":
        return rng.choice(idx_full, size=n_early, replace=False)
    if config == "D_strat_sub_full":
        return _draw_strat_quintiles(idx_full, quint, n_early, rng)
    if config == "E_early_resampled":
        extra = n_full - n_early
        add = rng.choice(idx_early, size=extra, replace=True) if extra > 0 else np.array([], dtype=idx_early.dtype)
        return np.concatenate([idx_early, add])
    raise ValueError(config)


def _build_dose_indices(idx_early: np.ndarray, idx_late: np.ndarray, p_late: float, rng: np.random.Generator) -> tuple[np.ndarray, int, int, bool]:
    n_budget = len(idx_early)
    n_late_draw = int(round(p_late * n_budget))
    n_early_draw = n_budget - n_late_draw
    rep_late = n_late_draw > len(idx_late)
    rep_early = n_early_draw > len(idx_early)
    draw_e = rng.choice(idx_early, size=n_early_draw, replace=rep_early) if n_early_draw > 0 else np.array([], dtype=idx_early.dtype)
    draw_l = rng.choice(idx_late, size=n_late_draw, replace=rep_late) if n_late_draw > 0 else np.array([], dtype=idx_late.dtype)
    return np.concatenate([draw_e, draw_l]), n_early_draw, n_late_draw, bool(rep_late or rep_early)


# ---------------------------------------------------------------------------
# 3. TABULAR SAMPLE-SIZE-MATCHED (A-E) & DOSE-RESPONSE
# ---------------------------------------------------------------------------
def run_tabular_matched_and_dose():
    t0 = time.time()
    print("=== 3a. TABULAR SAMPLE-SIZE-MATCHED FACTORIAL (A-E, 3 seeds) ===", flush=True)
    ae_configs = ("A_full_life", "B_early_only", "C_random_sub_full", "D_strat_sub_full", "E_early_resampled")
    p_lates = (0.00, 0.05, 0.10, 0.25, 0.40, 0.50)
    ae_rows = []
    dose_rows = []

    for ds in DATASETS:
        d, feats = load_ds(ds)
        d = d.reset_index(drop=True)
        X = d[feats].values.astype(float)
        y = d["SOH_rated"].values.astype(float)
        cells = d["cell"].values
        late = late_mask(d)
        early = ~late
        quint = within_cell_quintiles(d)
        fold = cell_folds(d, seed=100)

        for m in ("Ridge", "LightGBM"):
            for cfg in ae_configs:
                n_seeds = 1 if cfg in ("A_full_life", "B_early_only") else 3
                rmses, macros, uncovs, tr_ns = [], [], [], []
                for s in range(n_seeds):
                    pred = np.full(len(d), np.nan, dtype=np.float64)
                    f_ns, f_unc, f_tot = [], 0, 0
                    for k in range(5):
                        te_c = fold == k
                        tr_c = ~te_c
                        idx_full = np.where(tr_c)[0]
                        idx_early = np.where(tr_c & early)[0]
                        rng = np.random.default_rng(1000 + s * 10 + k)
                        tr_idx = _build_ae_indices(idx_full, idx_early, quint, cfg, rng)
                        te_idx = np.where(te_c & late)[0]
                        pred[te_idx] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[te_idx])
                        f_ns.append(len(tr_idx))
                        f_unc += int((y[te_idx] < y[tr_idx].min()).sum())
                        f_tot += len(te_idx)
                    err = pred[late] - y[late]
                    rmses.append(float(np.sqrt(np.mean(err ** 2))))
                    macros.append(float(pd.DataFrame({"c": cells[late], "se": err ** 2}).groupby("c")["se"].mean().pow(0.5).mean()))
                    uncovs.append(100.0 * f_unc / f_tot)
                    tr_ns.append(float(np.mean(f_ns)))
                ae_rows.append({
                    "dataset": ds, "model": m, "config": cfg, "n_seeds": n_seeds,
                    "train_n_mean": round(float(np.mean(tr_ns)), 1),
                    "pooled_rmse_mean": round(float(np.mean(rmses)), 4),
                    "pooled_rmse_sd": round(float(np.std(rmses)), 4),
                    "macro_cell_rmse_mean": round(float(np.mean(macros)), 4),
                    "uncovered_test_pct": round(float(np.mean(uncovs)), 2),
                })
                print(
                    f"  [AE] {ds:4s} {m:8s} {cfg:18s}: n={np.mean(tr_ns):7.1f} "
                    f"RMSE={np.mean(rmses):.3f}+-{np.std(rmses):.3f} uncov={np.mean(uncovs):5.1f}%",
                    flush=True,
                )

            # Dose-response at fixed n = len(idx_early)
            a_rmse = [r["pooled_rmse_mean"] for r in ae_rows if r["dataset"] == ds and r["model"] == m and r["config"] == "A_full_life"][0]
            b_rmse = [r["pooled_rmse_mean"] for r in ae_rows if r["dataset"] == ds and r["model"] == m and r["config"] == "B_early_only"][0]
            for pl in p_lates:
                n_seeds = 1 if pl == 0.0 else 3
                rmses, macros, uncovs, tr_ns, ne_l, nl_l, rep_any = [], [], [], [], [], [], False
                for s in range(n_seeds):
                    pred = np.full(len(d), np.nan, dtype=np.float64)
                    f_ns, f_ne, f_nl, f_unc, f_tot = [], [], [], 0, 0
                    for k in range(5):
                        te_c = fold == k
                        tr_c = ~te_c
                        idx_early = np.where(tr_c & early)[0]
                        idx_late = np.where(tr_c & late)[0]
                        rng = np.random.default_rng(2000 + int(pl * 100) * 100 + s * 10 + k)
                        tr_idx, ned, nld, rf = _build_dose_indices(idx_early, idx_late, pl, rng)
                        rep_any = rep_any or rf
                        te_idx = np.where(te_c & late)[0]
                        pred[te_idx] = build_n1(m, DEFAULTS[m]).fit(X[tr_idx], y[tr_idx]).predict(X[te_idx])
                        f_ns.append(len(tr_idx)); f_ne.append(ned); f_nl.append(nld)
                        f_unc += int((y[te_idx] < y[tr_idx].min()).sum())
                        f_tot += len(te_idx)
                    err = pred[late] - y[late]
                    rmses.append(float(np.sqrt(np.mean(err ** 2))))
                    macros.append(float(pd.DataFrame({"c": cells[late], "se": err ** 2}).groupby("c")["se"].mean().pow(0.5).mean()))
                    uncovs.append(100.0 * f_unc / f_tot)
                    tr_ns.append(float(np.mean(f_ns))); ne_l.append(float(np.mean(f_ne))); nl_l.append(float(np.mean(f_nl)))
                gap = b_rmse - a_rmse
                rec = 100.0 * (b_rmse - float(np.mean(rmses))) / gap if abs(gap) > 1e-6 else np.nan
                dose_rows.append({
                    "dataset": ds, "model": m, "p_late": pl, "n_seeds": n_seeds,
                    "train_n_mean": round(float(np.mean(tr_ns)), 1),
                    "n_early_drawn": round(float(np.mean(ne_l)), 1),
                    "n_late_drawn": round(float(np.mean(nl_l)), 1),
                    "with_replacement_flag": bool(rep_any),
                    "pooled_rmse_mean": round(float(np.mean(rmses)), 4),
                    "pooled_rmse_sd": round(float(np.std(rmses)), 4),
                    "macro_cell_rmse_mean": round(float(np.mean(macros)), 4),
                    "uncovered_test_pct": round(float(np.mean(uncovs)), 2),
                    "gap_recovered_pct": round(float(rec), 1) if np.isfinite(rec) else np.nan,
                })
                print(
                    f"  [DS] {ds:4s} {m:8s} p_late={pl:.2f}: RMSE={np.mean(rmses):.3f} uncov={np.mean(uncovs):5.1f}% "
                    f"rec={rec:5.1f}% rep={rep_any}",
                    flush=True,
                )
    pd.DataFrame(ae_rows).to_csv(OUT / "factorial_sample_size_matched_tab.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(OUT / "factorial_dose_response_tab.csv", index=False)
    print(f"Step 3a (tabular matched+dose) done in {time.time()-t0:.1f}s\n", flush=True)


# ---------------------------------------------------------------------------
# 4. GRU SAMPLE-SIZE-MATCHED (A-E, 2 seeds) & DOSE-RESPONSE (1 seed)
# ---------------------------------------------------------------------------
def _gru_job(args):
    ds, mode, tag, seed = args
    torch.set_num_threads(1)
    d, feats = load_ds(ds)
    d = d.reset_index(drop=True)
    X0 = d[feats].values.astype(np.float64)
    y0 = d["SOH_rated"].values.astype(np.float64)
    cells = d["cell"].values
    late = late_mask(d)
    early = ~late
    quint = within_cell_quintiles(d)
    fold = cell_folds(d, seed=100)
    W_np = build_window_matrix(d, L_SEQ)
    W = torch.from_numpy(W_np)
    st = STRIDES[ds]

    pred = np.full(len(d), np.nan, dtype=np.float64)
    f_ns, f_ne, f_nl, f_unc, f_tot, rep_any = [], [], [], 0, 0, False
    t0 = time.time()

    for k in range(5):
        te_c = fold == k
        tr_c = ~te_c
        # Apply stride deterministically per-cell/global before row-count matching
        stride_mask = (np.arange(len(d)) % st) == 0
        idx_full = np.where(tr_c & stride_mask)[0]
        idx_early = np.where(tr_c & early & stride_mask)[0]
        idx_late = np.where(tr_c & late & stride_mask)[0]
        rng = np.random.default_rng(5000 + seed * 100 + k + (hash(tag) % 97))

        if mode == "AE":
            tr_idx = _build_ae_indices(idx_full, idx_early, quint, tag, rng)
            ned, nld, rf = int(np.isin(tr_idx, idx_early).sum()), int(np.isin(tr_idx, idx_late).sum()), (tag == "E_early_resampled")
        else:
            pl = float(tag)
            tr_idx, ned, nld, rf = _build_dose_indices(idx_early, idx_late, pl, rng)
        rep_any = rep_any or rf

        te_idx = np.where(te_c & late)[0]
        # Standardize strictly on training rows
        imp = SimpleImputer(strategy="median").fit(X0[tr_idx])
        Xi = imp.transform(X0)
        mu = Xi[tr_idx].mean(axis=0)
        sd = Xi[tr_idx].std(axis=0) + 1e-8
        X = torch.tensor((Xi - mu) / sd, dtype=torch.float32)
        ym = float(y0[tr_idx].mean())
        ys = float(y0[tr_idx].std() + 1e-8)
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
        f_ns.append(len(tr_idx)); f_ne.append(ned); f_nl.append(nld)
        f_unc += int((y0[te_idx] < y0[tr_idx].min()).sum())
        f_tot += len(te_idx)

    err = pred[late] - y0[late]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    macro = float(pd.DataFrame({"c": cells[late], "se": err ** 2}).groupby("c")["se"].mean().pow(0.5).mean())
    return {
        "dataset": ds, "mode": mode, "tag": tag, "seed": seed,
        "train_n_mean": float(np.mean(f_ns)),
        "n_early_drawn": float(np.mean(f_ne)),
        "n_late_drawn": float(np.mean(f_nl)),
        "with_replacement_flag": bool(rep_any),
        "pooled_rmse": rmse, "macro_cell_rmse": macro,
        "uncovered_test_pct": 100.0 * f_unc / f_tot,
        "wall_s": round(time.time() - t0, 1),
    }


def run_gru_matched_and_dose():
    t0 = time.time()
    print("=== 3b. GRU SAMPLE-SIZE-MATCHED (A-E, 2 seeds) & DOSE-RESPONSE (1 seed) ===", flush=True)
    ae_configs = ("A_full_life", "B_early_only", "C_random_sub_full", "D_strat_sub_full", "E_early_resampled")
    p_lates = ("0.00", "0.05", "0.10", "0.25", "0.40", "0.50")

    jobs = []
    for ds in DATASETS:
        for cfg in ae_configs:
            for s in (0, 1):
                jobs.append((ds, "AE", cfg, s))
        for pl in p_lates:
            if pl == "0.00":
                continue  # reuse B_early_only seed 0
            jobs.append((ds, "DOSE", pl, 0))

    print(f"Dispatching {len(jobs)} GRU 5-fold jobs across 6 CPU workers...", flush=True)
    raw = []
    with ProcessPoolExecutor(max_workers=6, initializer=_worker_init) as ex:
        futs = {ex.submit(_gru_job, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            raw.append(res)
            done += 1
            print(
                f"  [{done:2d}/{len(jobs)}] GRU {res['dataset']:4s} {res['mode']:4s} {res['tag']:17s} s={res['seed']}: "
                f"n={res['train_n_mean']:6.0f} RMSE={res['pooled_rmse']:.3f} ({res['wall_s']:.1f}s)",
                flush=True,
            )

    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(OUT / "gru_matched_dose_raw.csv", index=False)

    # Aggregate AE
    ae_tab = pd.read_csv(OUT / "factorial_sample_size_matched_tab.csv")
    ae_gru = []
    for (ds, cfg), g in raw_df[raw_df["mode"] == "AE"].groupby(["dataset", "tag"]):
        ae_gru.append({
            "dataset": ds, "model": "GRU", "config": cfg, "n_seeds": len(g),
            "train_n_mean": round(float(g["train_n_mean"].mean()), 1),
            "pooled_rmse_mean": round(float(g["pooled_rmse"].mean()), 4),
            "pooled_rmse_sd": round(float(g["pooled_rmse"].std(ddof=0)), 4),
            "macro_cell_rmse_mean": round(float(g["macro_cell_rmse"].mean()), 4),
            "uncovered_test_pct": round(float(g["uncovered_test_pct"].mean()), 2),
        })
    ae_all = pd.concat([ae_tab, pd.DataFrame(ae_gru)], ignore_index=True)
    ae_all.to_csv(OUT / "factorial_sample_size_matched.csv", index=False)

    # Aggregate Dose-Response (include p_late=0.00 from B_early_only seed 0)
    dose_tab = pd.read_csv(OUT / "factorial_dose_response_tab.csv")
    dose_gru = []
    for ds in DATASETS:
        a_rm = [r["pooled_rmse_mean"] for r in ae_gru if r["dataset"] == ds and r["config"] == "A_full_life"][0]
        b0 = raw_df[(raw_df["dataset"] == ds) & (raw_df["mode"] == "AE") & (raw_df["tag"] == "B_early_only") & (raw_df["seed"] == 0)].iloc[0]
        b_rm = float(b0["pooled_rmse"])
        sub = raw_df[(raw_df["dataset"] == ds) & (raw_df["mode"] == "DOSE")].copy()
        # prepend p_late=0.00
        entries = [(0.0, b0)] + [(float(r["tag"]), r) for _, r in sub.iterrows()]
        entries.sort(key=lambda x: x[0])
        for pl, r in entries:
            gap = b_rm - a_rm
            rec = 100.0 * (b_rm - float(r["pooled_rmse"])) / gap if abs(gap) > 1e-6 else np.nan
            dose_gru.append({
                "dataset": ds, "model": "GRU", "p_late": pl, "n_seeds": 1,
                "train_n_mean": round(float(r["train_n_mean"]), 1),
                "n_early_drawn": round(float(r["n_early_drawn"]), 1),
                "n_late_drawn": round(float(r["n_late_drawn"]), 1),
                "with_replacement_flag": bool(r["with_replacement_flag"]),
                "pooled_rmse_mean": round(float(r["pooled_rmse"]), 4),
                "pooled_rmse_sd": 0.0,
                "macro_cell_rmse_mean": round(float(r["macro_cell_rmse"]), 4),
                "uncovered_test_pct": round(float(r["uncovered_test_pct"]), 2),
                "gap_recovered_pct": round(float(rec), 1) if np.isfinite(rec) else np.nan,
            })
    dose_all = pd.concat([dose_tab, pd.DataFrame(dose_gru)], ignore_index=True)
    dose_all.to_csv(OUT / "factorial_dose_response.csv", index=False)
    print(f"Step 3b (GRU matched+dose) done in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "part1"):
        run_factorial_2x2_effects()
        run_prop3_diagnostics()
        run_tabular_matched_and_dose()
    if mode in ("all", "gru"):
        run_gru_matched_and_dose()
    print(f"EXP02 ({mode}) COMPLETE IN {time.time()-t_all:.1f}s", flush=True)
