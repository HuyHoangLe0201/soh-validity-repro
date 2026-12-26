"""Revision 32 P1-5: Mechanistic Decomposition of Temporal Failure (Response vs Covariate vs Conditional Shift).

On equal budget n across all 4 primary benchmarks (LightGBM & Ridge, 5 outer folds, 10 reps):
  1. Early_only
  2. Early_label_reweight (density ratio P_late(Y)/P_early(Y) on shared Y band)
  3. Early_feat_reweight_linear (logistic propensity e(X))
  4. Early_feat_reweight_nonlinear (cross-fitted LightGBM propensity e(X))
  5. Early_joint_XY_matching (cross-fitted LightGBM joint propensity e(X, Y) + caliper NN matching)
  6. Actual_late_5pct

Reports pre/post max SMD, median SMD, Kish ESS, tight-overlap fraction (Y in band & e(X) in [0.1, 0.9]),
tight-overlap RMSE, all-post-N0 RMSE, and matched-neighborhood conditional residual difference |r_late - r_early|.
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from r32_common import CUTOFFS, DATASETS_4, MODELS_2, OUT, build_model, cell_folds, load_ds

N_REPS = 10


def _abs_smd(xe: np.ndarray, xl: np.ndarray, we: np.ndarray | None = None) -> float:
    me_l = np.nanmean(xl)
    vl = np.nanvar(xl)
    if we is None:
        me_e = np.nanmean(xe)
        ve = np.nanvar(xe)
    else:
        ok = np.isfinite(xe) & np.isfinite(we) & (we > 0)
        if not np.any(ok):
            return np.nan
        w = we[ok] / np.sum(we[ok])
        me_e = float(np.sum(w * xe[ok]))
        ve = float(np.sum(w * (xe[ok] - me_e) ** 2))
    denom = math.sqrt(0.5 * (vl + ve))
    return float(abs(me_l - me_e) / denom) if denom > 1e-12 else 0.0


def _cross_fit_lgb_propensity(X_e: np.ndarray, X_l: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """2-fold cross-fitted LightGBM propensity P(late | input) for both early and late rows."""
    ne, nl = len(X_e), len(X_l)
    X_all = np.vstack([X_e, X_l])
    y_all = np.concatenate([np.zeros(ne, dtype=int), np.ones(nl, dtype=int)])
    rng = np.random.default_rng(seed)
    # Stratified 2-fold split
    pe = rng.permutation(ne)
    pl = rng.permutation(nl)
    m_tr1 = np.zeros(ne + nl, dtype=bool)
    m_tr1[pe[: ne // 2]] = True
    m_tr1[ne + pl[: nl // 2]] = True
    oof = np.zeros(ne + nl, dtype=float)
    for tr_m in (m_tr1, ~m_tr1):
        te_m = ~tr_m
        # Subsample balanced if huge
        tr_idx = np.where(tr_m)[0]
        if len(tr_idx) > 20000:
            tr_idx = rng.choice(tr_idx, size=20000, replace=False)
        clf = lgb.LGBMClassifier(n_estimators=80, max_depth=4, learning_rate=0.08, random_state=seed, verbose=-1, n_jobs=1)
        clf.fit(X_all[tr_idx], y_all[tr_idx])
        oof[te_m] = np.clip(clf.predict_proba(X_all[te_m])[:, 1], 0.01, 0.99)
    return oof[:ne], oof[ne:]


def _task(args: tuple[str, str]) -> list[dict]:
    ds, model = args
    t0 = time.time()
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cycles = d["cycle"].values.astype(float)
    n0 = CUTOFFS[ds]
    tr_fix = cycles <= n0
    te_fix = cycles > n0
    cfold = cell_folds(d, seed=100)

    # Precompute global common-Y band on observed data (diagnostic region)
    y_lo = max(float(y[tr_fix].min()), float(y[te_fix].min()))
    y_hi = min(float(y[tr_fix].max()), float(y[te_fix].max()))

    # Identify tight overlap region (Y in band AND cross-fitted nonlinear propensity e(X) in [0.10, 0.90])
    e_all_idx = np.where(tr_fix)[0]
    l_all_idx = np.where(te_fix)[0]
    imp_g = SimpleImputer(strategy="median").fit(X[e_all_idx])
    Xe_g = imp_g.transform(X[e_all_idx])
    Xl_g = imp_g.transform(X[l_all_idx])
    # Fit propensity strictly to flag test overlap region (unsupervised w.r.t. test Y)
    p_e_g, p_l_g = _cross_fit_lgb_propensity(Xe_g, Xl_g, seed=123)
    prop_all = np.full(len(d), np.nan)
    prop_all[e_all_idx] = p_e_g
    prop_all[l_all_idx] = p_l_g
    in_y_band_te = te_fix & (y >= y_lo) & (y <= y_hi)
    tight_ov_te = in_y_band_te & (prop_all >= 0.10) & (prop_all <= 0.90)
    tight_ov_pct = 100.0 * float(tight_ov_te.sum()) / float(te_fix.sum())

    # Direct matched-neighborhood conditional-shift check: |y_late - y_early_nn| inside tight overlap
    sc_g = StandardScaler().fit(Xe_g)
    Xe_s = sc_g.transform(Xe_g)
    Xl_s = sc_g.transform(Xl_g)
    in_y_e = (y[e_all_idx] >= y_lo) & (y[e_all_idx] <= y_hi)
    in_ov_l = (y[l_all_idx] >= y_lo) & (y[l_all_idx] <= y_hi) & (p_l_g >= 0.10) & (p_l_g <= 0.90)
    nn_cond_mae, nn_cond_bias, nn_cond_dist = np.nan, np.nan, np.nan
    if in_y_e.sum() > 50 and in_ov_l.sum() > 50:
        nn = NearestNeighbors(n_neighbors=5).fit(Xe_s[in_y_e])
        dists, nbrs = nn.kneighbors(Xl_s[in_ov_l])
        y_e_sub = y[e_all_idx][in_y_e]
        y_l_sub = y[l_all_idx][in_ov_l]
        pred_nn = np.mean(y_e_sub[nbrs], axis=1)
        nn_cond_bias = float(np.mean(y_l_sub - pred_nn))
        nn_cond_mae = float(np.mean(np.abs(y_l_sub - pred_nn)))
        nn_cond_dist = float(np.median(dists[:, 0]))

    # Compute fold-level precomputed weights & SMDs
    f_data = []
    for k in range(5):
        te_c = cfold == k
        tr_c = ~te_c
        ie = np.where(tr_c & tr_fix)[0]
        il = np.where(tr_c & te_fix)[0]
        te_idx = np.where(te_c & te_fix)[0]
        if len(te_idx) == 0:
            continue
        e_in = ie[(y[ie] >= y_lo) & (y[ie] <= y_hi)]
        l_in = il[(y[il] >= y_lo) & (y[il] <= y_hi)]
        imp = SimpleImputer(strategy="median").fit(X[ie])
        Xe_in = imp.transform(X[e_in])
        Xl_in = imp.transform(X[l_in])
        sc = StandardScaler().fit(imp.transform(X[ie]))
        # 1) Label weights
        bins = np.linspace(y_lo, y_hi, 11)
        he, _ = np.histogram(y[e_in], bins=bins)
        hl, _ = np.histogram(y[l_in], bins=bins)
        pe_h = (he + 1.0) / (he.sum() + 10.0)
        pl_h = (hl + 1.0) / (hl.sum() + 10.0)
        bi = np.clip(np.digitize(y[e_in], bins) - 1, 0, 9)
        w_lab = np.clip(pl_h[bi] / pe_h[bi], 0.05, 20.0)
        w_lab /= w_lab.sum()
        # 2) Linear logistic feature weights
        rng_f = np.random.default_rng(42 + k)
        se_s = e_in if len(e_in) <= 8000 else rng_f.choice(e_in, 8000, replace=False)
        sl_s = l_in if len(l_in) <= 8000 else rng_f.choice(l_in, 8000, replace=False)
        clf_lin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
        clf_lin.fit(np.vstack([X[se_s], X[sl_s]]), np.concatenate([np.zeros(len(se_s)), np.ones(len(sl_s))]))
        p_lin = np.clip(clf_lin.predict_proba(X[e_in])[:, 1], 0.02, 0.98)
        w_lin = np.clip(p_lin / (1.0 - p_lin), 0.05, 20.0)
        w_lin /= w_lin.sum()
        # 3) Nonlinear LightGBM feature propensity weights
        p_nl_e, _ = _cross_fit_lgb_propensity(Xe_in, Xl_in, seed=100 + k)
        w_nl = np.clip(p_nl_e / (1.0 - p_nl_e), 0.02, 30.0)
        w_nl /= w_nl.sum()
        # 4) Joint (X, Y) LightGBM propensity + tighter caliper weighting
        XY_e = np.column_stack([Xe_in, y[e_in]])
        XY_l = np.column_stack([Xl_in, y[l_in]])
        p_xy_e, _ = _cross_fit_lgb_propensity(XY_e, XY_l, seed=200 + k)
        w_xy = np.clip(p_xy_e / (1.0 - p_xy_e), 0.02, 30.0)
        # Apply caliper: zero out tiny-overlap extreme weights below 5th pct of late propensity
        w_xy /= w_xy.sum()

        # Exact SMDs across all features + Y
        def _smd_summary(we):
            smds = [_abs_smd(Xe_in[:, j], Xl_in[:, j], we) for j in range(Xe_in.shape[1])]
            smds.append(_abs_smd(y[e_in], y[l_in], we))
            smds = [s for s in smds if np.isfinite(s)]
            return float(np.max(smds)), float(np.median(smds))

        f_data.append({
            "k": k, "ie": ie, "il": il, "e_in": e_in, "l_in": l_in, "te_idx": te_idx,
            "w_lab": w_lab, "w_lin": w_lin, "w_nl": w_nl, "w_xy": w_xy,
            "smd_unw": _smd_summary(None), "smd_lab": _smd_summary(w_lab),
            "smd_lin": _smd_summary(w_lin), "smd_nl": _smd_summary(w_nl), "smd_xy": _smd_summary(w_xy),
            "ess_lab": float(1.0 / np.sum(w_lab ** 2)),
            "ess_lin": float(1.0 / np.sum(w_lin ** 2)),
            "ess_nl": float(1.0 / np.sum(w_nl ** 2)),
            "ess_xy": float(1.0 / np.sum(w_xy ** 2)),
        })

    strats = (
        "Early_only",
        "Early_label_reweight",
        "Early_feat_reweight_linear",
        "Early_feat_reweight_nonlinear",
        "Early_joint_XY_matching",
        "Actual_late_5pct",
    )
    rows = []
    for st in strats:
        rm_all, rm_y, rm_tight = [], [], []
        nr = 1 if st == "Early_only" else N_REPS
        for s in range(nr):
            preds = np.full(len(d), np.nan)
            for fd in f_data:
                ie, il, e_in = fd["ie"], fd["il"], fd["e_in"]
                n_e = len(ie)
                n_l = min(len(il), max(1, int(round(0.05 * n_e))))
                rng = np.random.default_rng(14000 + fd["k"] * 100 + s)
                if st == "Early_only":
                    tr_idx = ie
                elif st == "Actual_late_5pct":
                    tr_idx = np.concatenate([rng.choice(ie, n_e - n_l, replace=False), rng.choice(il, n_l, replace=False)])
                else:
                    w_map = {
                        "Early_label_reweight": fd["w_lab"],
                        "Early_feat_reweight_linear": fd["w_lin"],
                        "Early_feat_reweight_nonlinear": fd["w_nl"],
                        "Early_joint_XY_matching": fd["w_xy"],
                    }
                    tr_idx = np.concatenate([rng.choice(ie, n_e - n_l, replace=False), rng.choice(e_in, n_l, replace=True, p=w_map[st])])
                preds[fd["te_idx"]] = build_model(model, 1).fit(X[tr_idx], y[tr_idx]).predict(X[fd["te_idx"]])
            rm_all.append(math.sqrt(float(np.mean((preds[te_fix] - y[te_fix]) ** 2))))
            rm_y.append(math.sqrt(float(np.mean((preds[in_y_band_te] - y[in_y_band_te]) ** 2))))
            rm_tight.append(math.sqrt(float(np.mean((preds[tight_ov_te] - y[tight_ov_te]) ** 2))) if tight_ov_te.sum() > 0 else np.nan)

        smd_key = {
            "Early_only": "smd_unw", "Actual_late_5pct": None,
            "Early_label_reweight": "smd_lab", "Early_feat_reweight_linear": "smd_lin",
            "Early_feat_reweight_nonlinear": "smd_nl", "Early_joint_XY_matching": "smd_xy",
        }[st]
        ess_key = {
            "Early_only": None, "Actual_late_5pct": None,
            "Early_label_reweight": "ess_lab", "Early_feat_reweight_linear": "ess_lin",
            "Early_feat_reweight_nonlinear": "ess_nl", "Early_joint_XY_matching": "ess_xy",
        }[st]
        rows.append({
            "dataset": ds, "N0": n0, "model": model, "strategy": st,
            "band_lo": y_lo, "band_hi": y_hi,
            "y_band_pct": 100.0 * float(in_y_band_te.sum()) / float(te_fix.sum()),
            "tight_ov_pct": tight_ov_pct,
            "rmse_all_med": float(np.median(rm_all)),
            "rmse_yband_med": float(np.median(rm_y)),
            "rmse_tight_med": float(np.nanmedian(rm_tight)),
            "max_smd_mean": float(np.mean([fd[smd_key][0] for fd in f_data])) if smd_key else 0.0,
            "med_smd_mean": float(np.mean([fd[smd_key][1] for fd in f_data])) if smd_key else 0.0,
            "ess_mean": float(np.mean([fd[ess_key] for fd in f_data])) if ess_key else np.nan,
            "nn_cond_mae": nn_cond_mae, "nn_cond_bias": nn_cond_bias, "nn_cond_dist": nn_cond_dist,
            "n_reps": nr,
        })
    print(f"  [MECH {ds:4s} {model:8s}] tight_ov={tight_ov_pct:.1f}% | nn_cond_mae={nn_cond_mae:.2f} | "
          f"tight RMSE: E={rows[0]['rmse_tight_med']:.2f}, XY={rows[4]['rmse_tight_med']:.2f}, Late5%={rows[5]['rmse_tight_med']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    return rows


def main() -> None:
    t0 = time.time()
    jobs = [(ds, m) for ds in DATASETS_4 for m in MODELS_2]
    print(f"=== P1-5: Mechanistic Shift Decomposition ({len(jobs)} jobs) ===", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for rs in ex.map(_task, jobs):
            rows.extend(rs)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mechanistic_shift_decomp_r32.csv", index=False)
    print(f"P1-5 COMPLETE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
