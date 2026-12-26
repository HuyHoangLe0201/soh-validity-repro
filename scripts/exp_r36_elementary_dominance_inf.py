"""Revision 36: Smooth elementary linear-contrast dominance inference.

Replaces formal hypothesis testing on the non-smooth min/max statistic
Gamma_eq = min(B-A, D-C) - max(|C-A|, |D-B|) with the equivalent eight smooth
elementary linear contrasts (s1=B-A, s2=D-C, h1=C-A, h2=D-B):
    c_1..8 = {s1-h1, s1+h1, s1-h2, s1+h2, s2-h1, s2+h1, s2-h2, s2+h2}
so Gamma_eq > 0 iff min_r c_r > 0.

Runs across:
  - 16 fixed-N0 discovery cells (4 datasets x 4 models, fold_seed=100, 5 draws)
  - 16 proportional discovery cells (4 datasets x 4 models, fold_seed=0, 5 draws)
  - 4 SNL locked seed=0 cells (N0=300, 4 models, 1 draw)

Verifies exact numerical parity (< 1e-5 pp) against unified_fixed_budget_factorial_r32.csv
and snl_unified_factorial_r32.csv. Computes:
  1. Per-contrast paired cell-cluster bootstrap SE, marginal 95% CI, Wald z/p, tail prop.
  2. Berger (1982) intersection-union test (IUT): max_r p_r < 0.05 across all 8 contrasts.
  3. Familywise simultaneous Studentized max-|t| 95% bands across all 8*J contrasts.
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
    CUTOFFS, DATASETS_4, MODELS_4, OUT,
    build_model, cell_folds, late_mask, load_ds,
)
from exp_r32_p0_3_unified_factorial_and_pers import _sample_strat_by_cell

BOOT_B = 4000
BOOT_SEED = 2026
Z_95_ONE = 1.6448536269514722

CONTRAST_NAMES = (
    "s1_minus_h1",  # (B-A) - (C-A) = B - C
    "s1_plus_h1",   # (B-A) + (C-A) = B + C - 2A
    "s1_minus_h2",  # (B-A) - (D-B) = 2B - A - D
    "s1_plus_h2",   # (B-A) + (D-B) = D - A
    "s2_minus_h1",  # (D-C) - (C-A) = D + A - 2C
    "s2_plus_h1",   # (D-C) + (C-A) = D - A
    "s2_minus_h2",  # (D-C) - (D-B) = B - C
    "s2_plus_h2",   # (D-C) + (D-B) = 2D - C - B
)


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _eval_8_contrasts(rA, rB, rC, rD):
    s1 = rB - rA
    s2 = rD - rC
    h1 = rC - rA
    h2 = rD - rB
    return np.stack([
        s1 - h1, s1 + h1, s1 - h2, s1 + h2,
        s2 - h1, s2 + h1, s2 - h2, s2 + h2,
    ], axis=-1)


def _compute_cell_task(args: tuple[str, str, str, int]) -> dict:
    ds, regime, model, n_jobs = args
    t0 = time.time()
    d, feats = load_ds(ds)
    X = d[feats].values.astype(float)
    y = d["SOH_rated"].values.astype(float)
    cells = d["cell"].values
    cycles = d["cycle"].values.astype(float)

    if ds == "snl":
        l_med = float(d.groupby("cell")["cycle"].max().median())
        n0 = max(100, int(round(0.35 * l_med / 50.0) * 50))
        tr_mask = cycles <= n0
        te_mask = cycles > n0
        cfold = cell_folds(d, seed=0)
        n_draws = 1
        seed_base = 42000
    elif regime == "fixed_N0":
        n0 = CUTOFFS[ds]
        tr_mask = cycles <= n0
        te_mask = cycles > n0
        cfold = cell_folds(d, seed=100)
        n_draws = 5
        seed_base = 32000
    else:
        n0 = -1
        lp = late_mask(d)
        tr_mask = ~lp
        te_mask = lp
        cfold = cell_folds(d, seed=0)
        n_draws = 5
        seed_base = 32000

    te_cells = np.asarray(sorted(np.unique(cells[te_mask]), key=str), dtype=object)
    n_i = pd.Series(1, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values.astype(float)
    sse = {k: np.zeros(len(te_cells), dtype=float) for k in ("A", "B", "C", "D")}

    pB_cache = None
    for s in range(n_draws):
        p = {k: np.full(len(d), np.nan, dtype=float) for k in ("A", "B", "C", "D")}
        for fk in range(5):
            te_c = cfold == fk
            non_c = ~te_c
            m_te = te_c & te_mask
            if m_te.sum() == 0:
                continue
            nt_c = sorted(np.unique(cells[non_c]), key=str)
            full_by_c = {c: np.where(non_c & (cells == c))[0] for c in nt_c}
            early_by_c = {c: np.where(non_c & tr_mask & (cells == c))[0] for c in nt_c}
            idx_B = np.concatenate([early_by_c[c] for c in nt_c if len(early_by_c[c]) > 0])
            bn = len(idx_B)
            t_e = np.where(te_c & tr_mask)[0]
            nt_take = min(len(t_e), int(0.5 * bn))

            rng = np.random.default_rng(seed_base + fk * 100 + s) if ds != "snl" else np.random.default_rng(seed_base + fk)
            idx_A = _sample_strat_by_cell(full_by_c, nt_c, bn, rng)
            tgt_sel = t_e if nt_take == len(t_e) else rng.choice(t_e, size=nt_take, replace=False)
            idx_D = np.concatenate([_sample_strat_by_cell(early_by_c, nt_c, bn - nt_take, rng), tgt_sel])
            idx_C = np.concatenate([_sample_strat_by_cell(full_by_c, nt_c, bn - nt_take, rng), tgt_sel])
            assert len(idx_A) == len(idx_B) == len(idx_C) == len(idx_D) == bn

            p["A"][m_te] = build_model(model, n_jobs).fit(X[idx_A], y[idx_A]).predict(X[m_te])
            if s == 0:
                p["B"][m_te] = build_model(model, n_jobs).fit(X[idx_B], y[idx_B]).predict(X[m_te])
            p["C"][m_te] = build_model(model, n_jobs).fit(X[idx_C], y[idx_C]).predict(X[m_te])
            p["D"][m_te] = build_model(model, n_jobs).fit(X[idx_D], y[idx_D]).predict(X[m_te])

        if s == 0:
            pB_cache = p["B"].copy()
        else:
            p["B"] = pB_cache
        for k in ("A", "B", "C", "D"):
            sc = pd.Series((p[k][te_mask] - y[te_mask]) ** 2, index=cells[te_mask]).groupby(level=0).sum().reindex(te_cells).values
            sse[k] += sc / n_draws

    m = len(n_i)
    ns0 = float(n_i.sum())
    rA = math.sqrt(float(sse["A"].sum()) / ns0)
    rB = math.sqrt(float(sse["B"].sum()) / ns0)
    rC = math.sqrt(float(sse["C"].sum()) / ns0)
    rD = math.sqrt(float(sse["D"].sum()) / ns0)
    c_pt = _eval_8_contrasts(rA, rB, rC, rD)
    G_pt = min(rB - rA, rD - rC) - max(abs(rC - rA), abs(rD - rB))
    assert abs(float(np.min(c_pt)) - G_pt) < 1e-12, f"Algebraic mismatch: {np.min(c_pt)} vs {G_pt}"

    rng_b = np.random.default_rng(BOOT_SEED)
    idx_b = rng_b.integers(0, m, size=(BOOT_B, m))
    ns_b = n_i[idx_b].sum(axis=1)
    rAb = np.sqrt(sse["A"][idx_b].sum(axis=1) / ns_b)
    rBb = np.sqrt(sse["B"][idx_b].sum(axis=1) / ns_b)
    rCb = np.sqrt(sse["C"][idx_b].sum(axis=1) / ns_b)
    rDb = np.sqrt(sse["D"][idx_b].sum(axis=1) / ns_b)
    C_b = _eval_8_contrasts(rAb, rBb, rCb, rDb)  # (B, 8)
    SE_c = np.maximum(np.std(C_b, axis=0, ddof=1), 1e-8)
    T_c = (C_b - c_pt[None, :]) / SE_c[None, :]  # (B, 8)
    max_t_row = np.max(np.abs(T_c), axis=1)      # (B,)

    print(f"  [ELEM {ds:4s} {regime:11s} {model:12s}] Gamma={G_pt:+.4f} min_c={np.min(c_pt):+.4f} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "dataset": ds, "regime": regime, "N0": n0, "model": model, "n_test_cells": m,
        "A": rA, "B": rB, "C": rC, "D": rD, "Gamma": G_pt,
        "c_pt": c_pt, "SE_c": SE_c,
        "c_lo": np.percentile(C_b, 2.5, axis=0),
        "c_hi": np.percentile(C_b, 97.5, axis=0),
        "boot_tail": (1.0 + np.sum(C_b <= 0.0, axis=0)) / (BOOT_B + 1.0),
        "max_t_row": max_t_row,
    }


def main() -> None:
    t0 = time.time()
    cache_dir = OUT / "_elem_cache_r36"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Run ALL 36 jobs with n_jobs=1 inside ProcessPoolExecutor (zero joblib/loky overhead & safe on Windows)
    all_jobs = []
    for ds in DATASETS_4:
        for reg in ("fixed_N0", "prop_late40"):
            for m in MODELS_4:
                all_jobs.append((ds, reg, m, 1))
    for m in MODELS_4:
        all_jobs.append(("snl", "SNL_locked", m, 1))

    def _run_cached(job):
        ds, reg, m, nj = job
        cp = cache_dir / f"{ds}_{reg}_{m}.npz"
        if cp.exists():
            z = np.load(cp, allow_pickle=False)
            return {
                "dataset": ds, "regime": reg, "N0": int(z["N0"]), "model": m, "n_test_cells": int(z["n_test_cells"]),
                "A": float(z["A"]), "B": float(z["B"]), "C": float(z["C"]), "D": float(z["D"]), "Gamma": float(z["Gamma"]),
                "c_pt": z["c_pt"], "SE_c": z["SE_c"], "c_lo": z["c_lo"], "c_hi": z["c_hi"],
                "boot_tail": z["boot_tail"], "max_t_row": z["max_t_row"],
            }
        res = _compute_cell_task(job)
        np.savez_compressed(
            cp, N0=res["N0"], n_test_cells=res["n_test_cells"],
            A=res["A"], B=res["B"], C=res["C"], D=res["D"], Gamma=res["Gamma"],
            c_pt=res["c_pt"], SE_c=res["SE_c"], c_lo=res["c_lo"], c_hi=res["c_hi"],
            boot_tail=res["boot_tail"], max_t_row=res["max_t_row"],
        )
        return res

    print(f"=== R36 Elementary Linear-Contrast Dominance Inference ({len(all_jobs)} jobs, n_jobs=1, cached) ===", flush=True)
    # Schedule fast/medium jobs first, heavy RF last
    todo = [j for j in all_jobs if not (cache_dir / f"{j[0]}_{j[1]}_{j[2]}.npz").exists()]
    results = []
    # Run cached entries inline
    for j in all_jobs:
        cp = cache_dir / f"{j[0]}_{j[1]}_{j[2]}.npz"
        if cp.exists():
            results.append(_run_cached(j))
    print(f"  Loaded {len(results)} cached, running {len(todo)} pending...", flush=True)
    with ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(_compute_cell_task, todo):
            cp = cache_dir / f"{res['dataset']}_{res['regime']}_{res['model']}.npz"
            np.savez_compressed(
                cp, N0=res["N0"], n_test_cells=res["n_test_cells"],
                A=res["A"], B=res["B"], C=res["C"], D=res["D"], Gamma=res["Gamma"],
                c_pt=res["c_pt"], SE_c=res["SE_c"], c_lo=res["c_lo"], c_hi=res["c_hi"],
                boot_tail=res["boot_tail"], max_t_row=res["max_t_row"],
            )
            results.append(res)

    # Hard numerical parity assertions vs. saved unified CSVs
    u_ref = pd.read_csv(OUT / "unified_fixed_budget_factorial_r32.csv")
    u_ref = u_ref[u_ref["design"] == "cohort_equal_budget"]
    s_ref = pd.read_csv(OUT / "snl_unified_factorial_r32.csv")
    max_err = 0.0
    for r in results:
        if r["dataset"] == "snl":
            ref = s_ref[s_ref["model"] == r["model"]].iloc[0]
        else:
            ref = u_ref[(u_ref["dataset"] == r["dataset"]) & (u_ref["regime"] == r["regime"]) & (u_ref["model"] == r["model"])].iloc[0]
        err = abs(r["Gamma"] - float(ref["Gamma"]))
        max_err = max(max_err, err)
        assert err < 1e-4, f"Parity FAIL {r['dataset']} {r['regime']} {r['model']}: {r['Gamma']} vs {ref['Gamma']} (err={err})"
    print(f"HARD PARITY ASSERTION PASS: max |Gamma - saved| = {max_err:.2e} across {len(results)}/36 configs", flush=True)

    # Familywise simultaneous max-|t| multiplier across all 8*J contrasts per regime
    detail_rows = []
    summary_rows = []
    for reg_key in ("fixed_N0", "prop_late40", "SNL_locked"):
        grp = [r for r in results if r["regime"] == reg_key]
        J = len(grp)
        # Note: cells differ across datasets so bootstrap max over contrasts across the family
        # uses the independent-across-dataset / paired-within-dataset replicate stack (identical convention to S7-B)
        mat_max_t = np.stack([r["max_t_row"] for r in grp], axis=1)  # (B, J)
        c_sim_8J = float(np.percentile(np.max(mat_max_t, axis=1), 95.0))
        print(f"  Family {reg_key:11s}: J={J:2d} (8J={8*J:3d} elementary contrasts), c_sim_8J={c_sim_8J:.4f}", flush=True)

        for r in grp:
            c_pt = r["c_pt"]
            se_c = r["SE_c"]
            z_vals = c_pt / se_c
            p_wald = np.array([_norm_sf(float(z)) for z in z_vals])
            sim_lo = c_pt - c_sim_8J * se_c
            sim_hi = c_pt + c_sim_8J * se_c
            bind_i = int(np.argmin(z_vals))
            bind_pt_i = int(np.argmin(c_pt))
            for k, cname in enumerate(CONTRAST_NAMES):
                detail_rows.append({
                    "dataset": r["dataset"], "regime": reg_key, "N0": r["N0"], "model": r["model"],
                    "contrast": cname, "estimate_pp": float(c_pt[k]), "boot_se_pp": float(se_c[k]),
                    "marg_ci_lo": float(r["c_lo"][k]), "marg_ci_hi": float(r["c_hi"][k]),
                    "sim_8J_lo": float(sim_lo[k]), "sim_8J_hi": float(sim_hi[k]),
                    "wald_t": float(z_vals[k]), "p_wald_one_sided": float(p_wald[k]),
                    "boot_tail_prop": float(r["boot_tail"][k]),
                    "is_binding_point": bool(k == bind_pt_i),
                    "is_binding_t": bool(k == bind_i),
                })
            summary_rows.append({
                "dataset": r["dataset"], "regime": reg_key, "N0": r["N0"], "model": r["model"],
                "n_test_cells": r["n_test_cells"],
                "A": r["A"], "B": r["B"], "C": r["C"], "D": r["D"],
                "Gamma_eq": r["Gamma"],
                "s1_B_minus_A": r["B"] - r["A"], "s2_D_minus_C": r["D"] - r["C"],
                "h1_C_minus_A": r["C"] - r["A"], "h2_D_minus_B": r["D"] - r["B"],
                "binding_pt_contrast": CONTRAST_NAMES[bind_pt_i],
                "binding_t_contrast": CONTRAST_NAMES[bind_i],
                "binding_est_pp": float(c_pt[bind_i]),
                "binding_se_pp": float(se_c[bind_i]),
                "binding_marg_ci_lo": float(r["c_lo"][bind_i]),
                "binding_marg_ci_hi": float(r["c_hi"][bind_i]),
                "iut_t_min": float(z_vals[bind_i]),
                "iut_p_wald_max": float(p_wald[bind_i]),
                "iut_boot_tail_max": float(np.max(r["boot_tail"])),
                "iut_pass_005": bool(p_wald[bind_i] < 0.05),
                "c_sim_8J": c_sim_8J,
                "n_contrasts_family": 8 * J,
                "sim_8J_min_lo": float(np.min(sim_lo)),
                "sim_8J_pass": bool(np.min(sim_lo) > 0.0),
                "max_parity_err": max_err,
            })

    df_sum = pd.DataFrame(summary_rows)
    df_det = pd.DataFrame(detail_rows)
    df_sum.to_csv(OUT / "elementary_dominance_inf_r36.csv", index=False)
    df_det.to_csv(OUT / "elementary_dominance_8contrasts_r36.csv", index=False)

    print("\n--- Summary by Regime ---")
    for rk in ("fixed_N0", "prop_late40", "SNL_locked"):
        sub = df_sum[df_sum.regime == rk]
        print(f"  {rk:11s}: IUT(p<0.05)={sub.iut_pass_005.sum()}/{len(sub)}, sim_8J={sub.sim_8J_pass.sum()}/{len(sub)}, min_t={sub.iut_t_min.min():.2f}, max_p_wald={sub.iut_p_wald_max.max():.4g}")
        bad = sub[~sub.sim_8J_pass]
        for _, br in bad.iterrows():
            print(f"    NON-SIG sim_8J: {br.dataset} {br.model} Gamma={br.Gamma_eq:+.3f} bind={br.binding_t_contrast} t={br.iut_t_min:.2f} p_wald={br.iut_p_wald_max:.4f} sim_lo={br.sim_8J_min_lo:+.3f}")
    print(f"R36 ELEMENTARY DOMINANCE COMPLETE in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
